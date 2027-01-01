// Copyright (c) 2026 LightSeek Foundation
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// Bounded, non-blocking admission window for short disaggregated prompts.
// Only the frontend owner consults its monotonic clock. The replica agrees
// on the decision before any member can skip planning for a round.
use std::io::Read;
use std::path::Path;
use std::time::{Duration, Instant};

use ts_scheduler::{ForwardBatchView, SchedulerSizes};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Decision {
    Admit,
    AdmitAndReceive,
    Pipeline(usize),
    Handoff,
    Wait,
}

const PREFILL_TOKENS: usize = 8192;
const BLOCK_BATCH: usize = PREFILL_TOKENS / 1024;

// A single cold prompt can fill many consecutive forwards. Only propose
// the first one from an empty replica. Once launched, require a resident
// continuation with unscheduled tokens. The plan checks below still apply.
pub(super) fn single_prompt(s: &SchedulerSizes, held: Option<&ForwardBatchView>) -> bool {
    if s.bootstrapping != 0 || s.retracted != 0 || s.decoding != 0 || s.prefill_inflight != 0 {
        return false;
    }
    match held {
        None => {
            s.waiting == 1
                && s.prefilling == 0
                && s.allocated_request_slots == 0
                && s.free_request_slots > 0
                && s.pending_prefill_tokens > PREFILL_TOKENS as i64
        }
        Some(prev) => {
            prev.request_ids.len() == 1
                && s.waiting == 0
                && s.prefilling == 1
                && s.allocated_request_slots == 1
                && s.pending_prefill_tokens > 0
        }
    }
}

fn full_nonfinal_chunk(batch: &ForwardBatchView, held: Option<&ForwardBatchView>) -> bool {
    const CHUNK: i32 = PREFILL_TOKENS as i32;
    let ([prefix], [length]) = (&batch.extend_prefix_lens[..], &batch.prefill_lengths[..]) else {
        return false;
    };
    if batch.num_extends != 1
        || batch.request_ids.len() != 1
        || batch.request_pool_indices.len() != 1
        || batch.input_lengths != [CHUNK]
        || batch.extend_replay_lens != [0]
        || *prefix < 0
        || i64::from(*prefix) + i64::from(CHUNK) >= i64::from(*length)
    {
        return false;
    }
    match held {
        None => *prefix == 0,
        Some(prev) => {
            *prefix >= CHUNK
                && prev.request_ids == batch.request_ids
                && prev.request_pool_indices == batch.request_pool_indices
                && prev.prefill_lengths == batch.prefill_lengths
                && prev.input_lengths == [CHUNK]
                && prev.extend_prefix_lens == [*prefix - CHUNK]
        }
    }
}

impl Decision {
    // An owner proposes one homogeneous full batch to its replica. Recheck
    // the actual plan before holding a result. A cancellation, split or
    // prefix hit can change its shape after the vote.
    pub(super) fn holds(self, batch: &ForwardBatchView, held: Option<&ForwardBatchView>) -> bool {
        let Self::Pipeline(rows) = self else {
            return false;
        };
        if rows == 1 {
            return full_nonfinal_chunk(batch, held);
        }
        let full = |column: &[i32], expected: i32| {
            column.len() == rows && column.iter().all(|&value| value == expected)
        };
        if !matches!(rows, 2 | BLOCK_BATCH) || batch.num_extends != rows {
            return false;
        }
        let length = (PREFILL_TOKENS / rows) as i32;
        full(&batch.input_lengths, length)
            && full(&batch.prefill_lengths, length)
            && full(&batch.extend_prefix_lens, 0)
            && full(&batch.extend_replay_lens, 0)
    }
}

const SLOT_BUDGET: Duration = Duration::from_millis(4);
const FULL_SLOT_BUDGET: Duration = Duration::from_millis(12);
const FULL_BATCH: usize = 32;
const HANDOFF_BUDGET: Duration = Duration::from_millis(8);

const SMALL_ADMISSION_LIMIT: Duration = Duration::from_millis(12);
const SMALL_BOOTSTRAP_LIMIT: Duration = Duration::from_millis(24);
const FOLLOWUP_LIMIT: Duration = Duration::from_millis(48);
const PRESSURE_CHECK: Duration = Duration::from_millis(36);
// One additional decode step is cheaper than a singleton forward, but only
// when a full block has actually arrived and most handshakes are outstanding.
const REFILL_LIMIT: Duration = Duration::from_millis(56);
const DEEP_PROBE: Duration = Duration::from_millis(12);
const DEEP_LIMIT: Duration = Duration::from_millis(24);
const FIRST_BATCH_LIMIT: Duration = Duration::from_millis(96);
const MAX_HINT_AGE_NS: u64 = 100_000_000;

// Sample only on the frontend owner, at bounded admission transitions.
// The local sidecar publishes CLOCK_MONOTONIC ns and its active count
// in one pwrite. Missing, short or stale snapshots convey no pressure.
fn read_active(path: &Path, now_ns: impl FnOnce() -> u64) -> Option<u64> {
    let mut bytes = [0; 16];
    let meta = path.symlink_metadata().ok()?;
    if !meta.is_file() || meta.len() != 16 {
        return None;
    }
    std::fs::File::open(path)
        .ok()?
        .read_exact(&mut bytes)
        .ok()?;
    let timestamp = u64::from_le_bytes(bytes[..8].try_into().unwrap());
    let active = u64::from_le_bytes(bytes[8..].try_into().unwrap());
    // A peer can publish between metadata(), open() and read_exact().
    // Sampling before those calls can discard a fresh hint as future-dated.
    (now_ns().checked_sub(timestamp)? <= MAX_HINT_AGE_NS).then_some(active)
}

fn ingress_active() -> Option<u64> {
    let dir = std::env::var_os("TS_DEEPSEEK_V41_INGRESS_DIR")?;
    read_active(&Path::new(&dir).join("prefill.active"), || {
        let time = rustix::time::clock_gettime(rustix::time::ClockId::Monotonic);
        time.tv_sec as u64 * 1_000_000_000 + time.tv_nsec as u64
    })
}

#[derive(Clone, Copy)]
struct Opening {
    start: Instant,
    active: u64,
    admitted: usize,
    extended: bool,
}

#[derive(Default)]
pub(super) struct Burst {
    // Frontend owner only. Reset with the rest of the cohort when it drains.
    receive_target: Option<usize>,
    followup_probe: bool,
    followup_start: Option<Instant>,
    refill_polled: bool,
    deep_initial_ready: Option<usize>,
    opening_checked: bool,
    opening: Option<Opening>,
    since: Option<Instant>,
    draining_since: Option<Instant>,
    last_change: Option<(usize, Instant)>,
    cohort: Option<Cohort>,
}

#[derive(Clone, Copy, PartialEq)]
enum Cohort {
    Short256,
    Short,
    Block(usize),
    Bypass,
}

impl Burst {
    pub(super) fn admit(&mut self, tokens: usize) {
        // Be conservative after a cancellation: only an empty queue resets
        // eligibility. A mix of short lengths keeps the original window.
        let incoming = match tokens {
            256 => Cohort::Short256,
            0..=512 => Cohort::Short,
            1024 | 4096 => Cohort::Block(tokens),
            _ => Cohort::Bypass,
        };
        self.cohort = Some(match self.cohort {
            None => incoming,
            Some(prev) if prev == incoming => prev,
            Some(Cohort::Short256 | Cohort::Short) if tokens <= 512 => Cohort::Short,
            _ => Cohort::Bypass,
        });
    }

    // The planning vote precedes the actual KV submission. Charge only
    // time after submission to this batch's acknowledgment window.
    pub(super) fn sent(&mut self, now: Instant) {
        self.draining_since = Some(now);
    }

    // Count admitted requests only. A sidecar hint can include the current
    // batch and cannot establish that another whole batch is bootstrapping.
    fn deep_queue(&self, sizes: &SchedulerSizes) -> bool {
        self.cohort == Some(Cohort::Block(1024))
            && sizes.bootstrapping >= BLOCK_BATCH
            && sizes.waiting + sizes.bootstrapping >= 2 * BLOCK_BATCH
    }

    pub(super) fn opening_has_tail(&self, sizes: &SchedulerSizes) -> bool {
        self.cohort == Some(Cohort::Block(1024))
            && sizes.allocated_request_slots == 0
            && sizes.free_request_slots >= BLOCK_BATCH
            && sizes.prefilling + sizes.decoding + sizes.prefill_inflight == 0
            && sizes.waiting >= BLOCK_BATCH
            && sizes.waiting + sizes.bootstrapping > BLOCK_BATCH
    }

    // Only pipeline independent full blocks. A held forward must drain on
    // the first round without a full successor, even on cancellation.
    pub(super) fn pipeline_decision(
        &self,
        sizes: &SchedulerSizes,
        holding: bool,
    ) -> Option<Decision> {
        // A pair of 4K prompts fills the budget without a batching timer.
        let Some(Cohort::Block(tokens)) = self.cohort else {
            return holding.then_some(Decision::Handoff);
        };
        let rows = PREFILL_TOKENS / tokens;
        let ready = sizes.waiting >= if holding { rows } else { 2 * rows };
        // Leave slots for a sending batch, a held result and its successor.
        if sizes.free_request_slots + sizes.allocated_request_slots >= 3 * rows
            && sizes.retracted == 0
        {
            if ready && sizes.free_request_slots >= rows {
                return Some(Decision::Pipeline(rows));
            }
            // Extra rows must not turn a pending handoff into a split
            // forward. Send the completed KV and poll the admitted peers
            // first. With no PrefillDone left the normal refill budget
            // applies, so a missing peer cannot hold the source slot.
            if rows == BLOCK_BATCH
                && sizes.prefilling > 0
                && sizes.prefill_inflight == sizes.prefilling + sizes.decoding
                && (1..BLOCK_BATCH).contains(&sizes.waiting)
                && sizes.waiting + sizes.bootstrapping >= BLOCK_BATCH
            {
                return Some(Decision::Handoff);
            }
        }
        holding.then_some(Decision::Handoff)
    }

    pub(super) fn begin_receive(&mut self, sizes: &SchedulerSizes) -> bool {
        self.reserve_tail(sizes, ingress_active)
    }

    fn reserve_tail(
        &mut self,
        sizes: &SchedulerSizes,
        snapshot: impl FnOnce() -> Option<u64>,
    ) -> bool {
        if self.receive_target.is_some() || !self.opening_has_tail(sizes) {
            // Keep accepting manifests during a partial launch instead of
            // repeatedly blocking on completion with the next batch empty.
            // Never open another window with a full successor already ready.
            // A partial dispatch leaves all its pending peers behind.
            // A single outstanding block is enough to overlap reception
            // with that forward, even before the queue reaches two blocks.
            let partial = self.cohort == Some(Cohort::Block(1024))
                && (1..BLOCK_BATCH).contains(&sizes.waiting)
                && sizes.bootstrapping >= BLOCK_BATCH;
            if !(partial || self.deep_queue(sizes))
                || !(1..2 * BLOCK_BATCH).contains(&sizes.waiting)
                || sizes.allocated_request_slots != 0
                || sizes.free_request_slots < BLOCK_BATCH
                || sizes.prefilling + sizes.decoding + sizes.prefill_inflight != 0
            {
                return false;
            }
            self.receive_target = Some(BLOCK_BATCH);
            return true;
        }
        // Pressure and admitted requests overlap. Never add the two counts.
        // If the snapshot has expired we can still progress known bootstraps.
        let outstanding = snapshot().unwrap_or(0).min(FULL_BATCH as u64) as usize;
        let demand = outstanding.max(sizes.waiting + sizes.bootstrapping);
        self.receive_target = Some(demand - BLOCK_BATCH);
        demand > sizes.waiting
    }

    pub(super) fn tail_ready(&self, waiting: usize) -> bool {
        self.receive_target.is_some_and(|target| waiting >= target)
    }

    pub(super) fn forwarded(&mut self, rows: usize) {
        self.refill_polled = false;
        self.deep_initial_ready = None;
        self.since = None;
        self.followup_probe = rows < BLOCK_BATCH && self.cohort == Some(Cohort::Block(1024));
        self.followup_start = None;
        // A timeout can admit a partial forward without ever seeing an
        // empty pool. Its eventual handoff must get its own deadline.
        self.draining_since = None;
        self.opening_checked = true;
        self.opening = None;
    }

    // A first singleton can precede the rest of a burst by an entire
    // forward. Re-sample only after a partial dispatch. Never delay a
    // singleton on speculation or hold up the preceding KV submission.
    pub(super) fn followup(
        &mut self,
        now: Instant,
        sizes: &SchedulerSizes,
        snapshot: impl FnOnce() -> Option<u64>,
    ) -> Option<Decision> {
        if self.cohort != Some(Cohort::Block(1024))
            || sizes.waiting >= BLOCK_BATCH
            || sizes.prefilling + sizes.decoding != sizes.prefill_inflight
        {
            self.followup_probe = false;
            self.followup_start = None;
            return None;
        }
        if sizes.waiting == 0 {
            if sizes.bootstrapping == 0 && sizes.prefill_inflight == 0 {
                self.followup_start = None;
                self.followup_probe = false;
            }
            return None;
        }
        if self.deep_queue(sizes) {
            // The admitted queue supersedes the speculative follow-up.
            // Submit completed KV first, then let decide() own the budget.
            self.followup_probe = false;
            if let Some(start) = self.followup_start.take() {
                self.since.get_or_insert(start);
            }
            return (sizes.prefilling > 0).then_some(Decision::Handoff);
        }
        if std::mem::take(&mut self.followup_probe) {
            let active = snapshot().unwrap_or(0);
            if active >= (2 * BLOCK_BATCH) as u64 {
                self.followup_start = Some(now);
                tracing::info!(active, ready = sizes.waiting, "event=ts_partial_window");
            }
        }
        let start = self.followup_start?;
        if now.duration_since(start) >= FOLLOWUP_LIMIT {
            self.followup_start = None;
            self.since = None;
            return Some(Decision::Admit);
        }
        Some(if sizes.prefilling > 0 {
            Decision::Handoff
        } else {
            Decision::Wait
        })
    }

    pub(super) fn after_partial(
        &mut self,
        now: Instant,
        sizes: &SchedulerSizes,
    ) -> Option<Decision> {
        self.followup(now, sizes, ingress_active)
    }

    // Only an idle replica can spend this budget. Keep the same deadline
    // across admissions, bootstrap completion and partial cancellations.
    fn opening_decision(
        &mut self,
        now: Instant,
        sizes: &SchedulerSizes,
        snapshot: impl Fn() -> Option<u64>,
    ) -> Option<Decision> {
        if self.cohort != Some(Cohort::Block(1024))
            || sizes.allocated_request_slots != 0
            || sizes.free_request_slots < BLOCK_BATCH
            || sizes.prefilling + sizes.decoding + sizes.prefill_inflight != 0
            || sizes.waiting + sizes.bootstrapping == 0
        {
            self.opening = None;
            return None;
        }
        if !self.opening_checked && (1..BLOCK_BATCH).contains(&sizes.waiting) {
            self.opening_checked = true;
            let active = snapshot()?;
            tracing::info!(active, ready = sizes.waiting, "event=ts_prefill_opening");
            // A small local group can still be crossing the frontend
            // when its first bootstrap completes. Count each request once.
            let admitted = sizes.waiting + sizes.bootstrapping;
            let small = (2..BLOCK_BATCH as u64).contains(&active) && active >= admitted as u64;
            if active >= BLOCK_BATCH as u64 || small {
                self.opening = Some(Opening {
                    start: now,
                    active,
                    admitted,
                    extended: active >= 2 * BLOCK_BATCH as u64,
                });
            }
        }
        let opening = self.opening?;
        let Opening {
            start,
            active,
            admitted,
            extended,
        } = opening;
        let elapsed = now.duration_since(start);
        if active < BLOCK_BATCH as u64 {
            let present = sizes.waiting + sizes.bootstrapping;
            // Neither admissions nor handshakes restart the deadline.
            if present >= admitted && present <= active as usize {
                let waiting_for_input =
                    present < active as usize && elapsed < SMALL_ADMISSION_LIMIT;
                let waiting_for_bootstrap = present == active as usize
                    && sizes.bootstrapping != 0
                    && elapsed < SMALL_BOOTSTRAP_LIMIT;
                if waiting_for_input || waiting_for_bootstrap {
                    self.opening = Some(Opening {
                        admitted: present,
                        ..opening
                    });
                    return Some(Decision::Wait);
                }
            }
            // A small opening can be the leading edge of a larger wave.
            // Sample once at release, never while polling the same group.
            // A cancellation or a full ready batch needs no extra read.
            if !elapsed.is_zero()
                && elapsed < PRESSURE_CHECK
                && present >= admitted
                && sizes.waiting < BLOCK_BATCH
            {
                let current = snapshot().unwrap_or(0);
                if current >= BLOCK_BATCH as u64 {
                    self.opening = Some(Opening {
                        start,
                        active: current,
                        admitted: present,
                        extended: current >= 2 * BLOCK_BATCH as u64,
                    });
                    tracing::info!(active = current, present, "event=ts_prefill_opening_growth");
                    return Some(Decision::Wait);
                }
            }
        } else if sizes.waiting < BLOCK_BATCH && elapsed < FIRST_BATCH_LIMIT {
            if elapsed < PRESSURE_CHECK || extended {
                return Some(Decision::Wait);
            }
            // The first post can precede the rest of the fan-out. Give a
            // partial wave one more sample, without moving its start time.
            let current = snapshot().unwrap_or(0);
            let admitted = sizes.waiting + sizes.bootstrapping;
            // A fresh lower bound above one block means at least one
            // request will remain after a full launch. A hint of eight
            // alone must not extend a small burst. Do not add the counts.
            if current > BLOCK_BATCH as u64 || admitted >= BLOCK_BATCH {
                self.opening = Some(Opening {
                    extended: true,
                    ..opening
                });
                tracing::info!(active = current, admitted, "event=ts_prefill_recheck");
                return Some(Decision::Wait);
            }
        }
        self.opening = None;
        self.since = None;
        tracing::info!(
            active,
            ready = sizes.waiting,
            waited_us = elapsed.as_micros() as u64,
            "event=ts_prefill_opening_end"
        );
        Some(Decision::Admit)
    }

    pub(super) fn decide(&mut self, now: Instant, sizes: &SchedulerSizes) -> Decision {
        if let Some(decision) = self.opening_decision(now, sizes, ingress_active) {
            return decision;
        }
        let ready = sizes.waiting;
        let pending = sizes.bootstrapping;
        let target = (ready + pending).min(BLOCK_BATCH);
        // PrefillDone and Decoding still own slots until the KV ack. If
        // those slots would split this wave, send now, then poll through
        // partial acknowledgments under one non-sliding deadline.
        if self.cohort == Some(Cohort::Block(1024))
            && target >= 2
            && target > sizes.free_request_slots
            && sizes.prefill_inflight > 0
            && sizes.prefill_inflight == sizes.prefilling + sizes.decoding
        {
            // A split costs another forward even when all eight bootstraps
            // are ready. Give only complete groups more time to collect acks.
            let budget = if sizes.waiting >= BLOCK_BATCH {
                FULL_SLOT_BUDGET
            } else {
                SLOT_BUDGET
            };
            if now.duration_since(*self.draining_since.get_or_insert(now)) < budget {
                return if sizes.prefilling > 0 {
                    Decision::Handoff
                } else {
                    Decision::Wait
                };
            }
        } else if sizes.prefill_inflight == 0 {
            self.draining_since = None;
        }
        // Wait still executes poll_transfers and scheduler.advance. At the
        // deadline spend exactly one round polling before committing a split:
        // planning first could hide a newly ready peer behind a whole forward.
        if self.cohort == Some(Cohort::Block(1024))
            && sizes.allocated_request_slots == 0
            && sizes.free_request_slots >= BLOCK_BATCH
            && sizes.prefilling + sizes.decoding + sizes.prefill_inflight == 0
            && target == BLOCK_BATCH
            && (1..BLOCK_BATCH).contains(&ready)
        {
            let since = *self.since.get_or_insert(now);
            let elapsed = now.duration_since(since);
            let limit = if self.deep_queue(sizes) || self.deep_initial_ready.is_some() {
                let initial = *self.deep_initial_ready.get_or_insert(ready);
                // With a whole block pending, a singleton rarely amortizes a
                // forward. Give it the sparse refill budget only until the
                // second peer arrives. Never restart the clock on growth.
                if ready == 1 && pending >= BLOCK_BATCH {
                    REFILL_LIMIT
                } else if ready > initial || ready >= BLOCK_BATCH - 2 {
                    DEEP_LIMIT
                } else {
                    DEEP_PROBE
                }
            } else if ready <= 2 {
                REFILL_LIMIT
            } else {
                PRESSURE_CHECK
            };
            if !self.refill_polled {
                if elapsed >= limit {
                    self.refill_polled = true;
                    tracing::info!(
                        ready,
                        pending,
                        budget_us = limit.as_micros() as u64,
                        waited_us = elapsed.as_micros() as u64,
                        "event=ts_prefill_refill_poll"
                    );
                }
                return Decision::Wait;
            }
            self.since = None;
            return Decision::Admit;
        }
        self.refill_polled = false;
        self.deep_initial_ready = None;
        if self.defer(
            now,
            ready,
            pending,
            sizes.prefilling,
            sizes.decoding,
            sizes.prefill_inflight,
        ) {
            Decision::Wait
        } else {
            Decision::Admit
        }
    }

    // On a P replica, prefilling also counts PrefillDone, which still needs
    // a plan to send its KV. Only a completed full batch may briefly wait
    // for the next wave's bootstrap events. Never defer an active chunk.
    pub(super) fn defer(
        &mut self,
        now: Instant,
        ready: usize,
        pending: usize,
        prefilling: usize,
        decoding: usize,
        prefill_inflight: usize,
    ) -> bool {
        if prefilling == 0 || ready + pending == 0 {
            let busy = prefilling + decoding + prefill_inflight != 0;
            let probe = self.followup_probe;
            let hold = self.hold(now, ready, pending);
            self.followup_probe |= busy && probe;
            // A transfer-only tick may reset the cohort before the next
            // admission. Preserve its one-shot probe until the handoff drains.
            self.opening_checked |= busy;
            return hold;
        }
        // PrefillInflightSize on P counts PrefillDone plus Decoding.
        if prefilling == FULL_BATCH
            && prefill_inflight == prefilling + decoding
            && !matches!(self.cohort, Some(Cohort::Block(_) | Cohort::Bypass))
            && (1..FULL_BATCH).contains(&ready)
            && now.duration_since(*self.since.get_or_insert(now)) < HANDOFF_BUDGET
        {
            return true;
        }
        self.since = None;
        self.last_change = None;
        false
    }

    fn hold(&mut self, now: Instant, ready: usize, pending: usize) -> bool {
        let count = ready + pending;
        if count == 0 {
            *self = Self::default();
            return false;
        }
        // With an 8192-token P budget, eight 1K requests fill a step.
        // A fast D bootstrap may finish just before the remaining admissions.
        // Start only after a second request exists, and keep a single deadline
        // across arrivals, cancellations and completed bootstraps.
        // A refill often arrives as eight requests, but the last bootstrap
        // can trail the first by more than 12 ms. Only wait longer for a
        // full group already admitted. Reuse the original start so partial
        // progress cannot slide the deadline, and shrink it on cancellation.
        let budget = if count >= BLOCK_BATCH && pending > 0 {
            Duration::from_millis(36)
        } else {
            Duration::from_millis(12)
        };
        if self.cohort == Some(Cohort::Block(1024))
            && count >= 2
            && (1..BLOCK_BATCH).contains(&ready)
            && now.duration_since(*self.since.get_or_insert(now)) < budget
        {
            return true;
        }
        if matches!(self.cohort, Some(Cohort::Block(_) | Cohort::Bypass)) || ready >= FULL_BATCH {
            self.since = None;
            self.last_change = None;
            return false;
        }
        if ready == 0 {
            return false;
        }
        let start = *self.since.get_or_insert(now);
        let last = self.last_change.get_or_insert((count, now));
        if last.0 != count {
            *last = (count, now);
        }
        let age = now.duration_since(start);
        let quiet = now.duration_since(last.1);
        // Split frontend arrivals can strand the last few prompts behind two
        // forwards. Only extend a 256-token wave that has already grown over
        // time. A simultaneous small group keeps its original deadline.
        let short = self.cohort == Some(Cohort::Short256);
        let staggered = short && last.1.duration_since(start) >= Duration::from_millis(20);
        let budget_ms = if staggered && count > FULL_BATCH / 2 {
            180
        } else {
            140
        };
        let quiet_ms = if short && ((4..=16).contains(&count) || staggered) {
            72
        } else {
            42
        };
        let hold = age < Duration::from_millis(budget_ms)
            && if count == 1 {
                age < Duration::from_millis(2)
            } else if count < 4 {
                age < Duration::from_millis(24)
            } else {
                pending != 0 || quiet < Duration::from_millis(quiet_ms)
            };
        if !hold {
            self.since = None;
            self.last_change = None;
        }
        hold
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wave(ready: usize, pending: usize, done: usize, sending: usize) -> SchedulerSizes {
        let held = done + sending;
        SchedulerSizes {
            running: held,
            allocated_request_slots: held,
            free_request_slots: BLOCK_BATCH - held,
            active_decode_slots: 0,
            ready_waiting: 0,
            waiting: ready,
            pending_prefill_tokens: 0,
            prefilling: done,
            decoding: sending,
            retracted: 0,
            bootstrapping: pending,
            remote_prefilling: 0,
            pd_transfer: held,
            prefill_inflight: held,
            empty_lcm_blocks: 0,
            host_total_blocks: 0,
            host_free_blocks: 0,
            host_cached_entries: 0,
        }
    }

    #[test]
    fn split_head_sends_kv_then_collects_an_advertised_followup() {
        let mut b = Burst::default();
        let t = Instant::now();
        b.admit(1024);
        assert_eq!(b.followup(t, &wave(1, 0, 0, 0), || panic!()), None);
        b.forwarded(1);
        assert_eq!(
            b.followup(t, &wave(2, 1, 1, 0), || Some(31)),
            Some(Decision::Handoff)
        );
        assert_eq!(
            b.followup(t, &wave(2, 1, 0, 1), || panic!()),
            Some(Decision::Wait)
        );
        assert_eq!(
            b.followup(t, &wave(7, 3, 0, 0), || panic!()),
            Some(Decision::Wait)
        );
        assert_eq!(b.followup(t, &wave(8, 2, 0, 0), || panic!()), None);
        assert_eq!(b.followup(t, &wave(1, 2, 0, 0), || panic!()), None);
    }

    #[test]
    fn followup_is_bounded_by_one_deadline_and_requires_pressure() {
        let t = Instant::now();
        for active in [None, Some(1), Some(8), Some(15)] {
            let mut b = Burst::default();
            b.admit(1024);
            b.forwarded(2);
            assert_eq!(b.followup(t, &wave(1, 0, 0, 0), || active), None);
            assert_eq!(b.followup(t, &wave(3, 0, 0, 0), || panic!()), None);
        }
        let mut b = Burst::default();
        b.admit(1024);
        b.forwarded(1);
        b.decide(t, &wave(0, 0, 0, 1));
        b.admit(1024);
        assert_eq!(
            b.followup(t, &wave(2, 0, 0, 0), || Some(32)),
            Some(Decision::Wait)
        );
        assert_eq!(
            b.followup(t + FOLLOWUP_LIMIT, &wave(4, 2, 0, 0), || panic!()),
            Some(Decision::Admit)
        );
        b.forwarded(3);
        b.admit(513);
        assert_eq!(b.followup(t, &wave(4, 4, 0, 0), || panic!()), None);
    }

    #[test]
    fn receive_only_while_opening_a_full_one_k_wave_with_a_tail() {
        let mut b = Burst::default();
        b.admit(1024);
        assert!(!b.opening_has_tail(&wave(1, 0, 0, 0)));
        assert!(!b.opening_has_tail(&wave(7, 20, 0, 0)));
        assert!(!b.opening_has_tail(&wave(8, 0, 0, 0)));
        assert!(b.opening_has_tail(&wave(8, 1, 0, 0)));
        assert!(b.opening_has_tail(&wave(17, 0, 0, 0)));
        assert!(!b.opening_has_tail(&wave(9, 0, 1, 0)));
        b.admit(512);
        assert!(!b.opening_has_tail(&wave(16, 0, 0, 0)));
    }

    #[test]
    fn receive_budget_is_shared_by_the_wave_and_rearmed_after_drain() {
        let mut b = Burst::default();
        b.admit(1024);
        assert!(b.reserve_tail(&wave(8, 4, 0, 0), || Some(32)));
        assert!(!b.tail_ready(23));
        assert!(b.tail_ready(24));
        b.forwarded(BLOCK_BATCH);
        assert!(!b.reserve_tail(&wave(24, 0, 0, 0), || panic!()));
        b.decide(Instant::now(), &wave(0, 0, 0, 0));
        b.admit(1024);
        assert!(b.reserve_tail(&wave(9, 3, 0, 0), || None));
        assert!(b.tail_ready(4));
        let mut ready = Burst::default();
        ready.admit(1024);
        assert!(!ready.reserve_tail(&wave(16, 0, 0, 0), || Some(12)));
        assert!(!ready.reserve_tail(&wave(16, 0, 0, 0), || panic!()));
    }

    #[test]
    fn one_snapshot_per_idle_wave_and_no_extra_wait_for_a_singleton() {
        for active in [None, Some(0), Some(1)] {
            let mut b = Burst::default();
            b.admit(1024);
            let t = Instant::now();
            assert_eq!(b.opening_decision(t, &wave(1, 0, 0, 0), || active), None);
            assert_eq!(b.decide(t, &wave(1, 0, 0, 0)), Decision::Admit);
            assert_eq!(b.opening_decision(t, &wave(2, 0, 0, 0), || panic!()), None);
            assert_eq!(b.decide(t, &wave(2, 0, 0, 0)), Decision::Wait);
            assert_eq!(
                b.decide(t + Duration::from_millis(12), &wave(2, 0, 0, 0)),
                Decision::Admit
            );
        }
    }

    #[test]
    fn small_hint_below_admission_count_does_not_start_a_window() {
        for active in 2..BLOCK_BATCH {
            let mut b = Burst::default();
            b.admit(1024);
            let sizes = wave(1, active, 0, 0);
            assert_eq!(
                b.opening_decision(Instant::now(), &sizes, || Some(active as u64)),
                None
            );
        }
    }

    #[test]
    fn small_arrivals_and_bootstraps_share_the_original_start() {
        let t = Instant::now();
        for active in 2..BLOCK_BATCH {
            for ready in 1..active {
                let mut b = Burst::default();
                b.admit(1024);
                let first = wave(ready, 0, 0, 0);
                assert_eq!(
                    b.opening_decision(t, &first, || Some(active as u64)),
                    Some(Decision::Wait)
                );
                let pending = wave(ready, active - ready, 0, 0);
                assert_eq!(
                    b.opening_decision(t + Duration::from_millis(11), &pending, || panic!()),
                    Some(Decision::Wait)
                );
                assert_eq!(
                    b.decide(t + Duration::from_millis(23), &pending),
                    Decision::Wait
                );
                assert_eq!(
                    b.decide(t + SMALL_BOOTSTRAP_LIMIT, &pending),
                    Decision::Admit
                );
            }
        }
    }

    #[test]
    fn small_arrivals_release_on_timeout_progress_or_cancellation() {
        for (next, ms) in [
            (wave(2, 0, 0, 0), 12),
            (wave(1, 0, 0, 0), 2),
            (wave(4, 0, 0, 0), 2),
            (wave(4, 1, 0, 0), 2),
            (wave(8, 0, 0, 0), 2),
        ] {
            let t = Instant::now();
            let mut b = Burst::default();
            b.admit(1024);
            assert_eq!(
                b.opening_decision(t, &wave(1, 0, 0, 0), || Some(4)),
                Some(Decision::Wait)
            );
            assert_eq!(
                b.decide(t + Duration::from_millis(1), &wave(2, 0, 0, 0)),
                Decision::Wait
            );
            assert_eq!(
                b.decide(t + Duration::from_millis(ms), &next),
                Decision::Admit
            );
        }
    }

    #[test]
    fn small_opening_growth_uses_the_original_deadline() {
        let t = Instant::now();
        for (current, limit) in [(8, PRESSURE_CHECK), (16, FIRST_BATCH_LIMIT)] {
            for arriving in [wave(1, 0, 0, 0), wave(3, 0, 0, 0), wave(5, 0, 0, 0)] {
                let mut b = Burst::default();
                b.admit(1024);
                let first = wave(1, 0, 0, 0);
                assert_eq!(
                    b.opening_decision(t, &first, || Some(3)),
                    Some(Decision::Wait)
                );
                assert_eq!(
                    b.opening_decision(t + Duration::from_millis(1), &first, || panic!()),
                    Some(Decision::Wait)
                );
                assert_eq!(
                    b.opening_decision(t + SMALL_ADMISSION_LIMIT, &arriving, || Some(current)),
                    Some(Decision::Wait)
                );
                assert_eq!(
                    b.opening_decision(
                        t + limit - Duration::from_millis(1),
                        &arriving,
                        || panic!()
                    ),
                    Some(Decision::Wait)
                );
                assert_eq!(
                    b.opening_decision(t + limit, &arriving, || None),
                    Some(Decision::Admit)
                );
            }
        }
    }

    #[test]
    fn small_opening_growth_needs_a_fresh_full_block() {
        let t = Instant::now();
        let first = wave(2, 0, 0, 0);
        for current in [None, Some(0), Some(3), Some(7)] {
            let mut b = Burst::default();
            b.admit(1024);
            assert_eq!(
                b.opening_decision(t, &first, || Some(4)),
                Some(Decision::Wait)
            );
            assert_eq!(
                b.opening_decision(t + SMALL_ADMISSION_LIMIT, &first, || current),
                Some(Decision::Admit)
            );
        }
        for (elapsed, next) in [
            (PRESSURE_CHECK, wave(2, 0, 0, 0)),
            (SMALL_ADMISSION_LIMIT, wave(1, 0, 0, 0)),
            (SMALL_ADMISSION_LIMIT, wave(8, 0, 0, 0)),
        ] {
            let mut b = Burst::default();
            b.admit(1024);
            assert_eq!(
                b.opening_decision(t, &first, || Some(4)),
                Some(Decision::Wait)
            );
            assert_eq!(
                b.opening_decision(t + elapsed, &next, || panic!()),
                Some(Decision::Admit)
            );
        }
    }

    #[test]
    fn small_opening_growth_releases_the_first_full_ready_batch() {
        let t = Instant::now();
        let mut b = Burst::default();
        b.admit(1024);
        assert_eq!(
            b.opening_decision(t, &wave(1, 0, 0, 0), || Some(2)),
            Some(Decision::Wait)
        );
        assert_eq!(
            b.opening_decision(t + Duration::from_millis(2), &wave(2, 0, 0, 0), || Some(16)),
            Some(Decision::Wait)
        );
        assert_eq!(
            b.opening_decision(t + Duration::from_millis(3), &wave(8, 0, 0, 0), || panic!()),
            Some(Decision::Admit)
        );
    }

    #[test]
    fn small_group_releases_as_soon_as_its_own_bootstraps_finish() {
        let t = Instant::now();
        for n in 2..BLOCK_BATCH {
            let mut b = Burst::default();
            b.admit(1024);
            let full = wave(n, 0, 0, 0);
            assert_eq!(
                b.opening_decision(t, &full, || Some(n as u64)),
                Some(Decision::Admit)
            );
            for (next, ms) in [
                (full, 16),
                (wave(1, n - 1, 0, 0), 24),
                (wave(1, 0, 0, 0), 1),
                (wave(2, n - 1, 0, 0), 2),
            ] {
                b.decide(t, &wave(0, 0, 0, 0));
                b.admit(1024);
                let pending = wave(1, n - 1, 0, 0);
                assert_eq!(
                    b.opening_decision(t, &pending, || Some(n as u64)),
                    Some(Decision::Wait)
                );
                assert_eq!(
                    b.decide(t + Duration::from_millis(ms - 1), &pending),
                    Decision::Wait
                );
                assert_eq!(
                    b.decide(t + Duration::from_millis(ms), &next),
                    Decision::Admit
                );
            }
        }
    }

    #[test]
    fn opening_stops_at_eight_or_one_deadline_across_arrivals() {
        for (active, ms) in [(8, 36), (15, 36), (16, 96), (32, 96)] {
            let mut b = Burst::default();
            b.admit(1024);
            let t = Instant::now();
            assert_eq!(b.opening_decision(t, &wave(0, 1, 0, 0), || panic!()), None);
            assert_eq!(
                b.opening_decision(t, &wave(1, 0, 0, 0), || Some(active)),
                Some(Decision::Wait)
            );
            assert_eq!(
                b.decide(t + Duration::from_millis(ms - 1), &wave(7, 2, 0, 0)),
                Decision::Wait
            );
            assert_eq!(
                b.decide(t + Duration::from_millis(ms), &wave(6, 1, 0, 0)),
                Decision::Admit
            );
            b.forwarded(BLOCK_BATCH);
            b.decide(t, &wave(0, 0, 0, 6));
            b.admit(1024);
            assert_eq!(b.opening_decision(t, &wave(1, 0, 0, 0), || panic!()), None);
            b.decide(t, &wave(0, 0, 0, 0));
            b.admit(1024);
            assert_eq!(
                b.opening_decision(t, &wave(1, 0, 0, 0), || Some(active)),
                Some(Decision::Wait)
            );
            assert_eq!(
                b.decide(t + Duration::from_millis(4), &wave(8, 4, 0, 0)),
                Decision::Admit
            );
        }
    }

    #[test]
    fn opening_rechecks_once_and_still_uses_the_first_deadline() {
        for (pressure, pending) in [(Some(9), 0), (Some(15), 1), (Some(24), 0), (None, 7)] {
            let mut b = Burst::default();
            b.admit(1024);
            let t = Instant::now();
            let first = wave(1, 0, 0, 0);
            assert_eq!(
                b.opening_decision(t, &first, || Some(8)),
                Some(Decision::Wait)
            );
            let next = wave(1, pending, 0, 0);
            assert_eq!(
                b.opening_decision(t + PRESSURE_CHECK, &next, || pressure),
                Some(Decision::Wait)
            );
            assert_eq!(
                b.opening_decision(t + Duration::from_millis(89), &next, || panic!()),
                Some(Decision::Wait)
            );
            assert_eq!(
                b.opening_decision(t + FIRST_BATCH_LIMIT, &next, || panic!()),
                Some(Decision::Admit)
            );
        }
    }

    #[test]
    fn opening_excess_requires_fresh_demand_and_never_holds_a_full_block() {
        for current in [None, Some(0), Some(7), Some(8), Some(9), Some(15)] {
            let mut b = Burst::default();
            b.admit(1024);
            let t = Instant::now();
            let first = wave(1, 0, 0, 0);
            assert_eq!(
                b.opening_decision(t, &first, || Some(9)),
                Some(Decision::Wait)
            );
            let result = b.opening_decision(t + PRESSURE_CHECK, &first, || current);
            if current.unwrap_or(0) <= 8 {
                assert_eq!(result, Some(Decision::Admit));
            } else {
                assert_eq!(result, Some(Decision::Wait));
                assert_eq!(
                    b.opening_decision(t + PRESSURE_CHECK, &wave(8, 0, 0, 0), || panic!()),
                    Some(Decision::Admit)
                );
            }
        }
    }

    #[test]
    fn opening_yields_to_mixed_prompts_cancellation_and_handoff() {
        for (size, decision) in [
            (wave(0, 0, 0, 0), Decision::Admit),
            (wave(5, 0, 8, 0), Decision::Handoff),
        ] {
            let mut b = Burst::default();
            b.admit(1024);
            let t = Instant::now();
            b.opening_decision(t, &wave(1, 0, 0, 0), || Some(32));
            assert_eq!(b.decide(t, &size), decision);
            b.admit(513);
            assert_eq!(b.decide(t, &wave(2, 0, 0, 0)), Decision::Admit);
        }
    }

    #[test]
    fn snapshot_requires_a_fresh_complete_record() {
        let path = std::env::temp_dir().join(format!("ts-prefill-{}.active", std::process::id()));
        let mut data = Vec::from((MAX_HINT_AGE_NS + 1).to_le_bytes());
        data.extend_from_slice(&32u64.to_le_bytes());
        std::fs::write(&path, &data).unwrap();
        assert_eq!(read_active(&path, || MAX_HINT_AGE_NS + 2), Some(32));
        assert_eq!(read_active(&path, || MAX_HINT_AGE_NS), None);
        assert_eq!(read_active(&path, || 2 * MAX_HINT_AGE_NS + 2), None);
        std::fs::write(&path, &data[..10]).unwrap();
        assert_eq!(read_active(&path, || MAX_HINT_AGE_NS + 2), None);
        std::fs::remove_file(&path).unwrap();
        assert_eq!(read_active(&path, || MAX_HINT_AGE_NS + 2), None);
    }

    #[test]
    fn freshness_clock_follows_the_pressure_read() {
        let path = std::env::temp_dir().join(format!("ts-burst-{}.active", std::process::id()));
        let snapshot =
            |timestamp: u64, active: u64| [timestamp.to_le_bytes(), active.to_le_bytes()].concat();
        std::fs::write(&path, snapshot(100, 8)).unwrap();
        let first = read_active(&path, || {
            // This concurrent update belongs to the next sample. Reading
            // the clock too soon would instead see a timestamp of 102.
            std::fs::write(&path, snapshot(102, 16)).unwrap();
            101
        });
        assert_eq!(first, Some(8));
        assert_eq!(read_active(&path, || 101), None);
        assert_eq!(read_active(&path, || 102), Some(16));
        assert_eq!(read_active(&path, || 102 + MAX_HINT_AGE_NS), Some(16));
        assert_eq!(read_active(&path, || 103 + MAX_HINT_AGE_NS), None);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn a_pinned_wave_sends_then_coalesces_partial_acks() {
        let mut b = Burst::default();
        b.admit(1024);
        let t = Instant::now();
        assert_eq!(b.decide(t, &wave(1, 30, 1, 0)), Decision::Handoff);
        assert_eq!(b.decide(t, &wave(22, 0, 0, 1)), Decision::Wait);
        assert_eq!(b.decide(t, &wave(22, 0, 0, 0)), Decision::Admit);
        assert_eq!(b.decide(t, &wave(14, 0, 8, 0)), Decision::Handoff);
        assert_eq!(b.decide(t, &wave(14, 0, 0, 2)), Decision::Wait);
        assert_eq!(b.decide(t, &wave(14, 0, 0, 0)), Decision::Admit);
    }

    #[test]
    fn slow_slot_drain_has_one_deadline_across_partial_acks() {
        let mut b = Burst::default();
        b.admit(1024);
        let t = Instant::now();
        assert_eq!(b.decide(t, &wave(12, 0, 7, 0)), Decision::Handoff);
        let later = t + Duration::from_millis(3);
        assert_eq!(b.decide(later, &wave(15, 0, 0, 4)), Decision::Wait);
        assert_eq!(
            b.decide(t + FULL_SLOT_BUDGET, &wave(16, 0, 0, 1)),
            Decision::Admit
        );
        assert_eq!(
            b.decide(
                t + FULL_SLOT_BUDGET + Duration::from_millis(1),
                &wave(17, 0, 0, 1)
            ),
            Decision::Admit
        );
    }

    #[test]
    fn slot_deadline_starts_at_submission_and_expires_only_for_that_batch() {
        let mut b = Burst::default();
        b.admit(1024);
        let t = Instant::now();
        assert_eq!(b.decide(t, &wave(8, 0, 8, 0)), Decision::Handoff);
        let sent = t + Duration::from_millis(2);
        b.sent(sent);
        assert_eq!(b.decide(t + SLOT_BUDGET, &wave(8, 0, 0, 4)), Decision::Wait);
        assert_eq!(
            b.decide(sent + SLOT_BUDGET, &wave(8, 0, 0, 3)),
            Decision::Wait
        );
        assert_eq!(
            b.decide(sent + FULL_SLOT_BUDGET, &wave(8, 0, 0, 3)),
            Decision::Admit
        );
        b.forwarded(BLOCK_BATCH);
        let next = t + Duration::from_millis(120);
        assert_eq!(b.decide(next, &wave(9, 0, 5, 0)), Decision::Handoff);
        b.sent(next);
        assert_eq!(b.decide(next, &wave(9, 0, 0, 3)), Decision::Wait);
    }

    #[test]
    fn partial_ready_group_keeps_short_slot_deadline() {
        let mut b = Burst::default();
        b.admit(1024);
        let t = Instant::now();
        b.sent(t);
        assert_eq!(b.decide(t, &wave(4, 0, 6, 0)), Decision::Handoff);
        assert_eq!(
            b.decide(t + SLOT_BUDGET, &wave(4, 0, 6, 0)),
            Decision::Admit
        );
    }

    #[test]
    fn bypass_when_slots_suffice_or_a_chunk_must_progress() {
        let t = Instant::now();
        let mut b = Burst::default();
        b.admit(1024);
        assert_eq!(b.decide(t, &wave(5, 0, 3, 0)), Decision::Admit);
        assert_eq!(b.decide(t, &wave(1, 0, 8, 0)), Decision::Admit);
        let mut chunk = wave(12, 0, 4, 0);
        chunk.prefill_inflight = 3;
        assert_eq!(b.decide(t, &chunk), Decision::Admit);
        assert_eq!(b.decide(t, &wave(12, 0, 4, 0)), Decision::Handoff);
        b.admit(256);
        assert_eq!(b.decide(t, &wave(12, 0, 4, 0)), Decision::Admit);
    }

    #[test]
    fn singleton_and_small_groups() {
        let t = Instant::now();
        let mut b = Burst::default();
        assert!(!b.hold(t, 0, 1));
        assert!(b.hold(t, 1, 0));
        assert!(!b.hold(t + Duration::from_millis(2), 1, 0));
        assert!(b.hold(t, 2, 0));
        assert!(!b.hold(t + Duration::from_millis(24), 3, 0));
    }
    #[test]
    fn delayed_wave_and_partial_flush() {
        let mut b = Burst::default();
        let t = Instant::now();
        assert!(b.hold(t, 2, 1));
        assert!(b.hold(t + Duration::from_millis(20), 6, 0));
        assert!(b.hold(t + Duration::from_millis(52), 6, 0));
        assert!(b.hold(t + Duration::from_millis(55), 21, 5));
        assert!(!b.hold(t + Duration::from_millis(69), 32, 0));
        assert!(b.hold(t, 8, 0));
        assert!(!b.hold(t + Duration::from_millis(42), 8, 0));
    }
    #[test]
    fn full_group_then_tail() {
        let mut b = Burst::default();
        let t = Instant::now();
        assert!(b.hold(t, 1, 12));
        assert!(b.hold(t + Duration::from_millis(26), 24, 8));
        assert!(!b.hold(t + Duration::from_millis(30), 32, 32));
        assert!(!b.hold(t + Duration::from_millis(510), 32, 0));
        assert!(!b.hold(t + Duration::from_millis(520), 0, 0));
    }
    #[test]
    fn cancellation_and_deadline() {
        let mut b = Burst::default();
        let t = Instant::now();
        assert!(b.hold(t, 2, 30));
        assert!(b.hold(t + Duration::from_millis(70), 31, 0));
        assert!(!b.hold(t + Duration::from_millis(112), 31, 0));
        assert!(b.hold(t, 2, 30));
        assert!(!b.hold(t + Duration::from_millis(140), 30, 1));
        assert!(b.hold(t, 1, 5));
        assert!(!b.hold(t, 0, 0));
        assert!(b.hold(t + Duration::from_millis(200), 1, 5));
    }
    #[test]
    fn long_input_never_waits() {
        let t = Instant::now();
        let mut b = Burst::default();
        b.admit(256);
        assert!(b.hold(t, 2, 10));
        b.admit(8192);
        assert!(!b.hold(t, 3, 10));
        assert!(!b.hold(t, 0, 0));
        assert!(b.hold(t, 1, 10));
    }

    #[test]
    fn first_batch_handoff_coalesces_the_ready_tail() {
        let t = Instant::now();
        for tail in [1, 4, 5, 7, 10, 31] {
            let mut b = Burst::default();
            assert!(!b.defer(t, 32 + tail, 0, 0, 0, 0));
            assert!(b.defer(t, tail, 32 - tail, 32, 0, 32));
            assert!(b.defer(t + Duration::from_millis(3), 31, 1, 32, 0, 32));
            assert!(!b.defer(t + Duration::from_millis(4), 32, 0, 32, 0, 32));
            assert!(!b.defer(t + Duration::from_millis(5), 0, 0, 32, 0, 32));
        }
    }

    #[test]
    fn handoff_deadline_does_not_slide_with_bootstraps() {
        let t = Instant::now();
        let mut b = Burst::default();
        assert!(b.defer(t, 1, 0, 32, 3, 35));
        assert!(b.defer(t + Duration::from_millis(7), 7, 24, 32, 3, 35));
        assert!(!b.defer(t + Duration::from_millis(8), 21, 10, 32, 3, 35));
        assert!(b.defer(t + Duration::from_millis(9), 1, 0, 0, 0, 0));
    }

    #[test]
    fn handoff_requires_only_completed_short_prompts_and_ready_work() {
        let t = Instant::now();
        let mut b = Burst::default();
        assert!(!b.defer(t, 0, 32, 32, 0, 32));
        assert!(!b.defer(t, 1, 31, 32, 0, 31));
        assert!(!b.defer(t, 1, 31, 32, 1, 32));
        assert!(!b.defer(t, 1, 31, 31, 0, 31));
        assert!(b.defer(t, 7, 25, 32, 0, 32));
        b.admit(513);
        assert!(!b.defer(t, 7, 25, 32, 0, 32));
        assert!(!b.defer(t, 0, 0, 32, 0, 32));
        assert!(b.defer(t, 7, 25, 32, 0, 32));
    }

    #[test]
    fn one_k_deadline_covers_admissions_and_bootstraps() {
        let t = Instant::now();
        let mut b = Burst::default();
        b.admit(1024);
        assert!(!b.defer(t, 1, 0, 0, 0, 0));
        assert!(b.defer(t, 1, 6, 0, 0, 0));
        assert!(b.defer(t, 1, 7, 0, 0, 0));
        assert!(b.defer(t + Duration::from_millis(7), 6, 2, 0, 0, 0));
        assert!(b.defer(t + Duration::from_millis(12), 7, 1, 0, 0, 0));
        assert!(!b.defer(t + Duration::from_millis(36), 7, 1, 0, 0, 0));
        assert!(!b.defer(t, 8, 1, 0, 0, 0));
        assert!(!b.defer(t, 1, 7, 32, 0, 32));
    }

    #[test]
    fn deep_partial_receives_only_until_the_next_block_is_ready() {
        let mut b = Burst::default();
        b.admit(1024);
        assert!(!b.reserve_tail(&wave(2, 7, 0, 0), || panic!()));
        assert!(b.reserve_tail(&wave(1, 8, 0, 0), || panic!()));
        assert!(!b.tail_ready(7));
        assert!(b.tail_ready(8));
        assert!(!b.reserve_tail(&wave(2, 20, 1, 0), || panic!()));
        assert!(b.reserve_tail(&wave(2, 14, 0, 0), || panic!()));
        b.forwarded(2);
        assert!(!b.tail_ready(7));
        assert!(b.tail_ready(8));
        assert!(b.reserve_tail(&wave(8, 12, 0, 0), || panic!()));
        b.forwarded(8);
        assert!(!b.reserve_tail(&wave(16, 20, 0, 0), || panic!()));
        assert!(!b.reserve_tail(&wave(9, 7, 0, 0), || panic!()));
        b.admit(512);
        assert!(!b.reserve_tail(&wave(3, 24, 0, 0), || panic!()));
    }

    #[test]
    fn deep_refill_polls_once_and_reuses_the_original_deadline() {
        let t = Instant::now();
        for (initial, next, limit) in [
            (1, 1, REFILL_LIMIT),
            (1, 2, DEEP_LIMIT),
            (2, 2, DEEP_PROBE),
            (2, 3, DEEP_LIMIT),
            (6, 6, DEEP_LIMIT),
        ] {
            let mut b = Burst::default();
            b.admit(1024);
            b.forwarded(2);
            let first = wave(initial, 21, 0, 0);
            let later = wave(next, 20, 0, 0);
            assert_eq!(b.followup(t, &first, || panic!()), None);
            assert_eq!(b.decide(t, &first), Decision::Wait);
            assert_eq!(
                b.decide(t + limit - Duration::from_micros(1), &later),
                Decision::Wait
            );
            assert_eq!(b.decide(t + limit, &later), Decision::Wait);
            assert_eq!(b.decide(t + limit, &later), Decision::Admit);
            b.forwarded(next);
            assert_eq!(b.decide(t + limit, &wave(8, 16, 0, 0)), Decision::Admit);
        }
    }

    #[test]
    fn pipeline_holds_only_a_complete_uncached_plan_of_the_voted_width() {
        for rows in [2, 8] {
            let length = (PREFILL_TOKENS / rows) as i32;
            let vote = Decision::Pipeline(rows);
            let mut batch = ForwardBatchView {
                request_ids: (0..rows).map(|i| i.to_string()).collect(),
                request_pool_indices: (0..rows as i32).collect(),
                input_lengths: vec![length; rows],
                prefill_lengths: vec![length; rows],
                extend_prefix_lens: vec![0; rows],
                extend_replay_lens: vec![0; rows],
                num_extends: rows,
            };
            assert!(vote.holds(&batch, None));
            assert!(!Decision::Admit.holds(&batch, None));
            let other = if rows == 2 { 8 } else { 2 };
            assert!(!Decision::Pipeline(other).holds(&batch, None));
            batch.extend_replay_lens[0] = 1;
            assert!(!vote.holds(&batch, None));
            batch.extend_replay_lens[0] = 0;
            batch.extend_prefix_lens[1] = 64;
            assert!(!vote.holds(&batch, None));
            batch.extend_prefix_lens[1] = 0;
            batch.prefill_lengths[0] += 1;
            assert!(!vote.holds(&batch, None));
            batch.prefill_lengths[0] = length;
            batch.input_lengths[1] -= 1;
            assert!(!vote.holds(&batch, None));
            batch.input_lengths[1] = length;
            batch.num_extends -= 1;
            assert!(!vote.holds(&batch, None));
        }
    }

    fn chunk(prefix: i32, total: i32) -> ForwardBatchView {
        ForwardBatchView {
            request_ids: vec!["chain".into()],
            request_pool_indices: vec![2],
            input_lengths: vec![8192],
            prefill_lengths: vec![total],
            extend_prefix_lens: vec![prefix],
            extend_replay_lens: vec![0],
            num_extends: 1,
        }
    }

    #[test]
    fn chunk_vote_needs_a_solo_prompt_and_a_real_successor() {
        let mut s = wave(1, 0, 0, 0);
        s.pending_prefill_tokens = 8192;
        assert!(!single_prompt(&s, None));
        s.pending_prefill_tokens += 1;
        assert!(single_prompt(&s, None));
        s.bootstrapping = 1;
        assert!(!single_prompt(&s, None));
        s.bootstrapping = 0;
        s.waiting = 2;
        assert!(!single_prompt(&s, None));
        let first = chunk(0, 8193);
        s.waiting = 0;
        s.prefilling = 1;
        s.allocated_request_slots = 1;
        s.pending_prefill_tokens = 1;
        assert!(single_prompt(&s, Some(&first)));
        s.retracted = 1;
        assert!(!single_prompt(&s, Some(&first)));
        s.retracted = 0;
        s.pending_prefill_tokens = 0;
        assert!(!single_prompt(&s, Some(&first)));
    }

    #[test]
    fn single_prompt_holds_only_consecutive_cold_nonfinal_chunks() {
        let vote = Decision::Pipeline(1);
        let first = chunk(0, 24576);
        let mut second = chunk(8192, 24576);
        let last = chunk(16384, 24576);
        assert!(vote.holds(&first, None));
        assert!(vote.holds(&second, Some(&first)));
        assert!(!vote.holds(&second, None)); // cached prefix at admission
        assert!(!vote.holds(&last, Some(&second)));
        assert!(!vote.holds(&chunk(0, 8192), None));
        assert!(!vote.holds(&chunk(16384, 32768), Some(&chunk(0, 32768))));
        second.request_pool_indices[0] = 3;
        assert!(!vote.holds(&second, Some(&first)));
        second.request_pool_indices[0] = 2;
        second.request_ids[0] = "replacement".into();
        assert!(!vote.holds(&second, Some(&first)));
        let mut replay = chunk(0, 16384);
        replay.extend_replay_lens[0] = 128;
        assert!(!vote.holds(&replay, None));
        replay.extend_replay_lens[0] = 0;
        replay.input_lengths[0] -= 1;
        assert!(!vote.holds(&replay, None));
        assert!(!vote.holds(&chunk(i32::MAX - 1, i32::MAX), None));
    }

    #[test]
    fn pipeline_4k_requires_two_full_pairs_and_never_delays_a_partial() {
        let mut b = Burst::default();
        b.admit(4096);
        let mut s = wave(3, 5, 0, 0);
        assert_eq!(b.pipeline_decision(&s, false), None);
        assert_eq!(b.decide(Instant::now(), &s), Decision::Admit);
        s.waiting = 4;
        s.free_request_slots = 5;
        assert_eq!(b.pipeline_decision(&s, false), None);
        s.free_request_slots = 6;
        assert_eq!(b.pipeline_decision(&s, false), Some(Decision::Pipeline(2)));
        s = wave(2, 0, 2, 2);
        s.free_request_slots = 2;
        assert_eq!(b.pipeline_decision(&s, true), Some(Decision::Pipeline(2)));
        s.free_request_slots = 1;
        assert_eq!(b.pipeline_decision(&s, true), Some(Decision::Handoff));
        s = wave(1, 5, 2, 0);
        assert_eq!(b.pipeline_decision(&s, true), Some(Decision::Handoff));
        assert_eq!(b.pipeline_decision(&s, false), None);
        assert_eq!(b.decide(Instant::now(), &s), Decision::Admit);
        s = wave(16, 0, 0, 0);
        s.free_request_slots = 24;
        s.retracted = 1;
        assert_eq!(b.pipeline_decision(&s, true), Some(Decision::Handoff));
        s.retracted = 0;
        b.admit(1024);
        assert_eq!(b.pipeline_decision(&s, false), None);
        assert_eq!(b.pipeline_decision(&s, true), Some(Decision::Handoff));
        b.hold(Instant::now(), 0, 0);
        b.admit(1024);
        assert_eq!(b.pipeline_decision(&s, false), Some(Decision::Pipeline(8)));
    }

    #[test]
    fn pipeline_uses_disjoint_slots_and_drains_without_a_successor() {
        let mut b = Burst::default();
        b.admit(1024);
        let mut s = wave(16, 0, 0, 0);
        assert_eq!(b.pipeline_decision(&s, false), None);
        s.free_request_slots = 24;
        assert_eq!(b.pipeline_decision(&s, false), Some(Decision::Pipeline(8)));
        s.waiting = 15;
        assert_eq!(b.pipeline_decision(&s, false), None);
        s.waiting = 8;
        s.allocated_request_slots = 16;
        s.free_request_slots = 8;
        assert_eq!(b.pipeline_decision(&s, true), Some(Decision::Pipeline(8)));
        s.waiting = 7;
        s.bootstrapping = 20;
        assert_eq!(b.pipeline_decision(&s, true), Some(Decision::Handoff));
        s.waiting = 16;
        s.free_request_slots = 7;
        s.allocated_request_slots = 17;
        assert_eq!(b.pipeline_decision(&s, true), Some(Decision::Handoff));
        s.free_request_slots = 24;
        s.allocated_request_slots = 0;
        s.retracted = 1;
        assert_eq!(b.pipeline_decision(&s, true), Some(Decision::Handoff));
        s.retracted = 0;
        b.admit(512);
        assert_eq!(b.pipeline_decision(&s, false), None);
        assert_eq!(b.pipeline_decision(&s, true), Some(Decision::Handoff));
    }

    #[test]
    fn pipeline_extra_slots_do_not_split_an_admitted_refill_at_handoff() {
        let mut burst = Burst::default();
        burst.admit(1024);
        for ready in 1..BLOCK_BATCH {
            let mut s = wave(ready, BLOCK_BATCH - ready, BLOCK_BATCH, 0);
            s.free_request_slots = 2 * BLOCK_BATCH;
            assert_eq!(burst.pipeline_decision(&s, false), Some(Decision::Handoff));
            s.bootstrapping -= 1;
            assert_eq!(burst.pipeline_decision(&s, false), None);
            s.bootstrapping += 1;
            s.prefill_inflight -= 1;
            assert_eq!(burst.pipeline_decision(&s, false), None);
            s.prefill_inflight += 1;
            s.prefilling = 0;
            s.decoding = BLOCK_BATCH;
            assert_eq!(burst.pipeline_decision(&s, false), None);
            s.waiting = BLOCK_BATCH;
            s.bootstrapping = 0;
            assert_eq!(burst.pipeline_decision(&s, false), None);
        }
    }

    #[test]
    fn deep_singleton_releases_on_growth_or_loss_of_backlog() {
        let t = Instant::now();
        for (ready, pending) in [(2, 18), (1, 7)] {
            let mut b = Burst::default();
            b.admit(1024);
            b.forwarded(BLOCK_BATCH);
            let sparse = wave(1, 19, 0, 0);
            let later = wave(ready, pending, 0, 0);
            assert_eq!(b.decide(t, &sparse), Decision::Wait);
            assert_eq!(b.decide(t + DEEP_PROBE, &sparse), Decision::Wait);
            assert_eq!(b.decide(t + DEEP_LIMIT, &sparse), Decision::Wait);
            assert_eq!(b.decide(t + PRESSURE_CHECK, &later), Decision::Wait);
            assert_eq!(b.decide(t + PRESSURE_CHECK, &later), Decision::Admit);
            b.forwarded(ready);
            assert_eq!(
                b.decide(t + PRESSURE_CHECK, &wave(1, 0, 0, 0)),
                Decision::Admit
            );
        }
    }

    #[test]
    fn deep_followup_hands_off_kv_and_does_not_restart_after_cancellation() {
        let t = Instant::now();
        let mut b = Burst::default();
        b.admit(1024);
        b.forwarded(2);
        assert_eq!(
            b.followup(t, &wave(3, 16, 2, 0), || panic!()),
            Some(Decision::Handoff)
        );
        assert_eq!(b.followup(t, &wave(3, 16, 0, 2), || panic!()), None);
        assert_eq!(b.decide(t, &wave(3, 16, 0, 0)), Decision::Wait);
        assert_eq!(b.decide(t + DEEP_PROBE, &wave(3, 6, 0, 0)), Decision::Wait);
        assert_eq!(b.decide(t + DEEP_PROBE, &wave(3, 6, 0, 0)), Decision::Admit);
        b.forwarded(3);
        assert_eq!(b.decide(t + DEEP_PROBE, &wave(1, 0, 0, 0)), Decision::Admit);
    }

    #[test]
    fn sparse_refill_polls_before_committing_a_split() {
        let t = Instant::now();
        let mut b = Burst::default();
        b.admit(1024);
        b.forwarded(BLOCK_BATCH);
        let sparse = wave(1, 7, 0, 0);
        assert_eq!(b.decide(t, &sparse), Decision::Wait);
        assert_eq!(b.decide(t + PRESSURE_CHECK, &sparse), Decision::Wait);
        // Replicated poll/advance can deliver the rest at the very last tick.
        assert_eq!(b.decide(t + REFILL_LIMIT, &sparse), Decision::Wait);
        assert_eq!(
            b.decide(t + REFILL_LIMIT, &wave(8, 0, 0, 0)),
            Decision::Admit
        );
        b.forwarded(BLOCK_BATCH);
        let again = t + Duration::from_millis(150);
        assert_eq!(b.decide(again, &sparse), Decision::Wait);
        assert_eq!(b.decide(again + REFILL_LIMIT, &sparse), Decision::Wait);
        assert_eq!(b.decide(again + REFILL_LIMIT, &sparse), Decision::Admit);
    }

    #[test]
    fn refill_growth_never_restarts_the_budget() {
        let t = Instant::now();
        let mut b = Burst::default();
        b.admit(1024);
        b.forwarded(BLOCK_BATCH);
        assert_eq!(b.decide(t, &wave(1, 7, 0, 0)), Decision::Wait);
        let later = t + PRESSURE_CHECK;
        assert_eq!(b.decide(later, &wave(5, 3, 0, 0)), Decision::Wait);
        assert_eq!(b.decide(later, &wave(7, 1, 0, 0)), Decision::Admit);
        b.forwarded(7);
        assert_eq!(b.decide(later, &wave(1, 0, 0, 0)), Decision::Admit);
        assert_eq!(b.decide(later, &wave(2, 6, 0, 0)), Decision::Wait);
        assert_eq!(b.decide(later, &wave(1, 0, 0, 0)), Decision::Admit);
        b.admit(4096);
        assert_eq!(b.decide(later, &wave(1, 7, 0, 0)), Decision::Admit);
    }

    #[test]
    fn refill_releases_on_completion_or_cancellation() {
        for ready in [7, 8] {
            let mut b = Burst::default();
            b.admit(1024);
            b.forwarded(BLOCK_BATCH);
            let t = Instant::now();
            assert_eq!(b.decide(t, &wave(3, 5, 0, 0)), Decision::Wait);
            let later = t + Duration::from_millis(19);
            assert_eq!(b.decide(later, &wave(7, 1, 0, 0)), Decision::Wait);
            assert_eq!(b.decide(later, &wave(ready, 0, 0, 0)), Decision::Admit);
        }
    }

    #[test]
    fn mixed_and_cancelled_waves_do_not_hold() {
        let t = Instant::now();
        let mut b = Burst::default();
        b.admit(1024);
        assert!(b.defer(t, 2, 6, 0, 0, 0));
        assert!(!b.defer(t, 1, 0, 0, 0, 0));
        b.admit(256);
        assert!(!b.defer(t, 2, 6, 0, 0, 0));
        assert!(!b.defer(t, 0, 0, 0, 0, 0));
        b.admit(256);
        assert!(b.defer(t, 2, 6, 0, 0, 0));
        b.admit(1024);
        assert!(!b.defer(t, 2, 6, 0, 0, 0));
    }

    #[test]
    fn frontend_gap_tolerance_is_bounded_and_specific() {
        let t = Instant::now();
        for (tokens, count, deadline) in [
            (256, 4, 72),
            (256, 11, 72),
            (256, 16, 72),
            (256, 17, 42),
            (512, 11, 42),
        ] {
            let mut b = Burst::default();
            b.admit(tokens);
            assert!(b.hold(t, count, 0));
            assert!(b.hold(t + Duration::from_millis(deadline - 1), count, 0));
            assert!(!b.hold(t + Duration::from_millis(deadline), count, 0));
        }
    }

    #[test]
    fn staggered_short_wave_reaches_full_batch_before_the_hard_stop() {
        let t = Instant::now();
        let mut b = Burst::default();
        b.admit(256);
        for (ms, count) in [(0, 1), (12, 6), (71, 17), (138, 17), (141, 27), (166, 31)] {
            assert!(b.hold(t + Duration::from_millis(ms), count, 0));
        }
        assert!(!b.hold(t + Duration::from_millis(169), 32, 0));
    }

    #[test]
    fn late_growth_does_not_slide_the_deadline_or_survive_a_drain() {
        let t = Instant::now();
        for (tokens, count, limit) in [(256, 27, 180), (256, 16, 140), (512, 27, 140)] {
            let mut b = Burst::default();
            b.admit(tokens);
            assert!(b.hold(t, 2, 4));
            assert!(b.hold(t + Duration::from_millis(56), count - 2, 1));
            assert!(b.hold(t + Duration::from_millis(limit - 1), count - 2, 1));
            assert!(!b.hold(t + Duration::from_millis(limit), count - 1, 1));
            assert!(!b.hold(t + Duration::from_millis(limit), 0, 0));
            b.admit(tokens);
            assert!(b.hold(t + Duration::from_millis(200), 27, 0));
            assert!(!b.hold(t + Duration::from_millis(242), 27, 0));
        }
    }

    #[test]
    fn one_k_partial_wave_without_pending_bootstraps_has_a_deadline() {
        let t = Instant::now();
        let mut b = Burst::default();
        b.admit(1024);
        assert!(!b.defer(t, 0, 2, 0, 0, 0));
        assert!(b.defer(t, 2, 0, 0, 0, 0));
        assert!(b.defer(t + Duration::from_millis(11), 5, 0, 0, 0, 0));
        assert!(!b.defer(t + Duration::from_millis(12), 6, 0, 0, 0, 0));
        assert!(!b.defer(t, 1, 1, 1, 0, 0));
    }
}
