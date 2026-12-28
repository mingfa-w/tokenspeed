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
use std::time::{Duration, Instant};

use ts_scheduler::SchedulerSizes;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Decision {
    Admit,
    Handoff,
    Wait,
}

const BLOCK_BATCH: usize = 8;
const SLOT_BUDGET: Duration = Duration::from_millis(4);
const FULL_BATCH: usize = 32;
const HANDOFF_BUDGET: Duration = Duration::from_millis(8);

#[derive(Default)]
pub(super) struct Burst {
    since: Option<Instant>,
    draining_since: Option<Instant>,
    last_change: Option<(usize, Instant)>,
    cohort: Option<Cohort>,
}

#[derive(Clone, Copy, PartialEq)]
enum Cohort {
    Short256,
    Short,
    Block1024,
    Bypass,
}

impl Burst {
    pub(super) fn admit(&mut self, tokens: usize) {
        // Be conservative after a cancellation: only an empty queue resets
        // eligibility. A mix of short lengths keeps the original window.
        let incoming = match tokens {
            256 => Cohort::Short256,
            0..=512 => Cohort::Short,
            1024 => Cohort::Block1024,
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

    pub(super) fn forwarded(&mut self) {
        // A timeout can admit a partial forward without ever seeing an
        // empty pool. Its eventual handoff must get its own deadline.
        self.draining_since = None;
    }

    pub(super) fn decide(&mut self, now: Instant, sizes: &SchedulerSizes) -> Decision {
        let ready = sizes.waiting;
        let pending = sizes.bootstrapping;
        let target = (ready + pending).min(BLOCK_BATCH);
        // PrefillDone and Decoding still own slots until the KV ack. If
        // those slots would split this wave, send now, then poll through
        // partial acknowledgments under one non-sliding deadline.
        if self.cohort == Some(Cohort::Block1024)
            && target >= 2
            && target > sizes.free_request_slots
            && sizes.prefill_inflight > 0
            && sizes.prefill_inflight == sizes.prefilling + sizes.decoding
        {
            if now.duration_since(*self.draining_since.get_or_insert(now)) < SLOT_BUDGET {
                return if sizes.prefilling > 0 {
                    Decision::Handoff
                } else {
                    Decision::Wait
                };
            }
        } else if sizes.prefill_inflight == 0 {
            self.draining_since = None;
        }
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
            return self.hold(now, ready, pending);
        }
        // PrefillInflightSize on P counts PrefillDone plus Decoding.
        if prefilling == FULL_BATCH
            && prefill_inflight == prefilling + decoding
            && !matches!(self.cohort, Some(Cohort::Block1024 | Cohort::Bypass))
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
        if self.cohort == Some(Cohort::Block1024)
            && count >= 2
            && (1..BLOCK_BATCH).contains(&ready)
            && now.duration_since(*self.since.get_or_insert(now)) < Duration::from_millis(12)
        {
            return true;
        }
        if matches!(self.cohort, Some(Cohort::Block1024 | Cohort::Bypass)) || ready >= FULL_BATCH {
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
            b.decide(t + SLOT_BUDGET, &wave(16, 0, 0, 1)),
            Decision::Admit
        );
        assert_eq!(
            b.decide(t + Duration::from_millis(8), &wave(17, 0, 0, 1)),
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
            Decision::Admit
        );
        b.forwarded();
        let next = t + Duration::from_millis(120);
        assert_eq!(b.decide(next, &wave(9, 0, 5, 0)), Decision::Handoff);
        b.sent(next);
        assert_eq!(b.decide(next, &wave(9, 0, 0, 3)), Decision::Wait);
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
        assert!(!b.defer(t + Duration::from_millis(12), 7, 1, 0, 0, 0));
        assert!(!b.defer(t, 8, 1, 0, 0, 0));
        assert!(!b.defer(t, 1, 7, 32, 0, 32));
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
