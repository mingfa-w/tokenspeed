# Prefill delay: batching prefill work into rounds

A fused engine answers prefill and decode from one scheduling loop. Under
continuous traffic, a prompt that arrives while the engine decodes is admitted
on the very next round. That is the right default for a single replica, and
the wrong one for an attention-DP deployment:

* A round's forward costs the whole group `max` over its ranks: with
  attention DP every rank publishes its batch and joins the same collectives,
  so one rank extending a prompt lengthens the round for every rank.
* A rank whose batch carries prefill rows runs the extend path: eager, on the
  normal DeepEP legs (`use_deepep_low_latency` answers `all_decode_or_idle`
  for the group), and outside the decode CUDA graph. Every such round is a
  round the whole group does not spend decoding.
* A prefill that arrives alone is also a *small* prefill: it pays the fixed
  cost of an extend round (kernel launch, dispatch, graph switch) for one
  chunk instead of filling `max_scheduled_tokens`.

`--prefill-attempt-interval` and `--prefill-any-attempt-interval` add a gate:
the fused scheduler schedules no prefill work on most rounds and admits it in
**windows**, so several prompts (and several ranks' prompts) batch into the
same few rounds. The gate is the control-plane half of the mechanism; the
scheduler half is `Scheduler::PlanOptions::allow_prefill` and
`Scheduler::ProbePrefillGate`.

<a id="1-the-two-attempt-points"></a>
<a id="_1-the-two-attempt-points"></a>
## The two attempt points

The gate counts rounds since the last round that scheduled prefill work
(`rounds_since_prefill`). The following table shows when each attempt point
opens:

| Point | When | Opens when |
| --- | --- | --- |
| ANY | `rounds != 0 && rounds % any_interval == 0` | any rank wants prefill |
| ALL | `rounds % attempt_interval == 0` | every rank that would decode also wants prefill |

ANY wins when both fall on the same round. Every other round plans decode
only. A round that scheduled prefill resets the counter to 0, and round 0 is
an ALL point, so a burst drains in consecutive prefill rounds; it is the
scattered arrival that waits for a window.

`--prefill-single-round` makes a window one prefill round: round 0 is not an
ALL point while any rank has decode work, so a standing backlog does not
drain in consecutive prefill rounds and the next ALL point is
`attempt_interval` rounds later. Round 0 stays an ALL point when no rank
decodes, so an idle engine still admits at once; ANY points are unchanged.
The flag is off by default.

The two intervals are the whole policy:

* **ALL** is the throughput knob. Opening the gate costs the group a round on
  the extend path, so the ALL point opens it only when every rank that would
  otherwise decode has prefill work to put in that round: one rank's prefill
  never interrupts the others' decode alone.
* **ANY** is the latency bound. A rank whose prompt waits must not wait
  forever, so at least every `any_interval` rounds one rank's backlog is
  enough. It must be at least `attempt_interval`; otherwise the ALL points a
  burst relies on could never be reached twice in a row.

The interval gate applies to the fused role only. `ServerArgs` refuses the
intervals with a disaggregated launch. D receives its prompts remotely.
P can close local admission for one transfer round under the optional
short-prompt policy described below.

`ServerArgs.prefill_delay` returns `None` only when both intervals are unset
(and `--prefill-single-round` is off; the flag alone is refused).
An incomplete pair raises `ValueError` at the property as well as during
startup validation, including after programmatic configuration changes.

The gate also cannot be combined with `--prefill-decode-interval` (the local
policy for [fused prefill and decode scheduling](scheduler.md#33-fused--one-engine-everything-local)).
A local interval could close a rank's prefill after the group opens a window,
breaking alignment; the group gate could also hold a prompt whose local delay
budget is exhausted. `ServerArgs` refuses the combination. Leaving the gate
unset preserves the local interval's scheduling and per-request bound.

<a id="2-what-a-rank-votes-with"></a>
<a id="_2-what-a-rank-votes-with"></a>
## What a rank votes with

`Scheduler::ProbePrefillGate` answers two questions, read once per round:

* `wants_prefill`: a resident chunk is waiting, **or** a new prompt is
  waiting and the Device pool is at most `kPrefillWatermark` (0.9) full. A
  prompt still waiting on its storage read counts as new work: it holds no
  schedulable chunk or Device reservation yet.
* `has_decode_work`: the round would otherwise run a first decode or a
  decoding request.

A rank with no decode work protects nothing, so the ALL point does not treat
it as a blocker: `open = all(want || !decodes)`. A strict `all(want)` would
hold a prompt in an otherwise idle engine for a whole `any_interval`, and
would stall the first ranks of a batch whose peers already finished.

For new prompts the watermark also bounds what ANY can open: a rank above
0.9 with no resident chunk does not vote to open the group's gate. Its new
backlog waits for occupancy to fall to the watermark or below, so its wait
depends on the workload, not only `any_interval`. Resident chunks remain
eligible at high occupancy and can finish to release their reservations.

A pressured rank with decode work and no resident prefill publishes
`want=false, decodes=true`, blocking ALL for the whole group. Peers with
backlog may therefore wait for ANY even when their own pools have room. Under
skewed request routing, `any_interval` controls those peers' cadence too.

<a id="3-agreement-without-a-second-collective"></a>
<a id="_3-agreement-without-a-second-collective"></a>
## Agreement without a second collective

`probe_prefill_gate` is called in `EventLoop::dp_round`, and its two booleans
ride the per-round batch all-gather that already publishes `num_tokens`,
`batch_size`, and `num_extends`. Each rank therefore sees every rank's probe
before its next plan, and the counter is updated from the same gathered rows
(`any(num_extends > 0)` resets it; an all-idle round resets it too, so a
prompt arriving at an idle engine sees an ALL point). Both inputs to the
decision are rank-identical, so every rank opens its gate on the same round —
which is what makes the prefills of different ranks land in the same rounds.
No extra collective is added, and no rank can diverge into a vote the others
do not join.

The cost of reading the previous round's probes is one round of staleness:
a prompt admitted this round is first considered by the next round's vote.
The gate's intervals are tens of rounds, so that is noise; and an open gate
with nothing to schedule plans exactly as a closed one.

The vote is the group's *permission*, not an order to every rank. A rank
plans prefill only when the vote opens **and** its own `wants_prefill` is
true, read fresh from the scheduler at plan time rather than from the
gathered copy. Above the watermark a rank with only new prompts publishes
`want=false`, even if its peers open an ANY window. A resident chunk makes
the local vote true regardless of pressure, but the scheduler still checks
the watermark before admitting new prompts in that plan.

Without attention DP there is no group to agree with: the same gate runs on
the rank's own probe, and only its batching effect remains.

<a id="4-what-the-gate-does-not-hold"></a>
<a id="_4-what-the-gate-does-not-hold"></a>
## What the gate does not hold

`allow_prefill=false` skips `scheduleLocalPrefillWork` on the fused role:
resident chunks as well as fresh prompts. A chunk that kept extending every
round would keep the group off its decode path for exactly as long, which is
what batching is meant to avoid; the next open round resumes it. Retraction
restores (`scheduleReadmission`) still run: they are cache operations that
resume a suspended request and take no prefill tokens. Decode work, aborts,
cache-op acknowledgments, storage ticks, and weight updates are untouched.
With `enable_mixed_prefill_decode` the decode batch's
`pending_prefill_reserve` drops to 0 when the gate is closed, since no
prefill can ride beside it.

The same permission and watermark checks apply to capacity retraction:
an ineligible prefill neither triggers a retraction nor receives its grant.
Every prefill alternative in the blocker-redirect order is checked again,
so retrying admission cannot bypass the gate. Decode-driven retraction and
readmission restores keep their ordinary behavior. For more information, see
[capacity retraction and readmission](scheduler.md#2-retraction-when-admission-fails).

The gate only matters when the rank has a free batch slot: `max_batch_size`
is `--max-num-seqs` divided by the attention-DP size, and a full batch
already defers prefill silently (`PlanBuild::Full`). A deployment that wants
the gate to choose *when* to prefill, rather than have a full batch choose
for it, must leave slots free.

## Optional short-prompt batching on a dedicated prefill replica

On the disaggregated 910B path, setting `TS_DEEPSEEK_V41_PREFILL_BURST=1` on
the frontend owner enables a separate admission window. Leave it unset
to disable. This requires the prefill role, no attention DP or PP, zero
in-flight depth, no EPD receive or configured prefill delay, and no
disk, peer, shared L2 or L3 tier. All TP ranks agree on the owner's
decision before planning. Polling, cancellation and transfer progress
continue while planning is deferred.

The clock starts when a prompt is ready. Waiting plus bootstrapping
requests determine the window. A singleton gets 2 ms and a group of
2–3 gets 24 ms. Larger groups flush when 32 prompts are ready or when
bootstrap has drained and the count has been stable for 42 ms.
For 4–16 requests of exactly 256 tokens each, allow a 72 ms quiet
interval. For larger 256-token groups, extend the quiet interval to
72 ms only if the queue count has changed at least 20 ms after the
first ready prompt. Such staggered groups can see gaps of 68 ms
before the next arrivals. A steady group of 17–31 keeps 42 ms.
The deadline is 140 ms from the first ready prompt, or 180 ms for
staggered 256-token groups above 16. The deadline never restarts on
an arrival. A full batch releases immediately. A partial group may
also be a real small burst and pay the extra wait.
These thresholds target 256-token bursts with an 8192-token prefill
budget. The budget limits scheduling deferral only.

Prompts over 512 tokens bypass this window until the queue drains.
One separate rule applies to a homogeneous queue of 1024-token
requests. When at least two requests have arrived and 1–7 are ready,
allow up to 12 ms from the first eligible poll for the rest to arrive
or finish bootstrapping. When at least eight requests are already
present but some are still bootstrapping, allow up to 36 ms from that
same first poll. Dropping below eight restores the 12 ms limit without
restarting the clock. Release immediately at eight ready, on mixed
lengths or on a singleton. Active chunks and retractions bypass deferral.

For a single local Prefill sidecar, set `TS_DEEPSEEK_V41_INGRESS_DIR`
on both processes to a private per-instance tmpfs directory. With short
batching enabled, the owner samples `prefill.active` when the first
1–7 requests are ready after idle. The sidecar publishes two little-endian
u64 values in one write, CLOCK_MONOTONIC nanoseconds and the active
generation count including requests still in preprocessing. The owner
reads the record before sampling its clock so that a publication during
the file lookup is eligible for the same decision. A timestamp later
than that clock reading cannot authorize a wait. Use this only
when all of that traffic goes to this replica. Missing, malformed or older
than 100 ms snapshots leave the ordinary policy in place.

With eight free slots and 8–15 active requests, the first batch can
wait up to 36 ms. At that point the owner checks demand once more.
At least 16 active requests on the initial sample allow up to 96 ms.
For an initial count of 8–15 the recheck can extend the budget to
96 ms from the original start if the new count exceeds eight or the
scheduler already has eight. A Decode peer with the optional
`TS_DEEPSEEK_V41_PRESSURE_OVER_BATCH=1` setting on both sidecars
can report a lower bound of nine for 9–15 outstanding posts. A stale
or missing recheck alone never extends this window.
This replaces the ordinary 12 ms window for that decision. Eight ready
requests end the wait immediately. New arrivals cannot extend it.
A lone request with a hint of one runs immediately. A local count of
two to seven can include requests still being parsed. Give that group
up to 12 ms to reach the scheduler. Once the whole group is present,
allow up to 24 ms from the original start for existing handshakes.
If the group shrinks or eight requests are ready, release immediately.
Otherwise, just before releasing a small group that has already waited,
sample pressure once if less than 36 ms has elapsed. A fresh count of at
least eight moves this group into the full-batch policy above. Its first
poll still sets every deadline. Smaller counts and missing samples release
the group immediately. The optional paired sidecar setting
TS_DEEPSEEK_V41_PRESSURE_SMALL=1 lets the scheduler observe a group of two
to seven while some of its posts are still in transit.
Neither a new arrival nor a completed handshake resets either deadline.
Inputs of mixed lengths, active forwards and outgoing KV handoffs cannot
start an extended window. The hint conveys no allocation or completion
authority. Only scheduler state selects requests for the actual forward.

A short burst can also straddle a KV handoff. With eight resident slots,
a completed seven-row batch leaves room for one more prompt. Scheduling
that row immediately can keep the next rounds alternating between one
and seven even when the queue is full.

For the 1024-token cohort, the owner compares the free request slots with
the next wave (waiting plus bootstrapping, capped at eight). If at least
two prompts are queued, they would not fit, and all resident prompts have
completed their forwards, P plans the outgoing KV with `allow_prefill=false`.
P keeps polling for arrivals and completions for up to 4 ms from KV
submission while fewer than eight are ready. When eight or more are
ready, the limit is 12 ms from that same submission. This gives the last
acknowledgments time to free a full group without splitting a ready batch.
Partial acknowledgments do not reset the deadline. A new
forward ends the previous window even if it ran after a timeout with
some slots still pinned. Its KV send gets its own window. Having enough
slots ends the slot wait immediately. The ordinary arrival window still
applies to an incomplete wave. A slow transfer stays pinned after the
deadline and the scheduler may use the other slots. No page or slot is
freed before the usual acknowledgment and round-tail feedback.

With launch-time receive enabled, a partial 1024-token forward arms one
follow-up pressure check. If fewer than eight are ready and the sidecar
reports at least 16 active requests, give the next group up to 48 ms
from that check to reach eight. Continue planning KV handoff and polling
completions during the wait. Progress does not extend the deadline. An
idle opening singleton still runs immediately.

The prefill count includes completed prompts awaiting their handoff.
When all 32 are complete and 1–31 new short prompts are ready, the
owner allows up to 8 ms for their peers to finish connecting. A full
second batch releases immediately. New arrivals cannot reset this
deadline. Previously queued transfers continue to progress during
the wait. Planning the completed batch's KV handoff can be delayed
until the next scheduling round that sees 32 ready or the timeout.
With no new ready prompt, the handoff proceeds immediately.

Check real batch sizes, first-token latency including its tail, and
answer quality after changing scheduling. A change in batch shape can
change low-precision reduction order even at temperature zero.

### Overlapping full Prefill batches on 910B

With the burst gate enabled, set `TS_DEEPSEEK_V41_PREFILL_PIPELINE=1`
on Prefill to let the forward queue hold one result while the next
independent batch launches. A batch fills 8,192 tokens with either
eight 1,024-token requests or two 4,096-token requests. The 4K case
adds no batching timer.

The frontend owner proposes a width when two complete batches are
ready. While a result is held, one full successor suffices. The rank
needs free slots for the new batch and total capacity for three batches
so a transfer can keep its source slots until the acknowledgment.
The existing replica vote carries the proposed width. Every rank checks
the actual plan again before deferring commit.

A short plan, prefix hit, replay or pending copy dependency drains
the queue. A mixed cohort, retraction or missing full successor also
releases a held result. KV submission still follows commit in FIFO
order. To measure the overlap, count `ts_prefill_pipeline` decisions
and compare the interval between successive KV submissions. Waiting
for a successor can increase the time from a batch's own launch to
its submission even as the queue drains faster.

### Pipelining successive chunks of a single cold prompt

For long prompts on the same 910B topology, also set
`TS_DEEPSEEK_V41_PREFILL_CHUNK_PIPELINE=1` on Prefill. This opt-in
extension requires both burst scheduling and the full Prefill pipeline.
It uses width one in the existing replica vote and the same depth-one
forward FIFO. The dependency between chunks is ordered on the execution
stream. Only host submission runs ahead of commit.

The first vote requires one waiting request, an empty replica, no
other bootstrap and more than 8192 pending tokens. Each rank checks a
full nonfinal extend starting at prefix zero, with no replay or pending
copies. Further chunks must match the pending request, slot and prompt
length and advance the prefix by exactly 8192. A final chunk, including
an exact multiple of 8192, drains both results. Handoff still waits for
commit. A new arrival, a transfer, a retraction or a health probe ends
the chain without an admission timer. A cache hit cannot start a chain
at an interior prefix.

For example, a 39043-token cold request has four full chunks and a
6275-token tail. The numbers of committed results at the five launches
are 0, 0, 1, 2, 3. With this option off they are 0, 1, 2, 3, 4. In both
cases the client receives one completed Prefill. Use
`event=ts_prefill_pipeline` with `chunk=true` to count holds. Compare the
gap between chunks on the same stream, total Prefill time and time to
first visible output separately. Disable the chunk flag and restart to
retain only the independent-batch optimization.

### Decode polling for disaggregated 910B service

Set `TS_DEEPSEEK_V41_DECODE_POLL=1` on every Decode worker to shorten the
receive timeout of idle DP peers while another rank has a live request
and the last round had no forward. The timeout changes from 10 ms to
1 ms. With `TS_DEEPSEEK_V41_DECODE_POLL=sparse`, a new burst can start
with a 2 ms timeout for at most 16 idle votes. This saves wakeups while
Prefill is still computing. The budget applies when at most a quarter of
the ranks report outstanding requests (eight ranks on DP32, at least one
on smaller groups). Each rank contributes one vote regardless of how many
requests it holds.

A forward or a larger burst ends the coarse interval. Subsequent idle
votes use 1 ms while any request remains, including when only one peer
is waiting for its last transfer. After the whole group drains, the
timeout returns to 10 ms and the next burst gets a fresh budget.

Short polling is opt-in and
requires DP, no PP and no prefill delay gate. All workers use the
existing six-column DP gather. The otherwise unused last column carries
a live-request bit in this mode. Stop votes, cache policy, idle forwards
and health deadlines remain independent. Expect more CPU wakeups during
long KV waits. Compare KV-ready to first dispatch and client TTFT
separately, since the dispatch wait can overlap the P/D handoff.
