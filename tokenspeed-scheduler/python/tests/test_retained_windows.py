# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.


"""Retained local windows at Prefill chunk boundaries on a real CPU scheduler."""

import pytest

ts = pytest.importorskip("tokenspeed_scheduler")

CHUNK = 8192
WINDOW = 128
GROUPS = (
    ("history", 128, 160, 8, None),
    ("full", 64, 480, 8, None),
    ("swa", 64, 1, 1, WINDOW),
    ("pair", 2, 54, 1, 2),
)


def _config(deferred):
    cfg = ts.SchedulerConfig()
    cfg.role = ts.SchedulerConfig.Role.P
    policy = ts.SchedulerConfig.DecodeAllocationPolicy
    cfg.decode_allocation_policy = policy.Deferred if deferred else policy.Early
    cfg.num_snapshot_pages = 1
    cfg.num_device_pages = 344
    cfg.disable_l2_cache = True
    cfg.prefix_granularity = 256
    cfg.max_scheduled_tokens = CHUNK
    cfg.prefix_replay_tokens = WINDOW
    cfg.max_batch_size = 8
    cfg.max_resident_requests = 24
    cfg.cache_groups = [
        ts.CacheGroupConfig(
            group_id=name,
            block_granularity=span,
            total_pages=343 * pack + 1,
            attn_kind=ts.AttnKind.SlidingWindow if width else ts.AttnKind.Full,
            sliding_window_tokens=width,
            cache_blocks_per_lcm_block=pack,
            shard_count=shards,
            transfer_policy=ts.CacheTransferPolicy.FullSuffix,
            retained_window_stride=CHUNK if width else 0,
        )
        for name, span, pack, shards, width in GROUPS
    ]
    return cfg


def _send(scheduler, event):
    scheduler.advance(ts.ExecutionEvent().add_event(event))


def _submit(scheduler, name, words, deferred):
    req = ts.RequestSpec()
    req.request_id = name
    req.max_new_tokens = 4
    req.tokens = words
    scheduler.submit_requests([req])
    if not deferred:
        _send(scheduler, ts.PD.BootstrappedEvent(name))


def _complete(scheduler, name, last):
    event = ts.ForwardEvent.ExtendResult()
    event.request_id = name
    event.tokens = [7] if last else []
    _send(scheduler, event)


def _visible(batch, position, row, transfer):
    active = {}
    for name, span, pack, _, width in GROUPS:
        pages = list(batch.block_tables[name][row])
        begin = max(0, position - width + 1) // span if width else 0
        end = (position + span - 1) // span
        active[name] = pages[begin:end]
        assert len(active[name]) == end - begin
        assert all(0 < v < 343 * pack + 1 for v in active[name])
        assert len(set(active[name])) == len(active[name])
        if transfer:
            assert not any(pages[:begin])
    return active


def _run(scheduler, name, words, deferred):
    _submit(scheduler, name, words, deferred)
    history = []
    state = {}
    for _ in range(14):
        plan = scheduler.next_execution_plan()
        assert not plan.aborts
        for batch in plan.forward:
            if not batch.request_ids:
                continue
            assert list(batch.request_ids) == [name]
            off = batch.extend_prefix_lens[0]
            size = batch.input_lengths[0]
            assert 0 < size <= CHUNK and not batch.extend_replay_lens[0]
            if history:
                assert sum(history[-1]) == off
            if off:
                before = _visible(batch, off, 0, False)
                if history:
                    assert before == state[off]
                else:
                    state[off] = before
            end = off + size
            state[end] = _visible(batch, end, 0, False)
            history.append((off, size))
            _complete(scheduler, name, end == len(words))
            if deferred and end == len(words):
                held = scheduler.awaiting_destination_lcm_blocks()
                assert held > 0
                for _ in range(2):
                    assert scheduler.next_execution_plan().remote_decode is None
                    assert scheduler.awaiting_destination_lcm_blocks() == held
                _send(scheduler, ts.PD.DestinationReadyEvent(name))
        if plan.remote_decode is not None:
            tx = plan.remote_decode
            assert list(tx.request_ids) == [name]
            assert _visible(tx, len(words), 0, True) == state[len(words)]
            _send(scheduler, ts.PD.SucceededEvent(name))
            assert scheduler.allocated_request_slots() == 0
            assert scheduler.pd_transfer_size() == 0
            return history, state
    pytest.fail("Prefill made no progress")


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize(
    "prior",
    [
        CHUNK,
        CHUNK + 1,
        CHUNK + 127,
        CHUNK + 128,
        2 * CHUNK + 127,
        2 * CHUNK + 128,
        39043,
        55419,
        63997,
    ],
)
def test_hit_reuses_same_window_and_keeps_cold_suffix(prior, deferred):
    cfg = _config(deferred)
    sch = ts.Scheduler(cfg)
    words = [21] * prior + [42] * 811
    cut = ((prior - WINDOW) // CHUNK) * CHUNK
    _, saved = _run(sch, "prior", words[:prior], deferred)
    later, restored = _run(sch, "next", words, deferred)
    cold, _ = _run(ts.Scheduler(cfg), "cold", words, deferred)
    assert later == cold[cut // CHUNK :]
    assert later[0][0] == cut
    assert later[-1][1] >= WINDOW
    if cut:
        assert restored[cut] == saved[cut]


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize(
    "length",
    [
        256,
        CHUNK,
        CHUNK + WINDOW - 1,
        CHUNK + WINDOW,
        2 * CHUNK,
        2 * CHUNK + WINDOW - 1,
        2 * CHUNK + WINDOW,
        63997,
    ],
)
def test_history_index_ends_at_last_resumable_window(length, deferred):
    cfg = _config(deferred)
    cfg.enable_kv_cache_events = True
    scheduler = ts.Scheduler(cfg)
    initial = scheduler.empty_lcm_blocks()
    words = list(range(length))
    cut = max(0, length - WINDOW) // CHUNK * CHUNK

    # _run checks every page of the actual handoff, including the private tail.
    _run(scheduler, "source", words, deferred)
    pages = scheduler.drain_kv_events()
    assert all(event.kind == "BlockStored" for event in pages)
    assert sorted(list(event.token_ids) for event in pages) == [
        words[i : i + cfg.prefix_granularity]
        for i in range(0, cut, cfg.prefix_granularity)
    ]
    if not cut:
        assert scheduler.empty_lcm_blocks() == initial

    resumed, _ = _run(scheduler, "extension", words + [7] * WINDOW, deferred)
    assert resumed[0][0] == cut
    _released(scheduler)


def test_excludes_earlier_boundaries_and_incomplete_windows():
    scheduler = ts.Scheduler(_config(False))
    _run(scheduler, "source", [7] * 39733, False)
    # The first three chunk exits were not retained. A divergence one
    # token before the retained boundary must start with a cold plan.
    cut = 4 * CHUNK
    split, _ = _run(scheduler, "diverged", [7] * (cut - 1) + [1] * 64, False)
    assert split[0][0] == 0
    # A hit still needs a complete fresh tail.
    short, _ = _run(scheduler, "short", [7] * cut + [6] * (WINDOW - 1), False)
    assert short[0][0] < cut
    exact, _ = _run(scheduler, "exact", [7] * cut + [6] * WINDOW, False)
    assert exact == [(cut, WINDOW)]


@pytest.mark.parametrize(
    "field,value",
    [
        ("prefix_replay_tokens", 0),
        ("prefix_replay_tokens", WINDOW + 1),
        ("num_snapshot_pages", 2),
        ("disable_l2_cache", False),
        ("disable_prefix_cache", True),
        ("max_scheduled_tokens", 4096),
        ("role", ts.SchedulerConfig.Role.D),
        ("role", ts.SchedulerConfig.Role.Fused),
    ],
)
def test_rejects_incompatible_scheduler_contracts(field, value):
    cfg = _config(False)
    setattr(cfg, field, value)
    with pytest.raises((ValueError, RuntimeError)):
        ts.Scheduler(cfg)


@pytest.mark.parametrize(
    "group,field,value",
    [
        (2, "sink_tokens", 64),
        (2, "replayable", True),
        (3, "retained_window_stride", 0),
        (2, "retained_window_stride", -1),
        (2, "retained_window_stride", 4096),
        (0, "retained_window_stride", CHUNK),
        (2, "sliding_window_tokens", 2**31 - 1),
        (3, "sliding_window_tokens", 1),
    ],
)
def test_rejects_incompatible_window_groups(group, field, value):
    cfg = _config(False)
    groups = list(cfg.cache_groups)
    setattr(groups[group], field, value)
    cfg.cache_groups = groups
    with pytest.raises((ValueError, RuntimeError)):
        ts.Scheduler(cfg)


def _one(scheduler):
    plan = scheduler.next_execution_plan()
    assert not plan.aborts
    (batch,) = [b for b in plan.forward if b.request_ids]
    assert plan.remote_decode is None
    assert sum(batch.input_lengths) <= CHUNK
    assert not any(batch.extend_replay_lens)
    return batch


def _abort(scheduler, name):
    event = ts.ForwardEvent.Abort()
    event.request_id = name
    _send(scheduler, event)


def _released(scheduler):
    assert scheduler.pd_transfer_size() == 0
    assert scheduler.allocated_request_slots() == 0
    assert scheduler.active_lcm_blocks() == 0
    assert scheduler.available_lcm_blocks() == 343


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("cancel", [False, True])
@pytest.mark.parametrize("failure", [False, True])
def test_two_readers_share_history_and_pin_distinct_transfer_sources(
    deferred, cancel, failure
):
    # Both depend on the same saved frontier. They must share its input,
    # never overwrite it, and release only their own transfer pages.
    sch = ts.Scheduler(_config(deferred))
    common = [9] * CHUNK
    _, saved = _run(sch, "prime", common + [1] * 1500, deferred)
    tails = {"a": [21] * 200, "b": [22] * 193}
    for name, end in tails.items():
        _submit(sch, name, common + end, deferred)
    b = _one(sch)
    assert set(b.request_ids) == set(tails)
    assert len(set(b.request_pool_indices)) == 2
    ends = {}
    for row, name in enumerate(b.request_ids):
        assert b.extend_prefix_lens[row] == CHUNK
        assert b.input_lengths[row] == len(tails[name])
        assert _visible(b, CHUNK, row, False) == saved[CHUNK]
        ends[name] = _visible(b, CHUNK + len(tails[name]), row, False)
    for key, pages in saved[CHUNK].items():
        assert set(ends["a"][key]).intersection(ends["b"][key]) <= set(pages)
    for name in tails:
        _complete(sch, name, True)
    if deferred:
        assert sch.next_execution_plan().remote_decode is None
        for name in reversed(tails):
            _send(sch, ts.PD.DestinationReadyEvent(name))
    tx = sch.next_execution_plan().remote_decode
    assert set(tx.request_ids) == set(tails)
    for row, name in enumerate(tx.request_ids):
        assert _visible(tx, CHUNK + len(tails[name]), row, True) == ends[name]
    if cancel:
        _abort(sch, "a")
        _abort(sch, "a")
    assert sch.pd_transfer_size() == 2
    _send(sch, ts.PD.SucceededEvent("b"))
    assert sch.pd_transfer_size() == 1
    pinned = sch.active_lcm_blocks()
    assert pinned > 0
    if failure:
        _send(sch, ts.PD.FailedEvent("a"))
        assert sch.active_lcm_blocks() == pinned
        assert sch.pd_transfer_size() == 1
        _send(sch, ts.PD.TransferStoppedEvent("a"))
    else:
        _send(sch, ts.PD.SucceededEvent("a"))
    _released(sch)
    follow, restored = _run(sch, "later", common + [27] * 456, deferred)
    assert follow == [(CHUNK, 456)]
    assert restored[CHUNK] == saved[CHUNK]


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize(
    "size", [2 * CHUNK, 2 * CHUNK + 127, 2 * CHUNK + 128, 32790, 61281, 63997]
)
def test_cold_lookahead_retains_the_completed_frontier(size, deferred):
    cfg = _config(deferred)
    cfg.overlap_schedule_depth = 1
    sch = ts.Scheduler(cfg)
    name = "first"
    words = [23] * size
    _submit(sch, name, words, deferred)
    pending = None
    cursor = 0
    saved = {}
    held = []
    slot = None
    while cursor < size:
        b = _one(sch)
        assert list(b.request_ids) == [name]
        if slot is None:
            slot = b.request_pool_indices[0]
        assert b.request_pool_indices[0] == slot
        off = b.extend_prefix_lens[0]
        n = b.input_lengths[0]
        assert off == cursor and n > 0
        if off:
            assert _visible(b, off, 0, False) == saved[off]
        cursor += n
        saved[cursor] = _visible(b, cursor, 0, False)
        hold = (
            n == CHUNK
            and cursor < size
            and (off == 0 or pending is not None and off == pending + CHUNK)
        )
        if pending is not None:
            _complete(sch, name, False)
            pending = None
        if hold:
            pending = off
            held.append(off)
        else:
            _complete(sch, name, cursor == size)
    assert held and pending is None
    if deferred:
        assert sch.next_execution_plan().remote_decode is None
        _send(sch, ts.PD.DestinationReadyEvent(name))
    tx = sch.next_execution_plan().remote_decode
    assert list(tx.request_ids) == [name]
    assert _visible(tx, size, 0, True) == saved[size]
    _send(sch, ts.PD.SucceededEvent(name))
    _released(sch)
    cut = (size - WINDOW) // CHUNK * CHUNK
    later, restored = _run(sch, "next", words + [41] * 300, deferred)
    assert later[0][0] == cut
    assert restored[cut] == saved[cut]
    _released(sch)


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("residue", [1, 63, 127, 128, 257, 4095])
def test_unaligned_cobatches_skip_sparse_checkpoint_and_preserve_transfer_tail(
    deferred, residue
):
    sch = ts.Scheduler(_config(deferred))
    # The shorter request leaves less than one chunk. A rounded down
    # checkpoint before the actual frontier may contain sparse holes.
    lengths = {"small": residue, "long": 2 * CHUNK + WINDOW + 193}
    words = {k: [t] * lengths[k] for k, t in zip(lengths, (5, 7))}
    for name in lengths:
        _submit(sch, name, words[name], deferred)
    offsets = dict.fromkeys(lengths, 0)
    windows = {}
    handed = set()
    for i in range(8):
        plan = sch.next_execution_plan()
        assert not plan.aborts
        if i == 0:
            (b,) = [b for b in plan.forward if b.request_ids]
            assert list(b.request_ids) == list(lengths)
            assert b.input_lengths[0] == residue
            assert 0 < b.input_lengths[1] <= CHUNK - residue
        for b in plan.forward:
            assert sum(b.input_lengths) <= CHUNK
            for row, name in enumerate(b.request_ids):
                off = b.extend_prefix_lens[row]
                assert off == offsets[name]
                if off:
                    assert _visible(b, off, row, False) == windows[name]
                end = off + b.input_lengths[row]
                assert off < end <= lengths[name]
                offsets[name] = end
                windows[name] = _visible(b, end, row, False)
                last = end == lengths[name]
                if name == "long" and last:
                    assert end - off >= WINDOW
                _complete(sch, name, last)
                if last and deferred:
                    _send(sch, ts.PD.DestinationReadyEvent(name))
        tx = plan.remote_decode
        if tx is not None:
            for row, name in enumerate(tx.request_ids):
                assert name not in handed
                assert _visible(tx, lengths[name], row, True) == windows[name]
                _send(sch, ts.PD.SucceededEvent(name))
                handed.add(name)
        if handed == set(lengths):
            break
    assert offsets == lengths and handed == set(lengths)
    _released(sch)
    later, _ = _run(sch, "after", words["long"] + [11] * 213, deferred)
    assert later[0][0] == 0
    _released(sch)


@pytest.mark.parametrize("deferred", [False, True])
def test_abort_after_restoring_prefix_keeps_prior_cache_usable(deferred):
    sch = ts.Scheduler(_config(deferred))
    common = [32] * CHUNK
    _, saved = _run(sch, "prime", common + [4] * 300, deferred)
    _submit(sch, "reader", common + [3] * (2 * CHUNK), deferred)
    b = _one(sch)
    assert b.extend_prefix_lens[0] == CHUNK
    assert _visible(b, CHUNK, 0, False) == saved[CHUNK]
    _abort(sch, "reader")
    assert sch.active_lcm_blocks() > 0
    _complete(sch, "reader", False)
    if sch.active_lcm_blocks() > 0:
        _send(sch, ts.PD.TransferStoppedEvent("reader"))
    assert not any(batch.request_ids for batch in sch.next_execution_plan().forward)
    _released(sch)
    later, restored = _run(sch, "again", common + [5] * 300, deferred)
    assert later == [(CHUNK, 300)]
    assert restored[CHUNK] == saved[CHUNK]
    _released(sch)


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("budget", [1, 2, 3, 63, 64, 65, 126, 127, 128, 129, 193, 255])
def test_small_first_step_on_a_shared_hit_does_not_overlap_restored_pages(
    deferred, budget
):
    sch = ts.Scheduler(_config(deferred))
    common = [44] * CHUNK
    _, saved = _run(sch, "before", common + [55] * 256, deferred)
    # Admission plans both rows before installing the retained hit. The
    # remaining budget can be smaller than the window of the second row.
    _submit(sch, "first", [22] * (CHUNK - budget), deferred)
    _submit(sch, "resumed", common + [12] * 2048, deferred)
    b = _one(sch)
    assert list(b.request_ids) == ["first", "resumed"]
    assert list(b.input_lengths) == [CHUNK - budget, budget]
    assert list(b.extend_prefix_lens) == [0, CHUNK]
    assert _visible(b, CHUNK, 1, False) == saved[CHUNK]
    after = _visible(b, CHUNK + budget, 1, False)
    _complete(sch, "first", True)
    _complete(sch, "resumed", False)
    if deferred:
        _send(sch, ts.PD.DestinationReadyEvent("first"))
    plan = sch.next_execution_plan()
    assert list(plan.remote_decode.request_ids) == ["first"]
    _send(sch, ts.PD.SucceededEvent("first"))
    (last,) = [v for v in plan.forward if v.request_ids]
    assert list(last.request_ids) == ["resumed"]
    assert list(last.extend_prefix_lens) == [CHUNK + budget]
    assert list(last.input_lengths) == [2048 - budget]
    assert _visible(last, CHUNK + budget, 0, False) == after
    final = _visible(last, CHUNK + 2048, 0, False)
    _complete(sch, "resumed", True)
    if deferred:
        _send(sch, ts.PD.DestinationReadyEvent("resumed"))
    tx = sch.next_execution_plan().remote_decode
    assert _visible(tx, CHUNK + 2048, 0, True) == final
    _send(sch, ts.PD.SucceededEvent("resumed"))
    _released(sch)


def test_window_plus_resumption_budget_must_fit_even_above_int32():
    cfg = _config(False)
    cfg.prefix_replay_tokens = 1 << 30
    cfg.max_scheduled_tokens = (1 << 31) - 256
    groups = list(cfg.cache_groups)
    groups[2].sliding_window_tokens = cfg.prefix_replay_tokens
    for group in groups[2:]:
        group.retained_window_stride = cfg.max_scheduled_tokens
    cfg.cache_groups = groups
    # Size the configuration without allocating a multi-billion-row prompt.
    with pytest.raises(ValueError, match="page-aligned chunk and a full prompt tail"):
        ts.CapacityModel(cfg)
