"""Execution-stream ownership of repeated QCP prefill row maps."""

import pytest
import torch

from tokenspeed.runtime.execution.query_shard import QueryShardPlanCache


@pytest.mark.parametrize("device", ["cpu", "npu"])
def test_reuse_exact_uniform_shard(device):
    if device == "npu" and not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.skip("requires Ascend")
    cache = QueryShardPlanCache()
    stream = torch.npu.current_stream() if device == "npu" else object()

    def build(lengths=(1024,) * 8, rank=3, owner=stream, size=8, total=None):
        return cache.get(
            total_tokens=sum(lengths) if total is None else total,
            input_lengths=lengths,
            size=size,
            rank=rank,
            device=device,
            stream=owner,
        )

    first = build()
    assert first is build([1024] * 8)
    fresh = build(owner=None)
    assert fresh is not first
    for name, value in vars(first).items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(value, getattr(fresh, name))
    with pytest.raises(ValueError, match="sum"):
        build(total=8191)
    for lengths in ([512, 1024], [1024], [2048] * 8):
        assert build(lengths) is not build(lengths)
    assert build() is first
    assert build(owner=object()) is not first
    assert build(rank=2) is not build(rank=3)
    assert build(size=4) is not build()
    assert build([2048] * 4) is not build()
    last = build()
    cache.clear()
    assert build() is not last
