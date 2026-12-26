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

"""Verify the A2 provider with real NPU page data and a live selection graph."""

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.getenv("TEST_NPU") != "1", reason="requires an allocated Ascend 910B"
)


def test_host_uses_requested_providers(monkeypatch):
    pytest.importorskip("torch_npu")
    from tokenspeed_kernel.ops.attention import deepseek_v41
    from uni_ops.errors import DispatchError

    device = torch.device("npu", torch.npu.current_device())
    bank = torch.zeros((2, 64, 68), device=device, dtype=torch.uint8)
    slots = torch.tensor([64, 67, 121], device=device, dtype=torch.int32)
    rows = deepseek_v41.cache_gather(bank, slots, "index", None)
    assert rows.shape == (3, 128)
    assert torch.count_nonzero(rows).item() == 0

    query = torch.rand((1, 32, 128), device=device, dtype=torch.bfloat16)
    weights = torch.ones((1, 32), device=device, dtype=query.dtype)
    table = torch.ones((1, 1024), device=device, dtype=torch.int32)
    visible = torch.tensor([3], device=device, dtype=torch.int32)

    def select():
        return deepseek_v41.index_topk(
            query, weights, bank, table, visible, None, 512, 0, 8, 256, 256,
            None, None, None,
        )

    ids, lengths, _, _ = select()
    assert lengths.item() == 3
    assert sorted(ids[0, :3].tolist()) == [0, 1, 2]
    if os.getenv("TS_DEEPSEEK_V41_A2_BACKEND") == "tilelang":
        gather = "tilelang_page_planar_gather_a2"
        index = "tilelang_runtime_indexer_a2"
    else:
        gather = "ascendc_page_planar_gather_a2"
        index = "ascendc_paged_indexer_a2"
    monkeypatch.setenv(
        "UNI_OPS_DISABLE",
        f"cache_gather:{gather},index_topk:{index}",
    )
    with pytest.raises(DispatchError, match="disabled"):
        deepseek_v41.cache_gather(bank, slots, "index", None)
    with pytest.raises(DispatchError, match="disabled"):
        select()
