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

"""NPU metadata bridge preserves uploaded spans and graph replay updates."""

import os

import pytest
import torch


@pytest.mark.skipif(
    os.getenv("TEST_NPU") != "1", reason="requires an allocated Ascend 910B"
)
@pytest.mark.parametrize("strided", [False, True])
def test_block_table_spans_and_replay(strided):
    pytest.importorskip("torch_npu")
    from tokenspeed_kernel.ops.metadata import expand_block_table_rows

    rows = torch.tensor(
        [[0, 6, 1, 4, 1], [6, 4, 0, 2, 0]], dtype=torch.int32, device="npu"
    )
    values = torch.tensor([9, 20, 30, 40], dtype=torch.int32, device="npu")
    if strided:
        backing = torch.empty(8, dtype=torch.int32, device="npu")
        backing[::2].copy_(values)
        values = backing[::2]
    out = torch.full((10,), -77, dtype=torch.int32, device="npu")
    expand_block_table_rows(rows, values, out)
    assert out.cpu().tolist() == [0, 20, 30, 40, -1, -1, 9, 20, -1, -1]
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        expand_block_table_rows(rows, values, out)
    values.add_(3)
    graph.replay()
    assert out.cpu().tolist() == [0, 23, 33, 43, -1, -1, 12, 23, -1, -1]
