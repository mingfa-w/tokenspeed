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

"""Check request-major V4.1 QCP row construction on CPU and 910B."""

import pytest
import torch

from tokenspeed.runtime.layers.attention.backends.specific.deepseek_v41 import (
    _uniform_prefill_rows,
)


def _reference(bs, width):
    flat = torch.arange(bs * width, dtype=torch.int64)
    return flat // max(width, 1), flat % max(width, 1)


def _check(result, bs, width, device):
    for actual, expected in zip(result, _reference(bs, width), strict=True):
        assert actual.device.type == device
        assert actual.is_contiguous() and actual.dtype == torch.int64
        assert torch.equal(actual.cpu(), expected)


@pytest.mark.parametrize("device", ["cpu", "npu"])
@pytest.mark.parametrize(
    "bs,width",
    [(2, 1), (3, 0), (3, 65), (7, 1170), (8, 894), (8, 1024), (4, 2048), (2, 4096)],
)
def test_uniform_prefill_rows(bs, width, device):
    if device == "npu" and not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.skip("requires Ascend")
    first = _uniform_prefill_rows(bs, width, device)
    second = _uniform_prefill_rows(bs, width, device)
    _check(first, bs, width, device)
    for tensor in first:
        tensor.fill_(-1)
    _check(second, bs, width, device)


@pytest.mark.parametrize("bs,width", [(8, 1024), (2, 4096)])
def test_uniform_prefill_replay(bs, width):
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.skip("requires Ascend")
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        for _ in range(3):
            _uniform_prefill_rows(bs, width, "npu")
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            result = _uniform_prefill_rows(bs, width, "npu")
        for poison in (-1, -2):
            for tensor in result:
                tensor.fill_(poison)
            graph.replay()
            _check(result, bs, width, "npu")
