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

"""Head-wise normalization through uni-ops."""

import uni_ops


def qk_rmsnorm(q, k, q_weight, k_weight, eps):
    width = q_weight.numel()
    if k_weight.numel() != width or q.shape[-1] % width or k.shape[-1] % width:
        raise ValueError("Q/K widths must be divisible by the common head dimension")
    q_out = uni_ops.rms_norm(q.reshape(-1, width), q_weight, eps).reshape_as(q)
    k_out = uni_ops.rms_norm(k.reshape(-1, width), k_weight, eps).reshape_as(k)
    return q_out, k_out
