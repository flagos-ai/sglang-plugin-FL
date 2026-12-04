# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# MUSA activation operator implementations.
#
# TODO: Replace NotImplementedError with torch_musa native kernel once verified
# on hardware. Current behavior: falls back to reference.

from __future__ import annotations

import torch


def silu_and_mul_musa(obj, x: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError(
        "mrotary_embedding_musa: no torch_musa kernel wired yet; falling back to flaggems/reference"
    )


def silu_and_mul_clamp_musa(input, output, swiglu_limit):
    """Run the upstream Triton kernel into the caller's MUSA output buffer."""
    import triton
    from sglang.kernels.ops.activation.silu_and_mul_clamp_hip import (
        _silu_and_mul_clamp_kernel,
    )

    rows, columns = input.shape
    width = columns // 2
    if (
        columns != 2 * width
        or output.shape != (rows, width)
        or input.stride(1) != 1
        or output.stride(1) != 1
        or output.device != input.device
        or output.dtype != input.dtype
    ):
        raise ValueError("SwiGLU clamp requires matching row-wise input and output")
    if not rows or not width:
        return
    block = min(1024, triton.next_power_of_2(width))
    _silu_and_mul_clamp_kernel[(rows, triton.cdiv(width, block))](
        input,
        output,
        output,
        width,
        input.stride(0),
        output.stride(0),
        0,
        float(swiglu_limit),
        BLOCK_I=block,
        FP8_GRID=False,
        EMIT_FP8=False,
        num_warps=4,
    )
