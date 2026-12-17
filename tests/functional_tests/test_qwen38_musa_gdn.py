# SPDX-License-Identifier: Apache-2.0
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
"""Check the GDN prefill history and pool contract against unmodified FLA."""

import importlib

import pytest
import torch

pytest.importorskip("torch_musa")
from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule

from sglang_fl.dispatch.backends.vendor.mthreads import qwen38

pytestmark = pytest.mark.skipif(not torch.musa.is_available(), reason="requires MUSA")


@pytest.mark.parametrize(
    "lengths,gate",
    [
        ([1024], "normal"),
        ([1025, 2049], "strong"),
        ([63, 64, 65, 1024], "normal"),
        ([1024], "zero"),
    ],
)
def test_prefill_state_ownership(monkeypatch, lengths, gate):
    """A second prefill reads the first write, then a read-only call must preserve it."""
    for target, hook in qwen38._gdn_pinned_kernel_hooks():
        module, name = target.rsplit(".", 1)
        monkeypatch.setattr(importlib.import_module(module), name, hook)

    gen = torch.Generator().manual_seed(42)
    ref = torch.randn(6, 24, 128, 128, generator=gen).to("musa") * 0.01
    actual = ref.clone()
    slots = [3, 1, 4, 0][: len(lengths)]
    idx = torch.tensor(slots, device="musa")
    cu = torch.tensor([0] + lengths, device="musa").cumsum(0)
    total = sum(lengths)
    chunks = sum((n + 63) // 64 for n in lengths)
    starts = [sum((n + 63) // 64 for n in lengths[:i]) for i in range(len(lengths))]

    def invoke(pool, active, inputs, write):
        token = qwen38._active.set(active)
        try:
            return chunk_gated_delta_rule(
                **inputs,
                initial_state=pool,
                initial_state_indices=idx,
                cu_seqlens=cu,
                use_qk_l2norm_in_kernel=True,
                inplace_update=write,
            )
        finally:
            qwen38._active.reset(token)

    for write in (True, True, False):
        inputs = {
            name: torch.randn(
                1, total, heads, 128, dtype=torch.bfloat16, generator=gen
            ).to("musa")
            for name, heads in (("q", 8), ("k", 8), ("v", 24))
        }
        inputs["beta"] = torch.rand(1, total, 24, generator=gen).to("musa")
        g = -torch.rand(1, total, 24, generator=gen)
        if gate == "strong":
            g[:, 100, :] = -92.0
        elif gate == "zero":
            g.zero_()
        inputs["g"] = g.to("musa")
        before = actual.clone()
        out, _, history = invoke(ref, False, inputs, write)
        got, last, h = invoke(actual, True, inputs, write)
        assert last is None and h.shape == (1, chunks, 24, 128, 128)
        torch.testing.assert_close(got, out, atol=0.02, rtol=0)
        torch.testing.assert_close(h, history, atol=0.02, rtol=0)
        torch.testing.assert_close(actual, ref, atol=1.0e-4, rtol=0)
        assert torch.equal(h[0, starts], before[idx].to(h.dtype))
        unchanged = [i for i in range(len(actual)) if not write or i not in slots]
        assert torch.equal(actual[unchanged], before[unchanged])
        if write:
            assert not torch.equal(actual[idx], before[idx])
