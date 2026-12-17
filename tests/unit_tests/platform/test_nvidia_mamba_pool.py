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

# NVIDIA MambaPool temporal-copy contract, now owned by upstream SGLang.

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
memory_pool = pytest.importorskip("sglang.srt.mem_cache.memory_pool")
MambaPool = memory_pool.MambaPool

# Small pool: 3 layers x 12 slots x (4, 5, 6) fp32 -> one slot = 1440 B.
LAYERS, SLOTS, STATE = 3, 12, (4, 5, 6)
SLOT_BYTES = LAYERS * 4 * 5 * 6 * 4


def _make_state(device="cpu", transposed=False, seed=0):
    g = torch.Generator().manual_seed(seed)
    temporal = torch.randn((LAYERS, SLOTS) + STATE, generator=g).to(device)
    if transposed:
        # Non-contiguous transpose(-1, -2) view.
        temporal = temporal.transpose(-1, -2)
    conv = [torch.randn((LAYERS, SLOTS, 7, 3), generator=g).to(device)]
    return temporal, conv


class _FakePool:
    """Exercise upstream temporal slot-copy logic without allocating a GPU."""

    def __init__(self, temporal, conv, replayssm=False, debug=False):
        self.mamba_cache = SimpleNamespace(temporal=temporal, conv=conv)
        device = temporal.device
        self.replayssm_write_pos = (
            torch.ones(SLOTS, dtype=torch.int32, device=device) if replayssm else None
        )
        self.debug_memory_pool = debug
        self.calls = []

def _pool_for_temporal_copy(temporal):
    """Build only the state consumed by the upstream slot-copy method."""
    return SimpleNamespace(mamba_cache=SimpleNamespace(temporal=temporal))


class TestUpstreamTemporalCopyContract:
    def test_upstream_owns_chunk_size_and_copy_implementation(self):
        assert memory_pool._MAMBA_TEMPORAL_COPY_CHUNK_BYTES > 0
        assert callable(MambaPool._copy_temporal_slots)

    @pytest.mark.parametrize("transposed", [False, True])
    def test_upstream_chunked_copy_matches_one_shot(self, monkeypatch, transposed):
        # Force a two-slot chunk with the tiny fixture to exercise the loop.
        monkeypatch.setattr(
            memory_pool, "_MAMBA_TEMPORAL_COPY_CHUNK_BYTES", 2 * SLOT_BYTES
        )
        temporal, _ = _make_state(transposed=transposed)
        expected = temporal.clone()
        pool = _pool_for_temporal_copy(temporal)
        src = torch.tensor([8, 9, 10, 11, 7])
        dst = torch.tensor([0, 1, 2, 3, 4])

        expected[:, dst] = expected[:, src]
        MambaPool._copy_temporal_slots(pool, src_indices=src, dst_indices=dst)

        assert torch.equal(temporal, expected)

    def test_upstream_copy_preserves_untouched_slots(self):
        temporal, _ = _make_state()
        before = temporal.clone()
        pool = _pool_for_temporal_copy(temporal)
        src = torch.tensor([10, 11])
        dst = torch.tensor([2, 5])

        MambaPool._copy_temporal_slots(pool, src_indices=src, dst_indices=dst)

        untouched = [i for i in range(SLOTS) if i not in (2, 5)]
        assert torch.equal(temporal[:, untouched], before[:, untouched])

    def test_debug_mode_rejects_overlapping_chunked_slots(self, monkeypatch):
        monkeypatch.setattr(
            memory_pool, "_MAMBA_TEMPORAL_COPY_CHUNK_BYTES", SLOT_BYTES
        )
        debug = getattr(memory_pool.envs, "SGLANG_DEBUG_MEMORY_POOL", None)
        if debug is None:
            pytest.skip("Upstream debug memory-pool switch is unavailable")
        monkeypatch.setattr(debug, "get", lambda: True)
        temporal, _ = _make_state()
        pool = _pool_for_temporal_copy(temporal)
        with pytest.raises(AssertionError, match="disjoint"):
            MambaPool._copy_temporal_slots(
                pool,
                src_indices=torch.tensor([1, 2]),
                dst_indices=torch.tensor([2, 3]),
            )


def _require_nvidia_cuda():
    from sglang_fl.dispatch.config.utils import get_platform_name

    if not torch.cuda.is_available() or get_platform_name() != "nvidia":
        pytest.skip("NVIDIA CUDA device required")


@pytest.mark.gpu
@pytest.mark.parametrize("transposed", [False, True])
def test_peak_memory_is_bounded_by_chunk(monkeypatch, transposed):
    """Upstream chunked temporal-copy peak stays within one chunk."""
    _require_nvidia_cuda()
    big_slots, n = 40, 16
    temporal = torch.zeros((LAYERS, big_slots, 64, 128, 128), device="cuda")
    if transposed:
        temporal = temporal.transpose(-1, -2)
    slot_bytes = temporal.element_size() * (temporal.numel() // big_slots)
    pool = _FakePool.__new__(_FakePool)
    pool.mamba_cache = SimpleNamespace(temporal=temporal, conv=[])
    pool.replayssm_write_pos = None
    pool.debug_memory_pool = False
    pool.calls = []
    src = torch.arange(big_slots - n, big_slots, device="cuda")
    dst = torch.arange(0, n, device="cuda")

    def _peak(fn):
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        fn()
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() - base

    monkeypatch.setattr(memory_pool, "_MAMBA_TEMPORAL_COPY_CHUNK_BYTES", slot_bytes)
    chunked = _peak(
        lambda: MambaPool._copy_temporal_slots(
            pool, src_indices=src, dst_indices=dst
        )
    )

    assert chunked <= 2 * slot_bytes
