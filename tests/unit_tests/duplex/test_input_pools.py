# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
import pytest
from sglang_fl.duplex.input_pools import _own_pool, verify_input_isolation


def test_input_pool_restored_on_abort():
    original = {"field": object()}
    holder = SimpleNamespace(_forward_input_buffer_pool=original)
    thinker, talker = {}, {}
    with pytest.raises(RuntimeError, match="aborted"):
        with _own_pool(holder, thinker):
            assert holder._forward_input_buffer_pool is thinker
            with _own_pool(holder, talker):
                assert holder._forward_input_buffer_pool is talker
            assert holder._forward_input_buffer_pool is thinker
            raise RuntimeError("aborted")
    assert holder._forward_input_buffer_pool is original
    assert list(original) == ["field"]


def test_graph_storage_disjoint_including_offset_views():
    torch = pytest.importorskip("torch")

    def model():
        live = SimpleNamespace(
            **{
                n: torch.zeros(1, dtype=torch.int64)
                for n in (
                    "input_ids",
                    "positions",
                    "req_pool_indices",
                    "seq_lens",
                    "out_cache_loc",
                )
            }
        )
        return SimpleNamespace(
            forward_inputs={"key": torch.arange(8)},
            runner=SimpleNamespace(
                decode_cuda_graph_runner=SimpleNamespace(buffers=live)
            ),
        )

    a, b = model(), model()
    assert verify_input_isolation(a, b)["shared_allocations"] == 0
    b.forward_inputs["other"] = a.forward_inputs["key"][4:]
    with pytest.raises(RuntimeError, match="share forward"):
        verify_input_isolation(a, b)
    del b.forward_inputs["other"]
    b.runner.decode_cuda_graph_runner.buffers.positions = (
        a.runner.decode_cuda_graph_runner.buffers.positions
    )
    with pytest.raises(RuntimeError, match="aliased"):
        verify_input_isolation(a, b)
