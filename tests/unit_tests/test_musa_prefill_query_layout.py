# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


@pytest.fixture
def patches(monkeypatch):
    pkg = ModuleType("_musa_prefill_layout_test")
    src = Path(__file__).resolve().parents[2] / "sglang_fl"
    pkg.__path__ = [
        str(src / "dispatch" / "backends" / "vendor" / "mthreads" / "patches")
    ]
    monkeypatch.setitem(sys.modules, pkg.__name__, pkg)
    return (
        import_module(pkg.__name__ + ".kpool_query_shard"),
        import_module(pkg.__name__ + ".mhc_input_scatter"),
    )


@pytest.mark.parametrize("rows", [8, 4097, 8193, 16384, 16385, 24577])
def test_contiguous_query_blocks_cover_all_rows(patches, rows):
    kpool, _ = patches
    actual = []
    for rank in range(8):
        selection, width = kpool.query_block(rows, rank, 8)
        part = range(rows)[selection]
        assert len(part) <= width
        actual.extend(part)
    assert actual == list(range(rows))


def test_sharded_topk_preserves_padding_and_uses_dense_fallback(patches, monkeypatch):
    kpool, _ = patches
    calls = []
    local = SimpleNamespace(shape=(506, 2051))

    def gather(value, real_rows, output_rows, width, size, group):
        assert value is local and group == "tp"
        calls.append((real_rows, output_rows, width, size))
        return list(range(output_rows))

    monkeypatch.setattr(kpool, "gather_topk_rows", gather)
    shard = kpool.LocalKPoolTopK(local, 4097, 4104, 513, 8, "tp")
    trimmed = shard[:4097]
    assert trimmed.shape == (4097, 2051)
    assert trimmed.values is local and not calls
    assert trimmed[:3] == [0, 1, 2]
    assert calls == [(4097, 4097, 513, 8)]


def test_scattered_batch_is_restored_after_a_nested_forward_raises(patches):
    _, mhc = patches
    with mhc._track_scattered_batch("parent", True):
        with pytest.raises(RuntimeError, match="test"):
            with mhc._track_scattered_batch("inner", True):
                assert mhc._scattered_batch.get() == "inner"
                raise RuntimeError("test")
        assert mhc._scattered_batch.get() == "parent"
        with mhc._track_scattered_batch("disabled", False):
            assert mhc._scattered_batch.get() is None
        assert mhc._scattered_batch.get() == "parent"
    assert mhc._scattered_batch.get() is None
