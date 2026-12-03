# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

import sys
from types import SimpleNamespace

import pytest

from sglang_fl import dispatch
from sglang_fl.dispatch import OpRegistry
from sglang_fl.dispatch.backends.vendor.thead.impl import dsv4_prefill_topk
from sglang_fl.dispatch.backends.vendor.thead.patches.dsv4_prefill_selection import (
    _try_select,
)
from sglang_fl.dispatch.backends.vendor.thead.register_ops import register_builtins


@pytest.fixture
def call(monkeypatch):
    out = SimpleNamespace(page_indices=object(), raw_indices=object())
    data = SimpleNamespace(k=512, slots=object())
    chunk = SimpleNamespace(scores=object(), lens=object(), tok=object())
    route = []
    scoring = SimpleNamespace(prefill_selection_fusion_enabled=lambda: True)
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.layers.attention.dsv4.v41_indexer",
        SimpleNamespace(scoring=scoring),
    )

    def native(output, request, scores, blocks, *, flat):
        assert output is out and request is data and scores is chunk
        route.append(("native", blocks, flat))
        return False

    def select(op_name):
        assert op_name == "dsv4_prefill_topk"

        def impl(*args):
            route.append("registered")
            assert args == (
                chunk.scores,
                chunk.lens,
                chunk.tok,
                data.slots,
                out.page_indices,
                out.raw_indices,
                data.k,
            )
            return True

        return impl

    monkeypatch.setattr(dispatch, "resolve_op", select)
    return route, native, out, data, chunk


def test_dense_writer_uses_vendor_registry(call):
    route, *args = call
    assert _try_select(*args)
    assert route == ["registered"]

    registry = OpRegistry()
    register_builtins(registry)
    (impl,) = registry.snapshot().impls_by_op["dsv4_prefill_topk"]
    assert impl.op_name == "dsv4_prefill_topk" and impl.vendor == "thead"
    assert impl.fn is dsv4_prefill_topk.try_dsv4_prefill_topk


@pytest.mark.parametrize("blocks,flat", [(object(), False), (None, True)])
def test_incompatible_writers_use_native(call, blocks, flat):
    route, *args = call
    assert not _try_select(*args, blocks, flat=flat)
    assert route == [("native", blocks, flat)]


def test_unavailable_policy_uses_native(call, monkeypatch):
    route, *args = call

    def denied(name):
        raise RuntimeError(f"No available implementation for op='{name}'.")

    monkeypatch.setattr(dispatch, "resolve_op", denied)
    assert not _try_select(*args)
    assert route == [("native", None, False)]


def test_unsupported_layout_uses_native(call, monkeypatch):
    route, *args = call
    monkeypatch.setattr(
        dispatch, "resolve_op", lambda name: dsv4_prefill_topk.try_dsv4_prefill_topk
    )
    monkeypatch.setattr(
        dsv4_prefill_topk, "_ops", lambda: (lambda *args: False, lambda *args: None)
    )
    assert not _try_select(*args)
    assert route == [("native", None, False)]


def test_execution_failure_is_not_retried(call, monkeypatch):
    route, *args = call

    def fail(*args):
        route.append("launched")
        raise RuntimeError("kernel failure")

    monkeypatch.setattr(dispatch, "resolve_op", lambda name: fail)
    with pytest.raises(RuntimeError, match="kernel failure"):
        _try_select(*args)
    assert route == ["launched"]
