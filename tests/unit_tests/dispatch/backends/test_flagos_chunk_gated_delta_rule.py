# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests for FlagGems-sglang chunk GDN prefill."""

import sys
from types import ModuleType

import pytest
import torch

from sglang_fl.dispatch import fla_patch
from sglang_fl.dispatch.backends.flagos.flagos import FlagOSBackend
from sglang_fl.dispatch.backends.flagos.impl import fla
from sglang_fl.dispatch.backends.flagos.register_ops import register_builtins
from sglang_fl.dispatch.registry import OpRegistry


@pytest.fixture
def fake_package(monkeypatch):
    package = ModuleType("flaggems_sglang")
    package.get_op = lambda name: None
    monkeypatch.setitem(sys.modules, "flaggems_sglang", package)
    return package


@pytest.mark.parametrize("head_first", [False, True])
def test_chunk_ragged_history_cache_and_grouped_heads(
    fake_package, monkeypatch, head_first
):
    calls = []

    def kernel(q, k, v, initial_state, output_final_state, **kwargs):
        assert q.shape[2] == v.shape[2] == 2
        assert initial_state.shape == (1, 2, 4, 3)
        assert initial_state.is_contiguous() and initial_state.dtype == torch.float32
        assert output_final_state and kwargs["use_qk_l2norm_in_kernel"]
        calls.append(q.shape[1])
        return v, initial_state + q.shape[1]

    def get_op(name):
        assert name == "chunk_gated_delta_rule_fwd"
        return kernel

    monkeypatch.setattr(fake_package, "get_op", get_op)
    monkeypatch.setattr(FlagOSBackend, "is_available", lambda self: False)
    registry = OpRegistry()
    register_builtins(registry)
    (impl,) = registry.snapshot().impls_by_op["chunk_gated_delta_rule"]
    assert impl.impl_id == "default.flagos"
    assert FlagOSBackend().is_op_available("chunk_gated_delta_rule")
    assert impl.is_available()

    length = 68
    q = torch.ones(1, length, 1, 4, dtype=torch.bfloat16)
    v = torch.randn(1, length, 2, 3, dtype=torch.bfloat16)
    gates = torch.ones(1, length, 2)
    args = (q, q, v, gates, gates)
    if head_first:
        args = tuple(x.transpose(1, 2) for x in args)
    pool = torch.arange(4 * 2 * 3 * 4).reshape(4, 2, 3, 4).float()
    before = pool.clone()
    out, final, h = impl.fn(
        *args,
        0.5,
        pool,
        torch.tensor([0, -1, 1, 2]),
        torch.tensor([0, 65, 66, 66, 68]),
        head_first,
        True,
    )
    assert calls == [64, 1, 1, 2]
    assert final is None
    torch.testing.assert_close(out, args[2])
    expected_h = torch.stack(
        (before[0], before[0] + 64, torch.zeros_like(before[0]), before[2])
    )
    torch.testing.assert_close(h, expected_h.unsqueeze(0).to(q.dtype))
    before[0] += 65
    before[2] += 2
    torch.testing.assert_close(pool, before)


@pytest.mark.parametrize("kernel", [None, object()])
def test_chunk_requires_callable_export(fake_package, monkeypatch, registry, kernel):
    monkeypatch.setattr(FlagOSBackend, "_available", True)
    fake_package.get_op = lambda name: kernel
    register_builtins(registry)
    (impl,) = registry.snapshot().impls_by_op["chunk_gated_delta_rule"]
    assert not impl.is_available()
    x = torch.zeros(1, 1, 1, 1)
    with pytest.raises(
        RuntimeError, match="does not provide chunk_gated_delta_rule_fwd"
    ):
        impl.fn(x, x, x, x[..., 0], x[..., 0], 1.0)


def test_chunk_without_sglang_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "flaggems_sglang", None)
    monkeypatch.setattr(FlagOSBackend, "_available", True)
    assert not FlagOSBackend().is_op_available("chunk_gated_delta_rule")


def test_chunk_lookup_error_is_not_cached(fake_package, caplog):
    def broken_lookup(name):
        raise RuntimeError("lookup failed")

    fake_package.get_op = broken_lookup
    backend = FlagOSBackend()
    assert not backend.is_op_available("chunk_gated_delta_rule")
    assert "lookup failed" in caplog.text
    fake_package.get_op = {"chunk_gated_delta_rule_fwd": lambda **kw: None}.get
    assert backend.is_op_available("chunk_gated_delta_rule")


@pytest.mark.parametrize("length", [0, 1, 63, 64, 65, 129])
def test_chunk_dense_keeps_history_per_request(fake_package, length):
    calls = []

    def kernel(*, v, initial_state, **kwargs):
        calls.append(v.shape[1])
        return v, initial_state + v.sum(dim=1).unsqueeze(-2)

    fake_package.get_op = {"chunk_gated_delta_rule_fwd": kernel}.get
    q = torch.ones(2, length, 1, 4, dtype=torch.bfloat16)
    v = torch.ones(2, length, 1, 3, dtype=q.dtype)
    v[1].fill_(2)
    gate = torch.ones(2, length, 1)
    out, final, h = fla.chunk_gated_delta_rule_flagos(q, q, v, gate, gate, 0.5)
    torch.testing.assert_close(out, v)
    assert calls == [min(64, length - pos) for pos in range(0, length, 64)]
    assert final is None and h.shape == (2, len(calls), 1, 3, 4)
    for i in range(len(calls)):
        assert h[0, i].eq(64 * i).all() and h[1, i].eq(128 * i).all()


@pytest.mark.parametrize("indexed", [True, False])
def test_graph_capture_delegates_before_reading_device_data(
    fake_package, monkeypatch, indexed
):
    monkeypatch.setattr(
        fake_package,
        "get_op",
        lambda name: lambda **kwargs: pytest.fail("unexpected launch"),
    )
    monkeypatch.setattr(
        torch.cpu, "is_current_stream_capturing", lambda: True, raising=False
    )
    monkeypatch.setitem(
        fla_patch._originals, "chunk_gated_delta_rule", lambda *args: args
    )
    q = torch.ones(1, 1, 2, 4)
    g = torch.ones(1, 1, 2)
    slots = torch.tensor([0]) if indexed else None
    bounds = None if indexed else torch.tensor([0, 2])
    args = (q, q, q, g, g, 0.5, torch.ones(1, 1, 4, 4), slots, bounds, True, True)
    result = fla.chunk_gated_delta_rule_flagos(*args)
    assert all(a is b for a, b in zip(result, args, strict=True))


@pytest.mark.parametrize("bounds", [[1, 2], [0, 1], [0, 2, 1, 2]])
def test_invalid_packed_offsets_fail_before_launch(fake_package, monkeypatch, bounds):
    monkeypatch.setattr(
        fake_package,
        "get_op",
        lambda name: lambda **kwargs: pytest.fail("unexpected launch"),
    )
    q = torch.ones(1, 2, 1, 4)
    g = torch.ones(1, 2, 1)
    with pytest.raises(ValueError, match="cu_seqlens"):
        fla.chunk_gated_delta_rule_flagos(
            q, q, q, g, g, 0.5, cu_seqlens=torch.tensor(bounds)
        )


def test_chunk_kernel_errors_propagate_without_updating_cache(fake_package):
    def fail_kernel(**kwargs):
        raise RuntimeError("kernel failed")

    fake_package.get_op = {"chunk_gated_delta_rule_fwd": fail_kernel}.get
    q = torch.ones(1, 1, 1, 4, dtype=torch.float16)
    gate = torch.ones(1, 1, 1)
    state = torch.randn(2, 1, 4, 4)
    before = state.clone()
    with pytest.raises(RuntimeError, match="kernel failed"):
        fla.chunk_gated_delta_rule_flagos(
            q, q, q, gate, gate, 0.5, state, torch.tensor([1])
        )
    torch.testing.assert_close(state, before)
