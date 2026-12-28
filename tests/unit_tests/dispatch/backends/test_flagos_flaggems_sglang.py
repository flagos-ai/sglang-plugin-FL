"""CPU contract tests for the FlagGems-sglang packed decode backend path."""

from __future__ import annotations

import builtins
import sys
from types import ModuleType

import pytest
import torch

from sglang_fl.dispatch.backends.flagos.flagos import FlagOSBackend
from sglang_fl.dispatch.backends.flagos.impl import fla
from sglang_fl.dispatch.backends.flagos.register_ops import register_builtins
from sglang_fl.dispatch.registry import OpRegistry

PACKED_DECODE_OP = "fused_recurrent_gated_delta_rule_packed_decode"


def _make_fake_flaggems_sglang(op=None):
    package = ModuleType("flaggems_sglang")
    package.get_op = lambda name: op if name == PACKED_DECODE_OP else None
    return package


def test_packed_decode_available_when_op_callable(monkeypatch):
    package = _make_fake_flaggems_sglang(lambda **kwargs: None)
    monkeypatch.setitem(sys.modules, "flaggems_sglang", package)
    monkeypatch.setattr(FlagOSBackend, "is_available", lambda self: False)

    backend = FlagOSBackend()
    registry = OpRegistry()
    register_builtins(registry)
    impls = registry.snapshot().impls_by_op

    assert backend.is_op_available(PACKED_DECODE_OP)
    assert impls[PACKED_DECODE_OP][0].is_available()


@pytest.mark.parametrize("op_value", [None, "not-callable"])
def test_packed_decode_unavailable_when_op_missing_or_not_callable(
    monkeypatch, op_value
):
    package = _make_fake_flaggems_sglang(op_value)
    monkeypatch.setitem(sys.modules, "flaggems_sglang", package)
    monkeypatch.setattr(FlagOSBackend, "is_available", lambda self: True)

    backend = FlagOSBackend()
    registry = OpRegistry()
    register_builtins(registry)
    impls = registry.snapshot().impls_by_op

    assert not backend.is_op_available(PACKED_DECODE_OP)
    assert not impls[PACKED_DECODE_OP][0].is_available()


def test_packed_decode_unavailable_when_package_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "flaggems_sglang", None)
    monkeypatch.setattr(FlagOSBackend, "is_available", lambda self: True)

    backend = FlagOSBackend()
    registry = OpRegistry()
    register_builtins(registry)
    impls = registry.snapshot().impls_by_op

    assert not backend.is_op_available(PACKED_DECODE_OP)
    assert not impls[PACKED_DECODE_OP][0].is_available()


def test_packed_decode_unavailable_when_import_raises(monkeypatch, caplog):
    monkeypatch.delitem(sys.modules, "flaggems_sglang", raising=False)
    real_import = builtins.__import__

    def broken_import(name, *args, **kwargs):
        if name == "flaggems_sglang":
            raise RuntimeError("broken flaggems_sglang backend")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", broken_import)
    monkeypatch.setattr(FlagOSBackend, "is_available", lambda self: True)

    backend = FlagOSBackend()
    registry = OpRegistry()
    register_builtins(registry)
    impls = registry.snapshot().impls_by_op

    with caplog.at_level("WARNING"):
        assert not backend.is_op_available(PACKED_DECODE_OP)
        assert not impls[PACKED_DECODE_OP][0].is_available()
    assert "broken flaggems_sglang backend" in caplog.text


def test_packed_decode_forwards_args_and_enforces_tensor_layouts(monkeypatch):
    calls = []

    def fake_kernel(**kwargs):
        calls.append(kwargs)
        return kwargs["out"], kwargs["initial_state"]

    monkeypatch.setitem(
        sys.modules, "flaggems_sglang", _make_fake_flaggems_sglang(fake_kernel)
    )

    # Non-unit last stride on mixed_qkv -> made contiguous (stride(-1) == 1).
    mixed_qkv = torch.arange(2 * 24, dtype=torch.float32).reshape(2, 24)[:, ::2]
    # Padded-row a / b (stride(0) > HV, stride(1) == 1) -> must become contiguous.
    a = torch.arange(2 * 4, dtype=torch.float32).reshape(2, 4)[:, :2]
    b = torch.arange(2 * 4, dtype=torch.float32).reshape(2, 4)[:, :2] + 10
    # Strided 1D A_log / dt_bias / ssm_state_indices -> must become contiguous.
    A_log = torch.arange(4, dtype=torch.float32)[::2]
    dt_bias = torch.arange(4, dtype=torch.float32)[::2] + 1
    initial_state = torch.zeros(3, 2, 2, 2)
    out = torch.empty(2, 1, 2, 2)
    ssm_state_indices = torch.tensor([2, 9, 1, 9], dtype=torch.int64)[::2]

    actual_out, actual_state = fla.fused_recurrent_gated_delta_rule_packed_decode_flagos(
        mixed_qkv=mixed_qkv,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        scale=0.25,
        initial_state=initial_state,
        out=out,
        ssm_state_indices=ssm_state_indices,
        use_qk_l2norm_in_kernel=True,
    )

    assert actual_out is out
    assert actual_state is initial_state
    assert len(calls) == 1
    forwarded = calls[0]
    assert set(forwarded) == {
        "mixed_qkv",
        "a",
        "b",
        "A_log",
        "dt_bias",
        "scale",
        "initial_state",
        "out",
        "ssm_state_indices",
        "use_qk_l2norm_in_kernel",
    }
    assert forwarded["mixed_qkv"].stride(-1) == 1
    torch.testing.assert_close(forwarded["mixed_qkv"], mixed_qkv)
    for key, original in (
        ("a", a),
        ("b", b),
        ("A_log", A_log),
        ("dt_bias", dt_bias),
        ("ssm_state_indices", ssm_state_indices),
    ):
        assert forwarded[key].is_contiguous()
        torch.testing.assert_close(forwarded[key], original)
    assert forwarded["scale"] == 0.25
    assert forwarded["initial_state"] is initial_state
    assert forwarded["out"] is out
    assert forwarded["use_qk_l2norm_in_kernel"] is True


def test_packed_decode_preserves_padded_row_mixed_qkv(monkeypatch):
    calls = []

    def fake_kernel(**kwargs):
        calls.append(kwargs)
        return kwargs["out"], kwargs["initial_state"]

    monkeypatch.setitem(
        sys.modules, "flaggems_sglang", _make_fake_flaggems_sglang(fake_kernel)
    )

    # Padded rows with unit last stride: stride(0) == 16 > 12, stride(1) == 1.
    mixed_qkv = torch.arange(2 * 16, dtype=torch.float32).reshape(2, 16)[:, :12]
    assert not mixed_qkv.is_contiguous() and mixed_qkv.stride(-1) == 1
    initial_state = torch.zeros(3, 2, 2, 2)
    out = torch.empty(2, 1, 2, 2)

    fla.fused_recurrent_gated_delta_rule_packed_decode_flagos(
        mixed_qkv=mixed_qkv,
        a=torch.zeros(2, 2),
        b=torch.zeros(2, 2),
        A_log=torch.zeros(2),
        dt_bias=torch.zeros(2),
        scale=0.5,
        initial_state=initial_state,
        out=out,
        ssm_state_indices=torch.tensor([0, 1]),
    )

    assert len(calls) == 1
    assert calls[0]["mixed_qkv"] is mixed_qkv
    assert calls[0]["mixed_qkv"].stride(-1) == 1


def test_packed_decode_zero_batch_skips_kernel(monkeypatch):
    def fail_kernel(**kwargs):
        raise AssertionError("kernel must not be invoked for batch == 0")

    monkeypatch.setitem(
        sys.modules, "flaggems_sglang", _make_fake_flaggems_sglang(fail_kernel)
    )

    mixed_qkv = torch.empty(0, 12)
    initial_state = torch.zeros(3, 2, 2, 2)
    out = torch.empty(0, 1, 2, 2)

    actual_out, actual_state = fla.fused_recurrent_gated_delta_rule_packed_decode_flagos(
        mixed_qkv=mixed_qkv,
        a=torch.empty(0, 2),
        b=torch.empty(0, 2),
        A_log=torch.zeros(2),
        dt_bias=torch.zeros(2),
        scale=0.5,
        initial_state=initial_state,
        out=out,
        ssm_state_indices=torch.empty(0, dtype=torch.int64),
    )

    assert actual_out is out
    assert actual_state is initial_state
