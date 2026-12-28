# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest


def test_stock_oot_registry_uses_config(monkeypatch):
    base = pytest.importorskip("sglang.kernels.fused_op").BaseFusedOp
    from sglang.srt import platforms
    from sglang.srt.layers.activation import SiluAndMul
    from sglang.srt.layers.layernorm import RMSNorm

    from sglang_fl import _register_base_fused_op_forwards
    from sglang_fl.dispatch.stock_fused_ops import get_stock_fused_forwards

    platform = SimpleNamespace(device_type="musa", get_dispatch_key_name=lambda: "fl")
    monkeypatch.setattr(platforms, "current_platform", platform)
    monkeypatch.setattr(base, "_oot_forward_registry", {})
    assert _register_base_fused_op_forwards(
        {"oot_whitelist": ["SiluAndMul"]},
        exact_forwards=get_stock_fused_forwards(),
    )
    actual = base._oot_forward_registry["fl"]
    assert set(actual) == {SiluAndMul}
    assert RMSNorm not in actual


def test_stock_rms_norm_preserves_extended_arguments(monkeypatch):
    pytest.importorskip("sglang.kernels.fused_op")
    from sglang_fl.dispatch import stock_fused_ops

    native, bridge = Mock(), Mock()
    op = SimpleNamespace(
        _quant_linear=None,
        variance_size_override=None,
        cast_x_before_out_mul=False,
        fp32_residual=False,
        override_orig_dtype=None,
        has_weight=True,
        forward_native=native,
    )
    monkeypatch.setattr(stock_fused_ops, "rms_norm_bridge", bridge)
    monkeypatch.setattr(
        stock_fused_ops, "is_batch_invariant_mode_enabled", lambda: False
    )
    x, residual, post, quant = object(), object(), object(), object()
    assert stock_fused_ops._rms_norm(op, x, residual) is bridge.return_value
    bridge.assert_called_once_with(op, x, residual)
    assert stock_fused_ops._rms_norm(op, x, residual, post, quant) is native.return_value
    native.assert_called_once_with(x, residual, post, quant)


def test_stock_musa_dispatch_key_matches_device():
    pytest.importorskip("sglang.kernels.fused_op")
    from sglang_fl.platform import PlatformFL

    platform = SimpleNamespace(_device_type="musa", _vendor_name="mthreads")
    assert PlatformFL.get_dispatch_key_name(platform) == "musa"
