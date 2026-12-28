# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the FlagOS GemmaRMSNorm adapter."""

from __future__ import annotations

import sys
from types import ModuleType

import pytest
import torch

from sglang_fl.dispatch.backends.flagos.flagos import FlagOSBackend
from sglang_fl.dispatch.backends.flagos.impl import gemma_rms_norm as gemma
from sglang_fl.dispatch.backends.flagos.register_ops import register_builtins
from sglang_fl.dispatch.backends.reference.impl.gemma_rms_norm import (
    gemma_rms_norm_torch,
)
from sglang_fl.dispatch.registry import OpRegistry


# Kernels mirroring flaggems_sglang/reference/*.py.
def _gemma_rmsnorm(x, weight, eps):
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf * rstd * (1.0 + weight.float())).to(x.dtype)


def _gemma_fused_add_rmsnorm(x, residual, weight, eps):
    s = x.float() + residual.float()
    out = s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + eps)
    return (out * (1.0 + weight.float())).to(x.dtype), s.to(x.dtype)


@pytest.fixture
def fake_package(monkeypatch):
    calls = []

    def recorded(name, fn):
        def wrapper(*args):
            calls.append((name, args))
            return fn(*args)

        return wrapper

    kernels = {
        "gemma_rmsnorm": recorded("gemma_rmsnorm", _gemma_rmsnorm),
        "gemma_fused_add_rmsnorm": recorded(
            "gemma_fused_add_rmsnorm", _gemma_fused_add_rmsnorm
        ),
    }
    package = ModuleType("flaggems_sglang")
    package.get_op = kernels.get
    package.calls = calls
    monkeypatch.setitem(sys.modules, "flaggems_sglang", package)
    return package


def _norm(hidden, dtype=torch.bfloat16):
    obj = torch.nn.Module()
    obj.weight = torch.nn.Parameter(torch.randn(hidden).to(dtype) * 0.5)
    obj.variance_epsilon = 1e-6
    return obj


@pytest.mark.parametrize("shape", [(5, 256), (2, 3, 256), (1, 2048)])
def test_gemma_without_residual_matches_reference(fake_package, shape):
    torch.manual_seed(0)
    obj = _norm(shape[-1])
    x = torch.randn(*shape).to(torch.bfloat16)

    actual = gemma.gemma_rms_norm_flagos(obj, x)

    assert actual.shape == x.shape
    torch.testing.assert_close(actual, gemma_rms_norm_torch(obj, x))
    ((name, (_, weight, eps)),) = fake_package.calls
    assert name == "gemma_rmsnorm"
    assert weight is obj.weight
    assert eps == obj.variance_epsilon


def test_gemma_without_residual_accepts_strided_input(fake_package):
    torch.manual_seed(1)
    obj = _norm(256)
    qkv = torch.randn(4, 3 * 256).to(torch.bfloat16)
    k = qkv[:, 256:512]

    actual = gemma.gemma_rms_norm_flagos(obj, k)

    torch.testing.assert_close(actual, gemma_rms_norm_torch(obj, k))
    ((_, (x2d, _, _)),) = fake_package.calls
    assert x2d.is_contiguous()


@pytest.mark.parametrize("shape", [(7, 128), (2, 3, 512)])
def test_gemma_with_residual_matches_reference(fake_package, shape):
    torch.manual_seed(2)
    obj = _norm(shape[-1])
    x = torch.randn(*shape).to(torch.bfloat16)
    residual = torch.randn(*shape, 2, dtype=x.dtype)[..., 0]
    x_before, residual_before = x.clone(), residual.clone()

    out, residual_out = gemma.gemma_rms_norm_flagos(obj, x, residual)

    # Normalize the FP32 sum, then cast both results back to the input dtype.
    summed = x_before.float() + residual_before.float()
    expected_out = gemma_rms_norm_torch(obj, summed).to(x.dtype)
    torch.testing.assert_close(out, expected_out, rtol=0, atol=0)
    torch.testing.assert_close(residual_out, summed.to(x.dtype), rtol=0, atol=0)
    assert out.shape == residual_out.shape == x.shape
    torch.testing.assert_close(x, x_before)
    torch.testing.assert_close(residual, residual_before)
    ((name, (x2d, residual2d, weight, eps)),) = fake_package.calls
    assert name == "gemma_fused_add_rmsnorm"
    assert x2d.ndim == 2 and x2d.shape == residual2d.shape
    assert x2d.is_contiguous() and residual2d.is_contiguous()
    assert weight is obj.weight and eps == obj.variance_epsilon


def test_gemma_empty_input_skips_kernels(fake_package):
    obj = _norm(256)
    x = torch.empty(0, 256, dtype=torch.bfloat16)
    residual = torch.empty_like(x)

    assert gemma.gemma_rms_norm_flagos(obj, x) is x
    out, residual_out = gemma.gemma_rms_norm_flagos(obj, x, residual)
    assert out is x and residual_out is residual
    assert fake_package.calls == []


def test_gemma_follows_in_place_weight_updates(fake_package):
    obj = _norm(64)
    x = torch.randn(3, 64).to(torch.bfloat16)
    before = gemma.gemma_rms_norm_flagos(obj, x)

    with torch.no_grad():
        obj.weight.add_(1.0)

    after = gemma.gemma_rms_norm_flagos(obj, x)
    assert not torch.equal(before, after)
    torch.testing.assert_close(after, gemma_rms_norm_torch(obj, x))


@pytest.mark.parametrize("missing_op", ["gemma_rmsnorm", "gemma_fused_add_rmsnorm"])
@pytest.mark.parametrize("unavailable", [None, object()])
def test_unavailable_kernel_disables_gemma(fake_package, missing_op, unavailable):
    lookup = fake_package.get_op

    def get_op(name):
        return unavailable if name == missing_op else lookup(name)

    fake_package.get_op = get_op

    assert not gemma.is_gemma_rms_norm_available()
    x = torch.ones(1, 4, dtype=torch.bfloat16)
    residual = x if missing_op == "gemma_fused_add_rmsnorm" else None
    with pytest.raises(RuntimeError, match=f"does not provide {missing_op}"):
        gemma.gemma_rms_norm_flagos(_norm(4), x, residual)


def test_missing_package_disables_gemma(fake_package, monkeypatch):
    monkeypatch.setitem(sys.modules, "flaggems_sglang", None)
    assert not gemma.is_gemma_rms_norm_available()


def test_broken_package_disables_gemma(fake_package, monkeypatch):
    class BrokenPackage:
        def find_spec(self, name, path=None, target=None):
            if name == "flaggems_sglang":
                raise RuntimeError("vendor module failed to import")

    monkeypatch.delitem(sys.modules, "flaggems_sglang")
    monkeypatch.setattr(sys, "meta_path", [BrokenPackage(), *sys.meta_path])
    assert not gemma.is_gemma_rms_norm_available()


def test_gemma_lookup_error_is_not_cached(fake_package, caplog):
    lookup = fake_package.get_op

    def get_op(name):
        if name == "gemma_fused_add_rmsnorm":
            raise RuntimeError("lookup failed")
        return lookup(name)

    fake_package.get_op = get_op
    assert not gemma.is_gemma_rms_norm_available()
    assert "lookup failed" in caplog.text
    fake_package.get_op = lookup
    assert gemma.is_gemma_rms_norm_available()


@pytest.mark.parametrize("with_residual", [False, True])
def test_gemma_kernel_errors_propagate(fake_package, with_residual):
    def kernel(*args):
        raise RuntimeError("kernel failed")

    fake_package.get_op = lambda name: kernel
    x = torch.ones(1, 4, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="kernel failed"):
        gemma.gemma_rms_norm_flagos(_norm(4), x, x if with_residual else None)


def test_flagos_registers_gemma_rms_norm(fake_package, monkeypatch):
    monkeypatch.setattr(FlagOSBackend, "_available", False)
    registry = OpRegistry()
    register_builtins(registry)
    (impl,) = registry.snapshot().impls_by_op["gemma_rms_norm"]
    assert impl.impl_id == "default.flagos"
    assert impl.is_available()

    obj = _norm(32)
    x = torch.randn(2, 32).to(torch.bfloat16)
    torch.testing.assert_close(impl.fn(obj, x), gemma_rms_norm_torch(obj, x))

    monkeypatch.setattr(FlagOSBackend, "_available", True)
    fake_package.get_op = {"gemma_rmsnorm": _gemma_rmsnorm}.get
    assert not impl.is_available()
