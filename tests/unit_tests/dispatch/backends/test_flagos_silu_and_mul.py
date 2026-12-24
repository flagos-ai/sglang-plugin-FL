# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests for the FlagGems-sglang SiLU adapter."""

import sys
from types import ModuleType

import pytest
import torch

from sglang_fl.dispatch.backends.flagos.flagos import FlagOSBackend
from sglang_fl.dispatch.backends.flagos.register_ops import register_builtins


@pytest.fixture
def silu_impl(registry):
    register_builtins(registry)
    (impl,) = registry.snapshot().impls_by_op["silu_and_mul"]
    assert impl.impl_id == "default.flagos"
    return impl


@pytest.fixture
def fake_package(monkeypatch):
    package = ModuleType("flaggems_sglang")
    monkeypatch.setitem(sys.modules, "flaggems_sglang", package)
    return package


@pytest.mark.parametrize("shape", [(0, 128), (5, 128), (3, 2, 16)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_silu_forwards_packed_input(monkeypatch, silu_impl, fake_package, shape, dtype):
    calls = []

    def kernel(x):
        calls.append(x)
        gate, up = x.float().chunk(2, dim=-1)
        return (torch.nn.functional.silu(gate) * up).to(x.dtype)

    monkeypatch.setattr(FlagOSBackend, "_available", False)
    fake_package.get_op = {"silu_and_mul": kernel}.get
    assert silu_impl.is_available()

    torch.manual_seed(0)
    x = torch.randn(*shape, dtype=dtype)
    if x.ndim == 3:
        x = x[..., ::2]
    out = silu_impl.fn(None, x)
    assert len(calls) == 1 and calls[0] is x
    gate, up = x.float().chunk(2, dim=-1)
    torch.testing.assert_close(out, (gate * gate.sigmoid() * up).to(x.dtype))


@pytest.mark.parametrize("kernel", [None, object()])
def test_silu_requires_callable_export(monkeypatch, silu_impl, fake_package, kernel):
    monkeypatch.setattr(FlagOSBackend, "_available", True)
    fake_package.get_op = lambda name: kernel
    assert not silu_impl.is_available()
    with pytest.raises(RuntimeError, match="does not provide silu_and_mul"):
        silu_impl.fn(None, torch.ones(1, 8))


def test_silu_missing_package(monkeypatch, silu_impl):
    monkeypatch.setattr(FlagOSBackend, "_available", True)
    monkeypatch.setitem(sys.modules, "flaggems_sglang", None)
    assert not silu_impl.is_available()


def test_silu_broken_lookup_is_not_cached(silu_impl, fake_package, caplog):
    def broken_lookup(name):
        raise RuntimeError("lookup failed")

    assert not silu_impl.is_available()  # No get_op attribute.
    fake_package.get_op = broken_lookup
    assert not silu_impl.is_available()
    assert "lookup failed" in caplog.text
    fake_package.get_op = {"silu_and_mul": lambda x: x}.get
    assert silu_impl.is_available()


def test_silu_broken_import(monkeypatch, silu_impl, caplog):
    class BrokenPackage:
        def find_spec(self, name, path=None, target=None):
            if name == "flaggems_sglang":
                raise RuntimeError("op module failed to import")

    monkeypatch.delitem(sys.modules, "flaggems_sglang", raising=False)
    monkeypatch.setattr(sys, "meta_path", [BrokenPackage(), *sys.meta_path])
    assert not silu_impl.is_available()
    assert "op module failed to import" in caplog.text


def test_silu_kernel_errors_propagate(silu_impl, fake_package):
    def kernel(x):
        raise RuntimeError("kernel failed")

    fake_package.get_op = {"silu_and_mul": kernel}.get
    assert silu_impl.is_available()
    with pytest.raises(RuntimeError, match="kernel failed"):
        silu_impl.fn(None, torch.ones(1, 8))
