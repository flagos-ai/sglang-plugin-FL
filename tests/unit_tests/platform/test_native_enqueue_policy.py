# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Native Host policy is activated before SGLang starts dispatching."""

import sys
from types import SimpleNamespace

import pytest

import sglang_fl
from sglang_fl import utils


@pytest.fixture(autouse=True)
def cpu_torch(monkeypatch):
    monkeypatch.setattr(
        sglang_fl,
        "torch",
        SimpleNamespace(
            _C=SimpleNamespace(_has_cuda=False), version=SimpleNamespace(hip=None)
        ),
    )


def _device_info():
    return SimpleNamespace(vendor_name="thead", device_type="cuda")


def _torch_fl(require):
    return SimpleNamespace(native_host=SimpleNamespace(require_native_enqueues=require))


def test_policy_is_opt_in(monkeypatch):
    monkeypatch.delenv("SGLANG_FL_REQUIRE_NATIVE_ENQUEUES", raising=False)
    monkeypatch.setitem(sys.modules, "torch_fl", None)
    monkeypatch.setattr(utils, "get_device_info", _device_info)
    assert sglang_fl.activate_platform() == "sglang_fl.platform:PlatformFL"


def test_policy_precedes_platform_discovery(monkeypatch):
    monkeypatch.setenv("SGLANG_FL_REQUIRE_NATIVE_ENQUEUES", "1")
    calls = []

    def discover():
        calls.append("discover")
        return _device_info()

    monkeypatch.setitem(
        sys.modules, "torch_fl", _torch_fl(lambda: calls.append("native"))
    )
    monkeypatch.setattr(utils, "get_device_info", discover)
    assert sglang_fl.activate_platform() == "sglang_fl.platform:PlatformFL"
    assert calls == ["native", "discover"]


@pytest.mark.parametrize("entry", [sglang_fl.activate_platform, sglang_fl.load_plugin])
def test_policy_requires_a_wheel_with_the_api(monkeypatch, entry):
    monkeypatch.setenv("SGLANG_FL_REQUIRE_NATIVE_ENQUEUES", "1")
    monkeypatch.setattr(sglang_fl, "_plugin_loaded", False)
    monkeypatch.setitem(sys.modules, "torch_fl", SimpleNamespace(native_host=object()))

    with pytest.raises(RuntimeError, match="require_native_enqueues"):
        entry()
    assert not sglang_fl.is_plugin_loaded()


def test_policy_rejects_cuda_torch_before_loading_torch_fl(monkeypatch):
    monkeypatch.setenv("SGLANG_FL_REQUIRE_NATIVE_ENQUEUES", "1")
    monkeypatch.setattr(
        sglang_fl, "torch", SimpleNamespace(_C=SimpleNamespace(_has_cuda=True))
    )
    monkeypatch.setitem(sys.modules, "torch_fl", None)

    with pytest.raises(RuntimeError, match="CPU-only PyTorch"):
        sglang_fl.activate_platform()
