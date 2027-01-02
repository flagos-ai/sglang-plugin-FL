# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise the platform constructor with native and legacy capability APIs."""

from types import SimpleNamespace

import msgspec
import pytest
from triton.backends import backends

from sglang_fl import utils
from sglang_fl.platform import PlatformFL


class _Capabilities(msgspec.Struct, frozen=True):
    supports_triton: bool = False
    graph_capture: bool = True


def _platform(monkeypatch, vendor="mthreads", device="musa"):
    info = SimpleNamespace(
        vendor_name=vendor,
        device_type=device,
        dispatch_key=device.upper(),
        device_count=1,
    )
    monkeypatch.setattr(utils, "get_device_info", lambda: info)
    return PlatformFL()


@pytest.fixture
def driver(monkeypatch):
    for key in ("mthreads", "musa"):
        monkeypatch.delitem(backends, key, raising=False)
    calls = []

    def active():
        calls.append(True)
        return True

    return SimpleNamespace(driver=SimpleNamespace(is_active=active)), calls


@pytest.mark.parametrize("key", ["mthreads", "musa"])
def test_active_triton_is_instance_local(monkeypatch, driver, key):
    backend, calls = driver
    monkeypatch.setitem(backends, key, backend)
    inherited = _Capabilities()
    monkeypatch.setattr(PlatformFL, "capabilities", inherited, raising=False)
    platform = _platform(monkeypatch)
    assert platform.capabilities == _Capabilities(supports_triton=True)
    assert PlatformFL.capabilities is inherited
    assert _platform(monkeypatch, "nvidia", "cuda").capabilities is inherited
    assert _platform(monkeypatch, "mthreads", "cuda").capabilities is inherited
    assert _platform(monkeypatch, "other", "musa").capabilities is inherited
    assert len(calls) == 1


def test_missing_or_inactive_musa_driver_keeps_defaults(monkeypatch, driver):
    inherited = _Capabilities()
    monkeypatch.setattr(PlatformFL, "capabilities", inherited, raising=False)
    assert _platform(monkeypatch).capabilities is inherited
    backend, _ = driver
    backend.driver.is_active = lambda: False
    monkeypatch.setitem(backends, "mthreads", backend)
    assert _platform(monkeypatch).capabilities is inherited


def test_legacy_interface_skips_driver_probe(monkeypatch, driver):
    backend, calls = driver
    monkeypatch.setitem(backends, "mthreads", backend)
    legacy = object()
    monkeypatch.setattr(PlatformFL, "capabilities", legacy, raising=False)
    assert _platform(monkeypatch).capabilities is legacy
    assert not calls


def test_installed_sglang_allocator_policy(monkeypatch, driver):
    from sglang.srt.platforms.interface import SRTPlatform

    backend, calls = driver
    monkeypatch.setitem(backends, "mthreads", backend)
    platform = _platform(monkeypatch)
    if not hasattr(getattr(SRTPlatform, "capabilities", None), "supports_triton"):
        assert not calls
        return

    # Test the actual upstream switch without launching a device kernel.
    import torch
    from sglang.srt.mem_cache.allocator import paged

    monkeypatch.setattr(paged, "current_platform", platform)
    allocator = paged.PagedTokenToKVPoolAllocator(
        size=256,
        page_size=128,
        dtype=torch.float16,
        device="cpu",
        kvcache=None,
        need_sort=False,
    )
    assert allocator.use_triton_kernels is True
