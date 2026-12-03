# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import gc

import pytest
import torch

from sglang_fl.dispatch.backends.vendor.mthreads.patches._hicache_d2h_2d import (
    wrap_page_first_direct_d2h,
)
from sglang_fl.dispatch.backends.vendor.mthreads.patches.hicache_host_alloc import (
    _allocate_registered_musa_host_pool,
    registered_host_geometry,
)

pytestmark = pytest.mark.skipif(
    not hasattr(torch, "musa") or not torch.musa.is_available(), reason="MUSA required"
)


def test_registered_host_pool_lives_with_view():
    size_mib = 4 * 1024**2
    pool = _allocate_registered_musa_host_pool(
        (size_mib * 2,), torch.uint8, size_mib * 2, size_mib
    )
    view = pool[size_mib - 64 : size_mib + 64]
    del pool
    assert view.is_pinned(device="musa")
    view.copy_(torch.arange(128, dtype=torch.uint8))
    device = torch.empty_like(view, device="musa")
    for offset in (0, 64):
        device[offset : offset + 64].copy_(
            view[offset : offset + 64], non_blocking=True
        )
    torch.musa.synchronize()
    assert device.cpu().tolist() == list(range(128))


def test_coalesced_writeback_respects_registration_boundary():
    page = 4 * 1024**2
    host = _allocate_registered_musa_host_pool(
        (2, 2, page // 2), torch.uint8, page * 2, page
    )
    sources = [
        torch.full((2, page // 2), fill, device="musa", dtype=torch.uint8)
        for fill in (17, 71)
    ]
    pages = torch.arange(2, dtype=torch.int64)

    def scalar(*_args):
        pytest.fail("aligned registered pages should use split 2D copies")

    transfer = wrap_page_first_direct_d2h(scalar, registered_host_geometry)
    transfer(sources, [host], pages, pages, 1)
    torch.musa.synchronize()
    for layer, source in enumerate(sources):
        torch.testing.assert_close(host[:, layer], source.cpu(), rtol=0, atol=0)


def test_host_registration_failure_unwinds_before_propagating(monkeypatch):
    attempts = []
    released = []

    class Registration:
        def musaHostRegister(self, address, length, flags):
            attempts.append((address, length, flags))
            return 2 if len(attempts) == 3 else 0

        def musaHostUnregister(self, address):
            released.append(address)
            return 0

    driver = Registration()
    monkeypatch.setattr(torch.musa, "musart", lambda: driver)
    page = 4 * 1024
    with pytest.raises(RuntimeError, match="host registration failed"):
        _allocate_registered_musa_host_pool((page * 3,), torch.uint8, page * 3, page)
    gc.collect()
    assert [length for _, length, _ in attempts] == [page] * 3
    assert released == [attempts[1][0], attempts[0][0]]
