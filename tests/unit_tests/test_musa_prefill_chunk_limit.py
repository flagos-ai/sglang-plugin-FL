# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

from sglang_fl.dispatch.backends.vendor.mthreads.patches.prefill_chunk_limit import (
    _with_ready_short_reservation,
)


def _req(handle, pending=False):
    return SimpleNamespace(cache_request_handle=handle, pending_bootstrap=pending)


def test_prefill_reserves_only_for_ready_short_requests_and_keeps_long_budget():
    eligible = _req("ready")
    blocked = _req("blocked")
    bootstrap = _req("bootstrap", True)
    queue = [blocked, eligible, bootstrap]
    calls = []

    def upstream(owner, long, waiting, budget, page_size):
        calls.append(waiting)
        return 256 if waiting else None

    owner = SimpleNamespace(
        policy="shortest",
        tree_cache=SimpleNamespace(has_ongoing_prefetch=lambda rid: rid == "blocked"),
    )
    patched = _with_ready_short_reservation(
        upstream, "shortest", lambda: SimpleNamespace(disaggregation_mode="prefill")
    )
    assert patched(owner, object(), queue, 16384, 128) == 8192
    assert patched(owner, object(), [blocked, bootstrap], 16384, 128) is None
    assert calls == [[eligible], []]
    assert queue == [blocked, eligible, bootstrap]


def test_policy_unsupported_cache_or_non_prefill_reuses_original_queue():
    queue = [_req("ready")]
    calls = []

    def upstream(owner, long, waiting, budget, page_size):
        calls.append(waiting)
        return 1024

    owner = SimpleNamespace(policy="shortest")
    for mode in ("decode", "prefill"):
        patched = _with_ready_short_reservation(
            upstream, "shortest", lambda: SimpleNamespace(disaggregation_mode=mode)
        )
        assert patched(owner, object(), queue, 16384, 128) == 1024
    assert all(value is queue for value in calls)
