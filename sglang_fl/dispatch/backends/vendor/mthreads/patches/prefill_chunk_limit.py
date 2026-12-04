# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from functools import wraps
from inspect import signature

_MAX_PREFILL_TOKENS = 16 * 1024
_MAX_SHORT_RESERVATION = 8 * 1024


def _with_ready_short_reservation(upstream, shortest_policy, get_disagg):
    @wraps(upstream)
    def shortest_prefill_chunk_limit(
        self, chunked_req, waiting_queue, budget, page_size
    ):
        if (
            self.policy != shortest_policy
            or not waiting_queue
            or page_size <= 0
            or not 2 * page_size <= budget <= _MAX_PREFILL_TOKENS
            or get_disagg().disaggregation_mode != "prefill"
        ):
            return upstream(self, chunked_req, waiting_queue, budget, page_size)

        pending_prefetch = getattr(
            getattr(self, "tree_cache", None), "has_ongoing_prefetch", None
        )
        if not callable(pending_prefetch):
            return upstream(self, chunked_req, waiting_queue, budget, page_size)
        ready = [
            req
            for req in waiting_queue
            if not req.pending_bootstrap
            and not pending_prefetch(req.cache_request_handle)
        ]
        limit = upstream(self, chunked_req, ready, budget, page_size)
        if limit is None:
            return None
        # Leave at least one page for the running long request. The upstream
        # limiter still owns short-request eligibility and page accounting.
        pages = budget // page_size
        reserved_pages = min(_MAX_SHORT_RESERVATION // page_size, pages - 1)
        return max(limit, (pages - reserved_pages) * page_size)

    shortest_prefill_chunk_limit._sglang_fl_ready_short_reservation = True
    return shortest_prefill_chunk_limit


def apply_prefill_chunk_limit_patch() -> None:
    try:
        from sglang.srt.managers.schedule_policy import CacheAwarePolicy, SchedulePolicy
        from sglang.srt.runtime_context import get_disagg
    except ImportError:
        return
    original = getattr(SchedulePolicy, "shortest_prefill_chunk_limit", None)
    if original is None or getattr(
        original, "_sglang_fl_ready_short_reservation", False
    ):
        return
    if tuple(signature(original).parameters) != (
        "self",
        "chunked_req",
        "waiting_queue",
        "budget",
        "page_size",
    ):
        return
    SchedulePolicy.shortest_prefill_chunk_limit = _with_ready_short_reservation(
        original, CacheAwarePolicy.SHORTEST_PREFILL_FIRST, get_disagg
    )
