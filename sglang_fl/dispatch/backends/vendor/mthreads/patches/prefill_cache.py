# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast
from collections import OrderedDict
from inspect import unwrap

from ._function_patch import install_body_patches

_LEASE_AGE_TOKENS = 8 * 16384
_MAX_LEASES = 2
_MAX_LEASE_TOKENS = 512 * 1024
_MAX_PREFIX_LOSS_HISTORY = 8192


def _uses_resident_prefill_cache(cache):
    from sglang.srt.runtime_context import get_disagg

    return (
        get_disagg().disaggregation_mode == "prefill"
        and cache.host_memory_mode == "cache"
        and cache.buffer_pipeline is None
    )


def _release_lease(cache, request, *args, **kwargs):
    leases = getattr(cache, "_fl_prefetch_prefix_leases", None)
    if leases and request in leases:
        node, receipt, _, _ = leases[request]
        cache.dec_host_lock_ref(node, receipt)
        del leases[request]


def _clear_prefetch_state(cache):
    for request in tuple(getattr(cache, "_fl_prefetch_prefix_leases", ())):
        _release_lease(cache, request)
    losses = getattr(cache, "_fl_prefix_loss_history", None)
    if losses is not None:
        losses.clear()


def _hold_recent_prefix(cache, request, node, prefix_tokens):
    if node is None or prefix_tokens <= 0 or not _uses_resident_prefill_cache(cache):
        return
    leases = getattr(cache, "_fl_prefetch_prefix_leases", None)
    if leases is None:
        leases = cache._fl_prefetch_prefix_leases = {}
    _release_lease(cache, request)
    capacity = cache.cache_controller.mem_pool_host.size
    remaining = min(_MAX_LEASE_TOKENS, capacity // 8) - sum(
        span for _, _, span, _ in leases.values()
    )
    if len(leases) < _MAX_LEASES and prefix_tokens <= remaining:
        receipt = cache.inc_host_lock_ref(node).to_dec_params()
        deadline = getattr(cache, "_fl_lease_clock", 0) + _LEASE_AGE_TOKENS
        leases[request] = (node, receipt, prefix_tokens, deadline)


def _expire_prefetch_leases(scheduler):
    if not scheduler.enable_hicache_storage:
        return
    cache = scheduler.tree_cache
    if not _uses_resident_prefill_cache(cache):
        return
    clock = scheduler.processed_tokens_counter
    if clock < getattr(cache, "_fl_lease_clock", 0):
        _clear_prefetch_state(cache)
    cache._fl_lease_clock = clock
    for request, (_, _, _, deadline) in tuple(
        getattr(cache, "_fl_prefetch_prefix_leases", {}).items()
    ):
        if clock >= deadline:
            _release_lease(cache, request)


def _allow_prefix_requery(cache, request):
    if not _uses_resident_prefill_cache(cache):
        return True
    history = getattr(cache, "_fl_prefix_loss_history", None)
    if history is None:
        history = cache._fl_prefix_loss_history = OrderedDict()
    if request in history:
        return False
    history[request] = None
    if len(history) > _MAX_PREFIX_LOSS_HISTORY:
        history.popitem(last=False)
    return True


def _route_insert_lease(body, callback):
    branches = [
        node
        for node in body
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "insert_result.host_insert_dropped"
        and node.orelse
        and ast.unparse(node.orelse[-1])
        == "self._resolve_storage_prefetch_tokens(request, insert_result.prefix_len)"
    ]
    if len(branches) != 1:
        return False
    branches[0].orelse.extend(ast.parse(
        "if loaded_from_storage > 0:\n"
        f"    {callback}(self, request, insert_result.inserted_host_node, "
        "operation.storage_start + completed_tokens)"
    ).body)
    return True


def _route_lease_clock(body, callback):
    indices = [
        i for i, node in enumerate(body)
        if ast.unparse(node) == "self.process_pending_chunked_abort()"
    ]
    if len(indices) != 1:
        return False
    index = indices[0] + 1
    body[index:index] = ast.parse(f"{callback}(self)").body
    return True


def _route_prefix_requery(body, callback):
    indices = [
        i for i, node in enumerate(body)
        if ast.unparse(node) == "self._retry_storage_prefetch(req)"
    ]
    if len(indices) != 1:
        return False
    index = indices[0]
    if index == 0 or not ast.unparse(body[index - 1]).startswith("logger.warning("):
        return False
    index -= 1
    body[index:index] = ast.parse(
        f"if not {callback}(self.tree_cache, req.cache_request_handle):\n"
        "    req.storage_prefetch_last_match_len = current_match_len\n"
        "    return False"
    ).body
    return True


def setup_prefill_cache() -> None:
    from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from sglang.srt.utils import is_musa

    if not is_musa():
        return
    if not install_body_patches(
        (
            (UnifiedRadixCache._handle_prefetch_result, _route_insert_lease, _hold_recent_prefix),
            (
                unwrap(
                    SchedulerDisaggregationPrefillMixin.get_next_disagg_prefill_batch_to_run
                ),
                _route_lease_clock,
                _expire_prefetch_leases,
            ),
            (Scheduler._prefetch_after_device_hit_loss, _route_prefix_requery, _allow_prefix_requery),
        )
    ):
        return
    path = "sglang.srt.mem_cache.unified_radix_cache.UnifiedRadixCache."
    for method in ("finish_storage_prefetch_admission", "discard_storage_prefetch_accounting"):
        HookRegistry.register(path + method, _release_lease, HookType.BEFORE)
    HookRegistry.register(path + "reset", _clear_prefetch_state, HookType.BEFORE)
