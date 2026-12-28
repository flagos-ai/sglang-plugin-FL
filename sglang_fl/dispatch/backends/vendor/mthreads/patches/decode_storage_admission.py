# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast
from contextvars import ContextVar
from dataclasses import dataclass
from sys import modules

from ._function_patch import install_body_patches

_lookup_storage = ContextVar("sglang_fl_decode_lookup_storage", default=True)


@dataclass
class _Admission:
    pending: bool = True
    host_lock: tuple | None = None


def _ready(queue, request):
    admission = getattr(request, "_fl_l3_admission", None)
    if admission is None or not admission.pending:
        return True
    handle = request.req.cache_request_handle
    if not queue.tree_cache.check_prefetch_progress(handle):
        return False
    queue.tree_cache.pop_prefetch_loaded_tokens(handle)
    admission.pending = False
    return True


def _match(queue, request):
    token = _lookup_storage.set(getattr(request, "_fl_l3_admission", None) is None)
    try:
        return queue._match_prefix_and_lock(request.req)
    finally:
        _lookup_storage.reset(token)


def _cancel(queue, request):
    from sglang.srt.mem_cache.base_prefix_cache import CacheRequestOutcome

    admission = getattr(request, "_fl_l3_admission", None)
    if admission is not None and admission.pending:
        queue.tree_cache.finish(request.req.cache_request_handle, CacheRequestOutcome.ABORT)
        admission.pending = False


def _defer(queue, request, match):
    from sglang.srt.mem_cache.base_prefix_cache import CacheRequestOutcome

    queue._start_hicache_prefetch(request.req, match)
    if (
        match is None
        or match.l3_storage_hit_length <= 0
        or getattr(queue.tree_cache, "host_memory_mode", None) != "cache"
    ):
        return False
    if not match.prefetch_registered:
        queue.tree_cache.finish(request.req.cache_request_handle, CacheRequestOutcome.ABORT)
        match.l3_storage_hit_length = 0
        return False
    request._fl_l3_admission = _Admission()
    queue.tree_cache.unlock(request.req.lock)
    request.req.lock = None
    return True


def _pin(queue, request, match):
    admission = getattr(request, "_fl_l3_admission", None)
    if admission is not None and match.l2_host_hit_length > 0:
        node = match.last_host_node
        receipt = queue.tree_cache.inc_host_lock_ref(node).to_dec_params()
        admission.host_lock = (node, receipt)


def _release(queue, request):
    admission = getattr(request, "_fl_l3_admission", None)
    if admission is not None and admission.host_lock is not None:
        queue.tree_cache.dec_host_lock_ref(*admission.host_lock)
        admission.host_lock = None


def _release_before_cleanup(queue, decode_req):
    _release(queue, decode_req)


def _release_after_load_back(result, queue, dr):
    if result and dr.hicache_restore_lock is not None:
        _release(queue, dr)


def _route_prefix_match(body, callback):
    nodes = tuple(ast.walk(ast.Module(body=body, type_ignores=[])))
    lookups = [
        node for node in nodes
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "self.scheduler.enable_decode_hicache and self.tree_cache.enable_storage"
    ]
    nodes_to_keep = [
        node for node in nodes
        if isinstance(node, ast.IfExp)
        and ast.unparse(node) == "result.last_host_node if l3_storage_hit_length > 0 else None"
    ]
    if len(lookups) != 1 or len(nodes_to_keep) != 1:
        return False
    enabled = f"{callback}._lookup_storage.get()"
    lookups[0].test = ast.parse(
        f"{enabled} and self.scheduler.enable_decode_hicache and self.tree_cache.enable_storage",
        mode="eval",
    ).body
    nodes_to_keep[0].test = ast.parse(
        f"l3_storage_hit_length > 0 or (not {enabled} and l2_host_hit_length > 0)",
        mode="eval",
    ).body
    return True


def _route_preallocate(body, callback):
    tree = ast.Module(body=body, type_ignores=[])
    nodes = tuple(ast.walk(tree))
    aborted = [
        node for node in nodes
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "isinstance(decode_req.req.finished_reason, FINISH_ABORT)"
    ]
    matches = [
        node for node in nodes
        if isinstance(node, ast.Assign)
        and ast.unparse(node) == "prefix_match = self._match_prefix_and_lock(decode_req.req)"
    ]
    room_checks = [
        (loop, index)
        for loop in nodes if isinstance(loop, ast.For)
        for index, step in enumerate(loop.body) if isinstance(step, ast.If)
        if ast.unparse(step.test) == "self.req_to_token_pool.available_size() <= 0"
    ]
    starts = [
        node for node in nodes
        if isinstance(node, ast.If)
        and [ast.unparse(step) for step in node.body] == [
            "self._start_hicache_prefetch(decode_req.req, prefix_match)",
            "if prefix_match is not None:\n    total_prefix_len = prefix_match.decode_prefix_len",
        ]
    ]
    if any(len(found) != 1 for found in (aborted, matches, room_checks, starts)):
        return False
    aborted[0].body[:0] = ast.parse(f"{callback}._cancel(self, decode_req)").body
    matches[0].value = ast.parse(f"{callback}._match(self, decode_req)", mode="eval").body
    loop, at = room_checks[0]
    loop.body[at:at] = ast.parse(
        f"if not {callback}._ready(self, decode_req):\n    continue"
    ).body
    starts[0].body = ast.parse(
        f"if {callback}._defer(self, decode_req, prefix_match):\n"
        "    continue\n"
        "if prefix_match is not None:\n"
        "    total_prefix_len = prefix_match.decode_prefix_len\n"
        f"    {callback}._pin(self, decode_req, prefix_match)"
    ).body
    return True


def setup_decode_storage_admission() -> None:
    from sglang.srt.disaggregation.decode import DecodePreallocQueue
    from sglang.srt.disaggregation.decode_hicache_mixin import DecodeHiCachePreallocMixin
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from sglang.srt.utils import is_musa

    if not is_musa():
        return
    callbacks = modules[__name__]
    if not install_body_patches(
        (
            (DecodePreallocQueue.pop_preallocated, _route_preallocate, callbacks),
            (DecodeHiCachePreallocMixin._build_decode_prefix_match, _route_prefix_match, callbacks),
        )
    ):
        return
    prefix = "sglang.srt.disaggregation.decode_hicache_mixin.DecodeHiCacheTransferMixin."
    HookRegistry.register(
        prefix + "_clean_hicache_prefetch_resources", _release_before_cleanup, HookType.BEFORE
    )
    HookRegistry.register(prefix + "_try_hicache_queue_load_back", _release_after_load_back, HookType.AFTER)
