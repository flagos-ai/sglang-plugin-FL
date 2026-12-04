# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast
from inspect import unwrap
from itertools import chain

from ._function_patch import install_body_patches

_AGE_TOKENS = 8 * 16384
_MIN_PREFILL_METADATA_SLOTS = 64


def _prefill_metadata_slots(running_requests):
    return max(running_requests * 2, _MIN_PREFILL_METADATA_SLOTS)


def _route_prefill_metadata(body, callback):
    matches = [
        node
        for node in ast.walk(ast.Module(body=body, type_ignores=[]))
        if isinstance(node, ast.Assign)
        and ast.unparse(node) == "buffer_size = self.max_running_requests * 2"
    ]
    if len(matches) != 1:
        return False
    matches[0].value = ast.parse(f"{callback}(self.max_running_requests)", mode="eval").body
    return True


def _bootstrap_order(queue, polls, ready):
    scheduler = queue.scheduler
    parked = chain(
        scheduler.waiting_queue,
        scheduler.disagg_prefill_inflight_queue,
        (scheduler.chunked_req,) if scheduler.chunked_req is not None else (),
    )
    order = sorted(enumerate(zip(queue.queue, polls)), key=lambda pair: pair[1][1] != ready)
    return order, any(request.pending_bootstrap for request in parked)


def _route_bootstrap_order(body, callback):
    loops = [
        (index, node)
        for index, node in enumerate(body)
        if isinstance(node, ast.For)
        and ast.unparse(node.iter) == "enumerate(zip(self.queue, polls))"
    ]
    if len(loops) != 1:
        return False
    index, loop = loops[0]
    matches = [
        node
        for node in ast.walk(loop)
        if isinstance(node, ast.If)
        and ast.unparse(node.test)
        == "not req.is_retracted and self.can_prefill_before_bootstrap(req)"
    ]
    if len(matches) != 1:
        return False
    allow = matches[0]
    admitted = [
        i
        for i, part in enumerate(allow.body)
        if ast.unparse(part) == "req.prefill_attempt_count += 1"
    ]
    if len(admitted) != 1:
        return False
    allow.test = ast.parse(
        "not req.is_retracted and self.can_prefill_before_bootstrap(req) and "
        "(get_disagg().disaggregation_decode_allocation_policy == 'prefill_complete' "
        "or (not _fl_optimistic_used "
        "and self.req_to_metadata_buffer_idx_allocator.available_size() > 1))",
        mode="eval",
    ).body
    allow.body[admitted[0]:admitted[0]] = ast.parse("_fl_optimistic_used = True").body
    before = ast.parse(
        f"_fl_bootstrap_order, _fl_optimistic_used = {callback}"
        "(self, polls, KVPoll.WaitingForInput)"
    ).body
    body[index:index] = before
    loop.iter = ast.Name(id="_fl_bootstrap_order", ctx=ast.Load())
    return True


def _retire_before_preallocate(body, callback):
    polling = [
        node
        for node in body
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "self.polling_count % self.polling_interval == 0"
    ]
    if len(polling) != 1:
        return False
    steps = polling[0].body
    threshold = "get_disagg().disaggregation_decode_host_receive_threshold"
    preallocate = ast.parse(
        "req_conns, _ = self.disagg_decode_prealloc_queue.pop_preallocated()\n"
        "self.disagg_decode_transfer_queue.extend(req_conns)"
    )
    preallocate_shape = ast.dump(preallocate)
    gates = {
        ast.unparse(node.test): i
        for i, node in enumerate(steps)
        if isinstance(node, ast.If)
        and ast.dump(ast.Module(body=node.body, type_ignores=[])) == preallocate_shape
        and not node.orelse
    }
    if gates.keys() != {f"{threshold} == 1", f"{threshold} < 1"}:
        return False
    before, after = gates[f"{threshold} == 1"], gates[f"{threshold} < 1"]
    if before >= after:
        return False
    steps[after:after + 1] = steps[after].body
    del steps[before]
    return True


def _ordered_prefill(scheduler, remaining_tokens):
    from sglang.srt.disaggregation.utils import DisaggregationMode

    cache = scheduler.tree_cache
    waiting = scheduler.waiting_queue
    if (
        scheduler.disaggregation_mode is not DisaggregationMode.PREFILL
        or not scheduler.enable_hicache_storage
        or cache.host_memory_mode != "cache"
        or cache.buffer_pipeline is not None
        or scheduler.chunked_prefill_size != 16384
        or scheduler.schedule_policy != "shortest-prefill-first"
    ):
        return waiting

    confirmed = [req for req in waiting if not req.pending_bootstrap]
    deferred = [req for req in waiting if req.pending_bootstrap]
    aged = [
        req
        for req in confirmed
        if req.arrival_processed_tokens is not None
        and scheduler.processed_tokens_counter - req.arrival_processed_tokens >= _AGE_TOKENS
        and not cache.has_ongoing_prefetch(req.cache_request_handle)
        and (
            scheduler.chunked_req is None
            or scheduler.policy._shortest_prefill_work(req) <= remaining_tokens
        )
    ]
    if aged:
        oldest = min(aged, key=lambda req: (req.arrival_processed_tokens, str(req.rid)))
        confirmed.remove(oldest)
        confirmed.insert(0, oldest)
    return confirmed + deferred


def _route_prefill_order(body, callback):
    matches = [
        loop
        for loop in body
        if isinstance(loop, ast.For)
        and ast.unparse(loop.target) == "req"
        and ast.unparse(loop.iter) == "self.waiting_queue"
    ]
    if len(matches) != 1:
        return False
    matches[0].iter = ast.parse(
        f"{callback}(self, adder.rem_chunk_tokens or 0)", mode="eval"
    ).body
    return True


def apply_pd_interlock_patches() -> None:
    from sglang.srt.disaggregation.decode import SchedulerDisaggregationDecodeMixin
    from sglang.srt.disaggregation.prefill import PrefillBootstrapQueue
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.utils import is_musa

    if not is_musa():
        return
    install_body_patches(
        (
            (Scheduler.init_disaggregation, _route_prefill_metadata, _prefill_metadata_slots),
            (
                unwrap(PrefillBootstrapQueue.pop_bootstrapped),
                _route_bootstrap_order,
                _bootstrap_order,
            ),
            (Scheduler._get_new_batch_prefill_raw, _route_prefill_order, _ordered_prefill),
            (
                unwrap(SchedulerDisaggregationDecodeMixin.process_decode_queue),
                _retire_before_preallocate,
                None,
            ),
        )
    )
