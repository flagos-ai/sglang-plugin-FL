# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Bounded DP prefill coalescing across idle bursts and wave transitions."""

import math
import os
import time

import torch

LONG_PROMPT = 4096
MAX_WAVE_DEFER_STEPS = 0


def _exchange(state):
    from sglang.srt.managers.scheduler_components.dp_attn import exchange_sync_rows
    from sglang.srt.runtime_context import get_parallel

    tp = get_parallel().tp_group
    row = torch.tensor(state, dtype=torch.int64, device="cpu")
    rows = row.new_empty((tp.world_size, row.numel()))
    exchange_sync_rows(rows.flatten(), row, tp.cpu_group)
    return rows.tolist()


def defer_long_prefill(scheduler, running):
    """All TP ranks take the same exchange, even with an empty local queue."""
    wait = float(os.getenv("SGLANG_DP_IDLE_PREFILL_WAIT_S", "0"))
    if not math.isfinite(wait) or not 0 <= wait <= 0.5:
        raise ValueError("SGLANG_DP_IDLE_PREFILL_WAIT_S must be in [0, 0.5]")
    if not wait or not scheduler.require_mlp_sync:
        return False
    if getattr(scheduler, "prefill_delayer", None) is not None:
        raise ValueError("DP idle wait cannot be combined with PrefillDelayer")

    queue = scheduler.waiting_queue
    busy = (
        not running.is_empty()
        or scheduler.last_batch is not None
        or getattr(scheduler, "chunked_req", None) is not None
        or any(len(req.origin_input_ids) < LONG_PROMPT for req in queue)
    )
    chunk_goal = int(getattr(scheduler, "chunked_prefill_size", 0) or 0)
    full_level = 2 if chunk_goal > 0 else 1
    if chunk_goal > 0 and queue:
        queued_tokens = sum(len(req.origin_input_ids) for req in queue)
        first_len = len(queue[0].origin_input_ids)
        target_tokens = min(chunk_goal * 2, max(32768, first_len * 4))
        ready_level = 2 if queued_tokens >= target_tokens else 1
    else:
        ready_level = int(bool(queue))
    now = time.monotonic()
    deadline = getattr(scheduler, "_fl_prefill_deadline", None)
    # Never compare clocks across processes. A single timeout releases all.
    rows = _exchange((busy, ready_level, deadline is not None and now >= deadline))
    if (
        any(b or expired for b, _, expired in rows)
        or not any(ready for _, ready, _ in rows)
        or all(ready >= full_level for _, ready, _ in rows)
    ):
        scheduler._fl_prefill_deadline = None
        return False
    if deadline is None:
        scheduler._fl_prefill_deadline = now + wait
    return True


def _admissible_prefill_work(scheduler, running):
    running_bs = 0 if running.is_empty() else int(running.batch_size())
    has_chunked = int(getattr(scheduler, "chunked_req", None) is not None)
    waiting = getattr(scheduler, "waiting_queue", None) or ()
    get_alloc = getattr(scheduler, "get_num_allocatable_reqs", None)
    if callable(get_alloc):
        free_slots = max(0, int(get_alloc(running_bs, running_batch=running)))
    else:
        max_reqs = int(getattr(scheduler, "max_running_requests", 16) or 16)
        free_slots = max(0, max_reqs - running_bs)
    admissible_reqs = min(len(waiting), free_slots)
    admissible_tokens = 0
    for idx, req in enumerate(waiting):
        if idx >= admissible_reqs:
            break
        admissible_tokens += len(getattr(req, "origin_input_ids", ()))
    return running_bs, has_chunked, admissible_reqs, admissible_tokens


def should_defer_wave_prefill(scheduler, running):
    """Keep prefill-decode cadence and wave admissions synchronized across DP."""
    from sglang.srt.runtime_context import get_parallel

    max_wave_steps = int(
        os.getenv("SGLANG_DP_WAVE_COALESCE_STEPS", str(MAX_WAVE_DEFER_STEPS))
    )
    if not 0 <= max_wave_steps <= 128:
        raise ValueError("SGLANG_DP_WAVE_COALESCE_STEPS must be in [0, 128]")

    dp_rank = int(getattr(get_parallel(), "attn_dp_rank", 0))
    running_bs, has_chunked, adm_reqs, adm_toks = _admissible_prefill_work(
        scheduler, running
    )
    rem = int(getattr(scheduler, "_prefill_decode_interval_remaining", 0))
    wave_steps = int(getattr(scheduler, "_fl_wave_defer_steps", 0))
    rows = _exchange(
        (
            dp_rank,
            running_bs,
            has_chunked,
            adm_reqs,
            adm_toks,
            int(rem <= 0),
            wave_steps,
        )
    )

    by_dp = {}
    for d_id, r_bs, chunked, a_reqs, a_toks, _, _ in rows:
        prev = by_dp.get(d_id)
        if prev is None:
            by_dp[d_id] = (r_bs, chunked, a_reqs, a_toks)
        else:
            by_dp[d_id] = (
                max(prev[0], r_bs),
                max(prev[1], chunked),
                min(prev[2], a_reqs),
                min(prev[3], a_toks),
            )

    dp_vals = tuple(by_dp.values())
    any_chunked = any(v[1] for v in dp_vals)
    total_running = sum(v[0] for v in dp_vals)
    min_running = min(v[0] for v in dp_vals)
    total_adm_reqs = sum(v[2] for v in dp_vals)
    total_adm_toks = sum(v[3] for v in dp_vals)
    any_interval_done = any(r[5] for r in rows)
    max_wave_seen = max(r[6] for r in rows)
    min_bs = int(getattr(scheduler, "prefill_decode_interval_min_bs", 6) or 6)

    if any_chunked or min_running < min_bs:
        scheduler._prefill_decode_interval_remaining = 0
        scheduler._fl_wave_defer_steps = 0
        return False

    adm_tok_thresh = 65536 if max_wave_steps > 0 else 32768
    adm_req_thresh = 16
    if total_adm_toks >= adm_tok_thresh or total_adm_reqs >= adm_req_thresh:
        scheduler._prefill_decode_interval_remaining = 0
        scheduler._fl_wave_defer_steps = 0
        return False

    if total_adm_reqs == 0:
        if not any_interval_done:
            scheduler._prefill_decode_interval_remaining = max(0, rem - 1)
        else:
            scheduler._prefill_decode_interval_remaining = 0
        scheduler._fl_wave_defer_steps = 0
        return True

    if not any_interval_done:
        scheduler._prefill_decode_interval_remaining = max(0, rem - 1)
        return True
    scheduler._prefill_decode_interval_remaining = 0

    if (
        max_wave_steps > 0
        and total_running >= 48
        and total_adm_reqs < adm_req_thresh
        and max_wave_seen < max_wave_steps
    ):
        scheduler._fl_wave_defer_steps = max_wave_seen + 1
        return True

    scheduler._fl_wave_defer_steps = 0
    return False


def should_defer_prefill_lockstep(scheduler, running):
    """Combine idle-burst and wave prefill coalescing in one TP exchange."""
    from sglang.srt.runtime_context import get_parallel

    wait = float(os.getenv("SGLANG_DP_IDLE_PREFILL_WAIT_S", "0"))
    if not math.isfinite(wait) or not 0 <= wait <= 0.5:
        raise ValueError("SGLANG_DP_IDLE_PREFILL_WAIT_S must be in [0, 0.5]")
    if wait and getattr(scheduler, "prefill_delayer", None) is not None:
        raise ValueError("DP idle wait cannot be combined with PrefillDelayer")
    if not getattr(scheduler, "prefill_decode_interval", 0):
        return defer_long_prefill(scheduler, running)
    if not wait:
        return should_defer_wave_prefill(scheduler, running)

    max_wave_steps = int(
        os.getenv("SGLANG_DP_WAVE_COALESCE_STEPS", str(MAX_WAVE_DEFER_STEPS))
    )
    if not 0 <= max_wave_steps <= 128:
        raise ValueError("SGLANG_DP_WAVE_COALESCE_STEPS must be in [0, 128]")

    queue = scheduler.waiting_queue
    busy = (
        not running.is_empty()
        or scheduler.last_batch is not None
        or getattr(scheduler, "chunked_req", None) is not None
        or any(len(req.origin_input_ids) < LONG_PROMPT for req in queue)
    )
    chunk_goal = int(getattr(scheduler, "chunked_prefill_size", 0) or 0)
    full_level = 2 if chunk_goal > 0 else 1
    if chunk_goal > 0 and queue:
        queued_tokens = sum(len(req.origin_input_ids) for req in queue)
        first_len = len(queue[0].origin_input_ids)
        target_tokens = min(chunk_goal * 2, max(32768, first_len * 4))
        ready_level = 2 if queued_tokens >= target_tokens else 1
    else:
        ready_level = int(bool(queue))
    now = time.monotonic()
    deadline = getattr(scheduler, "_fl_prefill_deadline", None)

    dp_rank = int(getattr(get_parallel(), "attn_dp_rank", 0))
    running_bs, has_chunked, adm_reqs, adm_toks = _admissible_prefill_work(
        scheduler, running
    )
    rem = int(getattr(scheduler, "_prefill_decode_interval_remaining", 0))
    wave_steps = int(getattr(scheduler, "_fl_wave_defer_steps", 0))
    rows = _exchange(
        (
            int(busy),
            ready_level,
            int(deadline is not None and now >= deadline),
            dp_rank,
            running_bs,
            has_chunked,
            adm_reqs,
            adm_toks,
            int(rem <= 0),
            wave_steps,
        )
    )

    if not (
        any(r[0] or r[2] for r in rows)
        or not any(r[1] for r in rows)
        or all(r[1] >= full_level for r in rows)
    ):
        if deadline is None:
            scheduler._fl_prefill_deadline = now + wait
        return True
    scheduler._fl_prefill_deadline = None

    by_dp = {}
    for _, _, _, d_id, r_bs, chunked, a_reqs, a_toks, _, _ in rows:
        prev = by_dp.get(d_id)
        if prev is None:
            by_dp[d_id] = (r_bs, chunked, a_reqs, a_toks)
        else:
            by_dp[d_id] = (
                max(prev[0], r_bs),
                max(prev[1], chunked),
                min(prev[2], a_reqs),
                min(prev[3], a_toks),
            )

    dp_vals = tuple(by_dp.values())
    any_chunked = any(v[1] for v in dp_vals)
    total_running = sum(v[0] for v in dp_vals)
    min_running = min(v[0] for v in dp_vals)
    total_adm_reqs = sum(v[2] for v in dp_vals)
    total_adm_toks = sum(v[3] for v in dp_vals)
    any_interval_done = any(r[8] for r in rows)
    max_wave_seen = max(r[9] for r in rows)
    min_bs = int(getattr(scheduler, "prefill_decode_interval_min_bs", 6) or 6)

    if any_chunked or min_running < min_bs:
        scheduler._prefill_decode_interval_remaining = 0
        scheduler._fl_wave_defer_steps = 0
        return False

    adm_tok_thresh = 65536 if max_wave_steps > 0 else 32768
    adm_req_thresh = 16
    if total_adm_toks >= adm_tok_thresh or total_adm_reqs >= adm_req_thresh:
        scheduler._prefill_decode_interval_remaining = 0
        scheduler._fl_wave_defer_steps = 0
        return False

    if total_adm_reqs == 0:
        if not any_interval_done:
            scheduler._prefill_decode_interval_remaining = max(0, rem - 1)
        else:
            scheduler._prefill_decode_interval_remaining = 0
        scheduler._fl_wave_defer_steps = 0
        return True

    if not any_interval_done:
        scheduler._prefill_decode_interval_remaining = max(0, rem - 1)
        return True
    scheduler._prefill_decode_interval_remaining = 0

    if (
        max_wave_steps > 0
        and total_running >= 48
        and total_adm_reqs < adm_req_thresh
        and max_wave_seen < max_wave_steps
    ):
        scheduler._fl_wave_defer_steps = max_wave_seen + 1
        return True

    scheduler._fl_wave_defer_steps = 0
    return False
