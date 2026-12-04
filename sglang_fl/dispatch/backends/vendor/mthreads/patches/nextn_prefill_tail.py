# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Keep one output row per request from GLM's single-layer NextN prefill."""

import ast
from contextvars import ContextVar
from dataclasses import dataclass

import torch
from sglang.srt.plugins.hook_registry import HookRegistry, HookType

from ._function_patch import install_body_patch

_plan = ContextVar("musa_nextn_prefill_tail", default=None)


@dataclass(frozen=True)
class TailPlan:
    batch: object
    rows: int
    indices: torch.Tensor


def _scope_tail(original, model, input_ids, positions, forward_batch, *args, **kwargs):
    from sglang.srt.model_executor.forward_batch_info import (
        CaptureHiddenMode,
        ForwardMode,
    )

    starts, lengths = forward_batch.extend_start_loc, forward_batch.extend_seq_lens
    rows = input_ids.shape[0]
    if (
        input_ids.device.type != "musa"
        or not model.decoder.is_nextn
        or getattr(model.decoder.config, "model_type", None) != "glm5_next_text"
        or forward_batch.forward_mode is not ForwardMode.EXTEND
        or forward_batch.capture_hidden_mode is not CaptureHiddenMode.LAST
        or forward_batch.return_logprob
        or starts is None
        or lengths is None
        or starts.numel() != lengths.numel()
        or rows != forward_batch.extend_num_tokens
        or not 0 < starts.numel() < rows
        or torch.musa.is_current_stream_capturing()
    ):
        return original(model, input_ids, positions, forward_batch, *args, **kwargs)
    plan = TailPlan(forward_batch, rows, (starts + lengths - 1).long())
    token = _plan.set(plan)
    try:
        return original(model, input_ids, positions, forward_batch, *args, **kwargs)
    finally:
        _plan.reset(token)


def _plan_for(batch, tensor):
    plan = _plan.get()
    if plan is None or plan.batch is not batch or tensor.shape[0] != plan.rows:
        return None
    return plan


def _restore_rows(values, plan):
    result = values.new_zeros((plan.rows, *values.shape[1:]))
    result.index_copy_(0, plan.indices, values)
    return result


def forward_tail_dsa(backend, batch, args):
    """Attention only reads KV here. The existing full-batch KV writes are upstream."""
    query = args["q_nope"]
    plan = _plan_for(batch, query)
    if (
        plan is None
        or args["max_seqlen_q"] != 1
        or args["page_size"] != 1
        or args["page_table"].shape[0] != plan.rows
        or args["cache_seqlens"].shape[0] < plan.rows
    ):
        return None
    index = plan.indices
    lengths = args["cache_seqlens"].index_select(0, index)
    offsets = torch.arange(index.numel() + 1, dtype=torch.int32, device=query.device)
    key_offsets = torch.nn.functional.pad(
        torch.cumsum(lengths, dim=0, dtype=torch.int32), (1, 0)
    )
    rope = args["q_rope"]
    reduced = dict(
        args,
        q_nope=query.index_select(0, index),
        q_rope=rope.index_select(0, index) if rope is not None else None,
        page_table=args["page_table"].index_select(0, index),
        cache_seqlens=lengths,
        cu_seqlens_q=offsets,
        cu_seqlens_k=key_offsets,
    )
    result = _restore_rows(backend._forward_fa3(**reduced), plan)
    return result


def _forward_tail_mlp(layer, hidden_states, forward_batch, allocator):
    plan = _plan_for(forward_batch, hidden_states)
    if plan is None:
        return layer.mlp(hidden_states, forward_batch, allocator)

    from sglang.srt.layers.moe.moe_runner.base import moe_output_buffer_ctx
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE, get_forward

    fwd = get_forward()
    if (
        isinstance(layer.mlp, DeepseekV2MoE)
        and layer.mlp._enable_a2a_moe
        or fwd.defer_moe_finalize
        or fwd.mlp_reduce_scatter
    ):
        return layer.mlp(hidden_states, forward_batch, allocator)
    active = hidden_states.index_select(0, plan.indices)
    with moe_output_buffer_ctx(active):
        output = layer.mlp(active, forward_batch, allocator)
    restored = _restore_rows(output, plan)
    return restored


def _route_mlp(body, callback):
    calls = [
        node
        for node in ast.walk(ast.Module(body=body, type_ignores=[]))
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) == "self.mlp"
        and len(node.args) == 3
        and not node.keywords
    ]
    if len(calls) != 1:
        return False
    call = calls[0]
    call.func = ast.Name(id=callback, ctx=ast.Load())
    call.args.insert(0, ast.Name(id="self", ctx=ast.Load()))
    return True


def install_nextn_prefill_tail():
    from sglang.srt.models.deepseek_v2 import DeepseekV2DecoderLayer

    if not install_body_patch(
        DeepseekV2DecoderLayer.forward, _route_mlp, _forward_tail_mlp
    ):
        raise RuntimeError(
            "The NextN FFN call does not match the qualified plugin seam"
        )
    HookRegistry.register(
        "sglang.srt.models.deepseek_nextn.DeepseekModelNextN.forward",
        _scope_tail,
        HookType.AROUND,
    )
