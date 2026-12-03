# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Allow MUSA DSA mHC to use SGLang's native scattered residual layout."""

import ast
from contextlib import contextmanager
from contextvars import ContextVar

from ._function_patch import install_body_patches

_scattered_batch = ContextVar("musa_mhc_scattered_batch", default=None)


def _musa_mhc_eligible(is_dsa, is_mhc):
    from sglang.srt.utils import is_musa

    return is_dsa and is_mhc and is_musa()


def _extend_platform_predicate(body, callback):
    tree = ast.Module(body=body, type_ignores=[])
    platform = ast.dump(ast.parse("_is_cuda or _is_npu", mode="eval").body)
    matches = [
        (node, index)
        for node in ast.walk(tree)
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And)
        for index, operand in enumerate(node.values)
        if ast.dump(operand) == platform
    ]
    if len(matches) != 1:
        return False
    node, index = matches[0]
    original = node.values[index]
    expression = f"_is_cuda or _is_npu or {callback}(is_dsa, is_mhc)"
    node.values[index] = ast.copy_location(
        ast.parse(expression, mode="eval").body, original
    )
    return True


@contextmanager
def _track_scattered_batch(batch, active):
    token = _scattered_batch.set(batch if active else None)
    try:
        yield
    finally:
        _scattered_batch.reset(token)


def _scope_reference_batch(body, callback):
    matches = [
        item
        for item in body
        if isinstance(item, ast.With)
        and any(
            isinstance(entry.context_expr, ast.Call)
            and isinstance(entry.context_expr.func, ast.Attribute)
            and entry.context_expr.func.attr == "scoped"
            and any(
                keyword.arg == "attn_input_scattered"
                for keyword in entry.context_expr.keywords
            )
            for entry in item.items
        )
    ]
    if len(matches) != 1:
        return False
    matches[0].items.append(
        ast.withitem(
            context_expr=ast.parse(f"{callback}(forward_batch, flag)", mode="eval").body
        )
    )
    return True


def _use_reference_prenorm_splits(body, callback):
    calls = [
        node
        for node in ast.walk(ast.Module(body=body, type_ignores=[]))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_compute_num_split_for_mhc_pre"
    ]
    if len(calls) != 1:
        return False
    calls[0].func.id = callback
    return True


def _reference_prenorm_splits(num_tokens, hc_hidden_size):
    from sglang.kernels.ops.layernorm.mhc import _compute_num_split_for_mhc_pre

    batch = _scattered_batch.get()
    # Preserve the replicated reduction order when each rank sees fewer rows.
    reference_rows = num_tokens if batch is None else batch.input_ids.shape[0]
    return _compute_num_split_for_mhc_pre(reference_rows, hc_hidden_size)


def try_mhc_scattered_tp_sum(group, output, value):
    if _scattered_batch.get() is None:
        return False

    from sglang.srt.runtime_context import get_parallel

    if group is not get_parallel().tp_group:
        return False

    # Match the ordinary prefill's sum backend and order. The full input
    # may alias the destination and all_reduce is allowed to update its input.
    reduced = group.all_reduce(value.clone())
    local = reduced.narrow(0, group.rank_in_group * output.shape[0], output.shape[0])
    output.copy_(local)
    return True


def _reuse_attention_output_storage(body, callback):
    tree = ast.Module(body=body, type_ignores=[])
    target = "parallel.tp_group.reduce_scatter_tensor(shard, hidden_states)"
    matches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and ast.unparse(node) == target
    ]
    if len(matches) != 1:
        return False
    node = matches[0]
    node.func = ast.Name(id=callback, ctx=ast.Load())
    node.args.insert(0, ast.parse("parallel.tp_group", mode="eval").body)
    return True


def _sum_consumed_attention_output(group, shard, hidden_states):
    if _scattered_batch.get() is None:
        group.reduce_scatter_tensor(shard, hidden_states)
        return
    # The owning boundary overwrites this full buffer with the post-MHC
    # AllGather. Keep the ordinary AllReduce order without a full input clone.
    reduced = group.all_reduce(hidden_states)
    if reduced is not hidden_states:
        shard.copy_(
            reduced.narrow(0, group.rank_in_group * shard.shape[0], shard.shape[0])
        )


def setup_musa_mhc_input_scatter():
    try:
        from sglang.kernels.ops.layernorm import mhc
        from sglang.srt.layers.layer_boundary import prepare
        from sglang.srt.layers.layer_boundary.adapters.attention import AttnTpContext
    except ImportError as error:
        missing = {
            "sglang.kernels.ops.layernorm",
            "sglang.kernels.ops.layernorm.mhc",
            "sglang.srt.layers.layer_boundary",
            "sglang.srt.layers.layer_boundary.prepare",
            "sglang.srt.layers.layer_boundary.adapters.attention",
        }
        if error.name not in missing:
            raise
        return
    context = getattr(AttnTpContext.maybe_input_scattered, "__wrapped__", None)
    if context is None:
        return

    if not install_body_patches(
        (
            (
                AttnTpContext.init_context,
                _extend_platform_predicate,
                _musa_mhc_eligible,
            ),
            (context, _scope_reference_batch, _track_scattered_batch),
            (mhc.mhc_pre, _use_reference_prenorm_splits, _reference_prenorm_splits),
            (
                prepare._tp_reduce_scatter_update_read_gather,
                _reuse_attention_output_storage,
                _sum_consumed_attention_output,
            ),
        )
    ):
        raise RuntimeError("SGLang's MHC input-scatter contract changed")
