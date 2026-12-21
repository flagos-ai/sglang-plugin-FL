# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Install local TP8 communication only for the Qwen3.8 model."""

import logging
import os
import socket

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)


def groups():
    from sglang.srt.distributed.parallel_state import (
        get_attn_tp_group,
        get_moe_tp_group,
        get_tp_group,
    )

    unique = {}
    for group in (get_tp_group(), get_attn_tp_group(), get_moe_tp_group()):
        unique[id(group)] = group
    return tuple(unique.values())


def prepare():
    from sglang_fl.distributed.device_communicators.musa_custom_ar import (
        MusaCustomAllreduce,
    )

    for group in groups():
        if (
            group.world_size not in (2, 4, 8)
            or group.device.type != "musa"
            or not group.use_custom_allreduce
        ):
            continue
        if isinstance(group.ca_comm, MusaCustomAllreduce):
            continue
        devices = [None] * group.world_size
        properties = torch.musa.get_device_properties(group.device)
        dist.all_gather_object(
            devices,
            (socket.gethostname(), group.device.index, properties.name),
            group=group.cpu_group,
        )
        if len({entry[0] for entry in devices}) != 1 or any(
            entry[2] != "MTT S5000" for entry in devices
        ):
            continue
        can_access = all(
            peer == group.device.index
            or torch.musa.can_device_access_peer(group.device, peer)
            for _, peer, _ in devices
        )
        peer_access = [None] * group.world_size
        dist.all_gather_object(peer_access, can_access, group=group.cpu_group)
        if not all(peer_access):
            continue
        framework_communicator = getattr(group, "fl_communicator", None)
        if framework_communicator is not None:
            flagcx = framework_communicator._flagcx_comm
            if flagcx is not None and not flagcx.disabled:
                flagcx._use_inplace_all_reduce = True
        if group.ca_comm is not None:
            group.ca_comm.close()
        group.ca_comm = MusaCustomAllreduce(group.cpu_group, group.device)
        group._fl_qwen38_custom_ar = group.ca_comm
        logger.info(
            "Prepared Qwen3.8 custom AllReduce for local S5000 TP%d: "
            "BF16 1..320 rows, hidden widths 2560 and 10240; "
            "validated FlagCX messages use in-place output",
            group.world_size,
        )


def _destroy(original, self):
    communicator = getattr(self, "_fl_qwen38_custom_ar", None)
    if communicator is not None:
        communicator.close()
        self._fl_qwen38_custom_ar = None
        self.ca_comm = None
    return original(self)


def _sync_before_dp_extend(original, self, batch, *args, **kwargs):
    # Under DP attention + overlap scheduling on MUSA, draining the previous
    # overlapped decode step before entering a mixed EXTEND/IDLE step prevents
    # an H2D to_copy vs FlagCX stream-sync deadlock across DP ranks.
    if (
        getattr(self, "require_mlp_sync", False)
        and batch is not None
        and getattr(batch, "is_extend_in_batch", False)
        and getattr(self, "last_batch", None) is not None
        and hasattr(torch, "musa")
        and torch.musa.is_available()
    ):
        torch.musa.synchronize()
    return original(self, batch, *args, **kwargs)


def _should_defer_prefill_dp_lockstep(original, self, running_batch):
    from .qwen4_prefill import defer_long_prefill, should_defer_wave_prefill

    if not getattr(self, "require_mlp_sync", False):
        return original(self, running_batch)
    # Enter before local interval / queue branches to preserve collective order.
    if defer_long_prefill(self, running_batch):
        return True
    if not self.prefill_decode_interval:
        return original(self, running_batch)
    return should_defer_wave_prefill(self, running_batch)


def _dp_gather_musa(
    original,
    global_tokens,
    local_tokens,
    forward_batch,
    is_partial,
    cp_shard_counts=None,
):
    from sglang.srt.distributed.parallel_state import get_tp_group
    from sglang.srt.layers import dp_attention as dpa
    from sglang.srt.runtime_context import get_parallel

    # 1. Decode MUSA Graph capture: route BF16 dp_gather through
    # _dp_gather_via_all_reduce so MusaCustomAllreduce replaces FlagCX
    # reduce_scatter + all_gather (~8x faster per layer).
    if (
        cp_shard_counts is None
        and global_tokens.device.type == "musa"
        and global_tokens.dtype == torch.bfloat16
        and forward_batch.dp_padding_mode is not None
        and forward_batch.dp_padding_mode.is_max_len()
    ):
        ca_comm = getattr(get_tp_group(), "ca_comm", None)
        if ca_comm is not None and ca_comm.should_custom_ar(global_tokens):
            dpa._note_dp_gather_in_prefill_graph()
            dpa._dp_gather_via_all_reduce(
                global_tokens, local_tokens, forward_batch, is_partial, None
            )
            return

    # 2. Prefill equal-chunk zero-copy AllGather: when all DP ranks hold the
    # same token count (divisible by attn_tp_size) and local_tokens is
    # replicated across attn_tp (not is_partial), each TP rank directly slices
    # its 1/attn_tp_size shard and runs a single FlagCX AllGather into
    # global_tokens -- eliminating fill_(0), local memcpy, and halving MLink
    # ring traffic vs AllReduce across all 48 MLP + 48 PLE layers.
    if (
        not is_partial
        and cp_shard_counts is None
        and global_tokens.device.type == "musa"
        and global_tokens.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and global_tokens.is_contiguous()
        and local_tokens.is_contiguous()
        and not dpa.world_dp_gather_enabled()
    ):
        parallel = get_parallel()
        if parallel.attn_cp_size == 1:
            global_num_tokens = getattr(forward_batch, "global_num_tokens_cpu", None)
            attn_dp_size = parallel.attn_dp_size
            attn_tp_size = parallel.attn_tp_size
            if (
                global_num_tokens is not None
                and len(global_num_tokens) == attn_dp_size
                and attn_dp_size * attn_tp_size == get_tp_group().world_size
                and sum(global_num_tokens) == global_tokens.shape[0]
            ):
                min_n = min(global_num_tokens)
                max_n = max(global_num_tokens)
                fl_comm = getattr(get_tp_group(), "fl_communicator", None)
                if fl_comm is not None and min_n >= 1024:
                    if (
                        min_n == max_n
                        and max_n % attn_tp_size == 0
                        and local_tokens.shape[0] == max_n
                    ):
                        dpa._note_dp_gather_in_prefill_graph()
                        shard = max_n // attn_tp_size
                        start = parallel.attn_tp_rank * shard
                        fl_comm.all_gather(
                            global_tokens, local_tokens[start : start + shard]
                        )
                        return
                    if (
                        min_n >= 4096
                        and (
                            (max_n - min_n) <= 512
                            or (
                                min_n >= 8192
                                and max_n <= 32768
                                and (max_n - min_n) <= 4096
                            )
                        )
                        and local_tokens.shape[0]
                        == global_num_tokens[parallel.attn_dp_rank]
                    ):
                        dpa._note_dp_gather_in_prefill_graph()
                        n_pad = (
                            (max_n + attn_tp_size - 1) // attn_tp_size
                        ) * attn_tp_size
                        shard = n_pad // attn_tp_size
                        start = parallel.attn_tp_rank * shard
                        local_n = local_tokens.shape[0]
                        if local_n == n_pad:
                            local_slice = local_tokens[start : start + shard]
                        else:
                            end = start + shard
                            if end <= local_n:
                                local_slice = local_tokens[start:end]
                            else:
                                local_slice = local_tokens.new_zeros(
                                    (shard, *local_tokens.shape[1:])
                                )
                                avail = max(0, local_n - start)
                                if avail > 0:
                                    local_slice[:avail].copy_(
                                        local_tokens[start : start + avail]
                                    )
                        padded_global = global_tokens.new_empty(
                            (n_pad * attn_dp_size, *global_tokens.shape[1:])
                        )
                        fl_comm.all_gather(padded_global, local_slice)
                        dst = 0
                        for dp_idx, cnt in enumerate(global_num_tokens):
                            src = dp_idx * n_pad
                            global_tokens[dst : dst + cnt].copy_(
                                padded_global[src : src + cnt]
                            )
                            dst += cnt
                        return

    return original(
        global_tokens,
        local_tokens,
        forward_batch,
        is_partial,
        cp_shard_counts=cp_shard_counts,
    )


def _flagcx_full_mesh_context(forward_batch, tensor, *, min_rows, row_div):
    """Validate single-node 8xMTT S5000 full-mesh DP4/attn_tp=2 prefill invariants.

    Allows exact equal chunks or near-equal chunks (``max_n - min_n <= 64``),
    returning ``(parallel, fl_comm, global_num_tokens, n_pad)`` where ``n_pad``
    is rounded up to a multiple of ``row_div``.
    """
    if os.getenv("SGLANG_MUSA_FP32_TP_ALLREDUCE", "0") == "1":
        return None
    if (
        forward_batch is None
        or not isinstance(tensor, torch.Tensor)
        or tensor.device.type != "musa"
        or tensor.dtype != torch.bfloat16
        or tensor.ndim != 2
        or tensor.shape[1] < 1024
        or not tensor.is_contiguous()
    ):
        return None
    if torch.musa.is_current_stream_capturing():
        return None
    mode = getattr(forward_batch, "forward_mode", None)
    if mode is None or not mode.is_extend():
        return None

    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    if (
        parallel.attn_cp_size != 1
        or parallel.attn_dp_size != 4
        or parallel.attn_tp_size != 2
        or parallel.tp_size != 8
    ):
        return None
    tp_group = parallel.tp_group
    if (
        tp_group.world_size != 8
        or tp_group.rank_in_group != 2 * parallel.attn_dp_rank + parallel.attn_tp_rank
        or getattr(tp_group, "_fl_qwen38_custom_ar", None) is None
    ):
        return None
    fl_comm = getattr(tp_group, "fl_communicator", None)
    flagcx = getattr(fl_comm, "_flagcx_comm", None) if fl_comm is not None else None
    if flagcx is None or flagcx.disabled:
        return None

    global_num_tokens = getattr(forward_batch, "global_num_tokens_cpu", None)
    if global_num_tokens is None or len(global_num_tokens) != 4:
        return None
    min_n = min(global_num_tokens)
    max_n = max(global_num_tokens)
    if min_n < min_rows:
        return None
    if (max_n - min_n) > 64 and not (
        min_n >= 8192 and max_n <= 32768 and (max_n - min_n) <= 4096
    ):
        return None
    n_pad = ((max_n + row_div - 1) // row_div) * row_div
    return parallel, fl_comm, tuple(global_num_tokens), n_pad


def _mesh_attn_tp_all_reduce(original, input_):
    """Relay equal/near-equal TP2 AllReduce over TP8 FlagCX all-to-all (7 MLinks vs 1)."""
    from sglang_fl.dispatch.backends.vendor.mthreads import qwen38

    if not qwen38._active.get():
        return original(input_)
    ctx = _flagcx_full_mesh_context(
        qwen38._current_forward_batch.get(), input_, min_rows=4096, row_div=8
    )
    if ctx is None:
        return original(input_)
    parallel, fl_comm, global_num_tokens, n_pad = ctx
    local_n = global_num_tokens[parallel.attn_dp_rank]
    if input_.shape[0] != local_n:
        return original(input_)

    h = input_.shape[1]
    chunk = n_pad // 8
    if local_n == n_pad:
        work = input_
    else:
        work = input_.new_zeros((n_pad, h))
        work[:local_n].copy_(input_)

    recv = torch.empty((8, chunk, h), dtype=input_.dtype, device=input_.device)
    fl_comm.all_to_all(recv, work.view(8, chunk, h))
    pairs = recv.view(4, 2, chunk, h)
    pairs[:, 0].add_(pairs[:, 1])
    pairs[:, 1].copy_(pairs[:, 0])
    fl_comm.all_to_all(work.view(8, chunk, h), recv)
    del pairs, recv
    if work is not input_:
        input_.copy_(work[:local_n])
        del work
    return input_


def _try_tp8_rs_mesh_ag2_to_dp_local(forward_batch, hidden_states):
    """Replace TP8 AllReduce + dp_scatter with TP8 ReduceScatter + Mesh TP2 AllGather."""
    from sglang.srt.layers import dp_attention as dpa
    from sglang.srt.layers.layer_boundary import ops as lb_ops
    from sglang_fl.dispatch.backends.vendor.mthreads import qwen38

    if not qwen38._active.get():
        return None
    ctx = _flagcx_full_mesh_context(
        forward_batch, hidden_states, min_rows=4096, row_div=16
    )
    if ctx is None:
        return None
    parallel, fl_comm, global_num_tokens, n_pad = ctx
    h = hidden_states.shape[1]
    if hidden_states.shape[0] != sum(global_num_tokens):
        return None
    local_n = global_num_tokens[parallel.attn_dp_rank]
    expected_start = sum(global_num_tokens[: parallel.attn_dp_rank])
    local_start_pos, local_num_tokens = dpa.get_dp_local_info(forward_batch)
    if local_num_tokens != local_n or local_start_pos != expected_start:
        return None

    local_hidden_states = dpa.get_local_dp_buffer(lb_ops._dp_scatter_group())
    if (
        local_hidden_states.shape != (local_n, h)
        or local_hidden_states.dtype != hidden_states.dtype
        or local_hidden_states.device != hidden_states.device
        or not local_hidden_states.is_contiguous()
        or local_hidden_states.untyped_storage() is hidden_states.untyped_storage()
    ):
        return None

    dpa._note_dp_gather_in_prefill_graph()
    half = n_pad // 2
    chunk = n_pad // 16
    exact_equal = all(cnt == n_pad for cnt in global_num_tokens)
    if exact_equal:
        global_in = hidden_states
        local_out = local_hidden_states
    else:
        global_in = hidden_states.new_zeros((4 * n_pad, h))
        src = 0
        for dp_idx, cnt in enumerate(global_num_tokens):
            global_in[dp_idx * n_pad : dp_idx * n_pad + cnt].copy_(
                hidden_states[src : src + cnt]
            )
            src += cnt
        local_out = local_hidden_states.new_empty((n_pad, h))

    if parallel.attn_tp_rank == 0:
        own_half = local_out[:half]
        peer_half = local_out[half:]
    else:
        own_half = local_out[half:]
        peer_half = local_out[:half]

    fl_comm.reduce_scatter(own_half, global_in)
    if global_in is not hidden_states:
        del global_in
    a2a_r = torch.empty(
        (8, chunk, h), dtype=hidden_states.dtype, device=hidden_states.device
    )
    fl_comm.all_to_all(a2a_r, own_half.view(8, chunk, h))
    a2a_s = torch.empty_like(a2a_r)
    a2a_s[0::2].copy_(a2a_r[1::2])
    a2a_s[1::2].copy_(a2a_r[0::2])
    del a2a_r
    fl_comm.all_to_all(peer_half.view(8, chunk, h), a2a_s)
    del a2a_s
    if local_out is not local_hidden_states:
        local_hidden_states.copy_(local_out[:local_n])
        del local_out
    return local_hidden_states


def _all_reduce_to_dp_local_musa(original, group, forward_batch, hidden_states):
    from sglang.srt.runtime_context import get_parallel

    if group is get_parallel().tp_group:
        result = _try_tp8_rs_mesh_ag2_to_dp_local(forward_batch, hidden_states)
        if result is not None:
            return result
    return original(group, forward_batch, hidden_states)


def _complete_now_musa(
    original,
    self,
    hidden_states,
    residual,
    *,
    forward_batch,
    dp_step,
    steps,
    output_move,
    owes_sum,
    update=None,
):
    from sglang.srt.layers.layer_boundary.layout import SumGroup
    from sglang.srt.layers.layer_boundary.residual import bind_update
    from sglang.srt.layers.moe.utils import post_experts_output_is_complete
    from sglang.srt.runtime_context import get_exec, get_parallel

    if (
        owes_sum
        and steps.output.sum_impl is None
        and steps.output.transform is None
        and steps.returns_over_dp
        and dp_step is None
    ):
        group = steps.output.group
        can_tp8_sum = False
        if group is SumGroup.TP:
            can_tp8_sum = not (
                steps.output.update.quantized_sum
                and not forward_batch.forward_mode.is_decode_or_idle()
                and get_exec().comm.enable_quant_communications
            )
        elif group is SumGroup.MOE_OUTPUT:
            parallel = get_parallel()
            can_tp8_sum = (
                parallel.moe_ep_size == 1
                and parallel.moe_tp_size == 8
                and parallel.moe_tp_group is parallel.tp_group
                and not post_experts_output_is_complete(is_tp_path=True)
            )
        if can_tp8_sum:
            local_hidden_states = _try_tp8_rs_mesh_ag2_to_dp_local(
                forward_batch, hidden_states
            )
            if local_hidden_states is not None:
                hidden_states = local_hidden_states
                if update is None:
                    update = bind_update(steps.output.update, forward_batch)
                if residual is not None and (
                    update.applied_at_exit or steps.writes_at_handoff
                ):
                    hidden_states = update.update(hidden_states, residual)
                    residual = None
                return hidden_states, residual

    return original(
        self,
        hidden_states,
        residual,
        forward_batch=forward_batch,
        dp_step=dp_step,
        steps=steps,
        output_move=output_move,
        owes_sum=owes_sum,
        update=update,
    )


def hooks():
    from sglang.srt.plugins.hook_registry import HookType

    return [
        (
            "sglang.srt.distributed.parallel_state.GroupCoordinator.destroy",
            _destroy,
            HookType.AROUND,
        ),
        (
            "sglang.srt.managers.scheduler.Scheduler.run_batch",
            _sync_before_dp_extend,
            HookType.AROUND,
        ),
        (
            "sglang.srt.managers.scheduler.Scheduler._should_defer_prefill",
            _should_defer_prefill_dp_lockstep,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.dp_attention._dp_gather",
            _dp_gather_musa,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.layer_boundary.prepare.attention_tensor_model_parallel_all_reduce",
            _mesh_attn_tp_all_reduce,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.layer_boundary.ops.attention_tensor_model_parallel_all_reduce",
            _mesh_attn_tp_all_reduce,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.layer_boundary.exit.all_reduce_to_dp_local",
            _all_reduce_to_dp_local_musa,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.layer_boundary.ops.all_reduce_to_dp_local",
            _all_reduce_to_dp_local_musa,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.layer_boundary.exit.ExitPolicy._complete_now",
            _complete_now_musa,
            HookType.AROUND,
        ),
    ]
