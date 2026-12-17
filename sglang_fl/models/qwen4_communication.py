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
                        and (max_n - min_n) <= 512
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
    ]
