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

"""Two-node MUSA DeepEP Normal dispatcher using a FlagCX peer exchange."""

from importlib import import_module
import logging
import os
import socket
from dataclasses import dataclass
from functools import wraps
from math import prod
from pathlib import Path

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

_RANKS_PER_NODE = 8
_WORLD = 2 * _RANKS_PER_NODE
_GROUP_SIZE = 128
_backend = None
_patched = False


@dataclass(frozen=True)
class _Field:
    dtype: torch.dtype
    dims: tuple
    size: int


def _pack(tensors):
    fields = tuple(
        _Field(t.dtype, tuple(t.shape[1:]), prod(t.shape[1:]) * t.element_size())
        for t in tensors
    )
    rows = tensors[0].shape[0]
    packet = torch.cat(
        [
            t.contiguous().view(torch.uint8).reshape(rows, field.size)
            for t, field in zip(tensors, fields)
        ],
        dim=1,
    )
    return packet, fields


def _unpack(packet, fields):
    chunks = packet.split([field.size for field in fields], dim=1)
    return tuple(
        chunk.clone(memory_format=torch.contiguous_format)
        .view(field.dtype)
        .reshape(packet.shape[0], *field.dims)
        for chunk, field in zip(chunks, fields)
    )


def _count_received_tokens(local_ids, local_experts):
    # Localization maps every inactive TopK slot to -1. Reserve bucket zero
    # for those slots and count each valid route, including repeated owners.
    buckets = local_ids.reshape(-1).to(torch.int64) + 1
    counts = torch.zeros(local_experts + 1, dtype=torch.int64, device=local_ids.device)
    counts.scatter_add_(0, buckets, torch.ones_like(buckets))
    return counts[1:]


def _rank_mask(ids, local_experts, first, count):
    ranks = torch.arange(first, first + count, device=ids.device)
    return (ids.div(local_experts, rounding_mode="floor")[..., None] == ranks).any(
        dim=1
    )


@dataclass
class _DispatchState:
    local_rows: int
    remote_rows: torch.Tensor
    imported_rows: int
    packed_rows: torch.Tensor
    send_counts: list
    recv_counts: list
    inverse_rows: torch.Tensor | None = None


class _TwoNodeTransport:
    def __init__(self, cpu_group, bitcode, device, capacity, device_backend):
        from flaggems_sglang.communication.flagcx import PairedExchange

        module = "flaggems_sglang.communication.node_return"
        try:
            self.node_return = import_module(module)
        except ModuleNotFoundError as exc:
            if exc.name != module:
                raise
            self.node_return = None

        self.unpack_bf16 = None
        if os.getenv("SGLANG_FL_MUSA_FLAGCX_FUSED_BF16_UNPACK") == "1":
            module = "flaggems_sglang.communication.node_dispatch"
            try:
                self.unpack_bf16 = import_module(module).unpack_bf16
            except ModuleNotFoundError as exc:
                if exc.name != module:
                    raise

        self.rank = dist.get_rank(cpu_group)
        self.intra_rank = self.rank % _RANKS_PER_NODE
        self.node_begin = self.rank - self.intra_rank
        self.peer = self.rank ^ _RANKS_PER_NODE
        self.cpu_group = cpu_group
        self.stream = torch.musa.current_stream(device)
        self.capacity = capacity
        # All ranks create the subgroups in a common order.
        self.local_cpu = self.local_device = None
        for start in (0, _RANKS_PER_NODE):
            ranks = list(range(start, start + _RANKS_PER_NODE))
            cpu = dist.new_group(ranks, backend="gloo")
            gpu = dist.new_group(ranks, backend=device_backend)
            if start == self.node_begin:
                self.local_cpu, self.local_device = cpu, gpu
        self.exchange = PairedExchange(cpu_group, self.peer, capacity, device, bitcode)
        self.in_flight = False

    def dispatch(
        self, x, ids, weights, local_experts, remote_rows, imported, alignment
    ):
        if self.in_flight:
            raise RuntimeError("FlagCX DeepEP Normal dispatch already in flight")
        self.in_flight = True
        activations = x if isinstance(x, tuple) else (x,)
        packed, fields = _pack((*activations, ids.to(torch.int32), weights))
        local_rows, width = packed.shape
        rx = packed.new_empty((imported, width))
        self.exchange.exchange(packed.index_select(0, remote_rows), rx)
        all_rows = torch.cat((packed, rx), dim=0)
        index = len(activations)
        ids_offset = sum(field.size for field in fields[:index])
        combined_ids = (
            all_rows[:, ids_offset : ids_offset + fields[index].size]
            .clone(memory_format=torch.contiguous_format)
            .view(torch.int32)
        )
        masks = _rank_mask(
            combined_ids, local_experts, self.node_begin, _RANKS_PER_NODE
        )
        inverse_rows = None
        if self.node_return is not None and self.node_return.supports_node_return(masks):
            send_counts, source_rows, inverse_rows = self.node_return.plan_node_return(masks)
        else:
            _, source_rows = masks.T.contiguous().nonzero(as_tuple=True)
            source_rows = source_rows.contiguous()
            send_counts = masks.sum(dim=0, dtype=torch.int64).tolist()
        counts = [None] * _RANKS_PER_NODE
        dist.all_gather_object(counts, send_counts, group=self.local_cpu)
        recv_counts = [count[self.intra_rank] for count in counts]
        recv = all_rows.new_empty((sum(recv_counts), width))
        dist.all_to_all_single(
            recv,
            all_rows.index_select(0, source_rows),
            recv_counts,
            send_counts,
            group=self.local_device,
        )
        if (
            self.unpack_bf16 is not None
            and index == 1
            and activations[0].dtype == torch.bfloat16
            and ids.dtype == torch.int32
            and weights.dtype == torch.float32
            and activations[0].size(1) > 0
            and activations[0].size(1) % 2 == 0
            and 0 < ids.size(1) <= 32
            and (ids.size(1) & (ids.size(1) - 1)) == 0
        ):
            result_x, local_ids, local_weights = self.unpack_bf16(
                recv, activations[0].size(1), ids.size(1), self.rank, local_experts
            )
        else:
            received = _unpack(recv, fields)
            local_ids = received[-2] - self.rank * local_experts
            valid = (local_ids >= 0) & (local_ids < local_experts)
            local_ids = torch.where(valid, local_ids, -1).to(ids.dtype)
            local_weights = torch.where(valid, received[-1], 0)
            result_x = received[:index] if index == 2 else received[0]
            # Some FP8 kernels expect column-major scales.
            if index == 2 and activations[1].stride(0) == 1:
                result_x = result_x[0], result_x[1].T.contiguous().T
        tokens = _count_received_tokens(local_ids, local_experts)
        if alignment != 1:
            tokens = (tokens + alignment - 1) // alignment * alignment
        state = _DispatchState(
            local_rows,
            remote_rows,
            imported,
            source_rows,
            send_counts,
            recv_counts,
            inverse_rows,
        )
        return result_x, local_ids, local_weights, tokens.tolist(), state

    def combine(self, x, state):
        returned = x.new_empty((sum(state.send_counts), x.size(1)))
        dist.all_to_all_single(
            returned,
            x.contiguous(),
            state.send_counts,
            state.recv_counts,
            group=self.local_device,
        )
        if state.inverse_rows is not None and returned.dtype == torch.bfloat16:
            subtotal = self.node_return.fold_node_return(returned, state.inverse_rows)
        else:
            subtotal = torch.zeros(
                (state.local_rows + state.imported_rows, x.size(1)),
                dtype=torch.float32,
                device=x.device,
            )
            first = 0
            for count in state.send_counts:
                end = first + count
                if count:
                    # Each expert rank contributes at most once to a source row.
                    # Separate iterations preserve the physical expert rank order.
                    subtotal.index_add_(
                        0, state.packed_rows[first:end], returned[first:end].float()
                    )
                first = end
        local = subtotal[: state.local_rows]
        peer = subtotal.new_empty((state.remote_rows.numel(), x.size(1)))
        self.exchange.exchange(subtotal[state.local_rows :].contiguous(), peer)
        local.index_add_(0, state.remote_rows, peer)
        result = local.to(x.dtype)
        self.in_flight = False
        return result

    def close(self):
        self.exchange.close()
        dist.destroy_process_group(self.local_device)
        dist.destroy_process_group(self.local_cpu)


class _CompleteOnCurrentStream:
    @staticmethod
    def current_stream_wait():
        # Normal ops are submitted to the caller stream.
        pass


def _cpu_group_for(dispatcher):
    from sglang.srt.distributed.parallel_state import get_moe_ep_group

    if not dist.is_initialized() or dist.get_world_size() != _WORLD:
        return None
    if dist.get_world_size(dispatcher.group) != _WORLD:
        return None
    try:
        coordinator = get_moe_ep_group()
    except AssertionError:
        return None
    if dist.get_process_group_ranks(
        coordinator.cpu_group
    ) != dist.get_process_group_ranks(dispatcher.group):
        return None
    return coordinator.cpu_group, dist.get_backend(coordinator.device_group)


def _max_tokens():
    from sglang.srt.server_args import get_global_server_args

    args = get_global_server_args()
    if args.enable_two_batch_overlap:
        return 0
    return args.chunked_prefill_size or 0


def _eligible(x, ids, weights, normal, limit):
    activations = x if isinstance(x, tuple) else (x,)
    if len(activations) not in (1, 2):
        return False
    a = activations[0]
    if (
        a.device.type != "musa"
        or ids.ndim != 2
        or a.shape != (ids.shape[0], normal.hidden_size)
        or not (ids.device == weights.device == a.device)
        or ids.shape != weights.shape
        or ids.shape[1] != normal.router_topk
        or ids.dtype not in (torch.int32, torch.int64)
        or weights.dtype != torch.float32
        or not normal.num_local_experts
        or normal.num_experts != _WORLD * normal.num_local_experts
        or normal.overlap_args is not None
        or not 0 <= a.shape[0] <= limit
    ):
        return False
    if len(activations) == 1:
        return a.dtype == torch.bfloat16
    scales = activations[1]
    return (
        a.dtype == torch.float8_e4m3fn
        and normal.hidden_size % _GROUP_SIZE == 0
        and scales.device == a.device
        and scales.dtype == torch.float32
        and scales.shape == (ids.shape[0], normal.hidden_size // _GROUP_SIZE)
    )


def install_flagcx_deepep_ht():
    """Install the selected MUSA Normal implementation before model creation."""
    global _patched
    if _patched:
        return
    import sglang.srt.layers.moe.token_dispatcher.deepep as mod
    import sglang.srt.distributed as distributed
    import sglang.srt.distributed.parallel_state as parallel_state

    bitcode = os.environ.get("SGLANG_FL_MUSA_FLAGCX_BITCODE")
    if not bitcode or not Path(bitcode).is_file():
        raise RuntimeError(
            "SGLANG_FL_MUSA_FLAGCX_BITCODE must point to the linked MP31 FlagCX device bitcode"
        )
    normal_type = mod._DeepEPDispatcherImplNormal

    class FlagCXNormal(normal_type):
        _flagcx_state = None
        _ordered_plan = None
        _ordered_layer = None

        def _dispatch_core(self, x, topk_ids, topk_weights, previous_event):
            global _backend
            a = x[0] if isinstance(x, tuple) else x
            # MUSA ACE owns its layout; the FlagCX implementation uses the
            # standard Normal dispatch layout. Graph paths remain native.
            if (
                a.device.type != "musa"
                or getattr(mod, "_use_musa_ace", False)
                or torch.musa.is_current_stream_capturing()
            ):
                return super()._dispatch_core(x, topk_ids, topk_weights, previous_event)
            groups = _cpu_group_for(self)
            if groups is None:
                return super()._dispatch_core(x, topk_ids, topk_weights, previous_event)
            cpu, device_backend = groups
            cap = _max_tokens()
            rank = dist.get_rank(cpu)
            h = self.hidden_size
            capacity = cap * max(4 * h, 2 * h + self.router_topk * 8)
            local_ok = _eligible(x, topk_ids, topk_weights, self, cap)
            local_ok = local_ok and (
                _backend is None
                or (
                    _backend.cpu_group is cpu
                    and capacity <= _backend.capacity
                    and _backend.stream.musa_stream
                    == torch.musa.current_stream(a.device).musa_stream
                )
            )
            plan = None
            wire_x, wire_ids, wire_weights = x, topk_ids, topk_weights
            remote_rows = None
            tokens_per_rank = None
            if local_ok:
                if previous_event is not None:
                    previous_event.current_stream_wait()
                affinity = _rank_mask(topk_ids, self.num_local_experts, 0, _WORLD)
                wire_affinity = affinity
                if self._ordered_layer is not None:
                    from flaggems_sglang.communication.ordered_routes import plan_ordered_routes
                    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata

                    from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo

                    if ExpertLocationDispatchInfo.init_new(self._ordered_layer) is None:
                        raise RuntimeError("Ordered HT expects physical IDs from the placement-aware router")
                    metadata = get_global_expert_location_metadata()
                    if metadata is None or metadata.num_physical_experts != self.num_experts:
                        raise RuntimeError("Ordered EPLB requires the active layer's physical expert placement")
                    plan = plan_ordered_routes(
                        topk_ids, topk_weights, metadata.physical_to_logical_map[self._ordered_layer],
                        metadata.num_logical_experts, _RANKS_PER_NODE,
                    )
                    wire_ids, wire_weights = plan.physical_ids, plan.weights
                    wire_affinity = _rank_mask(wire_ids, self.num_local_experts, 0, _WORLD)
                peer_node = (1 - rank // _RANKS_PER_NODE) * _RANKS_PER_NODE
                # The FlagGems MUSA any kernel can misread the strided node slice.
                peer_mask = wire_affinity[
                    :, peer_node : peer_node + _RANKS_PER_NODE
                ].contiguous()
                remote_rows = peer_mask.any(dim=1).nonzero().flatten()
                tokens_per_rank = affinity.sum(0, dtype=torch.int32)
                local_ok = remote_rows.numel() <= cap
            shape = (self.hidden_size, self.router_topk, str(a.dtype), cap, self._ordered_layer)
            layout = [None] * _WORLD
            dist.all_gather_object(
                layout,
                (
                    local_ok,
                    shape,
                    remote_rows.numel() if local_ok else 0,
                    socket.gethostname() if _backend is None else None,
                ),
                group=cpu,
            )
            if not all(item[0] and item[1] == shape for item in layout):
                if any(item[1][-1] is not None for item in layout):
                    raise RuntimeError("Ordered EPLB HT exceeds its registered window or has inconsistent rank contracts")
                return super()._dispatch_core(x, topk_ids, topk_weights, previous_event)
            if _backend is None:
                hosts = [r[3] for r in layout]
                if (
                    len(set(hosts[:_RANKS_PER_NODE])) != 1
                    or len(set(hosts[_RANKS_PER_NODE:])) != 1
                    or hosts[0] == hosts[_RANKS_PER_NODE]
                ):
                    return super()._dispatch_core(
                        x, topk_ids, topk_weights, previous_event
                    )
                _backend = _TwoNodeTransport(
                    cpu, bitcode, a.device, capacity, device_backend
                )
                logger.info("MUSA DeepEP Normal using FlagCX and Triton on two nodes")
            align = (
                self._expert_alignment()
                if hasattr(self, "_expert_alignment")
                else (
                    mod.deep_gemm_wrapper.DEEPGEMM_BLOCK_M
                    if mod.deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
                    else 1
                )
            )
            if plan is not None:
                if isinstance(x, tuple):
                    values, scales = x
                    moved = scales.index_select(0, plan.source_rows)
                    if scales.stride(0) == 1:
                        moved = moved.T.contiguous().T
                    wire_x = (values.index_select(0, plan.source_rows), moved)
                else:
                    wire_x = x.index_select(0, plan.source_rows)
            out, ids, weights, counts, self._flagcx_state = _backend.dispatch(
                wire_x,
                wire_ids,
                wire_weights,
                self.num_local_experts,
                remote_rows,
                layout[rank ^ _RANKS_PER_NODE][2],
                align,
            )
            self._ordered_plan = plan
            flat_ids = topk_ids.reshape(-1).to(torch.int64)
            valid = (flat_ids >= 0) & (flat_ids < self.num_experts)
            ids_with_sink = torch.where(valid, flat_ids + 1, 0)
            tokens_per_expert = torch.zeros(
                self.num_experts + 1, dtype=torch.int32, device=topk_ids.device
            )
            tokens_per_expert.scatter_add_(
                0, ids_with_sink, torch.ones_like(ids_with_sink, dtype=torch.int32)
            )
            mod.get_global_expert_distribution_recorder().on_deepep_dispatch_normal(
                counts,
                num_tokens_per_rank=tokens_per_rank,
                num_tokens_per_rdma_rank=affinity.reshape(-1, 2, _RANKS_PER_NODE)
                .any(dim=2)
                .sum(0, dtype=torch.int32),
                num_tokens_per_expert=tokens_per_expert[1:],
            )
            return out, ids, weights, counts, _CompleteOnCurrentStream()

        def combine_a(self, hidden_states, topk_ids, topk_weights):
            if self._flagcx_state is not None:
                return hidden_states, None
            return super().combine_a(hidden_states, topk_ids, topk_weights)

        def _combine_core(self, x, previous_event):
            state = self._flagcx_state
            if state is None:
                return super()._combine_core(x, previous_event)
            out = _backend.combine(x, state)
            if self._ordered_plan is not None:
                from flaggems_sglang.communication.ordered_routes import fold_ordered_routes

                out = fold_ordered_routes(out, self._ordered_plan)
                self._ordered_plan = None
            self._flagcx_state = None
            return out, _CompleteOnCurrentStream()

    native_destroy = parallel_state.destroy_model_parallel

    @wraps(native_destroy)
    def destroy_model_parallel():
        global _backend
        if _backend is not None:
            _backend.close()
            _backend = None
        return native_destroy()

    if os.environ.get("SGLANG_FL_MUSA_DEEPEP_ORDERED_EPLB") == "1":
        from sglang.srt.layers.moe.fused_moe_triton import layer as moe_layer
        create_dispatcher = moe_layer.create_moe_dispatcher

        @wraps(create_dispatcher)
        def create_ordered_dispatcher(moe_runner_config, *args, **kwargs):
            dispatcher = create_dispatcher(moe_runner_config, *args, **kwargs)
            for inner in getattr(dispatcher, "_inners", (dispatcher,)):
                normal = getattr(inner, "_normal_dispatcher", None)
                if not isinstance(normal, FlagCXNormal):
                    continue
                # This path reassembles the weighted BF16 expert outputs. A
                # scaling factor applied after an owner's local fold cannot be
                # distributed across a split group without changing rounding.
                if (moe_runner_config.params_dtype != torch.bfloat16
                        or moe_runner_config.routed_scaling_factor not in (None, 1)
                        or moe_runner_config.num_fused_shared_experts
                        or moe_runner_config.no_combine):
                    raise ValueError("Unsupported expert output contract for ordered EPLB HT")
                normal._ordered_layer = moe_runner_config.layer_id
            return dispatcher

        moe_layer.create_moe_dispatcher = create_ordered_dispatcher

    mod._DeepEPDispatcherImplNormal = FlagCXNormal
    parallel_state.destroy_model_parallel = destroy_model_parallel
    distributed.destroy_model_parallel = destroy_model_parallel
    _patched = True
