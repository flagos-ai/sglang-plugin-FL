"""Share one FlagCX communicator for the validated PP0 TP collectives."""

import logging

import torch
import torch.distributed as dist


logger = logging.getLogger(__name__)
_TP_SIZE = 8
_GATHER_DTYPES = (torch.int64, torch.uint8, torch.bfloat16)
_SAMPLE_CALLS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384)
_GATHER_SAMPLE_INTERVAL = 512
_communicators = {}


class _Collectives:
    def __init__(self, coordinator):
        from sglang_fl.distributed.device_communicators.flagcx import FlagCXCommunicator

        self.device = coordinator.device
        self.rank = coordinator.rank
        self.world_size = coordinator.world_size
        self.calls = {"AllGather": 0, "AllReduce": 0}
        self.flagcx = FlagCXCommunicator(group=coordinator.cpu_group, device=self.device, warmup=False)
        if not self.flagcx.available or self.flagcx.disabled:
            raise RuntimeError(f"FlagCX TP communicator unavailable on rank {self.rank}")

    def accepted(self, operation, tensor):
        self.calls[operation] += 1
        count = self.calls[operation]
        # Scheduler traffic can exhaust the initial AllGather samples before the benchmark.
        if count in _SAMPLE_CALLS or (
            operation == "AllGather" and count % _GATHER_SAMPLE_INTERVAL == 0
        ):
            logger.info(
                "GLM52_FLAGCX_CALL rank=%d op=%s count=%d shape=%s dtype=%s capture=%s",
                self.rank, operation, count, tuple(tensor.shape), tensor.dtype,
                torch.musa.is_current_stream_capturing(),
            )


def _after_init(_result, coordinator, *args, **kwargs):
    if coordinator.unique_name.split(":", 1)[0] != "tp":
        return

    rank = coordinator.rank
    node_first_rank = rank // _TP_SIZE * _TP_SIZE
    group = coordinator.device_group
    if (
        dist.get_world_size() != 2 * _TP_SIZE
        or tuple(coordinator.ranks) != tuple(range(node_first_rank, node_first_rank + _TP_SIZE))
        or coordinator.device.type != "musa"
        or dist.get_backend(group) != "mccl"
    ):
        raise RuntimeError(f"Unexpected GLM-5.2 TP group for FlagCX on rank {rank}")
    if node_first_rank != 0:
        logger.info("GLM52_DIAG_NATIVE_TP_GROUP rank=%d", rank)
        return
    if group in _communicators:
        raise RuntimeError(f"Duplicate FlagCX TP communicator on rank {rank}")
    _communicators[group] = _Collectives(coordinator)
    logger.info("GLM52_FLAGCX_READY rank=%d group=%s", rank, coordinator.unique_name)


def _all_gather(original, output_tensor, input_tensor, group=None, async_op=False):
    context = _communicators.get(group)
    if (
        async_op or context is None
        or input_tensor.device != context.device or output_tensor.device != context.device
        or input_tensor.dtype not in _GATHER_DTYPES or output_tensor.dtype != input_tensor.dtype
        or not input_tensor.is_contiguous() or not output_tensor.is_contiguous()
        or not input_tensor.numel()
        or output_tensor.numel() != context.world_size * input_tensor.numel()
    ):
        return original(output_tensor, input_tensor, group=group, async_op=async_op)

    context.flagcx.all_gather(output_tensor, input_tensor)
    context.accepted("AllGather", input_tensor)


def _all_reduce(original, tensor, op=dist.ReduceOp.SUM, group=None, async_op=False):
    context = _communicators.get(group)
    if (
        async_op or context is None or op != dist.ReduceOp.SUM
        or tensor.device != context.device or tensor.dtype != torch.bfloat16
        or not tensor.is_contiguous() or not tensor.numel()
    ):
        return original(tensor, op=op, group=group, async_op=async_op)

    context.flagcx.all_reduce(tensor)
    context.accepted("AllReduce", tensor)


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    logger.setLevel(logging.INFO)
    HookRegistry.register(
        "sglang.srt.distributed.parallel_state.GroupCoordinator.__init__",
        _after_init, HookType.AFTER,
    )
    HookRegistry.register("torch.distributed.all_gather_into_tensor", _all_gather, HookType.AROUND)
    HookRegistry.register("torch.distributed.all_reduce", _all_reduce, HookType.AROUND)
