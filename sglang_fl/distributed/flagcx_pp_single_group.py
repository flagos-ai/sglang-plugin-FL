"""Use one FlagCX device communicator for the first GLM-5.2 G1 PP pair."""

from contextvars import ContextVar
import logging

import torch
import torch.distributed as dist


logger = logging.getLogger(__name__)
_PP_PAIRS = tuple((rank, rank + 8) for rank in range(8))
_FLAGCX_PAIR = _PP_PAIRS[0]
_pp_creation = ContextVar("glm52_pp_group_creation", default=None)
_transports = {}


class _DeviceWork:
    def __init__(self, event, payload):
        self.event = event
        self.payload = payload

    def wait(self):
        torch.musa.current_stream(self.payload.device).wait_event(self.event)
        return True


class _PipelineTransport:
    def __init__(self, coordinator):
        from sglang_fl.distributed.device_communicators.flagcx import FlagCXCommunicator

        self.device = coordinator.device
        self.ranks = tuple(coordinator.ranks)
        self.rank = coordinator.rank
        self.peer = 1 - coordinator.rank_in_group
        self.flagcx = FlagCXCommunicator(group=coordinator.cpu_group, device=self.device, warmup=False)
        if not self.flagcx.available or self.flagcx.disabled:
            raise RuntimeError(f"FlagCX PP setup failed for ranks {self.ranks}")
        self.stream = torch.musa.Stream(device=self.device)
        self.calls = {"Send": 0, "Recv": 0}

    def enqueue(self, tensor, sending):
        current = torch.musa.current_stream(self.device)
        stream = current if torch.musa.is_current_stream_capturing() else self.stream
        if stream != current:
            stream.wait_stream(current)
        with torch.musa.stream(stream):
            wire = tensor.contiguous()
            # PP transfers bytes. The native Gloo metadata retains shape and dtype.
            payload = wire.reshape(-1).view(torch.uint8)
            if payload.numel():
                operation = self.flagcx.send if sending else self.flagcx.recv
                operation(payload, self.peer)
                if not sending and wire is not tensor:
                    tensor.copy_(wire)
            tensor.record_stream(stream)
            payload.record_stream(stream)
            event = torch.musa.Event()
            event.record(stream)

        name = "Send" if sending else "Recv"
        self.calls[name] += 1
        count = self.calls[name]
        if count in (1, 2, 16, 64, 256, 1024):
            logger.info(
                "GLM52_FLAGCX_SINGLE_PP_CALL rank=%d pair=%s op=%s count=%d shape=%s dtype=%s",
                self.rank, self.ranks, name, count, tuple(tensor.shape), tensor.dtype,
            )
        return _DeviceWork(event, payload)


def _new_group(original, ranks=None, *args, **kwargs):
    creation = _pp_creation.get()
    if (
        creation is not None
        and ranks is not None
        and tuple(ranks) == _FLAGCX_PAIR
        and kwargs.get("backend") == "mccl"
    ):
        if "rank_group" in creation:
            raise RuntimeError("The selected PP pair requested two MCCL device groups")
        # Keep a ProcessGroup for rank lookups and lifecycle in GroupCoordinator.
        # This handle is CPU-only. The original CPU metadata group is separate.
        rank_group = original(ranks, *args, **(kwargs | {"backend": "gloo", "pg_options": None}))
        creation["rank_group"] = rank_group
        return rank_group
    return original(ranks, *args, **kwargs)


def _init_group(original, coordinator, *args, **kwargs):
    if kwargs.get("group_name") != "pp":
        return original(coordinator, *args, **kwargs)

    pairs = tuple(tuple(ranks) for ranks in kwargs["group_ranks"])
    if args or pairs != _PP_PAIRS or kwargs.get("torch_distributed_backend") != "mccl":
        raise RuntimeError(f"Unexpected GLM-5.2 PP layout {pairs}")
    if dist.get_world_size() != 16:
        raise RuntimeError("The GLM-5.2 single-group PP trial requires 16 ranks")

    selected = dist.get_rank() in _FLAGCX_PAIR
    if selected:
        # PP defaults to constructing PyMCCL in addition to the device process group.
        kwargs = kwargs | {
            "use_pynccl": False,
            "use_pymscclpp": False,
            "use_custom_allreduce": False,
            "use_torch_symm_mem_all_reduce": False,
            "use_hpu_communicator": False,
            "use_xpu_communicator": False,
            "use_npu_communicator": False,
        }
    creation = {}
    token = _pp_creation.set(creation)
    try:
        original(coordinator, **kwargs)
    finally:
        _pp_creation.reset(token)
    if "rank_group" not in creation:
        raise RuntimeError("The selected PP pair never reached device-group selection")

    group = coordinator.device_group
    if not selected:
        if dist.get_backend(group) != "mccl":
            raise RuntimeError("An unselected PP pair lost its MCCL device group")
        logger.info("GLM52_NATIVE_PP_PAIR rank=%d members=%s", coordinator.rank, coordinator.ranks)
        return

    if (
        tuple(coordinator.ranks) != _FLAGCX_PAIR
        or coordinator.device.type != "musa"
        or group is not creation["rank_group"]
        or group is coordinator.cpu_group
        or dist.get_backend(group) != "gloo"
        or dist.get_backend(coordinator.cpu_group) != "gloo"
        or coordinator.pynccl_comm is not None
    ):
        raise RuntimeError("The selected PP pair did not retain the expected single-group layout")
    _transports[group] = _PipelineTransport(coordinator)
    logger.info(
        "GLM52_FLAGCX_SINGLE_PP_READY rank=%d pair=%s flagcx_groups=1 mccl_device_groups=0 pymccl=0",
        coordinator.rank, _FLAGCX_PAIR,
    )


def _destroy_group(original, coordinator):
    group = coordinator.device_group
    try:
        return original(coordinator)
    finally:
        _transports.pop(group, None)


def _transfer(original, tensor, peer, group, tag, group_peer, *, sending, asynchronous):
    transport = _transports.get(group)
    if transport is None or tensor.is_cpu:
        return original(tensor, peer, group, tag, group_peer)

    global_peer = transport.ranks[transport.peer]
    if tensor.device != transport.device or tensor.layout != torch.strided or tag != 0:
        raise ValueError("Expected a strided MUSA tensor and tag 0 for the selected PP group")
    if group_peer is not None:
        if peer is not None or group_peer != transport.peer:
            raise ValueError("PP transfer named an unexpected group peer")
    elif peer != global_peer and (sending or peer is not None):
        raise ValueError("PP transfer named an unexpected global peer")

    work = transport.enqueue(tensor, sending)
    if asynchronous:
        return work
    work.wait()
    if not sending:
        return global_peer


def _isend(original, tensor, dst=None, group=None, tag=0, group_dst=None):
    return _transfer(original, tensor, dst, group, tag, group_dst, sending=True, asynchronous=True)


def _irecv(original, tensor, src=None, group=None, tag=0, group_src=None):
    return _transfer(original, tensor, src, group, tag, group_src, sending=False, asynchronous=True)


def _send(original, tensor, dst=None, group=None, tag=0, group_dst=None):
    return _transfer(original, tensor, dst, group, tag, group_dst, sending=True, asynchronous=False)


def _recv(original, tensor, src=None, group=None, tag=0, group_src=None):
    return _transfer(original, tensor, src, group, tag, group_src, sending=False, asynchronous=False)


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    logger.setLevel(logging.INFO)
    coordinator = "sglang.srt.distributed.parallel_state.GroupCoordinator"
    HookRegistry.register(f"{coordinator}.__init__", _init_group, HookType.AROUND)
    HookRegistry.register(f"{coordinator}.destroy", _destroy_group, HookType.AROUND)
    HookRegistry.register("torch.distributed.new_group", _new_group, HookType.AROUND)
    for name, hook in (("isend", _isend), ("irecv", _irecv), ("send", _send), ("recv", _recv)):
        HookRegistry.register(f"torch.distributed.{name}", hook, HookType.AROUND)
