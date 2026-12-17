"""Guarded implementations of three exact ATen schemas in the GLM-5.2 trace."""

import torch


DECODE_BATCHES = (8, 16, 24, 32)
COPY_SHAPES = {(batch, 6144) for batch in DECODE_BATCHES} | {(64, 2048, 512)}
SWIGLU_BATCHES = (*DECODE_BATCHES, 2048)


def _plain_musa_tensor(tensor):
    return (
        tensor.device.type == "musa"
        and tensor.layout == torch.strided
        and tensor.is_contiguous()
        and not tensor.requires_grad
        and not tensor.is_conj()
        and not tensor.is_neg()
        and not tensor._is_zerotensor()
    )


def _storage_address(tensor):
    return tensor.untyped_storage().data_ptr()


def supports_copy_from(self, dst, non_blocking=False):
    return (
        not non_blocking
        and tuple(self.shape) in COPY_SHAPES
        and dst.shape == self.shape
        and dst.dtype == self.dtype == torch.bfloat16
        and dst.device == self.device
        and _plain_musa_tensor(self)
        and _plain_musa_tensor(dst)
        and _storage_address(self) != _storage_address(dst)
    )


def copy_from(self, dst, non_blocking=False):
    # The ATen _copy_from schema is (source, destination).
    from flag_gems.ops.copy import copy_

    return copy_(dst, self, non_blocking=non_blocking)


def supports_foreach_copy(self, src, non_blocking=False):
    if non_blocking or len(self) != len(src) or not 1 <= len(self) <= 4:
        return False
    dst_dtype, src_dtype = self[0].dtype, src[0].dtype
    device = self[0].device
    if (dst_dtype, src_dtype) not in {
        (torch.int64, torch.int64),
        (torch.int32, torch.int64),
        (torch.bfloat16, torch.bfloat16),
    }:
        return False
    for dst, source in zip(self, src):
        if not (
            _plain_musa_tensor(dst)
            and _plain_musa_tensor(source)
            and dst.device == source.device == device
            and dst.dtype == dst_dtype
            and source.dtype == src_dtype
            and dst.shape == source.shape
        ):
            return False
        if dst_dtype == torch.bfloat16:
            if dst.ndim != 2 or dst.shape[1] != 6144 or not 1 <= dst.shape[0] <= 32:
                return False
        elif dst.ndim != 1 or not 1 <= dst.numel() <= 32:
            return False
    destinations = {_storage_address(dst) for dst in self}
    if len(destinations) != len(self) or any(_storage_address(t) in destinations for t in src):
        return False

    from torch_musa.musa_graph import is_current_stream_capturing

    # SGLang updates these buffers before replay. Keep other capture paths native.
    return not is_current_stream_capturing()


def foreach_copy_(self, src, non_blocking=False):
    from .glm52_foreach_copy_kernel import copy_tensor_list

    with torch.musa.device(self[0].device):
        copy_tensor_list(self, src)
    # Match the PrivateUse1 foreach kernel's in-place version update.
    torch.autograd.graph.increment_version(self)


def supports_fused_swiglu(input):
    return (
        input.dtype == torch.bfloat16
        and input.ndim == 2
        and input.shape[0] in SWIGLU_BATCHES
        and input.shape[1] == 4096
        and _plain_musa_tensor(input)
    )


def fused_swiglu(input):
    from flag_gems.fused.silu_and_mul import silu_and_mul_out

    gate, up = input.chunk(2, dim=-1)
    out = torch.empty(gate.shape, dtype=input.dtype, device=input.device)
    return silu_and_mul_out(gate, up, out)
