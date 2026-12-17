"""One-launch copy for the small homogeneous lists in DecodeInputBuffers."""

import triton
import triton.language as tl
import torch


@triton.jit
def _copy_tile(dst, src, offsets, size, CANONICALIZE_NAN: tl.constexpr):
    valid = offsets < size
    value = tl.load(src + offsets, mask=valid, other=0)
    if CANONICALIZE_NAN:
        value = tl.where((value & 0x7FFF) > 0x7F80, 0x7FC0, value)
    tl.store(dst + offsets, value, mask=valid)


@triton.jit
def _foreach_copy_kernel(
    dst0, src0, dst1, src1, dst2, src2, dst3, src3,
    n0, n1, n2, n3, BLOCK_SIZE: tl.constexpr, CANONICALIZE_NAN: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    pair = tl.program_id(1)
    if pair == 0:
        _copy_tile(dst0, src0, offsets, n0, CANONICALIZE_NAN)
    elif pair == 1:
        _copy_tile(dst1, src1, offsets, n1, CANONICALIZE_NAN)
    elif pair == 2:
        _copy_tile(dst2, src2, offsets, n2, CANONICALIZE_NAN)
    else:
        _copy_tile(dst3, src3, offsets, n3, CANONICALIZE_NAN)


def copy_tensor_list(dsts, srcs):
    block_size = 256
    canonicalize_nan = dsts[0].dtype == srcs[0].dtype == torch.bfloat16
    if canonicalize_nan:
        # The pinned native foreach kernel maps all BF16 NaNs to 0x7fc0.
        dsts = [tensor.view(torch.int16) for tensor in dsts]
        srcs = [tensor.view(torch.int16) for tensor in srcs]
    pairs = list(zip(dsts, srcs))
    sizes = [dst.numel() for dst in dsts]
    grid = (triton.cdiv(max(sizes), block_size), len(pairs))
    # Pass individual pointers to stay compatible with the pinned Triton JIT.
    unused = 4 - len(pairs)
    pointers = [tensor for pair in pairs + [pairs[0]] * unused for tensor in pair]
    _foreach_copy_kernel[grid](
        *pointers, *sizes, *([0] * unused),
        BLOCK_SIZE=block_size, CANONICALIZE_NAN=canonicalize_nan,
    )
