# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Select GLM-5.2 cache kernels at their SGLang Triton launch sites."""

from importlib import import_module

import torch

from .glm52_cache import _INTEGER_DTYPES, _call, _same_musa


_MAX_BATCH = 256
_PAGE_SIZE = 64


def _vectors(first, *others):
    tensors = (first, *others)
    return (
        all(isinstance(t, torch.Tensor) and t.ndim == 1 and t.is_contiguous() for t in tensors)
        and _same_musa(first, *others)
    )


def _can_split(grid, lengths, output, request_ids, rows, size, rank):
    return (
        grid == (1,)
        and type(rows) is int and 0 < rows <= _MAX_BATCH
        and type(size) is int and 1 <= size <= 64
        and type(rank) is int and 0 <= rank < size
        and _vectors(lengths, output, request_ids)
        and lengths.dtype in _INTEGER_DTYPES and lengths.numel() == rows
        and output.dtype == lengths.dtype
        and request_ids.dtype == torch.int32
        and output.numel() == request_ids.numel() <= rows
    )


def _can_write(grid, table, requests, prefixes, pre, seq, extend, slots, stride):
    if not _vectors(requests, prefixes, pre, seq, extend, slots):
        return False
    rows = requests.numel()
    return (
        grid == (rows,) and 0 < rows <= _MAX_BATCH
        and all(t.numel() == rows for t in (prefixes, pre, seq, extend))
        and all(t.dtype in _INTEGER_DTYPES for t in (requests, pre, seq, extend, slots))
        and prefixes.dtype == torch.uint64
        and isinstance(table, torch.Tensor) and table.ndim == 2 and table.is_contiguous()
        and table.dtype == torch.int32 and table.device == requests.device
        and stride == table.stride(0)
    )


def _alloc_batch(grid, rows, batch_block, page_size):
    return (
        grid == (rows,) and 0 < rows <= _MAX_BATCH
        and batch_block == 1 << (rows - 1).bit_length() and page_size == _PAGE_SIZE
    )


def _can_decode(grid, seq, last, pages, output, batch_block, page_size):
    if not _vectors(seq, last, pages, output):
        return False
    rows = seq.numel()
    return (
        _alloc_batch(grid, rows, batch_block, page_size)
        and output.numel() == last.numel() == rows
        and seq.dtype in _INTEGER_DTYPES and last.dtype in _INTEGER_DTYPES
        and pages.dtype == output.dtype == torch.int64
        and pages.numel() >= rows
    )


def _can_extend(grid, prefix, seq, last, pages, output, batch_block, page_size):
    if not _vectors(seq, prefix, last, pages, output):
        return False
    rows, tokens = seq.numel(), output.numel()
    return (
        _alloc_batch(grid, rows, batch_block, page_size)
        and prefix.numel() == last.numel() == rows and tokens > 0
        and all(t.dtype in _INTEGER_DTYPES for t in (seq, prefix, last))
        and pages.dtype == output.dtype == torch.int64
        # An extension can touch an unaligned partial page per request.
        and pages.numel() >= min(tokens, (tokens + _PAGE_SIZE - 1) // _PAGE_SIZE + rows - 1)
    )


_ALLOCATOR = "sglang.srt.mem_cache.allocator"
LAUNCH_TARGETS = {
    "nsa_cp_round_robin_split_q_seqs": (
        "sglang.srt.layers.attention.nsa.utils",
        "nsa_cp_round_robin_split_q_seqs_kernel", 6, _can_split,
    ),
    "write_req_to_token_pool": (
        "sglang.srt.mem_cache.common", "write_req_to_token_pool_triton", 8, _can_write,
    ),
    "alloc_decode_slots": (_ALLOCATOR, "alloc_decode_kernel", 6, _can_decode),
    "alloc_extend_slots": (_ALLOCATOR, "alloc_extend_kernel", 7, _can_extend),
}


class _KernelRoute:
    def __init__(self, name, native, candidate, nargs, eligible):
        self._name = name
        self._native = native
        self._candidate = candidate
        self._nargs = nargs
        self._eligible = eligible

    def __getattr__(self, name):
        return getattr(self._native, name)

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            # The pinned SGLang call sites use positional arguments and tuple grids.
            if (
                type(grid) is tuple and not kwargs and len(args) == self._nargs
                and self._eligible(grid, *args)
            ):
                return _call(self._name, "flagos", self._candidate, *args)
            return _call(self._name, "native", self._native[grid], *args, **kwargs)

        return launch


def install_cache_launchers(selected):
    # HookRegistry wraps Python calls. Triton's kernel[grid](...) also needs
    # the subscripting protocol at the exact module binding used by SGLang.
    backend = import_module("flaggems_sglang")
    replacements = []
    for name, (module_name, symbol, nargs, eligible) in LAUNCH_TARGETS.items():
        if name in selected:
            module = import_module(module_name)
            native = getattr(module, symbol)
            candidate = getattr(backend, name)
            replacements.append((module, symbol, _KernelRoute(name, native, candidate, nargs, eligible)))
    for module, symbol, route in replacements:
        setattr(module, symbol, route)
