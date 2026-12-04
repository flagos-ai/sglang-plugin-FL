# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Allocate NUMA-local MUSA HiCache pools and bound host registration sizes."""

import ctypes
import fcntl
import logging
import math
import mmap
import weakref
from pathlib import Path
from tempfile import gettempdir

import torch

logger = logging.getLogger(__name__)
_MUSA_HOST_REGISTER_CHUNK_BYTES = 256 * 1024**2
_MUSA_HOST_BUFFER_ALIGNMENT = 2 * 1024**2
_registration_chunks = {}


def registered_host_geometry(tensor):
    """Return the byte offset and registration span for this storage."""
    start = tensor.untyped_storage().data_ptr()
    chunk_bytes = _registration_chunks.get(start)
    if chunk_bytes is not None:
        return tensor.data_ptr() - start, chunk_bytes
    return None


def _unregister_musa_host_ranges(runtime, device_index, start, addresses, _backing):
    _registration_chunks.pop(start, None)
    # Keep the mmap backing alive until the driver has released each registration.
    with torch.musa.device(device_index):
        for address in reversed(addresses):
            status = runtime.musaHostUnregister(address)
            if int(status):
                logger.error("MUSA HiCache host unregistration failed: %s", status)


def _allocate_registered_musa_host_pool(dims, dtype, nbytes, chunk_bytes):
    runtime = torch.musa.musart()
    alignment = max(mmap.PAGESIZE, _MUSA_HOST_BUFFER_ALIGNMENT)
    mapped_bytes = (nbytes + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE
    backing = mmap.mmap(
        -1, mapped_bytes + alignment, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
    )
    start = ctypes.addressof(ctypes.c_char.from_buffer(backing))
    offset = (-start) % alignment
    owner = (ctypes.c_ubyte * mapped_bytes).from_buffer(backing, offset)
    data = torch.frombuffer(owner, dtype=torch.uint8)
    addresses = []
    # Torch retains the buffer exporter in Storage, including when only a view
    # survives. The runtime reclaims registrations at process exit.
    release = weakref.finalize(
        owner,
        _unregister_musa_host_ranges,
        runtime,
        torch.musa.current_device(),
        start + offset,
        addresses,
        backing,
    )
    release.atexit = False
    try:
        for begin in range(0, mapped_bytes, chunk_bytes):
            end = min(begin + chunk_bytes, mapped_bytes)
            # First touch on the scheduler rank's CPU affinity before pinning.
            data[begin : end : mmap.PAGESIZE].zero_()
            address = start + offset + begin
            status = runtime.musaHostRegister(address, end - begin, 0)
            if int(status):
                raise RuntimeError(
                    f"MUSA HiCache host registration failed at byte {begin} "
                    f"of {nbytes}: {status}"
                )
            addresses.append(address)
        result = data[:nbytes].view(dtype).view(dims)
        _registration_chunks[start + offset] = chunk_bytes
        return result
    except BaseException:
        release()
        raise


def _allocate_musa_host_pool(
    dims, dtype, device, pin_memory, allocator, registration_granularity_bytes=None
):
    from sglang.srt.mem_cache.pool_host.common import (
        HostTensorAllocator,
        alloc_with_pin_memory,
    )

    alloc_kwargs = {
        "dtype": dtype,
        "device": device,
        "pin_memory": pin_memory,
        "allocator": allocator,
        "registration_granularity_bytes": registration_granularity_bytes,
    }
    if not pin_memory:
        return alloc_with_pin_memory(dims, **alloc_kwargs)

    # MLA, Mamba and DSA pools share the MUSA allocator. Keep the calling
    # scheduler's NUMA affinity and serialize the driver's pinned allocations.
    lock_path = Path(gettempdir()) / "sglang-fl-musa-hicache-pin.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        torch.musa.synchronize()
        if (
            torch.device(device).type == "cpu"
            and (allocator is None or type(allocator) is HostTensorAllocator)
            and registration_granularity_bytes
        ):
            nbytes = math.prod(dims) * dtype.itemsize
            # Preserve whole transfer units at each registration boundary and
            # keep both addresses adjacent to an aligned OS page boundary.
            unit = math.lcm(mmap.PAGESIZE, registration_granularity_bytes)
            chunk_bytes = _MUSA_HOST_REGISTER_CHUNK_BYTES // unit * unit
            if 0 < chunk_bytes < nbytes:
                return _allocate_registered_musa_host_pool(
                    dims, dtype, nbytes, chunk_bytes
                )
        return alloc_with_pin_memory(dims, **alloc_kwargs)


def setup_hicache_host_alloc() -> None:
    from sglang.srt.mem_cache.pool_host.common import (
        ALLOC_MEMORY_FUNCS,
        alloc_with_pin_memory,
    )
    from sglang.srt.utils import is_musa

    if is_musa() and ALLOC_MEMORY_FUNCS.get("musa") is alloc_with_pin_memory:
        ALLOC_MEMORY_FUNCS["musa"] = _allocate_musa_host_pool
