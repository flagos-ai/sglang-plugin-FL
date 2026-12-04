"""Coalesce MUSA layer-first to page-first HiCache D2H copies."""

import ctypes
from functools import lru_cache, wraps
from typing import NamedTuple


class _PageRun(NamedTuple):
    offset: int
    count: int
    src_step: int
    dst_step: int


def _page_runs(src_pages, dst_pages, width, dst_pitch, max_pitch):
    """Partition positive fixed-stride runs and preserve the other page pairs."""
    size = len(src_pages)
    if (
        size != len(dst_pages)
        or len(set(src_pages)) != size
        or len(set(dst_pages)) != size
        or not 0 < width <= dst_pitch <= max_pitch
    ):
        return [], list(range(size))

    runs = []
    remaining = []
    offset = 0
    while offset + 1 < size:
        src_step = src_pages[offset + 1] - src_pages[offset]
        dst_step = dst_pages[offset + 1] - dst_pages[offset]
        if not (
            0 < src_step * width <= max_pitch and 0 < dst_step * dst_pitch <= max_pitch
        ):
            remaining.append(offset)
            offset += 1
            continue

        end = offset + 2
        while (
            end < size
            and src_pages[end] - src_pages[end - 1] == src_step
            and dst_pages[end] - dst_pages[end - 1] == dst_step
        ):
            end += 1

        # Two adjacent pages establish a contiguous run. Require a third page
        # for non-unit pitches so arbitrary pairs from a free list stay scalar.
        if end - offset >= 3 or (src_step == 1 and dst_step == 1):
            runs.append(_PageRun(offset, end - offset, src_step, dst_step))
            offset = end
        else:
            remaining.append(offset)
            offset += 1

    remaining.extend(range(offset, size))
    return runs, remaining


def _page_starts(indices, page_size):
    if (
        indices.device.type != "cpu"
        or str(indices.dtype) != "torch.int64"
        or indices.ndim != 1
        or not indices.is_contiguous()
        or indices.numel() % page_size
    ):
        return None
    starts = indices[::page_size].tolist()
    if any(start < 0 or start % page_size for start in starts):
        return None
    return [start // page_size for start in starts]


def _whole_pages(indices, pages, run, page_size):
    if page_size == 1:
        return True
    begin = run.offset * page_size
    end = begin + run.count * page_size
    values = indices[begin:end].tolist()
    for row, page in enumerate(pages[run.offset : run.offset + run.count]):
        first = page * page_size
        offset = row * page_size
        if values[offset : offset + page_size] != list(range(first, first + page_size)):
            return False
    return True


def _split_registered_runs(runs, dst_pages, dst_pitch, geometry):
    """Keep the entire destination span of each copy inside one registration."""
    host_offset, chunk_bytes = geometry
    result = []
    for run in runs:
        end = run.offset + run.count
        offset = run.offset
        while offset < end:
            start = host_offset + dst_pages[offset] * dst_pitch
            available = chunk_bytes - start % chunk_bytes
            if available < dst_pitch:
                return None
            count = min(
                end - offset,
                1 + (available - dst_pitch) // (run.dst_step * dst_pitch),
            )
            result.append(_PageRun(offset, count, run.src_step, run.dst_step))
            offset += count
    return result


class _MusaCopyAPI:
    # Values from driver_types.h in the MUSA runtime ABI.
    _DEVICE_TO_HOST = 2
    _MAX_PITCH = 11

    def __init__(self, library):
        ptr, size, integer = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
        self._copy = library.musaMemcpy2DAsync
        self._copy.argtypes = [ptr, size, ptr, size, size, size, integer, ptr]
        self._copy.restype = integer
        self._get_attr = library.musaDeviceGetAttribute
        self._get_attr.argtypes = [ctypes.POINTER(integer), integer, integer]
        self._get_attr.restype = integer
        self._is_capturing = library.musaStreamIsCapturing
        self._is_capturing.argtypes = [ptr, ctypes.POINTER(integer)]
        self._is_capturing.restype = integer

    @staticmethod
    def _check(status, name):
        if status:
            raise RuntimeError(f"{name} failed with MUSA status {status}")

    @lru_cache(maxsize=None)
    def max_pitch(self, device):
        pitch = ctypes.c_int()
        self._check(
            self._get_attr(ctypes.byref(pitch), self._MAX_PITCH, device),
            "musaDeviceGetAttribute(MaxPitch)",
        )
        return pitch.value

    def is_capturing(self, stream):
        status = ctypes.c_int()
        self._check(
            self._is_capturing(stream, ctypes.byref(status)), "musaStreamIsCapturing"
        )
        return bool(status.value)

    def copy(self, dst, dst_pitch, src, src_pitch, width, height, stream):
        self._check(
            self._copy(
                dst,
                dst_pitch,
                src,
                src_pitch,
                width,
                height,
                self._DEVICE_TO_HOST,
                stream,
            ),
            "musaMemcpy2DAsync",
        )


@lru_cache(maxsize=1)
def _musa_copy_api():
    try:
        return _MusaCopyAPI(ctypes.CDLL("libmusart.so"))
    except (OSError, AttributeError):
        return None


def _try_copy_2d(
    original,
    src_ptrs,
    dst_ptrs,
    src_indices,
    dst_indices,
    page_size,
    registration_geometry=None,
):
    if not src_ptrs or len(dst_ptrs) != 1 or page_size < 1:
        return False
    host = dst_ptrs[0]
    device = src_ptrs[0].device
    if (
        device.type != "musa"
        or host.device.type != "cpu"
        or host.ndim < 2
        or host.shape[1] != len(src_ptrs)
        or not host.is_contiguous()
    ):
        return False

    width = host.stride(1) * host.element_size()
    dst_pitch = host.stride(0) * host.element_size()
    if not width or any(
        layer.device != device
        or layer.dtype != host.dtype
        or not layer.ndim
        or not layer.is_contiguous()
        or layer.stride(0) * layer.element_size() * page_size != width
        for layer in src_ptrs
    ):
        return False

    src_pages = _page_starts(src_indices, page_size)
    dst_pages = _page_starts(dst_indices, page_size)
    if (
        src_pages is None
        or dst_pages is None
        or len(src_pages) < 2
        or len(src_pages) != len(dst_pages)
        or max(src_pages) >= min(layer.shape[0] // page_size for layer in src_ptrs)
        or max(dst_pages) >= host.shape[0]
    ):
        return False

    api = _musa_copy_api()
    if api is None:
        return False

    import torch

    if torch.musa.current_device() != device.index:
        return False
    runs, remaining = _page_runs(
        src_pages, dst_pages, width, dst_pitch, api.max_pitch(device.index)
    )
    if not runs or not host.is_pinned(device="musa"):
        return False
    if registration_geometry is not None:
        geometry = registration_geometry(host)
        if geometry is not None:
            runs = _split_registered_runs(runs, dst_pages, dst_pitch, geometry)
            if runs is None:
                return False
    if any(
        not _whole_pages(src_indices, src_pages, run, page_size)
        or not _whole_pages(dst_indices, dst_pages, run, page_size)
        for run in runs
    ):
        return False
    stream = getattr(torch.musa.current_stream(), "musa_stream", None)
    if stream is None or api.is_capturing(stream):
        return False

    # Prepare disjoint scalar work and capture all base pointers before enqueue.
    # If any submission fails, propagate the error to the existing L2 engine.
    scalar_args = None
    if remaining:
        rows = torch.tensor(remaining, dtype=torch.int64, device="cpu")
        scalar_args = (
            src_indices.view(-1, page_size).index_select(0, rows).view(-1),
            dst_indices.view(-1, page_size).index_select(0, rows).view(-1),
        )
    host_ptr = host.data_ptr()
    layer_ptrs = [layer.data_ptr() for layer in src_ptrs]
    if not host_ptr or not all(layer_ptrs):
        return False
    for run in runs:
        src_offset = src_pages[run.offset] * width
        dst_offset = dst_pages[run.offset] * dst_pitch
        for layer, src_ptr in enumerate(layer_ptrs):
            api.copy(
                host_ptr + dst_offset + layer * width,
                run.dst_step * dst_pitch,
                src_ptr + src_offset,
                run.src_step * width,
                width,
                run.count,
                stream,
            )
    if scalar_args is not None:
        original(src_ptrs, dst_ptrs, *scalar_args, page_size)
    return True


def wrap_page_first_direct_d2h(original, registration_geometry=None):
    if getattr(original, "_sglang_fl_musa_d2h_2d", False):
        return original

    @wraps(original)
    def transfer(src_ptrs, dst_ptrs, src_indices, dst_indices, page_size):
        if not _try_copy_2d(
            original,
            src_ptrs,
            dst_ptrs,
            src_indices,
            dst_indices,
            page_size,
            registration_geometry,
        ):
            return original(src_ptrs, dst_ptrs, src_indices, dst_indices, page_size)
        return None

    transfer._sglang_fl_musa_d2h_2d = True
    return transfer
