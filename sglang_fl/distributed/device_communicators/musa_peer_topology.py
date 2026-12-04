"""Read the process-visible MTLink fabric from the installed MUSA runtime."""

import ctypes
import os
from functools import lru_cache

# enum musaDeviceP2PAttr in the MUSA SDK's driver_types.h.
P2P_ACCESS_SUPPORTED = 2
P2P_NATIVE_ATOMIC_SUPPORTED = 3
P2P_MTLINK_PORT_COUNT = 5


@lru_cache(maxsize=1)
def _get_attribute():
    runtime = ctypes.CDLL("libmusart.so")
    get_attribute = runtime.musaDeviceGetP2PAttribute
    get_attribute.argtypes = (
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    )
    get_attribute.restype = ctypes.c_int
    return get_attribute


def _attribute(attribute, source, target):
    value = ctypes.c_int()
    status = _get_attribute()(ctypes.byref(value), attribute, source, target)
    if status:
        raise RuntimeError(
            f"musaDeviceGetP2PAttribute {attribute} on {source}->{target}: {status}"
        )
    return value.value


def _visible_ordinals(device_ids):
    # The upstream CustomAllreduce supplies physical IDs from this particular
    # mask. The runtime expects ordinals in the same process's visible order.
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask:
        visible = list(map(int, mask.split(",")))
        return tuple(visible.index(gpu) for gpu in device_ids)
    return tuple(device_ids)


@lru_cache(maxsize=None)
def _pair(source, target):
    return (
        _attribute(P2P_ACCESS_SUPPORTED, source, target),
        _attribute(P2P_MTLINK_PORT_COUNT, source, target),
        _attribute(P2P_NATIVE_ATOMIC_SUPPORTED, source, target),
    )


def fabric(device_ids):
    ranks = _visible_ordinals(device_ids)
    return {
        (source, target): _pair(source, target)
        for source in ranks
        for target in ranks
        if source != target
    }


def has_full_mtlink(device_ids, world_size):
    if len(set(device_ids)) != world_size or world_size < 2:
        return False
    return all(
        access == 1 and links > 0 for access, links, _ in fabric(device_ids).values()
    )
