# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Allocate embedded SRT runners' forward inputs independently during startup.

SRT 1.0.0's input_buffers.share_input_buffer intentionally shares a process
pool for sequential forwards. Two TP1 decoders on overlapping streams need
separate storage even though rt.use_context serializes their host launches.
No SRT file, class, dispatch key or graph is patched. Restore the original
pool object before entering the next initialization or serving clients.
"""

from __future__ import annotations

from contextlib import contextmanager
from threading import RLock

_building = RLock()


@contextmanager
def _own_pool(module, buffers):
    with _building:
        previous = getattr(module, "_forward_input_buffer_pool", None)
        if not isinstance(previous, dict):
            raise RuntimeError("expected the SRT 1.0 forward input pool")
        module._forward_input_buffer_pool = buffers
        try:
            yield
        finally:
            module._forward_input_buffer_pool = previous


@contextmanager
def private_inputs(buffers):
    if buffers is None:
        yield
        return
    from sglang.srt.model_executor import input_buffers

    with _own_pool(input_buffers, buffers):
        yield


def _storage(buffers):
    return {
        (t.device, t.untyped_storage().data_ptr())
        for t in buffers.values()
        if t.numel()
    }


def verify_input_isolation(left, right):
    overlap = _storage(left.forward_inputs) & _storage(right.forward_inputs)
    if overlap:
        raise RuntimeError("Thinker and Talker share forward input storage")

    # Check the live graph tensors too: registry sources can bypass the pool.
    def live(decoder):
        decode = getattr(decoder.runner, "decode_cuda_graph_runner", None)
        if decode is None:
            return {}
        return {
            key: getattr(decode.buffers, key)
            for key in (
                "input_ids",
                "positions",
                "out_cache_loc",
                "req_pool_indices",
                "seq_lens",
            )
        }

    a, b = live(left), live(right)
    if _storage(a) & _storage(b):
        raise RuntimeError("aliased SRT decode graph inputs")
    return dict(
        thinker=len(left.forward_inputs),
        talker=len(right.forward_inputs),
        checked_fields=sorted(a.keys() & b.keys()),
        shared_allocations=0,
    )
