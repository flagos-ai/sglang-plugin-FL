# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""An exact-shape prefill runner for embedded, single-row media units in SRT 1.0.

The SRT dispatcher still owns request resets, runtime and model contexts.
Retain no session-owned tensor addresses. Replan the attention metadata for
each live append and copy the changing fields into stable graph buffers.
"""

from __future__ import annotations

from dataclasses import replace

import torch


def prefill_exclusion(device, hybrid):
    """Gate only the unverified composite graph, never native SRT decode."""
    if hybrid and device.type == "musa":
        # MP31 can pass the first warm checks and later diverge on real GDN
        # state. A faulty replay can poison the context, so never try it on a
        # live request. Keep the dense Talker and both decode graphs active.
        return "musa_hybrid_extend_replay_unsafe"
    return None


def _backends(runner):
    backend = runner.attn_backend
    return (
        getattr(backend, "full_attn_backend", backend),
        getattr(backend, "linear_attn_backend", None),
    )


class _MediaBucket:
    """A graph has its own copy of the row, embeds, positions and write IDs."""

    inputs = (
        "input_ids",
        "input_embeds",
        "positions",
        "mrope_positions",
        "seq_lens",
        "req_pool_indices",
        "out_cache_loc",
        "extend_prefix_lens",
        "extend_seq_lens",
        "extend_start_loc",
    )

    def __init__(self, runner, batch, capacity):
        self.runner = runner
        self.names = tuple(
            name for name in self.inputs if getattr(batch, name) is not None
        )
        self.static = fb = replace(
            batch,
            **{name: getattr(batch, name).contiguous().clone() for name in self.names},
        )
        fb.orig_seq_lens = fb.seq_lens
        fb.req_pool_indices_cpu = batch.req_pool_indices_cpu.clone()
        fb.seq_lens_cpu = batch.seq_lens_cpu.clone()
        ids = runner.runner_ids
        ids.own_plan(fb).bind(fb, ids, cols=None)
        runner.attn_backend.init_forward_metadata(fb)
        fb.mark_forward_metadata_ready()
        attention, linear = _backends(runner)
        meta = attention.forward_metadata
        if meta.windows or meta.custom_mask is not None:
            raise RuntimeError("unsupported KV attention metadata")
        # Metadata for eager Triton attention packs just the prefix. A
        # capture at the first prefix length would otherwise overrun the
        # original allocation at the very next unit.
        self.keys = torch.zeros(
            capacity, device=meta.kv_indices.device, dtype=meta.kv_indices.dtype
        )
        self.keys[: meta.kv_indices.numel()].copy_(meta.kv_indices)
        meta.kv_indices = self.keys
        self.full = meta
        self.linear = linear.forward_metadata if linear else None
        if self.linear is not None and self.linear.has_mamba_track_mask:
            raise RuntimeError("preplanned state tracking is unsupported")
        if self.linear is not None:
            # The Triton FLA helpers memoize by tensor identity and evict at
            # four entries. Retain the tables for the lifetime of this bucket.
            from sglang.kernels.ops.attention.fla.chunk import CHUNK_SIZE
            from sglang.kernels.ops.attention.fla.index import (
                prepare_chunk_indices,
                prepare_chunk_offsets,
                prepare_lens,
            )

            cu = self.linear.query_start_loc
            self.chunk_plan = (
                prepare_lens(cu),
                prepare_chunk_indices(cu, CHUNK_SIZE),
                prepare_chunk_offsets(cu, CHUNK_SIZE),
            )
        device = fb.input_ids.device
        xp = torch.get_device_module(device)
        self.graph = getattr(xp, device.type.upper() + "Graph")()
        stream = xp.Stream()
        self.stream = stream
        stream.wait_stream(xp.current_stream())
        with xp.stream(stream):
            for _ in range(2):
                fb.input_embeds.copy_(batch.input_embeds)
                runner.eager_runner.execute(fb)
            fb.input_embeds.copy_(batch.input_embeds)
        stream.synchronize()
        options = {"capture_error_mode": "relaxed"} if device.type == "musa" else {}
        with xp.graph(self.graph, stream=stream, **options):
            self.outputs = runner.eager_runner.execute(fb)
        self.done = xp.Event()
        self.busy = False

    @staticmethod
    def _copy(dst, src):
        if dst.data_ptr() != src.data_ptr():
            dst.copy_(src)

    def run(self, batch):
        stream = torch.get_device_module(batch.input_ids.device).current_stream()
        if self.busy:
            stream.wait_event(self.done)
        for name in self.names:
            self._copy(getattr(self.static, name), getattr(batch, name))
        runner = self.runner
        runner.attn_backend.init_forward_metadata(batch)
        full, linear = _backends(runner)
        src = full.forward_metadata
        self._copy(self.keys[: src.kv_indices.numel()], src.kv_indices)
        self._copy(self.full.kv_indptr, src.kv_indptr)
        self._copy(self.full.qo_indptr, src.qo_indptr)
        if self.linear is not None:
            # The single request has a fixed query range [0, bucket_size].
            # Its recurrent slot must still follow the current request row.
            self._copy(
                self.linear.mamba_cache_indices,
                linear.forward_metadata.mamba_cache_indices,
            )
        self.graph.replay()
        # Stream.push clones the logits and last hidden state immediately.
        # The owner orders switches to and from the Talker stream.
        self.done.record(stream)
        self.busy = True
        return self.outputs


class EmbeddedPrefillRunner:
    """SRT's TP1 prefill runner slot, restricted to the warmed model inputs."""

    def __init__(self, decoder):
        self.decoder = decoder
        self.buckets = {}
        self.building = False
        self.enabled = True
        self.replays = 0

    def info(self):
        return {"sizes": sorted(self.buckets), "replays": self.replays}

    def can_run_graph(self, batch):
        if not (
            self.enabled
            and batch.batch_size == 1
            and batch.input_embeds is not None
            and batch.forward_mode.is_extend()
            and batch.mamba_track_mask is None
            and batch.extend_prefix_lens_cpu is not None
            and batch.replace_embeds is None
        ):
            return False
        n = len(batch.input_ids)
        return self.building or n in self.buckets

    def execute(self, batch, **kwargs):
        n = len(batch.input_ids)
        if n not in self.buckets:
            if not self.building:
                raise RuntimeError("cannot capture on a live session")
            self.buckets[n] = _MediaBucket(
                self.decoder.runner, batch, self.decoder.capacity
            )
        self.replays += 1
        return self.buckets[n].run(batch)

    def warm(self, stream, step):
        # Each eager warmup mutates GDN and writes the new KV suffix. Work
        # only on a throwaway request and restore its recurrent state before
        # comparison. Never replay the warmup on a user request.
        with stream.speculative():
            self.enabled = False
            try:
                expected = step()
            finally:
                self.enabled = True
        with stream.speculative():
            self.building = True
            try:
                step()
            finally:
                self.building = False
        with stream.speculative():
            got = step()
        if (
            not got.replay
            or not torch.equal(expected.logits, got.logits)
            or (
                expected.hidden is not None
                and not torch.equal(expected.hidden, got.hidden)
            )
        ):
            raise RuntimeError(
                f"{self.decoder.role} prefill replay differs from eager execution"
            )
        self.replays = 0
