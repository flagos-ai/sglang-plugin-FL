# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Two serialized SRT 1.0 decoders sharing TP1, never sharing KV or capture arenas."""

from __future__ import annotations

import logging
import socket
import tempfile
import threading
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
from sglang.srt import runtime_context as rt
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.distributed import bootstrap
from sglang.srt.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.models.registry import ModelRegistry
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

from .condition import SpeechCondition
from .graph import duplex_graphs

logger = logging.getLogger(__name__)

_GROUPS = (
    "world_group",
    "tp_group",
    "pp_group",
    "moe_ep_group",
    "moe_dp_group",
    "moe_tp_group",
    "attn_tp_group",
    "attn_cp_group",
    "shared_experts_tp_group",
    "dcp_group",
)


def _groups(context):
    selected = {}
    for key in _GROUPS:
        try:
            group = getattr(context.parallel, key)
        except RuntimeError:
            # Disabled parallel groups are unpublished in SRT 1.0.
            continue
        if group is not None:
            selected[key] = group
    for key in ("world_group", "tp_group", "pp_group"):
        if key not in selected or selected[key].world_size != 1:
            raise RuntimeError("fl-duplex supports a single TP1 process")
    return selected


def _port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@dataclass
class Step:
    logits: torch.Tensor
    hidden: torch.Tensor | None
    replay: bool


class Decoder:
    def __init__(self, pair, role, view, capacity):
        self.role = role
        self.pair = pair
        self.capacity = capacity
        self.device = pair.device
        self.calls = Counter()
        opts = pair.opts
        args = ServerArgs(
            model_path=str(view),
            device=self.device.type,
            dtype="bfloat16",
            skip_tokenizer_init=True,
            load_format="safetensors",
            context_length=capacity,
            max_total_tokens=capacity * opts.max_sessions + 128,
            mem_fraction_static=0.76,
            max_running_requests=opts.max_sessions,
            disable_radix_cache=True,
            disable_overlap_schedule=True,
            page_size=1,
            cuda_graph_backend_decode="full" if opts.graph else "disabled",
            cuda_graph_backend_prefill="disabled",
            cuda_graph_max_bs_decode=1,
            return_hidden_states_mode="last" if role == "thinker" else None,
            attention_backend=opts.attention_backend,
            startup_weight_load_mode="serial",
            random_seed=opts.seed,
            disable_custom_all_reduce=True,
            dist_init_addr=f"127.0.0.1:{pair.port}",
        )
        self.ctx = rt.create_context(
            args, role="scheduler", ranks=rt.SpawnRanks(world_rank=0, gpu_id=0)
        )
        with duplex_graphs(opts.graph), self.scope():
            if pair.parallel is None:
                bootstrap.init_parallel_runtime(
                    server_args=args, device=self.device.type, dist_port=pair.port
                )
                pair.parallel = self.ctx
            else:
                self.ctx.parallel.override_permanently(**_groups(pair.parallel))
            cfg = ModelConfig.from_server_args(args)
            bootstrap.init_layer_runtime(model_config=cfg)
            logger.info("loading %s as %s", role, cfg.hf_config.architectures)
            runner = ModelRunner(
                model_config=cfg,
                mem_fraction_static=args.mem_fraction_static,
                gpu_id=0,
                nccl_port=pair.port,
                server_args=args,
            )
            if runner.startup_weight_load is not None:
                raise RuntimeError("serial weight loading required")
            runner.alloc_memory_pool()
            runner.init_attention_backends()
            runner.init_cuda_graphs()
            if runner.page_size != 1:
                raise RuntimeError(
                    f"single-token KV allocator required, got {runner.page_size}"
                )
            self.runner = runner
            self.rows = runner.req_to_token_pool
            self.slots = runner.token_to_kv_pool_allocator
            self.embeddings = runner.model.model.embed_tokens
            if self.embeddings.weight.device != self.device:
                raise RuntimeError(f"{role} was loaded on the wrong device")
            self.vocab = cfg.hf_config.vocab_size
            self.width = cfg.hf_config.hidden_size
            logger.info("ready %s", self.info())

    @contextmanager
    def scope(self):
        self.pair.check_thread()
        with rt.use_context(self.ctx):
            yield

    def embed(self, tokens):
        with self.scope():
            x = torch.as_tensor(tokens, dtype=torch.long, device=self.device)
            return self.embeddings(x)

    def available(self):
        with self.scope():
            return self.rows.available_size(), self.slots.available_size()

    def info(self):
        r = self.runner
        return {
            "role": self.role,
            "model": type(r.model).__name__,
            "device": str(self.embeddings.weight.device),
            "dtype": str(self.embeddings.weight.dtype),
            "width": self.width,
            "vocab": self.vocab,
            "prefill": r.prefill_attention_backend_str,
            "decode": r.decode_attention_backend_str,
            "backend": type(r.attn_backend).__name__,
            "pool": type(r.token_to_kv_pool).__name__,
            "page_size": r.page_size,
            "available": self.available(),
            "graph_backend": type(
                getattr(getattr(r, "decode_cuda_graph_runner", None), "backend", None)
            ).__name__,
            "graph_captured": r.decode_cuda_graph_captured,
            "graph_bs": r.decode_cuda_graph_capture_bs,
            "calls": dict(self.calls),
        }


class Stream:
    """One owned request row and a bounded, session-private KV reservation."""

    def __init__(self, decoder):
        self.decoder = decoder
        self.device = decoder.device
        self.length = 0
        self.closed = False
        self.failed = False
        with decoder.scope():
            rows = decoder.rows.alloc_rows(1)
            if rows is None:
                raise BufferError(f"{decoder.role} has no free request rows")
            self.rows = rows
            self.slots = None
            try:
                self.slots = decoder.slots.alloc(decoder.capacity)
                if self.slots is None:
                    raise BufferError(f"{decoder.role} KV reservation failed")
                decoder.rows.write(
                    (rows[0], slice(0, decoder.capacity)), self.slots.int()
                )
                self.host_row = torch.tensor(rows, dtype=torch.long, device="cpu")
                self.row = self.host_row.to(self.device)
                self.positions = torch.arange(decoder.capacity, device=self.device)
                self.first = torch.zeros(1, device=self.device, dtype=torch.int32)
            except BaseException:
                self.close()
                raise

    def close(self):
        if self.closed:
            return
        with self.decoder.scope():
            self.closed = True
            if self.slots is not None:
                self.decoder.slots.free(self.slots)
            self.decoder.rows.free_rows(self.rows)
            self.slots = None

    def rewind(self, length=0):
        if self.closed or self.failed or not 0 <= length <= self.length:
            raise ValueError("invalid KV rewind")
        self.length = length

    def push(self, tokens, embeds=None):
        if self.closed or self.failed:
            raise RuntimeError("inactive stream")
        d = self.decoder
        with d.scope():
            ids = torch.as_tensor(tokens, device=self.device, dtype=torch.long).reshape(
                -1
            )
            n = ids.numel()
            end = self.length + n
            if not n or end > d.capacity:
                raise BufferError(
                    f"invalid {d.role} extension: {self.length}+{n}/{d.capacity}"
                )
            if embeds is not None and (
                embeds.shape != (n, d.width) or embeds.device != self.device
            ):
                raise ValueError("embedding length, width or device mismatch")
            decode = n == 1 and self.length > 0 and embeds is None
            host_len = torch.tensor([end], device="cpu", dtype=torch.int32)
            seq = host_len.to(self.device)
            # The SRT residual path may update its input buffer in place. Keep the
            # session's prompt/condition immutable across rollback and rollover.
            owned = embeds.clone() if embeds is not None else None
            batch = ForwardBatch(
                forward_mode=ForwardMode.DECODE if decode else ForwardMode.EXTEND,
                batch_size=1,
                input_ids=ids,
                input_embeds=owned,
                req_pool_indices=self.row,
                req_pool_indices_cpu=None if decode else self.host_row,
                seq_lens=seq,
                orig_seq_lens=seq,
                seq_lens_cpu=host_len,
                seq_lens_sum=end,
                max_seq_len_host=end,
                out_cache_loc=self.slots[self.length : end],
                positions=self.positions[self.length : end],
                can_run_decode_cuda_graph=decode,
                capture_hidden_mode=CaptureHiddenMode.LAST
                if d.role == "thinker"
                else CaptureHiddenMode.NULL,
                spec_algorithm=SpeculativeAlgorithm.NONE,
                contains_last_prefill_chunk=not decode,
                attention_kv_len_lower_bound=self.length,
                lora_ids=[None],
            )
            if not decode:
                batch.extend_num_tokens = n
                batch.extend_seq_lens_cpu = [n]
                batch.extend_prefix_lens_cpu = [self.length]
                batch.extend_logprob_start_lens_cpu = [0]
                batch.extend_seq_lens = torch.tensor(
                    [n], device=self.device, dtype=torch.int32
                )
                batch.extend_prefix_lens = torch.tensor(
                    [self.length], device=self.device, dtype=torch.int32
                )
                batch.extend_start_loc = self.first
            runner_ids = d.runner.runner_ids
            runner_ids.own_plan(batch).bind(batch, runner_ids, cols=None)
            batch._init_num_token_non_padded(
                device=d.runner.device, is_draft_worker=False
            )
            try:
                output = d.runner.forward(batch)
                values = output.logits_output
                # Replay and eager tails can overwrite the same buffers next step.
                logits = values.next_token_logits[-1, : d.vocab].clone()
                hidden = (
                    values.hidden_states[-1].clone() if d.role == "thinker" else None
                )
            except BaseException:
                self.failed = True
                raise
            self.length = end
            d.calls[
                "replay" if output.can_run_graph else ("decode" if decode else "extend")
            ] += 1
            return Step(logits, hidden, output.can_run_graph)


class Pair:
    def __init__(self, checkpoint, opts, device):
        self.checkpoint = checkpoint
        self.opts = opts
        self.device = torch.device(device)
        self.port = _port()
        self.parallel = None
        self.thread = threading.get_ident()
        self.work = None

    def check_thread(self):
        if threading.get_ident() != self.thread:
            raise RuntimeError("all SRT calls must be serialized on the owner thread")

    def __enter__(self):
        from .models.decoders import EntryClass

        if not all(cls.__name__ in ModelRegistry.models for cls in EntryClass):
            ModelRegistry.register("sglang_fl.duplex.models", strict=True)
        if any(ModelRegistry.models[cls.__name__] is not cls for cls in EntryClass):
            raise RuntimeError("decoder registration collision")
        self.work = tempfile.TemporaryDirectory(prefix="fl-duplex-")
        root = Path(self.work.name)
        try:
            self.thinker = Decoder(
                self, "thinker", self.checkpoint.view("thinker", root), 8192
            )
            self.talker = Decoder(
                self, "talker", self.checkpoint.view("talker", root), 4096
            )
            self.condition = SpeechCondition(
                self.checkpoint, self.device, self.talker.embeddings.weight.dtype
            )
            if (
                self.thinker.rows is self.talker.rows
                or self.thinker.slots is self.talker.slots
            ):
                raise RuntimeError("decoder caches must be distinct")
            return self
        except BaseException:
            self.close()
            raise

    @contextmanager
    def session(self):
        thinker = Stream(self.thinker)
        try:
            talker = Stream(self.talker)
            try:
                yield thinker, talker
            finally:
                talker.close()
        finally:
            thinker.close()

    def close(self):
        self.check_thread()
        if self.parallel is not None:
            with rt.use_context(self.parallel):
                destroy_model_parallel()
                destroy_distributed_environment()
                bootstrap.reset_parallel_initialised()
            self.parallel = None
        if self.work is not None:
            self.work.cleanup()
            self.work = None

    def __exit__(self, *args):
        self.close()
