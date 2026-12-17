# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Flatten framework-owned QSA decode buffers for the unified dispatch API."""

from sglang_fl.dispatch import resolve_op


def _can_replay_with_gpu_kernels(original, self, metadata, seq_lens):
    if seq_lens.device.type == "musa" and self.req_to_token is not None:
        from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool

        return isinstance(metadata.indexer_metadata.token_to_kv_pool, QSATokenToKVPool)
    return original(self, metadata, seq_lens)


def _replay_metadata(
    original,
    self,
    *,
    bs,
    req_pool_indices,
    seq_lens,
    forward_mode,
    spec_info,
    seq_lens_cpu,
    num_padding=0,
):
    from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool

    if (
        seq_lens.device.type != "musa"
        or not forward_mode.is_decode()
        or spec_info is not None
        or self.req_to_token is None
        or not isinstance(self.token_to_kv_pool, QSATokenToKVPool)
    ):
        return original(
            self,
            bs=bs,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            forward_mode=forward_mode,
            spec_info=spec_info,
            seq_lens_cpu=seq_lens_cpu,
            num_padding=num_padding,
        )
    metadata = self._cuda_graph_metadata[(forward_mode, bs)]
    indexer = metadata.indexer_metadata
    operation = resolve_op("qsa_build_decode_metadata")
    operation(
        seq_lens,
        req_pool_indices,
        self.req_to_token,
        metadata.sequence_lengths,
        metadata.row_req_pool_indices,
        indexer.graph_prefix_lengths,
        indexer.graph_compressed_lengths,
        indexer.graph_write_locs,
        indexer.graph_compressed_page_table,
        indexer.decode_logical_positions,
        indexer.pending_ring_slots,
        indexer.graph_ring_group_locs,
        indexer.compress_ratio,
        indexer.token_to_kv_pool.qsa_compressed_page_size * indexer.compress_ratio,
        num_padding or 0,
    )
    self.forward_metadata = metadata


def _replay_multistep_draft_metadata(original, self, forward_batch, in_capture=False):
    if (
        not in_capture
        and forward_batch.seq_lens.device.type == "musa"
        and self.attn_backends
    ):
        from sglang.srt.layers.attention.qsa.graph_metadata import (
            launch_draft_graph_metadata,
            prepare_draft_graph_metadata,
        )
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        num_padding = getattr(forward_batch, "num_padding", None)
        num_padding = num_padding if num_padding is not None else 0
        bs = forward_batch.batch_size
        # The upstream preparation builds a small tuple of borrowed tensor
        # references. Rebuild it so recapture and pool replacement cannot
        # replay stale addresses for an unchanged batch size.
        first = self.attn_backends[0]
        metadata = tuple(
            backend._cuda_graph_metadata[(ForwardMode.DECODE, bs)]
            for backend in self.attn_backends
        )
        pool = metadata[0].indexer_metadata.token_to_kv_pool
        if all(
            backend.req_to_token is first.req_to_token
            and backend.token_to_kv_pool is pool
            and backend._can_replay_with_gpu_kernels(m, forward_batch.seq_lens)
            and m.indexer_metadata.token_to_kv_pool is pool
            and m.sequence_lengths.numel() == bs
            and m.indexer_metadata.graph_compressed_page_table.shape
            == metadata[0].indexer_metadata.graph_compressed_page_table.shape
            for backend, m in zip(self.attn_backends, metadata)
        ):
            args = prepare_draft_graph_metadata(metadata, first.req_to_token, pool)
            launch_draft_graph_metadata(
                args,
                forward_batch.seq_lens,
                forward_batch.req_pool_indices,
                bs,
                num_padding,
            )
            for backend, m in zip(self.attn_backends, metadata):
                backend.forward_metadata = m
            return
    return original(self, forward_batch, in_capture=in_capture)


def _compute_position_musa(
    original, attn_backend, extend_prefix_lens, extend_seq_lens, extend_seq_lens_sum
):
    if extend_prefix_lens.device.type == "musa":
        from sglang.srt.model_executor.forward_batch_info import compute_position_triton

        return compute_position_triton(
            extend_prefix_lens, extend_seq_lens, extend_seq_lens_sum
        )
    return original(
        attn_backend, extend_prefix_lens, extend_seq_lens, extend_seq_lens_sum
    )


def _init_multistep(original, self, model_runner, topk, speculative_num_steps):
    from sglang.srt.runtime_context import get_spec

    draft = get_spec().speculative_num_draft_tokens
    if (speculative_num_steps, topk, draft) != (3, 1, 4):
        raise NotImplementedError(
            "Qwen3.8 MUSA MTP requires steps=3, topk=1 and draft_tokens=4"
        )
    return original(self, model_runner, topk, speculative_num_steps)


def hooks():
    from sglang.srt.plugins.hook_registry import HookType

    return [
        (
            "sglang.srt.layers.attention.qwen_sparse_attn_backend."
            "QwenSparseMultiStepDraftBackend.__init__",
            _init_multistep,
            HookType.AROUND,
        ),
        (
            "sglang.srt.model_executor.forward_batch_info.compute_position",
            _compute_position_musa,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.attention.qwen_sparse_attn_backend."
            "QwenSparseAttnBackend._can_replay_with_gpu_kernels",
            _can_replay_with_gpu_kernels,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.attention.qwen_sparse_attn_backend."
            "QwenSparseAttnBackend._replay_cuda_graph_metadata",
            _replay_metadata,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.attention.qwen_sparse_attn_backend."
            "QwenSparseMultiStepDraftBackend.init_forward_metadata_out_graph",
            _replay_multistep_draft_metadata,
            HookType.AROUND,
        ),
    ]
