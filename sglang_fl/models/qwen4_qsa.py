# SPDX-License-Identifier: Apache-2.0
"""MUSA QSA dispatch and exact all-block selection for short contexts."""

import torch

from sglang_fl.dispatch import resolve_op


def _forward(original, self, hidden, positions, batch, metadata, *args, **kwargs):
    if not getattr(self, "_fl_qwen38", False):
        return original(self, hidden, positions, batch, metadata, *args, **kwargs)
    previous_metadata = getattr(self, "_fl_current_metadata", None)
    self._fl_current_metadata = metadata
    is_graph = bool(getattr(metadata, "is_cuda_graph", False))
    lengths = getattr(batch, "seq_lens_cpu", None)
    # In MUSA Graph capture/replay, always run the general sparse QSA path
    # (persistent MQA + Triton radix Top-512), which early-exits in <0.1 ms
    # when seq_len <= 2048 and scales seamlessly to 4K / 16K / 64K / 256K
    # without locking the graph to a <=2048 replay limit.
    self._fl_all_decode_blocks = (
        not is_graph
        and lengths is not None
        and len(lengths) > 0
        and max(lengths) <= self.block_topk * self.compress_ratio
    )
    try:
        return original(self, hidden, positions, batch, metadata, *args, **kwargs)
    finally:
        self._fl_all_decode_blocks = False
        self._fl_current_metadata = previous_metadata


def _prefill(
    original, self, q, keys, starts, ends, positions, lengths, max_row_keys=None
):
    if not getattr(self, "_fl_qwen38", False) or max_row_keys is None:
        return original(self, q, keys, starts, ends, positions, lengths, max_row_keys)
    if max_row_keys > self.block_topk:
        from sglang.srt.layers.attention.qsa.kernel import expand_qsa_block_indices
        from sglang.srt.layers.attention.qsa.qsa_indexer import (
            _qsa_prefill_row_chunk_size,
        )

        metadata = self._fl_current_metadata
        cache, pages, _, _ = metadata.get_decode_mqa_inputs(self.layer_id)
        request_ids = metadata.get_token_to_batch_idx()
        sequence_lengths = metadata.get_seqlens_int32()
        output = torch.empty(
            (q.shape[0], self.token_topk + self.compress_ratio - 1),
            dtype=torch.int32,
            device=q.device,
        )
        chunk = _qsa_prefill_row_chunk_size(q.shape[0], max_row_keys, q.shape[1])
        score = resolve_op("qsa_mqa_paged")
        select = resolve_op("qwen4_qsa_topk")
        for start in range(0, q.shape[0], chunk):
            rows = slice(start, min(start + chunk, q.shape[0]))
            logits, visible = score(
                q[rows, : self.index_n_heads, :],
                cache,
                pages,
                request_ids[rows],
                positions[rows],
                sequence_lengths,
                self.compress_ratio,
                num_columns=max_row_keys,
                min_scored_len=self.block_topk,
            )
            blocks = select(
                logits,
                torch.zeros_like(visible),
                visible,
                self.block_topk,
                unordered=True,
            )
            output[rows] = expand_qsa_block_indices(
                blocks,
                positions[rows],
                lengths[rows],
                self.compress_ratio,
                self.token_topk,
            )
        return output
    from sglang.srt.layers.attention.qsa.kernel import expand_qsa_block_indices

    blocks = resolve_op("qwen4_qsa_all_blocks")(ends - starts, self.block_topk)
    return expand_qsa_block_indices(
        blocks, positions, lengths, self.compress_ratio, self.token_topk
    )


def _decode(
    original,
    self,
    q,
    cache,
    pages,
    compressed_lengths,
    max_model_len,
    positions,
    lengths,
    defer_expansion=False,
):
    if not getattr(self, "_fl_qwen38", False):
        return original(
            self,
            q,
            cache,
            pages,
            compressed_lengths,
            max_model_len,
            positions,
            lengths,
            defer_expansion,
        )
    if not getattr(self, "_fl_all_decode_blocks", False):
        from sglang.srt.layers.attention.qsa.kernel import expand_qsa_block_indices

        requests = torch.arange(q.shape[0], dtype=torch.int32, device=q.device)
        logits, visible = resolve_op("qsa_mqa_paged")(
            q[:, : self.index_n_heads, :],
            cache,
            pages,
            requests,
            positions,
            lengths,
            self.compress_ratio,
            num_columns=max_model_len,
            min_scored_len=self.block_topk,
        )
        blocks = resolve_op("qwen4_qsa_topk")(
            logits,
            torch.zeros_like(visible),
            visible,
            self.block_topk,
            unordered=True,
        )
        if defer_expansion:
            return blocks
        return expand_qsa_block_indices(
            blocks, positions, lengths, self.compress_ratio, self.token_topk
        )
    blocks = resolve_op("qwen4_qsa_all_blocks")(compressed_lengths, self.block_topk)
    if defer_expansion:
        return blocks
    from sglang.srt.layers.attention.qsa.kernel import expand_qsa_block_indices

    return expand_qsa_block_indices(
        blocks, positions, lengths, self.compress_ratio, self.token_topk
    )


def _no_cuda_jit(original, self, *args, **kwargs):
    if not getattr(self, "_fl_qwen38", False):
        return original(self, *args, **kwargs)
    return False


def _use_compress(original, self, pool):
    if not getattr(self, "_fl_qwen38", False):
        return original(self, pool)
    return (
        getattr(self, "_fl_qwen38", False)
        and self.index_head_dim == 128
        and self.rotary_emb.rotary_dim == 64
        and self.rotary_emb.is_neox_style
        and not getattr(self.rotary_emb, "mrope_interleaved_glm", False)
        and getattr(pool, "qsa_rope_position_buffer", None) is not None
    )


def _compress(
    original, self, pool, group_locs, write_locs, source_keys=None, source_rope=None
):
    if not getattr(self, "_fl_qwen38", False) or not _use_compress(None, self, pool):
        return original(self, pool, group_locs, write_locs, source_keys, source_rope)
    if source_keys is None:
        source_keys = pool.get_qsa_key_state_buffer(self.layer_id)
    if source_rope is None:
        source_rope = pool.qsa_rope_position_buffer
    cache = pool.get_qsa_compressed_k_buffer(self.layer_id)
    rows = group_locs.shape[0]
    requests = torch.arange(rows, device=group_locs.device, dtype=torch.int32)
    positions = torch.full_like(requests, self.compress_ratio - 1)
    section = tuple(self.rotary_emb.mrope_section or (32, 0, 0))
    resolve_op("qsa_compress_norm_mrope_store_groups")(
        source_keys.view(-1, 1, 1, self.index_head_dim),
        group_locs,
        requests,
        positions,
        write_locs,
        cache.view(-1, 1, 1, self.index_head_dim),
        self.k_layernorm.weight,
        self.rotary_emb.cos_sin_cache,
        self.compress_ratio,
        self.k_layernorm.variance_epsilon,
        self.rotary_emb.rotary_dim,
        section,
        self.rotary_emb.mrope_interleaved,
        source_rope.view(-1, 1, 1, 3),
    )


def _lookup_draft_indices(original, self, forward_batch, layer_id):
    """An eager MTP step can prepare QSA metadata before DP pads its batch."""
    from copy import copy

    count = getattr(forward_batch, "_original_batch_size", None)
    pools = forward_batch.req_pool_indices
    if (
        count is not None
        and count < pools.numel()
        and forward_batch.forward_mode.is_decode()
        and getattr(forward_batch, "dp_padding_mode", None) is not None
        and not getattr(self.forward_metadata, "is_cuda_graph", False)
    ):
        metadata = self.get_indexer_metadata(layer_id, forward_batch)
        positions = metadata.decode_logical_positions
        if positions is None:
            positions = metadata.get_seqlens_expanded()
        if positions.numel() == count:
            forward_batch = copy(forward_batch)
            forward_batch.req_pool_indices = pools[:count]
    return original(self, forward_batch, layer_id)


def _valid_indices(indices, metadata, batch, rows):
    """Ignore only proven DP padding. Never silently clip real queries."""
    ids = (
        metadata.row_req_pool_indices
        if metadata.is_cuda_graph
        else metadata.token_to_batch_idx
    )
    count = ids.numel()
    if ids.ndim == 1 and count == indices.shape[0] and count <= rows:
        return indices
    lengths = getattr(batch, "extend_seq_lens_cpu", None)
    original = getattr(batch, "_original_batch_size", None)
    # Draft metadata can precede DP alignment in prepare_mlp_sync_batch.
    # Decode has one row per original request. Padding owns no KV slots.
    if (
        not metadata.is_cuda_graph
        and ids.ndim == 1
        and count < rows == indices.shape[0]
    ):
        if (
            batch.forward_mode.is_extend_without_speculative()
            and lengths is not None
            and count == sum(int(x) for x in lengths)
        ) or (
            batch.forward_mode.is_decode()
            and original == count
            and getattr(batch, "dp_padding_mode", None) is not None
        ):
            return indices[:count]
    raise ValueError(
        f"QSA row mismatch: queries={rows}, indices={tuple(indices.shape)}, "
        f"request_ids={tuple(ids.shape)}, mode={batch.forward_mode}, lengths={lengths}, original={original}"
    )


def _attention(
    original,
    self,
    q,
    k,
    v,
    layer,
    forward_batch,
    save_kv_cache=True,
    topk_indices=None,
    **kwargs,
):
    if "qsa_output_gate" not in kwargs:
        return original(
            self,
            q,
            k,
            v,
            layer,
            forward_batch,
            save_kv_cache=save_kv_cache,
            topk_indices=topk_indices,
            **kwargs,
        )
    attention = resolve_op("qsa_sparse_paged_attention")
    store = resolve_op("qsa_store_kv_cache_rows")
    pool = self.token_to_kv_pool
    key_cache = pool.layer_router.read(layer.layer_id).key().unsqueeze(1)
    value_cache = pool.layer_router.read(layer.layer_id).value().unsqueeze(1)
    metadata = self._resolve_metadata(forward_batch)
    indices = self._expand_block_indices(topk_indices, metadata)
    query = q.reshape(-1, layer.tp_q_head_num, layer.head_dim)
    num_rows = query.shape[0]
    indices = _valid_indices(indices, metadata, forward_batch, num_rows)
    valid_rows = indices.shape[0]
    if not valid_rows:
        return query.new_zeros((num_rows, layer.tp_q_head_num * layer.head_dim))
    gate = kwargs["qsa_output_gate"]
    if gate is not None:
        gate = gate.reshape(-1, layer.tp_q_head_num, layer.head_dim)[:valid_rows]
    forward_mode = getattr(forward_batch, "forward_mode", None)
    prefill = (
        not metadata.is_cuda_graph
        and forward_mode is not None
        and forward_mode.is_extend_without_speculative()
        and forward_batch.seq_lens_cpu is not None
        and forward_batch.extend_seq_lens_cpu is not None
        and len(forward_batch.seq_lens_cpu) > 0
    )
    dense = None
    if prefill:
        from sglang_fl.dispatch import get_default_manager

        manager = get_default_manager()
        if manager.registry.snapshot().impls_by_op.get("qwen4_qsa_dense_varlen"):
            dense = resolve_op("qwen4_qsa_dense_varlen")
    union_attn = (
        resolve_op("qsa_sparse_paged_prefill_union") if dense is not None else None
    )
    if save_kv_cache:
        store(
            key_cache,
            value_cache,
            forward_batch.out_cache_loc,
            k.view(-1, layer.tp_k_head_num, layer.head_dim),
            v.view(-1, layer.tp_v_head_num, layer.head_dim),
        )
    if prefill:
        seq_lens = [int(x) for x in forward_batch.seq_lens_cpu]
        ext_lens = [int(x) for x in forward_batch.extend_seq_lens_cpu]
        max_seq = max(seq_lens)
        if (
            dense is not None
            and max_seq <= min(2048, int(indices.shape[1]))
            and seq_lens == ext_lens
            and sum(ext_lens) == valid_rows
        ):
            cu = torch.zeros(len(ext_lens) + 1, dtype=torch.int32, device=query.device)
            cu[1:] = torch.tensor(
                ext_lens, dtype=torch.int32, device=query.device
            ).cumsum(0)
            k_in = k.view(-1, layer.tp_k_head_num, layer.head_dim)[
                :valid_rows
            ].contiguous()
            v_in = v.view(-1, layer.tp_v_head_num, layer.head_dim)[
                :valid_rows
            ].contiguous()
            output = dense(
                query[:valid_rows].contiguous(),
                k_in,
                v_in,
                cu,
                cu,
                max_seq,
                max_seq,
                softmax_scale=layer.scaling,
                causal=True,
            )
            if gate is not None:
                output = output * torch.sigmoid(gate.float()).to(output.dtype)
            return self._pad_extend_output(output, num_rows)
        if (
            dense is not None
            and sum(ext_lens) == valid_rows
            and union_attn is not None
            and len(seq_lens) == len(ext_lens)
            and int(indices.shape[1]) >= 2048
            and all(s >= e > 0 for s, e in zip(seq_lens, ext_lens))
        ):
            token_table = metadata.token_slot_table
            output = torch.empty_like(query[:valid_rows])
            k_flat = k.view(-1, layer.tp_k_head_num, layer.head_dim)[:valid_rows]
            v_flat = v.view(-1, layer.tp_v_head_num, layer.head_dim)[:valid_rows]
            row_start = 0
            for req_i, (s_len, e_len) in enumerate(zip(seq_lens, ext_lens)):
                prefix_len = s_len - e_len
                row_end = row_start + e_len
                if prefix_len == 0:
                    dense_end = min(e_len, 2048)
                    cu = torch.tensor(
                        [0, dense_end], dtype=torch.int32, device=query.device
                    )
                    dense_out = dense(
                        query[row_start : row_start + dense_end].contiguous(),
                        k_flat[row_start : row_start + dense_end].contiguous(),
                        v_flat[row_start : row_start + dense_end].contiguous(),
                        cu,
                        cu,
                        dense_end,
                        dense_end,
                        softmax_scale=layer.scaling,
                        causal=True,
                    )
                    if gate is not None:
                        dense_out = dense_out * torch.sigmoid(
                            gate[row_start : row_start + dense_end].float()
                        ).to(dense_out.dtype)
                    output[row_start : row_start + dense_end] = dense_out
                    if e_len > dense_end:
                        s0 = row_start + dense_end
                        union_attn(
                            query[s0:row_end],
                            key_cache,
                            value_cache,
                            indices[s0:row_end],
                            token_table,
                            req_i,
                            dense_end,
                            s_len,
                            softmax_scale=layer.scaling,
                            out=output[s0:row_end],
                            gate=(gate[s0:row_end] if gate is not None else None),
                        )
                else:
                    union_attn(
                        query[row_start:row_end],
                        key_cache,
                        value_cache,
                        indices[row_start:row_end],
                        token_table,
                        req_i,
                        prefix_len,
                        s_len,
                        softmax_scale=layer.scaling,
                        out=output[row_start:row_end],
                        gate=(gate[row_start:row_end] if gate is not None else None),
                    )
                row_start = row_end
            return self._pad_extend_output(output, num_rows)
    if metadata.is_cuda_graph:
        # Decode graph metadata carries a dummy token table. The framework
        # updates the request-pool indices and full table before each replay.
        token_table = self.req_to_token_pool.req_to_token
        request_ids = metadata.row_req_pool_indices
    else:
        token_table = metadata.token_slot_table
        request_ids = metadata.token_to_batch_idx
    split_workspace = None
    if int(indices.shape[1]) >= 256 and 1 <= valid_rows <= 256:
        num_splits = 16
        hq = query.shape[1]
        hd = query.shape[2]
        if metadata.is_cuda_graph:
            # Allocate inside the active graph pool so each captured graph owns
            # its own static workspace addresses with zero replay overhead.
            split_workspace = (
                torch.empty(
                    (valid_rows, hq, num_splits, hd),
                    dtype=torch.float32,
                    device=query.device,
                ),
                torch.empty(
                    (valid_rows, hq, num_splits),
                    dtype=torch.float32,
                    device=query.device,
                ),
                torch.empty(
                    (valid_rows, hq, num_splits),
                    dtype=torch.float32,
                    device=query.device,
                ),
            )
        else:
            ws = getattr(self, "_fl_qsa_split_ws", None)
            if (
                ws is None
                or ws[0].shape[0] < valid_rows
                or ws[0].shape[1] != hq
                or ws[0].shape[2] != num_splits
                or ws[0].shape[3] != hd
                or ws[0].device != query.device
            ):
                cap = max(256, valid_rows)
                ws = (
                    torch.empty(
                        (cap, hq, num_splits, hd),
                        dtype=torch.float32,
                        device=query.device,
                    ),
                    torch.empty(
                        (cap, hq, num_splits),
                        dtype=torch.float32,
                        device=query.device,
                    ),
                    torch.empty(
                        (cap, hq, num_splits),
                        dtype=torch.float32,
                        device=query.device,
                    ),
                )
                self._fl_qsa_split_ws = ws
            split_workspace = (
                ws[0][:valid_rows],
                ws[1][:valid_rows],
                ws[2][:valid_rows],
            )
    attn_kwargs = {"gate": gate}
    if split_workspace is not None:
        attn_kwargs["split_workspace"] = split_workspace
    output = attention(
        query[:valid_rows],
        key_cache,
        value_cache,
        indices,
        token_table,
        request_ids,
        layer.scaling,
        **attn_kwargs,
    )
    return self._pad_extend_output(output, num_rows)


def hooks():
    from sglang.srt.plugins.hook_registry import HookType

    prefix = "sglang.srt.layers.attention.qsa.qsa_indexer.QSAIndexer."
    targets = []
    targets.extend(
        (prefix + name, function, HookType.AROUND)
        for name, function in (
            ("_use_fused_prep", _no_cuda_jit),
            ("_use_fused_compress", _use_compress),
            ("_fused_compress_store", _compress),
            ("_forward_impl", _forward),
            ("select_prefill_tokens", _prefill),
            ("select_decode_tokens", _decode),
        )
    )
    backend = (
        "sglang.srt.layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend."
    )
    targets.append(
        (backend + "lookup_mtp_sparse_indices", _lookup_draft_indices, HookType.AROUND)
    )
    targets.extend(
        (backend + name, _attention, HookType.AROUND)
        for name in ("forward_extend", "forward_decode")
    )
    targets.append(
        (
            "sglang.srt.models.qwen4_exp.Qwen4ExpAttentionDecoderLayer.self_attention",
            _self_attention,
            HookType.AROUND,
        )
    )
    return targets


def _self_attention(
    original,
    self,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    forward_batch: object,
) -> torch.Tensor:
    # With DP attention a peer may have no verification rows. There is no
    # local QKV work on this attention-TP group. The layer must still join
    # the shared MoE collectives after the attention sublayer.
    if (
        getattr(self, "_fl_qwen38", False)
        and forward_batch.attn_cp_metadata is None
        and hidden_states.shape[0] == 0
    ):
        return torch.empty_like(hidden_states)
    from sglang.srt.models import qwen4_exp as model

    if (
        not self.is_qsa
        or not getattr(self, "_fl_qwen38", False)
        or forward_batch.attn_cp_metadata is not None
        or forward_batch.forward_mode.is_target_verify()
    ):
        return original(self, positions, hidden_states, forward_batch)
    overlap_indexer = (
        self.is_qsa
        and self.alt_stream is not None
        and model.get_is_capture_mode()
        # Graph breaks must stay off the decode overlap stream.
        and not model.is_in_breakable_cuda_graph()
        and hidden_states.shape[0] < model._QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD
    )
    attention_kwargs = {}
    if overlap_indexer:
        # Safe to overlap: the indexer reads only hidden_states/positions,
        # and writes QSA-private pool buffers.
        current_stream = torch.cuda.current_stream()
        self.alt_stream.wait_stream(current_stream)

    q, k, v, gate = self._prepare_qkv_gate(
        positions=positions,
        hidden_states=hidden_states,
        forward_batch=forward_batch,
    )

    if overlap_indexer:
        with torch.cuda.stream(self.alt_stream):
            topk_indices = self._compute_qsa_topk_indices(
                hidden_states, positions, forward_batch
            )
        current_stream.wait_stream(self.alt_stream)
        # Allocated on alt_stream, consumed by attention on the current
        # stream; tell the caching allocator before alt_stream is reused.
        topk_indices.record_stream(current_stream)
        attention_kwargs["topk_indices"] = topk_indices
    elif self.is_qsa:
        if (
            model._shards_rows_over_cp(forward_batch)
            and not model.get_is_capture_mode()
        ):
            from sglang.srt.layers.attention.qsa.glue import (
                resolve_qsa_sparse_backend,
            )

            # Every CP rank issues the K/V gather before the index-key
            # gather, overlapping it with the indexer's local computation.
            resolve_qsa_sparse_backend(model.get_attn_backend()).prefetch_cp_kv(
                self.attn, k, v, forward_batch
            )
        attention_kwargs["topk_indices"] = self._compute_qsa_topk_indices(
            hidden_states, positions, forward_batch
        )

    attention_kwargs["qsa_output_gate"] = gate
    attn_output = self.attn(q, k, v, forward_batch, **attention_kwargs)
    output, _ = self.o_proj(attn_output)
    return output
