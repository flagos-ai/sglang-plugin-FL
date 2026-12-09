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

"""Register the eager BF16 CANN attention backend for Ascend Torch-FL."""

import torch
from sglang.srt.layers.attention.torch_native_backend import TorchNativeAttnBackend

from .flagos_fia import AttentionPlan


class FlagOSCANNBackend(TorchNativeAttnBackend):
    def __init__(self, model_runner):
        super().__init__(model_runner)
        self._pending = []

    def _run_fia(self, query, key, value, output, *, scale, blocked):
        pending = []
        for completion, plan in self._pending:
            if completion is not None and completion.query():
                plan.close()
            else:
                pending.append((completion, plan))
        self._pending = pending

        completion = torch.flagos.Event()
        plan = AttentionPlan(query, key, value, output, scale=scale, blocked=blocked)
        try:
            plan.enqueue()
            completion.record()
        except BaseException:
            # A failed event record does not establish completion.
            self._pending.append((None, plan))
            raise
        self._pending.append((completion, plan))

    @staticmethod
    def _has_fia_layout(q, out, k, v):
        return (
            q.device.type == "flagos"
            and q.dtype == k.dtype == v.dtype == out.dtype == torch.bfloat16
            and k.shape == v.shape
            and out.is_contiguous()
            and q.shape[-1] == k.shape[-1] == out.shape[-1]
            and q.shape[1] % k.shape[1] == 0
        )

    def _run_requests(
        self,
        query,
        output,
        k_cache,
        v_cache,
        req_to_token,
        req_pool_indices,
        seq_lens,
        query_lens,
        prefix_lens,
        scaling,
        causal,
    ):
        start = 0
        scale = scaling if scaling is not None else query.shape[-1] ** -0.5
        for slot, kv_len, q_len, prefix_len in zip(
            req_pool_indices.tolist(), seq_lens, query_lens, prefix_lens, strict=True
        ):
            if q_len == 0:
                continue
            locations = req_to_token[slot, :kv_len].to(torch.long)
            key = k_cache.index_select(0, locations).contiguous()
            value = v_cache.index_select(0, locations).contiguous()
            q = query[start : start + q_len].contiguous()
            out = output[start : start + q_len]
            blocked = None
            if causal:
                query_pos = torch.arange(q_len, device=q.device) + prefix_len
                key_pos = torch.arange(kv_len, device=q.device)
                blocked = key_pos.unsqueeze(0) > query_pos.unsqueeze(1)
            self._run_fia(q, key, value, out, scale=scale, blocked=blocked)
            start += q_len
        return output

    def _run_sdpa_forward_extend(
        self,
        query,
        output,
        k_cache,
        v_cache,
        req_to_token,
        req_pool_indices,
        seq_lens,
        extend_prefix_lens,
        extend_seq_lens,
        encoder_lens=None,
        scaling=None,
        enable_gqa=False,
        causal=False,
        is_cross_attn=False,
        sliding_window_size=None,
    ):
        if (
            is_cross_attn
            or sliding_window_size is not None
            or not self._has_fia_layout(query, output, k_cache, v_cache)
        ):
            return super()._run_sdpa_forward_extend(
                query,
                output,
                k_cache,
                v_cache,
                req_to_token,
                req_pool_indices,
                seq_lens,
                extend_prefix_lens,
                extend_seq_lens,
                encoder_lens,
                scaling=scaling,
                enable_gqa=enable_gqa,
                causal=causal,
                is_cross_attn=is_cross_attn,
                sliding_window_size=sliding_window_size,
            )
        return self._run_requests(
            query,
            output,
            k_cache,
            v_cache,
            req_to_token,
            req_pool_indices,
            seq_lens.tolist(),
            extend_seq_lens.tolist(),
            extend_prefix_lens.tolist(),
            scaling,
            causal,
        )

    def _run_sdpa_forward_decode(
        self,
        query,
        output,
        k_cache,
        v_cache,
        req_to_token,
        req_pool_indices,
        seq_lens,
        encoder_lens=None,
        scaling=None,
        enable_gqa=False,
        causal=False,
        is_cross_attn=False,
        sliding_window_size=None,
    ):
        if (
            is_cross_attn
            or sliding_window_size is not None
            or not self._has_fia_layout(query, output, k_cache, v_cache)
        ):
            return super()._run_sdpa_forward_decode(
                query,
                output,
                k_cache,
                v_cache,
                req_to_token,
                req_pool_indices,
                seq_lens,
                encoder_lens,
                scaling=scaling,
                enable_gqa=enable_gqa,
                causal=causal,
                is_cross_attn=is_cross_attn,
                sliding_window_size=sliding_window_size,
            )
        lengths = seq_lens.tolist()
        return self._run_requests(
            query,
            output,
            k_cache,
            v_cache,
            req_to_token,
            req_pool_indices,
            lengths,
            [1] * len(lengths),
            [length - 1 for length in lengths],
            scaling,
            causal,
        )


def register_flagos_cann():
    from sglang.srt.layers.attention.attention_registry import ATTENTION_BACKENDS
    from sglang.srt.server_args import add_attention_backend_choices

    if "flagos_cann" not in ATTENTION_BACKENDS:
        ATTENTION_BACKENDS["flagos_cann"] = FlagOSCANNBackend
        add_attention_backend_choices(["flagos_cann"])
