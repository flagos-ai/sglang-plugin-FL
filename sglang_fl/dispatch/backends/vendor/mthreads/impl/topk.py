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

# MUSA TopK operator implementation using sglang's built-in MUSA Triton kernels.
#
# sglang upstream ships topk_softmax / topk_sigmoid Triton kernels specifically
# for MUSA in: sglang.srt.hardware_backend.musa.kernels.topk
#
# Handles:
#   - scoring_func="softmax"  → fused FlagGems router or upstream topk_softmax
#   - scoring_func="sigmoid"  → topk_sigmoid_triton_kernel
#   - grouped topk / custom routing → delegated to select_experts (torch native)

from __future__ import annotations

from copy import copy
from typing import Optional

import torch

from sglang_fl.dispatch import resolve_op


def topk_musa(
    obj,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    *,
    num_token_non_padded: Optional[torch.Tensor] = None,
    expert_location_dispatch_info=None,
):
    """
    TopK expert routing on MUSA via Triton kernels.

    Uses the fused FlagGems router for supported softmax inputs and sglang's
    upstream MUSA Triton kernels for other softmax inputs and sigmoid. Falls
    back to select_experts for grouped topk, custom routing functions,
    fused shared experts, or sqrtsoftplus_log1p routing.

    Args:
        obj: The TopK instance (provides obj.topk_config, obj.layer_id)
        hidden_states: Input tensor [num_tokens, hidden_size]
        router_logits: Gating logits [num_tokens, num_experts]
        num_token_non_padded: Optional non-padded token count
        expert_location_dispatch_info: Optional EP dispatch info

    Returns:
        StandardTopKOutput(topk_weights, topk_ids, router_logits)
    """
    from sglang.srt.hardware_backend.musa.kernels.topk import (
        topk_sigmoid,
        topk_softmax,
    )
    from sglang.srt.layers.moe.topk import StandardTopKOutput, select_experts

    topk_cfg = obj.topk_config
    has_fused_shared = (
        getattr(topk_cfg, "num_fused_shared_experts", 0) > 0
        or getattr(topk_cfg, "num_shared_topk_slots", 0) > 0
    )

    # select_experts owns expert remapping, padding masks and non-unit
    # weight scaling. Resolve these before allocating or launching a router.
    # Changing the model's persistent config would alter later batches.
    if (
        getattr(topk_cfg, "use_grouped_topk", False)
        or getattr(topk_cfg, "custom_routing_function", None) is not None
        or has_fused_shared
        or getattr(topk_cfg, "sqrtsoftplus_log1p", False)
        or topk_cfg.scoring_func not in ("softmax", "sigmoid")
        or num_token_non_padded is not None
        or expert_location_dispatch_info is not None
        or getattr(topk_cfg, "routed_scaling_factor", None) not in (None, 1.0)
        or getattr(topk_cfg, "torch_native", False)
    ):
        topk_cfg = copy(topk_cfg)
        topk_cfg.torch_native = True
        return select_experts(
            hidden_states=hidden_states,
            layer_id=obj.layer_id,
            router_logits=router_logits,
            topk_config=topk_cfg,
            num_token_non_padded=num_token_non_padded,
            expert_location_dispatch_info=expert_location_dispatch_info,
        )

    topk = topk_cfg.top_k
    renormalize = topk_cfg.renormalize
    scoring_func = topk_cfg.scoring_func
    correction_bias = topk_cfg.correction_bias

    M = hidden_states.shape[0]
    topk_weights = torch.empty(
        M, topk, dtype=torch.float32, device=hidden_states.device
    )
    topk_ids = torch.empty(M, topk, dtype=torch.int32, device=hidden_states.device)

    if scoring_func == "softmax":
        moe_softcapping = float(getattr(topk_cfg, "moe_softcapping", 0.0) or 0.0)
        fast_topk = None
        if (
            router_logits.ndim == 2
            and router_logits.shape[1] <= 1024
            and 1 <= topk <= min(32, router_logits.shape[1])
        ):
            try:
                fast_topk = resolve_op("qwen4_moe_topk_softmax")
            except RuntimeError:
                # The dispatcher raises when no implementation can be selected.
                pass

        if fast_topk is not None:
            fast_topk(
                router_logits,
                topk,
                renormalize=renormalize,
                correction_bias=correction_bias,
                moe_softcapping=moe_softcapping,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
            )
        else:
            gating = router_logits.float()
            topk_softmax(
                topk_weights,
                topk_ids,
                gating,
                renormalize,
                moe_softcapping,
                correction_bias,
            )
    else:  # sigmoid
        gating = router_logits.float()
        topk_sigmoid(
            topk_weights,
            topk_ids,
            gating,
            renormalize,
            correction_bias,
        )

    return StandardTopKOutput(
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        router_logits=router_logits,
    )
