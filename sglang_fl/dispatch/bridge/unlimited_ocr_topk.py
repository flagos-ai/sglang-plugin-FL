"""Route the validated Unlimited-OCR Prefill TopK shape to FlagGems."""

import os

import torch


TARGET = "sglang.srt.layers.moe.topk.topk_softmax"
PREFILL_ROWS = 18030
EXPERTS = 64
TOP_K = 6


def matches(weights, ids, logits, renormalize, moe_softcapping, correction_bias):
    if (logits.shape != (PREFILL_ROWS, EXPERTS) or
            weights.shape != (PREFILL_ROWS, TOP_K) or ids.shape != weights.shape):
        return False
    if (logits.device.type != "musa" or weights.device != logits.device or ids.device != logits.device
            or logits.dtype not in (torch.bfloat16, torch.float32)
            or weights.dtype != torch.float32 or ids.dtype != torch.int32
            or not isinstance(renormalize, bool) or moe_softcapping != 0.0 or correction_bias is not None
            or not (logits.is_contiguous() and weights.is_contiguous() and ids.is_contiguous())):
        return False

    from sglang.srt.server_args import get_global_server_args

    server = get_global_server_args()
    return server.tp_size == 1 and server.ep_size == 1


def run(weights, ids, logits, renormalize):
    from flag_gems import topk_softmax

    topk_softmax(weights, ids, torch.empty_like(ids), logits, renormalize)


def around_topk_softmax(original, topk_weights, topk_ids, gating_output,
                        renormalize=False, moe_softcapping=0.0, correction_bias=None):
    if not matches(topk_weights, topk_ids, gating_output, renormalize,
                   moe_softcapping, correction_bias):
        return original(topk_weights, topk_ids, gating_output, renormalize,
                        moe_softcapping, correction_bias)
    return run(topk_weights, topk_ids, gating_output, renormalize)


def register():
    if os.getenv("SGLANG_FL_OCR_OP066") != "1":
        return

    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(TARGET, around_topk_softmax, HookType.AROUND)
