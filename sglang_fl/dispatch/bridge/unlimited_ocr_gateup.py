"""Select the FlagGems expert GateUp for the recorded OCR Prefill shape."""

from hashlib import sha256
import logging
import os
from pathlib import Path

import torch
import triton.language as tl


LOGGER = logging.getLogger(__name__)
TRACE_LABEL = 'FlagOS::OCR::OP064::GateUp'
TARGET = 'sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe.invoke_fused_moe_kernel'
DISABLED_OPTIONS = frozenset({
    'use_fp8_w8a8', 'use_int8_w8a8', 'use_int8_w8a16', 'use_int4_w4a16',
    'per_channel_quant', 'no_combine', 'a_use_tma', 'b_use_tma', 'c_sorted',
    'fuse_sum_all_reduce', 'fuse_add_to_output', 'mask_output', 'lora_preserve_base',
})
OPTIONS = DISABLED_OPTIONS | {'compute_type', 'block_shape', 'filter_expert', 'router_topk', 'add_output_mask'}
DIAGNOSTIC = os.getenv('SGLANG_FL_OCR_ATEN_DIAGNOSTIC') == '1'
_logged_provider = False


def matches(args, options):
    if len(args) != 15:
        return False
    (activations, weight, bias, out, a_scale, b_scale, b_zp, topk_weights, topk_ids,
     sorted_token_ids, expert_ids, num_tokens_post_padded, mul_routed_weight, top_k, config) = args
    if (activations.shape != (18030, 1280) or weight.shape != (64, 1792, 1280)
            or out.shape not in ((108180, 1792), (18030, 6, 1792)) or top_k != 6):
        return False
    if (set(options) - OPTIONS or any(options.get(name, False) for name in DISABLED_OPTIONS)
            or options.get('compute_type') != tl.bfloat16 or options.get('block_shape') is not None
            or options.get('add_output_mask') is not None or options.get('router_topk', 1) != 1
            or any(t is not None for t in (bias, a_scale, b_scale, b_zp)) or mul_routed_weight
            or config.get('BLOCK_SIZE_M') != 64 or activations.device.type != 'musa'):
        return False

    from sglang.srt.server_args import get_global_server_args

    server = get_global_server_args()
    if server.tp_size != 1 or server.ep_size != 1:
        return False
    if topk_weights.shape != (18030, 6) or topk_ids.shape != (18030, 6):
        return False
    if sorted_token_ids.ndim != 1 or expert_ids.ndim != 1 or num_tokens_post_padded.numel() != 1:
        return False
    tensors = (
        (activations, torch.bfloat16), (weight, torch.bfloat16), (out, torch.bfloat16),
        (topk_weights, torch.float32), (topk_ids, torch.int32), (sorted_token_ids, torch.int32),
        (expert_ids, torch.int32), (num_tokens_post_padded, torch.int32),
    )
    return all(t.device == activations.device and t.dtype == dtype and t.is_contiguous()
               for t, dtype in tensors)


def run_gate_up(args, options):
    from flaggems_sglang.ops.ocr_gateup import gate_up

    (activations, weight, _, out, _, _, _, topk_weights, _, sorted_token_ids,
     expert_ids, num_tokens_post_padded, _, top_k, config) = args
    return gate_up(activations, weight, out, topk_weights, sorted_token_ids, expert_ids,
                   num_tokens_post_padded, top_k, config, options['compute_type'])


def around_gate_up(original, *args, **options):
    if not matches(args, options):
        return original(*args, **options)
    if not DIAGNOSTIC:
        return run_gate_up(args, options)

    global _logged_provider
    if not _logged_provider:
        from flaggems_sglang.ops.ocr_gateup import dispatch_fused_moe_kernel

        source = Path(dispatch_fused_moe_kernel.__code__.co_filename)
        LOGGER.info('OCR OP064 GateUp provider=%s file=%s sha256=%s', dispatch_fused_moe_kernel.__module__,
                    source, sha256(source.read_bytes()).hexdigest())
        _logged_provider = True
    with torch.profiler.record_function(TRACE_LABEL):
        return run_gate_up(args, options)


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(TARGET, around_gate_up, HookType.AROUND)
