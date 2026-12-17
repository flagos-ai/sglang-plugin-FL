"""Route the qualified OCR shapes to their FlagGems implementations."""

import logging
import os

import torch

from flaggems_sglang.ops.ocr_prefill_batch import (
    merge_segments, prefill_expert_sum, prefill_rope, sam_crop_projection,
)


LOG = logging.getLogger(__name__)
PREFILL_COUNTS = (6010, 12020, 18030)
ACTIVE = set(filter(None, os.getenv("SGLANG_FL_OCR_OPERATOR_BATCH", "").split(",")))
MERGE_ROWS = int(os.getenv("SGLANG_FL_OCR_OP055_ROWS", "4"))
ROPE = tuple(map(int, os.getenv("SGLANG_FL_OCR_OP060_CONFIG", "2,4,4").split(",")))
CONV_LAST = os.getenv("SGLANG_FL_OCR_OP020_INPUT_LAST") == "1"
CONV_OUTPUT_LAST = os.getenv("SGLANG_FL_OCR_OP020_OUTPUT_LAST") == "1"
CONV_CONFIG = tuple(map(int, os.getenv("SGLANG_FL_OCR_OP020_CONFIG", "64,64,4").split(",")))
_reported = set()


def report(op):
    if op not in _reported:
        LOG.info("OCR batch FlagGems route OP%s active", op)
        _reported.add(op)


def crop_projection(original, embed, value):
    conv = embed.proj
    layout = torch.channels_last if CONV_LAST else torch.contiguous_format
    if (value.device.type != "musa" or value.dtype != torch.bfloat16
            or value.shape != (16, 3, 640, 640) or not value.is_contiguous(memory_format=layout)
            or conv.weight.shape != (768, 3, 16, 16) or conv.weight.dtype != value.dtype
            or conv.bias is None or conv.bias.dtype != value.dtype
            or conv.stride != (16, 16) or conv.padding != (0, 0) or conv.dilation != (1, 1)
            or conv.groups != 1 or torch.is_grad_enabled()):
        return original(embed, value)
    result = sam_crop_projection(value, conv.weight, conv.bias, CONV_OUTPUT_LAST, *CONV_CONFIG)
    report("020")
    return result


def segmented_merge(original, prefix, tail):
    a, al, *_ = prefix
    b, bl, *_ = tail
    if (a.device.type != "musa" or a.dtype != torch.bfloat16 or a.ndim != 3 or a.shape[1:] != (10, 128)
            or b.shape != a.shape or b.dtype != a.dtype or b.device != a.device
            or not a.is_contiguous() or not b.is_contiguous()
            or al.shape != (10, a.shape[0]) or bl.shape != al.shape
            or al.dtype != torch.float32 or bl.dtype != al.dtype or al.device != a.device or bl.device != a.device):
        return original(prefix, tail)
    result = merge_segments(a, al, b, bl, MERGE_ROWS)
    report("055")
    return result


def expert_prefill_reduce(original, input, output, routed_scaling_factor):
    if (input.device.type != "musa" or input.dtype != torch.bfloat16 or input.shape[1:] != (6, 1280)
            or input.shape[0] not in PREFILL_COUNTS or output.shape != (input.shape[0], 1280)
            or not input.is_contiguous() or not output.is_contiguous() or output.device != input.device
            or output.dtype != input.dtype or type(routed_scaling_factor) not in (float, int)
            or torch._C._is_alias_of(input, output)):
        return original(input, output, routed_scaling_factor)
    prefill_expert_sum(input, output, routed_scaling_factor)
    report("058")


def rope_prefill(original, layer, positions, query, key, offsets=None, fused_set_kv_buffer_arg=None):
    if (not layer._use_sgl_rotary_musa or layer.head_size != 128 or layer.rotary_dim != 128 or not layer.is_neox_style
            or offsets is not None or fused_set_kv_buffer_arg is not None
            or query.device.type != "musa" or query.dtype != torch.bfloat16 or query.ndim != 2
            or query.shape[0] not in PREFILL_COUNTS or query.shape[1] != 1280 or key.shape != query.shape
            or key.dtype != query.dtype or key.device != query.device
            or query.stride() != (3840, 1) or key.stride() != (3840, 1)
            or positions.numel() != query.shape[0] or positions.device != query.device
            or positions.dtype not in (torch.int32, torch.int64) or not positions.is_contiguous()):
        return original(layer, positions, query, key, offsets, fused_set_kv_buffer_arg)
    layer._match_cos_sin_cache_dtype(query)
    cache = layer.cos_sin_cache
    if cache.ndim != 2 or cache.shape[1] != 128 or not cache.is_contiguous():
        return original(layer, positions, query, key, offsets, fused_set_kv_buffer_arg)
    result = prefill_rope(positions.flatten(), query, key, cache, *ROPE)
    report("060")
    return result


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    routes = {
        "020": ("sglang.srt.models.deepseek_ocr.PatchEmbed.forward", crop_projection),
        "055": ("sglang.srt.hardware_backend.musa.attention.unlimited_segmented_backend.merge_segments", segmented_merge),
        "058": ("sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe.moe_sum_reduce", expert_prefill_reduce),
        "060": ("sglang.srt.layers.rotary_embedding.base.RotaryEmbedding.forward_musa", rope_prefill),
    }
    for op in sorted(ACTIVE):
        target, function = routes[op]
        HookRegistry.register(target, function, HookType.AROUND)

    if os.getenv("SGLANG_FL_OCR_OP039") == "1":
        from .unlimited_ocr_image_spans import register as register_image_spans

        register_image_spans()

    if os.getenv("SGLANG_FL_OCR_OP059") == "1":
        from .unlimited_ocr_plain_rms_norm import register as register_plain_norm

        register_plain_norm()
