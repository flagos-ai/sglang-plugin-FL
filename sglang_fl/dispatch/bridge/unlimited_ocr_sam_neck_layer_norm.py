"""Select the fused OCR SAM neck path for the qualified BF16 layouts."""

import logging
import os

import torch
from torch_musa.musa_graph import is_current_stream_capturing

from flaggems_sglang.ops.ocr_sam_neck_layer_norm import SHAPES, sam_neck_layer_norm


TRACE_LABEL = "FlagOS::OCR::SAMNeckLayerNorm2d"
DIAGNOSTIC = os.getenv("SGLANG_FL_OCR_ATEN_DIAGNOSTIC") == "1"
VERIFY_INPUTS = os.getenv("SGLANG_FL_OCR_SAM_NECK_VERIFY") == "1"
LOGGER = logging.getLogger(__name__)
_verified = set()


def matches(layer, value):
    return (
        value.device.type == "musa" and value.dtype == torch.bfloat16
        and tuple(value.shape) in SHAPES and value.is_contiguous()
        and not layer.training and not torch.is_grad_enabled() and layer.eps == 1e-6
        and all(tensor.shape == (256,) and tensor.dtype == value.dtype
                and tensor.device == value.device and tensor.is_contiguous()
                for tensor in (layer.weight, layer.bias))
        and not is_current_stream_capturing()
    )


def around_layer_norm(original, layer, value):
    if not matches(layer, value):
        return original(layer, value)
    if not DIAGNOSTIC:
        return sam_neck_layer_norm(value, layer.weight, layer.bias, layer.eps)
    height = value.shape[2]
    with torch.profiler.record_function(f"{TRACE_LABEL}::{height}"):
        result = sam_neck_layer_norm(value, layer.weight, layer.bias, layer.eps)
    key = (id(layer), height)
    if VERIFY_INPUTS and key not in _verified:
        reference = original(layer, value)
        if not torch.equal(reference.view(torch.int16), result.view(torch.int16)):
            raise RuntimeError(f"SAM neck BF16 shadow check failed at height {height}")
        _verified.add(key)
        LOGGER.info("OCR SAM neck BF16 shadow exact height=%d layer=%d", height, id(layer))
    return result


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register("sglang.srt.models.deepseek_ocr.LayerNorm2d.forward",
                          around_layer_norm, HookType.AROUND)
