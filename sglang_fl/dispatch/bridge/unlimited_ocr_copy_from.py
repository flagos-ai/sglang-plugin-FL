"""Replace the measured _copy_from inside the SAM LayerNorm input path."""

import os

import torch
from torch_musa.musa_graph import is_current_stream_capturing

from flaggems_sglang.ops.ocr_copy_from import sam_copy_from


TARGET = "sglang.srt.models.deepseek_ocr.Block.__init__"
TRACE_LABEL = "FlagOS::OCR::OP001::SAMLayerNormCopy"
SHAPE = (16, 40, 40, 768)
STRIDE = (1228800, 40, 1, 1600)
DIAGNOSTIC = os.getenv("SGLANG_FL_OCR_ATEN_DIAGNOSTIC") == "1"


def prepare_layer_norm_input(_norm, inputs):
    if len(inputs) != 1:
        return
    source, = inputs
    if (source.shape != SHAPE or source.dtype != torch.bfloat16 or source.device.type != "musa"
            or source.layout != torch.strided or source.stride() != STRIDE
            or source.is_conj() or source.is_neg() or torch.is_grad_enabled()
            or is_current_stream_capturing()):
        return

    destination = torch.empty_like(source, memory_format=torch.contiguous_format)
    if DIAGNOSTIC:
        with torch.profiler.record_function(TRACE_LABEL):
            return (sam_copy_from(source, destination, 768, 1600),)
    return (sam_copy_from(source, destination, 768, 1600),)


def initialize_block(original, block, *args, **kwargs):
    original(block, *args, **kwargs)
    for norm in (block.norm1, block.norm2):
        if type(norm) is torch.nn.LayerNorm and norm.normalized_shape == (768,):
            norm.register_forward_pre_hook(prepare_layer_norm_input)
            if os.getenv('SGLANG_FL_OCR_OP038_SAM') == '1':
                from .unlimited_ocr_sam_crop_layer_norm import install_sam_crop

                install_sam_crop(norm)


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(TARGET, initialize_block, HookType.AROUND)
    if os.getenv("SGLANG_FL_OCR_OPERATOR_BATCH"):
        from .unlimited_ocr_operator_batch import register as register_batch

        register_batch()
