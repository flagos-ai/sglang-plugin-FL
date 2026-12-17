"""Run the SAM crop LayerNorm after the existing OP001 input hook."""

import logging
import os

import torch
from torch_musa.musa_graph import is_current_stream_capturing

from flaggems_sglang.ops.ocr_sam_crop_layer_norm import sam_crop_layer_norm


LOGGER = logging.getLogger(__name__)
SHAPE = (16, 40, 40, 768)
ROWS = int(os.getenv("SGLANG_FL_OCR_OP038_ROWS", "4"))
WARPS = int(os.getenv("SGLANG_FL_OCR_OP038_WARPS", "4"))
_logged = False


def install_sam_crop(norm):
    original = norm.forward

    def forward(input):
        global _logged
        weight, bias = norm.weight, norm.bias
        if (input.shape != SHAPE or input.device.type != "musa" or input.dtype != torch.bfloat16
                or not input.is_contiguous() or input.is_conj() or input.is_neg()
                or norm.eps != 1e-6 or weight is None or bias is None
                or weight.device != input.device or bias.device != input.device
                or weight.dtype != input.dtype or bias.dtype != input.dtype
                or not weight.is_contiguous() or not bias.is_contiguous()
                or torch.is_grad_enabled() or is_current_stream_capturing()):
            return original(input)
        output = sam_crop_layer_norm(input, weight, bias, ROWS, WARPS)
        if not _logged:
            LOGGER.info("OCR OP038 SAM crop FlagGems LayerNorm active rows=%d warps=%d", ROWS, WARPS)
            _logged = True
        return output

    norm.forward = forward
