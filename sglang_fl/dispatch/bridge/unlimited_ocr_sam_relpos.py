"""Route the validated OCR SAM global Attention shapes to FlagOS."""

import logging
import os


LOGGER = logging.getLogger(__name__)
TARGET = "sglang.srt.models.deepseek_ocr.sam_relpos"
TRACE_LABEL = "FlagOS::OCR::OP065::SAMRelPos"
DIAGNOSTIC = os.getenv("SGLANG_FL_OCR_ATEN_DIAGNOSTIC") == "1"
_logged_grids = set()


def matches(q, k, v, rel_h, rel_w, height, width):
    from torch import bfloat16
    from flaggems_sglang.ops.ocr_sam_relpos import SHAPES

    shape = SHAPES.get(height)
    if height != width or shape is None or q.shape != shape or q.device.type != "musa":
        return False
    bias_prefix = (shape[0] * shape[1], shape[2])
    height_bias = (*bias_prefix, height, 1)
    width_bias = (*bias_prefix, 1, width)
    return all(
        tensor.shape == expected and tensor.dtype == bfloat16 and tensor.device == q.device
        and (not tensor.is_contiguous() or tensor.data_ptr() % 16 == 0)
        for tensor, expected in (
            (q, shape), (k, shape), (v, shape), (rel_h, height_bias), (rel_w, width_bias),
        )
    )


def around_sam_relpos(original, q, k, v, rel_h, rel_w, height, width):
    if not matches(q, k, v, rel_h, rel_w, height, width):
        return original(q, k, v, rel_h, rel_w, height, width)

    from flaggems_sglang.ops.ocr_sam_relpos import sam_relpos_musa

    if not DIAGNOSTIC:
        return sam_relpos_musa(q, k, v, rel_h, rel_w, height, width)

    from torch.profiler import record_function
    from flaggems_sglang.ops.ocr_sam_relpos import active_binary

    with record_function(f"{TRACE_LABEL}::{height}"):
        output = sam_relpos_musa(q, k, v, rel_h, rel_w, height, width)
    if height not in _logged_grids:
        LOGGER.info("OCR OP065 FlagTree launch grid=%d sha256=%s", height, active_binary(height, q.device.index))
        _logged_grids.add(height)
    return output


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(TARGET, around_sam_relpos, HookType.AROUND)
