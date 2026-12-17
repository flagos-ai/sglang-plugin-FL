"""Dispatch the native-weight FlagTree route at the OCR Prefill TopK call site."""

import logging
import os

from sglang_fl.dispatch.bridge.unlimited_ocr_topk import TARGET, matches


MARKER = "FlagOS::OCR::OP066::TopKSoftmax"
DIAGNOSTIC = os.getenv("SGLANG_FL_OCR_ATEN_DIAGNOSTIC") == "1"
LOGGER = logging.getLogger(__name__)
_logged_binary = False


def around(original, topk_weights, topk_ids, gating_output,
           renormalize=False, moe_softcapping=0.0, correction_bias=None):
    from torch import bfloat16

    args = (topk_weights, topk_ids, gating_output, renormalize, moe_softcapping, correction_bias)
    if (renormalize or gating_output.dtype != bfloat16 or not matches(*args)
            or any(t.data_ptr() % 16 for t in args[:3])):
        return original(*args)

    from flaggems_sglang.ops.ocr_topk_native_weights import topk_native_weights

    if not DIAGNOSTIC:
        return topk_native_weights(*args[:4])

    from torch.profiler import record_function
    from flaggems_sglang.ops.ocr_topk_native_weights import _kernel

    with record_function(MARKER):
        result = topk_native_weights(*args[:4])
    global _logged_binary
    if not _logged_binary:
        binary, _ = _kernel(gating_output.device.index)
        LOGGER.info("OCR OP066 native-weight binary sha256=%s", binary["sha256"])
        _logged_binary = True
    return result


def register():
    if os.getenv("SGLANG_FL_OCR_OP066_NATIVE_WEIGHTS") != "1":
        return

    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(TARGET, around, HookType.AROUND)
