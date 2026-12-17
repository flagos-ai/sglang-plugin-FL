"""Opt-in OCR routes that reuse the pinned FlagGems math implementations."""

import logging
import os

import flag_gems
import torch
from torch_musa.musa_graph import is_current_stream_capturing

from flaggems_sglang.ops.ocr_aten_003_006 import swiglu_decode


LOG = logging.getLogger(__name__)
DIAGNOSTIC = os.getenv("SGLANG_FL_OCR_ATEN_DIAGNOSTIC") == "1"
KEY = "PrivateUse1"
VISION_SDPA = "torch.nn.functional.scaled_dot_product_attention"
SWIGLU_WIDTHS = {3584, 13696}
# KV page reclamation may combine the slots of every request in a batch.
UNIQUE_LIMITS = {torch.int32: 1_048_576, torch.int64: 8192}
VISION_LAYOUTS = {
    (1, 16, 257, 64): (789504, 64, 3072, 1),
    (16, 16, 101, 64): (310272, 64, 3072, 1),
}
_library = None
_reported = set()


def dispatch(operator, provider, *args, **kwargs):
    if not DIAGNOSTIC:
        return provider(*args, **kwargs)
    with torch.profiler.record_function(f"FlagOS::OCR::{operator}"):
        output = provider(*args, **kwargs)
    if operator not in _reported:
        LOG.info("OCR FlagGems group hit %s", operator)
        _reported.add(operator)
    return output


def swiglu_route(native):
    def run(keys, input):
        if (input.device.type == "musa" and input.dtype == torch.bfloat16
                and input.ndim == 2 and 1 <= input.shape[0] <= 128 and input.shape[1] in SWIGLU_WIDTHS
                and input.is_contiguous() and not torch.is_grad_enabled()):
            return dispatch("OP003", swiglu_decode, input)
        return native.call_boxed(keys, input)

    return run


def around_vision_sdpa(native, query, key, value, *args, **kwargs):
    stride = VISION_LAYOUTS.get(tuple(query.shape))
    eligible = (
        stride is not None and query.device.type == "musa" and not args
        and set(kwargs) <= {"attn_mask"} and kwargs.get("attn_mask") is None
        and not torch.is_grad_enabled() and not is_current_stream_capturing()
        and all(t.shape == query.shape and t.device == query.device
                and t.dtype == torch.bfloat16 and t.stride() == stride
                for t in (query, key, value))
    )
    if eligible:
        result, _ = dispatch("OP005", flag_gems.scaled_dot_product_attention_forward, query, key, value)
        return result
    return native(query, key, value, *args, **kwargs)


def unique_route(native):
    def run(keys, self, sorted=True, return_inverse=False, return_counts=False):
        if (self.device.type == "musa" and self.ndim == 1
                and 0 < self.numel() <= UNIQUE_LIMITS.get(self.dtype, 0) and self.is_contiguous() and sorted
                and not return_inverse and not return_counts and not is_current_stream_capturing()):
            output = dispatch("OP006", flag_gems._unique2, self)
            if DIAGNOSTIC:
                LOG.info("OCR OP006 FlagGems dtype=%s size=%d pages=%d", self.dtype, self.numel(), output[0].numel())
            return tuple(tensor if tensor is not None else self.new_empty((0,), dtype=torch.int64)
                         for tensor in output)
        return native.call_boxed(keys, self, sorted, return_inverse, return_counts)

    return run


def register():
    global _library
    selected = set(filter(None, os.getenv("SGLANG_FL_OCR_003_006", "").split(",")))
    if selected - {"003", "005", "006"}:
        raise ValueError(f"Unsupported Unlimited-OCR operator selection {selected}")
    if _library is None:
        library = torch.library.Library("aten", "IMPL")
        try:
            if "003" in selected:
                native = torch.library.get_kernel("aten::_fused_swiglu_forward", KEY)
                library.impl("_fused_swiglu_forward", swiglu_route(native), KEY, with_keyset=True)
            if "006" in selected:
                native = torch.library.get_kernel("aten::_unique2", KEY)
                library.impl("_unique2", unique_route(native), KEY, with_keyset=True)
        except Exception:
            library._destroy()
            raise
        _library = library
    if "005" in selected:
        from sglang.srt.plugins.hook_registry import HookRegistry, HookType

        HookRegistry.register(VISION_SDPA, around_vision_sdpa, HookType.AROUND)
    LOG.info("OCR FlagGems group enabled %s", ",".join(sorted(selected)))
