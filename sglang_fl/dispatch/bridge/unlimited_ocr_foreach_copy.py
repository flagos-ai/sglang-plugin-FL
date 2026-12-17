"""Route the qualified OCR Decode Graph staging copy to FlagGems-sglang."""

import os

import torch
from torch_musa.musa_graph import is_current_stream_capturing

from flaggems_sglang.ops.ocr_foreach_copy import copy_decode_fields


TARGET = "sglang.srt.model_executor.cuda_graph_buffer_registry._grouped_foreach_copy_"
TRACE_LABEL = "FlagOS::OCR::OP002::DecodeInputCopy"
DIAGNOSTIC = os.getenv("SGLANG_FL_OCR_ATEN_DIAGNOSTIC") == "1"
DESTINATION_DTYPES = (torch.int64, torch.int64, torch.int64, torch.int64, torch.int32)
DTYPES = DESTINATION_DTYPES + (torch.int64,) * 5


def around_grouped_copy(original, dsts, srcs):
    if len(dsts) != 5 or len(srcs) != 5:
        return original(dsts, srcs)

    device = dsts[0].device
    size = dsts[0].numel()
    if device.type != "musa" or not 1 <= size <= 128:
        return original(dsts, srcs)

    tensors = (*dsts, *srcs)
    if (not all(t.device == device and t.dtype == dtype and t.layout == torch.strided
                and t.shape == (size,) and t.stride() == (1,) and not t.is_neg()
                for t, dtype in zip(tensors, DTYPES))
            or len({t.untyped_storage().data_ptr() for t in tensors}) != len(tensors)
            or device.index != torch.musa.current_device()
            or is_current_stream_capturing()):
        return original(dsts, srcs)

    if DIAGNOSTIC:
        with torch.profiler.record_function(TRACE_LABEL):
            copy_decode_fields(dsts, srcs, size)
    else:
        copy_decode_fields(dsts, srcs, size)
    # Match the mutations made by aten::_foreach_copy_ for versioned buffers.
    torch.autograd.graph.increment_version(dsts)


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(TARGET, around_grouped_copy, HookType.AROUND)
