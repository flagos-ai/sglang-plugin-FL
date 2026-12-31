# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


"""Set the explicit ServeBackend's dispatch profile before SRT loads its plugins."""

from __future__ import annotations

import os


def requested(argv):
    """Mirror the 1.0 CLI selector, including last-option-wins semantics."""
    if argv[1:2] != ["serve"]:
        return False
    selected = None
    args = iter(argv[2:])
    for item in args:
        if item == "--model-type":
            selected = next(args, None)
        elif item.startswith("--model-type="):
            selected = item.partition("=")[2]
    return selected == "fl-duplex"


def configure_dispatch():
    """Explicit duplex processes only. Respect caller overrides and the built-in route."""
    import triton
    from packaging.version import Version

    os.environ.setdefault("SGLANG_PLATFORM", "sglang_fl")
    os.environ.setdefault("SGLANG_PLUGINS", "sglang_fl")
    os.environ.setdefault("SGLANG_FL_DISAGG_FLAGCX", "0")
    os.environ.setdefault("SGLANG_EXTERNAL_MODEL_PACKAGE", "sglang_fl.duplex.models")
    # Triton 3.8 changed the block pointer representation. The pinned
    # FlagGems pointwise code generator expects the earlier element_ty API.
    legacy_block_ptr = Version(triton.__version__).release[:2] < (3, 8)
    if "SGLANG_FL_FLAGOS_BLACKLIST" not in os.environ:
        os.environ.setdefault(
            "SGLANG_FL_FLAGOS_WHITELIST", "silu" if legacy_block_ptr else "rms_norm"
        )
    if not legacy_block_ptr and "SGLANG_FL_OOT_WHITELIST" not in os.environ:
        os.environ.setdefault("SGLANG_FL_OOT_BLACKLIST", "TopK,SiluAndMul")


def register_hybrid_ops():
    """SRT 1.0 skips automatic kernel selection on an out-of-tree platform."""
    from sglang.kernels.fused_op import BaseFusedOp
    from sglang.kernels.ops.mamba.causal_conv1d_triton import CausalConv1dOp
    from sglang.srt.platforms import current_platform
    from sglang_fl import _get_oot_filters, _oot_enabled_for

    if current_platform.device_type != "cuda":
        raise ValueError("MiniCPM-o 5.5 full-duplex currently requires CUDA")
    if not current_platform.is_out_of_tree():
        return
    key = current_platform.get_dispatch_key_name()
    if key != "cuda":
        raise ValueError(f"unvalidated hybrid attention platform {key}")
    trace_path, allow, deny = _get_oot_filters()
    if not _oot_enabled_for(CausalConv1dOp.__name__, allow, deny):
        raise ValueError("hybrid prefill requires the CausalConv1dOp Triton bridge")
    # The OOT default is forward_native, which is a stub for this op. Select the
    # same portable SRT kernel as the in-tree dispatcher before the first call.
    BaseFusedOp.register_oot_forward(CausalConv1dOp, CausalConv1dOp.forward_triton, key)
    if trace_path:
        with open(trace_path, "a") as trace:
            trace.write(
                f"[OOT-REGISTER] platform={key} op=CausalConv1dOp backend=triton\n"
            )
