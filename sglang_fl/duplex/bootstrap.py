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
