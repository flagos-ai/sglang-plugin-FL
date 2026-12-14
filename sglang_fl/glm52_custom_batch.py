"""Scope two GLM-5.2 custom routes to the pinned SGLang/MUSA runtime."""

import hashlib
import importlib.util
import logging
import os
from pathlib import Path

import torch


LOGGER = logging.getLogger(__name__)
HITS = set()
INDEXER = "sglang.srt.layers.attention.nsa.nsa_indexer"
FP8 = "sglang.srt.layers.quantization.fp8_kernel"
ROUTES = {
    "hadamard": (INDEXER, "rotate_activation", "512ea677a97924eae0187c3ab6ebd858f8c52fd0e92220108303559e16a1272d"),
    "quant-v2": (FP8, "sgl_per_token_group_quant_8bit", "aad6e49421d8c2992ca47af7c28f0f02021a8edbeb53016338223deb17fba204"),
}


def record_route(name):
    if name not in HITS:
        HITS.add(name)
        LOGGER.warning("GLM-5.2 custom %.20s routed to FlagGems", name)


def hadamard(original, x):
    if (x.device.type != "musa" or x.dtype != torch.bfloat16 or x.ndim not in (2, 3)
            or x.shape[-1] != 128 or x.numel() == 0 or not x.is_contiguous()):
        return original(x)

    from flag_gems.ops.hadamard_transform import _fht_kernel_1d

    result = torch.empty_like(x)
    _fht_kernel_1d[(x.numel() // 128,)](
        x, result, 128 ** -0.5, 128, 128,
        DIM=128, LOG_N=7, BLOCK_SIZE=128, INPUT_IS_FP16=False,
        INPUT_IS_BF16=True, num_warps=1, num_stages=1,
    )
    record_route("hadamard")
    return result


def supports_quant(input, output_q, output_s):
    if not (input.device.type == "musa" and input.device == output_q.device == output_s.device
            and input.dtype == torch.bfloat16 and output_q.dtype == torch.float8_e4m3fn
            and output_s.dtype == torch.float32 and input.ndim == 2
            and input.shape[0] in (8, 16, 24, 32) and input.shape[1] == 6144
            and input.is_contiguous() and output_q.is_contiguous()
            and output_q.shape == input.shape and output_s.shape == (input.shape[0], 48)
            and input.storage_offset() == output_q.storage_offset() == output_s.storage_offset() == 0):
        return False
    return output_s.stride() in ((48, 1), (1, input.shape[0]))


def quant_v2(original, input, output_q, output_s, group_size, eps, fp8_min, fp8_max,
             scale_ue8m0=False, fuse_silu_and_mul=False, masked_m=None, enable_v2=None):
    if not (enable_v2 is True and group_size == 128 and eps == 1e-10
            and (fp8_min, fp8_max) == (-448.0, 448.0)
            and not scale_ue8m0 and not fuse_silu_and_mul and masked_m is None
            and supports_quant(input, output_q, output_s)):
        return original(input, output_q, output_s, group_size, eps, fp8_min, fp8_max,
                        scale_ue8m0, fuse_silu_and_mul, masked_m, enable_v2)

    from flaggems_sglang.ops.glm52_group_quant_musa import glm52_group_quant_v2

    glm52_group_quant_v2(input, output_q, output_s)
    record_route("quant-v2")


def register():
    selected = os.environ.get("SGLANG_FL_GLM52_CUSTOM_BATCH", "").split(",")
    if selected == [""]:
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    hooks = {"hadamard": hadamard, "quant-v2": quant_v2}
    for name in selected:
        module, function, digest = ROUTES[name]
        spec = importlib.util.find_spec(module)
        if spec is None or spec.origin is None or hashlib.sha256(Path(spec.origin).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Pinned GLM-5.2 hook source mismatch: {module}")
        HookRegistry.register(f"{module}.{function}", hooks[name], HookType.AROUND)
