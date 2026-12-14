# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Opt-in Grouped GEMM entry points for GLM-5.2 on MUSA."""

import torch

from .glm52_cache import _same_musa


_PROJECTIONS = {(4096, 6144): "gate", (6144, 2048): "down"}
_FP8 = torch.float8_e4m3fn


def _variant(lhs, rhs, out, schedule, masked):
    a, a_scale = lhs
    b, b_scale = rhs
    if not _same_musa(a, a_scale, b, b_scale, out, schedule) or b.ndim != 3:
        return None
    experts, n, k = b.shape
    projection = _PROJECTIONS.get((n, k))
    if experts != 32 or projection is None:
        return None
    if (
        a.ndim != (3 if masked else 2) or a.shape[-1] != k
        or a.dtype != _FP8 or b.dtype != _FP8 or out.dtype != torch.bfloat16
        or a_scale.dtype != torch.float32 or b_scale.dtype != torch.float32
        or schedule.dtype != torch.int32
        or a_scale.shape != (*a.shape[:-1], k // 128)
        or b_scale.shape != (experts, n // 128, k // 128)
        or out.shape != (*a.shape[:-1], n)
        or any(not t.is_contiguous() for t in (a, b, b_scale, out, schedule))
        or any(t.data_ptr() % 16 for t in (a, a_scale, b, b_scale, out, schedule))
    ):
        return None
    m, groups = a.shape[-2], k // 128
    if masked:
        stride = (m * groups, 1, m) if projection == "gate" else (m * groups, groups, 1)
        if a.shape[0] != experts or m != 1024 or schedule.shape != (experts,):
            return None
        if a_scale.stride() != stride:
            return None
        return f"masked_{projection}"
    if not m or m % 256 or m * n >= 1 << 31 or schedule.shape != (m,):
        return None
    if a_scale.stride() != (groups, 1):
        return None
    from sglang.srt.layers.deep_gemm_wrapper import DEEPGEMM_BLOCK_M

    if DEEPGEMM_BLOCK_M == 256:
        return f"prefill_{projection}"
    return None


def _try_flagos(lhs, rhs, out, schedule, masked):
    variant = _variant(lhs, rhs, out, schedule, masked)
    if variant is None:
        return False
    from flaggems_sglang import glm52_grouped_fp8_aot

    if torch.autograd._profiler_enabled():
        with torch.profiler.record_function(f"glm52_grouped_gemm::{variant}"):
            return glm52_grouped_fp8_aot(variant, lhs, rhs, out, schedule)
    return glm52_grouped_fp8_aot(variant, lhs, rhs, out, schedule)


def prefill_grouped_gemm(original, lhs, rhs, out, m_indices, recipe_a=None, recipe_b=None):
    if recipe_a is None and recipe_b is None and _try_flagos(lhs, rhs, out, m_indices, False):
        return None
    return original(lhs, rhs, out, m_indices, recipe_a=recipe_a, recipe_b=recipe_b)


def masked_grouped_gemm(
    original, lhs, rhs, out, masked_m, expected_m, overlap_args=None,
    max_block_n=256, recipe_a=None, recipe_b=None,
):
    if (
        overlap_args is None and max_block_n == 256 and recipe_a is None and recipe_b is None
        and _try_flagos(lhs, rhs, out, masked_m, True)
    ):
        return None
    return original(
        lhs, rhs, out, masked_m, expected_m, overlap_args=overlap_args,
        max_block_n=max_block_n, recipe_a=recipe_a, recipe_b=recipe_b,
    )
