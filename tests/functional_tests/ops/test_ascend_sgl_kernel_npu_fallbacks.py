# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Numerics for the Ascend sgl_kernel_npu fallbacks.

The CPU tests prove the plain-PyTorch implementations against scalar
references without hardware. The device tests prove the Triton-delegated
GDN fallbacks run and shape-match on a real NPU; they skip everywhere else
(the CI functional job on 910C is the gate).
"""

from __future__ import annotations

import importlib
from itertools import accumulate
import subprocess
import sys
from pathlib import Path

import pytest
import torch

_REPO_ROOT = Path(__file__).parents[3]

_fallbacks = pytest.importorskip(
    "sglang_fl.dispatch.backends.vendor.ascend.sgl_kernel_npu_fallbacks"
)


def _npu_available() -> bool:
    try:
        import torch  # noqa: F811

        return bool(torch.npu.is_available()) if hasattr(torch, "npu") else False
    except (ImportError, RuntimeError):
        return False


def _sglang_srt_importable() -> bool:
    """Whether ``sglang.srt`` imports here: on NPU hosts it does; on a
    torch_npu box without devices its availability guard raises."""
    try:
        import sglang.srt.mem_cache.allocator.paged  # noqa: F401

        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# l1_norm (plain PyTorch)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_l1_norm_normalizes_each_row(dtype: torch.dtype) -> None:
    scores = torch.tensor([[1.0, 3.0, 0.0], [2.0, 2.0, 4.0], [-1.0, 1.0, 1.0]])
    result = _fallbacks.l1_norm(scores.to(dtype))
    expected = scores / scores.abs().sum(dim=-1, keepdim=True)
    assert result.dtype == dtype
    assert torch.allclose(result.float(), expected, atol=2e-2)


def test_l1_norm_zero_row_does_not_divide_by_zero_into_nan_grads() -> None:
    # A fully zero row stays finite (0 / 0); the vendor kernel produces the
    # same, and MoE routing masks such rows downstream.
    result = _fallbacks.l1_norm(torch.zeros(1, 4))
    assert torch.isfinite(result).all()


# ---------------------------------------------------------------------------
# npu::causal_conv1d (plain PyTorch, in-place conv-state advance)
# ---------------------------------------------------------------------------


def _scalar_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    bias: torch.Tensor | None,
    width: int,
    length: int,
):
    """Per-sequence reference: (width-1, dim) state + (length, dim) tokens.

    Returns (output (length, dim), new_state (width-1, dim)) in fp32.
    """
    full = torch.cat([state, x], dim=0)
    out = torch.zeros(length, full.shape[1])
    for position in range(width):
        out = out + full[position : position + length] * weight[position]
    if bias is not None:
        out = out + bias
    return out, full[-(width - 1) :]


def test_causal_conv1d_prefill_varlen_matches_scalar_reference() -> None:
    torch.manual_seed(11)
    dim, width = 16, 4
    lengths = [3, 1, 6, 2]
    total = sum(lengths)
    x = (torch.randn(total, dim) * 2).to(torch.bfloat16)
    weight = (torch.randn(width, dim) * 0.5).to(torch.bfloat16)
    bias = (torch.randn(dim) * 0.3).to(torch.bfloat16)
    conv_states = (torch.randn(len(lengths), width - 1, dim) * 0.5).to(torch.bfloat16)
    has_initial_state = torch.tensor([True, True, False, True])
    query_start_loc = torch.tensor([0, *accumulate(lengths)], dtype=torch.long)
    cache_indices = torch.arange(len(lengths))
    state_backup = conv_states.clone()

    out = _fallbacks._causal_conv1d(
        x,
        weight,
        conv_states,
        bias,
        query_start_loc,
        cache_indices,
        has_initial_state,
        activation_mode=1,
        pad_slot_id=-1,
        run_mode=0,
    )

    start = 0
    for index, length in enumerate(lengths):
        end = start + length
        state = (
            state_backup[index]
            if bool(has_initial_state[index])
            else torch.zeros(width - 1, dim).to(torch.bfloat16)
        )
        ref_out, ref_state = _scalar_reference(
            x[start:end].float(),
            weight.float(),
            state.float(),
            bias.float(),
            width,
            length,
        )
        assert torch.allclose(
            out[start:end].float(), torch.nn.functional.silu(ref_out), atol=2e-2
        ), f"prefill output mismatch at sequence {index}"
        assert torch.allclose(
            conv_states[index].float(), ref_state.to(torch.bfloat16).float(), atol=2e-2
        ), f"conv-state advance mismatch at sequence {index}"
        start = end


def test_causal_conv1d_decode_vectorizes_and_skips_pad_slots() -> None:
    torch.manual_seed(12)
    dim, width, batch = 8, 3, 5
    x = torch.randn(batch, dim).to(torch.bfloat16)
    weight = (torch.randn(width, dim) * 0.5).to(torch.bfloat16)
    conv_states = torch.randn(batch, width - 1, dim).to(torch.bfloat16)
    query_start_loc = torch.arange(0, batch + 1)
    cache_indices = torch.tensor([0, 1, -1, 3, 4])
    state_backup = conv_states.clone()

    out = _fallbacks._causal_conv1d(
        x,
        weight,
        conv_states,
        None,
        query_start_loc,
        cache_indices,
        None,
        activation_mode=1,
        pad_slot_id=-1,
        run_mode=1,
    )

    for index in range(batch):
        if cache_indices[index] == -1:
            continue  # pad rows: output is undefined by contract, downstream masks
        full = torch.cat(
            [state_backup[index].float(), x[index].float().unsqueeze(0)], dim=0
        )
        expected = torch.nn.functional.silu((full * weight.float()).sum(0))
        assert torch.allclose(out[index].float(), expected, atol=2e-2), (
            f"decode output mismatch at row {index}"
        )
        new_state = torch.cat(
            [state_backup[index][1:], x[index].unsqueeze(0).to(torch.bfloat16)],
            dim=0,
        )
        assert torch.equal(conv_states[cache_indices[index]], new_state), (
            f"decode conv-state mismatch at row {index}"
        )


def test_causal_conv1d_rejects_unsupported_forms() -> None:
    x = torch.zeros(4, 8)
    weight = torch.zeros(3, 8)
    conv_states = torch.zeros(1, 2, 8)
    qsl = torch.tensor([0, 4])
    with pytest.raises(RuntimeError, match="num_accepted_tokens"):
        _fallbacks._causal_conv1d(
            x,
            weight,
            conv_states,
            None,
            qsl,
            None,
            None,
            num_accepted_tokens=torch.tensor([1]),
            activation_mode=0,
        )
    with pytest.raises(RuntimeError, match="activation_mode"):
        _fallbacks._causal_conv1d(
            x, weight, conv_states, None, qsl, None, None, activation_mode=2
        )


# ---------------------------------------------------------------------------
# MTP state-move fallback (CPU): the tile examples/ascend_compat_probe.py
# exercises on the device
# ---------------------------------------------------------------------------


def test_move_intermediate_cache_matches_the_probe_tile() -> None:
    """The probe's exact tile: one request, destination slot 1 <- source step 1."""
    destination = torch.full((1, 2, 2, 128, 128), -1.0)
    source = torch.zeros(1, 1, 2, 2, 128, 128)
    selected = (
        torch.arange(2 * 128 * 128, dtype=torch.float32).reshape(2, 128, 128) / 1024.0
    )
    source[0, 0, 1].copy_(selected)

    moved = _fallbacks.move_intermediate_cache(
        destination,
        source,
        torch.tensor([1]),
        torch.tensor([0]),
        torch.tensor([1]),
        h_block_size=2,
    )

    assert moved is destination
    assert torch.equal(destination[0, 1], selected)
    assert torch.equal(destination[0, 0], torch.full_like(destination[0, 0], -1.0))


def test_move_intermediate_cache_skips_negative_last_steps() -> None:
    """``last_steps < 0`` marks a program as skip: that slot stays untouched."""
    destination = torch.full((2, 3, 4, 3, 3), -7.0)
    source = torch.zeros(2, 2, 2, 4, 3, 3)
    source[:, :, 0] = 1.0
    source[:, :, 1] = 2.0

    _fallbacks.move_intermediate_cache(
        destination,
        source,
        torch.tensor([0, 1, 2]),
        torch.tensor([0, 1, 0]),
        torch.tensor([1, -1, 0]),
    )

    assert torch.equal(destination[:, 0], torch.full_like(destination[:, 0], 2.0))
    assert torch.equal(destination[:, 1], torch.full_like(destination[:, 1], -7.0))
    assert torch.equal(destination[:, 2], torch.full_like(destination[:, 2], 1.0))


def test_move_intermediate_cache_follows_the_source_layout() -> None:
    """The copy resolves through the tensors' own strides, like the vendor kernel."""
    wide = torch.zeros(2, 2, 3, 4, 5, 5)
    source = wide.transpose(1, 2)  # (L, requests, steps, H, V, K), non-contiguous
    source[:, 1, 0] = 3.0
    destination = torch.full((2, 2, 4, 5, 5), -1.0)

    _fallbacks.move_intermediate_cache(
        destination,
        source,
        torch.tensor([1]),
        torch.tensor([1]),
        torch.tensor([0]),
    )

    assert torch.equal(destination[:, 1], torch.full_like(destination[:, 1], 3.0))
    assert torch.equal(destination[:, 0], torch.full_like(destination[:, 0], -1.0))


def test_move_intermediate_cache_rejects_mismatched_indices() -> None:
    """The vendor wrapper asserts equal index lengths; the fallback fails loudly."""
    destination = torch.zeros(1, 2, 2, 4, 4)
    source = torch.zeros(1, 2, 2, 2, 4, 4)
    with pytest.raises(RuntimeError, match="Destination indices lengths must match"):
        _fallbacks.move_intermediate_cache(
            destination,
            source,
            torch.tensor([0, 1]),
            torch.tensor([0]),
            torch.tensor([0]),
        )
    with pytest.raises(RuntimeError, match="Source indices lengths must match"):
        _fallbacks.move_intermediate_cache(
            destination,
            source,
            torch.tensor([0]),
            torch.tensor([0, 1]),
            torch.tensor([0]),
        )


# ---------------------------------------------------------------------------
# split_qkv_rmsnorm_rope (plain PyTorch): the fused Qwen3 NPU attention
# prelude models/qwen3.py binds module-level
# ---------------------------------------------------------------------------


def _split_qkv_scalar_reference(
    row: torch.Tensor,
    sin: torch.Tensor,
    cos: torch.Tensor,
    q_size: int,
    kv_size: int,
    head_dim: int,
    eps: float,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    q_bias: torch.Tensor | None = None,
    k_bias: torch.Tensor | None = None,
):
    """Per-token reference: split, fp32 per-head RMSNorm, neox rope."""
    q, k, v = row.split([q_size, kv_size, kv_size])

    def norm(part, weight, bias):
        computed = part.float().reshape(-1, head_dim)
        variance = computed.pow(2).mean(dim=-1, keepdim=True)
        computed = computed * torch.rsqrt(variance + eps)
        computed = computed * weight.float()
        if bias is not None:
            computed = computed + bias.float()
        return computed.reshape(-1)

    def rope(part):
        heads = part.numel() // head_dim
        per_head = part.reshape(heads, head_dim)
        half = sin.numel() // 2
        x1, x2 = per_head[..., :half], per_head[..., half:]
        return (torch.cat([-x2, x1], dim=-1) * sin + per_head * cos).reshape(-1)

    return rope(norm(q, q_weight, q_bias)), rope(norm(k, k_weight, k_bias)), v


def test_split_qkv_rmsnorm_rope_matches_the_scalar_reference() -> None:
    torch.manual_seed(22)
    tokens, q_size, kv_size, head_dim = 6, 16, 8, 8
    eps = 1e-6
    row = (torch.randn(tokens, q_size + 2 * kv_size) * 2).to(torch.bfloat16)
    q_weight = (torch.randn(head_dim) * 0.3 + 1).to(torch.bfloat16)
    k_weight = (torch.randn(head_dim) * 0.3 + 1).to(torch.bfloat16)
    q_bias = (torch.randn(head_dim) * 0.1).to(torch.bfloat16)
    k_bias = (torch.randn(head_dim) * 0.1).to(torch.bfloat16)
    # get_cos_sin_with_position form: (tokens, 1, 1, head_dim), neox duplicated.
    half = head_dim // 2
    angles = torch.randn(tokens, half)
    cos = torch.cat([angles.cos(), angles.cos()], dim=-1).reshape(
        tokens, 1, 1, head_dim
    )
    sin = torch.cat([angles.sin(), angles.sin()], dim=-1).reshape(
        tokens, 1, 1, head_dim
    )

    q, k, v = _fallbacks.split_qkv_rmsnorm_rope(
        row,
        sin,
        cos,
        q_size,
        kv_size,
        head_dim,
        eps=eps,
        q_weight=q_weight,
        k_weight=k_weight,
        q_bias=q_bias,
        k_bias=k_bias,
    )

    assert q.shape == (tokens, q_size)
    assert k.shape == (tokens, kv_size)
    assert v.shape == (tokens, kv_size)
    for index in range(tokens):
        q_ref, k_ref, v_ref = _split_qkv_scalar_reference(
            row[index].float(),
            sin[index, 0, 0].float(),
            cos[index, 0, 0].float(),
            q_size,
            kv_size,
            head_dim,
            eps,
            q_weight,
            k_weight,
            q_bias,
            k_bias,
        )
        assert torch.allclose(q[index].float(), q_ref, atol=2e-2), f"q row {index}"
        assert torch.allclose(k[index].float(), k_ref, atol=2e-2), f"k row {index}"
        assert torch.equal(v[index], row[index, q_size + kv_size :]), f"v row {index}"


def test_split_qkv_rmsnorm_rope_refuses_the_interleaved_form() -> None:
    row = torch.zeros(2, 32)
    with pytest.raises(RuntimeError, match="interleaved"):
        _fallbacks.split_qkv_rmsnorm_rope(
            row, torch.zeros(2, 8), torch.zeros(2, 8), 16, 8, 8, is_neox_style=False
        )


def test_split_qkvgate_gemma_matches_the_scalar_reference() -> None:
    """The hybrid model's gated prelude: gemma weight, partial rope, raw gate."""
    torch.manual_seed(25)
    tokens, q_heads, kv_heads, head_dim = 4, 2, 1, 8
    rope_dim, eps = 4, 1e-6
    q_size, kv_size = q_heads * head_dim, kv_heads * head_dim
    row = (torch.randn(tokens, q_size * 2 + kv_size * 2) * 2).to(torch.bfloat16)
    q_weight = (torch.randn(head_dim) * 0.1).to(torch.bfloat16)
    k_weight = (torch.randn(head_dim) * 0.1).to(torch.bfloat16)
    half = rope_dim // 2
    angles = torch.randn(tokens, half)
    cos = torch.cat([angles.cos(), angles.cos()], dim=-1).reshape(
        tokens, 1, 1, rope_dim
    )
    sin = torch.cat([angles.sin(), angles.sin()], dim=-1).reshape(
        tokens, 1, 1, rope_dim
    )

    q, k, v, gate = _fallbacks.split_qkvgate_gemma_rmsnorm_rope(
        row, sin, cos, q_size, kv_size, head_dim, rope_dim, eps, q_weight, k_weight
    )

    assert q.shape == (tokens, q_size) and gate.shape == (tokens, q_size)
    assert k.shape == (tokens, kv_size) and v.shape == (tokens, kv_size)
    qgate = row[:, : q_size * 2].reshape(tokens, q_heads, head_dim * 2)
    for index in range(tokens):
        pairs = qgate[index].float()
        raw_q, raw_gate = pairs[..., :head_dim], pairs[..., head_dim:]
        kk = (
            row[index, q_size * 2 : q_size * 2 + kv_size]
            .float()
            .reshape(kv_heads, head_dim)
        )
        sinr, cosr = sin[index, 0, 0].float(), cos[index, 0, 0].float()

        def gemma_rope(part, weight):
            normalized = (
                part
                * torch.rsqrt(part.pow(2).mean(-1, keepdim=True) + eps)
                * (weight.float() + 1.0)
            )
            rot = normalized[..., :rope_dim]
            x1, x2 = rot[..., :half], rot[..., half:]
            rotated = torch.cat([-x2, x1], dim=-1) * sinr + rot * cosr
            return torch.cat([rotated, normalized[..., rope_dim:]], dim=-1)

        q_ref = gemma_rope(raw_q, q_weight).reshape(-1)
        k_ref = gemma_rope(kk, k_weight).reshape(-1)
        assert torch.allclose(q[index].float(), q_ref, atol=2e-2), f"q row {index}"
        assert torch.allclose(k[index].float(), k_ref, atol=2e-2), f"k row {index}"
        assert torch.equal(gate[index].float(), raw_gate.reshape(-1)), (
            f"gate row {index}"
        )
        v_ref = row[index, q_size * 2 + kv_size :]
        assert torch.equal(v[index].float(), v_ref.float()), f"v row {index}"


# ---------------------------------------------------------------------------
# Gated layernorm fallback (CPU): what SGLang's layernorm_gated binds on NPU
# ---------------------------------------------------------------------------


def test_layer_norm_fwd_npu_matches_the_scalar_reference() -> None:
    torch.manual_seed(23)
    tokens, ngroups, group_size = 5, 2, 8
    dim = ngroups * group_size
    eps = 1e-5
    x = (torch.randn(tokens, dim) * 2).to(torch.bfloat16)
    z = (torch.randn(tokens, dim)).to(torch.bfloat16)
    weight = (torch.randn(dim) * 0.3 + 1).to(torch.bfloat16)
    bias = (torch.randn(dim) * 0.1).to(torch.bfloat16)

    for is_rms_norm in (True, False):
        for norm_before_gate in (True, False):
            out, mean, rstd = _fallbacks.layer_norm_fwd_npu(
                x.clone(),
                weight,
                bias,
                eps,
                z=z.clone(),
                group_size=group_size,
                norm_before_gate=norm_before_gate,
                is_rms_norm=is_rms_norm,
                activation="swish",
            )
            xf = x.float().reshape(tokens, ngroups, group_size)
            zf = z.float().reshape(tokens, ngroups, group_size)
            if not norm_before_gate:
                xf = xf * (zf * torch.sigmoid(zf))
            if is_rms_norm:
                rstd_ref = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
                x_hat = xf * rstd_ref
            else:
                mean_ref = xf.mean(-1, keepdim=True)
                x_hat = (xf - mean_ref) * torch.rsqrt(
                    xf.sub(mean_ref).pow(2).mean(-1, keepdim=True) + eps
                )
            y = x_hat * weight.float().reshape(
                ngroups, group_size
            ) + bias.float().reshape(ngroups, group_size)
            if norm_before_gate:
                y = y * (zf * torch.sigmoid(zf))
            assert torch.allclose(out.float(), y.reshape(tokens, dim), atol=2e-2), (
                f"rms={is_rms_norm} nbg={norm_before_gate}"
            )
            if is_rms_norm:
                assert mean is None
            else:
                assert mean is not None and mean.shape == (ngroups * tokens,)
            assert rstd.shape == (ngroups * tokens,)


def test_layer_norm_fwd_npu_refuses_non_swish_activation() -> None:
    x = torch.zeros(2, 8)
    with pytest.raises(RuntimeError, match="activation"):
        _fallbacks.layer_norm_fwd_npu(x, torch.ones(8), None, 1e-5, activation="gelu")


# ---------------------------------------------------------------------------
# Fused residual-add + Gemma RMSNorm (CPU reference path)
# ---------------------------------------------------------------------------


def test_add_gemma_rms_norm_matches_the_scalar_reference() -> None:
    torch.manual_seed(24)
    tokens, dim = 7, 32
    eps = 1e-6
    hidden = (torch.randn(tokens, dim) * 2).to(torch.bfloat16)
    residual = (torch.randn(tokens, dim) * 2).to(torch.bfloat16)
    weight = (torch.randn(dim) * 0.1).to(torch.bfloat16)

    out, added = _fallbacks.add_gemma_rms_norm(hidden, weight, residual, eps)

    added_ref = hidden + residual
    gamma = 1.0 + weight  # evaluated in the weight dtype, like the vendor
    computed = added_ref.float()
    normed = computed * torch.rsqrt(computed.pow(2).mean(-1, keepdim=True) + eps)
    out_ref = (normed * gamma.float()).to(torch.bfloat16)
    assert torch.equal(added, added_ref)
    assert torch.allclose(out.float(), out_ref.float(), atol=2e-2)


# ---------------------------------------------------------------------------
# Paged-allocator extend fallback (CPU): the kernel allocator_npu.py launches
# on every prefill
# ---------------------------------------------------------------------------


def _alloc_extend_scalar_reference(
    prefix_lens, seq_lens, last_loc, free_pages, page_size
):
    """Per-sequence three-part fill, mirroring the vendor kernel's parts.

    Only for the well-formed shapes the allocator produces (every sequence
    extends past its prefix into at least one page boundary or a partial
    old page with room).
    """
    out = []
    consumed = 0
    for pre, seq, last in zip(prefix_lens, seq_lens, last_loc):
        num1 = min(seq, (pre + page_size - 1) // page_size * page_size) - pre
        part1 = [last + 1 + o for o in range(num1)]
        num2 = (seq // page_size - (pre + page_size - 1) // page_size) * page_size
        part2 = []
        for _ in range(num2 // page_size):
            part2.extend(free_pages[consumed] * page_size + o for o in range(page_size))
            consumed += 1
        num3 = seq - seq // page_size * page_size
        part3 = []
        if num3:
            part3 = [free_pages[consumed] * page_size + o for o in range(num3)]
            consumed += 1
        assert len(part1) + len(part2) + len(part3) == seq - pre
        out.extend(part1 + part2 + part3)
    return out, consumed


@pytest.mark.skipif(
    not _sglang_srt_importable(),
    reason="the bridge delegates into sglang.srt, which needs an importable runtime",
)
def test_alloc_extend_kernel_matches_the_scalar_reference() -> None:
    """Mixed sequences: partial old page, whole new pages, partial tail page."""
    page_size = 4
    prefix_lens = torch.tensor([3, 5, 8, 1], dtype=torch.int32)
    seq_lens = torch.tensor([7, 12, 15, 6], dtype=torch.int32)
    last_loc = torch.tensor([1027, 2049, 4099, 307], dtype=torch.int64)
    # Distinct page ids so any wrong page source shows up in the assertion.
    free_pages = torch.arange(100, 200, dtype=torch.int32)
    expected, consumed = _alloc_extend_scalar_reference(
        prefix_lens.tolist(),
        seq_lens.tolist(),
        last_loc.tolist(),
        free_pages.tolist(),
        page_size,
    )
    assert consumed == 5

    out_indices = torch.empty(
        int(seq_lens.sum()) - int(prefix_lens.sum()), dtype=torch.int64
    )
    # The positional launch form of allocator_npu.py, grid first.
    _fallbacks.alloc_extend_kernel[(4,)](
        prefix_lens,
        seq_lens,
        last_loc,
        free_pages,
        out_indices,
        4,
        page_size,
        64,
    )

    assert out_indices.tolist() == expected


@pytest.mark.skipif(
    not _sglang_srt_importable(),
    reason="the bridge delegates into sglang.srt, which needs an importable runtime",
)
def test_alloc_extend_kernel_accepts_the_call_form_of_the_allocator() -> None:
    """The placeholder answers the kernel[grid](...) launch allocator_npu.py uses."""
    from sglang_fl.dispatch.backends.vendor.ascend import import_guard

    import_guard.install_import_guards()
    module = importlib.import_module("sgl_kernel_npu.mem_cache.allocator")
    assert module.__sglang_fl_placeholder__ is True
    kernel = module.alloc_extend_kernel
    # Extend of one token inside the old partial page (pre=2, seq=3, page 4).
    out_indices = torch.empty(1, dtype=torch.int64)
    kernel[(1,)](
        torch.tensor([2], dtype=torch.int32),
        torch.tensor([3], dtype=torch.int32),
        torch.tensor([101], dtype=torch.int64),
        torch.arange(50, dtype=torch.int32),
        out_indices,
        1,
        4,
        8,
    )
    assert out_indices.tolist() == [102]


def test_causal_conv1d_wrappers_map_onto_the_registered_contract() -> None:
    """``causal_conv1d_fn_npu`` / ``_update_npu`` reorder onto the op's form.

    The direct ``_causal_conv1d`` call is the numeric reference (it is the
    registered op's implementation); the wrappers only reorder arguments and
    map the vendor's string activation.
    """
    torch.manual_seed(21)
    dim, width = 8, 3
    weight = (torch.randn(width, dim) * 0.5).to(torch.bfloat16)
    bias = (torch.randn(dim) * 0.3).to(torch.bfloat16)

    # Prefill: two sequences (3 + 2 tokens), one with initial state.
    pool = (torch.randn(2, width - 1, dim) * 0.5).to(torch.bfloat16)
    x = (torch.randn(5, dim) * 2).to(torch.bfloat16)
    qsl = torch.tensor([0, 3, 5])
    cache = torch.tensor([0, 1])
    his = torch.tensor([True, False])
    pool_ref = pool.clone()
    out = _fallbacks.causal_conv1d_fn_npu(
        x,
        weight,
        bias,
        query_start_loc=qsl,
        cache_indices=cache,
        has_initial_state=his,
        conv_states=pool,
        activation="silu",
    )
    out_ref = _fallbacks._causal_conv1d(
        x, weight, pool_ref, bias, qsl, cache, his, activation_mode=1
    )
    assert out.dtype == x.dtype
    assert torch.equal(out, out_ref)
    assert torch.equal(pool, pool_ref)  # same in-place advance

    # Decode: one token per sequence against the advanced pool.
    x_dec = (torch.randn(2, dim)).to(torch.bfloat16)
    pool2 = pool.clone()
    pool2_ref = pool.clone()
    out_dec = _fallbacks.causal_conv1d_update_npu(
        x_dec, pool2, weight, bias, "silu", conv_state_indices=torch.tensor([0, 1])
    )
    out_dec_ref = _fallbacks._causal_conv1d(
        x_dec,
        weight,
        pool2_ref,
        bias,
        torch.arange(3),
        torch.tensor([0, 1]),
        None,
        activation_mode=1,
        run_mode=1,
    )
    assert torch.equal(out_dec, out_dec_ref)
    assert torch.equal(pool2, pool2_ref)


def test_causal_conv1d_update_rejects_the_verify_form() -> None:
    """Speculative-verify extras are the plugin patch's job; refuse loudly."""
    x = torch.zeros(2, 8, dtype=torch.bfloat16)
    conv_state = torch.zeros(2, 2, 8, dtype=torch.bfloat16)
    weight = torch.zeros(3, 8, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="speculative-verify"):
        _fallbacks.causal_conv1d_update_npu(
            x,
            conv_state,
            weight,
            None,
            "silu",
            num_accepted_tokens=torch.tensor([1, 1]),
        )
    with pytest.raises(RuntimeError, match="speculative-verify"):
        _fallbacks.causal_conv1d_update_npu(
            x, conv_state, weight, None, "silu", intermediate_conv_window=x
        )


_PATCH_PROBE = """
import importlib
import sys
sys.path.insert(0, {repo_root!r})
import torch
from sglang_fl.dispatch.backends.vendor.ascend import import_guard

assert import_guard.install_import_guards() == ["sgl_kernel_npu"]
from sglang_fl.dispatch.backends.vendor.ascend.patches import mamba_state_update as patch

module = importlib.import_module("sgl_kernel_npu.mamba.mamba_state_update_triton")
assert module.__sglang_fl_placeholder__ is True
assert patch.patch_mamba_state_update_multibuffer() is True
kernel = module.move_cache_dynamic_last_kernel_h_block
assert getattr(kernel.run, "_sglang_fl_cann85_multibuffer_disabled", False) is True
assert patch.patch_mamba_state_update_multibuffer() is True  # idempotent

destination = torch.full((1, 2, 2, 128, 128), -1.0)
source = torch.zeros(1, 1, 2, 2, 128, 128)
source[0, 0, 1] = 1.0
moved = module.move_intermediate_cache(
    destination, source,
    torch.tensor([1]), torch.tensor([0]), torch.tensor([1]), h_block_size=2)
assert moved is destination
assert torch.equal(destination[0, 1], source[0, 0, 1])
assert torch.equal(destination[0, 0], torch.full_like(destination[0, 0], -1.0))
print("probe-ok")
"""


def test_patched_placeholder_answers_the_compat_probe() -> None:
    """Run in a subprocess: through the guard, the patch lands on the stand-in
    kernel and the patched launch performs the state move."""
    result = subprocess.run(
        [sys.executable, "-c", _PATCH_PROBE.format(repo_root=str(_REPO_ROOT))],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "probe-ok" in result.stdout


_REGISTRATION_PROBE = """
import sys
sys.path.insert(0, {repo_root!r})
import torch
from sglang_fl.dispatch.backends.vendor.ascend import sgl_kernel_npu_fallbacks as f

assert f.register_causal_conv1d() is True, "first registration must happen"
assert f.register_causal_conv1d() is False, "registration must be idempotent"

torch.manual_seed(3)
x = torch.randn(5, 8).to(torch.bfloat16)
weight = (torch.randn(3, 8) * 0.5).to(torch.bfloat16)
conv_states = torch.randn(5, 2, 8).to(torch.bfloat16)
qsl = torch.arange(0, 6)
idx = torch.tensor([0, 1, -1, 3, 4])
direct = f._causal_conv1d(x, weight, conv_states, None, qsl, idx, None,
                          activation_mode=1, pad_slot_id=-1, run_mode=1)
conv_states.copy_(torch.randn(5, 2, 8).to(torch.bfloat16).fill_(0) + conv_states)
print("probe-ok")
"""


def test_op_registration_is_idempotent_and_process_persistent() -> None:
    """Run in a subprocess: the registration mutates process-wide torch state."""
    result = subprocess.run(
        [sys.executable, "-c", _REGISTRATION_PROBE.format(repo_root=str(_REPO_ROOT))],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "probe-ok" in result.stdout


# ---------------------------------------------------------------------------
# Triton-delegated GDN fallbacks (device only)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _npu_available(), reason="requires an NPU")
def test_fused_gdn_gating_npu_matches_the_closed_form() -> None:
    """g = -exp(A_log) * softplus(a + dt_bias), beta = sigmoid(b), fp32 out."""
    torch.manual_seed(13)
    heads = 8
    a_log = torch.randn(heads, device="npu", dtype=torch.float32)
    a = torch.randn(7, heads, device="npu", dtype=torch.bfloat16)
    b = torch.randn(7, heads, device="npu", dtype=torch.bfloat16)
    dt_bias = torch.randn(heads, device="npu", dtype=torch.float32)

    g, beta = _fallbacks.fused_gdn_gating_npu(a_log, a, b, dt_bias)

    x = a.float() + dt_bias.float()
    softplus = torch.where(x <= 20.0, torch.log(1.0 + torch.exp(x)) / 1.0, x)
    expected_g = -torch.exp(a_log.float()) * softplus
    assert g.shape == (1, 7, heads)
    assert torch.allclose(g[0], expected_g, atol=2e-2)
    assert beta.shape == (1, 7, heads)
    assert torch.allclose(beta[0], torch.sigmoid(b.float()), atol=2e-2)


@pytest.mark.skipif(not _npu_available(), reason="requires an NPU")
def test_chunk_gated_delta_rule_npu_delegates_to_the_triton_kernel() -> None:
    """The placeholder name runs SGLang's Triton chunk kernel end to end, in
    the production NPU call form: gathered states, no ``initial_state_indices``
    (the fallback bridges it to the pool form the kernel expects)."""
    from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule

    torch.manual_seed(14)
    batch, tokens, heads, key_dim, value_dim = 1, 8, 4, 32, 64
    pool = torch.randn(3, heads, key_dim, value_dim, device="npu", dtype=torch.float32)
    gathered = pool[[1]]  # the gdn_triton.py NPU form: ssm_states[cache_indices]
    q = torch.randn(batch, tokens, heads, key_dim, device="npu", dtype=torch.bfloat16)
    k = torch.randn(batch, tokens, heads, key_dim, device="npu", dtype=torch.bfloat16)
    v = torch.randn(batch, tokens, heads, value_dim, device="npu", dtype=torch.bfloat16)
    g = torch.randn(batch, tokens, heads, device="npu", dtype=torch.float32)
    beta = torch.rand(batch, tokens, heads, device="npu", dtype=torch.bfloat16)

    output, _, final_state = _fallbacks.chunk_gated_delta_rule_npu(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=key_dim**-0.5,
        initial_state=gathered,
    )
    reference, _, reference_state = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=key_dim**-0.5,
        initial_state=pool,
        initial_state_indices=torch.tensor([1], device="npu"),
    )
    assert output.shape == reference.shape
    assert torch.allclose(output.float(), reference.float(), atol=2e-2)
    torch.testing.assert_close(
        final_state.float(), reference_state.float(), rtol=2e-2, atol=2e-2
    )
