# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Operators SGLang imports from ``sgl_kernel_npu`` on the operations Runtime.

The operations Runtime (``flagos-runtime-ascend-cann9.2.1-910c``) ships no
``sgl_kernel_npu`` wheel; SGLang 0.5.18 imports it module-level while loading
the NPU attention backends and the MoE top-k. The import guard
(``vendor/ascend/import_guard.py``) lets those imports succeed with a
placeholder; the names below would still fail loudly when called, so this
table maps placeholder module paths to real implementations taken from what
the platform already ships:

* plain PyTorch for the small math kernels, and
* the Triton kernels SGLang itself ships under ``sglang.kernels.ops`` -- the
  same code its non-vendor NPU paths run, so the GDN state layout stays the
  Triton kernel's K,V layout everywhere.

The first batch covers the call sites the CI model matrix reaches
(``tests/platforms/ascend.yaml``: qwen3 dense and qwen3_6 GDN+MoE, eager):

* ``norm.l1_norm.l1_norm`` -- MoE top-k renormalization
  (``hardware_backend/npu/moe/topk.py``);
* ``fla.fused_gdn_gating.fused_gdn_gating_npu`` -- GDN gating
  (``ascend_gdn_backend.py``, ``linear/gdn_backend.py``);
* ``fla.chunk.chunk_gated_delta_rule_npu`` -- GDN chunked prefill, also the
  name ``gdn_triton.py`` binds for its NPU chunk kernel;
* ``fla.fused_sigmoid_gating_recurrent.fused_sigmoid_gating_delta_rule_update_npu``
  -- GDN fused decode, bound the same way by ``gdn_triton.py``;
* ``mamba.mamba_state_update_triton.move_intermediate_cache`` -- the MTP
  state move the real-NPU probe ``examples/ascend_compat_probe.py``
  exercises; the PyTorch kernel stand-in keeps the plugin's CANN 8.5
  multibuffer patch (``patches/mamba_state_update.py``) applicable;
* ``torch.ops.npu.causal_conv1d`` -- the depthwise causal convolution the GDN
  backend launches on every step (registered by the vendor wheel's native
  extension; re-registered here as a torch library op backed by plain PyTorch
  when no wheel registered it);
* ``mem_cache.allocator.alloc_extend_kernel`` -- the paged allocator kernel
  every prefill launches; delegated to SGLang's own ``alloc_extend_naive``,
  the exact assignment the caller's >200-page branch already uses;
* ``mamba.causal_conv1d.causal_conv1d_fn_npu`` / ``causal_conv1d_update_npu``
  -- the varlen prefill conv and the single-token decode advance that
  ``linear/gdn_backend.py`` binds on NPU; both forward to the registered
  ``npu::causal_conv1d`` op (the vendor's string ``activation`` maps onto its
  ``activation_mode``), and the speculative-verify extras stay loud;
* ``norm.split_qkv_rmsnorm_rope.split_qkv_rmsnorm_rope`` -- the fused Qwen3
  attention prelude (split + per-head RMSNorm + neox RoPE) that
  ``models/qwen3.py`` binds module-level without a fallback, plus its gated
  Gemma hybrid variant (``split_qkvgate_gemma_rmsnorm_rope``) that
  ``models/qwen3_5.py`` binds for the full-attention layers;
* ``norm.add_rmsnorm_bias.add_gemma_rms_norm`` -- the fused residual add +
  Gemma RMSNorm behind the plugin's ``gemma_rms_norm`` dispatch op
  (qwen3_6); delegates to the same ``torch_npu.npu_add_rms_norm``.

Deliberately NOT implemented (the placeholder fails loudly if reached, the
same policy as Hygon's table): the speculative paths the Ascend CI matrix
does not exercise -- ``fused_gdn_gating_kernel_without_sigmoid``,
``causal_conv1d_verify``, ``move_intermediate_cache_kda``,
``conv_state_rollback``, the ``kda_*`` family and ``solve_tril`` -- and the
optional fast paths SGLang selects through
``try/except ImportError`` (``fused_rope_qk_mqa``), which the guard keeps
absent so SGLang's generic path takes over.

A really installed ``sgl_kernel_npu`` always wins: the import guard stays out
of its way, the torch op registration is skipped, and this table is never
consulted.
"""

from __future__ import annotations

from typing import Optional

import torch


def l1_norm(input: torch.Tensor) -> torch.Tensor:
    """Normalize rows by their L1 norm, like ``sgl_kernel_npu.norm.l1_norm``.

    Reached from ``hardware_backend/npu/moe/topk.py`` for ``renormalize``
    routing, where rows are non-negative scores; the fp32 intermediate keeps
    the division exact for bf16/fp16 inputs. A fully zero row has no direction
    to normalize: the denominator swap keeps it finite (zeros, the 0/0 the
    vendor kernel emits), and MoE routing masks such rows downstream.
    """
    computed = input.float()
    denominator = computed.abs().sum(dim=-1, keepdim=True)
    safe = torch.where(denominator > 0, denominator, torch.ones_like(denominator))
    return (computed / safe).to(input.dtype)


def fused_gdn_gating_npu(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    beta: float = 1.0,
    threshold: float = 20.0,
):
    """GDN gating: ``g = -exp(A_log) * softplus(a + dt_bias)``, ``beta = sigmoid(b)``.

    Same contract as SGLang's Triton ``fused_gdn_gating`` (the vendor kernel's
    NPU name): fp32 compute, outputs shaped ``(1, tokens, heads)``. Delegates
    to SGLang's own kernel so decode (``a`` is ``(batch, heads)``) and extend
    (``a`` is ``(tokens, heads)``) both work.
    """
    from sglang.kernels.ops.attention.fla.fused_gdn_gating import fused_gdn_gating

    return fused_gdn_gating(A_log, a, b, dt_bias, beta=beta, threshold=threshold)


def chunk_gated_delta_rule_npu(*args, **kwargs):
    """GDN chunked prefill; the name ``gdn_triton.py`` binds on NPU.

    Same signature and return contract as SGLang's Triton
    ``chunk_gated_delta_rule``. Delegates to the module's
    ``ChunkGatedDeltaRuleFunction`` directly: ``fla_patch`` replaces the
    public ``chunk_gated_delta_rule`` attributes with the dispatch bridge,
    so importing that name here would route back into the dispatcher that
    called this fallback. ``output_final_state`` is the retired vendor flag
    the base ``impl/fla.py`` still passes -- the 0.5.18 kernel always
    computes the final state and returns it third, so it is accepted and
    dropped. One more bridge: the NPU call form (``gdn_triton.py``) gathers
    the per-request states (``ssm_states[cache_indices]``) and passes no
    ``initial_state_indices``, while the Triton kernel loads its slot ids
    unconditionally (``tl.load(initial_state_indices + i_n)``), so numbering
    the gathered tensor makes slot ``i`` read request ``i``'s state.
    """
    kwargs.pop("output_final_state", None)
    if args:
        q, k, v, g, beta = args[:5]
        scale = args[5] if len(args) > 5 else None
        initial_state = args[6] if len(args) > 6 else None
        initial_state_indices = args[7] if len(args) > 7 else None
        cu_seqlens = args[8] if len(args) > 8 else None
        head_first = args[9] if len(args) > 9 else False
        use_qk_l2norm_in_kernel = args[10] if len(args) > 10 else False
    else:
        q = kwargs["q"]
        k = kwargs["k"]
        v = kwargs["v"]
        g = kwargs["g"]
        beta = kwargs["beta"]
        scale = kwargs.get("scale")
        initial_state = kwargs.get("initial_state")
        initial_state_indices = kwargs.get("initial_state_indices")
        cu_seqlens = kwargs.get("cu_seqlens")
        head_first = kwargs.get("head_first", False)
        use_qk_l2norm_in_kernel = kwargs.get("use_qk_l2norm_in_kernel", False)
    if initial_state is not None and initial_state_indices is None:
        initial_state_indices = torch.arange(
            initial_state.shape[0], device=initial_state.device
        )
    if scale is None:
        scale = k.shape[-1] ** -0.5

    from sglang.kernels.ops.attention.fla.chunk import ChunkGatedDeltaRuleFunction

    o, h = ChunkGatedDeltaRuleFunction.apply(
        q,
        k,
        v,
        g,
        beta,
        scale,
        initial_state,
        initial_state_indices,
        cu_seqlens,
        use_qk_l2norm_in_kernel,
    )
    if head_first:
        o = o.transpose(1, 2)
    return o, None, h


def fused_sigmoid_gating_delta_rule_update_npu(*args, **kwargs):
    """GDN fused decode update; bound by ``gdn_triton.py`` on NPU.

    Same signature and return contract as SGLang's Triton
    ``fused_sigmoid_gating_delta_rule_update``.
    """
    from sglang.kernels.ops.attention.fla.fused_sigmoid_gating_recurrent import (
        fused_sigmoid_gating_delta_rule_update,
    )

    return fused_sigmoid_gating_delta_rule_update(*args, **kwargs)


def _next_power_of_2(value: int) -> int:
    raised = 1
    while raised < value:
        raised *= 2
    return raised


class _MoveCacheDynamicLastKernel:
    """PyTorch stand-in for the Triton kernel ``move_cache_dynamic_last_kernel_h_block``.

    The vendor object is a ``triton.jit`` kernel launched as
    ``kernel[grid](**kwargs)``; the plugin's CANN 8.5 patch
    (``patches/mamba_state_update.py``) wraps its ``.run`` to force
    ``multibuffer=False`` for the MTP tile that overflows the 910C unified
    buffer. This stand-in keeps that launch surface -- ``__getitem__`` routes
    through ``run``, so the patch keeps applying -- and computes the same
    assignment in plain PyTorch. ``run`` accepts and ignores the vendor
    kernel's scheduling kwargs (strides, block sizes, ``multibuffer``): the
    vendor wrapper derives the strides from these same tensors, and the
    advanced indexing below follows the tensors' own layout, so the selected
    elements are identical.
    """

    def run(
        self,
        *,
        grid=None,
        dst_cache_ptr: torch.Tensor,
        src_cache_ptr: torch.Tensor,
        dst_indices_ptr: torch.Tensor,
        src_indices_ptr: torch.Tensor,
        last_steps_ptr: torch.Tensor,
        **_scheduling: int,
    ) -> None:
        # A negative last step is the skip marker: the kernel returns from
        # that program without touching the destination slot.
        valid = last_steps_ptr >= 0
        if bool(valid.any()):
            # Per valid i: dst[:, dst_indices[i]] = src[:, src_indices[i], last_steps[i]].
            # Duplicate destination indices keep the vendor kernel's own
            # last-writer-wins race; the CI call sites use unique indices.
            dst_cache_ptr[:, dst_indices_ptr[valid].to(torch.int64)] = src_cache_ptr[
                :,
                src_indices_ptr[valid].to(torch.int64),
                last_steps_ptr[valid].to(torch.int64),
            ]

    def __getitem__(self, grid):
        return lambda **kwargs: self.run(grid=grid, **kwargs)


move_cache_dynamic_last_kernel_h_block = _MoveCacheDynamicLastKernel()


def move_intermediate_cache(
    ssm_states: torch.Tensor,
    intermediate_state_cache: torch.Tensor,
    dst_indices_tensor: torch.Tensor,
    src_indices_tensor: torch.Tensor,
    last_steps_tensor: torch.Tensor,
    h_block_size: int = 2,
) -> torch.Tensor:
    """Move speculative intermediate states into the SSM state pool.

    Same contract as ``sgl_kernel_npu.mamba.mamba_state_update_triton``:
    ``ssm_states`` is ``(L, pool_size, H, V, K)`` and is updated in place,
    ``intermediate_state_cache`` is ``(L, requests, steps, H, V, K)``, and for
    every index ``i`` with ``last_steps[i] >= 0`` the copy is
    ``ssm_states[:, dst_indices[i]] =
    intermediate_state_cache[:, src_indices[i], last_steps[i]]``.
    ``h_block_size`` is the vendor kernel's tiling knob; the assignment it
    schedules does not depend on it. Returns ``ssm_states``.
    """
    if len(dst_indices_tensor) != len(last_steps_tensor):
        raise RuntimeError("Destination indices lengths must match")
    if len(src_indices_tensor) != len(last_steps_tensor):
        raise RuntimeError("Source indices lengths must match")

    _, _, _, _, dim_v, dim_k = intermediate_state_cache.shape
    move_cache_dynamic_last_kernel_h_block[(len(dst_indices_tensor),)](
        dst_cache_ptr=ssm_states,
        src_cache_ptr=intermediate_state_cache,
        dst_indices_ptr=dst_indices_tensor,
        src_indices_ptr=src_indices_tensor,
        last_steps_ptr=last_steps_tensor,
        H_BLOCK_SIZE=h_block_size,
        BLOCK_V=_next_power_of_2(dim_v),
        BLOCK_K=_next_power_of_2(dim_k),
    )
    return ssm_states


def _maybe_silu(output: torch.Tensor, activation_mode: int) -> torch.Tensor:
    if activation_mode == 1:
        return torch.nn.functional.silu(output)
    if activation_mode != 0:
        raise RuntimeError(
            f"npu::causal_conv1d fallback: unknown activation_mode {activation_mode}"
        )
    return output


def _causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_states: Optional[torch.Tensor],
    bias: Optional[torch.Tensor] = None,
    query_start_loc: Optional[torch.Tensor] = None,
    cache_indices: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None,
    num_accepted_tokens: Optional[torch.Tensor] = None,
    activation_mode: int = 0,
    pad_slot_id: int = -1,
    run_mode: int = 0,
) -> torch.Tensor:
    """Depthwise causal conv1d with in-place conv-state advance, in plain PyTorch.

    Layouts follow the SGLang NPU call sites (``ascend_gdn_backend.py``):
    ``x`` is ``(total_tokens, dim)`` varlen-packed, ``weight`` is
    ``(width, dim)`` (the caller passes ``conv_weights.transpose(0, 1)``),
    ``conv_states`` is ``(num_slots, width - 1, dim)`` -- per slot the
    previous ``width - 1`` input positions, oldest first -- and is advanced
    in place (the caller re-slices its pool around this op, so the mutation
    must land on the passed tensor). ``query_start_loc``/``cache_indices``
    address the varlen batch. Rows whose ``cache_indices`` equals
    ``pad_slot_id`` are passed through without touching the state pool.
    ``activation_mode == 1`` appends SiLU, and accumulation is fp32 like the
    Triton reference kernels.

    ``run_mode`` only selects the vendor's decode/prefill fast paths; the math
    is the same per-sequence convolution, so one implementation serves both.
    """
    if num_accepted_tokens is not None:
        raise RuntimeError(
            "npu::causal_conv1d fallback has no num_accepted_tokens form"
        )
    if x.dim() != 2:
        raise RuntimeError(
            f"npu::causal_conv1d fallback expects a 2-D x, found {tuple(x.shape)}"
        )
    total_tokens, dim = x.shape
    width = weight.shape[0]
    if weight.shape[1] != dim:
        raise RuntimeError(
            f"npu::causal_conv1d fallback weight must be (width, dim)=({width}, {dim}), "
            f"found {tuple(weight.shape)}"
        )

    device = x.device
    if query_start_loc is None:
        query_start_loc = torch.tensor((0, total_tokens), device=device)
    batch = int(query_start_loc.numel()) - 1
    if cache_indices is None:
        cache_indices = torch.arange(batch, device=device)

    compute_f = torch.empty(total_tokens, dim, device=device, dtype=torch.float32)
    weight_f = weight.float()
    bias_f = bias.float() if bias is not None else None
    lengths = (query_start_loc[1:] - query_start_loc[:-1]).tolist()

    single_token = all(length == 1 for length in lengths)
    if single_token:
        # Decode: every sequence consumes one token, so the whole batch
        # advances in one vectorized step. The existing pool state is always
        # the initial state, like the vendor update kernel.
        if conv_states is None:
            tokens_all = torch.cat(
                [
                    torch.zeros(batch, width - 1, dim, device=device),
                    x.float().unsqueeze(1),
                ],
                dim=1,
            )
        else:
            tokens_all = torch.cat(
                [conv_states[cache_indices].float(), x.float().unsqueeze(1)], dim=1
            )
            valid = cache_indices != pad_slot_id
            if bool(valid.any()):
                # The advanced window is the LAST width - 1 positions: the
                # state's tail then the fresh token.
                conv_states[cache_indices[valid]] = tokens_all[:, -(width - 1) :][
                    valid
                ].to(conv_states.dtype)
        computed = (tokens_all * weight_f.unsqueeze(0)).sum(dim=1)
        if bias_f is not None:
            computed = computed + bias_f
        compute_f.copy_(computed)
    else:
        start = 0
        for index, length in enumerate(lengths):
            end = start + length
            slot_value = int(cache_indices[index])
            if slot_value == pad_slot_id:
                compute_f[start:end] = x[start:end].float()
                start = end
                continue
            state = conv_states[slot_value]
            if has_initial_state is not None and not bool(has_initial_state[index]):
                state = torch.zeros_like(state)
            # tokens_in is (width - 1 + length, dim): the slot's previous
            # window positions followed by this sequence's tokens, along the
            # token axis.
            tokens_in = torch.cat([state.float(), x[start:end].float()], dim=0)
            result = torch.zeros(length, dim, device=device)
            for position in range(width):
                result = (
                    result
                    + tokens_in[position : position + length] * weight_f[position]
                )
            if bias_f is not None:
                result = result + bias_f
            compute_f[start:end] = result
            keep = tokens_in.shape[0] - (width - 1)
            conv_states[slot_value] = tokens_in[keep:].to(conv_states.dtype)
            start = end

    return _maybe_silu(compute_f.to(x.dtype), activation_mode)


_CAUSAL_CONV1D_SCHEMA = (
    "npu::causal_conv1d(Tensor x, Tensor weight, Tensor(a!) conv_states, "
    "Tensor? bias=None, Tensor? query_start_loc=None, Tensor? cache_indices=None, "
    "Tensor? has_initial_state=None, Tensor? num_accepted_tokens=None, "
    "int activation_mode=0, int pad_slot_id=-1, int run_mode=0) -> Tensor"
)


def register_causal_conv1d() -> bool:
    """Register ``npu::causal_conv1d`` when no wheel registered it.

    The GDN backend launches ``torch.ops.npu.causal_conv1d`` directly, which
    only exists once the vendor wheel's native extension registers it. This
    defines the same schema (the CANN 9.2.x ABI, with ``conv_states`` marked
    mutated) backed by the plain-PyTorch implementation above. Returns
    whether the registration happened; an existing registration always wins.
    """
    global _CAUSAL_CONV1D_LIBRARY
    try:
        # Resolving through the lazy namespace raises AttributeError while
        # the op is unregistered (and caches the module once it exists).
        torch.ops.npu.causal_conv1d
        return False
    except AttributeError:
        pass
    # The library object owns the registration: it must outlive the process,
    # so it is held at module level (a collected Library also unregisters,
    # which is also where torch's GC-time cache warnings come from).
    _CAUSAL_CONV1D_LIBRARY = torch.library.Library("npu", "FRAGMENT")
    # Library.define takes the op name WITHOUT the namespace prefix (unlike
    # torch.library.define, which takes the full qualified schema).
    _CAUSAL_CONV1D_LIBRARY.define(_CAUSAL_CONV1D_SCHEMA.replace("npu::", "", 1))
    _CAUSAL_CONV1D_LIBRARY.impl(
        "causal_conv1d", _causal_conv1d, "CompositeExplicitAutograd"
    )
    return True


_CAUSAL_CONV1D_LIBRARY: Optional[torch.library.Library] = None


def layer_norm_fwd_npu(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    eps: float,
    z: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    group_size: Optional[int] = None,
    norm_before_gate: bool = True,
    is_rms_norm: bool = False,
    activation: Optional[str] = None,
):
    """Gated group/RMS/LayerNorm forward, in plain PyTorch.

    Same contract as ``sgl_kernel_npu.fla.layernorm_gated.layer_norm_fwd_npu``
    -- the gated norm SGLang's own ``layernorm_gated`` binds for NPU
    (module-level, unguarded). Math mirrors the vendor kernel exactly, all
    in fp32: an optional swish gate applied to ``z`` before the statistics
    (``norm_before_gate=False``) or to the normalized output afterwards;
    per-group mean/variance (mean only kept for the LayerNorm form);
    ``y = x_hat * weight + bias``. Returns ``(y, mean, rstd)`` with
    ``mean`` ``None`` for the RMS form, matching the vendor kernel's
    buffers. Any activation other than swish is refused loudly.
    """
    if activation not in (None, "swish"):
        raise RuntimeError(
            f"layer_norm_fwd_npu fallback has no {activation!r} activation"
        )
    M, N = x.shape
    if group_size is None:
        group_size = N
    ngroups = N // group_size
    xf = x.reshape(M, ngroups, group_size).float()
    zf = None
    if z is not None:
        zf = z.reshape(M, ngroups, group_size).float()
        if not norm_before_gate:
            xf = xf * (zf * torch.sigmoid(zf))
    if is_rms_norm:
        variance = xf.pow(2).mean(dim=-1, keepdim=True)
        rstd = torch.rsqrt(variance + eps)
        x_hat = xf * rstd
        mean = None
    else:
        mean_g = xf.mean(dim=-1, keepdim=True)
        centered = xf - mean_g
        variance = centered.pow(2).mean(dim=-1, keepdim=True)
        rstd = torch.rsqrt(variance + eps)
        x_hat = centered * rstd
        mean = mean_g
    y = x_hat * weight.reshape(ngroups, group_size).float()
    if bias is not None:
        y = y + bias.reshape(ngroups, group_size).float()
    if zf is not None and norm_before_gate:
        y = y * (zf * torch.sigmoid(zf))
    y = y.reshape(M, N).to(x.dtype)
    if out is not None:
        out.copy_(y)
        y = out
    rstd_flat = rstd.reshape(ngroups * M)
    mean_flat = mean.reshape(ngroups * M) if mean is not None else None
    return y, mean_flat, rstd_flat


def add_gemma_rms_norm(hidden_state, weight, residual, variance_epsilon):
    """Fused residual add + Gemma RMSNorm.

    Same contract as ``sgl_kernel_npu.norm.add_rmsnorm_bias.add_gemma_rms_norm``
    -- what SGLang's ``RMSNorm.forward_npu`` calls for the Gemma-style norm
    (qwen3_6). Delegates to the same ``torch_npu.npu_add_rms_norm`` the
    vendor wheel launches (``1.0 + weight`` evaluated in the weight's own
    dtype, the documented vllm-ascend trade-off); a pure-PyTorch fp32 path
    keeps CPU verification possible where torch_npu is absent.
    """
    gamma = 1.0 + weight
    try:
        import torch_npu

        use_npu_op = hidden_state.is_npu
    except ImportError:
        use_npu_op = False
    if use_npu_op:
        norm_output, _, add_output = torch_npu.npu_add_rms_norm(
            hidden_state, residual, gamma, variance_epsilon
        )
        return norm_output, add_output
    computed = (hidden_state + residual).float()
    variance = computed.pow(2).mean(dim=-1, keepdim=True)
    normed = computed * torch.rsqrt(variance + variance_epsilon) * gamma.float()
    return normed.to(hidden_state.dtype), hidden_state + residual


def _rmsnorm_fp32(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    eps: float,
) -> torch.Tensor:
    computed = x.float()
    variance = computed.pow(2).mean(dim=-1, keepdim=True)
    computed = computed * torch.rsqrt(variance + eps)
    if weight is not None:
        computed = computed * weight.float()
    if bias is not None:
        computed = computed + bias.float()
    return computed


def split_qkv_rmsnorm_rope(
    input: torch.Tensor,
    sin: torch.Tensor,
    cos: torch.Tensor,
    q_hidden_size: int,
    kv_hidden_size: int,
    head_dim: int,
    eps=None,
    q_weight=None,
    k_weight=None,
    q_bias=None,
    k_bias=None,
    is_neox_style: bool = True,
):
    """Fuse the QKV split, per-head RMSNorm and neox RoPE, in plain PyTorch.

    Same contract as ``sgl_kernel_npu.norm.split_qkv_rmsnorm_rope`` -- the
    fused Qwen3 NPU attention prelude (``models/qwen3.py`` binds it
    module-level, unguarded, so the fallback is the only answer): split the
    projected rows into q/k/v, RMSNorm q and k per head in fp32, apply the
    neox rotation to the first ``sin.shape[-1]`` positions of every head
    with the per-token full-width ``sin``/``cos`` (built by
    ``get_cos_sin_with_position`` as ``(tokens, 1, 1, head_dim)``; the
    vendor kernel reads them flat), and pass v through untouched. The
    interleaved (non-neox) vendor variant stays unsupported.
    """
    if not is_neox_style:
        raise RuntimeError("split_qkv_rmsnorm_rope fallback has no interleaved form")
    tokens = input.shape[0]
    rope_dim = sin.shape[-1]
    half = rope_dim // 2
    q, k, v = input.split([q_hidden_size, kv_hidden_size, kv_hidden_size], dim=-1)

    def norm_rope(part: torch.Tensor, weight, bias) -> torch.Tensor:
        heads = part.shape[-1] // head_dim
        per_head = part.reshape(tokens, heads, head_dim)
        if eps is not None:
            # Per-head fp32 RMSNorm: variance over head_dim, weight/bias per channel.
            normalized = _rmsnorm_fp32(per_head, weight, bias, eps)
        else:
            normalized = per_head.float()
        rotating = normalized[..., :rope_dim]
        x1 = rotating[..., :half]
        x2 = rotating[..., half:rope_dim]
        rotated = (
            torch.cat([-x2, x1], dim=-1) * sin.reshape(tokens, 1, rope_dim).float()
            + rotating * cos.reshape(tokens, 1, rope_dim).float()
        )
        if rope_dim == head_dim:
            roped = rotated
        else:
            roped = torch.cat([rotated, normalized[..., rope_dim:]], dim=-1)
        return roped.reshape(tokens, part.shape[-1]).to(input.dtype)

    return (
        norm_rope(q, q_weight, q_bias),
        norm_rope(k, k_weight, k_bias),
        v,
    )


def split_qkvgate_gemma_rmsnorm_rope(
    input: torch.Tensor,
    sin: torch.Tensor,
    cos: torch.Tensor,
    q_hidden_size: int,
    kv_hidden_size: int,
    head_dim: int,
    rope_dim: int,
    eps: float,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
):
    """Split the gated QKV rows and apply Gemma RMSNorm + neox RoPE.

    Same contract as
    ``sgl_kernel_npu.norm.split_qkv_rmsnorm_rope.split_qkvgate_gemma_rmsnorm_rope``
    -- the full-attention prelude of the hybrid qwen3_5 model (bound
    module-level in ``models/qwen3_5.py``). Row layout: per q head a
    ``[q | gate]`` pair, then k, then v. Math mirrors the vendor kernel, in
    fp32: per-head RMSNorm with the Gemma weight ``1.0 + weight``, the neox
    rotation over the first ``rope_dim`` positions of every head (partial
    rope passes the tail through), and the gate stored through untouched.
    Returns ``(q, k, v, gate)``.
    """
    tokens = input.shape[0]
    q_heads = q_hidden_size // head_dim
    kv_heads = kv_hidden_size // head_dim
    half = rope_dim // 2
    qgate = input[:, : q_hidden_size * 2].reshape(tokens, q_heads, head_dim * 2)
    q = qgate[..., :head_dim]
    gate = qgate[..., head_dim:]
    k = input[:, q_hidden_size * 2 : q_hidden_size * 2 + kv_hidden_size].reshape(
        tokens, kv_heads, head_dim
    )
    v = input[:, q_hidden_size * 2 + kv_hidden_size :]

    sinr = sin.reshape(tokens, 1, rope_dim).float()
    cosr = cos.reshape(tokens, 1, rope_dim).float()

    def gemma_rope(part: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        computed = part.float()
        variance = computed.pow(2).mean(dim=-1, keepdim=True)
        normalized = computed * torch.rsqrt(variance + eps) * (weight.float() + 1.0)
        rot = normalized[..., :rope_dim]
        x1 = rot[..., :half]
        x2 = rot[..., half:rope_dim]
        rotated = torch.cat([-x2, x1], dim=-1) * sinr + rot * cosr
        if rope_dim == head_dim:
            roped = rotated
        else:
            roped = torch.cat([rotated, normalized[..., rope_dim:]], dim=-1)
        return roped

    q_out = gemma_rope(q, q_weight).reshape(tokens, q_hidden_size).to(input.dtype)
    k_out = gemma_rope(k, k_weight).reshape(tokens, kv_hidden_size).to(input.dtype)
    gate_out = gate.reshape(tokens, q_hidden_size).to(input.dtype)
    return q_out, k_out, v.contiguous(), gate_out


class _AllocExtendKernel:
    """PyTorch stand-in for the Triton kernel ``alloc_extend_kernel``.

    The NPU paged allocator launches it as ``alloc_extend_kernel[(bs,)](...)``
    on every prefill (``hardware_backend/npu/allocator_npu.py``), so the
    stand-in keeps the ``kernel[grid](...)`` launch surface like the mamba
    kernel above. ``run`` fills ``out_indices`` with ``sum(extend_lens)``
    slots -- the old partial page continuing from ``last_loc + 1``, then
    whole pages drawn from ``free_page``, then the new partial page. The
    assignment is exactly SGLang's own ``alloc_extend_naive`` (the caller's
    >200-page branch already uses it), so the two branches cannot drift
    apart. The remaining kwargs are the Triton kernel's grid and tile
    sizing, ignored here.
    """

    def run(self, *args, grid=None) -> None:
        # Positional form of the launch in allocator_npu.py:
        # (prefix_lens, seq_lens, last_loc, free_pages, out_indices,
        #  bs_upper, page_size, max_num_extend_tokens)
        del grid
        prefix_lens, seq_lens, last_loc, free_page, out_indices = args[:5]
        page_size = args[6]
        from sglang.srt.mem_cache.allocator.paged import alloc_extend_naive

        alloc_extend_naive(
            prefix_lens,
            seq_lens,
            last_loc,
            free_page,
            out_indices,
            page_size,
            out_indices.device,
        )

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.run(grid=grid, *args, **kwargs)


alloc_extend_kernel = _AllocExtendKernel()


_ACTIVATION_MODES = {"silu": 1, "none": 0, None: 0, False: 0}


def _activation_mode(activation) -> int:
    try:
        return _ACTIVATION_MODES[activation]
    except (KeyError, TypeError):
        raise RuntimeError(
            f"causal_conv1d fallback: unknown activation {activation!r}"
        ) from None


def causal_conv1d_fn_npu(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    query_start_loc: Optional[torch.Tensor] = None,
    cache_indices: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None,
    conv_states: Optional[torch.Tensor] = None,
    activation="silu",
    pad_slot_id: int = -1,
    **kwargs,
) -> torch.Tensor:
    """Varlen prefill conv; the name ``linear/gdn_backend.py`` binds on NPU.

    Same contract as ``sgl_kernel_npu.mamba.causal_conv1d.causal_conv1d_fn_npu``:
    the string ``activation`` maps onto the registered ``npu::causal_conv1d``
    op's ``activation_mode`` and everything else forwards to that op (the
    depthwise conv with in-place conv-state advance proven by the CPU tests
    above). Extra vendor kwargs are ignored.
    """
    del kwargs
    return _causal_conv1d(
        x,
        weight,
        conv_states,
        bias,
        query_start_loc,
        cache_indices,
        has_initial_state,
        activation_mode=_activation_mode(activation),
        pad_slot_id=pad_slot_id,
    )


def causal_conv1d_update_npu(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    activation=None,
    cache_seqlens: Optional[torch.Tensor] = None,
    conv_state_indices: Optional[torch.Tensor] = None,
    num_accepted_tokens: Optional[torch.Tensor] = None,
    intermediate_conv_window: Optional[torch.Tensor] = None,
    pad_slot_id: int = -1,
    metadata=None,
    validate_data: bool = False,
) -> torch.Tensor:
    """Decode conv advance; the name ``linear/gdn_backend.py`` binds on NPU.

    One token per sequence: the batch is expressed to the registered op as a
    varlen batch of unit lengths. ``num_accepted_tokens`` /
    ``intermediate_conv_window`` are the speculative-verify form the CI
    matrix does not exercise -- the fallback refuses it loudly (the plugin's
    own ``gdn_target_verify`` patch carries that path).
    """
    if num_accepted_tokens is not None or intermediate_conv_window is not None:
        raise RuntimeError(
            "causal_conv1d_update_npu fallback has no speculative-verify form"
        )
    if cache_seqlens is not None:
        raise RuntimeError("causal_conv1d_update_npu fallback takes no cache_seqlens")
    input_shape = x.shape
    if x.dim() == 3 and x.shape[1] == 1:
        x = x.reshape(x.shape[0], -1)
    elif x.dim() != 2:
        raise RuntimeError(
            f"causal_conv1d_update_npu fallback expects (batch, dim) x, "
            f"found {tuple(input_shape)}"
        )
    batch = x.shape[0]
    query_start_loc = torch.arange(batch + 1, dtype=torch.int32, device=x.device)
    out = _causal_conv1d(
        x,
        weight,
        conv_state,
        bias,
        query_start_loc,
        conv_state_indices,
        None,
        activation_mode=_activation_mode(activation),
        pad_slot_id=pad_slot_id,
        run_mode=1,
    )
    return out.reshape(input_shape)


# Placeholder module path -> {attribute: implementation}. Consulted by the
# import guard when it creates each placeholder module.
SGL_KERNEL_NPU_FALLBACKS: dict[str, dict[str, object]] = {
    "sgl_kernel_npu.norm.l1_norm": {"l1_norm": l1_norm},
    "sgl_kernel_npu.fla.fused_gdn_gating": {
        "fused_gdn_gating_npu": fused_gdn_gating_npu,
    },
    "sgl_kernel_npu.fla.chunk": {
        "chunk_gated_delta_rule_npu": chunk_gated_delta_rule_npu,
    },
    "sgl_kernel_npu.fla.fused_sigmoid_gating_recurrent": {
        "fused_sigmoid_gating_delta_rule_update_npu": (
            fused_sigmoid_gating_delta_rule_update_npu
        ),
    },
    "sgl_kernel_npu.mamba.mamba_state_update_triton": {
        "move_cache_dynamic_last_kernel_h_block": move_cache_dynamic_last_kernel_h_block,
        "move_intermediate_cache": move_intermediate_cache,
    },
    "sgl_kernel_npu.mem_cache.allocator": {
        "alloc_extend_kernel": alloc_extend_kernel,
    },
    "sgl_kernel_npu.mamba.causal_conv1d": {
        "causal_conv1d_fn_npu": causal_conv1d_fn_npu,
        "causal_conv1d_update_npu": causal_conv1d_update_npu,
    },
    "sgl_kernel_npu.norm.split_qkv_rmsnorm_rope": {
        "split_qkv_rmsnorm_rope": split_qkv_rmsnorm_rope,
        "split_qkvgate_gemma_rmsnorm_rope": split_qkvgate_gemma_rmsnorm_rope,
    },
    "sgl_kernel_npu.fla.layernorm_gated": {
        "layer_norm_fwd_npu": layer_norm_fwd_npu,
    },
    "sgl_kernel_npu.norm.add_rmsnorm_bias": {
        "add_gemma_rms_norm": add_gemma_rms_norm,
    },
}
