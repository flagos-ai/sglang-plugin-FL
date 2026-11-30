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

"""FlagGems RS + mhc_post + prenorm + big_fuse + AG kernel on the DeepSeek-V4 pure TP
prefill path.

SGLANG_FL_RS_MHC_AG=1 turns it on (default off); needs a flag_gems with
fused/fused_rs_mhc_prenorm_big_ag.py. One AROUND hook on DeepseekV4Model.forward; sglang
itself is not modified.

When active (pure TP, extend, eager, T <= max_tokens) the layer loop runs here:
  layer 0      replicated embedding -> sglang hc_pre on all rows, keep my rows of
               residual / post / comb
  attn         self_attn with wo_b.reduce_results=False -> partial sums
               -> kernel(hc_ffn_*, post_attention_layernorm)        -> full y
  mlp          mlp(use_reduce_scatter=True) -> partial sums
               -> kernel(next layer hc_attn_*, input_layernorm)      -> full y
  last mlp     pccl AR -> AG of my residual / post / comb -> sglang hc_post, hc_head, norm
Between kernels residual [Tl,4,H] / post [Tl,4] / comb [Tl,4,4] only hold this rank's
rows row_range(T, W, rank); the kernel updates them in place.

Every TP rank must make the same calls: _begin() only looks at values equal on all ranks.
"""

import importlib
import logging
import os
from contextlib import nullcontext

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

ENV = "SGLANG_FL_RS_MHC_AG"
_MODEL = "sglang.srt.models.deepseek_v4.DeepseekV4Model"

_ALIGN = 512  # bulk ops need 512B aligned bases

_INITED = False
_COMM = None  # fused_rs_mhc_prenorm_big_ag
_ROW_RANGE = None
_STATIC_OK = None


def _log_rank0(msg: str) -> None:
    if not dist.is_initialized() or dist.get_rank() == 0:
        logger.info(msg)


def _phys_device_id(index: int) -> int:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not visible:
        return index
    return int(visible.split(",")[index])


def _all_ok(ok: bool, cpu_group) -> bool:
    flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=cpu_group)
    return int(flag.item()) == 1


def _max_tokens() -> int:
    from sglang.srt.server_args import get_global_server_args

    chunk = get_global_server_args().chunked_prefill_size
    return chunk if chunk and chunk > 0 else 8192


def _static_ok(model) -> bool:
    """Pure TP only: no DP attention, CP, PP, EP / a2a MoE."""
    from sglang.srt.distributed import (
        get_pp_group,
        get_tensor_model_parallel_world_size,
    )
    from sglang.srt.layers.dp_attention import (
        get_attention_dp_size,
        get_attention_tp_size,
        is_dp_attention_enabled,
    )
    from sglang.srt.layers.moe import get_moe_a2a_backend

    tp = get_tensor_model_parallel_world_size()
    reasons = []
    if tp <= 1:
        reasons.append(f"tp={tp}")
    if get_attention_tp_size() != tp or is_dp_attention_enabled():
        reasons.append("dp attention")
    if get_attention_dp_size() != 1:
        reasons.append("attention dp")
    if get_pp_group().world_size != 1:
        reasons.append("pp")
    if not get_moe_a2a_backend().is_none():
        reasons.append("moe a2a")
    if getattr(model, "dsa_enable_prefill_cp", False):
        reasons.append("prefill cp")
    if model.hidden_size != 4096 or model.hc_mult != 4:
        reasons.append(f"H={model.hidden_size} hc_mult={model.hc_mult}")
    for layer in model.layers[model.start_layer : model.end_layer]:
        mlp = layer.mlp
        if getattr(mlp, "_enable_a2a_moe", False) or getattr(
            mlp, "_shared_expert_tp1", False
        ):
            reasons.append(f"layer {layer.layer_id} moe")
            break
        if getattr(layer, "dsa_enable_prefill_cp", False):
            reasons.append(f"layer {layer.layer_id} cp")
            break
        if layer.self_attn.wo_b.tp_size != tp or getattr(
            layer.self_attn.wo_b, "use_dp_attention_reduce", False
        ):
            reasons.append(f"layer {layer.layer_id} wo_b")
            break
    if reasons:
        _log_rank0(f"FlagGems rs-mhc-ag: not pure TP, disabled ({', '.join(reasons)})")
        return False
    return True


def _init(model) -> None:
    """Create the communicator on the TP group. Runs collectives: every rank calls it at
    the same point (the first eligible forward). Failures disable it everywhere."""
    global _INITED, _COMM, _ROW_RANGE
    _INITED = True

    from sglang.srt.distributed import get_tp_group

    group = get_tp_group()
    cpu_group = group.cpu_group
    mod, ok = None, True
    try:
        # modules, not the same-named class re-exported by flag_gems.fused
        mod = importlib.import_module("flag_gems.fused.fused_rs_mhc_prenorm_big_ag")
        ring = importlib.import_module("flag_gems.fused.fused_rs_norm_ag")
    except Exception as e:
        logger.warning(f"FlagGems rs-mhc-ag import failed: {e}")
        ok = False
    if not _all_ok(ok, cpu_group):
        _log_rank0("FlagGems rs-mhc-ag: disabled (import)")
        return

    phys = [None] * group.world_size
    dist.all_gather_object(phys, _phys_device_id(group.device.index), group=cpu_group)
    max_tokens = _max_tokens()
    comm = None
    try:
        rings = (
            mod.ppu810e_8gpu_rings(phys)
            if set(phys) == set(range(8))
            else ring.ppu810e_rings(phys)
        )
        comm = mod.fused_rs_mhc_prenorm_big_ag(
            cpu_group,
            group.device,
            max_tokens,
            model.hidden_size,
            model.hc_mult,
            cpu_group=cpu_group,
            rings=rings,
        )
        _keep_all_fn(comm)
        ok = True
    except Exception as e:
        logger.warning(f"FlagGems rs-mhc-ag init failed: {e}")
        ok = False
    if _all_ok(ok, cpu_group):
        _COMM, _ROW_RANGE = comm, ring.row_range
    elif comm is not None:
        comm.close()
    _log_rank0(
        "FlagGems rs-mhc-ag: "
        + (
            f"enabled, PPUs {phys}, max_tokens {max_tokens}"
            if _COMM
            else "disabled (init failed)"
        )
    )


def _keep_all_fn(comm) -> None:
    """The kernel wants fn padded to 32 rows; comm._fn caches one entry only, but a
    forward uses 2 x layers different fn. Keep them all (a few MB per layer)."""
    from flag_gems.fused.fused_rs_mhc_prenorm_big_ag import pad_fn

    cache = {}

    def _fn(fn):
        key = (fn.data_ptr(), fn._version)
        out = cache.get(key)
        if out is None:
            out = cache[key] = pad_fn(fn)
        return out

    comm._fn = _fn


def _begin(model, num_tokens: int, forward_batch) -> bool:
    global _STATIC_OK

    mode = forward_batch.forward_mode
    if not (
        mode.is_extend()
        and not mode.is_target_verify()
        and not mode.is_draft_extend()
        and not getattr(forward_batch, "can_run_tbo", False)
    ):
        return False
    if torch.cuda.is_current_stream_capturing() or torch.compiler.is_compiling():
        return False
    if num_tokens == 0:
        return False
    from sglang.srt.layers.communicator import get_attn_tp_context

    if get_attn_tp_context().input_scattered:
        return False
    if _STATIC_OK is None:
        _STATIC_OK = _static_ok(model)
    if not _STATIC_OK:
        return False
    if not _INITED:
        _init(model)
    return _COMM is not None and num_tokens <= _COMM.max_tokens


def _aligned(t: torch.Tensor) -> torch.Tensor:
    if t.is_contiguous() and (t.numel() == 0 or t.data_ptr() % _ALIGN == 0):
        return t
    out = torch.empty_like(t, memory_format=torch.contiguous_format)
    assert out.numel() == 0 or out.data_ptr() % _ALIGN == 0, (
        "allocator returned a misaligned block"
    )
    out.copy_(t)
    return out


def _local(t: torch.Tensor, b: int, e: int, dtype=None) -> torch.Tensor:
    # fresh contiguous copy: the kernel updates it in place
    out = torch.empty(
        (e - b,) + tuple(t.shape[1:]), dtype=dtype or t.dtype, device=t.device
    )
    out.copy_(t[b:e])
    return out


def _norm_weight(layer, name: str) -> torch.Tensor:
    w = getattr(layer, f"_{name}_weight_bf16", None)
    return w if w is not None else getattr(layer, name).weight.data


def _mix(x, state, layer, hc: str, norm_name: str) -> torch.Tensor:
    """partial sums x [T,H] -> full normed layer input y [T,H]; state updated in place."""
    from sglang.srt.models.deepseek_v4 import _MHC_POST_MULT_VALUE

    residual, post, comb = state
    norm = getattr(layer, norm_name)
    return _COMM(
        _aligned(x),
        residual,
        post,
        comb,
        getattr(layer, f"hc_{hc}_fn"),
        getattr(layer, f"hc_{hc}_scale"),
        getattr(layer, f"hc_{hc}_base"),
        _norm_weight(layer, norm_name),
        layer.rms_norm_eps,
        layer.hc_eps,
        layer.hc_eps,
        _MHC_POST_MULT_VALUE,
        layer.hc_sinkhorn_iters,
        norm.variance_epsilon,
    )


def _gather_rows(t: torch.Tensor, T: int) -> torch.Tensor:
    """this rank's rows row_range(T) -> all T rows (pccl all_gather, padded chunks)."""
    from sglang.srt.distributed import get_tp_group

    W = _COMM.world_size
    chunk = (T + W - 1) // W
    pad = torch.zeros((chunk,) + tuple(t.shape[1:]), dtype=t.dtype, device=t.device)
    pad[: t.shape[0]].copy_(t)
    full = get_tp_group().all_gather(pad, dim=0)
    return full[:T]


def _fused_forward(model, input_ids, positions, forward_batch):
    from sglang.srt.distributed import tensor_model_parallel_all_reduce
    from sglang.srt.eplb.expert_distribution import (
        get_global_expert_distribution_recorder,
    )
    from sglang.srt.server_args import get_global_server_args

    T = input_ids.shape[0]
    b, e = _ROW_RANGE(T, _COMM.world_size, _COMM.rank)

    hidden = model.embed_tokens(input_ids)
    hidden = hidden.unsqueeze(1).repeat(1, model.hc_mult, 1)

    for attr in ("freqs_cis_c4", "freqs_cis_c128"):
        if hasattr(forward_batch, attr):
            delattr(forward_batch, attr)

    layers = model.layers[model.start_layer : model.end_layer]
    first = layers[0]
    # layer 0: the embedding is replicated, so sglang's hc_pre on all rows (once)
    y, post, comb, norm_fused = first.hc_pre(
        hidden,
        first.hc_attn_fn,
        first.hc_attn_scale,
        first.hc_attn_base,
        norm=first.input_layernorm,
    )
    if not norm_fused:
        y = first.input_layernorm(y)
    if post.ndim == 3:
        post = post.squeeze(-1)
    state = (
        _local(hidden, b, e, torch.bfloat16),
        _local(post, b, e, torch.float32),
        _local(comb, b, e, torch.float32),
    )
    del hidden, post, comb

    record = get_global_server_args().disable_piecewise_cuda_graph
    recorder = get_global_expert_distribution_recorder()
    out = None
    for idx, layer in enumerate(layers):
        i = model.start_layer + idx
        with recorder.with_current_layer(i) if record else nullcontext():
            wo_b = layer.self_attn.wo_b
            wo_b.reduce_results = False
            try:
                o = layer.self_attn(
                    x=y, positions=positions, forward_batch=forward_batch, x_quant=None
                )
            finally:
                wo_b.reduce_results = True
            y = _mix(o, state, layer, "ffn", "post_attention_layernorm")
            o = layer.mlp(
                y,
                forward_batch,
                input_ids=input_ids,
                input_ids_global=input_ids,
                use_reduce_scatter=True,
            )
        if idx + 1 < len(layers):
            y = _mix(o, state, layers[idx + 1], "attn", "input_layernorm")
        else:
            out = o

    # last layer: AR + hc_post on all rows (no next hc_pre)
    d = tensor_model_parallel_all_reduce(out)
    residual, post, comb = (_gather_rows(t, T) for t in state)
    hidden = layers[-1].hc_post(d, residual, post, comb)

    pre_hc_head = hidden.flatten(1)
    hidden = model.hc_head(
        hidden, model.hc_head_fn, model.hc_head_scale, model.hc_head_base
    )
    hidden = model.norm(hidden)
    return hidden, pre_hc_head


# ---- hook ----


def _model_forward_hook(
    original_fn, self, input_ids, positions, forward_batch, *args, **kwargs
):
    input_embeds = kwargs.get("input_embeds", args[0] if args else None)
    pp_proxy = kwargs.get("pp_proxy_tensors", args[1] if len(args) > 1 else None)
    if (
        input_ids is None
        or input_embeds is not None
        or pp_proxy is not None
        or not _begin(self, input_ids.shape[0], forward_batch)
    ):
        return original_fn(self, input_ids, positions, forward_batch, *args, **kwargs)
    return _fused_forward(self, input_ids, positions, forward_batch)


def patch_rs_mhc_ag() -> bool:
    """Register the hook when SGLANG_FL_RS_MHC_AG=1. Returns whether it did."""
    if os.environ.get(ENV, "0").strip().lower() not in ("1", "true", "yes", "on"):
        return False
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(f"{_MODEL}.forward", _model_forward_hook, HookType.AROUND)
    _log_rank0(f"FlagGems rs-mhc-ag hook registered ({ENV}=1)")
    return True
