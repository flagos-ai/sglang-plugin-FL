# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

"""Load per-channel W8A8 Q/KV scales for a fused DSV4.1 projection."""

import re

_SCALE = re.compile(
    r"(?:model\.)?layers\.(\d+)\.(?:attn|self_attn)\."
    r"(wq_a|wkv|wqkv_a)\.(?:scale|weight_scale(?:_inv)?)"
)
_FUSED_SCALE = ".self_attn.wqkv_a.weight_scale"
_MODEL_MODULE = "sglang.srt.models.deepseek_v4"


def _fuse_scales(weights, targets, q_rows, kv_rows):
    import torch

    pending = {}
    complete = set()
    for name, tensor in weights:
        match = _SCALE.fullmatch(name)
        if match is None:
            yield name, tensor
            continue

        layer, projection = match.groups()
        target = f"model.layers.{layer}{_FUSED_SCALE}"
        param = targets.get(target)
        if param is None:
            yield name, tensor
            continue
        if target in complete:
            raise ValueError(f"duplicate scale tensor for {target}: {name}")

        channels = {"wq_a": q_rows, "wkv": kv_rows, "wqkv_a": q_rows + kv_rows}
        expected = (channels[projection], *param.shape[1:])
        if (
            tuple(tensor.shape) != expected
            or param.shape[0] != q_rows + kv_rows
            or tensor.dtype != param.dtype
        ):
            raise ValueError(
                f"invalid W8A8 scale {name}: expected {expected} / {param.dtype}, "
                f"got {tuple(tensor.shape)} / {tensor.dtype}"
            )
        if projection == "wqkv_a":
            if target in pending:
                raise ValueError(f"combined and split scales supplied for {target}")
            complete.add(target)
            yield target, tensor
            continue

        cached = pending.pop(target, None)
        if cached is None:
            # A streaming loader can reuse the input buffer for the next tensor.
            pending[target] = (projection, tensor.clone())
            continue
        first_projection, first = cached
        if first_projection == projection or first.device != tensor.device:
            raise ValueError(f"invalid pair of W8A8 scale tensors for {target}")
        query, kv = (first, tensor) if first_projection == "wq_a" else (tensor, first)
        complete.add(target)
        yield target, torch.cat((query, kv), dim=0)

    if pending:
        missing = ", ".join(sorted(pending))
        raise ValueError(f"incomplete W8A8 Q/KV scale pair for {missing}")


def _load_weights(original, model, weights, is_nextn=False):
    quant = model.quant_config
    if (
        is_nextn
        or model.config.model_type != "deepseek_v41"
        or quant is None
        or quant.get_name() != "w8a8_int8"
    ):
        return original(model, weights, is_nextn=is_nextn)

    targets = {
        name: param
        for name, param in model.named_parameters()
        if name.endswith(_FUSED_SCALE)
    }
    if targets:
        weights = _fuse_scales(
            weights, targets, model.config.q_lora_rank, model.config.head_dim
        )
    return original(model, weights, is_nextn=is_nextn)


def patch_dsv4_w8a8_qkv_scales() -> None:
    from importlib.util import find_spec

    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if find_spec(_MODEL_MODULE) is not None:
        HookRegistry.register(
            f"{_MODEL_MODULE}.DeepseekV4ForCausalLM.load_weights",
            _load_weights,
            HookType.AROUND,
        )
