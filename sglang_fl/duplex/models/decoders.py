# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Reuse the SRT implementations, translating the combined publisher namespace."""

import torch
from sglang.srt.models.llama import LlamaForCausalLM
from sglang.srt.models.qwen3 import Qwen3ForCausalLM


def _checked(weights, layers, qwen):
    common = (
        "input_layernorm",
        "post_attention_layernorm",
        "mlp.down_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "self_attn.k_proj",
        "self_attn.q_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
    )
    if qwen:
        common += ("self_attn.q_norm", "self_attn.k_norm")
    pending = {f"model.layers.{i}.{n}.weight" for i in range(layers) for n in common}
    pending.update(("model.norm.weight", "model.embed_tokens.weight", "lm_head.weight"))
    for name, value in weights:
        if name not in pending:
            raise ValueError(f"unexpected or duplicate decoder tensor {name}")
        pending.remove(name)
        yield name, value
    if pending:
        raise ValueError(f"missing decoder tensors {sorted(pending)[:5]}")


class FLMiniCPMOThinker(Qwen3ForCausalLM):
    def load_weights(self, weights):
        selected = ((n[4:], w) for n, w in weights if n.startswith("llm."))
        return super().load_weights(
            _checked(selected, self.config.num_hidden_layers, True)
        )


def _codec_weights(weights):
    # The codec uses its own input embedding and a weight-normalized head.
    # The checkpoint's generic Llama word embedding is unused for duplex.
    scale = direction = None
    for name, value in weights:
        if name.startswith(("tts.model.layers.", "tts.model.norm.")):
            yield name[4:], value
        elif name == "tts.emb_code.0.weight":
            yield "model.embed_tokens.weight", value
        elif name == "tts.head_code.0.parametrizations.weight.original0":
            scale = value
        elif name == "tts.head_code.0.parametrizations.weight.original1":
            direction = value
    if scale is None or direction is None:
        raise ValueError("incomplete weight-normalized codec head")
    yield "lm_head.weight", torch._weight_norm(direction, scale, dim=0)


class FLMiniCPMOTalker(LlamaForCausalLM):
    def load_weights(self, weights):
        return super().load_weights(
            _checked(_codec_weights(weights), self.config.num_hidden_layers, False)
        )


EntryClass = [FLMiniCPMOThinker, FLMiniCPMOTalker]
