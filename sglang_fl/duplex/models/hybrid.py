# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""MiniCPM-o 5 shares the Qwen3.5 MoE text backbone with MiniCPM-V 4.7."""

from sglang.srt.models.qwen3_5_text import Qwen3_5MoeForCausalLM


def _text_weights(weights, config):
    required = {"lm_head.weight", "model.embed_tokens.weight", "model.norm.weight"}
    for i in range(config.num_hidden_layers):
        names = [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "mlp.experts.gate_up_proj",
            "mlp.experts.down_proj",
            "mlp.gate.weight",
            "mlp.shared_expert_gate.weight",
            "mlp.shared_expert.down_proj.weight",
            "mlp.shared_expert.gate_proj.weight",
            "mlp.shared_expert.up_proj.weight",
        ]
        if i in config.full_attention_layer_ids:
            names.extend(
                f"self_attn.{name}.weight"
                for name in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")
            )
        else:
            names.extend(
                f"linear_attn.{name}"
                for name in (
                    "in_proj_a.weight",
                    "in_proj_b.weight",
                    "in_proj_qkv.weight",
                    "in_proj_z.weight",
                    "out_proj.weight",
                    "A_log",
                    "dt_bias",
                    "conv1d.weight",
                    "norm.weight",
                )
            )
        required.update(f"model.layers.{i}.{name}" for name in names)
    for key, value in weights:
        if not key.startswith("llm."):
            continue
        key = key[4:]
        if key not in required:
            raise ValueError(f"unexpected or duplicate hybrid parameter {key}")
        required.remove(key)
        yield key, value
    if required:
        raise ValueError(f"missing hybrid parameters {sorted(required)[:4]}")


class FLMiniCPMO5Thinker(Qwen3_5MoeForCausalLM):
    def load_weights(self, weights):
        loaded = super().load_weights(_text_weights(weights, self.config))
        missing = set(dict(self.named_parameters())) - loaded
        if missing:
            raise ValueError(f"uninitialized SRT parameters {sorted(missing)[:5]}")
        return loaded


EntryClass = FLMiniCPMO5Thinker
