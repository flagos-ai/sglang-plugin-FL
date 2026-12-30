# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Read-only MiniCPM-o checkpoint views for SRT's two native decoders."""

from __future__ import annotations

import json
from pathlib import Path

COMMON = (
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "hidden_act",
    "max_position_embeddings",
)
QWEN = (
    "vocab_size",
    "rope_theta",
    "rms_norm_eps",
    "attention_bias",
    "attention_dropout",
    "bos_token_id",
    "eos_token_id",
    "head_dim",
    "rope_scaling",
    "sliding_window",
    "use_sliding_window",
    "max_window_layers",
)


SLOT_VERSIONS = ("5.5",)


class Checkpoint:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.config = json.loads((self.root / "config.json").read_text())
        self.index = json.loads(
            (self.root / "model.safetensors.index.json").read_text()
        )["weight_map"]
        cfg = self.config
        version = cfg.get("version")
        if cfg.get("model_type") != "minicpmo" or version not in (
            "4.5",
            *SLOT_VERSIONS,
        ):
            raise ValueError("fl-duplex requires MiniCPM-o 4.5 or 5.5")
        self.slotted = version in SLOT_VERSIONS
        condition = "hidden_text_merge"
        if self.slotted:
            condition = "tokens_and_hidden_merge"
            if (
                cfg.get("text_model_type") != "qwen3_5_moe_text"
                or cfg.get("mrope_mode") != "canvas"
                or not cfg.get("duplex_slot_protocol")
                or cfg["tts_config"].get("normalize_projected_hidden_type") != "l2_norm"
                or not cfg["tts_config"].get("use_llm_tokens")
            ):
                raise ValueError("unsupported MiniCPM-o 5 duplex topology")
        self.tts = cfg["tts_config"]
        if (
            self.tts["num_vq"] != 1
            or self.tts["condition_type"] != condition
            or self.tts["llm_dim"] != cfg["hidden_size"]
            or self.tts["backbone_model"] != "llama"
        ):
            raise ValueError("unsupported TTS topology")
        for name in set(self.index.values()):
            if (
                Path(name).name != name
                or not name.endswith(".safetensors")
                or not (self.root / name).is_file()
            ):
                raise ValueError(f"invalid model shard {name}")

    @property
    def vocoder_dir(self):
        name = "token2wav_causal_vocoder" if self.slotted else "token2wav"
        return self.root / "assets" / name

    def _hybrid_config(self):
        source = self.config
        layers = source["layer_types"]
        interval = layers.index("full_attention") + 1
        expected = [
            "full_attention" if (i + 1) % interval == 0 else "linear_attention"
            for i in range(source["num_hidden_layers"])
        ]
        if layers != expected:
            raise ValueError("irregular hybrid layout is unsupported by SRT 1.0")
        keys = COMMON + (
            "vocab_size",
            "bos_token_id",
            "eos_token_id",
            "pad_token_id",
            "rope_parameters",
            "partial_rotary_factor",
            "rms_norm_eps",
            "head_dim",
            "attention_bias",
            "attention_dropout",
            "attn_output_gate",
            "num_experts",
            "num_experts_per_tok",
            "moe_intermediate_size",
            "shared_expert_intermediate_size",
            "linear_conv_kernel_dim",
            "linear_key_head_dim",
            "linear_num_key_heads",
            "linear_num_value_heads",
            "linear_value_head_dim",
            "layer_types",
            "mamba_ssm_dtype",
            "mlp_only_layers",
        )
        return dict(
            {key: source[key] for key in keys},
            full_attention_interval=interval,
            model_type=source["text_model_type"],
            architectures=["FLMiniCPMO5Thinker"],
        )

    def role_config(self, role):
        if role == "thinker" and self.slotted:
            cfg = self._hybrid_config()
        elif role == "thinker":
            cfg = {k: self.config[k] for k in COMMON + QWEN}
            cfg.update(model_type="qwen3", architectures=["FLMiniCPMOThinker"])
        elif role == "talker":
            cfg = {k: self.tts[k] for k in COMMON}
            cfg.update(
                model_type="llama",
                architectures=["FLMiniCPMOTalker"],
                vocab_size=self.tts["num_audio_tokens"],
            )
        else:
            raise ValueError(f"unknown role {role}")
        cfg.update(
            tie_word_embeddings=False,
            torch_dtype=self.config["torch_dtype"],
            use_cache=True,
        )
        return cfg

    def view(self, role: str, work: Path) -> Path:
        """Only metadata and symlinks are created. Never copy or edit the weights."""
        cfg = self.role_config(role)
        dst = work / role
        dst.mkdir(mode=0o700)
        prefix = "llm." if role == "thinker" else "tts."
        mapping = {k: v for k, v in self.index.items() if k.startswith(prefix)}
        if not mapping:
            raise ValueError(f"missing {prefix} checkpoint tensors")
        (dst / "config.json").write_text(json.dumps(cfg))
        (dst / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": mapping})
        )
        for name in set(mapping.values()):
            (dst / name).symlink_to(self.root / name)
        return dst

    def tensors(self, *prefixes):
        """Read only selected tensors from mmap-backed safetensors."""
        from safetensors import safe_open

        for name in sorted(set(self.index.values())):
            keys = [
                k for k, v in self.index.items() if v == name and k.startswith(prefixes)
            ]
            if keys:
                with safe_open(self.root / name, framework="pt", device="cpu") as src:
                    for key in keys:
                        yield key, src.get_tensor(key)
