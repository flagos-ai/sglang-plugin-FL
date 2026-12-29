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


class Checkpoint:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.config = json.loads((self.root / "config.json").read_text())
        self.index = json.loads(
            (self.root / "model.safetensors.index.json").read_text()
        )["weight_map"]
        cfg = self.config
        if cfg.get("model_type") != "minicpmo" or cfg.get("version") != "4.5":
            raise ValueError("fl-duplex requires OpenBMB MiniCPM-o 4.5")
        self.tts = cfg["tts_config"]
        if (
            self.tts["num_vq"] != 1
            or self.tts["condition_type"] != "hidden_text_merge"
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

    def role_config(self, role):
        if role == "thinker":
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
