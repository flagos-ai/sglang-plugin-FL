# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Keep version selection consistent across the loader, BPE and slot sessions."""

import json
import sys
from types import SimpleNamespace

import pytest

from sglang_fl.duplex.checkpoint import Checkpoint
from sglang_fl.duplex.tokenizer import load_tokenizer


def fixture(root, version, slot=True):
    config = dict(
        version=version,
        model_type="minicpmo",
        hidden_size=2048,
        vocab_size=32,
        text_model_type="qwen3_5_moe_text",
        mrope_mode="canvas",
        duplex_slot_protocol=slot,
        tts_config=dict(
            normalize_projected_hidden_type="l2_norm",
            use_llm_tokens=True,
            num_vq=1,
            condition_type="tokens_and_hidden_merge" if slot else "hidden_text_merge",
            llm_dim=2048,
            backbone_model="llama",
        ),
    )
    (root / "config.json").write_text(json.dumps(config))
    (root / "model.safetensors.index.json").write_text(
        '{"weight_map": {"llm.item":"a.safetensors"}}'
    )
    (root / "a.safetensors").touch()


class FakeBPE:
    @classmethod
    def from_pretrained(cls, path, *, local_files_only):
        assert local_files_only
        return cls()

    def __len__(self):
        return 32

    def get_added_vocab(self):
        return {"<control>": 31}

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return [31 if text == "<control>" else -1]


@pytest.mark.parametrize("version", ["5.5"])
def test_slot_family(tmp_path, monkeypatch, version):
    fixture(tmp_path, version)
    cp = Checkpoint(tmp_path)
    assert cp.slotted and cp.config["version"] == version
    assert cp.vocoder_dir.name == "token2wav_causal_vocoder"
    monkeypatch.setitem(
        sys.modules, "transformers", SimpleNamespace(Qwen2Tokenizer=FakeBPE)
    )
    assert len(load_tokenizer(tmp_path)) == 32


@pytest.mark.parametrize("version", ["5.0", "5.5", "5.6", "5", "4.6", 5.5])
def test_invalid_layout_or_release(tmp_path, version):
    fixture(tmp_path, version, slot=version not in ("5.0", "5.5"))
    with pytest.raises(ValueError):
        Checkpoint(tmp_path)


def test_previous_family(tmp_path):
    fixture(tmp_path, "4.5", slot=False)
    cp = Checkpoint(tmp_path)
    assert not cp.slotted and cp.vocoder_dir.name == "token2wav"
