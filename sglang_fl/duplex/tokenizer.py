# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Load the publisher's Qwen BPE without executing checkpoint Python."""

import json


def load_tokenizer(path):
    from transformers import Qwen2Tokenizer

    tk = Qwen2Tokenizer.from_pretrained(str(path), local_files_only=True)
    added = json.loads((path / "added_tokens.json").read_text())
    for marker, index in added.items():
        if tk.encode(marker, add_special_tokens=False) != [index]:
            raise ValueError(f"unexpected token ID for {marker}")
    return tk
