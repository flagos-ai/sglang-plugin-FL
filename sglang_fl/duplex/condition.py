# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Token-aligned hidden-state conditioning for native streaming speech."""

import torch
from torch import nn
from torch.nn import functional as F


class SpeechCondition(nn.Module):
    def __init__(self, checkpoint, device, dtype):
        super().__init__()
        cfg = checkpoint.tts
        h = cfg["hidden_size"]
        with torch.device("meta"):
            self.emb_text = nn.Embedding(cfg["num_text_tokens"], h)
            self.projector_semantic = nn.ModuleDict(
                {
                    "linear1": nn.Linear(cfg["llm_dim"], h),
                    "linear2": nn.Linear(h, h),
                }
            )
        state = {
            n[4:]: w.to(device=device, dtype=dtype)
            for n, w in checkpoint.tensors("tts.emb_text.", "tts.projector_semantic.")
        }
        self.load_state_dict(state, strict=True, assign=True)
        self.register_buffer(
            "boundary", torch.tensor([cfg["audio_bos_token_id"]], device=device)
        )
        self.register_buffer(
            "ending",
            torch.tensor(
                [cfg.get("text_eos_token_id", 0), cfg["audio_bos_token_id"]],
                device=device,
            )
            if checkpoint.slotted
            else None,
        )
        self.normalize = cfg["normalize_projected_hidden"]
        self.eval()

    def forward(self, ids, hidden, *, turn_end=False):
        tail = self.emb_text(
            self.ending if turn_end and self.ending is not None else self.boundary
        )
        if not ids:
            return tail
        if (
            hidden.ndim != 2
            or hidden.shape[0] != len(ids)
            or hidden.device != tail.device
        ):
            raise ValueError("unaligned or misplaced speech conditions")
        text = self.emb_text(torch.tensor(ids, device=tail.device))
        p = self.projector_semantic
        projected = p.linear2(F.relu(p.linear1(hidden.to(text.dtype))))
        if self.normalize:
            projected = F.normalize(projected, dim=-1)
        return torch.cat((text + projected, tail))
