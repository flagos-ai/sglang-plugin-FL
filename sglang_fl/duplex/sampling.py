# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


"""MiniCPM-o 4.5 explicit listen/speak sampling and 25 Hz codec decoding."""

import torch


def _categorical(logits, rng):
    # Exponential race avoids multinomial's host validation round trips.
    noise = torch.empty_like(logits).exponential_(generator=rng)
    return (logits.softmax(dim=-1) / noise).argmax(dim=-1)


class Marks:
    def __init__(self, tk):
        for name in (
            "listen",
            "speak",
            "chunk_eos",
            "chunk_tts_eos",
            "tts_bos",
            "tts_eos",
            "tts_pad",
            "turn_eos",
        ):
            setattr(self, name, tk.convert_tokens_to_ids(f"<|{name}|>"))
        self.begin = tk.convert_tokens_to_ids("<unit>")
        self.end = tk.convert_tokens_to_ids("</unit>")
        self.terminators = (self.listen, self.chunk_eos, self.chunk_tts_eos)


class Sampler:
    """RNG, history and turn state are never shared by two conversations."""

    def __init__(self, device, marks, seed, greedy=False):
        self.m = marks
        self.greedy = greedy
        self.text_rng = torch.Generator(device=device).manual_seed(seed)
        self.audio_rng = torch.Generator(device=device).manual_seed(seed + 1)
        self.history = []
        self.ended = True

    def think(self, scores):
        # Decide chunk termination using the unscaled distribution first.
        m = self.m
        x = scores.float().clone()
        halt = (
            x.argmax() if self.greedy else _categorical(x, self.text_rng)
        ) == m.chunk_eos
        x[m.chunk_eos] = -torch.inf
        x[m.tts_pad] = -torch.inf
        if self.history:
            ids = torch.tensor(sorted(set(self.history)), device=x.device)
            x.index_copy_(0, ids, x.index_select(0, ids) / 1.05)
        if self.greedy:
            candidate = x.argmax()
        else:
            values, ids = torch.topk(x, 20)
            values = values / 0.7
            probabilities = values.softmax(dim=0)
            values.masked_fill_(
                probabilities.cumsum(dim=0) - probabilities >= 0.8, -torch.inf
            )
            candidate = ids.index_select(
                0, _categorical(values, self.text_rng).view(1)
            )[0]
        token = int(torch.where(halt, m.chunk_eos, candidate).item())
        if token == m.chunk_eos:
            return token
        self.history.append(token)
        del self.history[:-512]
        if token == m.listen and not self.ended:
            token = m.tts_bos
        if token not in m.terminators:
            self.ended = token == m.turn_eos
        return token

    def speech(self, scores, codes, eos, may_stop):
        return int(self.speech_choice(scores, codes, eos, may_stop).item())

    def speech_choice(self, scores, codes, eos, may_stop):
        x = scores.float() / 0.8
        if codes:
            ids = torch.tensor(sorted(set(codes[-16:])), device=x.device)
            penalty = x.index_select(0, ids)
            x.index_copy_(
                0, ids, torch.where(penalty < 0, penalty * 1.05, penalty / 1.05)
            )
        if not may_stop:
            x[eos] = -torch.inf
        return _categorical(x, self.audio_rng)
