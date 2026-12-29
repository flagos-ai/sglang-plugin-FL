# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Incremental 25 Hz speech tokens to 24 kHz PCM, with private turn state."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch.nn import functional as F

from .token2wav.hift import HiFTGenerator
from .token2wav.loader import load_flow
from .token2wav.speech_tokenizer import S3TokenizerV2

SILENCE = 4218
TOKENS_PER_UNIT = 25
CACHE_FRAMES = 8
OVERLAP = CACHE_FRAMES * 480
OUTPUT_RATE = 24000
TAIL_FRAMES = 100


@dataclass
class SynthesisState:
    cache: dict
    noise: torch.Generator
    mel: torch.Tensor | None = None
    source: torch.Tensor | None = None
    speech: torch.Tensor | None = None
    windows: list = field(default_factory=list)
    pending: list = field(default_factory=lambda: [SILENCE] * 3)
    started: bool = False
    finished: bool = False


def _trim(state, prompt_frames, new_frames, stride, lower):
    # The estimator prepends each new block, with its samples in chronological
    # order. Keep a suffix of the oldest retained block, not a raw prefix.
    cache = state.cache
    history = cache["estimator_attention_cache"]
    length = history.shape[4] - prompt_frames
    state.windows.insert(0, new_frames)
    if sum(state.windows) != length:
        raise ValueError("inconsistent estimator window")
    if length <= TAIL_FRAMES:
        return
    used = 0
    for i, width in enumerate(state.windows):
        if used + width >= TAIL_FRAMES:
            keep = TAIL_FRAMES - used
            cache["estimator_attention_cache"] = torch.cat(
                (
                    history[..., :used, :],
                    history[..., used + width - keep : used + width, :],
                    history[..., length:, :],
                ),
                dim=4,
            )
            state.windows = state.windows[:i] + [keep]
            break
        used += width
    conformer = cache["conformer_attention_cache"]
    low = torch.cat(
        (
            conformer[:lower, :, :, : prompt_frames // stride],
            conformer[:lower, :, :, -(TAIL_FRAMES // stride) :],
        ),
        dim=3,
    )
    high = torch.cat(
        (
            conformer[lower:, :, :, :prompt_frames],
            conformer[lower:, :, :, -TAIL_FRAMES:],
        ),
        dim=3,
    )
    cache["conformer_attention_cache"] = torch.cat(
        (low.repeat(1, 1, 1, stride, 1), high), dim=0
    )


class Synthesizer:
    def __init__(self, checkpoint, device, ref):
        from .speaker import reference_features

        self.device = device
        root = checkpoint.root / "assets" / "token2wav"
        self.steps = int(checkpoint.tts["s3_stream_n_timesteps"])
        self.flow = load_flow(root / "flow.yaml")
        flow_state = torch.load(root / "flow.pt", map_location="cpu", weights_only=True)
        self.flow.load_state_dict(
            {
                name.replace(
                    "spk_embed_affine_layer.", "speaker_embedding_projection.", 1
                ): weight
                for name, weight in flow_state.items()
            },
            strict=True,
        )
        self.flow.to(device).eval()
        self.hift = HiFTGenerator()
        hift_state = torch.load(root / "hift.pt", map_location="cpu", weights_only=True)
        self.hift.load_state_dict(
            {n.removeprefix("generator."): v for n, v in hift_state.items()},
            strict=True,
        )
        self.hift.to(device).eval()
        tokenizer = (
            S3TokenizerV2(root / "speech_tokenizer_v2_25hz.onnx").to(device).eval()
        )
        self.weights = {
            "flow": len(flow_state),
            "hift": len(hift_state),
            "s3": len(tokenizer.state_dict()),
        }
        self.window = torch.hamming_window(2 * OVERLAP, periodic=False, device=device)
        self.lookahead = self.flow.pre_lookahead_len
        features, speaker, prompt_mel = reference_features(ref, root, device)
        lengths = torch.tensor([features.shape[2]], device=device, dtype=torch.int32)
        codes, _ = tokenizer(features, lengths)
        self.prompt_codes = codes
        self.fsq_basis = tokenizer.quantizer.codebook.basis
        if self.fsq_basis.device != self.device:
            raise RuntimeError("misplaced FSQ basis")
        self.speaker = speaker
        self.devices = {
            "s3": str(codes.device),
            "speaker": str(speaker.device),
            "prompt_mel": str(prompt_mel.device),
            "flow": str(next(self.flow.parameters()).device),
            "hift": str(next(self.hift.parameters()).device),
        }
        if any(v != str(device) for v in self.devices.values()):
            raise RuntimeError(f"misplaced vocoder component {self.devices}")
        self.prompt_frames = codes.shape[1] * self.flow.up_rate
        prompt_mel = F.pad(
            prompt_mel,
            (0, 0, 0, self.prompt_frames - prompt_mel.shape[1]),
            mode="replicate",
        )
        self.base = self.flow.setup_cache(
            F.pad(codes, (0, self.lookahead), value=SILENCE),
            prompt_mel,
            speaker,
            n_timesteps=self.steps,
        )

    def open(self, seed=123):
        generator = torch.Generator(device=self.device).manual_seed(seed)
        # advance() allocates its own attention window before writing the new rows.
        return SynthesisState(
            cache={k: v.clone() for k, v in self.base.items()}, noise=generator
        )

    def decode(self, state, tokens, final):
        t = torch.tensor([tokens], dtype=torch.int32, device=self.device)
        mel, state.cache = self.flow.advance(
            t, self.speaker, state.cache, final, self.steps
        )
        _trim(
            state,
            self.prompt_frames,
            mel.shape[-1],
            self.flow.up_rate,
            len(self.flow.encoder.encoders),
        )
        if state.mel is not None:
            mel = torch.cat((state.mel, mel), dim=-1)
        self.hift.noise_generator = state.noise
        speech, source = self.hift(mel.float(), state.source)
        if speech.device != self.device or source.device != self.device:
            raise RuntimeError("waveform left the model device")
        if state.speech is not None:
            n = min(OVERLAP, speech.size(-1), state.speech.size(-1))
            speech[:, :n] = (
                speech[:, :n] * self.window[:n]
                + state.speech[:, -n:] * self.window[OVERLAP : OVERLAP + n]
            )
        state.mel = mel[..., -CACHE_FRAMES:].clone()
        state.source = source[..., -OVERLAP:].clone()
        state.speech = speech[..., -OVERLAP:].clone()
        return speech[0] if final else speech[0, :-OVERLAP]

    def push(self, state, tokens, *, final=False):
        """Yield each chunk as soon as the flow window is available."""
        if state.finished:
            raise RuntimeError("closed synthesis turn")
        if any(not 0 <= i < self.flow.vocab_size for i in tokens):
            raise ValueError("invalid codec token")
        first = not state.started
        state.started |= bool(tokens)
        state.pending.extend(tokens)
        window = TOKENS_PER_UNIT + self.lookahead
        least = self.lookahead + 5 if first else window
        while len(state.pending) >= least:
            batch = state.pending[:window]
            del state.pending[: len(batch) - self.lookahead]
            yield self.decode(state, batch, False)
        if final:
            if state.started and state.pending:
                yield self.decode(state, state.pending, True)
            state.pending.clear()
            state.finished = True
