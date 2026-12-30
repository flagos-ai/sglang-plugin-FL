# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Incremental 25 Hz speech tokens to 24 kHz PCM, with private turn state."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import torch
from torch.nn import functional as F

from .token2wav.causal_hift import CausalHiFT, CausalState
from .token2wav.hift import HiFTGenerator
from .token2wav.loader import load_flow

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
    causal: CausalState | None = None
    samples: int = 0


def fade_junction(wave, position):
    """Apply the per-turn 30 ms cosine notch around the 120 ms silence boundary."""
    center = 3 * OUTPUT_RATE // 25
    radius = 30 * OUTPUT_RATE // 1000
    left = max(0, center - radius - position)
    right = min(wave.numel(), center + radius - position)
    if left < right:
        delta = (
            torch.arange(left, right, device=wave.device, dtype=torch.float32)
            + position
            - center
        )
        wave[left:right].mul_(0.5 - 0.5 * torch.cos(delta * (math.pi / radius)))
    return wave


def _trim(state, prompt_frames, new_frames, stride, lower):
    # The estimator prepends each new block, with its samples in chronological
    # order. Keep a suffix of the oldest retained block, not a raw prefix.
    cache = state.cache
    history = cache["estimator_attention_cache"]
    segmented = isinstance(history, tuple)
    if segmented:
        if history[-1].shape[4] != prompt_frames:
            raise ValueError("inconsistent prompt length")
        length = sum(block.shape[4] for block in history[:-1])
    else:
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
            if segmented:
                # Blocks are newest first; their frames are chronological.
                # Keep a view into just the boundary block, never into scratch.
                retained = (*history[:i], history[i][..., -keep:, :], history[-1])
            else:
                retained = torch.cat(
                    (
                        history[..., :used, :],
                        history[..., used + width - keep : used + width, :],
                        history[..., length:, :],
                    ),
                    dim=4,
                )
            cache["estimator_attention_cache"] = retained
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
        from .token2wav.speech_tokenizer import S3TokenizerV2

        self.device = device
        root = checkpoint.vocoder_dir
        self.causal = checkpoint.slotted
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
        self.hift = CausalHiFT() if self.causal else HiFTGenerator()
        hift_state = torch.load(root / "hift.pt", map_location="cpu", weights_only=True)
        self.hift.load_state_dict(
            {n.removeprefix("generator."): v for n, v in hift_state.items()},
            strict=True,
        )
        if self.causal:
            # Inference-only weights. Materialize normalization once per module.
            from torch.nn.utils import parametrize

            for module in list(self.hift.modules()):
                if parametrize.is_parametrized(module, "weight"):
                    parametrize.remove_parametrizations(module, "weight")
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

    def capture_chunks(self):
        """Capture the initial, second, and steady 50-frame windows only."""
        from .replay import ChunkGraphs

        if not self.causal:
            raise ValueError("a causal vocoder is required")
        self.flow.decoder.cache_schedule(self.steps)
        graphs = ChunkGraphs(self.device)
        self.flow.decoder.chunk_graphs = graphs
        self.hift.chunk_graphs = graphs
        state = self.open()
        codes = self.prompt_codes[0, :TOKENS_PER_UNIT].tolist()
        if len(codes) < TOKENS_PER_UNIT:
            codes.extend([SILENCE] * (TOKENS_PER_UNIT - len(codes)))
        for _ in range(3):
            list(self.push(state, codes))
        graphs.building = False
        graphs.counts.clear()

    def graph_info(self):
        graphs = self.flow.decoder.chunk_graphs
        return graphs.info() if graphs is not None else None

    def open(self, seed=123):
        generator = torch.Generator(device=self.device).manual_seed(seed)
        # advance() allocates its own attention window before writing the new rows.
        return SynthesisState(
            cache={
                k: (v,)
                if self.causal and k == "estimator_attention_cache"
                else v.clone()
                for k, v in self.base.items()
            },
            noise=generator,
            causal=CausalState() if self.causal else None,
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
        if self.causal:
            # The first two mel frames belong to the initial silence prefix.
            # Use the same log floor as the 24 kHz reference features.
            if state.causal.mel is None:
                mel[..., :2].fill_(math.log(1e-5))
            wave = self.hift.render(state.causal, mel.float(), state.noise, final)
            fade_junction(wave, state.samples)
            state.samples += wave.numel()
            return wave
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

    def needed(self, state):
        return TOKENS_PER_UNIT + self.lookahead - len(state.pending)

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
        # Only 4.5 allows an early partial first flush. The 5.0 agent slot
        # policy waits for a full native window except at turn end.
        least = self.lookahead + 5 if first and not self.causal else window
        while len(state.pending) >= least:
            batch = state.pending[:window]
            del state.pending[: len(batch) - self.lookahead]
            wave = self.decode(state, batch, False)
            if wave.numel():
                yield wave
        if final:
            if state.started and state.pending:
                yield self.decode(state, state.pending, True)
            state.pending.clear()
            state.finished = True
