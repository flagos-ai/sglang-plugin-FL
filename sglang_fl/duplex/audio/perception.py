# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Streaming 16 kHz Whisper input with the publisher's convolution context."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers.audio_utils import mel_filter_bank

from .projection import MultiModalProjector, fuse_qkv
from .whisper import MiniCPMWhisperEncoder

INPUT_RATE = 16000
UNIT_SAMPLES = INPUT_RATE
HOP = 160
UNIT_FRAMES = UNIT_SAMPLES // HOP
CONTEXT = 2
# The first 1,035 ms reservoir is aligned down to 1,030 ms, leaving 5 ms.
START_PADDING = 560
FIRST_WINDOW = 16480


class Spectrum(nn.Module):
    """Real-valued Fourier projection for runtimes without complex FFT kernels."""

    def __init__(self, size, device, *, periodic=True):
        super().__init__()
        angles = (
            (2 * np.pi / size)
            * np.arange(size // 2 + 1)[:, None]
            * np.arange(size)[None, :]
        )
        w = np.hanning(size + int(periodic))[:size]
        self.size = size
        self.register_buffer(
            "kernel",
            torch.as_tensor(
                np.concatenate([np.cos(angles), -np.sin(angles)]) * w,
                device=device,
                dtype=torch.float32,
            ),
        )

    def power(self, waveform, hop, pad):
        padded = F.pad(waveform, (pad, pad), mode="reflect") if pad else waveform
        return self.frames(padded.unfold(-1, self.size, hop))

    def frames(self, x):
        spec = F.linear(x.contiguous(), self.kernel)
        a, b = spec.chunk(2, dim=-1)
        return a.square() + b.square()


def mel_weights(size, rate, bins, device):
    weights = mel_filter_bank(
        num_frequency_bins=size // 2 + 1,
        num_mel_filters=bins,
        min_frequency=0.0,
        max_frequency=8000.0,
        sampling_rate=rate,
        norm="slaney",
        mel_scale="slaney",
    )
    return torch.as_tensor(weights, dtype=torch.float32, device=device).contiguous()


class WhisperMel(nn.Module):
    def __init__(self, device, bins=80):
        super().__init__()
        self.stft = Spectrum(400, device)
        self.register_buffer("filters", mel_weights(400, INPUT_RATE, bins, device))

    def raw(self, wave):
        power = self.stft.power(wave, HOP, 200)
        return (power[:, :-1] @ self.filters).clamp_min_(1e-10).log10_().transpose(1, 2)

    def forward(self, wave):
        raw = self.raw(wave)
        return (torch.maximum(raw, raw.amax(dim=(1, 2), keepdim=True) - 8) + 4) / 4


@dataclass
class AudioState:
    samples: torch.Tensor | None = None
    remainder: torch.Tensor | None = None
    maxima: torch.Tensor | None = None
    core: int = 0
    kv: torch.Tensor | None = None
    frames: int = 0
    resets: int = 0

    def prepare(self, wave, mel):
        if wave.ndim != 1 or len(wave) != UNIT_SAMPLES:
            raise ValueError("expected one second of mono 16 kHz audio")
        if self.samples is None:
            reservoir = F.pad(wave, (START_PADDING, 0))
            self.samples = reservoir[:FIRST_WINDOW].clone()
            self.remainder = reservoir[FIRST_WINDOW:].clone()
            self.maxima = wave.new_zeros(31 * UNIT_FRAMES)
        else:
            reservoir = torch.cat((self.remainder, wave))
            self.samples = torch.cat((self.samples, reservoir[:UNIT_SAMPLES]))
            self.remainder = reservoir[UNIT_SAMPLES:].clone()
        if self.samples.numel() >= 30 * INPUT_RATE:
            self.samples = self.samples[10 * INPUT_RATE :].clone()
            self.core -= 10 * UNIT_FRAMES
            self.maxima = torch.roll(self.maxima, -10 * UNIT_FRAMES)
            self.maxima[:2] = mel.raw(self.samples[None, :640])[0, :, :2].amax(0)
        begin = max(0, self.core - 2 * CONTEXT)
        left = max(0, self.core - CONTEXT)
        right = self.core + UNIT_FRAMES + CONTEXT
        features = mel.raw(self.samples[None, begin * HOP :])[0, :, left - begin :]
        count = self.samples.numel() // HOP
        self.maxima[left:count] = features.amax(dim=0)
        threshold = (
            features.new_tensor(-10.0)
            if count < 500
            else self.maxima[:count].amax() - 8
        )
        output = (torch.maximum(features[:, : right - left], threshold) + 4) / 4
        prefix = self.core - left
        self.core += UNIT_FRAMES
        return output[None], prefix


class Perception(nn.Module):
    def __init__(self, checkpoint, device, dtype):
        super().__init__()
        self.device = device
        self.dtype = dtype
        c = checkpoint.config
        self.cfg = cfg = SimpleNamespace(**c["audio_config"])
        self.mel = WhisperMel(device, cfg.num_mel_bins)
        self.pool = int(c["audio_pool_step"])
        self.apm = MiniCPMWhisperEncoder(cfg)
        self.projection = MultiModalProjector(cfg.d_model, c["hidden_size"])
        encoder = {k[4:]: w for k, w in checkpoint.tensors("apm.")}
        self.apm.load_state_dict(fuse_qkv(encoder), strict=True, assign=True)
        self.apm.to(device=device, dtype=dtype)
        projector = {
            k.split(".", 1)[1]: w
            for k, w in checkpoint.tensors("audio_projection_layer.")
        }
        self.projection.load_state_dict(projector, strict=True, assign=True)
        self.projection.to(device=device, dtype=dtype)
        self.weight_counts = {
            "apm": len(encoder),
            "audio_projection_layer": len(projector),
        }
        self.eval()

    def project(self, states):
        x = self.projection(states).transpose(1, 2)
        return (
            F.avg_pool1d(x, self.pool, stride=self.pool).transpose(1, 2)[0].contiguous()
        )

    def reference(self, audio):
        features = self.mel(audio.reshape(1, -1))
        index = torch.arange((features.shape[-1] + 1) // 2, device=self.device)
        mask = index[None, :] < (index[:, None] // 50 + 1) * 50
        x = self.apm(features, mask[None, None])
        return self.project(x)

    def stream(self, state, audio):
        """Append exactly 50 attention rows and return 10 thinker embeddings."""
        wave = torch.as_tensor(audio, dtype=torch.float32, device=self.device)
        mels, prefix = state.prepare(wave, self.mel)
        n = UNIT_FRAMES // 2
        cfg = self.cfg
        if state.frames + (mels.shape[-1] + 1) // 2 >= cfg.max_source_positions:
            state.frames = 0
            state.resets += 1
            if state.kv is not None:
                state.kv.zero_()
        if state.kv is None:
            heads = cfg.encoder_attention_heads
            # Vectorized SDPA can fetch masked tail lanes of a strided KV
            # view. Uninitialized NaNs there poisoned even frame zero on MP31.
            state.kv = torch.zeros(
                cfg.encoder_layers,
                2,
                1,
                heads,
                cfg.max_source_positions,
                cfg.d_model // heads,
                device=self.device,
                dtype=self.dtype,
            )
        end = state.frames + n
        kv = state.kv[:, :, :, :, :end, :]
        positions = torch.arange(state.frames, end, device=self.device)[None]
        # A single stream contains no padding. Every query sees past and current rows.
        x = self.apm(
            mels,
            None,
            kv,
            positions,
            prefix_extra_frames=prefix,
            suffix_extra_frames=CONTEXT,
        )
        state.frames = end
        return self.project(x)
