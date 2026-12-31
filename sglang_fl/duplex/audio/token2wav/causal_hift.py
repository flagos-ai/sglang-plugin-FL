# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Bounded single-stream HiFT with a causal source and right-context buffering.

The convolution geometry follows FunAudioLLM/CosyVoice at
06becc8476ae40d1cb9afe8143e7311e650a301c (Apache-2.0). Reuse the FL HiFT
spectrum and residual blocks and keep the causal state on the stream's device.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm

from .hift import HiFTGenerator

HOP = 480
# Left support of all stacked residual convolutions, including the F0 branch.
HISTORY = 48
F0_RIGHT = 3
PRE_RIGHT = 4
ISTFT_RIGHT = 1


class _Conv(nn.Conv1d):
    """Pad only on the causal side, or reserve a known amount of lookahead."""

    def __init__(self, inp, out, width, *, up=1, down=1, dilation=1, right=False):
        super().__init__(inp, out, width, stride=down, dilation=dilation)
        self.up = up
        context = down - 1 if down > 1 else (width - 1) * dilation
        self.pad = (0, context) if right else (context, 0)

    def forward(self, x):
        if self.up != 1:
            x = F.interpolate(x, scale_factor=self.up, mode="nearest")
        return super().forward(F.pad(x, self.pad))


@dataclass
class CausalState:
    mel: torch.Tensor | None = None
    phase: torch.Tensor | None = None
    source: torch.Tensor | None = None
    noise: torch.Tensor | None = None
    emitted: int = 0


class CausalHiFT(HiFTGenerator):
    def __init__(self):
        super().__init__()
        self.conv_pre = weight_norm(_Conv(80, 512, PRE_RIGHT + 1, right=True))
        self.conv_post = weight_norm(_Conv(64, 18, 7))
        for i, (stride, width, down) in enumerate(
            zip(self.upsample_rates, (16, 11, 7), (15, 3, 1))
        ):
            channels = 256 >> i
            self.ups[i] = weight_norm(_Conv(channels * 2, channels, width, up=stride))
            self.source_downs[i] = _Conv(
                18, channels, 2 * down if down > 1 else 1, down=down
            )
        for block in (*self.source_resblocks, *self.resblocks):
            for layers in (block.convs1, block.convs2):
                for i, conv in enumerate(layers):
                    layers[i] = weight_norm(
                        _Conv(
                            conv.in_channels,
                            conv.out_channels,
                            conv.kernel_size[0],
                            dilation=conv.dilation[0],
                        )
                    )
        predictor = self.f0_predictor.condnet
        for i in range(0, len(predictor), 2):
            predictor[i] = weight_norm(
                _Conv(512 if i else 80, 512, 3 if i else F0_RIGHT + 1, right=not i)
            )

    @staticmethod
    def _noise(state, like, count, generator):
        # Draw blocks of constant size so the sequence is independent of packetization.
        noise = state.noise
        while noise is None or noise.shape[1] < count:
            block = torch.rand(
                (1, 50 * HOP, 9),
                device=like.device,
                dtype=like.dtype,
                generator=generator,
            )
            noise = block if noise is None else torch.cat((noise, block), dim=1)
        state.noise = noise[:, count:].clone()
        return noise[:, :count]

    def _excitation(self, state, freq, generator):
        source = self.m_source
        sine = source.l_sin_gen
        # Nearest upsampling of per-frame phase. Preserve the integral across cuts.
        increments = (
            freq[..., None] * sine.harmonic_multipliers / self.sampling_rate
        ).remainder(1)
        phase = increments.cumsum(1)
        if state.phase is not None:
            phase = phase + state.phase
        state.phase = phase[:, -1:].clone()
        tonal = torch.sin(phase * (2 * math.pi * HOP)) * sine.sine_amp
        voiced = sine.f02uv(freq[..., None])
        level = voiced * sine.noise_std + (1 - voiced) * (sine.sine_amp / 3)
        count = freq.shape[1] * HOP
        noise = self._noise(state, tonal, count, generator)
        signal = (tonal * voiced).repeat_interleave(
            HOP, dim=1
        ) + noise * level.repeat_interleave(HOP, dim=1)
        return source.l_tanh(source.l_linear(signal)).transpose(1, 2)

    def render(self, state, mel, generator, final):
        if state.mel is not None:
            mel = torch.cat((state.mel, mel), dim=-1)
        ready = mel.shape[-1] - (0 if final else F0_RIGHT)
        end = ready - (0 if final else PRE_RIGHT + ISTFT_RIGHT)
        if end <= state.emitted:
            state.mel = mel
            return mel.new_empty(0)
        done = 0 if state.source is None else state.source.shape[-1] // HOP
        f0 = self.f0_predictor(mel)[:, done:ready]
        signal = self._excitation(state, f0, generator)
        if state.source is not None:
            signal = torch.cat((state.source, signal), dim=2)
        speech = self.decode(mel[..., :ready], signal)
        chunk = speech[0, state.emitted * HOP : end * HOP]
        # Keep already emitted context for the causal receptive field and
        # independently retain the unstable right edge until the next packet.
        cut = max(0, end - HISTORY)
        state.mel = mel[..., cut:].clone()
        state.source = signal[..., cut * HOP :].clone()
        state.emitted = end - cut
        return chunk
