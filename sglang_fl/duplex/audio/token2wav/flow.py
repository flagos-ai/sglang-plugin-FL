# Adapted for FlagOS from sgl-project/sglang-omni at 26735dde6d9b989e65d44aad5996bab3faf469ae.
# Changes: local imports and a single-stream, device-resident inference path.
# Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu, Zhihao Du)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Modifications: retain MiniCPM-o inference only; local imports and typing.
"""Flow for MiniCPM-o."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from .conformer import (
    UpsampleConformerEncoderV2,
)
from .conformer_state import (
    ConformerState,
)
from .dit import DiT, DiTState

FLOW_NOISE_SEED = 123


class CausalConditionalCFM(torch.nn.Module):
    def __init__(self, estimator: DiT, inference_cfg_rate: float = 0.7) -> None:
        super().__init__()
        self.estimator = estimator
        self.chunk_graphs = None
        self.modulations = ()
        self.inference_cfg_rate = inference_cfg_rate
        self.out_channels = estimator.out_channels
        # note (0xtoward): seed locally so vocoding stays repeatable outside the talker process.
        noise_generator = torch.Generator().manual_seed(FLOW_NOISE_SEED)
        self.register_buffer(
            "rand_noise",
            torch.randn([1, self.out_channels, 50 * 600], generator=noise_generator),
            persistent=False,
        )

    def _time_grid(self, like, steps):
        grid = torch.linspace(0, 1, steps + 1, device=like.device, dtype=like.dtype)
        return 1 - torch.cos(grid * 0.5 * torch.pi)

    @torch.inference_mode()
    def cache_schedule(self, steps):
        # Build after loading and moving the frozen parameters. Match the
        # sampler's repeated additions exactly, including their FP rounding.
        grid = self._time_grid(self.rand_noise, steps)
        t = grid[0].expand(2)
        projected = []
        for i in range(steps):
            projected.append(self.estimator.modulation(t))
            t = t + (grid[i + 1] - grid[i])
        self.modulations = tuple(projected)

    @torch.inference_mode()
    def forward_chunk(
        self,
        mu,
        speaker_embeddings,
        mel_conditioning,
        n_timesteps=10,
        temperature=1.0,
        convolution_cache=None,
        attention_window=None,
    ):
        if mu.size(0) != 1 or n_timesteps < 1:
            raise ValueError("expected one stream and positive step count")
        frames = mu.shape[-1]
        blocks = attention_window if isinstance(attention_window, tuple) else None
        if blocks is not None:
            offset = sum(block.shape[4] for block in blocks)
        else:
            offset = (
                0 if attention_window is None else attention_window.shape[4] - frames
            )
        if offset < 0 or offset + frames > self.rand_noise.shape[-1]:
            raise ValueError("invalid flow window")
        x = self.rand_noise[:, :, offset : offset + frames] * temperature
        grid = self._time_grid(mu, n_timesteps)
        cached = (
            len(self.modulations) == n_timesteps and mu.dtype == self.rand_noise.dtype
        )

        def pair(v):
            return torch.cat((v, torch.zeros_like(v)), dim=0)

        mu_pair = pair(mu)
        speaker_pair = pair(speaker_embeddings)
        condition_pair = pair(mel_conditioning)
        next_conv, next_attn = [], []
        if blocks is not None:
            # One scratch window is reused on this stream across diffusion
            # steps. Persist only the newly generated keys and values.
            ref = blocks[-1]
            scratch = ref.new_empty((*ref.shape[1:4], offset + frames, ref.shape[-1]))
            updates = ref.new_empty((*ref.shape[:4], frames, ref.shape[-1]))
        t = grid[0].expand(2)
        for i in range(n_timesteps):
            dt = grid[i + 1] - grid[i]
            if blocks is not None:
                cursor = frames
                for block in blocks:
                    end = cursor + block.shape[4]
                    scratch[..., cursor:end, :].copy_(block[i])
                    cursor = end
                state = DiTState(convolution=convolution_cache[i], attention=scratch)
            elif attention_window is not None:
                state = DiTState(
                    convolution=convolution_cache[i], attention=attention_window[i]
                )
            else:
                state = DiTState()
            args = (torch.cat((x, x)), mu_pair, t, speaker_pair, condition_pair, state)
            if self.chunk_graphs is not None and cached:
                derivative, state = self.chunk_graphs.dit(
                    self.estimator, *args, self.modulations[i]
                )
            elif cached:
                derivative, state = self.estimator.forward_chunk(
                    *args, self.modulations[i]
                )
            else:
                derivative, state = self.estimator.forward_chunk(*args)
            cond, uncond = derivative.chunk(2)
            x = x + dt * (
                (1.0 + self.inference_cfg_rate) * cond
                - self.inference_cfg_rate * uncond
            )
            t = t + dt
            next_conv.append(state.convolution)
            if blocks is not None:
                updates[i].copy_(state.attention[..., :frames, :])
            elif attention_window is None:
                next_attn.append(state.attention)
        if blocks is not None:
            return x, torch.stack(next_conv), (updates, *blocks)
        return (
            x,
            torch.stack(next_conv),
            torch.stack(next_attn) if attention_window is None else attention_window,
        )


class CausalMaskedDiffWithXvec(torch.nn.Module):
    def __init__(
        self,
        encoder: UpsampleConformerEncoderV2,
        decoder: CausalConditionalCFM,
        input_size: int = 512,
        output_size: int = 80,
        spk_embed_dim: int = 192,
        output_type: Literal["mel"] = "mel",
        vocab_size: int = 6561,
    ) -> None:
        super().__init__()
        if output_type != "mel":
            raise ValueError("MiniCPM-o flow output must be mel")
        else:
            pass
        self.input_size = input_size
        self.output_size = output_size
        self.vocab_size = vocab_size
        self.output_type = output_type
        self.pre_lookahead_len = int(encoder.pre_lookahead_layer.pre_lookahead_len)
        self.up_rate = int(encoder.up_layer.stride)
        self.input_embedding = nn.Embedding(vocab_size, input_size)
        self.speaker_embedding_projection = torch.nn.Linear(spk_embed_dim, output_size)
        self.encoder = encoder
        self.encoder_proj = torch.nn.Linear(self.encoder.output_dim, output_size)
        self.decoder = decoder

    @torch.inference_mode()
    def setup_cache(
        self,
        token_ids: torch.Tensor,
        prompt_mel: torch.Tensor,
        speaker_embeddings: torch.Tensor,
        n_timesteps: int = 10,
    ) -> dict[str, torch.Tensor]:
        assert (
            token_ids.shape[1] - self.pre_lookahead_len
        ) * self.up_rate == prompt_mel.shape[1], (token_ids.shape, prompt_mel.shape)
        _, cache = self.inference_chunk(
            token_ids,
            speaker_embeddings,
            n_timesteps=n_timesteps,
            prompt_mel=prompt_mel,
        )
        return cache

    @torch.inference_mode()
    def inference_chunk(
        self,
        token_ids: torch.Tensor,
        speaker_embeddings: torch.Tensor,
        is_last_chunk: bool = False,
        n_timesteps: int = 10,
        prompt_mel: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Start a stream, conditioned on prompt_mel when one is given."""
        speaker_embeddings = F.normalize(speaker_embeddings, dim=1)
        speaker_embeddings = self.speaker_embedding_projection(speaker_embeddings)
        hidden_states, conformer_state = self.encoder.forward_chunk(
            xs=self.input_embedding(token_ids),
            is_last_chunk=is_last_chunk,
            state=ConformerState(),
        )
        conformer_convolution_cache, conformer_attention_cache = (
            conformer_state.to_packed(self.encoder.up_layer.stride)
        )
        hidden_states = self.encoder_proj(hidden_states)
        mel_conditioning = (
            torch.zeros_like(hidden_states) if prompt_mel is None else prompt_mel
        )
        predicted_mel, estimator_convolution_cache, estimator_attention_cache = (
            self.decoder.forward_chunk(
                mu=hidden_states.transpose(1, 2).contiguous(),
                speaker_embeddings=speaker_embeddings,
                mel_conditioning=mel_conditioning.transpose(1, 2).contiguous(),
                n_timesteps=n_timesteps,
                temperature=1.0,
            )
        )
        return predicted_mel, {
            "conformer_convolution_cache": conformer_convolution_cache,
            "conformer_attention_cache": conformer_attention_cache,
            "estimator_convolution_cache": estimator_convolution_cache,
            "estimator_attention_cache": estimator_attention_cache,
        }

    @torch.inference_mode()
    def advance(self, tokens, speaker, cache, final, n_timesteps):
        speaker = self.speaker_embedding_projection(F.normalize(speaker, dim=1))
        state = ConformerState.from_packed(
            cache["conformer_convolution_cache"],
            cache["conformer_attention_cache"],
            len(self.encoder.encoders),
            self.up_rate,
        )
        hidden, state = self.encoder.forward_chunk(
            xs=self.input_embedding(tokens), is_last_chunk=final, state=state
        )
        cc, ca = state.to_packed(self.up_rate)
        mu = self.encoder_proj(hidden).transpose(1, 2).contiguous()
        history = cache["estimator_attention_cache"]
        window = (
            history
            if isinstance(history, tuple)
            else F.pad(history, (0, 0, mu.shape[-1], 0))
        )
        mel, ec, ea = self.decoder.forward_chunk(
            mu=mu,
            speaker_embeddings=speaker,
            mel_conditioning=torch.zeros_like(mu),
            n_timesteps=n_timesteps,
            convolution_cache=cache["estimator_convolution_cache"],
            attention_window=window,
        )
        return mel, dict(
            conformer_convolution_cache=cc,
            conformer_attention_cache=ca,
            estimator_convolution_cache=ec,
            estimator_attention_cache=ea,
        )
