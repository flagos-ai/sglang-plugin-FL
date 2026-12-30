# Adapted for FlagOS from sgl-project/sglang-omni at 26735dde6d9b989e65d44aad5996bab3faf469ae.
# Changes: local imports and a single-stream, device-resident inference path.
# SPDX-License-Identifier: Apache-2.0
# Modifications: retain MiniCPM-o inference only; local imports and typing.
"""Dit for MiniCPM-o."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import pack, repeat

from .causal_conv import (
    CausalConv1d,
    ConvState,
)
from .conformer_state import (
    AttentionState,
)

TIMESTEP_MAX_PERIOD = 10000


def _project(layer, x):
    """Preserve activation dtype across a packed inference projection."""
    if layer.weight.dtype == x.dtype:
        return layer(x)
    return layer(x.to(layer.weight.dtype)).to(x.dtype)


class MLP(torch.nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int | None = None,
        out_features: int | None = None,
        act_layer: Callable[[], nn.Module] = nn.GELU,
        norm_layer: Callable[[int], nn.Module] | None = None,
        bias: bool = True,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        hidden_features = hidden_features or in_features
        out_features = out_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop)
        self.norm = (
            norm_layer(hidden_features) if norm_layer is not None else nn.Identity()
        )
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _project(self.fc1, x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.norm(x)
        x = _project(self.fc2, x)
        x = self.drop2(x)
        return x


class Attention(torch.nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        head_dim: int = 64,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        norm_layer: Callable[[int], nn.Module] = nn.LayerNorm,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.inner_dim = num_heads * head_dim
        self.to_q = nn.Linear(dim, self.inner_dim, bias=qkv_bias)
        self.to_k = nn.Linear(dim, self.inner_dim, bias=qkv_bias)
        self.to_v = nn.Linear(dim, self.inner_dim, bias=qkv_bias)
        self.register_buffer("fused_qkv_weight", None, persistent=False)
        self.register_buffer("fused_qkv_bias", None, persistent=False)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)
        self.proj = nn.Linear(self.inner_dim, dim)

    @torch.inference_mode(False)
    def enable_fused_qkv(self) -> None:
        """Pack projections on their final device and share the backing storage."""
        if self.fused_qkv_weight is not None:
            return
        else:
            pass
        projections = (self.to_q, self.to_k, self.to_v)
        self.fused_qkv_weight = torch.cat(
            [projection.weight.detach() for projection in projections], dim=0
        )
        for projection, weight in zip(
            projections, self.fused_qkv_weight.split(self.inner_dim), strict=True
        ):
            projection.weight = nn.Parameter(weight, requires_grad=False)
        if self.to_q.bias is not None:
            self.fused_qkv_bias = torch.cat(
                [projection.bias.detach() for projection in projections], dim=0
            )
            for projection, bias in zip(
                projections, self.fused_qkv_bias.split(self.inner_dim), strict=True
            ):
                projection.bias = nn.Parameter(bias, requires_grad=False)
        else:
            pass

    def to_heads(self, ts: torch.Tensor) -> torch.Tensor:
        b, t, c = ts.shape
        ts = ts.reshape(b, t, self.num_heads, c // self.num_heads)
        ts = ts.transpose(1, 2)
        return ts

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None,
        state: AttentionState | None = None,
        window: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, AttentionState | None]:
        """A window holds keys and values over [new frames, history] with the history already written; the new keys and values are written into its leading frames in place."""
        b, t, c = x.shape
        if self.fused_qkv_weight is not None and (
            window is not None or state is not None
        ):
            w = self.fused_qkv_weight
            packed = F.linear(x.to(w.dtype), w, self.fused_qkv_bias)
            q, k, v = packed.to(x.dtype).split(self.inner_dim, dim=-1)
        else:
            q = _project(self.to_q, x)
            k = _project(self.to_k, x)
            v = _project(self.to_v, x)
        q = self.to_heads(q)
        k = self.to_heads(k)
        v = self.to_heads(v)
        # note (0xtoward): LayerNorm returns float32 under autocast; casting back keeps the streaming key/value history in the flow's dtype, as forward_packed does.
        q = self.q_norm(q).to(v.dtype)
        k = self.k_norm(k).to(v.dtype)
        if window is not None:
            window[:, :, :t, : self.head_dim].copy_(k)
            window[:, :, :t, self.head_dim :].copy_(v)
            k, v = window.chunk(2, dim=-1)
            next_state = None
        elif state is not None:
            if state.history is not None:
                previous_key, previous_value = state.history.chunk(2, dim=-1)
                k = torch.cat((k, previous_key), dim=2)
                v = torch.cat((v, previous_value), dim=2)
            else:
                pass
            next_state = AttentionState(history=torch.cat((k, v), dim=-1))
        else:
            next_state = None
        if attn_mask is not None:
            attn_mask = attn_mask.unsqueeze(1)
        else:
            pass
        x = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.attn_drop.p if self.training else 0.0,
        )
        x = x.transpose(1, 2).reshape(b, t, -1)
        x = _project(self.proj, x)
        x = self.proj_drop(x)
        return x, next_state


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale) + shift


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size
        self.scale = 1000
        half = frequency_embedding_size // 2
        # note (MayDomine): autocast timesteps can remain FP32 with FP16 weights.
        # note (goldenfox2025): key by (device, dtype) so mixed-dtype calls never overwrite a tensor captured by CUDA graphs.
        self.frequencies = torch.exp(
            -math.log(TIMESTEP_MAX_PERIOD) * torch.arange(half) / half
        )
        self.frequency_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        cache_key = (t.device, t.dtype)
        frequencies = self.frequency_cache.get(cache_key)
        if frequencies is None:
            frequencies = self.frequencies.to(t)
            self.frequency_cache[cache_key] = frequencies
        else:
            pass
        angles = (t * self.scale)[:, None] * frequencies[None]
        embedding = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)
        if self.frequency_embedding_size % 2:
            embedding = torch.cat(
                [embedding, torch.zeros_like(embedding[:, :1])], dim=-1
            )
        else:
            pass
        return self.mlp(embedding)


class Transpose(torch.nn.Module):
    def __init__(self, dim0: int, dim1: int) -> None:
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.transpose(x, self.dim0, self.dim1)
        return x


@dataclass(frozen=True, kw_only=True)
class ConvBlockState:
    first: ConvState = field(default_factory=ConvState)
    second: ConvState = field(default_factory=ConvState)


@dataclass(frozen=True, kw_only=True)
class DiTState:
    """Per-block states stacked along the first axis; empty fields start a stream."""

    convolution: torch.Tensor | None = None
    attention: torch.Tensor | None = None
    attention_mask: torch.Tensor | None = None
    valid_frame_counts: torch.Tensor | None = None


class CausalConvBlock(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int = 3
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.block = torch.nn.Sequential(
            Transpose(1, 2),
            CausalConv1d(in_channels, out_channels, kernel_size),
            Transpose(1, 2),
            nn.LayerNorm(out_channels),
            nn.Mish(),
            Transpose(1, 2),
            CausalConv1d(out_channels, out_channels, kernel_size),
            Transpose(1, 2),
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        state: ConvBlockState | None = None,
    ) -> tuple[torch.Tensor, ConvBlockState | None]:
        if mask is not None:
            x = x * mask
        else:
            pass
        previous = iter(
            (state.first, state.second) if state is not None else (None, None)
        )
        histories: list[ConvState] = []
        for module in self.block:
            if isinstance(module, CausalConv1d):
                x, history = module(x, next(previous))
                if history is not None:
                    histories.append(history)
                else:
                    pass
            else:
                x = module(x)
        next_state = (
            ConvBlockState(first=histories[0], second=histories[1])
            if state is not None
            else None
        )
        if mask is not None:
            x = x * mask
        else:
            pass
        return x, next_state


class DiTBlock(nn.Module):
    def __init__(
        self, hidden_size: int, num_heads: int, head_dim: int, mlp_ratio: float = 4.0
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-06)
        self.attn = Attention(
            hidden_size,
            num_heads=num_heads,
            head_dim=head_dim,
            qkv_bias=True,
            qk_norm=True,
        )
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-06)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)

        def approx_gelu():
            return nn.GELU(approximate="tanh")

        self.mlp = MLP(
            in_features=hidden_size,
            hidden_features=mlp_hidden_dim,
            act_layer=approx_gelu,
            drop=0,
        )
        self.norm3 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-06)
        self.conv = CausalConvBlock(
            in_channels=hidden_size, out_channels=hidden_size, kernel_size=3
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_size, 9 * hidden_size, bias=True)
        )

    @torch.no_grad()
    def prepare_projections(self, mode):
        """Pack once on the target device, after FP32 prompt setup and before capture."""
        if mode != "fused" or self.training:
            raise ValueError("expected an inference projection mode")
        if self.attn.fused_qkv_weight is not None:
            raise RuntimeError("DiT projections already packed")
        self.attn.enable_fused_qkv()

    def forward(
        self,
        x: torch.Tensor,
        timestep_embedding: torch.Tensor | None,
        attn_mask: torch.Tensor | None,
        convolution_state: ConvBlockState | None = None,
        attention_state: AttentionState | None = None,
        attention_window: torch.Tensor | None = None,
        modulation: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ConvBlockState | None, AttentionState | None]:
        if modulation is None:
            modulation = self.adaLN_modulation(timestep_embedding)
        (
            shift_msa,
            scale_msa,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
            shift_conv,
            scale_conv,
            gate_conv,
        ) = modulation.chunk(9, dim=-1)
        attention, next_attention_state = self.attn(
            modulate(self.norm1(x), shift_msa, scale_msa),
            attn_mask,
            attention_state,
            attention_window,
        )
        x = x + gate_msa * attention
        convolution, next_convolution_state = self.conv(
            modulate(self.norm3(x), shift_conv, scale_conv), state=convolution_state
        )
        x = x + gate_conv * convolution
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x, next_convolution_state, next_attention_state


class FinalLayer(nn.Module):
    def __init__(self, hidden_size: int, out_channels: int) -> None:
        super().__init__()
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-06)
        self.linear = nn.Linear(hidden_size, out_channels, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        timestep_embedding: torch.Tensor | None,
        modulation: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if modulation is None:
            modulation = self.adaLN_modulation(timestep_embedding)
        shift, scale = modulation.chunk(2, dim=-1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class DiT(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        mlp_ratio: float = 4.0,
        depth: int = 28,
        num_heads: int = 8,
        head_dim: int = 64,
        hidden_size: int = 256,
        enable_variable_length: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.enable_variable_length = enable_variable_length
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.in_proj = nn.Linear(in_channels, hidden_size)
        self.blocks = nn.ModuleList(
            [
                DiTBlock(hidden_size, num_heads, head_dim, mlp_ratio=mlp_ratio)
                for _ in range(depth)
            ]
        )
        self.final_layer = FinalLayer(hidden_size, self.out_channels)
        self.initialize_weights()

    def initialize_weights(self) -> None:
        def initialize_linear(module: nn.Module) -> None:
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
                else:
                    pass
            else:
                pass

        self.apply(initialize_linear)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def prepare_inputs(
        self,
        x: torch.Tensor,
        mu: torch.Tensor,
        t: torch.Tensor,
        speaker_embeddings: torch.Tensor | None = None,
        mel_conditioning: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self.pack_inputs(x, mu, speaker_embeddings, mel_conditioning),
            self.t_embedder(t).unsqueeze(1),
        )

    def pack_inputs(
        self,
        x: torch.Tensor,
        mu: torch.Tensor,
        speaker_embeddings: torch.Tensor | None,
        mel_conditioning: torch.Tensor | None,
    ) -> torch.Tensor:
        x = pack([x, mu], "b * t")[0]
        if speaker_embeddings is not None:
            speaker_embeddings = repeat(
                speaker_embeddings, "b c -> b c t", t=x.shape[-1]
            )
            x = pack([x, speaker_embeddings], "b * t")[0]
        else:
            pass
        if mel_conditioning is not None:
            x = pack([x, mel_conditioning], "b * t")[0]
        else:
            pass
        return x.transpose(1, 2)

    def modulation(self, t):
        """Time-only projections for a fixed schedule, in the inference dtype."""
        embedded = self.t_embedder(t).unsqueeze(1)
        layers = torch.stack(
            [block.adaLN_modulation(embedded) for block in self.blocks]
        )
        return layers, self.final_layer.adaLN_modulation(embedded)

    def forward_chunk(
        self,
        x: torch.Tensor,
        mu: torch.Tensor,
        t: torch.Tensor,
        speaker_embeddings: torch.Tensor,
        mel_conditioning: torch.Tensor,
        state: DiTState,
        modulation: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, DiTState]:
        """Run one chunk against the streams' histories, masked only for ragged rows."""
        timestep_embedding = (
            self.t_embedder(t).unsqueeze(1) if modulation is None else None
        )
        x = self.in_proj(self.pack_inputs(x, mu, speaker_embeddings, mel_conditioning))
        next_convolution: list[torch.Tensor] = []
        next_attention: list[torch.Tensor] = []
        for index, block in enumerate(self.blocks):
            if state.attention is not None:
                assert state.convolution is not None
                first, second = state.convolution[index].split(
                    (block.conv.in_channels, block.conv.out_channels), dim=1
                )
                convolution_state = ConvBlockState(
                    first=ConvState(
                        history=first, valid_frame_counts=state.valid_frame_counts
                    ),
                    second=ConvState(
                        history=second, valid_frame_counts=state.valid_frame_counts
                    ),
                )
                x, convolution_state, _ = block(
                    x,
                    timestep_embedding,
                    state.attention_mask,
                    convolution_state,
                    None,
                    state.attention[index],
                    modulation=modulation[0][index] if modulation is not None else None,
                )
            else:
                x, convolution_state, attention_state = block(
                    x,
                    timestep_embedding,
                    state.attention_mask,
                    ConvBlockState(),
                    AttentionState(),
                    modulation=modulation[0][index] if modulation is not None else None,
                )
                assert attention_state is not None
                assert attention_state.history is not None
                next_attention.append(attention_state.history)
            assert convolution_state is not None
            assert (
                convolution_state.first.history is not None
                and convolution_state.second.history is not None
            )
            next_convolution.append(
                torch.cat(
                    (convolution_state.first.history, convolution_state.second.history),
                    dim=1,
                )
            )
        x = self.final_layer(
            x, timestep_embedding, modulation[1] if modulation is not None else None
        ).transpose(1, 2)
        if state.attention is not None:
            next_attention_window = state.attention
        else:
            next_attention_window = torch.stack(next_attention)
        return x, DiTState(
            convolution=torch.stack(next_convolution),
            attention=next_attention_window,
        )
