# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


"""One RGB frame per audio unit using SRT's MiniCPM-V 4.7 vision stack."""

from __future__ import annotations

from math import sqrt

import numpy as np
import torch
from torch import nn


def pack_frame(rgb):
    from PIL import Image

    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("expected HWC RGB8")
    height, width = rgb.shape[:2]
    if not min(height, width) or max(width, height) > 8 * min(width, height):
        raise ValueError("invalid frame geometry")
    ratio = width / height
    h = int(448 / sqrt(ratio))
    w = int(h * ratio)
    rows, cols = (4 * max(1, round(side / 56)) for side in (h, w))
    image = Image.fromarray(rgb).resize(
        (cols * 14, rows * 14), Image.Resampling.BICUBIC
    )
    x = (
        torch.from_numpy(np.array(image, copy=True))
        .float()
        .div_(255)
        .sub_(0.5)
        .div_(0.5)
    )
    return (
        x.reshape(rows, 14, cols, 14, 3).permute(4, 1, 0, 2, 3).reshape(1, 3, 14, -1),
        rows,
        cols,
    )


def load_vision(module, checkpoint):
    from sglang.srt.model_loader.weight_utils import default_weight_loader

    params = dict(module.named_parameters())
    required = set()
    for key in params:
        if "self_attn.qkv_proj" in key:
            required.update(key.replace("qkv_proj", f"{part}_proj") for part in "qkv")
        else:
            required.add(key.replace("self_attn.proj", "self_attn.out_proj"))
    counts = {"vpm": 0, "resampler": 0}
    for key, value in checkpoint.tensors("vpm.", "resampler."):
        if key not in required:
            raise ValueError(f"unexpected vision weight {key}")
        required.remove(key)
        counts[key.partition(".")[0]] += 1
        name = key.replace("self_attn.out_proj", "self_attn.proj")
        for shard in "qkv":
            field = f"self_attn.{shard}_proj"
            if field in name:
                param = params[name.replace(field, "self_attn.qkv_proj")]
                param.weight_loader(param, value, shard)
                break
        else:
            param = params[name]
            getattr(param, "weight_loader", default_weight_loader)(param, value)
    if required:
        raise ValueError(f"uninitialized vision weights {sorted(required)[:4]}")
    return counts


class FrameEncoder(nn.Module):
    def __init__(self, checkpoint, device):
        super().__init__()
        from sglang.srt.configs.minicpmv4_7 import MiniCPMV4_7Config
        from sglang.srt.model_loader.utils import set_default_torch_dtype
        from sglang.srt.models.minicpmv_vit import (
            MiniCPMV_Merger,
            MiniCPMV_VisionTransformer,
        )

        cfg = checkpoint.config
        if (
            not checkpoint.slotted
            or cfg["downsample_mode"] != "16x"
            or cfg["vision_config"]["patch_size"] != 14
        ):
            raise ValueError("only MiniCPM-o 5 single-frame 16x packing is supported")
        config = MiniCPMV4_7Config(
            text_config=checkpoint._hybrid_config(),
            vision_config=cfg["vision_config"],
            insert_layer_id=cfg["insert_layer_id"],
            downsample_mode=cfg["downsample_mode"],
        )
        with set_default_torch_dtype(torch.bfloat16):
            self.vpm = MiniCPMV_VisionTransformer(config.vision_config, prefix="vpm")
            self.resampler = MiniCPMV_Merger(config, prefix="resampler")
        self.eval().to(device=device, dtype=torch.bfloat16)
        self.counts = load_vision(self, checkpoint)
        self.device = device
        self.width = config.hidden_size

    def forward(self, rgb):
        pixels, rows, cols = pack_frame(rgb)
        values = pixels.to(self.device, dtype=torch.bfloat16)
        mask = torch.ones(1, 1, rows * cols, dtype=torch.bool, device=self.device)
        sizes = torch.tensor([[rows, cols]], dtype=torch.int32)
        features, reduced = self.vpm(
            values, patch_attention_mask=mask, target_sizes=sizes, use_vit_merger=True
        )
        tokens = self.resampler(features, reduced)
        if (
            tokens.shape != (rows * cols // 16, self.width)
            or tokens.device != self.device
        ):
            raise RuntimeError("wrong visual grid, hidden width or device")
        return tokens, rows // 4, cols // 4
