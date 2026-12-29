# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Fixed CAMPPlus speaker network and S3 reference features on the model device."""

from __future__ import annotations

import math

import numpy as np
import onnx
import torch
from torch.nn import functional as F

from .perception import Spectrum, WhisperMel, mel_weights


def _speaker_layers(path, device):
    # Parse published weights only. No ONNX provider is involved in serving.
    model = onnx.load(path, load_external_data=False)
    graph = model.graph
    weights = {v.name: v for v in graph.initializer}
    for node in graph.node:
        if node.op_type == "Constant":
            weights[node.output[0]] = node.attribute[0].t
    layers = []
    for node in graph.node:
        if node.op_type not in ("Conv", "BatchNormalization"):
            continue
        params = [
            torch.from_numpy(onnx.numpy_helper.to_array(weights[name]).copy()).to(
                device
            )
            for name in node.input[1:]
        ]
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        layers.append((node.name, node.op_type, params, attrs))
    if len(layers) != 281:
        raise ValueError("unknown CAMPPlus checkpoint layout")
    return iter(layers)


def campplus(frames, path):
    """The published CAMPPlus frontend, 12/24/16 dense layers, and statistics head."""
    layers = _speaker_layers(path, frames.device)

    def conv(x):
        name, op, params, attrs = next(layers)
        if op != "Conv" or x.ndim != params[0].ndim:
            raise ValueError(f"unexpected CAMPPlus layer {name}")
        fn = F.conv1d if x.ndim == 3 else F.conv2d
        return fn(
            x,
            *params,
            stride=tuple(attrs["strides"]),
            padding=tuple(attrs["pads"][: x.ndim - 2]),
            dilation=tuple(attrs["dilations"]),
            groups=attrs["group"],
        )

    def norm(x):
        name, op, params, attrs = next(layers)
        if op != "BatchNormalization":
            raise ValueError(f"expected batch normalization at {name}")
        scale, bias, mean, var = params
        return F.batch_norm(
            x, mean, var, scale, bias, training=False, eps=attrs["epsilon"]
        )

    x = F.relu(conv(frames.transpose(1, 2).unsqueeze(1)))
    for _ in range(2):
        for j in range(2):
            residual = conv(F.relu(conv(x)))
            x = F.relu(residual + (conv(x) if j == 0 else x))
    x = F.relu(conv(x)).flatten(1, 2)
    x = F.relu(conv(x))
    for count in (12, 24, 16):
        for _ in range(count):
            y = F.relu(conv(F.relu(norm(x))))
            local = conv(y)
            seg = F.avg_pool1d(y, 100, 100, ceil_mode=True, count_include_pad=False)
            context = seg.repeat_interleave(100, dim=-1)[..., : y.shape[-1]] + y.mean(
                -1, keepdim=True
            )
            gates = torch.sigmoid(conv(F.relu(conv(context))))
            x = torch.cat((x, local * gates), dim=1)
        x = conv(F.relu(norm(x)))
    x = F.relu(x)
    avg = x.mean(-1)
    std = (((x - avg.unsqueeze(-1)) ** 2).sum(-1) / (x.shape[-1] - 1)).sqrt()
    x = norm(conv(torch.cat((avg, std), dim=1).unsqueeze(-1)).squeeze(-1))
    if (
        next(layers, None) is not None
        or x.shape != (1, 192)
        or x.device != frames.device
    ):
        raise RuntimeError("invalid CAMPPlus result")
    return x


def kaldi_features(wave):
    """16 kHz snipped Kaldi fbank, 25 ms Povey window and no dithering."""
    device = wave.device
    frames = wave.unfold(-1, 400, 160)
    frames = frames - frames.mean(-1, keepdim=True)
    frames = frames - 0.97 * torch.cat((frames[..., :1], frames[..., :-1]), dim=-1)
    window = torch.hann_window(400, periodic=False, device=device).pow(0.85)
    frames = frames * window
    freqs = np.arange(257) * 16000 / 512
    edges = np.linspace(np.log1p(20 / 700), np.log1p(8000 / 700), 82)
    mel = np.log1p(freqs[:, None] / 700)
    weights = np.maximum(
        0,
        np.minimum(
            (mel - edges[:-2]) / (edges[1:-1] - edges[:-2]),
            (edges[2:] - mel) / (edges[2:] - edges[1:-1]),
        ),
    )
    filters = torch.as_tensor(weights, device=device, dtype=torch.float32)
    angles = 2 * np.pi / 512 * np.arange(257)[:, None] * np.arange(400)
    kernel = torch.as_tensor(
        np.concatenate((np.cos(angles), -np.sin(angles))),
        device=device,
        dtype=torch.float32,
    )
    real, imag = F.linear(frames, kernel).chunk(2, dim=-1)
    banks = (
        ((real.square() + imag.square()) @ filters)
        .clamp_min_(torch.finfo(torch.float32).eps)
        .log()
    )
    return banks - banks.mean(1, keepdim=True)


def resample_reference(wave):
    """Windowed sinc 16 to 24 kHz resampling for the speaker reference."""
    rate = 2 * 0.99
    width = math.ceil(6 * 2 / rate)
    grid = np.arange(-width, width + 2)[None, :] / 2 - np.arange(3)[:, None] / 3
    time = np.clip(grid * rate, -6, 6)
    filt = np.sinc(time) * (np.cos(time * np.pi / 12) ** 2) * rate / 2
    kernel = torch.as_tensor(filt, dtype=wave.dtype, device=wave.device)[:, None]
    padded = F.pad(wave[:, None], (width, width + 2))
    out = F.conv1d(padded, kernel, stride=2)
    return out.transpose(1, 2).reshape(wave.shape[0], -1)[
        :, : math.ceil(1.5 * wave.shape[1])
    ]


def reference_features(ref, root, device):
    wave = ref.to(device, dtype=torch.float32).reshape(1, -1)
    features = WhisperMel(device, 128)(wave)
    speaker = campplus(kaldi_features(wave), root / "campplus.onnx")
    high = resample_reference(wave)
    spec = Spectrum(1920, device).power(high, 480, 720)
    mel = (
        ((spec + 1e-9).sqrt() @ mel_weights(1920, 24000, 80, device))
        .clamp_min_(1e-5)
        .log()
    )
    return features, speaker, mel
