# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Audio components shared by the fixed duplex pipeline."""

from __future__ import annotations

import hashlib
import logging
from time import perf_counter

import numpy as np
import soundfile as sf
import torch

from .perception import AudioState, INPUT_RATE, Perception

logger = logging.getLogger(__name__)


def read_reference(checkpoint, device):
    filename = "ref_audio_zh.wav" if checkpoint.slotted else "HT_ref_audio.wav"
    data, rate = sf.read(
        checkpoint.root / "assets" / filename, dtype="float32", always_2d=True
    )
    if rate != INPUT_RATE or data.shape[1] != 1:
        raise ValueError("expected the 16 kHz mono publisher reference")
    return torch.from_numpy(data[:, 0].copy()).to(device)


def verify_audio(checkpoint, device, report=None):
    """No text, no external service. Reconstruct the publisher's own audio codes."""
    from .synthesis import Synthesizer, OUTPUT_RATE
    from .speaker import kaldi_features

    device = torch.device(device)
    xp = torch.get_device_module(device)
    begin = perf_counter()
    reference = read_reference(checkpoint, device)
    encoder = Perception(checkpoint, device, torch.bfloat16)
    prefix = encoder.reference(reference)
    state = AudioState()
    features = []
    for offset in range(0, 3 * INPUT_RATE, INPUT_RATE):
        piece = encoder.stream(state, reference[offset : offset + INPUT_RATE])
        if (
            piece.shape != (10, checkpoint.config["hidden_size"])
            or piece.device != device
        ):
            raise RuntimeError("invalid streaming Whisper features")
        features.append(piece)
    repeated = encoder.stream(AudioState(), reference[:INPUT_RATE])
    reset_error = (features[0] - repeated).abs().max().item()
    if reset_error > 0.05 or state.frames != 150 or state.resets:
        raise RuntimeError("streaming Whisper state mismatch")
    logger.info(
        "Whisper %s weight counts %s reference %s units %s frames %s reset error %s",
        prefix.device,
        encoder.weight_counts,
        list(prefix.shape),
        len(features),
        state.frames,
        reset_error,
    )
    vocoder = Synthesizer(checkpoint, device, reference)
    logger.info(
        "vocoder components %s weights %s prompt frames %d",
        vocoder.devices,
        vocoder.weights,
        vocoder.prompt_frames,
    )
    # A separate CPU oracle checks the published speaker ONNX against our
    # explicit accelerator path. Its output never enters audio synthesis.
    import onnxruntime as ort

    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = 1
    cfg.inter_op_num_threads = 1
    oracle = ort.InferenceSession(
        str(checkpoint.vocoder_dir / "campplus.onnx"),
        sess_options=cfg,
        providers=["CPUExecutionProvider"],
    )
    banks = kaldi_features(reference[None]).float().cpu().numpy()
    expected = oracle.run(None, {oracle.get_inputs()[0].name: banks})[0]
    speaker = vocoder.speaker.float().cpu().numpy()
    similarity = float(
        np.sum(expected * speaker)
        / (np.linalg.norm(expected) * np.linalg.norm(speaker))
    )
    error = float(np.max(np.abs(expected - speaker)))
    logger.info(
        "CAMPPlus check against ONNX cosine %.8f max_abs %.6g", similarity, error
    )
    if not np.isfinite(similarity) or similarity < 0.999:
        raise RuntimeError("speaker embedding mismatch")
    stream = vocoder.open()
    exact_basis = [3**i for i in range(8)]
    # Keep the legacy expression isolated in this diagnostic. A failure here
    # must never alter the codes sent to the vocoder.
    power_probe = (3 ** torch.arange(8, device=device, dtype=torch.int64)).tolist()
    if vocoder.fsq_basis.tolist() != exact_basis:
        raise ValueError("incorrect FSQ integer basis")
    prompt = vocoder.prompt_codes[0].to(torch.int32).cpu().numpy()
    codes = prompt[:75].tolist()
    chunks = []
    decode_ms = []
    for i in range(3):
        xp.synchronize()
        tick = perf_counter()
        for pcm in vocoder.push(stream, codes[25 * i : 25 * (i + 1)], final=i == 2):
            if pcm.device != device:
                raise RuntimeError("misplaced waveform")
            chunks.append(pcm)
        xp.synchronize()
        decode_ms.append(1000 * (perf_counter() - tick))
    wave = torch.cat(chunks)
    if not stream.finished or stream.pending or not len(wave):
        raise RuntimeError("stream failed to drain")
    samples = wave.float().cpu().numpy()
    if not np.isfinite(samples).all() or np.max(np.abs(samples)) < 1e-4:
        raise RuntimeError("invalid synthesized waveform")
    arrays = {
        "prefix": prefix.float().cpu().numpy(),
        "units": torch.stack(features).float().cpu().numpy(),
        "codes": np.array(codes),
        "speaker": speaker,
    }
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise RuntimeError("non-finite audio feature")
    if report:
        np.savez(report.with_suffix(".npz"), **arrays)
        sf.write(report.with_suffix(".wav"), samples, OUTPUT_RATE, subtype="PCM_16")
    return {
        "seconds": perf_counter() - begin,
        "devices": vocoder.devices,
        "sha256": {
            k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in arrays.items()
        },
        "fsq": {
            "basis": exact_basis,
            "legacy_power": power_probe,
            "device": str(vocoder.fsq_basis.device),
            "prompt_length": len(prompt),
            "prompt_sha256": hashlib.sha256(prompt.tobytes()).hexdigest(),
        },
        "weights": dict(encoder.weight_counts, **vocoder.weights),
        "whisper_device": str(prefix.device),
        "encoder_frames": state.frames,
        "encoder_reset_max_abs": reset_error,
        "speaker_vs_ort_cpu": {"cosine": similarity, "max_abs": error},
        "samples": len(wave),
        "rate": OUTPUT_RATE,
        "peak": float(np.abs(samples).max()),
        "rms": float(np.sqrt(np.mean(samples**2))),
        "decode_ms": decode_ms,
        "chunk_lengths": [len(x) for x in chunks],
        "cache_shapes": {k: list(v.shape) for k, v in stream.cache.items()},
    }
