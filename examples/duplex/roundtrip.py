# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


"""Optional isolated audio round-trip check, never an input to the benchmark."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import hashlib

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly


def microphone(wav):
    signal, hz = sf.read(wav, dtype="float64", always_2d=True)
    signal = signal.mean(1)
    if hz != 16000:
        signal = resample_poly(signal, 16000, hz)
    signal = signal.astype(np.float32)
    return signal


def windows(x):
    """Drop only exterior digital silence from the diagnostic ASR input."""
    voiced = np.flatnonzero(abs(x) > 0.01)
    if not len(voiced):
        return
    first = max(0, int(voiced[0]) - 4000)
    last = min(len(x), int(voiced[-1]) + 8000)
    for pos in range(first, last, 400000):
        yield pos, x[pos : min(pos + 400000, last)]


def transcribe(pair, encoder, tk, pcm):
    def encode(s):
        return tk.encode(s, add_special_tokens=False)

    prefix = encode("<|im_start|>user\n<|audio_start|>")
    suffix = encode(
        "<|audio_end|>\nTranscribe the recording exactly as spoken, including repetitions. "
        "Only return the words you hear.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    stop = {
        tk.convert_tokens_to_ids(s)
        for s in ("<|im_end|>", "<|tts_eos|>", "<|turn_eos|>")
    }
    if len(pcm) < 16000:
        pcm = np.pad(pcm, (0, 16000 - len(pcm)))
    features = encoder.reference(torch.from_numpy(pcm).to(pair.device))
    ids = [*prefix, *([0] * len(features)), *suffix]
    x = pair.thinker.embed(ids)
    x[len(prefix) : len(prefix) + len(features)].copy_(features)
    answer = []
    with pair.session() as (q, _):
        out = q.push(ids, x)
        for _ in range(min(240, 32 + int(len(pcm) / 16000 * 9))):
            i = int(out.logits.argmax().item())
            if i in stop:
                break
            answer.append(i)
            out = q.push([i])
    return tk.decode(answer, skip_special_tokens=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--graph", action="store_true")
    p.add_argument("--attention-backend", default="triton")
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("recordings", type=Path, nargs="+")
    opts = p.parse_args()
    opts.max_sessions = 1
    logging.basicConfig(level=logging.INFO)
    from sglang_fl.duplex.runtime import activate

    facts = activate()
    from sglang_fl.duplex.tokenizer import load_tokenizer
    from sglang_fl.duplex.checkpoint import Checkpoint
    from sglang_fl.duplex.audio import Perception
    from sglang_fl.duplex.runners import Pair

    ck = Checkpoint(opts.model_path)
    tk = load_tokenizer(opts.model_path)
    torch.manual_seed(opts.seed)
    with (
        torch.inference_mode(),
        Pair(ck, opts, facts["device"]) as pair,
        opts.output.open("x") as out,
    ):
        encoder = Perception(ck, pair.device, torch.bfloat16)
        for wav in opts.recordings:
            result = dict(
                path=str(wav),
                device=facts["device"],
                sha256=hashlib.sha256(wav.read_bytes()).hexdigest(),
                source="MiniCPM-o-4.5 self-transcription, diagnostic only",
                windows=[],
            )
            for start, pcm in windows(microphone(wav)):
                result["windows"].append(
                    dict(
                        start_sample=start,
                        samples=len(pcm),
                        text=transcribe(pair, encoder, tk, pcm),
                    )
                )
            out.write(json.dumps(result, ensure_ascii=False) + "\n")
            out.flush()
            print(
                "AUDIO_CHECK",
                wav.parent.name,
                wav.name,
                [r["text"] for r in result["windows"]],
            )


if __name__ == "__main__":
    main()
