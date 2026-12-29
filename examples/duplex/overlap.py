# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


"""A separate, fixed barge-in probe. Do not include it in FDB-v3 scores."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path

import numpy as np

from fl_provider import Client, input_pcm
from fdb_v3 import checked, MANIFEST


def build_probe(src):
    info = json.loads(checked(src / "release.json", MANIFEST).read_text())
    first = info["pilot"][2]
    second = info["pilot"][0]

    def original(name):
        return input_pcm(
            checked(src / "pilot" / name / "input.wav", info["cases"][name]["sha256"])
        )

    # All of the first request plus part of its long tail. Start the second
    # microphone recording on a fixed clock, without waiting for an answer.
    cutoff = 218240
    wave = np.concatenate([original(first)[:cutoff], original(second)])
    return wave, dict(
        first=first,
        cutoff=cutoff,
        second=second,
        pcm_sha256=hashlib.sha256(wave.tobytes()).hexdigest(),
        scored_as_fdb_v3=False,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    location = args.output
    location.mkdir(parents=True)
    pcm, meta = build_probe(args.src)
    client = Client(location, None, [], {})
    try:
        asyncio.run(client.replay(pcm))
    finally:
        metrics = client.save()
        interruptions = [
            e
            for e in metrics["interruptions"]
            if e["reason"] == "speech"
            and e["audible_overlap_frames"]
            and e["start_s"] >= meta["cutoff"] / 16000
        ]
        passed = bool(
            client.end and any(e["resume_s"] is not None for e in interruptions)
        )
        report = dict(source=meta, metrics=metrics, overlap_stop_resume=passed)
        (location / "barge.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        print("Unscored barge-in", report)
    if not passed:
        raise RuntimeError("no verified interruption and recovery")


if __name__ == "__main__":
    main()
