# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


"""Hash the entire 16 kHz client input stream directly from the locked v3 ZIP."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

from fdb_v3 import MANIFEST, checked
from fl_provider import input_pcm
from prepare_v3 import verify_archive


def pcm_proof(archive, manifest):
    verify_archive(archive)
    info = json.loads(checked(manifest, MANIFEST).read_text())
    cases = {}
    with zipfile.ZipFile(archive) as source:
        for name, meta in info["cases"].items():
            wave = source.read(f"fdb_v3_data_released/{name}/input.wav")
            if hashlib.sha256(wave).hexdigest() != meta["sha256"]:
                raise ValueError(name)
            samples = input_pcm(io.BytesIO(wave))
            length, denom = meta["frames"] * 16000, meta["rate"]
            if len(samples) != (length + denom - 1) // denom:
                raise ValueError(f"unexpected sample count for {name}")
            cases[name] = dict(
                input_samples=len(samples),
                sha256=hashlib.sha256(samples.tobytes()).hexdigest(),
            )
    return dict(
        archive=info["archive_sha256"],
        manifest=MANIFEST,
        format="s16le mono 16000 Hz",
        cases=cases,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    opts = p.parse_args()
    proof = pcm_proof(opts.archive, opts.manifest)
    payload = (json.dumps(proof, indent=2) + "\n").encode()
    with opts.output.open("xb") as fp:
        fp.write(payload)
    print(
        len(proof["cases"]),
        sum(d["input_samples"] for d in proof["cases"].values()),
        hashlib.sha256(payload).hexdigest(),
    )


if __name__ == "__main__":
    main()
