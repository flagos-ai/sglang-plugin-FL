# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


"""Validate the official v3 release and expose unchanged recordings under a local root."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import zipfile

from fdb_v3 import MANIFEST, REF, checked

ARCHIVE = "37545bd896f81718136598cf5be25d42ea9aa22efcd91f58370938d05d7d672f"
PILOT = [
    "ecommerce_19_66f59c766e7e22e1f90d08f6",
    "finance_18_6998abd731d2ec50d067d5bd",
    "travel_11_66c4f3cb14cbfc4db836bd4e",
]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify_archive(archive):
    h = hashlib.sha256()
    with archive.open("rb") as source:
        for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
            h.update(block)
    if h.hexdigest() != ARCHIVE:
        raise ValueError("unrecognized v3 release zip")


def build_manifest(files, source):
    import soundfile as sf

    frozen = dict(ref=REF, archive_sha256=ARCHIVE, run_eval={}, cases={}, pilot=PILOT)
    for p in sorted(source.iterdir()):
        if p.suffix in {".py", ".sh", ".json", ".md"} and p.is_file():
            frozen["run_eval"][p.name] = sha(p.read_bytes())
    for p in sorted(files.namelist()):
        if not p.startswith("fdb_v3_data_released/") or not p.endswith("/input.wav"):
            continue
        _, case, _ = p.split("/")
        meta = files.read(p.removesuffix("input.wav") + "metadata.json")
        row = json.loads(meta)
        wav = files.read(p)
        info = sf.info(io.BytesIO(wav))
        frozen["cases"][case] = dict(
            sha256=sha(wav),
            metadata_sha256=sha(meta),
            rate=info.samplerate,
            channels=info.channels,
            subtype=info.subtype,
            frames=info.frames,
            scenario=row["id"],
            domain=row["domain"],
            calls=len(row["expected_tool_calls"]),
            disfluencies=row["disfluency_features"],
            latency_profile=row.get("latency_profile"),
        )
    payload = (json.dumps(frozen, indent=2) + "\n").encode()
    if sha(payload) != MANIFEST:
        raise ValueError(
            "source files or release metadata differ from the pinned revision"
        )
    return payload


def materialize(files, root, manifest, collection):
    cases = manifest["pilot"] if collection == "pilot" else list(manifest["cases"])
    for case in cases:
        for file, key in (
            ("metadata.json", "metadata_sha256"),
            ("input.wav", "sha256"),
        ):
            dest = root / collection / case / file
            dest.parent.mkdir(parents=True, exist_ok=True)
            digest = manifest["cases"][case][key]
            if dest.exists():
                checked(dest, digest)
                continue
            existing = root / "pilot" / case / file
            if collection == "full" and existing.is_file():
                os.link(checked(existing, digest), dest)
            else:
                content = files.read(f"fdb_v3_data_released/{case}/{file}")
                if sha(content) != digest:
                    raise ValueError(f"digest mismatch {case}/{file}")
                with dest.open("xb") as fp:
                    fp.write(content)
    return len(cases)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, help="Full-Duplex-Bench/v3 source at " + REF)
    p.add_argument("--archive", required=True, type=Path)
    p.add_argument("--dest", required=True, type=Path)
    p.add_argument("--collection", choices=["pilot", "full"], default="pilot")
    opts = p.parse_args()
    os.umask(0o077)
    verify_archive(opts.archive)
    root = opts.dest.resolve()
    release = root / "release.json"
    with zipfile.ZipFile(opts.archive) as files:
        if not release.exists():
            if not opts.source:
                p.error("--source is required for first setup")
            payload = build_manifest(files, opts.source)
            (root / "v3").mkdir(parents=True, exist_ok=True)
            for name, digest in json.loads(payload)["run_eval"].items():
                origin = checked(opts.source / name, digest)
                dest = root / "v3" / name
                if not dest.exists():
                    shutil.copyfile(origin, dest)
                checked(dest, digest)
            release.write_bytes(payload)
        manifest = json.loads(checked(release, MANIFEST).read_text())
        for name, digest in manifest["run_eval"].items():
            checked(root / "v3" / name, digest)
        count = materialize(files, root, manifest, opts.collection)
    print("Verified", opts.collection, count, MANIFEST)


if __name__ == "__main__":
    main()
