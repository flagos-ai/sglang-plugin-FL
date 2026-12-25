# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


"""Compare probe dumps on the CPU. All tensors must come from device runs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def load(name):
    raw = json.loads(name.read_text())
    proof = raw["proof"]
    if raw["external_omni_loaded"] or raw["device"].split(":")[0] == "cpu":
        raise ValueError(f"ineligible device {name}")
    with np.load(name.with_suffix(".npz"), allow_pickle=False) as arrays:
        values = dict(arrays)
    if "sha256" in proof:
        observed = {
            k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in values.items()
        }
        if observed != proof["sha256"]:
            raise ValueError(f"diagnostic dump mismatch {name}")
    if not values or not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError(f"invalid tensors in {name}")
    return raw, proof, values


def metrics(a, b):
    if a.shape != b.shape:
        raise ValueError("different tensor shapes")
    if a.dtype.kind in "iu" and b.dtype.kind in "iu":
        # Token identifiers are discrete. A numerical similarity hides wrong codes.
        return dict(
            shape=list(a.shape),
            exact=bool(np.array_equal(a, b)),
            cosine=None,
            differing=int(np.count_nonzero(a != b)),
            tokens=int(a.size),
            agreement=float(np.mean(a == b)),
        )
    x = a.astype(np.float64).ravel()
    y = b.astype(np.float64).ravel()
    norm = np.linalg.norm(x)
    y_norm = np.linalg.norm(y)
    return dict(
        shape=list(a.shape),
        exact=bool(np.array_equal(a, b)),
        cosine=float(x @ y / (norm * y_norm)) if norm and y_norm else None,
        max_abs=float(np.max(np.abs(x - y))),
        relative_l2=float(np.linalg.norm(x - y) / norm) if norm else None,
        differing=int(np.count_nonzero(x != y)),
    )


def compare(left, right, mode):
    a, p, first = load(left)
    b, q, second = load(right)
    if set(first) != set(second):
        raise ValueError("unmatched tensor sets")
    report = dict(
        reference=left.name,
        subject=right.name,
        devices=[a["device"], b["device"]],
        plugins=[a["plugin_active"], b["plugin_active"]],
        mode=mode,
        arrays={k: metrics(first[k], second[k]) for k in first},
    )
    if not b["plugin_active"]:
        raise ValueError("subject must be a real FL run")
    if mode == "audio":
        for r in (p, q):
            if not r["samples"] or r["encoder_reset_max_abs"] != 0:
                raise ValueError("incomplete audio validation")
        if "fsq" in p and "fsq" in q:
            report["prompt_codes_identical"] = (
                p["fsq"]["prompt_sha256"] == q["fsq"]["prompt_sha256"]
            )
            report["fsq"] = [p["fsq"], q["fsq"]]
        return report
    for r in (p, q):
        if (
            any(v["max_abs"] != 0 for v in r["cancel_replay"])
            or r["restored"]["max_abs"] != 0
        ):
            raise ValueError("cancellation or row reuse mismatch")
        for name in ("conditions", "codec_logits"):
            if r["hidden_effect"][name]["l2"] <= 0:
                raise ValueError("hidden path has no effect")
        if len(r["rounds"]) < 2 or not r["released"] or not r["independent_contexts"]:
            raise ValueError("incomplete two-runner proof")
        if r["rounds"][0]["after"] != r["rounds"][1]["before"]:
            raise ValueError("second round did not reuse the first")
    for key in ("thinker", "talker"):
        if not q[key]["graph_captured"] or not q[key]["calls"].get("replay", 0):
            raise ValueError("missing graph replay")

    def tokens(r):
        return [(u["text"], u["codes"]) for u in r["rounds"]]

    if tokens(p) != tokens(q):
        raise ValueError("alignment requires identical text and codec tokens")
    if mode == "eager-graph":
        if (
            a["device"] != b["device"]
            or not a["plugin_active"]
            or p["thinker"]["graph_captured"]
        ):
            raise ValueError("expected same-device FL eager reference")
        if not all(v["exact"] for v in report["arrays"].values()):
            raise ValueError("graph mismatch")
    elif mode == "teacher":
        if a["plugin_active"] or not q["teacher_forced"]:
            raise ValueError("expected a built-in reference and aligned teacher run")
        report["last_score_round_0"] = [
            r["rounds"][0]["talker_scores"][-1] for r in (p, q)
        ]
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--subject", type=Path, required=True)
    p.add_argument("--mode", choices=("eager-graph", "teacher", "audio"), required=True)
    p.add_argument("--output", type=Path, required=True)
    opts = p.parse_args()
    data = compare(opts.reference, opts.subject, opts.mode)
    opts.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(
        opts.mode,
        data["devices"],
        "exact",
        sum(v["exact"] for v in data["arrays"].values()),
        "of",
        len(data["arrays"]),
        "min cosine",
        min(v["cosine"] for v in data["arrays"].values() if v["cosine"] is not None),
    )


if __name__ == "__main__":
    main()
