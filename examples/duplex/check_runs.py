# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


"""Verify comparable client inputs, model revisions and KV release on paired C1 runs."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from fdb_v3 import MANIFEST, checked
from report import read, rows, dump, table, signature

PCM = "6aad58334465b967eb05b5c3bf9dba2d31aca4c82f5a5f3e92a08dae3c4ca9c0"
MODEL = "cde9a9e742f752a100bdcd45e402b30a35ccd7f98518df7a0df9a51d9348c83b"


def session(folder, ready, recording, inputs):
    work = folder / "results" / recording
    d = read(work / "result_fl_duplex.json")
    lat = d["latency"]
    trace = list(rows(work / "events.jsonl"))
    ref = inputs[recording]
    if ref["sha256"] != d["pcm_sha256"] or ref["input_samples"] != lat["input_samples"]:
        raise ValueError("input differs from locked WAV: " + recording)
    closed = lat.get("closed") or {}
    pool_ok = closed.get("active") == 0 and closed.get("pool") == ready["pool"]
    calls = [(c["function"], c["args"]) for c in d["actual_tool_calls"]]
    ids = [c["id"] for c in d["actual_tool_calls"]]
    issued = [e["id"] for e in trace if e["type"] == "tool_call"]
    received = [e["id"] for e in trace if e["type"] == "tool.received"]
    applied = [e["id"] for e in trace if e["type"] == "tool.applied"]
    exchanges = bool(
        issued == ids
        and len(set(ids)) == len(ids)
        and Counter(ids) == Counter(received) == Counter(applied)
    )
    if (
        not trace
        or not trace[0].get("native_full_duplex")
        or trace[0]["seed"] != d["seed"]
    ):
        raise ValueError("missing duplex handshake or seed mismatch: " + recording)
    if not all(e["session_id"] == lat["session"] for e in trace):
        raise ValueError("session migration")
    units = [e for e in trace if e["type"] == "unit"]
    return dict(
        session=lat["session"],
        pool_ok=pool_ok,
        exchanges=exchanges,
        seed=d["seed"],
        status=d["status"],
        calls=calls,
        thinker=[e["thinker_ids"] for e in units],
        codes=[e["codec"] for e in units],
        peak=closed.get("peak_allocated"),
        counters=closed.get("calls"),
    )


def machine(path, order, inputs):
    model = read(
        checked(path.parent.parent / "manifests" / "model-verified.json", MODEL)
    )
    checked(path.parent.parent / "run" / "fdb" / "release.json", MANIFEST)
    ready = read(path.with_suffix(".ready.json"))
    rt = ready["runtime"]
    if rt["external_omni_loaded"] or rt["sglang"] != "1.0.0" or rt["device"] == "cpu":
        raise ValueError("incorrect runtime")
    if not rt["plugin_active"] and not rt.get("reference"):
        raise ValueError("inactive FL server")
    if any(
        device != rt["device"]
        for device in [
            ready["encoder_device"],
            ready["talker"]["device"],
            ready["thinker"]["device"],
            *ready["synthesis_devices"].values(),
        ]
    ):
        raise ValueError("stage on wrong device")
    if ready.get("policy", {}).get("max_sessions", 1) != 1:
        raise ValueError("expected C1")
    if read(path / "order.json") != order:
        raise ValueError("unexpected recording order")
    data = [session(path, ready, x, inputs) for x in order]
    if len({d["session"] for d in data}) != len(data):
        raise ValueError("session reused")
    counters = [d["counters"] for d in data if d["counters"]]
    if not counters:
        raise ValueError("missing decoder accounting")
    for j, which in enumerate(("thinker", "talker")):
        if ready[which]["graph_captured"] and counters[-1][j].get("replay", 0) <= ready[
            which
        ]["calls"].get("replay", 0):
            raise ValueError(f"no {which} replay")
        for a, b in zip(counters, counters[1:]):
            if any(b[j].get(k, 0) < v for k, v in a[j].items()):
                raise ValueError("non-monotonic decoder counter")
    return dict(
        name=path.name,
        reference=not rt["plugin_active"],
        device=rt["device"],
        srt=rt["sglang"],
        torch=rt["torch"],
        backend=rt["dist_backend"],
        model=model["id"],
        revision=model["hf"],
        model_files=len(model["sha256"]),
        policy=ready.get("policy"),
        peak_bytes=max(d["peak"] or 0 for d in data),
        release_count=sum(d["pool_ok"] for d in data),
        distinct_sessions=len(data),
        all_results_applied=sum(d["exchanges"] for d in data),
        calls_end=counters[-1],
        initial_pool=ready["pool"],
    ), data


def compare(left, right, pcm):
    proof = read(checked(pcm, PCM))
    release = read(
        checked(left.parent.parent / "run" / "fdb" / "release.json", MANIFEST)
    )
    order = read(left / "order.json")
    if order != release["pilot"] and (
        not order or order != list(release["cases"])[: len(order)]
    ):
        raise ValueError("expected locked pilot or full release order")
    left_meta, aa = machine(left, order, proof["cases"])
    right_meta, bb = machine(right, order, proof["cases"])
    if left_meta["policy"] != right_meta["policy"]:
        raise ValueError("inconsistent inference policies")
    audit = []
    for case, a, b in zip(order, aa, bb):
        if a["seed"] != b["seed"]:
            raise ValueError("seed mismatch")
        audit.append(
            dict(
                case=case,
                pcm_sha256=proof["cases"][case]["sha256"],
                seed=a["seed"],
                left_status=a["status"],
                right_status=b["status"],
                left_pool=a["pool_ok"],
                right_pool=b["pool_ok"],
                left_applied=a["exchanges"],
                right_applied=b["exchanges"],
                same_tools=[c[0] for c in a["calls"]] == [c[0] for c in b["calls"]],
                same_calls=signature(a["calls"]) == signature(b["calls"]),
                same_thinker=a["thinker"] == b["thinker"],
                same_codes=a["codes"] == b["codes"],
                both_called=bool(a["calls"] and b["calls"]),
            )
        )
    same = {
        k: sum(x[k] for x in audit)
        for k in (
            "same_tools",
            "same_calls",
            "same_thinker",
            "same_codes",
            "both_called",
        )
    }
    return dict(
        recordings=len(audit),
        matching_pcm=len(audit),
        pcm_manifest=PCM,
        model_manifest=MODEL,
        left=left_meta,
        right=right_meta,
        counts=same,
    ), audit


def main():
    p = argparse.ArgumentParser()
    for arg in ("left", "right", "pcm", "output"):
        p.add_argument("--" + arg, required=True, type=Path)
    opts = p.parse_args()
    summary, audit = compare(opts.left, opts.right, opts.pcm)
    opts.output.mkdir(parents=True, exist_ok=True)
    dump(opts.output / "paired.json", summary)
    table(opts.output / "paired.csv", audit)
    print(
        "Verified PCM and order",
        summary["matching_pcm"],
        summary["counts"],
        "KV release",
        summary["left"]["release_count"],
        summary["right"]["release_count"],
    )


if __name__ == "__main__":
    main()
