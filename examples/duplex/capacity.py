# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


"""Capacity check using the same released pilot per lane after qualifying C1."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

from fdb_v3 import MANIFEST, checked, stage
from report import analyze, read, dump, rows, statistics

HERE = Path(__file__).resolve().parent


def reasons(summary, n):
    failures = []
    if summary["recordings"] != n or summary["status"] != {"completed": n}:
        failures.append("incomplete conversations")
    if summary["admission_rejections"]:
        failures.append("session rejection")
    if summary["issues"]:
        failures.append("inconsistent clock or tool evidence")
    if (
        summary["calls"]["returned"] != summary["calls"]["actual"]
        or summary["calls"]["applied"] != summary["calls"]["actual"]
    ):
        failures.append("incomplete tool exchange")
    if summary["calls"]["tools_without_later_audio"]:
        failures.append("missing audio after a tool")
    if summary["calls"]["api_errors"]:
        failures.append("mock API failure")
    if summary["late_frames"] or summary["late_sends"]:
        failures.append("late input")
    if summary["playback_underrun_ms"]["n"]:
        failures.append("playback underrun")
    if not summary["native_units"] or summary["misses"] * 100 > summary["native_units"]:
        failures.append("native unit miss exceeds one percent")
    return failures


def fingerprint(ready):
    rt = ready["runtime"]
    if (
        not (rt["plugin_active"] and ready["native_full_duplex"])
        or rt["external_omni_loaded"]
    ):
        raise ValueError("expected a live FL server")
    policy = {k: v for k, v in ready.get("policy", {}).items() if k != "max_sessions"}
    return dict(
        device=rt["properties"],
        torch=rt["torch"],
        srt=rt["sglang"],
        dispatch=rt.get("dispatch_policy"),
        policy=policy,
        graph=[ready[name]["graph_captured"] for name in ("thinker", "talker")],
    )


def assess(works, ready, source, release, output, exits=None):
    count = len(works)
    expected = list(release["cases"]) if count == 1 else release["pilot"]
    if ready.get("policy", {}).get("max_sessions", 1) != count:
        raise ValueError("server concurrency differs")
    failures = []
    lanes = []
    initial = []
    ids = set()
    duration = []
    calls = []
    seen = None
    for lane, work in enumerate(works):
        if read(work / "order.json") != expected:
            raise ValueError("wrong capacity collection")
        result, recordings, *_ = analyze(work, source, release)
        failures.extend(f"lane {lane} {x}" for x in reasons(result, len(expected)))
        if exits is not None and exits[lane]:
            failures.append(f"lane {lane} client exit {exits[lane]}")
        lanes.append(result)
        hashes = [r["input_sha256"] for r in recordings]
        if seen is not None and seen != hashes:
            failures.append(f"lane {lane} changed input")
        seen = hashes
        for i, name in enumerate(expected):
            folder = work / "results" / name
            data = read(folder / "result_fl_duplex.json")
            lat = data["latency"]
            if lat["session"] in ids:
                failures.append(f"lane {lane} duplicate session")
            ids.add(lat["session"])
            closed = lat.get("closed") or {}
            if count == 1 and (
                closed.get("active") != 0 or closed.get("pool") != ready["pool"]
            ):
                failures.append(f"lane {lane} unreleased pool after {name}")
            calls.append(closed)
            duration.extend(
                x["lag_ms"]
                for x in rows(folder / "events.jsonl")
                if x["type"] == "unit"
            )
            if count > 1 and i == 0:
                initial.append(
                    lat["start_monotonic_s"]
                    + next(rows(folder / "input.clock.jsonl"))["sent_s"]
                )
    if not any(c.get("active") == 0 and c.get("pool") == ready["pool"] for c in calls):
        failures.append("no observed return to initial pools")
    spread = (max(initial) - min(initial)) * 1000 if initial else None
    if spread is not None and spread > 20:
        failures.append("initial sessions not synchronized within one frame")
    offered = sum(x["native_units"] for x in lanes)
    missed = sum(x["misses"] for x in lanes)
    result = dict(
        concurrency=count,
        manifest=MANIFEST,
        profile=fingerprint(ready),
        scope="complete release"
        if count == 1
        else "concurrent pilot load, excluded from the primary task score",
        eligible=not failures,
        failures=failures,
        lanes=lanes,
        native_units=offered,
        misses=missed,
        miss_rate=missed / offered if offered else None,
        lag_ms=statistics(duration),
        input_start_spread_ms=spread,
        unique_sessions=len(ids),
        input_digest=hashlib.sha256(json.dumps(seen).encode()).hexdigest(),
    )
    dump(output / "gate.json", result)
    print(
        "C",
        count,
        "eligible",
        not failures,
        failures[:8],
        "misses",
        missed,
        "units",
        offered,
    )
    return result


def require_previous(previous, ready):
    count = ready["policy"]["max_sessions"]
    if not previous["eligible"] or previous["failures"]:
        raise ValueError("previous concurrency failed its gate")
    if count not in (2, 4, 8) or count != previous["concurrency"] * 2:
        raise ValueError("must double one step at a time")
    if previous["manifest"] != MANIFEST or previous["profile"] != fingerprint(ready):
        raise ValueError("source, device or decoder policy changed")
    return count


def launch(count, src, output):
    works = [output / f"lane-{i}" for i in range(count)]
    for work in works:
        stage(src, work, "pilot")
    # Independent interpreters preserve the injector's per-recording RNG.
    # Only initial capture is aligned. Later sessions run in release order.
    env = dict(os.environ, FL_DUPLEX_START=str(monotonic() + 15.0))
    children = []
    try:
        for work in works:
            cmd = [
                sys.executable,
                str(HERE / "fdb_v3.py"),
                "--src",
                str(src),
                "--collection",
                "pilot",
                "--output",
                str(work),
                "--resume",
            ]
            with (work / "lane.log").open("xb") as log:
                children.append(
                    subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
                )
        exits = [proc.wait() for proc in children]
    finally:
        for proc in children:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
    return works, exits


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--assess-c1", type=Path, help="existing full C1 results, read only"
    )
    mode.add_argument(
        "--previous",
        type=Path,
        help="verified gate.json from the preceding concurrency",
    )
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    src = args.src.resolve()
    ready = read(args.ready)
    release = read(checked(src / "release.json", MANIFEST))
    if args.assess_c1:
        args.output.mkdir(parents=True)
        works, exits = [args.assess_c1], None
    else:
        count = require_previous(read(args.previous), ready)
        args.output.mkdir(parents=True)
        works, exits = launch(count, src, args.output)
    gate = assess(works, ready, src / "v3", release, args.output, exits)
    if not gate["eligible"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
