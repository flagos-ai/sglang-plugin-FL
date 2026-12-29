# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


"""Stage a release-locked copy, run the official v3 driver and deterministic evaluators."""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REF = "35c6a95dfb0070341b148498d590b589e0f0ce55"
MANIFEST = "4939906ced78a95a3ca2e74116477242ded61e6c876bc9a30346310bd472c5f5"
DRIVER = "run_tool_benchmark_all_released.py"
PROVIDER = "fl_duplex"


def checked(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"digest mismatch: {path}")
    return path


def adapt_driver(original):
    """Change only the local transport import and the optional ASR initialization."""
    a = original.index("from run_tool_benchmark import (")
    b = original.index("\n)", a) + 2
    adapted = original[:a] + "from fl_provider import process_single" + original[b:]
    a = adapted.index("    # 2. Load ASR")
    b = adapted.index("    # 3. Discover Inputs", a)
    adapted = (
        adapted[:a]
        + "    asr_model = None  # Audio quality ASR and hosted judging are out of scope.\n\n"
        + adapted[b:]
    )
    return adapted


def selected(release, collection, limit):
    cases = release["pilot"] if collection == "pilot" else list(release["cases"])
    if limit is not None:
        if limit < 1:
            raise ValueError("empty evaluation")
        cases = cases[:limit]
    return cases


def stage(src, work, collection, limit=None):
    release = json.loads(checked(src / "release.json", MANIFEST).read_text())
    if release["ref"] != REF:
        raise ValueError("wrong release")
    code = work / "v3"
    code.mkdir(parents=True)
    for name, digest in release["run_eval"].items():
        shutil.copyfile(checked(src / "v3" / name, digest), code / name)
    original = (code / DRIVER).read_text()
    adapted = adapt_driver(original)
    (code / DRIVER).write_text(adapted)
    (work / "adapter.diff").write_text(
        "".join(
            difflib.unified_diff(
                original.splitlines(True),
                adapted.splitlines(True),
                fromfile="a/" + DRIVER,
                tofile="b/" + DRIVER,
            )
        )
    )
    for adapter in ("fl_provider.py", "bench_realtime.py"):
        shutil.copyfile(HERE / adapter, code / adapter)
    data = work / "results"
    cases = selected(release, collection, limit)
    for case in cases:
        folder = data / case
        folder.mkdir(parents=True)
        ref = release["cases"][case]
        for name, key in (
            ("input.wav", "sha256"),
            ("metadata.json", "metadata_sha256"),
        ):
            origin = checked(src / collection / case / name, ref[key])
            (folder / name).symlink_to(origin.resolve())
    (work / "order.json").write_text(json.dumps(cases, indent=2) + "\n")
    return code, data


def resume(src, work, collection, limit):
    """Preserve all committed successes and failures. Never overwrite an attempt."""
    info = json.loads(checked(src / "release.json", MANIFEST).read_text())
    code, data = work / "v3", work / "results"
    order = selected(info, collection, limit)
    if (
        json.loads((work / "order.json").read_text()) != order
        or sorted(f.name for f in data.iterdir()) != order
    ):
        raise ValueError("request order changed")
    if any(work.glob("evaluate*.json")) or (work / "evaluation-status.jsonl").exists():
        raise ValueError("evaluation already started")
    for name, digest in info["run_eval"].items():
        if name == DRIVER:
            original = checked(src / "v3" / name, digest).read_text()
            if (code / name).read_text() != adapt_driver(original):
                raise ValueError("staged driver changed")
        else:
            checked(code / name, digest)
    for adapter in ("fl_provider.py", "bench_realtime.py"):
        if (code / adapter).read_bytes() != (HERE / adapter).read_bytes():
            raise ValueError("local adapter changed")
    done = []
    for i, case in enumerate(order):
        folder = data / case
        ref = info["cases"][case]
        for file, key in (
            ("input.wav", "sha256"),
            ("metadata.json", "metadata_sha256"),
        ):
            checked(folder / file, ref[key])
        result = folder / ("result_" + PROVIDER + ".json")
        if result.exists():
            item = json.loads(result.read_text())
            if i != len(done) or item["example_id"] + "_" + item["pid"] != case:
                raise ValueError(
                    "committed results must form a prefix of the original order"
                )
            done.append(case)
        elif any(
            f.name not in ("input.wav", "metadata.json") for f in folder.iterdir()
        ):
            raise ValueError("partial result requires inspection: " + case)
    with (work / "resumes.jsonl").open("a") as log:
        log.write(
            json.dumps({"preserved": done, "remaining": order[len(done) :]}) + "\n"
        )
    return code, data


def invoke(code, work, script, extra, report=None):
    cmd = [sys.executable, "-u", script, "--provider", PROVIDER, *extra]
    with (work / "commands.jsonl").open("a") as history:
        history.write(json.dumps(cmd) + "\n")
    if report is None:
        subprocess.run(cmd, cwd=code, check=True)
        return
    # Both released CLIs write JSON before formatting optional group means.
    # Preserve their true return codes and stderr. Only accept the known empty-
    # group formatting issue once a complete, fresh report has been validated.
    if report.exists():
        raise FileExistsError(report)
    process = subprocess.run(cmd, cwd=code, capture_output=True, text=True)
    (work / (script + ".stdout")).write_text(process.stdout)
    (work / (script + ".stderr")).write_text(process.stderr)
    formatted = (
        process.stderr.rstrip().endswith(
            "TypeError: unsupported format string passed to NoneType.__format__"
        )
        and "print(f" in process.stderr
    )
    with (work / "evaluation-status.jsonl").open("a") as history:
        history.write(
            json.dumps(
                dict(
                    script=script,
                    returncode=process.returncode,
                    empty_group_print_error=formatted,
                )
            )
            + "\n"
        )
    if process.returncode and not formatted:
        raise RuntimeError(process.stderr[-1400:])
    data = json.loads(report.read_text())
    expected = len(json.loads((work / "order.json").read_text()))
    if data["total_scenarios"] != expected:
        raise ValueError(
            f"evaluator covered {data['total_scenarios']} of {expected} cases"
        )
    if formatted:
        sys.stderr.write(
            f"{script} wrote a complete report then failed printing an empty subgroup\n"
        )
    print(
        script,
        data["total_scenarios"],
        data.get("by_metric", data.get("overall_pass_rate")),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--collection", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--limit", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--stage-only", action="store_true")
    mode.add_argument("--evaluate-only", action="store_true")
    mode.add_argument(
        "--resume",
        action="store_true",
        help="Continue a verified prefix with identical code and server settings",
    )
    opts = parser.parse_args()
    work = opts.output.resolve()
    os.umask(0o077)
    if not opts.evaluate_only:
        prepare = resume if opts.resume else stage
        code, data = prepare(opts.src.resolve(), work, opts.collection, opts.limit)
        if opts.stage_only:
            return
        invoke(code, work, DRIVER, ["--root_dir", str(data)])
    else:
        code, data = work / "v3", work / "results"
    release = json.loads(checked(opts.src / "release.json", MANIFEST).read_text())
    checked(
        code / "benchmark_data_v2.json", release["run_eval"]["benchmark_data_v2.json"]
    )
    for script in ("evaluate_tool_calls.py", "evaluate_pass_rate.py"):
        checked(code / script, release["run_eval"][script])
        report = work / (Path(script).stem + ".json")
        invoke(
            code,
            work,
            script,
            ["--results-dir", str(data), "--output", str(report)],
            report,
        )
    for case in json.loads((work / "order.json").read_text()):
        path = data / case / ("result_" + PROVIDER + ".json")
        if not path.exists() or json.loads(path.read_text())["status"] != "completed":
            raise RuntimeError(f"case failed: {case}")


if __name__ == "__main__":
    main()
