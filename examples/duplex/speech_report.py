# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


"""Optional, isolated self-transcription check. Preserve the primary tool evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

from fdb_v3 import MANIFEST, PROVIDER, checked, invoke
from report import dump, read, rows, table


def collect(work, transcripts):
    cases = read(work / "order.json")
    verified = {}
    for r in rows(transcripts):
        source = Path(r["path"])
        if (
            source.name != "output_" + PROVIDER + ".wav"
            or source.parents[2].name != work.name
        ):
            raise ValueError("expected only output WAVs from this run")
        case = source.parent.name
        if case in verified or case not in cases:
            raise ValueError("unexpected or duplicate waveform")
        if r["source"] != "MiniCPM-o-4.5 self-transcription, diagnostic only":
            raise ValueError("unknown diagnostic transcription")
        result = work / "results" / case / ("result_" + PROVIDER + ".json")
        item = read(result)
        digest = item.get("output_wav_sha256")
        if not digest:
            digest = hashlib.sha256(
                result.with_name(source.name).read_bytes()
            ).hexdigest()
        if r["sha256"] != digest:
            raise ValueError(f"wrong output recording for {case}")
        verified[case] = dict(
            device=r["device"],
            sha256=digest,
            text=" ".join(e["text"].strip() for e in r["windows"]).strip(),
            windows=len(r["windows"]),
        )
    if set(cases) != set(verified):
        raise ValueError("requires one audio check per recording")
    return cases, verified


def diagnostic(work, transcripts, source, manifest, output):
    cases, verified = collect(work, transcripts)
    manifest = read(checked(manifest, MANIFEST))
    code = output / "v3"
    code.mkdir(parents=True)
    data = output / "results"
    dump(output / "order.json", cases)
    judgments = []
    for case in cases:
        item = read(work / "results" / case / ("result_" + PROVIDER + ".json"))
        if item.get("transcript") or item.get("asr_chunks"):
            raise ValueError("primary evaluation must be untouched")
        observed = verified[case]
        item["transcript"] = observed["text"]
        item["asr"] = (
            "MiniCPM-o-4.5 self-transcription of the recorded output, diagnostic only"
        )
        base = data / case
        base.mkdir(parents=True)
        dump(base / ("result_" + PROVIDER + ".json"), item)
        judgments.append(
            dict(
                case=case,
                audible=bool(item["latency"]["audible_frames"]),
                transcribed=bool(item["transcript"]),
                **observed,
            )
        )
    table(output / "checks.csv", judgments)
    for name in (
        "benchmark_data_v2.json",
        "evaluate_tool_calls.py",
        "evaluate_pass_rate.py",
    ):
        shutil.copyfile(checked(source / name, manifest["run_eval"][name]), code / name)
    for script in ("evaluate_tool_calls", "evaluate_pass_rate"):
        report = output / (script + ".json")
        invoke(
            code,
            output,
            script + ".py",
            ["--results-dir", str(data), "--output", str(report)],
            report,
        )
        primary = read(work / report.name)
        diagnostic = read(report)
        if script == "evaluate_tool_calls":
            for key in ("tool_selection_acc_all", "argument_acc_all"):
                if diagnostic["by_metric"][key] != primary["by_metric"][key]:
                    raise ValueError("tool score changed in ASR diagnostic")
        elif diagnostic["overall_pass_rate"] != primary["overall_pass_rate"]:
            raise ValueError("pass score changed in ASR diagnostic")
    extra = read(output / "evaluate_tool_calls.json")
    summary = dict(
        scope="post-run local self-ASR of output WAVs only, separate from the primary scores",
        official_asr=False,
        judge=False,
        primary_tool_metrics_unchanged=True,
        cases=len(cases),
        transcribed=sum(x["transcribed"] for x in judgments),
        audible=sum(x["audible"] for x in judgments),
        disagreements=[
            x["case"] for x in judgments if x["audible"] != x["transcribed"]
        ],
        diagnostic_turns=extra["turn_taking"],
        diagnostic_metrics=extra["by_metric"],
        evaluator=list(rows(output / "evaluation-status.jsonl")),
    )
    dump(output / "supplement.json", summary)
    print(json.dumps(summary))


def main():
    p = argparse.ArgumentParser()
    for key in ("work", "transcripts", "source", "manifest", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    opts = p.parse_args()
    os.umask(0o077)
    diagnostic(
        opts.work.resolve(),
        opts.transcripts.resolve(),
        opts.source.resolve(),
        opts.manifest.resolve(),
        opts.output.resolve(),
    )


if __name__ == "__main__":
    main()
