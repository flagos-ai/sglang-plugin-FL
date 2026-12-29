# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


"""Cross-check the two released JSON reports and pool media-clock observations.

The official evaluators do not preserve a unique recording key. Evaluate each
record again with their locked per-scenario functions and verify the multiset
of results before attaching scores to recordings. Never use filesystem order.
"""

from __future__ import annotations

import argparse
import collections
import csv
import importlib.util
import json
import math
import re
from pathlib import Path

import numpy as np

from fdb_v3 import MANIFEST, checked


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def dump(out, payload):
    out.write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )


def module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def statistics(values):
    items = [v for v in values if v is not None]
    result = dict(n=len(items), mean=None, p50=None, p95=None, p99=None, max=None)
    if items:
        if not np.isfinite(items).all():
            raise ValueError("nonfinite timing")
        for key, val in zip(
            list(result)[1:], [np.mean(items), *np.percentile(items, [50, 95, 99, 100])]
        ):
            result[key] = round(float(val), 4)
    return result


def signature(row):
    return json.dumps(row, sort_keys=True, allow_nan=False)


def counters(official, project):
    return collections.Counter(
        signature(project(row)) for row in official["scenario_results"]
    )


def pass_signature(row):
    return {k: row[k] for k in ("scenario_id", "passed", "checks", "failure_reason")}


def references(expected, calls):
    """Check dynamic data flow separately. The exact matcher skips $... values."""
    by_func = collections.defaultdict(list)
    for n, c in enumerate(calls):
        by_func[c["function"]].append(n)
    indices = []
    for c in expected:
        choices = by_func[c["function"]]
        indices.append(choices.pop(0) if choices else None)
    for n, item in enumerate(expected):
        for field, ref in item.get("args", {}).items():
            if not isinstance(ref, str) or not ref.startswith("$"):
                continue
            trace = dict(step=n, key=field, reference=ref)
            match = re.fullmatch(r"\$RESULT_(\d+)((?:\.[A-Za-z_]\w*|\[\d+\])*)", ref)
            if not match:
                yield dict(trace, status="unknown_syntax")
                continue
            idx = int(match[1])
            if idx >= n or indices[idx] is None or indices[n] is None:
                yield dict(trace, status="missing_call")
                continue
            source = calls[indices[idx]]
            target = calls[indices[n]]
            if (
                indices[idx] >= indices[n]
                or source.get("applied_s", math.inf) > target["call_s"]
            ):
                yield dict(trace, status="out_of_order")
                continue
            value = source.get("result")
            try:
                for word, number in re.findall(r"\.(\w+)|\[(\d+)\]", match[2]):
                    value = value[word] if word else value[int(number)]
            except (KeyError, IndexError, TypeError):
                yield dict(trace, status="missing_mock_field")
            else:
                match = target["args"].get(field) == value and field in target["args"]
                yield dict(trace, status="matched" if match else "mismatch")


def first_endpoint(events):
    """Approximate user endpoint from online VAD, without substituting for ASR."""
    vad = [
        (e["type"], e["sample"] / 16000)
        for e in events
        if e["type"] in ("speech.start", "speech.end")
    ]
    for i, (kind, time) in enumerate(vad):
        if kind == "speech.end" and (i + 1 == len(vad) or vad[i + 1][1] - time > 2):
            return time


def audit_clock(folder, latency, events, meta):
    """Verify ordered counters on both recorded clocks and session identity."""
    checks = []

    def require(condition, description):
        if not condition:
            checks.append(description)

    count = latency["input_samples"]
    units = [e for e in events if e["type"] == "unit"]
    n = math.ceil(meta["frames"] * 16000 / meta["rate"])
    require(count == n, "incomplete_input")
    require(len(units) == math.ceil(count / 16000), "incomplete_units")
    require(
        all(
            e["index"] == i
            and e["input_sample"] == min(count, 16000 * (i + 1))
            and e["miss"] == (e["lag_ms"] > 1000)
            for i, e in enumerate(units)
        ),
        "unit_clock",
    )
    require(bool(events) and events[0].get("native_full_duplex") is True, "handshake")
    require(
        all(
            e["session_id"] == latency["session"] and e["event"] == i + 1
            for i, e in enumerate(events)
        ),
        "session_order",
    )
    closed = latency.get("closed") or {}
    require(bool(closed) and not closed.get("unapplied"), "missing_result")
    require(
        closed.get("samples") == count
        and closed.get("output_samples") == latency["output_samples"],
        "session_totals",
    )
    require(
        all(
            e.get("media_us", -1) >= 0
            and (not i or e["media_us"] >= events[i - 1]["media_us"])
            for i, e in enumerate(events)
        ),
        "control_clock",
    )
    require(sum(e["miss"] for e in units) == latency["unit_misses"], "unit_miss_count")
    for event in events:
        if event["type"] == "tool.step":
            require(
                event["scheduled_s"] >= event["received_s"]
                and event["completed_s"]
                >= event["worker_start_s"]
                >= event["scheduled_s"],
                "worker_clock",
            )
    sent = 0
    late = 0
    sent_late = 0
    for i, e in enumerate(rows(folder / "input.clock.jsonl")):
        if e["sample"] != i * 320 or e["sent_s"] < e["at_s"]:
            checks.append("input_clock")
            break
        sent = e["sample"] + 320
        late += int(abs(e["at_s"] - e["sample"] / 16000) > 0.02)
        sent_late += int(abs(e["sent_s"] - e["sample"] / 16000) > 0.02)
    require(
        count <= sent < count + 320 and late == latency["late_frames"], "input_timeline"
    )
    total = 0
    last = -1
    last_us = -1
    audible = []
    epochs = collections.defaultdict(int)
    for e in rows(folder / "output.clock.jsonl"):
        if e["media_us"] < last_us or e["at_s"] < last or not 0 < e["length"] <= 480:
            checks.append("output_clock")
            break
        if e["rms"] >= 0.005:
            audible.append(e["at_s"])
        total += e["length"]
        epochs[e["epoch"]] += e["length"]
        last = e["at_s"]
        last_us = e["media_us"]
    require(
        total == latency["output_samples"]
        and len(audible) == latency["audible_frames"],
        "output_timeline",
    )
    for e in events:
        if e["type"] == "audio.interrupted":
            require(
                sum(v for k, v in epochs.items() if k <= e["epoch"])
                == e["output_sample"],
                "stale_audio",
            )
    require(sent_late == latency.get("late_sends", sent_late), "send_clock")
    return units, audible, checks, sent_late


def call_timings(case, calls, events, units, audible, endpoint):
    applied = {}
    for u in [*units, *(e for e in events if e["type"] == "tool.step")]:
        for ack in u["accepted"]:
            applied[ack["id"]] = (u, ack)
    received = {e["id"]: e for e in events if e["type"] == "tool.received"}
    issued = {e["id"]: e for e in events if e["type"] == "tool_call"}
    for e in events:
        if e["type"] == "tool.applied" and e.get("at_end"):
            applied[e["id"]] = (None, e)
    for i, c in enumerate(calls):
        cid = c["id"]
        call = issued.get(cid)
        ack = received.get(cid)
        step, ap = applied.get(cid, (None, None))
        inv = c.get("call_s")
        begin = c.get("start_s")
        end = c.get("end_s")
        # tool.applied is sent at the end of an inference step. Use the worker's
        # synchronized apply timestamp where present, not delivery of the event.
        kvt = None
        if step and "apply_offset_ms" in ap:
            kvt = (
                step.get("worker_start_s", step["scheduled_s"])
                + ap["apply_offset_ms"] / 1000
            )

        def span(start, stop):
            if start is not None and stop is not None:
                return round(1000 * (stop - start), 4)

        applied_client = c.get("applied_s")
        sound = next(
            (t for t in audible if applied_client is not None and t >= applied_client),
            None,
        )
        yield dict(
            case=case,
            id=cid,
            function=c["function"],
            step=i + 1,
            name_and_args_verified=bool(
                call
                and call["name"] == c["function"]
                and call["arguments"] == c["raw_args"]
            ),
            returned=bool(ack),
            applied=bool(
                ap and ap["name"] == c["function"] and ap["kv_after"] > ap["kv_before"]
            ),
            applied_at_end=bool(ap and ap.get("at_end")),
            applied_to_kv=(ap["kv_after"] - ap["kv_before"])
            if ap is not None
            else None,
            status=c.get("result", {}).get("status"),
            inbound_during_call=c.get("samples_at_end", 0)
            > c.get("samples_at_start", 0),
            query_from_vad_ms=span(endpoint, inv) if not i else None,
            issue_to_mock_ms=span(inv, begin),
            mock_ms=span(begin, end),
            return_ack_ms=span(end, c.get("received_s")),
            dispatch_ms=span(begin, c.get("mock_started_s")),
            api_execution_ms=span(c.get("mock_started_s"), c.get("mock_finished_s")),
            injected_ms=c.get("injected_ms"),
            profile=c.get("latency_profile"),
            result_send_ms=span(end, c.get("result_sent_s")),
            received_to_kv_ms=span(ack["media_us"] / 1e6, kvt) if ack else None,
            reported_apply_to_audio_ms=span(applied_client, sound),
            call_to_audio_ms=span(inv, sound),
            last_result_to_audio_ms=span(end, sound) if i + 1 == len(calls) else None,
            sound_after_result=sound is not None,
        )


def table(path, data):
    if not data:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        for row in data:
            w.writerow(
                {
                    k: signature(v) if isinstance(v, (dict, list)) else v
                    for k, v in row.items()
                }
            )


def analyze(work, source, release):
    def locked(name):
        return checked(source / name, release["run_eval"][name])

    benchmark = read(locked("benchmark_data_v2.json"))
    catalog = {s["id"]: s for s in benchmark["scenarios"]}
    tools = module(locked("evaluate_tool_calls.py"))
    passes = module(locked("evaluate_pass_rate.py"))
    evaluated = read(work / "evaluate_tool_calls.json")
    passed = read(work / "evaluate_pass_rate.json")
    tasks = read(work / "order.json")
    if len(set(tasks)) != len(tasks) or sorted(tasks) != tasks:
        raise ValueError("unexpected request order")
    counts = counters(evaluated, lambda x: x)
    passes_left = counters(passed, pass_signature)
    recordings = []
    calls = []
    refs = []
    lag = []
    stages = collections.defaultdict(list)
    underruns = []
    stops = []
    outcomes = []
    for case in tasks:
        folder = work / "results" / case
        d = read(folder / "result_fl_duplex.json")
        ev = list(rows(folder / "events.jsonl"))
        sc = catalog[d["example_id"]]
        if case != d["example_id"] + "_" + d["pid"]:
            raise ValueError("case id mismatch")
        actual = d["actual_tool_calls"]
        expected = sc["expected_tool_calls"]
        result = tools.evaluate_scenario(
            sc, actual, d["transcript"], result_data=d, use_llm=False
        )
        outcome = passes.evaluate_scenario_pass(
            sc, actual, d["transcript"], result_data=d, use_llm=False
        )
        counts[signature(result)] -= 1
        passes_left[
            signature(pass_signature(dict(scenario_id=sc["id"], **outcome)))
        ] -= 1
        metric = result["metrics"]
        sel = metric["tool_selection_acc"]
        args = metric["argument_acc"]
        lat = d["latency"]
        if lat.get("unit_clock") == "client" and lat.get("closed"):
            raise ValueError(
                "The detailed worker audit requires FL_DUPLEX_TRACE_DIR on server and client"
            )
        u, voice, issues, sent_late = audit_clock(
            folder, lat, ev, release["cases"][case]
        )
        for e in u:
            lag.append(e["lag_ms"])
            for k, v in e["ms"].items():
                stages[k].append(v)
        for action in [e for e in ev if e["type"] == "tool.step"]:
            for k, v in action["ms"].items():
                stages[k].append(v)
        endpoint = first_endpoint(ev)
        timings = list(call_timings(case, actual, ev, u, voice, endpoint))
        calls.extend(timings)
        flow = list(references(expected, actual))
        refs.extend(dict(case=case, **x) for x in flow)
        errors = [e for e in ev if e["type"] == "tool.invalid"]
        if len({c["id"] for c in actual}) != len(actual) or sum(
            e["type"] == "tool_call" for e in ev
        ) != len(actual):
            issues.append("call_cardinality")
        cancel_count = sum(e["type"] == "tool.cancelled" for e in ev)
        last_id = actual[-1]["id"] if actual else None
        # Count a linked response only if a unit following the last KV append
        # actually drove the Talker and arrived audibly on the same turn.
        applied_at = next(
            (
                e["event"]
                for e in ev
                if e["type"] == "tool.applied" and e["id"] == last_id
            ),
            None,
        )
        linked = None
        if applied_at is not None:
            reply = next(
                (
                    e
                    for e in u
                    if e["event"] > applied_at
                    and e.get(
                        "reply_from_tool",
                        any(a["id"] == last_id for a in e["accepted"]),
                    )
                    and not e.get("stale")
                    and e["conditions"]
                    and e["codec"]
                ),
                None,
            )
            if reply:
                linked = next(
                    (
                        fr["at_s"]
                        for fr in rows(folder / "output.clock.jsonl")
                        if (fr["turn"], fr["epoch"]) == (reply["turn"], reply["epoch"])
                        and fr["rms"] >= 0.005
                        and fr["at_s"] >= reply["client_s"]
                    ),
                    None,
                )
        linked_delta = (
            (linked - actual[-1]["end_s"]) * 1000 if linked is not None else None
        )
        missing = [
            c
            for c in timings
            if not (c["returned"] and c["applied"] and c["name_and_args_verified"])
        ]
        if missing:
            issues.append("incomplete_tool_exchange")
        g = [e["gap_ms"] for e in ev if e["type"] == "playback.underrun"]
        underruns.extend(g)
        stops.extend(dict(case=case, **x) for x in lat["interruptions"])
        repetitions = len(actual) - len(
            set(signature([c["function"], c["args"]]) for c in actual)
        )
        duplicate_names = len(actual) - len(set(c["function"] for c in actual))
        failure = outcome["failure_reason"]
        record = dict(
            recording=case,
            domain=sc["domain"],
            difficulty=sc["difficulty"],
            disfluency=release["cases"][case]["disfluencies"],
            input_sha256=d.get("pcm_sha256"),
            output_sha256=d.get("output_wav_sha256"),
            session=lat["session"],
            status=d["status"],
            error=d.get("error"),
            f1=sel["score"],
            arg_accuracy=args["score"],
            passed=outcome["passed"],
            failure=failure,
            expected=len(expected),
            actual=len(actual),
            matched=sel["matched"],
            missing=len(sel["unmatched_expected"]),
            extra=len(sel["unexpected_calls"]),
            wrong_args=sum(
                "actual_args" in a and not a["score"] for a in args["details"]
            ),
            duplicate_names=duplicate_names,
            duplicate_payloads=repetitions,
            invalid=len(errors),
            blocked_duplicates=sum(e.get("reason") == "duplicate" for e in errors),
            idle_checks=sum(
                d.get("trigger") == "unanswered_audio"
                for x in u
                for d in x["decisions"]
            ),
            api_errors=sum(c["status"] != "success" for c in timings),
            calls_with_live_input=sum(c["inbound_during_call"] for c in timings),
            returned=sum(c["returned"] for c in timings),
            applied=sum(c["applied"] for c in timings),
            tools_then_sound=bool(timings and timings[-1]["sound_after_result"]),
            linked_tool_speech=linked is not None,
            linked_result_to_sound_ms=linked_delta,
            tools_without_later_audio=bool(
                timings and not timings[-1]["sound_after_result"]
            ),
            cancelled_calls=cancel_count,
            applied_at_end=sum(c["applied_at_end"] for c in timings),
            references=[f["status"] for f in flow],
            first_sound_s=lat["first_speech_s"],
            vad_end_s=endpoint,
            vad_response_ms=round((voice[0] - endpoint) * 1000, 4)
            if voice and endpoint is not None
            else None,
            sent=lat["input_samples"],
            received=lat["output_samples"],
            audible=lat["audible_frames"],
            overlap=lat["overlap_frames"],
            cuts=len(lat["interruptions"]),
            units=len(u),
            unit_misses=lat["unit_misses"],
            late_frames=lat["late_frames"],
            late_sends=sent_late,
            p99_lag_ms=lat["unit_lag_ms"]["p99"],
            underruns=len(g),
            clock_issues=issues,
        )
        recordings.append(record)
        outcomes.append(
            dict(
                recording=case,
                pass_checks=outcome,
                details=args["details"],
                dynamic=flow,
                invalid=[e["error"] for e in errors],
            )
        )
    if any(counts.values()) or any(passes_left.values()):
        raise ValueError("per-recording evaluator and released CLI results disagree")

    def total(key):
        return sum(r[key] for r in recordings)

    misses = total("unit_misses")
    rate = misses / len(lag) if lag else None
    first = statistics([r["first_sound_s"] for r in recordings])
    response = statistics([r["vad_response_ms"] for r in recordings])
    durations = (
        {k: statistics([c[k] for c in calls]) for k in calls[0] if k.endswith("_ms")}
        if calls
        else {}
    )
    rejected = sum(
        r["status"] == "inference_error" and "session limit" in str(r["error"])
        for r in recordings
    )
    clean = all(
        r["status"] == "completed" and not r["clock_issues"] for r in recordings
    )
    summary = dict(
        recordings=len(recordings),
        distinct_scenarios=len({s.rsplit("_", 1)[0] for s in tasks}),
        status=dict(collections.Counter(r["status"] for r in recordings)),
        admission_rejections=rejected,
        official=dict(
            metrics=evaluated["by_metric"],
            passed=passed["passed"],
            pass_rate=passed["overall_pass_rate"],
            breakdown=passed["failure_breakdown"],
            evaluator_exit=list(rows(work / "evaluation-status.jsonl")),
            turn_taking=evaluated["turn_taking"],
            asr=False,
            judge=False,
            rechecked=True,
        ),
        calls={
            k: total(k)
            for k in (
                "expected",
                "actual",
                "matched",
                "missing",
                "extra",
                "wrong_args",
                "duplicate_names",
                "duplicate_payloads",
                "invalid",
                "blocked_duplicates",
                "idle_checks",
                "api_errors",
                "calls_with_live_input",
                "returned",
                "applied",
                "tools_then_sound",
                "linked_tool_speech",
                "tools_without_later_audio",
                "cancelled_calls",
                "applied_at_end",
            )
        },
        references=dict(collections.Counter(r["status"] for r in refs)),
        tool_timing_ms=durations,
        input_samples=total("sent"),
        output_samples=total("received"),
        first_sound_s=first,
        response_from_vad_ms=response,
        linked_result_to_sound_ms=statistics(
            [r["linked_result_to_sound_ms"] for r in recordings]
        ),
        native_units=len(lag),
        misses=misses,
        miss_rate=rate,
        unit_lag_ms=statistics(lag),
        stage_ms={k: statistics(v) for k, v in stages.items()},
        late_frames=total("late_frames"),
        late_sends=total("late_sends"),
        playback_underrun_ms=statistics(underruns),
        overlap_frames=total("overlap"),
        vad_interruptions=len(stops),
        vad_overlap_and_resumption=sum(
            bool(e["audible_overlap_frames"] and e["resume_s"] is not None)
            for e in stops
        ),
        vad_stop_ms=statistics([x["stop_ms"] for x in stops]),
        issues=dict(
            collections.Counter(v for r in recordings for v in r["clock_issues"])
        ),
        transport_and_pacing_ok=bool(
            clean
            and not underruns
            and not total("tools_without_later_audio")
            and not total("late_frames")
            and not total("late_sends")
            and rate is not None
            and rate <= 0.01
        ),
    )
    return summary, recordings, calls, stops, outcomes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work", required=True, type=Path)
    p.add_argument(
        "--source", required=True, type=Path, help="Pinned FDB-v3 code directory"
    )
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    opts = p.parse_args()
    release = read(checked(opts.manifest, MANIFEST))
    summary, recordings, calls, stops, outcomes = analyze(
        opts.work, opts.source, release
    )
    dest = opts.output
    dest.mkdir(parents=True, exist_ok=True)
    dump(dest / "summary.json", summary)
    dump(dest / "recordings.json", recordings)
    dump(dest / "outcomes.json", outcomes)
    table(dest / "recordings.csv", recordings)
    table(dest / "calls.csv", calls)
    table(dest / "interruptions.csv", stops)
    print(
        opts.work.name,
        summary["status"],
        summary["official"]["metrics"],
        "pass",
        summary["official"]["passed"],
        "misses",
        summary["misses"],
        "/",
        summary["native_units"],
        "issues",
        summary["issues"],
    )


if __name__ == "__main__":
    main()
