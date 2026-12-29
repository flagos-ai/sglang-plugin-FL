# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


"""Local audio-only transport for the released FDB-v3 batch driver."""

from __future__ import annotations

import ast
import asyncio
import datetime
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from websockets.asyncio.client import connect

from bench_realtime import RealtimeStream, reply
from sglang_fl.duplex.protocol import (
    PATH,
    FRAME_IN,
    INPUT_RATE,
    OUTPUT_RATE,
    level,
    AUDIBLE_RMS,
)
from sglang_fl.duplex.tools import registry

PROVIDER = "fl_duplex"
SEED = 41
HERE = Path(__file__).resolve().parent


def schemas(path, allowed):
    """Read just the 12 official annotated call signatures without importing LiveKit."""
    out = []
    types = {"str": "string", "float": "number", "int": "integer", "bool": "boolean"}
    defaults = {}
    for node in ast.walk(ast.parse(path.read_text())):
        if not isinstance(node, ast.AsyncFunctionDef) or node.name not in allowed:
            continue
        decorator = next(
            d
            for d in node.decorator_list
            if isinstance(d, ast.Call)
            and getattr(d.func, "id", None) == "ai_callable_decorator"
        )
        desc = next(
            ast.literal_eval(k.value)
            for k in decorator.keywords
            if k.arg == "description"
        )
        args = node.args.args[1:]
        props = {arg.arg: {"type": types[arg.annotation.id]} for arg in args}
        count = len(args) - len(node.args.defaults)
        defaults[node.name] = {
            arg.arg: ast.literal_eval(val)
            for arg, val in zip(args[count:], node.args.defaults)
        }
        for field, value in defaults[node.name].items():
            props[field]["default"] = value
        required = [arg.arg for arg in args[:count]]
        out.append(
            dict(
                type="function",
                name=node.name,
                description=desc,
                parameters=dict(type="object", properties=props, required=required),
            )
        )
    if len(out) != 12 or set(registry(out)) != set(allowed):
        raise ValueError("unexpected FDB-v3 tool surface")
    return out, defaults


def input_pcm(path):
    data, rate = sf.read(path, dtype="float64", always_2d=True)
    if rate not in (16000, 48000) or data.shape[1] not in (1, 2):
        raise ValueError("unsupported released audio")
    mono = data.mean(axis=1)
    if rate != INPUT_RATE:
        mono = resample_poly(
            mono, 1, rate // INPUT_RATE, window=("kaiser", 5.0), padtype="constant"
        )
    if not np.isfinite(mono).all():
        raise ValueError("invalid audio")
    return np.clip(np.rint(mono * 32768), -32768, 32767).astype("<i2")


def summarize(values):
    if not values:
        return dict(count=0, p50=None, p99=None, max=None)
    v = np.asarray(values)
    return dict(
        count=len(v),
        p50=float(np.median(v)),
        p99=float(np.percentile(v, 99)),
        max=float(v.max()),
    )


class Client:
    def __init__(self, example_dir, registry_impl, tools, defaults):
        self.path = example_dir
        self.tools = tools
        self.schema = registry(tools)
        self.defaults = defaults
        self.mock = registry_impl
        self.events = []
        self.calls = []
        self.errors = []
        self.audio = []
        self.jobs = []
        self.sent = 0
        self.received = 0
        self.deltas = []
        self.started = 0
        self.session = None
        self.first = None
        self.end = None
        self.stream = None
        self.wire = []

    def stamp(self):
        return time.monotonic() - self.started

    async def call(self, ws, event, record):
        name = record["function"]
        args = record["args"]
        at = time.time()
        record.update(
            timestamp_start=at, start_s=self.stamp(), samples_at_start=self.sent
        )

        def execute():
            record["mock_started_s"] = self.stamp()
            try:
                return self.mock.call(name, **args)
            finally:
                record["mock_finished_s"] = self.stamp()

        try:
            result = await asyncio.to_thread(execute)
        except Exception as error:
            result = {"status": "error", "message": str(error)}
        record.update(
            result=result,
            end_s=self.stamp(),
            timestamp_end=time.time(),
            samples_at_end=self.sent,
        )
        if result.get("status") != "success":
            self.errors.append(dict(tool=name, reason="mock_error"))
        await reply(ws, event["id"], result)
        record["result_sent_s"] = self.stamp()

    async def send(self, ws, wave):
        for offset in range(0, len(wave), FRAME_IN):
            part = wave[offset : offset + FRAME_IN]
            target = offset / INPUT_RATE
            await asyncio.sleep(max(0.0, target - self.stamp()))
            at = self.stamp()
            await self.stream.append(part, barge_in=self.mock is None)
            self.sent += len(part)
            self.deltas.append(
                (offset, at, self.stamp(), level(part.astype(np.float32) / 32768))
            )
        await asyncio.sleep(max(0.0, len(wave) / INPUT_RATE - self.stamp()))
        await self.stream.finish()

    async def receive(self, ws):
        async for kind, row in self.stream.observations():
            now = self.stamp()
            if kind == "pcm":
                frame, rms = row["frame"], row["rms"]
                if rms >= AUDIBLE_RMS and self.first is None:
                    self.first = now
                self.audio.append(
                    (now, None, row["turn"], row["epoch"], self.sent, frame, rms)
                )
                self.received += len(frame)
                continue
            event = dict(
                row,
                type=kind,
                client_s=now,
                client_input_sample=self.sent,
                client_output_sample=self.received,
            )
            self.wire.append(event)
            if kind == "tool_call":
                name = event["name"]
                self.schema[name].check(event["arguments"])
                args = {**self.defaults[name], **event["arguments"]}
                record = dict(
                    function=name,
                    args=args,
                    id=event["id"],
                    raw_args=event["arguments"],
                    call_s=now,
                )
                self.calls.append(record)
                self.jobs.append(asyncio.create_task(self.call(ws, event, record)))
            elif kind in {"tool.received", "tool.applied"}:
                rec = next(c for c in self.calls if c["id"] == event["id"])
                rec[kind.split(".")[1] + "_s"] = now
            elif kind == "tool.invalid":
                self.errors.append(event)
            elif kind == "released":
                self.end = event

    def reconcile(self):
        """Match wire IDs and packet counts to local worker evidence after drain."""
        records = self.stream.records
        if records.path is None:
            self.events = self.wire
            for unit in self.events:
                if unit["type"] == "unit":
                    unit["lag_ms"] = (
                        unit["client_s"] - unit["input_sample"] / INPUT_RATE
                    ) * 1000
                    unit["miss"] = unit["lag_ms"] > 1000
            return
        self.events = records.rows
        for unit in (e for e in self.wire if e["type"] == "unit"):
            records.units[unit["index"]]["client_s"] = unit["client_s"]
        by_id = {(r["type"], r["id"]): r for r in self.wire if "id" in r}
        cuts = {r["epoch"]: r for r in self.wire if r["type"] == "audio.interrupted"}
        cursor = 0
        for event in self.events:
            kind = event["type"]
            if kind == "playout":
                t, _, rid, epoch, sent, frame, rms = self.audio[cursor]
                if (rid, epoch, len(frame)) != (
                    event["response_id"],
                    event["epoch"],
                    event["samples"],
                ):
                    raise ValueError("Mismatched audio response or epoch")
                self.audio[cursor] = (
                    t,
                    event["media_us"],
                    event["turn"],
                    epoch,
                    sent,
                    frame,
                    rms,
                )
                cursor += 1
            elif kind in {"tool_call", "tool.received", "tool.applied"}:
                measured = by_id[kind, event["id"]]
                if kind == "tool_call":
                    if event["name"] != measured["name"]:
                        raise ValueError("Mismatched function name")
                    event["arguments"] = measured["arguments"]
                event["client_s"] = measured["client_s"]
            elif kind == "audio.interrupted":
                cut = cuts[event["epoch"]]
                if event["output_sample"] != cut["output_sample"]:
                    raise ValueError("Mismatched cancellation cursor")
                for field in ("client_s", "reason", "onset_sample"):
                    event[field] = cut[field]
        if cursor != len(self.audio):
            raise ValueError("Missing worker playout records")

    async def replay(self, pcm):
        port = int(os.getenv("FL_DUPLEX_PORT", "8000"))
        async with connect(
            "ws://127.0.0.1:" + str(port) + PATH,
            compression=None,
            proxy=None,
            close_timeout=3,
            max_size=131072,
        ) as ws:
            self.stream = RealtimeStream(ws)
            await self.stream.configure(self.tools, video=False)
            self.session = self.stream.key
            target = os.environ.pop("FL_DUPLEX_START", None)
            if target:
                ahead = float(target) - time.monotonic()
                if not 0 <= ahead <= 30:
                    raise ValueError("missed capacity alignment window")
                await asyncio.sleep(ahead)
            self.started = time.monotonic()
            tx = asyncio.create_task(self.send(ws, pcm))
            rx = asyncio.create_task(self.receive(ws))
            try:
                await asyncio.gather(tx, rx)
                if self.jobs:
                    await asyncio.gather(*self.jobs)
                self.reconcile()
                if (
                    self.end["samples"] != len(pcm)
                    or self.end["output_samples"] != self.received
                ):
                    raise ValueError("media counts differ")
            finally:
                for task in [tx, rx, *self.jobs]:
                    task.cancel()
                await asyncio.gather(tx, rx, *self.jobs, return_exceptions=True)

    def save(self):
        def store_jsonl(path, rows):
            with (self.path / path).open("w") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

        store_jsonl("events.jsonl", self.events)
        store_jsonl("observations.jsonl", self.wire)
        store_jsonl(
            "input.clock.jsonl",
            (
                dict(sample=i, at_s=t, sent_s=sent, rms=rms)
                for i, t, sent, rms in self.deltas
            ),
        )
        store_jsonl(
            "output.clock.jsonl",
            (
                dict(
                    at_s=t,
                    media_us=us,
                    turn=turn,
                    epoch=epoch,
                    input_sample=offset,
                    length=len(frame),
                    rms=rms,
                )
                for t, us, turn, epoch, offset, frame, rms in self.audio
            ),
        )
        if self.mock is not None:
            # Record the injector's own observations. Keep unambiguous matches
            # only; concurrent calls to the same name may finish out of order.
            logs = self.mock.injector.call_log
            store_jsonl("mock_delays.jsonl", (vars(e) for e in logs))
            for c in self.calls:
                matches = [
                    e
                    for e in logs
                    if e.api_name == c["function"]
                    and c.get("timestamp_start", float("inf"))
                    <= e.timestamp
                    <= c.get("timestamp_end", 0.0)
                ]
                if len(matches) == 1:
                    c["injected_ms"] = matches[0].injected_delay_ms
                    c["latency_profile"] = matches[0].profile_name
        # Reconstruct the *received* stream in wall-clock time. Never concatenate
        # bursts over deliberate gaps or over an interrupted response.
        pos = 0
        timeline = []
        for now, _, _, _, _, frame, _ in self.audio:
            index = max(pos, round(now * OUTPUT_RATE))
            timeline.append((index, frame))
            pos = index + len(frame)
        length = max(pos, round(self.sent * OUTPUT_RATE / INPUT_RATE))
        audio = np.zeros(length, dtype=np.int16)
        for index, frame in timeline:
            audio[index : index + len(frame)] = frame
        if len(audio):
            sf.write(
                self.path / f"output_{PROVIDER}.wav",
                audio,
                OUTPUT_RATE,
                subtype="PCM_16",
            )
        units = [e for e in self.events if e["type"] == "unit"]
        audible = [
            (t, turn, ep, offset, rms)
            for t, _, turn, ep, offset, _, rms in self.audio
            if rms >= AUDIBLE_RMS
        ]
        overlaps = []
        in_rms = [row[-1] for row in self.deltas]
        threshold = (
            max(AUDIBLE_RMS, 0.09 * np.percentile(in_rms, 99)) if in_rms else 1.0
        )
        for t, turn, epoch, offset, rms in audible:
            if (
                offset
                and offset < self.sent
                and in_rms[(offset - 1) // FRAME_IN] >= threshold
            ):
                overlaps.append(t)
        cuts = []
        for e in self.events:
            if e["type"] != "audio.interrupted":
                continue
            start = (
                e["onset_sample"] / INPUT_RATE
                if e["onset_sample"] is not None
                else e["client_s"]
            )
            concurrent = [
                t
                for t, _, epoch, _, _ in audible
                if epoch == e["epoch"] and start <= t <= e["client_s"]
            ]
            resume = next(
                (
                    t
                    for t, _, epoch, _, _ in audible
                    if epoch > e["epoch"] and t > e["client_s"]
                ),
                None,
            )
            cuts.append(
                dict(
                    start_s=start,
                    reason=e["reason"],
                    audible_overlap_frames=len(concurrent),
                    cancel_ms=1000 * (e["client_s"] - start),
                    stop_ms=1000 * (max(concurrent) + 0.020 - start)
                    if concurrent
                    else None,
                    resume_s=resume,
                )
            )
        for call in self.calls:
            call["first_sound_after_apply_s"] = next(
                (
                    t
                    for t, _, _, _, _ in audible
                    if t >= call.get("applied_s", float("inf"))
                ),
                None,
            )
        lags = [e["lag_ms"] for e in units]
        deviations = [1000 * (t - i / INPUT_RATE) for i, t, _, _ in self.deltas]
        sent_lag = [1000 * (t - i / INPUT_RATE) for i, _, t, _ in self.deltas]
        underruns = [
            e["gap_ms"] for e in self.events if e["type"] == "playback.underrun"
        ]
        stages = [e for e in self.events if e["type"] in ("unit", "tool.step")]
        timing = {
            stage: summarize(
                [e["ms"][stage] for e in stages if stage in e.get("ms", {})]
            )
            for stage in (
                "encoder",
                "thinker",
                "talker",
                "vocoder",
                "results",
                "decision",
                "all",
            )
        }
        return dict(
            session=self.session,
            unit_clock="worker"
            if self.stream
            and getattr(self.stream, "records", None)
            and self.stream.records.path
            else "client",
            start_monotonic_s=self.started,
            input_samples=self.sent,
            output_samples=self.received,
            first_speech_s=self.first,
            audible_frames=len(audible),
            overlap_frames=len(overlaps),
            first_overlap_s=overlaps[0] if overlaps else None,
            interruptions=cuts,
            unit_lag_ms=summarize(lags),
            unit_misses=sum(int(e["miss"]) for e in units),
            unit_miss_rate=(sum(int(e["miss"]) for e in units) / len(units))
            if units
            else None,
            input_lag_ms=summarize(deviations),
            input_send_ms=summarize(sent_lag),
            late_sends=sum(abs(x) > 20 for x in sent_lag),
            late_frames=sum(abs(x) > 20 for x in deviations),
            underrun_ms=summarize(underruns),
            time_ms=timing,
            tool_errors=self.errors,
            closed=self.end,
        )


def process_single(
    pid, example_id, input_path, provider, data, asr_model, asr_only=False, force=False
):
    """Keep scenario labels out of the inference path. Use only the microphone WAV."""
    from mock_apis import MockAPIRegistry

    if provider != PROVIDER or asr_model is not None or asr_only:
        raise ValueError("local FL run expects audio, without hosted ASR")
    root = input_path.parent
    result_path = root / f"result_{provider}.json"
    if result_path.exists() and not force:
        return None
    tools, defaults = schemas(HERE / "lk_agent_tool.py", MockAPIRegistry.FUNCTIONS)
    random.seed(SEED)
    api = MockAPIRegistry(latency_profile="instant")
    client = Client(root, api, tools, defaults)
    result = dict(
        pid=pid,
        example_id=example_id,
        provider=provider,
        evaluated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        asr="not_evaluated",
        transcript="",
        transport="OpenAI Realtime, Omni native sample clock",
        seed=SEED,
    )
    try:
        wav = input_pcm(input_path)
        result["pcm_sha256"] = hashlib.sha256(wav.tobytes()).hexdigest()
        asyncio.run(client.replay(wav))
        result["status"] = "completed" if client.first is not None else "no_output"
        if client.end["unapplied"]:
            result.update(
                status="unapplied_result",
                error="conversation closed with unapplied tool IDs",
            )
    except Exception as exc:
        result.update(status="inference_error", error=repr(exc))
    result["actual_tool_calls"] = client.calls
    result["latency"] = client.save()
    output = root / f"output_{provider}.wav"
    if output.exists():
        result["output_wav_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    result["category"] = data[example_id]["domain"]
    result["title"] = data[example_id]["title"]
    tmp = result_path.with_suffix(".partial")
    tmp.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    tmp.replace(result_path)
    return result
