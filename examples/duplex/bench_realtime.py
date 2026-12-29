# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


"""Native Realtime transactions shared by the local replay clients."""

from __future__ import annotations

import asyncio
import base64
import json
import math
import os
from pathlib import Path
import re
from time import monotonic

import numpy as np

from sglang_fl.duplex.protocol import (
    AUDIBLE_RMS,
    FRAME_IN,
    FRAME_OUT,
    INPUT_RATE,
    OUTPUT_RATE,
    SpeechDetector,
    level,
)
from sglang_fl.duplex.tools import strict_json


async def send(ws, kind, **fields):
    await ws.send(
        json.dumps(dict(type=kind, **fields), allow_nan=False, separators=(",", ":"))
    )


async def reply(ws, call_id, value):
    await send(
        ws,
        "conversation.item.create",
        item=dict(
            type="function_call_output",
            call_id=call_id,
            output=json.dumps(
                value, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ),
        ),
    )


class Rejected(RuntimeError):
    """Admission failed before the first media frame."""


class Records:
    """Join optional local worker measurements to actual WebSocket receipts."""

    def __init__(self, key):
        self.session = key
        self.rows = []
        self.offset = 0
        self.units = []
        folder = os.getenv("FL_DUPLEX_TRACE_DIR")
        self.path = None
        if folder:
            if not re.fullmatch("[0-9a-f]{24}", key):
                raise ValueError("Invalid FL session ID")
            self.path = Path(folder) / (key + ".jsonl")

    def read(self):
        if self.path is None:
            return
        with self.path.open("rb") as f:
            f.seek(self.offset)
            for line in f:
                if not line.endswith(b"\n"):
                    break
                row = json.loads(line)
                if (
                    row["session_id"] != self.session
                    or row["event"] != len(self.rows) + 1
                ):
                    raise ValueError("Mismatched local measurements")
                if row["type"] == "unit":
                    self.units.append(row)
                self.rows.append(row)
                self.offset += len(line)

    def released(self):
        self.read()
        if self.path is None:
            return {}
        if not self.rows or self.rows[-1]["type"] != "released":
            raise ValueError("Missing worker release record")
        return self.rows[-1]


class RealtimeStream:
    """Native 16 kHz sample clock with standard function and audio events."""

    def __init__(self, ws):
        self.ws = ws
        self.sent = self.received = self.units = self.ack = self.epoch = 0
        self.images = self.images_acked = 0
        self.events = set()
        self.responses = {}
        self.calls = {}
        self.cut = None
        self.vad = SpeechDetector()
        self.speaking = None
        self.last_audible = -1.0
        self.drained = self.stopping = False

    async def recv(self, timeout=60):
        raw = await asyncio.wait_for(self.ws.recv(), timeout)
        if not isinstance(raw, str):
            raise ValueError("Realtime requires JSON text")
        e = json.loads(raw)
        if not e.get("event_id") or e["event_id"] in self.events:
            raise ValueError("Missing or repeated event ID")
        self.events.add(e["event_id"])
        if e["type"] == "error":
            error = e["error"]
            if error["code"] == "admission_rejected":
                raise Rejected(error["message"])
            if error["code"] != "invalid_function_call":
                raise RuntimeError(error)
        return e

    async def configure(self, tools=(), *, video=False, timeout=150):
        hello = await self.recv()
        if hello["type"] != "session.created":
            raise ValueError("Expected session.created")
        self.key = hello["session"]["id"]
        settings = dict(
            type="realtime",
            output_modalities=["audio"],
            audio={
                "input": {
                    "format": {"type": "audio/pcm", "rate": INPUT_RATE},
                    "turn_detection": None,
                },
                "output": {"format": {"type": "audio/pcm", "rate": OUTPUT_RATE}},
            },
            tools=[{**f, "type": "function"} for f in tools],
            tool_choice="auto",
            sglang={"interaction": "native"},
        )
        await send(self.ws, "session.update", session=settings)
        ready = await self.recv(timeout)
        if ready["type"] != "session.updated" or ready["session"]["id"] != self.key:
            raise ValueError("Session identity changed during configuration")
        grant = ready["session"]["sglang"]["granted"]
        if (
            not grant["native_full_duplex"]
            or grant["native_unit_ms"] != 1000
            or grant["input_audio_format"] != settings["audio"]["input"]["format"]
            or grant["output_audio_format"] != settings["audio"]["output"]["format"]
            or (video and "image" not in grant["input_modalities"])
        ):
            raise ValueError("Native media requirements were not granted")
        self.records = Records(self.key)
        return grant

    async def picture(self, encoded):
        if self.sent % INPUT_RATE or self.sent // INPUT_RATE != self.images:
            raise ValueError("Image is not aligned to its audio unit")
        await send(
            self.ws,
            "sglang.input_image.append",
            image=base64.b64encode(encoded).decode("ascii"),
            sglang={"t_ms": self.images * 1000},
        )
        self.images += 1

    async def cancel(self, onset=None):
        if self.cut is not None or self.speaking is None:
            raise ValueError("No active response to stop")
        target = self.speaking
        self.cut = (target, onset)
        await send(self.ws, "response.cancel", response_id=target)

    async def append(self, pcm, *, barge_in=False):
        if not 0 < len(pcm) <= FRAME_IN or self.sent % FRAME_IN:
            raise ValueError(
                "Expected paced 20 ms samples with only a possible short tail"
            )
        if barge_in:
            # The Omni native grant disables automatic server interruptions.
            # Use the same live onset detector on already captured microphone samples.
            self.vad.update(pcm.astype(np.float32) / 32768, self.sent)
            if (
                self.vad.just_confirmed
                and self.speaking is not None
                and self.cut is None
                and monotonic() - self.last_audible < 0.16
            ):
                await self.cancel(self.vad.onset)
        await send(
            self.ws,
            "input_audio_buffer.append",
            audio=base64.b64encode(pcm.astype("<i2", copy=False).tobytes()).decode(
                "ascii"
            ),
            sglang={
                "seq": self.sent // FRAME_IN,
                "t_start_ms": self.sent * 1000 / INPUT_RATE,
            },
        )
        self.sent += len(pcm)

    async def stop(self):
        self.stopping = True
        await send(self.ws, "session.close")

    async def finish(self):
        await send(self.ws, "sglang.input_audio.end")

    def unit(self, e):
        i = self.units
        media = e["sglang"]["media_time"]
        start = media["t_start_ms"]
        n = round((start + media["duration_ms"]) * INPUT_RATE / 1000)
        if (
            e["unit_id"] != f"unit_{i}"
            or start != i * 1000
            or n != min(self.sent, (i + 1) * INPUT_RATE)
        ):
            raise ValueError("Incorrect unit sequence or media clock")
        self.units += 1
        if self.records.path:
            self.records.read()
            row = self.records.units[i]
            if row["input_sample"] != n or row["index"] != i:
                raise ValueError("Incorrect worker unit")
            return row
        return dict(index=i, input_sample=n)

    def audio(self, e):
        rid = e["response_id"]
        seq = e["sglang"]["chunk_seq"]
        if self.responses.get(rid) != seq:
            raise ValueError("Interrupted, unannounced or reordered audio")
        raw = base64.b64decode(e["delta"], validate=True)
        frame = np.frombuffer(raw, dtype="<i2")
        if not 0 < len(frame) <= FRAME_OUT:
            raise ValueError("Invalid output frame length")
        self.responses[rid] += 1
        rms = level(frame.astype(np.float32) / 32768)
        if rms >= AUDIBLE_RMS:
            self.last_audible = monotonic()
        self.speaking = rid
        row = dict(
            offset=self.received,
            turn=rid,
            epoch=self.epoch,
            frame=frame,
            rms=rms,
            seq=seq,
        )
        self.received += len(frame)
        return row

    async def observations(self):
        """Yield local measurements, never send these rows as protocol events."""
        while True:
            e = await self.recv()
            k = e["type"]
            if k == "sglang.input_audio.accepted":
                if (
                    e["seq"] != self.ack
                    or e["accepted_end_ms"]
                    != min(self.sent, (self.ack + 1) * FRAME_IN) * 1000 / INPUT_RATE
                ):
                    raise ValueError("Incorrect input acknowledgement")
                self.ack += 1
            elif k == "sglang.input_image.accepted":
                if e["unit_id"] != f"unit_{self.images_acked}":
                    raise ValueError("Incorrect image acknowledgement")
                self.images_acked += 1
            elif k == "sglang.unit.done":
                yield "unit", self.unit(e)
            elif k == "response.created":
                rid = e["response"]["id"]
                if rid in self.responses:
                    raise ValueError("Repeated response")
                self.responses[rid] = 0
            elif k == "response.output_audio.delta":
                yield "pcm", self.audio(e)
            elif k == "response.function_call_arguments.done":
                cid = e["call_id"]
                if cid in self.calls or e["response_id"] not in self.responses:
                    raise ValueError("Repeated or unassociated call")
                self.calls[cid] = "issued"
                yield (
                    "tool_call",
                    dict(id=cid, name=e["name"], arguments=strict_json(e["arguments"])),
                )
            elif k in ("conversation.item.added", "conversation.item.done"):
                item = e["item"]
                if item["type"] != "function_call_output":
                    continue
                cid = item["call_id"]
                expected, stage = (
                    ("issued", "received")
                    if k.endswith(".added")
                    else ("received", "applied")
                )
                if self.calls.get(cid) != expected:
                    raise ValueError("Unknown, repeated or out-of-order function reply")
                self.calls[cid] = stage
                yield "tool." + stage, dict(id=cid)
            elif k == "error":
                yield "tool.invalid", dict(reason=e["error"]["message"])
            elif k == "response.done":
                response = e["response"]
                rid = response["id"]
                chunks = self.responses.pop(rid)
                if self.speaking == rid:
                    self.speaking = None
                if response["status"] == "cancelled":
                    if self.stopping:
                        continue
                    if self.cut is None or self.cut[0] != rid:
                        raise ValueError("Unrequested cancellation")
                    _, onset = self.cut
                    self.cut = None
                    self.epoch += 1
                    yield (
                        "audio.interrupted",
                        dict(
                            reason="speech" if onset is not None else "client",
                            onset_sample=onset,
                            epoch=self.epoch - 1,
                            next_epoch=self.epoch,
                            output_sample=self.received,
                        ),
                    )
                elif response["status"] != "completed":
                    raise RuntimeError("Response did not complete")
                elif chunks:
                    yield "audio.done", dict(turn=rid, epoch=self.epoch)
            elif k == "sglang.input_audio.drained":
                if (
                    self.responses
                    or self.cut
                    or self.drained
                    or e["consumed_ms"] != self.sent * 1000 / INPUT_RATE
                    or e["discarded_ms"] != 0
                    or self.ack != math.ceil(self.sent / FRAME_IN)
                    or self.units != math.ceil(self.sent / INPUT_RATE)
                    or self.images != self.images_acked
                    or any(v != "applied" for v in self.calls.values())
                ):
                    raise ValueError("Incomplete media or function acknowledgements")
                self.drained = True
                await send(self.ws, "session.close")
            elif k == "session.closed":
                if not self.drained and not self.stopping:
                    raise ValueError("Session closed before drain")
                status = self.records.released()
                if status and (
                    status["unapplied"]
                    or (
                        not self.stopping
                        and (
                            status["output_samples"] != self.received
                            or status["samples"] != self.sent
                        )
                    )
                ):
                    raise ValueError("Worker and client totals differ")
                if self.stopping and self.ack != math.ceil(self.sent / FRAME_IN):
                    raise ValueError("Close overtook an input acknowledgement")
                yield (
                    "released",
                    status
                    or dict(
                        samples=self.sent, output_samples=self.received, unapplied=[]
                    ),
                )
                return
