# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


"""OpenAI Realtime over the duplex worker's existing bounded queues."""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import suppress
from time import monotonic
from urllib.parse import parse_qs, urlsplit

import numpy as np

from .protocol import INPUT_RATE, SpeechDetector
from .frame_stack import stack_frames
from .realtime_media import (
    InvalidEvent,
    Microphone,
    Settings,
    decode,
    decode_image,
    fields,
    identifier,
    validate_clock,
)
from .realtime_output import Output, uid
from .server import MediaLoop
from .metrics import SessionMetrics
from .tools import response_tokens, strict_json

logger = logging.getLogger(__name__)


class RealtimeConnection(MediaLoop):
    def __init__(
        self, ws, worker, key, *, model, vision=False, trace_dir=None, **kwargs
    ):
        super().__init__(worker, key, **kwargs)
        self.ws = ws
        self.started = self.cancel_requested = False
        self.trace_dir = trace_dir
        self.metrics = None
        self.model = model
        self.omni = vision
        self.settings = Settings.parse({"type": "realtime"}, model)
        self.project = Output(self.send)
        self.lock = asyncio.Lock()
        self.calls = {}
        self.replies = {}
        self.event_id = None
        self.end_id = None
        self.sequence = self.accepted = self.discarded = 0
        self.start_sample = self.unit = 0
        self.item_ids = set()
        self.media = asyncio.Queue(maxsize=self.input.maxsize + 1)
        self.partial = np.zeros(INPUT_RATE, dtype=np.float32)
        self.size = self.heard = 0
        self.frame = None
        self.frames = []
        self.last_frame_stamp = None
        self.geometry = None
        self.mic = None

    async def send(self, kind, **data):
        await self.ws.send(
            json.dumps(
                dict(type=kind, event_id=uid("evt"), **data),
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            )
        )

    async def error(
        self, message, code="invalid_request", param=None, *, fatal=False, ref=None
    ):
        info = dict(
            type="server_error" if fatal else "invalid_request_error",
            code=code,
            message=message,
            param=param,
            event_id=ref,
        )
        await self.send("error", error=info, sglang={"fatal": fatal})

    async def open(self):
        query = parse_qs(urlsplit(self.ws.request.path).query, keep_blank_values=True)
        if query.get("model", [self.model]) != [self.model]:
            raise InvalidEvent(
                "The requested model is not served here",
                "model",
                code="model_not_found",
            )
        await self.send(
            "session.created",
            session=self.settings.describe(self.key, self.model, self.omni),
        )

    async def configure(self, session, *, ack=True):
        if self.started:
            if session != {}:
                raise InvalidEvent(
                    "Session settings are fixed after admission",
                    "session",
                    code="invalid_state",
                )
        else:
            settings = Settings.parse(session, self.model)
            if settings.stack_frames > 1 and not self.omni:
                raise InvalidEvent(
                    "Image input is unavailable on this model",
                    "session.sglang.stack_frames",
                    code="not_supported",
                )
            try:
                info = await self.worker(
                    "start",
                    self.key,
                    settings.registry,
                    *(("realtime",) if self.omni else ()),
                )
            except BufferError as e:
                raise InvalidEvent(
                    "No free session slots", code="admission_rejected"
                ) from e
            self.started = True
            if self.trace_dir is not None:
                self.metrics = SessionMetrics(self.trace_dir, self.key)
                self.metrics.write(
                    0, "admitted", native_full_duplex=True, seed=info.get("seed")
                )
            self.settings = settings
            self.project.native = settings.omni
            # The native Omni profile grants client cancel but no automatic
            # server interrupt. The model still receives every speech frame.
            self.server_interrupt = not settings.omni
            self.mic = Microphone(settings.rate)
        if ack:
            await self.send(
                "session.updated",
                client_event_id=self.event_id,
                session=self.settings.describe(self.key, self.model, self.omni),
            )

    def ms(self, samples):
        return samples * 1000 / self.settings.rate

    def submit_unit(self, end):
        if self.frames:
            self.frame = (
                self.frames[0] if len(self.frames) == 1 else stack_frames(self.frames)
            )
        self.queue(self.partial, self.heard)
        self.frames.clear()
        self.last_frame_stamp = None
        self.media.put_nowait(
            dict(
                unit_id=f"unit_{self.unit}",
                media_time={
                    "t_start_ms": self.ms(self.start_sample),
                    "duration_ms": self.ms(end - self.start_sample),
                },
            )
        )
        self.unit += 1
        self.start_sample = end
        self.partial = np.zeros_like(self.partial)
        self.size = self.heard = 0

    async def feed(self, pcm, *, final=False):
        for frame in self.mic.frames(pcm, final=final):
            await self.detect(frame)
            if self.speech.confirmed and self.speech.hot:
                self.heard += len(frame)
            self.partial[self.size : self.size + len(frame)] = frame
            self.size += len(frame)
            if self.size == INPUT_RATE:
                self.submit_unit(
                    min(self.accepted, self.start_sample + self.settings.rate)
                )
        if final and self.size:
            self.submit_unit(self.accepted)

    async def append(self, event):
        rate = self.settings.rate
        data = decode(event.get("audio"), rate * 2, "audio")
        if len(data) % 2:
            raise InvalidEvent("Expected whole PCM16 samples", "audio")
        if "sglang" in event:
            validate_clock(event["sglang"], self.sequence, self.ms(self.accepted))
        if (
            self.input.full()
            and self.accepted - self.start_sample + len(data) // 2 >= rate
        ):
            raise InvalidEvent(
                "Input backlog full, retry this packet", code="buffer_overflow"
            )
        if self.origin is None:
            self.origin = monotonic()
        self.accepted += len(data) // 2
        await self.feed(data)
        if self.settings.omni or "sglang" in event:
            await self.send(
                "sglang.input_audio.accepted",
                client_event_id=self.event_id,
                seq=self.sequence,
                accepted_end_ms=self.ms(self.accepted),
            )
        self.sequence += 1

    async def image(self, value, stamp, mime=None):
        if not self.omni:
            raise InvalidEvent(
                "Image input is unavailable on this model",
                "image",
                code="not_supported",
            )
        start = self.ms(self.start_sample)
        if (
            type(stamp) not in (float, int)
            or not start <= stamp < start + 1000
            or (self.last_frame_stamp is not None and stamp < self.last_frame_stamp)
        ):
            raise InvalidEvent(
                "Expected an ordered image in the current uncommitted unit",
                "image",
                code="invalid_state",
            )
        if len(self.frames) >= self.settings.stack_frames:
            raise InvalidEvent(
                "Unit frame count exceeds limit", "image", code="buffer_overflow"
            )
        frame = await asyncio.to_thread(decode_image, value, mime)
        if self.geometry and frame.shape != self.geometry:
            raise InvalidEvent("Image dimensions must remain constant", "image")
        self.geometry = frame.shape
        self.frames.append(frame)
        self.last_frame_stamp = stamp

    async def clear(self):
        count = self.accepted - self.start_sample
        self.discarded += count
        self.start_sample = self.accepted
        self.samples = round(self.accepted * INPUT_RATE / self.settings.rate)
        self.partial.fill(0)
        self.size = self.heard = 0
        self.frame = None
        self.frames.clear()
        self.last_frame_stamp = None
        self.speech = SpeechDetector()
        self.mic = Microphone(self.settings.rate)
        await self.send(
            "input_audio_buffer.cleared",
            client_event_id=self.event_id,
            sglang=dict(discarded_ms=self.ms(count)),
        )

    async def end(self):
        if self.frames and self.accepted == self.start_sample:
            raise InvalidEvent("Image needs audio for its unit", "image")
        if self.input.full() and self.accepted > self.start_sample:
            raise InvalidEvent("Input queue full", code="buffer_overflow")
        self.end_id = self.event_id
        self.ended = True
        await self.feed(b"", final=True)
        await self.send(
            "sglang.input_audio.ended",
            accepted_end_ms=self.ms(self.accepted),
            tail_policy="pad",
            client_event_id=self.end_id,
        )
        await self.input.put(None)

    async def item(self, item):
        if not isinstance(item, dict):
            raise InvalidEvent("Expected a conversation item", "item")
        kind = item.get("type")
        item_id = identifier(item.get("id", uid("item")), "item.id")
        if item_id in self.item_ids or item_id in self.project.predecessors:
            raise InvalidEvent("Duplicate item ID", "item.id")
        entry = {
            **item,
            "id": item_id,
            "object": "realtime.item",
            "status": "in_progress",
        }
        if kind == "message":
            fields(item, ("type", "id", "role", "content"), "item")
            content = item.get("content")
            if (
                self.ended
                or item.get("role") != "user"
                or not isinstance(content, list)
                or len(content) != 1
            ):
                raise InvalidEvent(
                    "Only one user input_image in an open unit is supported", "item"
                )
            part = fields(content[0], ("type", "image_url", "detail"), "item.content")
            url = part.get("image_url")
            if (
                part.get("type") != "input_image"
                or part.get("detail", "auto") != "auto"
                or not isinstance(url, str)
                or not url.startswith(
                    ("data:image/png;base64,", "data:image/jpeg;base64,")
                )
            ):
                raise InvalidEvent(
                    "Expected input_image with an inline JPEG or PNG data URL",
                    "item.content",
                )
            prefix, value = url.split(",", 1)
            await self.image(value, self.ms(self.start_sample), prefix[5:-7])
            async with self.lock:
                await self.project.conversation(entry, "added")
                await self.project.conversation(
                    {**entry, "status": "completed"}, "done"
                )
        elif kind == "function_call_output":
            fields(item, ("type", "id", "call_id", "output"), "item")
            wire = identifier(item.get("call_id"), "item.call_id")
            cid = self.calls.get(wire)
            if cid not in self.pending or self.issued[cid][1].is_set():
                raise InvalidEvent(
                    "Unknown, stale or duplicate call_id", "item.call_id"
                )
            value = item.get("output")
            if not isinstance(value, str) or len(value) > 4096:
                raise InvalidEvent("Expected a bounded output string", "item.output")
            try:
                result = strict_json(value)
            except ValueError:
                result = value
            # Bound the serialized worker payload before retiring the pending ID.
            response_tokens(cid, self.pending[cid], result)
            if not self.ended and self.input.full():
                raise InvalidEvent("Tool reply queue full", code="buffer_overflow")
            self.replies[cid] = entry
            del self.calls[wire]
            await self.accept_reply(cid, self.pending[cid], result)
        else:
            raise InvalidEvent(
                "Expected a function_call_output or input_image",
                "item.type",
                code="not_supported",
            )

        self.item_ids.add(item_id)

    async def command(self, event):
        kind = event.get("type")
        allowed = {
            "session.update": ("session",),
            "session.close": (),
            "input_audio_buffer.append": ("audio", "sglang"),
            "input_audio_buffer.clear": (),
            "sglang.input_audio.end": (),
            "sglang.input_image.append": ("image", "sglang"),
            "conversation.item.create": ("item",),
            "response.cancel": ("response_id",),
        }
        if kind in ("response.create", "input_audio_buffer.commit"):
            raise InvalidEvent(
                "Native duplex generates from continuous input", code="not_applicable"
            )
        if not isinstance(kind, str) or kind not in allowed:
            raise InvalidEvent(
                "Unsupported Realtime event", "type", code="not_supported"
            )
        fields(event, ("type", "event_id", *allowed[kind]), "event")
        if kind == "session.update":
            await self.configure(event.get("session"))
            return
        if kind == "session.close":
            self.cancel_requested = True
            if self.started:
                await self.cut("close")
            else:
                await self.closed()
            return
        if self.ended and kind not in ("conversation.item.create", "response.cancel"):
            raise InvalidEvent("Input already ended", code="invalid_state")
        if not self.started:
            if kind not in ("input_audio_buffer.append", "conversation.item.create"):
                raise InvalidEvent("Send session.update first", code="invalid_state")
            await self.configure({"type": "realtime"}, ack=False)
        if kind == "input_audio_buffer.append":
            await self.append(event)
        elif kind == "input_audio_buffer.clear":
            await self.clear()
        elif kind == "sglang.input_audio.end":
            await self.end()
        elif kind == "sglang.input_image.append":
            meta = fields(event.get("sglang"), ("t_ms",), "sglang")
            await self.image(event.get("image"), meta.get("t_ms"))
            await self.send(
                "sglang.input_image.accepted",
                unit_id=f"unit_{self.unit}",
                client_event_id=self.event_id,
            )
        elif kind == "conversation.item.create":
            await self.item(event.get("item"))
        elif kind == "response.cancel":
            active = [r.id for r in self.project.turns.values()]
            if not active or (
                "response_id" in event and event["response_id"] not in active
            ):
                raise InvalidEvent(
                    "No matching active response",
                    "response_id",
                    code="response_cancel_not_active",
                )
            await self.cut("client")

    async def read(self):
        self.event_id = None
        raw = await asyncio.wait_for(self.ws.recv(), timeout=45 if self.started else 10)
        if not isinstance(raw, str):
            raise InvalidEvent("Expected a JSON text event")
        event = strict_json(raw)
        if not isinstance(event, dict):
            raise InvalidEvent("Expected a JSON object")
        if "event_id" in event:
            self.event_id = identifier(event["event_id"], "event_id")
        if len(raw.encode()) > 32768 and event.get("type") not in (
            "input_audio_buffer.append",
            "sglang.input_image.append",
            "conversation.item.create",
        ):
            raise InvalidEvent("Control event too large")
        return event

    async def receive(self):
        while not self.cancel_requested:
            try:
                await self.command(await self.read())
            except InvalidEvent as exc:
                await self.error(str(exc), exc.code, exc.param, ref=self.event_id)
            except (ValueError, OverflowError, RecursionError):
                await self.error(
                    "Invalid JSON or out-of-range value", ref=self.event_id
                )

    async def closed(self):
        await self.send(
            "session.closed", reason="client_closed", client_event_id=self.event_id
        )

    async def drained(self):
        # Playout has finished and both KV reservations have been released.
        await self.project.finish_all()
        consumed = self.accepted - self.discarded
        logger.info(
            "Realtime released session=%s units=%d samples=%d",
            self.key,
            self.unit,
            consumed,
        )
        await self.send(
            "sglang.input_audio.drained",
            client_event_id=self.end_id,
            accepted_end_ms=self.ms(self.accepted),
            consumed_ms=self.ms(consumed),
            discarded_ms=self.ms(self.discarded),
            padding_ms=self.ms((-consumed) % self.settings.rate),
        )
        while True:
            try:
                event = await self.read()
            except asyncio.TimeoutError:
                return
            if event.get("type") == "session.close":
                await self.closed()
                return
            await self.error(
                "Session drained, expected session.close",
                code="invalid_state",
                ref=self.event_id,
            )

    async def send_audio(self, turn, epoch, chunk):
        async with self.lock:
            if epoch == self.epoch:
                await self.project.audio((epoch, turn), chunk)
                if self.metrics:
                    response = self.project.turns[(epoch, turn)]
                    self.metrics.write(
                        self.elapsed(),
                        "playout",
                        turn=turn,
                        epoch=epoch,
                        response_id=response.id,
                        seq=response.chunks - 1,
                        samples=len(chunk) // 2,
                    )

    async def event(self, message_type, **data):
        # Output fragments for one transition stay contiguous across the three
        # independent receive, inference and paced playout tasks.
        async with self.lock:
            if self.metrics and message_type != "tool_call":
                self.metrics.write(self.elapsed(), message_type, **data)
            await self.project_event(message_type, data)

    async def project_event(self, kind, d):
        if kind == "unit":
            media = self.media.get_nowait()
            if not d["stale"] and d["epoch"] == self.epoch:
                await self.project.transcript(
                    (d["epoch"], d["turn"]), d.get("text", "")
                )
            logger.info(
                "Realtime unit %s",
                json.dumps(
                    dict(
                        session=self.key,
                        unit=media["unit_id"],
                        turn=d["turn"],
                        epoch=d["epoch"],
                        input_sample=d["input_sample"],
                        miss=d["miss"],
                        lag_ms=d["lag_ms"],
                        ms=d.get("ms"),
                        visual_grid=d.get("visual_grid"),
                        visual_grids=d.get("visual_grids"),
                        input_frames=d.get("input_frames"),
                        prefill_tokens=d.get("prefill_tokens"),
                        reply_from_tool=d.get("reply_from_tool"),
                        audio_samples=d.get("audio_samples"),
                        stale=d["stale"],
                    )
                ),
            )
            if self.settings.omni:
                await self.send(
                    "sglang.unit.done", unit_id=media["unit_id"], sglang=media
                )
        elif kind == "audio.done":
            await self.project.finish((d["epoch"], d["turn"]))
        elif kind == "audio.interrupted":
            await self.project.finish_all(d["reason"])
            # The model uses per-session counters. A delayed result from another
            # socket or a cut epoch must never match a later counter.
            for wire, cid in list(self.calls.items()):
                if self.issued[cid][1].is_set():
                    del self.calls[wire], self.pending[cid], self.issued[cid]
                    await self.worker("discard", self.key, cid)
            if not self.pending:
                self.settled.set()
        elif kind == "tool_call":
            cid = d["id"]
            if self.issued[cid][1].is_set():
                self.pending.pop(cid)
                self.issued.pop(cid)
                await self.worker("discard", self.key, cid)
                if not self.pending:
                    self.settled.set()
                return
            wire = uid("call")
            self.calls[wire] = cid
            if self.metrics:
                self.metrics.write(self.elapsed(), kind, call_id=wire, **d)
            await self.project.call(wire, d["name"], d["arguments"])
        elif kind == "tool.received":
            await self.project.conversation(self.replies[d["id"]], "added")
        elif kind == "tool.applied":
            entry = self.replies.pop(d["id"])
            logger.info(
                "Realtime applied session=%s call=%s kv_before=%s kv_after=%s",
                self.key,
                entry["call_id"],
                d["kv_before"],
                d["kv_after"],
            )
            await self.project.conversation({**entry, "status": "completed"}, "done")
        elif kind in ("tool.invalid", "tool.timeout"):
            if kind == "tool.timeout":
                self.calls.clear()
            await self.error(
                "Invalid model function call"
                if kind == "tool.invalid"
                else "Function output timeout",
                code="invalid_function_call"
                if kind == "tool.invalid"
                else "function_output_timeout",
            )

    async def release(self):
        if not self.started:
            return
        self.started = False
        state = await self.worker("stop", self.key)
        logger.info(
            "Realtime stop session=%s active=%s pool=%s",
            self.key,
            state["active"],
            state["pool"],
        )
        if self.metrics:
            self.metrics.write(
                self.elapsed(),
                "released",
                samples=self.samples,
                output_samples=self.out_samples,
                epochs=self.epoch,
                unapplied=list(self.calls)
                + [r["call_id"] for r in self.replies.values()],
                pool=state["pool"],
                active=state["active"],
                calls=[state[k]["calls"] for k in ("thinker", "talker")],
                peak_allocated=state["peak_allocated"],
            )

    async def run(self):
        from websockets.exceptions import ConnectionClosed

        tasks = []
        try:
            await self.open()
            rx, compute, play = tasks = [
                asyncio.create_task(coro())
                for coro in (self.receive, self.infer, self.play)
            ]
            pending = set(tasks)
            while pending:
                done, pending = await asyncio.wait(
                    pending, return_when=asyncio.FIRST_COMPLETED
                )
                for task in done:
                    task.result()
                if rx in done:
                    return
                if play in done:
                    await compute
                    rx.cancel()
                    await asyncio.gather(rx, return_exceptions=True)
                    await self.release()
                    await self.drained()
                    return
        except ConnectionClosed:
            logger.info("peer disconnected session=%s", self.key)
        except InvalidEvent as exc:
            with suppress(ConnectionClosed):
                await self.error(str(exc), exc.code, exc.param, ref=self.event_id)
        except Exception as exc:
            logger.exception("failed session=%s", self.key)
            with suppress(ConnectionClosed):
                await self.error(
                    "Session failed: " + type(exc).__name__,
                    "server_error",
                    fatal=True,
                    ref=self.event_id,
                )
        finally:
            self.abort.set()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            try:
                if self.started:
                    await self.release()
                    if self.cancel_requested:
                        with suppress(ConnectionClosed):
                            await self.closed()
            finally:
                if self.metrics:
                    self.metrics.close()
