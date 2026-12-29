# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


"""A bounded duplex WebSocket with independent capture, inference and playout."""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
import signal
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from time import monotonic
from urllib.parse import urlsplit

import numpy as np

from .protocol import (
    AUDIBLE_RMS,
    FRAME_IN,
    FRAME_MS,
    FRAME_OUT,
    INPUT_RATE,
    OUTPUT,
    OUTPUT_RATE,
    PATH,
    VERSION,
    SpeechDetector,
    level,
    unpack,
)
from .tools import registry, strict_json

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolReply:
    value: tuple
    epoch: int
    abort: threading.Event
    received: float


class Connection:
    def __init__(self, ws, worker, key):
        self.ws = ws
        self.worker = worker
        self.key = key
        self.origin = None
        self.frame = None
        self.samples = 0
        self.out_samples = 0
        self.epoch = 0
        self.cut_signal = asyncio.Event()
        self.abort = threading.Event()
        self.input = asyncio.Queue(maxsize=8)
        self.output = asyncio.Queue(maxsize=5)
        self.speech = SpeechDetector()
        self.server_interrupt = True
        self.last_audible = -1.0
        self.speaking = False
        self.pending = {}
        self.issued = {}
        self.settled = asyncio.Event()
        self.settled.set()
        self.results = []
        self.seq = 0
        self.ended = False
        self.cancel_requested = False
        self.started = False

    def elapsed(self):
        return monotonic() - self.origin if self.origin is not None else 0.0

    async def event(self, message_type, **fields):
        self.seq += 1
        payload = {
            "type": message_type,
            "session_id": self.key,
            "event": self.seq,
            "media_us": round(self.elapsed() * 1e6),
            **fields,
        }
        await self.ws.send(
            json.dumps(
                payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            )
        )

    async def cut(self, cause, onset=None):
        last = self.epoch
        self.abort.set()
        self.cut_signal.set()
        self.cut_signal = asyncio.Event()
        self.abort = threading.Event()
        self.speaking = False
        self.epoch += 1
        dropped = 0
        while not self.output.empty():
            item = self.output.get_nowait()
            if item is None:
                self.output.put_nowait(None)
                break
            dropped += len(item[2]) // 2
        await self.event(
            "audio.interrupted",
            epoch=last,
            next_epoch=self.epoch,
            reason=cause,
            onset_sample=onset,
            queued_samples=dropped,
            last_audible_us=round(1e6 * self.last_audible),
            output_sample=self.out_samples,
            input_sample=self.samples,
        )

    def queue(self, part, heard):
        if self.input.full():
            raise BufferError("input backlog exceeds eight native units")
        self.input.put_nowait(
            (
                part,
                self.samples,
                heard,
                self.epoch,
                self.abort,
                self.elapsed(),
                self.frame,
            )
        )

        self.frame = None

    async def detect(self, frame):
        vad = self.speech.update(frame, self.samples)
        self.samples += len(frame)
        if self.speech.just_confirmed:
            if (
                self.server_interrupt
                and self.speaking
                and self.elapsed() - self.last_audible < 0.16
            ):
                await self.cut("speech", self.speech.onset)
            await self.event(
                "speech.confirmed",
                sample=self.speech.onset,
                detected_at=self.samples,
                periodic_frames=sum(self.speech.pitched),
            )
        if vad:
            await self.event(vad.pop("type"), **vad)

    async def accept_reply(self, cid, name, result):
        if self.pending.get(cid) != name or cid not in self.pending:
            raise ValueError("invalid tool_result")
        if not self.ended and self.input.full():
            raise BufferError("tool reply backlog")
        self.pending.pop(cid)
        epoch, abort = self.issued.pop(cid, (self.epoch, self.abort))
        reply = (cid, result)
        if self.ended:
            self.results.append(reply)
        else:
            self.input.put_nowait(ToolReply(reply, epoch, abort, self.elapsed()))
        if not self.pending:
            self.settled.set()
        await self.event("tool.received", id=cid, input_sample=self.samples)

    async def receive(self):
        data = np.empty(INPUT_RATE, dtype=np.float32)
        size = 0
        heard = 0
        short = False
        while True:
            message = await asyncio.wait_for(self.ws.recv(), timeout=45)
            if isinstance(message, bytes):
                if self.ended or short:
                    raise ValueError("unexpected input after final frame")
                if self.origin is None:
                    self.origin = monotonic()
                frame = unpack(message, self.samples)
                short = len(frame) < FRAME_IN
                await self.detect(frame)
                if self.speech.confirmed and self.speech.hot:
                    heard += len(frame)
                data[size : size + len(frame)] = frame
                size += len(frame)
                if size == len(data):
                    self.queue(data, heard)
                    size = 0
                    data = np.empty_like(data)
                    heard = 0
                continue
            if len(message.encode()) > 32768:
                raise ValueError("oversized control event")
            item = strict_json(message)
            kind = item["type"]
            if kind == "input.end" and not self.ended:
                if not self.samples or item.get("samples") != self.samples:
                    raise ValueError("wrong final sample count")
                self.ended = True
                if size:
                    data[size:] = 0.0
                    self.queue(data, heard)
                await self.input.put(None)
            elif kind == "tool_result":
                await self.accept_reply(item["id"], item.get("name"), item["result"])
            elif kind == "response.cancel" and not self.ended:
                await self.cut("client")
            elif kind == "session.cancel":
                self.cancel_requested = True
                self.abort.set()
                self.cut_signal.set()
                return
            else:
                raise ValueError("unexpected session event")

    async def relay(self, trace, epoch, abort):
        for ack in trace["accepted"]:
            await self.event("tool.applied", **ack, input_sample=self.samples)
        for action in trace["actions"]:
            if "error" in action:
                await self.event("tool.invalid", **action)
            elif abort.is_set():
                await self.worker("discard", self.key, action["id"])
                await self.event("tool.cancelled", id=action["id"], epoch=epoch)
            else:
                self.pending[action["id"]] = action["name"]
                self.issued[action["id"]] = (epoch, abort)
                self.settled.clear()
                await self.event("tool_call", **action, input_sample=self.samples)

    async def infer(self):
        while True:
            item = await self.input.get()
            if item is None:
                # The last 20 ms frame of an integral number of seconds may
                # already be on the worker when input.end arrives. Drain once,
                # independent of the final frame size. Receive stays live here.
                if self.pending:
                    try:
                        await asyncio.wait_for(self.settled.wait(), timeout=10.0)
                    except asyncio.TimeoutError:
                        await self.event("tool.timeout", ids=list(self.pending))
                replies, self.results = self.results, []
                state, audio = await self.worker(
                    "finish", self.key, self.epoch, self.abort, replies
                )
                for ack in state["accepted"]:
                    await self.event(
                        "tool.applied", **ack, input_sample=self.samples, at_end=True
                    )
                if state["opened"]:
                    await self.output.put((self.epoch, state["turn"], audio, True))
                    await self.event(
                        "audio.flushed", turn=state["turn"], samples=len(audio) // 2
                    )
                await self.output.put(None)
                return
            if isinstance(item, ToolReply):
                start = self.elapsed()
                trace = await self.worker(
                    "react", self.key, item.value, item.epoch, item.abort
                )
                trace["worker_start_s"] = trace.pop("_worker_clock") - self.origin
                trace.update(
                    received_s=item.received,
                    scheduled_s=start,
                    completed_s=self.elapsed(),
                    stale=item.abort.is_set(),
                    input_sample=self.samples,
                )
                await self.relay(trace, item.epoch, item.abort)
                await self.event("tool.step", **trace)
                continue
            data, offset, heard, epoch, abort, arrived, frame = item
            final = self.ended and offset == self.samples
            start = self.elapsed()
            trace, audio = await self.worker(
                "step",
                self.key,
                data,
                epoch,
                abort,
                heard,
                final,
                *((frame,) if frame is not None else ()),
            )
            done = self.elapsed()
            trace["worker_start_s"] = trace.pop("_worker_clock") - self.origin
            trace.update(
                input_sample=offset,
                received_s=arrived,
                scheduled_s=start,
                completed_s=done,
                lag_ms=(done - offset / INPUT_RATE) * 1000,
                miss=done > offset / INPUT_RATE + 1,
                backlog=self.input.qsize(),
                stale=abort.is_set(),
            )
            await self.relay(trace, epoch, abort)
            await self.event("unit", **trace)
            if audio and not abort.is_set():
                if self.output.full():
                    raise BufferError("output backlog exceeds five native units")
                self.output.put_nowait(
                    (epoch, trace["turn"], audio, trace["voice_end"])
                )
            elif trace["voice_end"] and not abort.is_set():
                await self.output.put((epoch, trace["turn"], b"", True))

    async def send_audio(self, stamp, offset, turn, epoch, chunk):
        await self.ws.send(OUTPUT.pack(round(stamp * 1e6), offset, turn, epoch) + chunk)

    async def play(self):
        due = 0.0
        last = None
        while True:
            unit = await self.output.get()
            if unit is None:
                return
            epoch, turn, pcm, final = unit
            if epoch != self.epoch:
                continue
            now = self.elapsed()
            signal = self.cut_signal
            if last is not None and last[0] != epoch:
                due = now
                last = None
            if pcm and last == (epoch, turn) and now > due + FRAME_MS / 1000:
                await self.event(
                    "playback.underrun", turn=turn, gap_ms=1000 * (now - due)
                )
            if pcm and last != (epoch, turn) and not final:
                # The first flow block is shorter (codec primer and HiFT lookahead).
                # Align its end with the next 1s tick. This delay is included in
                # first sound, and never suppresses an input or an interrupt.
                priming = max(0.0, 1.0 - len(pcm) / (2 * OUTPUT_RATE))
                due = max(due, now + priming + 0.040)
            else:
                due = max(due, now)
            for offset in range(0, len(pcm), FRAME_OUT * 2):
                delay = due - self.elapsed()
                if delay > FRAME_MS / 1000:
                    try:
                        await asyncio.wait_for(signal.wait(), timeout=delay)
                    except asyncio.TimeoutError:
                        pass
                elif delay > 0:
                    await asyncio.sleep(delay)
                if epoch != self.epoch:
                    await self.event(
                        "audio.discarded", epoch=epoch, samples=(len(pcm) - offset) // 2
                    )
                    break
                chunk = pcm[offset : offset + FRAME_OUT * 2]
                stamp = self.elapsed()
                frame = np.frombuffer(chunk, dtype="<i2").astype(np.float32) / 32768
                if level(frame) >= AUDIBLE_RMS:
                    self.speaking = True
                    self.last_audible = stamp
                self.out_samples += len(frame)
                await self.send_audio(
                    stamp, self.out_samples - len(frame), turn, epoch, chunk
                )
                due = max(due, stamp - 0.003) + len(frame) / OUTPUT_RATE
            if epoch != self.epoch:
                due = 0.0
                last = None
            else:
                last = None if final else (epoch, turn)
                if final:
                    self.speaking = False
                    await self.event(
                        "audio.done", turn=turn, epoch=epoch, samples=self.out_samples
                    )

    async def open(self):
        if self.ws.request.path != PATH:
            raise ValueError("wrong WebSocket path")
        hello = await asyncio.wait_for(self.ws.recv(), timeout=10)
        if not isinstance(hello, str) or len(hello.encode()) > 32768:
            raise ValueError("expected bounded session handshake")
        request = strict_json(hello)
        if request.get("type") != "session.start" or request.get("protocol") != VERSION:
            raise ValueError("unsupported session handshake")
        if set(request) - {"type", "protocol", "tools"}:
            raise ValueError("unexpected session parameters")
        functions = registry(request.get("tools", []))
        info = await self.worker("start", self.key, functions)
        self.started = True
        await self.event(
            "session.ready",
            protocol=VERSION,
            native_full_duplex=True,
            input_hz=INPUT_RATE,
            output_hz=OUTPUT_RATE,
            pcm="s16le",
            frame_ms=FRAME_MS,
            unit_samples=INPUT_RATE,
            **info,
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
                    state = await self.worker("stop", self.key)
                    self.started = False
                    await self.event(
                        "session.done",
                        samples=self.samples,
                        output_samples=self.out_samples,
                        epochs=self.epoch,
                        unapplied=list(self.pending) + [k for k, _ in self.results],
                        pool=state["pool"],
                        active=state["active"],
                        calls=[state[k]["calls"] for k in ("thinker", "talker")],
                        peak_allocated=state["peak_allocated"],
                    )
                    return
        except ConnectionClosed:
            logger.info("peer disconnected session=%s", self.key)
        except Exception as error:
            logger.exception("failed session=%s", self.key)
            try:
                await self.event(
                    "session.error", kind=type(error).__name__, reason=str(error)[:180]
                )
            except ConnectionClosed:
                pass
        finally:
            self.abort.set()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if self.started:
                state = await self.worker("stop", self.key)
                # Only acknowledge cancellation after releasing both KV rows.
                if self.cancel_requested:
                    with suppress(ConnectionClosed):
                        await self.event(
                            "session.cancelled",
                            samples=self.samples,
                            output_samples=self.out_samples,
                            pool=state["pool"],
                            active=state["active"],
                        )


async def serve_connection(ws, worker, *, model, vision=False, **options):
    key = secrets.token_hex(12)
    if urlsplit(ws.request.path).path == "/v1/realtime":
        from .realtime import RealtimeConnection

        connection = RealtimeConnection(
            ws, worker, key, model=model, vision=vision, **options
        )
    else:
        connection = Connection(ws, worker, key, **options)
    await connection.run()


async def _main(opts, facts, executor):
    from websockets.asyncio.server import serve as listen
    from .engine import Engine

    loop = asyncio.get_running_loop()
    engine = await loop.run_in_executor(executor, Engine, opts, facts)
    shutdown = asyncio.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, shutdown.set)

    async def worker(operation, *args):
        return await loop.run_in_executor(executor, getattr(engine, operation), *args)

    from .realtime_media import MAX_MESSAGE

    async def connect(ws):
        await serve_connection(
            ws,
            worker,
            model=opts.served_model_name or opts.model_path.name,
            vision=getattr(engine, "vision", None) is not None,
        )

    try:
        async with listen(
            connect,
            opts.host,
            opts.port,
            compression=None,
            max_size=MAX_MESSAGE,
            max_queue=16,
            write_limit=32768,
            origins=[None],
            close_timeout=3,
        ):
            status = await worker("status")
            status.update(
                protocol=VERSION,
                native_full_duplex=True,
                path=PATH,
                realtime_path="/v1/realtime",
            )
            logger.info("FL duplex ready %s", status)
            if opts.report:
                tmp = opts.report.with_suffix(".partial")
                tmp.write_text(
                    json.dumps(status, sort_keys=True, allow_nan=False) + "\n"
                )
                tmp.replace(opts.report)
            await shutdown.wait()
    finally:
        await worker("close")


def serve(opts, facts):
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="fl-duplex") as executor:
        asyncio.run(_main(opts, facts, executor))
