# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


"""Single Realtime listener and bounded, transport-independent duplex queues."""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
from http import HTTPStatus
import signal
import threading
from concurrent.futures import ThreadPoolExecutor
from abc import ABC, abstractmethod
from dataclasses import dataclass
from time import monotonic


import numpy as np

from .protocol import (
    AUDIBLE_RMS,
    FRAME_MS,
    FRAME_OUT,
    INPUT_RATE,
    OUTPUT_RATE,
    PATH,
    SpeechDetector,
    level,
)


logger = logging.getLogger(__name__)


def _advance_playout(target, stamp, samples):
    """Keep sample time separate from the earliest next WebSocket send."""
    duration = samples / OUTPUT_RATE
    # Keep at most 5 frames of phase debt after a block. Catch up by at
    # most 3 ms per full frame, with no burst and no sample resampling.
    target = max(target, stamp - 5 * FRAME_MS / 1000) + duration
    earliest = stamp + duration * 0.85
    return target, max(target, earliest)


@dataclass(frozen=True)
class ToolReply:
    value: tuple
    epoch: int
    abort: threading.Event
    received: float


class MediaLoop(ABC):
    """Own the media clock, worker queue and independent playout task."""

    def __init__(self, worker, key, *, playout_reserve_ms=40):
        if not 0 <= playout_reserve_ms <= 200:
            raise ValueError("playout reserve must be between 0 and 200 ms")
        self.playout_reserve_s = playout_reserve_ms / 1000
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
        self.ended = False

    def elapsed(self):
        return monotonic() - self.origin if self.origin is not None else 0.0

    @abstractmethod
    async def event(self, kind, **fields):
        """Publish a worker or clock transition to the Realtime session."""

    @abstractmethod
    async def send_audio(self, turn, epoch, chunk):
        """Deliver one paced frame if its generation is still current."""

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
            raise ValueError("unknown or mismatched function output")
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
                # already be on the worker when input ends. Drain once,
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
                *((frame,) if self.omni else ()),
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

    async def play(self):
        target = due = 0.0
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
                due = max(due, now + priming + self.playout_reserve_s)
            elif last != (epoch, turn):
                due = max(due, now)
            if last != (epoch, turn):
                target = due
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
                await self.send_audio(turn, epoch, chunk)
                target, due = _advance_playout(target, stamp, len(frame))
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


def check_path(connection, request):
    # Reject other targets before the HTTP upgrade, slot allocation or input.
    if request.path.partition("?")[0] != PATH:
        return connection.respond(HTTPStatus.NOT_FOUND, "Not found\n")
    return None


async def serve_connection(ws, worker, *, model, vision=False, **options):
    from .realtime import RealtimeConnection

    if ws.request.path.partition("?")[0] != PATH:
        await ws.close(code=1008, reason="Unknown endpoint")
        return
    session = RealtimeConnection(
        ws, worker, secrets.token_hex(12), model=model, vision=vision, **options
    )
    await session.run()


def listener(handler, host, port):
    from websockets.asyncio.server import serve
    from .realtime_media import MAX_MESSAGE

    return serve(
        handler,
        host,
        port,
        process_request=check_path,
        compression=None,
        max_size=MAX_MESSAGE,
        max_queue=16,
        write_limit=32768,
        origins=[None],
        close_timeout=3,
    )


async def _main(opts, facts, executor):
    from .engine import Engine

    loop = asyncio.get_running_loop()
    engine = await loop.run_in_executor(executor, Engine, opts, facts)
    shutdown = asyncio.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, shutdown.set)

    async def worker(operation, *args):
        return await loop.run_in_executor(executor, getattr(engine, operation), *args)

    model = opts.served_model_name or opts.model_path.name

    async def connect(ws):
        await serve_connection(
            ws,
            worker,
            model=model,
            trace_dir=opts.trace_dir,
            vision=getattr(engine, "vision", None) is not None,
            playout_reserve_ms=getattr(opts, "playout_reserve_ms", 40),
        )

    try:
        async with listener(connect, opts.host, opts.port):
            status = await worker("status")
            status.update(native_full_duplex=True, path=PATH, model=model)
            logger.info("Realtime ready %s", status)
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
