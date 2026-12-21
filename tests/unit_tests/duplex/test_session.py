# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


"""Protocol-only tests, with no model or benchmark results."""

from __future__ import annotations

import asyncio
import json
from time import monotonic

import numpy as np
import pytest

from sglang_fl.duplex.protocol import FRAME_IN, INPUT
from sglang_fl.duplex.server import Connection
from sglang_fl.duplex.tools import RequestWindow


class Socket:
    def __init__(self):
        self.events = []
        self.inbound = asyncio.Queue()

    async def send(self, data):
        self.events.append(json.loads(data))

    async def recv(self):
        return await self.inbound.get()


def test_control_only_after_sustained_speech_and_silence():
    window = RequestWindow(3)
    for voice in (True, False, False, False, False, True, True, False, False):
        window.observe(voice)
        assert window.trigger(False, True) is None
    window.observe(False)
    assert window.trigger(False, False) is None
    assert window.trigger(False, True) == "unanswered_audio"
    window.consume()
    for _ in range(10):
        window.observe(False)
        assert window.trigger(False, True) is None
    assert window.trigger(True, False) is None
    window.observe(True)
    assert window.trigger(True, False) == "model_speak"
    window = RequestWindow(0)
    for voice in [True] * 4 + [False] * 20:
        window.observe(voice)
        assert window.trigger(False, True) is None


def test_receive_preserves_partial_last_packet_and_timestamps():
    async def check():
        ws = Socket()
        conn = Connection(ws, None, "s")
        raw = np.arange(16000 + 73, dtype="<i2")
        for pos in range(0, len(raw), FRAME_IN):
            ws.inbound.put_nowait(INPUT.pack(pos) + raw[pos : pos + FRAME_IN].tobytes())
        ws.inbound.put_nowait(json.dumps({"type": "input.end", "samples": len(raw)}))
        ws.inbound.put_nowait(json.dumps({"type": "session.cancel"}))
        await conn.receive()
        x, y, sentinel = [conn.input.get_nowait() for _ in range(3)]
        assert sentinel is None
        assert (x[1], y[1]) == (16000, len(raw))
        wave = np.concatenate((x[0], y[0]))
        np.testing.assert_array_equal(wave[: len(raw)] * 32768, raw)
        assert not wave[len(raw) :].any()
        assert conn.abort.is_set()

    asyncio.run(check())


def test_malformed_server_event_does_not_reassign_result():
    async def check():
        for item in [
            dict(type="tool_result", id="b", name="foo", result={}),
            dict(type="tool_result", id="a", name="wrong", result={}),
            dict(type="input.end", samples=0),
        ]:
            ws = Socket()
            conn = Connection(ws, None, "s")
            conn.pending["a"] = "foo"
            ws.inbound.put_nowait(json.dumps(item))
            with pytest.raises(ValueError):
                await conn.receive()
            assert conn.pending == {"a": "foo"} and not conn.results

    asyncio.run(check())


def test_complete_native_unit_drains_once_without_extra_microphone_input():
    async def check():
        ops = []
        ws = Socket()

        async def worker(op, key, *args):
            ops.append(op)
            if op == "step":
                assert not args[-1]  # The last full unit reaches inference first.
                return dict(
                    _worker_clock=monotonic(),
                    turn=1,
                    voice_end=False,
                    actions=[],
                    accepted=[],
                    index=0,
                ), b""
            assert op == "finish"
            return dict(turn=1, opened=True, accepted=[]), b"\0\0"

        conn = Connection(ws, worker, "s")
        conn.origin = monotonic() - 1
        conn.samples = 16000
        conn.queue(np.zeros(16000), False)
        conn.input.put_nowait(None)
        await conn.infer()
        assert ops == ["step", "finish"]
        assert conn.output.get_nowait() == (0, 1, b"\0\0", True)
        assert conn.output.get_nowait() is None
        assert [e["type"] for e in ws.events] == ["unit", "audio.flushed"]

    asyncio.run(check())


def test_result_can_arrive_after_input_end():
    async def check():
        ws = Socket()

        async def worker(op, key, *args):
            assert op == "finish"
            assert args[-1] == [("x", {"status": "success"})]
            return dict(turn=1, opened=False, accepted=[dict(id="x", name="foo")]), b""

        conn = Connection(ws, worker, "s")
        conn.origin = monotonic() - 1
        conn.samples = 16000
        conn.pending["x"] = "foo"
        conn.settled.clear()
        ws.inbound.put_nowait(json.dumps(dict(type="input.end", samples=16000)))
        tx = asyncio.create_task(conn.infer())
        rx = asyncio.create_task(conn.receive())
        while not conn.ended:
            await asyncio.sleep(0)
        assert not tx.done()
        ws.inbound.put_nowait(
            json.dumps(
                dict(
                    type="tool_result",
                    id="x",
                    name="foo",
                    result=dict(status="success"),
                )
            )
        )
        await asyncio.wait_for(tx, 2)
        assert [e["type"] for e in ws.events] == ["tool.received", "tool.applied"]
        assert not conn.pending and not conn.results
        rx.cancel()
        await asyncio.gather(rx, return_exceptions=True)

    asyncio.run(check())


def test_cancelled_unit_cannot_dispatch_a_new_action():
    async def check():
        ws = Socket()
        discard = []

        async def worker(op, key, *args):
            if op == "step":
                await conn.cut("client")
                action = dict(name="foo", arguments={}, id="lost")
                return dict(
                    _worker_clock=monotonic(),
                    turn=1,
                    voice_end=True,
                    actions=[action],
                    accepted=[],
                    index=0,
                ), b"\1\2"
            if op == "discard":
                discard.append(args[0])
                return
            assert op == "finish"
            return dict(turn=1, opened=False, accepted=[]), b""

        conn = Connection(ws, worker, "s")
        conn.origin = monotonic() - 1
        conn.samples = 16000
        conn.queue(np.zeros(16000), False)
        conn.input.put_nowait(None)
        await conn.infer()
        assert discard == ["lost"]
        assert not conn.pending
        assert [e["type"] for e in ws.events] == [
            "audio.interrupted",
            "tool.cancelled",
            "unit",
        ]
        assert conn.output.get_nowait() is None

    asyncio.run(check())


def test_reply_applied_inline_and_cancellation_suppresses_followup():
    async def check():
        ws = Socket()
        seen = asyncio.Event()

        async def worker(op, key, *args):
            if op == "react":
                value, epoch, abort = args
                assert (
                    key == "s" and epoch == 0 and value == ("x", {"status": "success"})
                )
                assert not abort.is_set()
                await conn.cut("client")
                return dict(
                    _worker_clock=monotonic(),
                    accepted=[{"id": "x"}],
                    actions=[dict(name="more", arguments={}, id="y")],
                )
            if op == "discard":
                assert args == ("y",)
                seen.set()
                return
            raise AssertionError(op)

        conn = Connection(ws, worker, "s")
        conn.origin = monotonic() - 1
        conn.samples = 16000
        conn.pending["x"] = "foo"
        conn.issued["x"] = (0, conn.abort)
        conn.settled.clear()
        ws.inbound.put_nowait(
            json.dumps(
                dict(
                    type="tool_result",
                    id="x",
                    name="foo",
                    result=dict(status="success"),
                )
            )
        )
        tx = asyncio.create_task(conn.infer())
        rx = asyncio.create_task(conn.receive())
        await asyncio.wait_for(seen.wait(), 2)
        assert not conn.pending and not conn.results and not conn.issued
        assert [e["type"] for e in ws.events] == [
            "tool.received",
            "audio.interrupted",
            "tool.applied",
            "tool.cancelled",
            "tool.step",
        ]
        for task in (tx, rx):
            task.cancel()
        await asyncio.gather(tx, rx, return_exceptions=True)

    asyncio.run(check())


def test_optional_defaults_form_one_invocation():
    from sglang_fl.duplex.tools import registry

    spec = dict(
        name="cart",
        parameters=dict(
            type="object",
            required=["id"],
            properties={
                "id": {"type": "string"},
                "count": {"type": "integer", "default": 1},
            },
        ),
    )
    fn = registry([spec])["cart"]
    assert fn.same_invocation({"id": "abc"}, {"id": "abc", "count": 1})
    assert not fn.same_invocation({"id": "abc"}, {"id": "abc", "count": 2})
    assert not fn.same_invocation({"id": "abc"}, {"id": "def", "count": 1})
    spec["parameters"]["properties"]["count"]["default"] = True
    with pytest.raises(ValueError):
        registry([spec])


def test_short_noise_on_both_sides_of_second_boundary_is_not_a_request():
    w = RequestWindow(3)
    for n in [0.1, 0.15, 0, 0, 0, 0, 0]:
        w.observe(n)
        assert w.trigger(False, True) is None
    w.observe(0.85)
    for _ in range(3):
        w.observe(0)
    assert w.trigger(False, True) == "unanswered_audio"
