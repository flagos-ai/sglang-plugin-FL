# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


"""Protocol-only tests, with no model or benchmark results."""

from __future__ import annotations

import asyncio
import base64
import json
from time import monotonic

import numpy as np
import pytest

from sglang_fl.duplex.protocol import FRAME_IN
from sglang_fl.duplex.realtime_media import InvalidEvent
from sglang_fl.duplex.realtime import RealtimeConnection
from sglang_fl.duplex.tools import RequestWindow


class Socket:
    def __init__(self):
        self.events = []

    async def send(self, data):
        self.events.append(json.loads(data))


def session(ws, worker=None, key="s", **kw):
    return RealtimeConnection(ws, worker, key, model="test", **kw)


def issue(conn, cid):
    conn.pending[cid] = "foo"
    conn.issued[cid] = (conn.epoch, conn.abort)
    conn.calls["wire-" + cid] = cid
    conn.settled.clear()


def answer(cid):
    return dict(
        type="function_call_output",
        call_id="wire-" + cid,
        output=json.dumps({"status": "success"}),
    )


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
        async def worker(op, key, *args):
            assert op == "start"
            return {}

        conn = session(Socket(), worker)
        await conn.configure({"sglang": {"interaction": "native"}})
        raw = np.arange(16000 + 73, dtype="<i2")
        for pos in range(0, len(raw), FRAME_IN):
            await conn.append(
                dict(
                    audio=base64.b64encode(
                        raw[pos : pos + FRAME_IN].tobytes()
                    ).decode(),
                    sglang=dict(seq=pos // FRAME_IN, t_start_ms=pos / 16),
                )
            )
        await conn.end()
        x, y, sentinel = [conn.input.get_nowait() for _ in range(3)]
        assert sentinel is None and (x[1], y[1]) == (16000, len(raw))
        wave = np.concatenate((x[0], y[0]))
        np.testing.assert_array_equal(wave[: len(raw)] * 32768, raw)
        assert not wave[len(raw) :].any()
        assert conn.media.qsize() == 2

    asyncio.run(check())


def test_malformed_event_does_not_reassign_result():
    async def check():
        conn = session(Socket())
        issue(conn, "a")
        for item in (
            answer("b"),
            dict(answer("a"), name="wrong"),
            dict(answer("a"), output={}),
        ):
            with pytest.raises(InvalidEvent):
                await conn.item(item)
            assert conn.pending == {"a": "foo"} and conn.calls == {"wire-a": "a"}
            assert not conn.results and conn.input.empty()

    asyncio.run(check())


def test_complete_native_unit_drains_once_without_extra_microphone_input():
    async def check():
        ops = []

        async def worker(op, key, *args):
            ops.append(op)
            if op == "step":
                assert not args[-1]
                return dict(
                    _worker_clock=monotonic(),
                    epoch=0,
                    turn=1,
                    voice_end=False,
                    actions=[],
                    accepted=[],
                    index=0,
                ), b""
            assert op == "finish"
            return dict(turn=1, opened=True, accepted=[]), b"\0\0"

        conn = session(Socket(), worker)
        conn.origin = monotonic() - 1
        conn.samples = 16000
        conn.submit_unit(16000)
        conn.input.put_nowait(None)
        await conn.infer()
        assert ops == ["step", "finish"]
        assert conn.output.get_nowait() == (0, 1, b"\0\0", True)
        assert conn.output.get_nowait() is None and conn.media.empty()

    asyncio.run(check())


def test_result_can_arrive_after_input_end():
    async def check():
        async def worker(op, key, *args):
            assert op == "finish" and args[-1] == [("x", {"status": "success"})]
            return dict(
                turn=1,
                opened=False,
                accepted=[dict(id="x", name="foo", kv_before=9, kv_after=12)],
            ), b""

        ws = Socket()
        conn = session(ws, worker)
        conn.origin = monotonic() - 1
        conn.ended = True
        issue(conn, "x")
        conn.input.put_nowait(None)
        task = asyncio.create_task(conn.infer())
        await asyncio.sleep(0)
        assert not task.done()
        await conn.item(answer("x"))
        await asyncio.wait_for(task, 2)
        assert [e["type"] for e in ws.events] == [
            "conversation.item.added",
            "conversation.item.done",
        ]
        assert not conn.pending and not conn.replies and not conn.results

    asyncio.run(check())


def test_cancelled_unit_cannot_dispatch_a_new_action():
    async def check():
        discard = []

        async def worker(op, key, *args):
            if op == "step":
                await conn.cut("client")
                action = dict(name="foo", arguments={}, id="lost")
                return dict(
                    _worker_clock=monotonic(),
                    turn=1,
                    epoch=0,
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

        ws = Socket()
        conn = session(ws, worker)
        conn.origin = monotonic() - 1
        conn.samples = 16000
        conn.submit_unit(16000)
        conn.input.put_nowait(None)
        await conn.infer()
        assert discard == ["lost"] and conn.epoch == 1
        assert not conn.pending and not ws.events
        assert conn.output.get_nowait() is None

    asyncio.run(check())


def test_reply_applied_inline_and_cancellation_suppresses_followup():
    async def check():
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
                    accepted=[dict(id="x", kv_before=4, kv_after=7)],
                    actions=[dict(name="more", arguments={}, id="y")],
                )
            if op == "discard":
                assert args == ("y",)
                seen.set()
                return
            raise AssertionError(op)

        ws = Socket()
        conn = session(ws, worker)
        conn.origin = monotonic() - 1
        issue(conn, "x")
        await conn.item(answer("x"))
        task = asyncio.create_task(conn.infer())
        await asyncio.wait_for(seen.wait(), 2)
        assert not conn.pending and not conn.results and not conn.issued
        assert [e["type"] for e in ws.events] == [
            "conversation.item.added",
            "conversation.item.done",
        ]
        assert conn.epoch == 1
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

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
