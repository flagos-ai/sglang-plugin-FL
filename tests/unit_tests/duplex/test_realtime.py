# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


"""Local WebSocket protocol tests. The recorded worker operations are not model scores."""

from __future__ import annotations

import asyncio
import base64
import io
import json
from contextlib import asynccontextmanager
from time import monotonic

import numpy as np
import pytest
from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus

from sglang_fl.duplex.realtime_media import Microphone
from sglang_fl.duplex.server import listener, serve_connection

TOOL = dict(
    type="function",
    name="weather",
    description="Local test",
    parameters=dict(
        type="object",
        properties={"city": {"type": "string"}},
        required=["city"],
        additionalProperties=False,
    ),
)


def audio(n):
    return base64.b64encode(bytes(n * 2)).decode()


def image(color):
    from PIL import Image

    data = io.BytesIO()
    Image.new("RGB", (112, 112), color).save(data, format="PNG")
    return base64.b64encode(data.getvalue()).decode()


class Worker:
    """A deterministic queue consumer that holds replies until the next step."""

    def __init__(self):
        self.started = []
        self.stopped = []
        self.steps = []
        self.replied = []
        self.applied = []
        self.discarded = []
        self.finished = []
        self.inbox = []
        self.audio = b"\x20\x10" * 960
        self.tools = False
        self.last = False
        self.busy = False

    async def __call__(self, operation, key, *args):
        if operation == "start":
            if self.busy:
                raise BufferError()
            self.session_steps = 0
            self.tools = bool(args[0])
            self.started.append((key, args))
            return {}
        if operation == "stop":
            self.stopped.append(key)
            return dict(
                active=0,
                pool=[1, 1],
                peak_allocated=0,
                thinker={"calls": 1},
                talker={"calls": 1},
            )
        if operation == "react":
            self.replied.append(args)
            self.inbox.append(args[0])
            return dict(_worker_clock=monotonic(), accepted=[], actions=[])
        if operation == "discard":
            self.discarded.append(args[0])
            return
        accepted = [
            dict(id=cid, name="weather", kv_before=5, kv_after=8)
            for cid, _ in self.inbox
        ]
        self.applied += self.inbox
        self.inbox = []
        if operation == "finish":
            self.finished.extend(args[-1])
            for cid, _ in args[-1]:
                accepted.append(dict(id=cid, name="weather", kv_before=5, kv_after=8))
            return dict(opened=False, turn=1, accepted=accepted), b""
        assert operation == "step"
        self.steps.append(args)
        self.session_steps += 1
        index = self.session_steps
        actions = []
        if self.tools and index == 1:
            actions = [dict(id="call-1", name="weather", arguments={"city": "Paris"})]
        return (
            dict(
                _worker_clock=monotonic(),
                epoch=args[1],
                turn=index,
                index=index - 1,
                ms={},
                listen=False,
                audio_samples=len(self.audio) // 2,
                voice_end=not self.last and not actions,
                text="" if actions else "Hi",
                accepted=accepted,
                actions=actions,
            ),
            b"" if actions else self.audio,
        )


@asynccontextmanager
async def server(worker, vision=False, trace_dir=None):
    async def handle(ws):
        await serve_connection(
            ws, worker, model="test", vision=vision, trace_dir=trace_dir
        )

    async with listener(handle, "127.0.0.1", 0) as service:
        yield f"ws://127.0.0.1:{service.sockets[0].getsockname()[1]}/v1"


async def send(ws, kind, **kw):
    await ws.send(json.dumps(dict(type=kind, **kw)))


async def through(ws, kind):
    events = []
    while True:
        event = json.loads(await asyncio.wait_for(ws.recv(), 3))
        assert event["event_id"]
        events.append(event)
        if event["type"] == kind:
            return events
        assert event["type"] != "error", event


async def expect_error(ws, kind, **kw):
    await send(ws, kind, event_id="bad", **kw)
    err = (await through(ws, "error"))[-1]
    assert err["error"]["event_id"] == "bad"
    assert not err["sglang"]["fatal"]


def test_only_realtime_upgrades_and_only_json_is_admitted(tmp_path):
    async def check():
        worker = Worker()
        async with server(worker, trace_dir=tmp_path) as url:
            for tail in (
                "/duplex",
                "/duplex?model=test",
                "/realtime/",
                "/other",
                "/realtime%2f",
            ):
                with pytest.raises(InvalidStatus) as rejected:
                    async with connect(url + tail, proxy=None):
                        pytest.fail("unknown WebSocket upgraded")
                assert rejected.value.response.status_code == 404
            async with connect(url + "/realtime?model=test", proxy=None) as ws:
                await through(ws, "session.created")
                for kind in (
                    "session.start",
                    "session.cancel",
                    "tool_result",
                    "input.end",
                ):
                    await expect_error(ws, kind)
                await ws.send(bytes(648))
                assert (await through(ws, "error"))[-1]["error"][
                    "code"
                ] == "invalid_request"
                assert not worker.started and not list(tmp_path.iterdir())
                await send(ws, "session.update", session={"type": "realtime"})
                await through(ws, "session.updated")
                await ws.send(bytes(648))
                await through(ws, "error")
                await send(ws, "input_audio_buffer.append", audio=audio(24000))
                await through(ws, "response.done")
                await send(ws, "session.close")
                await through(ws, "session.closed")
        assert len(worker.started) == len(worker.stopped) == len(worker.steps) == 1
        [log] = tmp_path.iterdir()
        assert log.stat().st_mode & 0o077 == 0
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        assert rows[0]["type"] == "admitted" and rows[-1]["type"] == "released"
        assert rows[-1]["samples"] == 16000 and rows[-1]["pool"] == [1, 1]
        assert all("text" not in e for e in rows)

    asyncio.run(check())


def test_ga_sdk_function_and_audio():
    openai = pytest.importorskip("openai", minversion="2.8")
    from openai.types.realtime import RealtimeServerEvent
    from pydantic import TypeAdapter

    adapter = TypeAdapter(RealtimeServerEvent)

    async def check():
        worker = Worker()
        async with (
            server(worker) as url,
            openai.AsyncOpenAI(
                api_key="local-test",
                base_url=url.replace("ws:", "http:"),
                websocket_base_url=url,
            ) as client,
            client.realtime.connect(model="test") as ws,
        ):

            async def until(kind):
                events = []
                while True:
                    raw = await asyncio.wait_for(ws.recv_bytes(), 3)
                    adapter.validate_json(raw, strict=True)
                    event = ws.parse_event(raw)
                    events.append(event)
                    if event.type == kind:
                        return events
                    assert event.type != "error", event

            created = (await until("session.created"))[-1]
            assert created.session.audio.input.format.rate == 24000
            await ws.session.update(session={"type": "realtime", "tools": [TOOL]})
            updated = (await until("session.updated"))[-1]
            assert updated.session.id == created.session.id
            await ws.input_audio_buffer.append(audio=audio(24000))
            calls = await until("response.done")
            (call,) = [
                e for e in calls if e.type == "response.function_call_arguments.done"
            ]
            assert call.name == "weather" and json.loads(call.arguments) == {
                "city": "Paris"
            }
            assert call.response_id == calls[-1].response.id
            assert call.item_id == calls[-1].response.output[call.output_index].id
            assert call.call_id == calls[-1].response.output[0].call_id
            await ws.conversation.item.create(
                item=dict(
                    type="function_call_output",
                    call_id=call.call_id,
                    output='{"degrees":22}',
                )
            )
            await until("conversation.item.added")
            assert not worker.applied
            await ws.input_audio_buffer.append(audio=audio(24000))
            reply = await until("response.done")
            assert reply[0].type == "conversation.item.done"
            assert reply[0].item.call_id == call.call_id
            assert worker.applied == [("call-1", {"degrees": 22})]
            assert worker.steps[0][0].shape == (16000,)
            pcm = [e for e in reply if e.type == "response.output_audio.delta"]
            assert (
                len(pcm) == 2
                and b"".join(base64.b64decode(e.delta) for e in pcm) == worker.audio
            )
            assert {e.response_id for e in pcm} == {reply[-1].response.id}
            assert {e.item_id for e in pcm} == {reply[-1].response.output[0].id}
            assert reply[-1].response.output[0].content[0].transcript == "Hi"
        assert worker.stopped == [worker.started[0][0]]

    asyncio.run(check())


def test_native_clock_images_tool_validation_and_drain():
    async def check():
        worker = Worker()
        async with (
            server(worker, True) as url,
            connect(url + "/realtime", proxy=None) as ws,
        ):
            await through(ws, "session.created")
            await expect_error(ws, "session.init")
            await expect_error(
                ws,
                "session.update",
                session={"tools": [{"type": "function", "function": TOOL}]},
            )
            await expect_error(
                ws,
                "session.update",
                session={
                    "tools": [
                        dict(
                            TOOL,
                            parameters={
                                "type": "object",
                                "properties": {
                                    "city": {"type": "string", "enum": ["Paris"]}
                                },
                            },
                        )
                    ]
                },
            )
            worker.busy = True
            await expect_error(ws, "session.update", session={})
            worker.busy = False
            assert not worker.started
            await send(
                ws,
                "session.update",
                event_id="cfg",
                session=dict(
                    type="realtime",
                    sglang={"interaction": "native"},
                    tools=[TOOL],
                    output_modalities=["audio"],
                    audio={"input": {"format": {"type": "audio/pcm", "rate": 16000}}},
                ),
            )
            updated = (await through(ws, "session.updated"))[-1]
            assert updated["client_event_id"] == "cfg"
            assert (
                "image" in updated["session"]["sglang"]["granted"]["input_modalities"]
            )
            for kind in (
                "response.create",
                "input_audio_buffer.commit",
                "conversation.item.truncate",
            ):
                await expect_error(ws, kind)
            await expect_error(ws, "session.update", session={"tools": []})
            for payload in ("", "!!", "AA=="):
                await expect_error(ws, "input_audio_buffer.append", audio=payload)
            for meta in ({"seq": 1}, {"seq": 0, "t_start_ms": 2}, {"seq": False}):
                await expect_error(
                    ws, "input_audio_buffer.append", audio=audio(320), sglang=meta
                )
            await send(
                ws,
                "input_audio_buffer.append",
                audio=audio(1280),
                sglang={"seq": 0, "t_start_ms": 0},
            )
            ack = (await through(ws, "sglang.input_audio.accepted"))[-1]
            assert ack["accepted_end_ms"] == 80
            await send(
                ws, "sglang.input_image.append", image=image("red"), sglang={"t_ms": 0}
            )
            assert (await through(ws, "sglang.input_image.accepted"))[-1][
                "unit_id"
            ] == "unit_0"
            await expect_error(
                ws,
                "sglang.input_image.append",
                image=image("blue"),
                sglang={"t_ms": 80},
            )
            await send(
                ws,
                "input_audio_buffer.append",
                audio=audio(14720),
                sglang={"seq": 1, "t_start_ms": 80},
            )
            call = (await through(ws, "response.function_call_arguments.done"))[-1]
            await through(ws, "sglang.unit.done")
            item = dict(
                type="function_call_output", call_id=call["call_id"], output="rainy"
            )
            await expect_error(
                ws, "conversation.item.create", item={**item, "call_id": "call-1"}
            )
            await expect_error(
                ws, "conversation.item.create", item={**item, "output": 5}
            )
            await send(ws, "conversation.item.create", item=item)
            await through(ws, "conversation.item.added")
            await expect_error(ws, "conversation.item.create", item=item)
            assert len(worker.replied) == 1 and worker.applied == []
            await expect_error(
                ws, "sglang.input_image.append", image=image("red"), sglang={"t_ms": 0}
            )

            def picture(url):
                return {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_image", "image_url": url}],
                }

            await expect_error(
                ws,
                "conversation.item.create",
                item=picture("https://example.invalid/test.png"),
            )
            await send(
                ws,
                "conversation.item.create",
                item=picture("data:image/png;base64," + image("blue")),
            )
            await through(ws, "conversation.item.done")
            await send(
                ws,
                "input_audio_buffer.append",
                audio=audio(157),
                sglang={"seq": 2, "t_start_ms": 1000},
            )
            await send(ws, "sglang.input_audio.end", event_id="end")
            events = await through(ws, "sglang.input_audio.drained")
            assert (
                events[-1]["padding_ms"] == 1000 - 157 / 16
                and events[-1]["client_event_id"] == "end"
            )
            assert worker.applied == [("call-1", "rainy")]
            assert len(worker.steps) == 2
            assert [s[-1][0, 0].tolist() for s in worker.steps] == [
                [255, 0, 0],
                [0, 0, 255],
            ]
            assert worker.stopped == [worker.started[0][0]]
            await send(ws, "session.close", event_id="exit")
            assert (await through(ws, "session.closed"))[-1][
                "client_event_id"
            ] == "exit"

    asyncio.run(check())


def test_cancel_discards_output_and_rejects_stale_reply():
    async def check():
        worker = Worker()
        worker.audio = b"\x20\x10" * 24000
        worker.last = True
        async with server(worker) as url, connect(url + "/realtime", proxy=None) as ws:
            await through(ws, "session.created")
            await send(
                ws, "session.update", session={"type": "realtime", "tools": [TOOL]}
            )
            await through(ws, "session.updated")
            await send(ws, "input_audio_buffer.append", audio=audio(24000))
            call = (await through(ws, "response.function_call_arguments.done"))[-1]
            await through(ws, "response.done")
            await send(ws, "input_audio_buffer.append", audio=audio(24000))
            active = (await through(ws, "response.output_audio.delta"))[-1]
            await expect_error(ws, "response.cancel", response_id="not-active")
            await send(ws, "response.cancel", response_id=active["response_id"])
            done = (await through(ws, "response.done"))[-1]
            assert done["response"]["id"] == active["response_id"]
            assert done["response"]["status"] == "cancelled"
            assert worker.steps[-1][2].is_set()
            await expect_error(
                ws,
                "conversation.item.create",
                item=dict(
                    type="function_call_output", call_id=call["call_id"], output="late"
                ),
            )
            await send(ws, "input_audio_buffer.append", audio=audio(24000))
            events = await through(ws, "response.output_audio.delta")
            assert all(e.get("response_id") != active["response_id"] for e in events)
            assert (
                worker.steps[-1][1] == 1
                and not worker.replied
                and worker.discarded == ["call-1"]
            )
            await send(ws, "session.close")
            await through(ws, "session.closed")
            assert len(worker.stopped) == 1

    asyncio.run(check())


def test_resampling_continuity_and_alias_rejection():
    # Non-aligned network fragments must make the same 16 kHz signal.
    for hz in (1000, 10000):
        x = (
            np.rint(12000 * np.sin(2 * np.pi * hz * np.arange(24000) / 24000))
            .astype("<i2")
            .tobytes()
        )

        def convert(size):
            mic = Microphone(24000)
            parts = [
                a for i in range(0, len(x), size) for a in mic.frames(x[i : i + size])
            ]
            return np.concatenate(parts + list(mic.frames(b"", final=True)))

        y = convert(634)
        assert len(y) == 16000
        np.testing.assert_array_equal(y, convert(len(x)))
        if hz == 1000:
            ref = (
                12000 / 32768 * np.sin(2 * np.pi * hz * np.arange(len(y) - 32) / 16000)
            )
            np.testing.assert_allclose(y[32 + 32 :], ref[32:], atol=0.0001)
        else:
            assert np.abs(y[64:]).max() < 0.0001


def test_clear_preserves_the_clock_and_drops_unsubmitted_input():
    async def check():
        worker = Worker()
        async with server(worker) as url, connect(url + "/realtime", proxy=None) as ws:
            await through(ws, "session.created")
            await send(
                ws, "session.update", session={"sglang": {"interaction": "native"}}
            )
            settings = (await through(ws, "session.updated"))[-1]["session"]
            assert settings["sglang"]["granted"]["input_modalities"] == ["audio"]
            await expect_error(
                ws, "sglang.input_image.append", image=image("red"), sglang={"t_ms": 0}
            )
            await send(
                ws, "input_audio_buffer.append", audio=audio(241), sglang={"seq": 0}
            )
            await through(ws, "sglang.input_audio.accepted")
            await send(ws, "input_audio_buffer.clear")
            ack = (await through(ws, "input_audio_buffer.cleared"))[-1]
            assert ack["sglang"]["discarded_ms"] == 241 / 16
            await send(
                ws,
                "input_audio_buffer.append",
                audio=audio(16000),
                sglang={"seq": 1, "t_start_ms": 241 / 16},
            )
            await send(ws, "sglang.input_audio.end")
            events = await through(ws, "sglang.input_audio.drained")
            done = next(e for e in events if e["type"] == "sglang.unit.done")
            assert done["sglang"]["media_time"] == {
                "t_start_ms": 241 / 16,
                "duration_ms": 1000,
            }
            assert events[-1]["consumed_ms"] == 1000
            assert events[-1]["discarded_ms"] == 241 / 16
            assert events[-1]["padding_ms"] == 0
            assert len(worker.steps) == 1
            await send(ws, "session.close")
            await through(ws, "session.closed")

    asyncio.run(check())


def test_backpressure_preserves_sequence_for_retry():
    async def check():
        entered = asyncio.Event()
        go = asyncio.Event()

        class Slow(Worker):
            async def __call__(self, op, key, *args):
                if op == "step":
                    entered.set()
                    await go.wait()
                return await super().__call__(op, key, *args)

        worker = Slow()
        worker.audio = b""
        async with server(worker) as url, connect(url + "/realtime", proxy=None) as ws:
            await through(ws, "session.created")
            await send(
                ws, "session.update", session={"sglang": {"interaction": "native"}}
            )
            await through(ws, "session.updated")

            async def append(i):
                await send(
                    ws,
                    "input_audio_buffer.append",
                    audio=audio(16000),
                    sglang={"seq": i, "t_start_ms": 1000 * i},
                )

            for i in range(9):
                await append(i)
                ack = (await through(ws, "sglang.input_audio.accepted"))[-1]
                assert ack["seq"] == i
                if i == 0:
                    await asyncio.wait_for(entered.wait(), 3)
            await append(9)
            error = (await through(ws, "error"))[-1]["error"]
            assert error["code"] == "buffer_overflow"
            go.set()
            await through(ws, "sglang.unit.done")
            await append(9)
            ack = (await through(ws, "sglang.input_audio.accepted"))[-1]
            assert ack["seq"] == 9 and ack["accepted_end_ms"] == 10000
            await send(ws, "sglang.input_audio.end")
            await through(ws, "sglang.input_audio.drained")
            assert len(worker.steps) == 10
            await send(ws, "session.close")
            await through(ws, "session.closed")

    asyncio.run(check())


def test_single_jpeg_and_animated_png():
    from PIL import Image
    from sglang_fl.duplex.realtime_media import InvalidEvent, decode_image

    photo = Image.new("RGB", (640, 360), "green")
    data = io.BytesIO()
    photo.save(data, format="JPEG")
    jpeg = base64.b64encode(data.getvalue()).decode()
    rgb = decode_image(jpeg, "image/jpeg")
    assert rgb.shape == (360, 640, 3) and rgb.dtype == np.uint8
    with pytest.raises(InvalidEvent):
        decode_image(jpeg, "image/png")
    data = io.BytesIO()
    photo.save(
        data,
        format="PNG",
        save_all=True,
        append_images=[Image.new("RGB", photo.size, "red")],
    )
    with pytest.raises(InvalidEvent):
        decode_image(base64.b64encode(data.getvalue()).decode(), "image/png")


@pytest.mark.parametrize("native", [False, True])
def test_native_grant_controls_server_interrupt(native):
    async def check():
        worker = Worker()
        worker.audio = b"\x20\x10" * 24000
        worker.last = True
        async with server(worker) as url, connect(url + "/realtime", proxy=None) as ws:
            await through(ws, "session.created")
            session = {"type": "realtime"}
            rate = 24000
            if native:
                session["sglang"] = {"interaction": "native"}
                rate = 16000
            await send(ws, "session.update", session=session)
            updated = (await through(ws, "session.updated"))[-1]["session"]
            if native:
                assert (
                    updated["sglang"]["granted"]["supports_server_interrupt"] is False
                )
            await send(ws, "input_audio_buffer.append", audio=audio(rate))
            active = (await through(ws, "response.output_audio.delta"))[-1]
            samples = np.arange(rate // 5)
            tone = (10000 * np.sin(2 * np.pi * 200 * samples / rate)).astype("<i2")
            await send(
                ws, "input_audio_buffer.append", audio=base64.b64encode(tone).decode()
            )
            if native:
                events = await through(ws, "sglang.input_audio.accepted")
                assert all(e["type"] != "sglang.output.stop" for e in events)
                assert not worker.steps[0][2].is_set()
                await send(ws, "response.cancel", response_id=active["response_id"])
            events = await through(ws, "response.done")
            assert worker.steps[0][2].is_set()
            end = events[-1]["response"]
            assert end["id"] == active["response_id"] and end["status"] == "cancelled"
            assert end["status_details"]["reason"] == (
                "client_cancelled" if native else "turn_detected"
            )
            await send(ws, "session.close")
            await through(ws, "session.closed")

    asyncio.run(check())


def test_reply_during_drain_is_applied_before_release():
    async def check():
        worker = Worker()
        async with server(worker) as url, connect(url + "/realtime", proxy=None) as ws:
            await through(ws, "session.created")
            await send(ws, "session.update", session={"tools": [TOOL]})
            await through(ws, "session.updated")
            await send(ws, "input_audio_buffer.append", audio=audio(16000))
            call = (await through(ws, "response.function_call_arguments.done"))[-1]
            await send(ws, "sglang.input_audio.end")
            await through(ws, "sglang.input_audio.ended")
            assert not worker.stopped
            await send(
                ws,
                "conversation.item.create",
                item={
                    "type": "function_call_output",
                    "call_id": call["call_id"],
                    "output": "ok",
                },
            )
            events = await through(ws, "sglang.input_audio.drained")
            assert [e["type"] for e in events] == [
                "conversation.item.added",
                "conversation.item.done",
                "sglang.input_audio.drained",
            ]
            assert events[0]["item"]["id"] == events[1]["item"]["id"]
            assert worker.finished == [("call-1", "ok")]
            assert worker.stopped == [worker.started[0][0]]
            await send(ws, "session.close")
            await through(ws, "session.closed")

    asyncio.run(check())


def test_receive_timeout_releases_session():
    class Idle:
        request = type("Request", (), {"path": "/v1/realtime"})()

        def __init__(self):
            self.events = []

        async def send(self, raw):
            self.events.append(json.loads(raw))

        async def recv(self):
            if len(self.events) == 1:
                return json.dumps(
                    {"type": "session.update", "session": {"type": "realtime"}}
                )
            raise asyncio.TimeoutError

    worker = Worker()
    ws = Idle()
    asyncio.run(serve_connection(ws, worker, model="test"))
    assert [e["type"] for e in ws.events] == [
        "session.created",
        "session.updated",
        "error",
    ]
    assert ws.events[-1]["error"]["type"] == "server_error"
    assert worker.stopped == [worker.started[0][0]]


@pytest.mark.parametrize("weather", [False, True])
def test_example_wav_roundtrip(tmp_path, monkeypatch, weather):
    from argparse import Namespace
    from pathlib import Path
    from urllib.parse import urlsplit

    pytest.importorskip("openai", minversion="2.8")
    import soundfile as sf

    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[3] / "examples/duplex")
    )
    import realtime_client

    class Demo(Worker):
        async def __call__(self, operation, key, *args):
            result = await super().__call__(operation, key, *args)
            if operation == "step":
                for action in result[0]["actions"]:
                    action["name"] = "get_weather"
            return result

    async def check():
        worker = Demo()
        source = tmp_path / "in.wav"
        target = tmp_path / "out.wav"
        sf.write(source, np.zeros(44100, dtype=np.int16), 44100)
        async with server(worker) as url:
            results = await realtime_client.run(
                Namespace(
                    wav=source,
                    output=target,
                    model="test",
                    mock_weather=weather,
                    port=urlsplit(url).port,
                    tail=1,
                )
            )
        pcm, hz = sf.read(target, dtype="int16")
        assert hz == 24000 and pcm.tobytes() == worker.audio * (1 if weather else 2)
        assert worker.tools is weather
        if weather:
            assert worker.applied == [
                (
                    "call-1",
                    {
                        "status": "success",
                        "city": "Paris",
                        "temperature_c": 18,
                        "source": "mock",
                    },
                )
            ]
            assert len(results) == 1 and next(iter(results.values()))["applied"]
        else:
            assert not worker.replied and not results

    asyncio.run(check())


def test_omni_reference_transport(tmp_path, monkeypatch):
    """Run the reference recorder and oracle against the real WS transport."""
    import os

    root = os.environ.get("FL_OMNI_DUPLEX_ROOT")
    if not root:
        pytest.skip("Set FL_OMNI_DUPLEX_ROOT to the pinned Omni source directory")
    monkeypatch.syspath_prepend(root)
    from benchmarks.duplex.client import run_session
    from benchmarks.duplex.oracle import evaluate_trace

    async def check():
        worker = Worker()
        profile = "minicpmo-native-pr2377"
        trace = tmp_path / "omni.jsonl"
        async with server(worker) as url:
            await run_session(
                url + "/realtime",
                bytes(2 * (2 * 16000 + 157)),
                trace_path=trace,
                profile=profile,
                timeout_s=12,
            )
        result = evaluate_trace(
            [json.loads(line) for line in trace.read_text().splitlines()],
            profile=profile,
        )
        assert result["status"] == "pass" and not result["violations"], result
        assert result["coverage"]["input_output_overlap"]
        assert len(worker.steps) == 3 and worker.stopped == [worker.started[0][0]]

    asyncio.run(check())


@pytest.fixture
def bench_path(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[3] / "examples" / "duplex")
    )
    monkeypatch.setenv("FL_DUPLEX_TRACE_DIR", str(tmp_path))
    return tmp_path


@pytest.mark.parametrize("mode", ["exact", "partial", "cancel", "disconnect"])
def test_lifecycle_real_listener(bench_path, mode):
    from lifecycle import one

    async def check():
        worker = Worker()
        async with server(worker, trace_dir=bench_path) as url:
            n = 16000 if mode == "exact" else 321
            row = await one(url + "/realtime", np.zeros(n, dtype="<i2"), mode, [1, 1])
            assert row["mode"] == mode and row["samples"] == n
            assert row["drained"] == (mode in ("exact", "partial"))
            if row["drained"]:
                assert row["output_samples"] == 960 and row["consumed"] == n
                assert row["units"] == 1
            assert worker.stopped == [row["session"]]

    asyncio.run(check())


@pytest.mark.parametrize("traced", [True, False])
def test_local_adapter_joins_realtime_calls(bench_path, monkeypatch, traced):
    from types import SimpleNamespace
    from fl_provider import Client
    from urllib.parse import urlsplit

    class Mock:
        injector = SimpleNamespace(call_log=[])

        def call(self, name, city):
            assert name == "weather" and city == "Paris"
            return dict(status="success", temperature=18)

    async def check():
        worker = Worker()
        if not traced:
            monkeypatch.delenv("FL_DUPLEX_TRACE_DIR")
        async with server(worker, trace_dir=bench_path if traced else None) as url:
            monkeypatch.setenv("FL_DUPLEX_PORT", str(urlsplit(url).port))
            client = Client(bench_path, Mock(), [TOOL], {"weather": {}})
            await client.replay(np.zeros(16000 + 1600, dtype="<i2"))
            report = client.save()
            assert not report["closed"]["unapplied"]
            assert report["output_samples"] == 960 and report["audible_frames"] == 2
            assert len(client.calls) == len(worker.applied) == 1
            call = client.calls[0]
            assert (
                call["call_s"]
                <= call["result_sent_s"]
                <= call["received_s"]
                <= call["applied_s"]
            )
            assert call["id"] != "call-1"
            if traced:
                units = [e for e in client.events if e["type"] == "unit"]
                acks = [e for e in client.events if e["type"] == "tool.applied"]
                assert [u["input_sample"] for u in units] == [16000, 17600]
                assert (
                    acks[0]["id"] == call["id"]
                    and acks[0]["kv_after"] > acks[0]["kv_before"]
                )
                assert units[1]["accepted"][0]["id"] == call["id"]
                assert (
                    report["closed"]["active"] == 0 and report["unit_clock"] == "worker"
                )
            else:
                assert (
                    report["unit_clock"] == "client" and "pool" not in report["closed"]
                )

    asyncio.run(check())


@pytest.mark.parametrize("count", [5, 60])
def test_visual_stack_receives_all_frames_in_one_audio_unit(count):
    from sglang_fl.duplex.frame_stack import FrameStack

    async def check():
        worker = Worker()
        async with (
            server(worker, vision=True) as url,
            connect(url + "/realtime", proxy=None) as ws,
        ):
            await through(ws, "session.created")
            for bad in (0, 61, True, "5"):
                await expect_error(
                    ws,
                    "session.update",
                    session={"sglang": {"interaction": "native", "stack_frames": bad}},
                )
            assert not worker.started
            await send(
                ws,
                "session.update",
                session={
                    "sglang": {"interaction": "native", "stack_frames": count},
                    "audio": {
                        "input": {"format": {"type": "audio/pcm", "rate": 16000}}
                    },
                },
            )
            cfg = (await through(ws, "session.updated"))[-1]["session"]["sglang"]
            assert cfg["stack_frames"] == count
            assert cfg["granted"]["input_image_format"]["max_frames_per_unit"] == count
            assert cfg["granted"]["input_image_format"]["max_stack_frames"] == 60
            for i in range(count):
                await send(
                    ws,
                    "sglang.input_image.append",
                    image=image((i * 4, 120, 7)),
                    sglang={"t_ms": i * 1000 / count},
                )
                assert (await through(ws, "sglang.input_image.accepted"))[-1][
                    "unit_id"
                ] == "unit_0"
            await expect_error(
                ws,
                "sglang.input_image.append",
                image=image("blue"),
                sglang={"t_ms": 999},
            )
            await send(
                ws,
                "input_audio_buffer.append",
                audio=audio(16000),
                sglang={"seq": 0, "t_start_ms": 0},
            )
            await through(ws, "sglang.unit.done")
            frame = worker.steps[-1][-1]
            assert isinstance(frame, FrameStack)
            assert frame.count == count and len(frame.images) == 2
            assert frame.images[0][0, 0].tolist() == [0, 120, 7]
            tail = frame.images[1]
            for i in range(1, count):
                assert np.any(np.all(tail == [i * 4, 120, 7], axis=-1))
            await send(
                ws,
                "input_audio_buffer.append",
                audio=audio(16000),
                sglang={"seq": 1, "t_start_ms": 1000},
            )
            await through(ws, "sglang.unit.done")
            assert worker.steps[-1][-1] is None

    asyncio.run(check())


def test_audio_only_rejects_extended_visual_stack():
    async def check():
        worker = Worker()
        async with server(worker) as url, connect(url + "/realtime", proxy=None) as ws:
            await through(ws, "session.created")
            await expect_error(
                ws,
                "session.update",
                session={"sglang": {"interaction": "native", "stack_frames": 5}},
            )
            assert not worker.started

    asyncio.run(check())
