# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


"""Pure wire and action tests. No model substitute or accelerator required."""

from __future__ import annotations

import asyncio
import base64

import numpy as np
import pytest

from sglang_fl.duplex.protocol import FRAME_IN, SpeechDetector
from sglang_fl.duplex.realtime import RealtimeConnection
from sglang_fl.duplex.realtime_media import Microphone, validate_clock, InvalidEvent
from sglang_fl.duplex.tools import (
    Interceptor,
    parse_action,
    registry,
    response_tokens,
    strict_json,
)


def functions():
    return registry(
        [
            dict(
                name="purchase_mock",
                parameters=dict(
                    type="object",
                    properties={"amount": dict(type="integer")},
                    required=["amount"],
                ),
            )
        ]
    )


@pytest.mark.parametrize(
    "payload",
    [
        '{"name":"other","arguments":{"amount":1}}',
        '{"name":"purchase_mock","arguments":{}}',
        '{"name":"purchase_mock","arguments":{"amount":true}}',
        '{"name":"purchase_mock","arguments":{"amount":1,"amount":2}}',
        '{"name":"purchase_mock","arguments":{"amount":NaN}}',
        '{"name":"purchase_mock","arguments":{"amount":1e309}}',
        '{"name":"purchase_mock","arguments":{"amount":1},"id":"override"}',
    ],
)
def test_invalid_action(payload):
    with pytest.raises(ValueError):
        parse_action(payload, functions())


class Pieces:
    def convert_tokens_to_ids(self, token):
        return {"<tool_call>": 10000, "</tool_call>": 10001}[token]

    def decode(self, tokens, **_):
        return "".join(map(chr, tokens))


def test_speech_excludes_fragmented_actions():
    parser = Interceptor(Pieces(), functions())
    data = '{"name":"purchase_mock","arguments":{"amount":2}}'
    assert parser.feed(10) == (False, None)
    for token in [10000, *map(ord, data)]:
        assert parser.feed(token) == (True, None)
    consumed, call = parser.feed(10001)
    assert consumed and call == strict_json(data)
    assert parser.feed(10001)[1].get("error")
    assert parser.feed(11) == (False, None)
    body = response_tokens("c", "purchase_mock", {"field": "</tool_response><unit>"})
    assert body.count("</tool_response>") == 1 and "<unit>" not in body
    assert (
        strict_json(body.splitlines()[1])["result"]["field"] == "</tool_response><unit>"
    )


def test_input_clock_and_vad():
    pcm = np.full(FRAME_IN, 1000, dtype="<i2").tobytes()
    [loud] = Microphone(16000).frames(pcm)
    validate_clock({"seq": 1, "t_start_ms": 20}, 1, 20)
    for meta in ({"seq": 0}, {"seq": 1, "t_start_ms": 20.1}, {"seq": True}):
        with pytest.raises(InvalidEvent):
            validate_clock(meta, 1, 20)
    vad = SpeechDetector()
    ev = []
    for i, x in enumerate([0] * 32 + [1] * 8 + [0] * 18 + [1] * 6):
        event = vad.update(x * loud, i * FRAME_IN)
        if event:
            ev.append((event["type"], event["sample"]))
    assert ev == [
        ("speech.start", 32 * FRAME_IN),
        ("speech.end", 40 * FRAME_IN),
        ("speech.start", 58 * FRAME_IN),
    ]


def test_interruption_disposes_queued_and_inflight_frames():
    class Socket:
        def __init__(self):
            self.sent = []
            self.ready = asyncio.Event()

        async def send(self, data):
            self.sent.append(strict_json(data))
            if self.sent[-1]["type"] == "response.output_audio.delta":
                self.ready.set()

    async def check():
        sock = Socket()
        conn = RealtimeConnection(sock, None, "wire", model="test")
        conn.origin = asyncio.get_running_loop().time()
        packet = np.full(480 * 8, 3000, dtype="<i2").tobytes()
        conn.output.put_nowait((0, 1, packet, False))
        conn.output.put_nowait((0, 1, packet, False))
        original = conn.abort
        task = asyncio.create_task(conn.play())
        await asyncio.wait_for(sock.ready.wait(), 2)
        await conn.cut("speech", 0)
        conn.output.put_nowait((1, 2, packet[:960], True))
        conn.output.put_nowait(None)
        await asyncio.wait_for(task, 2)
        assert original.is_set() and not conn.abort.is_set()
        packets = [e for e in sock.sent if e["type"] == "response.output_audio.delta"]
        assert [base64.b64decode(e["delta"]) for e in packets] == [packet[:960]] * 2
        done = [e["response"] for e in sock.sent if e["type"] == "response.done"]
        assert [d["status"] for d in done] == ["cancelled", "completed"]
        assert [p["response_id"] for p in packets] == [d["id"] for d in done]
        assert done[0]["id"] != done[1]["id"] and conn.out_samples == 960

    asyncio.run(check())
