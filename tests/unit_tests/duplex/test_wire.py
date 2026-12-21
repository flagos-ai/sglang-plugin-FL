# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


"""Pure wire and action tests. No model substitute or accelerator required."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from sglang_fl.duplex.protocol import FRAME_IN, INPUT, OUTPUT, SpeechDetector, unpack
from sglang_fl.duplex.server import Connection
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
    packet = INPUT.pack(0) + np.full(FRAME_IN, 1000, dtype="<i2").tobytes()
    loud = unpack(packet, 0)
    for broken in [packet[:8], packet[:-1], packet + b"00", INPUT.pack(1) + packet[8:]]:
        with pytest.raises(ValueError):
            unpack(broken, 0)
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
            self.sent.append(data)
            if isinstance(data, bytes):
                self.ready.set()

    async def check():
        sock = Socket()
        conn = Connection(sock, None, "wire")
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
        packets = [OUTPUT.unpack_from(p)[1:] for p in sock.sent if isinstance(p, bytes)]
        assert packets == [(0, 1, 0), (480, 2, 1)]
        events = [strict_json(p) for p in sock.sent if isinstance(p, str)]
        assert events[0]["queued_samples"] == 480 * 8
        assert events[1]["samples"] == 480 * 7

    asyncio.run(check())
