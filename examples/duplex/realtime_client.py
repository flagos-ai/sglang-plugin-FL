# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


"""Replay a WAV in real time with the official OpenAI Python SDK."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from openai import AsyncOpenAI
from scipy.signal import resample_poly

RATE = 24_000
FRAME = RATE // 50
WEATHER = {
    "type": "function",
    "name": "get_weather",
    "description": "Look up the mock weather for a city.",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": False,
    },
}


def mock_weather(name, arguments):
    args = json.loads(arguments)
    if (
        name != "get_weather"
        or not isinstance(args, dict)
        or set(args) != {"city"}
        or not isinstance(args["city"], str)
    ):
        raise ValueError("Unexpected tool or arguments")
    return {
        "status": "success",
        "city": args["city"],
        "temperature_c": 18,
        "source": "mock",
    }


def microphone(path, tail):
    wave, hz = sf.read(path, always_2d=True, dtype="float32")
    if not len(wave) or not np.isfinite(wave).all():
        raise ValueError("Expected a nonempty, finite waveform")
    divisor = math.gcd(RATE, hz)
    mono = resample_poly(wave.mean(axis=1), RATE // divisor, hz // divisor)
    pcm = np.rint(mono * 32768).clip(-32768, 32767).astype("<i2")
    return np.pad(pcm, (0, (-len(pcm)) % RATE + tail * RATE))


async def receive(ws, output, weather_enabled, results):
    async for event in ws:
        if event.type == "response.output_audio.delta":
            pcm = base64.b64decode(event.delta, validate=True)
            output.buffer_write(pcm, dtype="int16")
        elif event.type == "response.output_audio_transcript.delta":
            print(event.delta, end="", flush=True)
        elif event.type == "response.function_call_arguments.done":
            if not weather_enabled or event.call_id in results:
                raise ValueError("Unsolicited or duplicate function call")
            result = mock_weather(event.name, event.arguments)
            results[event.call_id] = {"result": result, "applied": False}
            print(f"\n{event.name} {event.call_id} -> {result}")
            await ws.conversation.item.create(
                item={
                    "type": "function_call_output",
                    "call_id": event.call_id,
                    "output": json.dumps(result, ensure_ascii=False),
                }
            )
        elif (
            event.type == "conversation.item.done"
            and event.item.type == "function_call_output"
        ):
            results[event.item.call_id]["applied"] = True
            print(f"\nApplied {event.item.call_id}", flush=True)
        elif event.type == "error":
            if weather_enabled and event.error.code == "invalid_function_call":
                # The worker rejected the model proposal before dispatch. Keep
                # the microphone running and report this separately from calls.
                print(
                    f"\nNo function dispatched: {event.error.message}", file=sys.stderr
                )
                continue
            raise RuntimeError(event.error.message)
    raise ConnectionError("Server closed during input")


async def run(args):
    if args.tail < 0:
        raise ValueError("Trailing silence must be nonnegative")
    pcm = microphone(args.wav, args.tail)
    results = {}
    async with (
        AsyncOpenAI(
            api_key="local-only",
            base_url=f"http://127.0.0.1:{args.port}/v1",
            websocket_base_url=f"ws://127.0.0.1:{args.port}/v1",
        ) as client,
        client.realtime.connect(model=args.model) as ws,
    ):
        hello = await ws.recv()
        if hello.type != "session.created":
            raise RuntimeError(hello)
        await ws.session.update(
            session={
                "type": "realtime",
                "output_modalities": ["audio"],
                "audio": {
                    "input": {
                        "format": {"type": "audio/pcm", "rate": RATE},
                        "turn_detection": None,
                    },
                    "output": {"format": {"type": "audio/pcm", "rate": RATE}},
                },
                "tools": [WEATHER] if args.mock_weather else [],
                "tool_choice": "auto",
            }
        )
        ready = await ws.recv()
        if ready.type != "session.updated":
            raise RuntimeError(ready)
        with sf.SoundFile(
            args.output,
            "x",
            samplerate=RATE,
            channels=1,
            subtype="PCM_16",
            format="WAV",
        ) as output:
            task = asyncio.create_task(receive(ws, output, args.mock_weather, results))
            clock = asyncio.get_running_loop().time
            start = clock()
            try:
                for i in range(0, len(pcm), FRAME):
                    await asyncio.sleep(max(0, start + i / RATE - clock()))
                    if task.done():
                        task.result()
                    await ws.input_audio_buffer.append(
                        audio=base64.b64encode(pcm[i : i + FRAME]).decode("ascii")
                    )
                # A standard WebSocket close stops the session. Capture one last
                # playout block, then close even if the model is still speaking.
                await asyncio.wait([task], timeout=1.5)
                if task.done():
                    task.result()
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
    if any(not entry["applied"] for entry in results.values()):
        raise RuntimeError("Function reply still pending at close. Increase --tail.")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", default="MiniCPM-o-4_5")
    parser.add_argument("--port", type=int, default=8112)
    parser.add_argument(
        "--mock-weather",
        action="store_true",
        help="Expose the in-process weather mock for a weather question",
    )
    parser.add_argument(
        "--tail", type=int, default=10, help="Seconds of silence sent after the WAV"
    )
    asyncio.run(run(parser.parse_args()))
