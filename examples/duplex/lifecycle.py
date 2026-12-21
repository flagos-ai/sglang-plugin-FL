# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


"""Serial, unscored checks against a running FL service using real audio."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from time import monotonic

from websockets.asyncio.client import connect

from fdb_v3 import MANIFEST, checked
from fl_provider import input_pcm
from sglang_fl.duplex.protocol import FRAME_IN, INPUT, INPUT_RATE, PATH, VERSION


async def one(uri, pcm, mode, pool):
    async with connect(uri, compression=None, proxy=None, close_timeout=3) as ws:
        await ws.send(json.dumps(dict(type="session.start", protocol=VERSION)))
        hello = json.loads(await asyncio.wait_for(ws.recv(), 15))
        if hello["type"] != "session.ready" or not hello.get("native_full_duplex"):
            raise RuntimeError(hello)
        key = hello["session_id"]
        started = monotonic()
        for start in range(0, len(pcm), FRAME_IN):
            await asyncio.sleep(max(0, started + start / INPUT_RATE - monotonic()))
            await ws.send(INPUT.pack(start) + pcm[start : start + FRAME_IN].tobytes())
        await asyncio.sleep(max(0, started + len(pcm) / INPUT_RATE - monotonic()))
        if mode == "disconnect":
            await ws.close()
            return dict(session=key, mode=mode, samples=len(pcm), closed=True)
        if mode == "cancel":
            await ws.send(json.dumps(dict(type="response.cancel")))
            await ws.send(json.dumps(dict(type="session.cancel")))
        else:
            await ws.send(json.dumps(dict(type="input.end", samples=len(pcm))))
        events = []
        while True:
            data = await asyncio.wait_for(ws.recv(), 10)
            if not isinstance(data, str):
                raise AssertionError("unexpected audio in initial listen-only window")
            e = json.loads(data)
            if e["session_id"] != key:
                raise AssertionError("session mismatch")
            events.append(e["type"])
            if e["type"] == "session.error":
                raise RuntimeError(e)
            if e["type"] in ("session.done", "session.cancelled"):
                if e["active"] or e["pool"] != pool or e["samples"] != len(pcm):
                    raise AssertionError(f"incorrect final state {e}")
                if mode == "cancel":
                    if (
                        e["type"] != "session.cancelled"
                        or "audio.interrupted" not in events
                    ):
                        raise AssertionError("cancellation not acknowledged")
                elif (
                    e["type"] != "session.done"
                    or events.count("unit") != (len(pcm) + INPUT_RATE - 1) // INPUT_RATE
                ):
                    raise AssertionError("wrong input unit count")
                return dict(
                    mode=mode,
                    session=key,
                    samples=len(pcm),
                    events=events,
                    pool=e["pool"],
                )


async def run(opts):
    src = opts.src
    ready = json.loads(opts.ready.read_text())
    release = json.loads(checked(src / "release.json", MANIFEST).read_text())
    case = release["pilot"][0]
    pcm = input_pcm(
        checked(src / "pilot" / case / "input.wav", release["cases"][case]["sha256"])
    )
    uri = f"ws://127.0.0.1:{opts.port}" + PATH
    checks = []
    for mode, n in (
        ("cancel", 17440),
        ("exact", 32000),
        ("disconnect", 9600),
        ("partial", 16073),
    ):
        checks.append(await one(uri, pcm[:n], mode, ready["pool"]))
        if mode == "disconnect":
            # Allow one native unit for an unacknowledged transport-level close.
            await asyncio.sleep(1)
    if len({x["session"] for x in checks}) != len(checks):
        raise AssertionError("session ID reused")
    report = dict(scored_as_fdb_v3=False, source=case, checks=checks)
    with opts.output.open("x") as out:
        out.write(json.dumps(report, indent=2) + "\n")
    print("Session cleanup verified", len(checks))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--ready", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--port", type=int, default=int(os.getenv("FL_DUPLEX_PORT", "8000")))
    asyncio.run(run(p.parse_args()))


if __name__ == "__main__":
    main()
