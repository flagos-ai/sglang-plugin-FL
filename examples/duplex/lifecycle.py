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
from bench_realtime import RealtimeStream
from sglang_fl.duplex.protocol import FRAME_IN, INPUT_RATE, PATH


async def one(uri, pcm, mode, pool):
    async with connect(uri, compression=None, proxy=None, close_timeout=3) as ws:
        stream = RealtimeStream(ws)
        await stream.configure(timeout=25)
        if stream.records.path is None:
            raise ValueError(
                "Set FL_DUPLEX_TRACE_DIR on both sides for KV verification"
            )
        started = monotonic()

        async def capture():
            for start in range(0, len(pcm), FRAME_IN):
                await asyncio.sleep(max(0, started + start / INPUT_RATE - monotonic()))
                await stream.append(pcm[start : start + FRAME_IN])
            await asyncio.sleep(max(0, started + len(pcm) / INPUT_RATE - monotonic()))
            if mode == "disconnect":
                await ws.close()
            elif mode == "cancel":
                # Abort the whole session even if the model is only listening.
                await stream.stop()
            else:
                await stream.finish()

        async def observe():
            if mode == "disconnect":
                async for _ in ws:
                    pass
                return None
            async for kind, row in stream.observations():
                if kind == "released":
                    return row

        tasks = [asyncio.create_task(fn()) for fn in (capture, observe)]
        try:
            _, released = await asyncio.wait_for(
                asyncio.gather(*tasks), len(pcm) / INPUT_RATE + 30
            )
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        if mode == "disconnect":
            # Socket close precedes asynchronous worker cleanup.
            deadline = monotonic() + 10
            while True:
                stream.records.read()
                if (
                    stream.records.rows
                    and stream.records.rows[-1]["type"] == "released"
                ):
                    break
                if monotonic() > deadline:
                    raise TimeoutError("worker failed to release disconnected session")
                await asyncio.sleep(0.02)
            released = stream.records.released()
        if released["active"] or released["pool"] != pool or released["unapplied"]:
            raise AssertionError("KV reservations or function outputs leaked")
        return dict(
            mode=mode,
            session=stream.key,
            samples=stream.sent,
            consumed=released["samples"],
            output_samples=released["output_samples"],
            units=stream.units,
            drained=stream.drained,
            pool=released["pool"],
        )


async def run(opts):
    src = opts.src
    ready = json.loads(opts.ready.read_text())
    if ready["path"] != PATH or not ready["native_full_duplex"]:
        raise ValueError("Expected the Realtime native endpoint")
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
