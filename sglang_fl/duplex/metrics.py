# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


"""Opt-in local benchmark records. Never attach worker internals to client messages."""

from __future__ import annotations

import json
import os
from pathlib import Path


class SessionMetrics:
    def __init__(self, directory, key):
        self.key = key
        self.count = 0
        self.ids = {}
        # Generated session keys, fresh files, private to the server user.
        path = Path(directory) / (key + ".jsonl")
        self.file = open(
            path,
            "x",
            encoding="utf-8",
            opener=lambda p, flags: os.open(p, flags, 0o600),
        )

    def write(self, elapsed, kind, **fields):
        self.count += 1
        fields.pop("text", None)
        fields.pop("actions", None)
        if "accepted" in fields:
            fields["accepted"] = [
                {**ack, "id": self.ids[ack["id"]]} for ack in fields["accepted"]
            ]
        if kind == "tool_call":
            self.ids[fields["id"]] = fields.pop("call_id")
            # Only the local benchmark client retains the actual arguments.
            fields.pop("arguments", None)
        if kind in ("tool_call", "tool.received", "tool.applied"):
            fields["id"] = self.ids[fields["id"]]
        row = dict(
            type=kind,
            session_id=self.key,
            event=self.count,
            media_us=round(elapsed * 1e6),
            **fields,
        )
        self.file.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        if kind in ("unit", "released"):
            self.file.flush()

    def close(self):
        self.file.close()
