# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


"""Project model turns and client-owned functions onto Realtime events."""

from __future__ import annotations

import base64
import json
import secrets
from dataclasses import dataclass, field


def uid(prefix):
    return prefix + "_" + secrets.token_hex(12)


@dataclass
class Response:
    id: str = field(default_factory=lambda: uid("resp"))
    output: list = field(default_factory=list)
    text: list = field(default_factory=list)
    chunks: int = 0

    def wire(self, status="in_progress", reason=None):
        response = dict(
            id=self.id, object="realtime.response", status=status, output=self.output
        )
        if reason:
            response["status_details"] = dict(type=status, reason=reason)
        return response

    def indexes(self):
        return dict(
            response_id=self.id,
            item_id=self.output[0]["id"],
            output_index=0,
            content_index=0,
        )


class Output:
    def __init__(self, send):
        self.send = send
        self.native = False
        self.turns = {}
        self.previous = None
        self.predecessors = {}

    async def conversation(self, item, stage):
        item_id = item["id"]
        if stage == "added":
            previous = self.previous
            self.predecessors[item_id] = previous
            self.previous = item_id
        else:
            previous = self.predecessors.pop(item_id)
        await self.send(
            "conversation.item." + stage, item=item, previous_item_id=previous
        )

    async def add(self, response, item):
        index = len(response.output)
        response.output.append(item)
        if not self.native:
            await self.send(
                "response.output_item.added",
                response_id=response.id,
                output_index=index,
                item=item,
            )
            await self.conversation(item, "added")
        return dict(response_id=response.id, item_id=item["id"], output_index=index)

    async def complete(self, response, index, status="completed"):
        item = response.output[index]
        item["status"] = status
        if not self.native:
            await self.send(
                "response.output_item.done",
                response_id=response.id,
                output_index=index,
                item=item,
            )
            await self.conversation(item, "done")

    async def create(self):
        response = Response()
        await self.send("response.created", response=response.wire())
        return response

    async def call(self, call_id, name, args):
        # The engine emits complete calls, including on turns without speech.
        active = next(reversed(self.turns.values()), None)
        response = active or await self.create()
        item = dict(
            id=uid("item"),
            object="realtime.item",
            type="function_call",
            name=name,
            call_id=call_id,
            arguments="",
            status="in_progress",
        )
        index = await self.add(response, item)
        arguments = json.dumps(
            args, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
        if not self.native:
            await self.send(
                "response.function_call_arguments.delta",
                **index,
                call_id=call_id,
                delta=arguments,
            )
        item["arguments"] = arguments
        await self.send(
            "response.function_call_arguments.done",
            **index,
            call_id=call_id,
            name=name,
            arguments=arguments,
        )
        await self.complete(response, index["output_index"])
        if active is None:
            await self.send(
                "response.done",
                response=response.wire("completed", "stop" if self.native else None),
            )

    async def speech(self, key):
        if key not in self.turns:
            response = await self.create()
            self.turns[key] = response
            item = dict(
                id=uid("item"),
                object="realtime.item",
                type="message",
                role="assistant",
                content=[],
                status="in_progress",
            )
            await self.add(response, item)
            item["content"].append(dict(type="output_audio", transcript=""))
            if not self.native:
                await self.send(
                    "response.content_part.added",
                    **response.indexes(),
                    part=dict(type="audio", transcript=""),
                )
        return self.turns[key]

    async def transcript(self, key, text):
        if text:
            response = await self.speech(key)
            response.text.append(text)
            await self.send(
                "response.output_audio_transcript.delta",
                **response.indexes(),
                delta=text,
            )

    async def audio(self, key, chunk):
        response = await self.speech(key)
        extra = {"sglang": {"chunk_seq": response.chunks}} if self.native else {}
        await self.send(
            "response.output_audio.delta",
            **response.indexes(),
            delta=base64.b64encode(chunk).decode("ascii"),
            **extra,
        )
        response.chunks += 1

    async def finish(self, key, cause=None):
        response = self.turns.pop(key, None)
        if response is None:
            return
        if cause and self.native:
            await self.send("sglang.output.stop", response_id=response.id)
        indexes = response.indexes()
        text = "".join(response.text)
        response.output[0]["content"][0]["transcript"] = text
        await self.send("response.output_audio.done", **indexes)
        await self.send(
            "response.output_audio_transcript.done", **indexes, transcript=text
        )
        if not self.native:
            await self.send(
                "response.content_part.done",
                **indexes,
                part=dict(type="audio", transcript=text),
            )
        await self.complete(response, 0, "incomplete" if cause else "completed")
        status = "cancelled" if cause else "completed"
        if self.native:
            reason = {
                "client": "client_cancelled",
                "speech": "interrupted",
                "close": "client_closed",
            }.get(cause, "stop")
        else:
            reason = (
                "turn_detected"
                if cause == "speech"
                else "client_cancelled"
                if cause
                else None
            )
        await self.send("response.done", response=response.wire(status, reason))

    async def finish_all(self, cause=None):
        for key in list(self.turns):
            await self.finish(key, cause)
