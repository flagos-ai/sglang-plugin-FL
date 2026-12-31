# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


"""Realtime GA and SGLang-Omni native session negotiation and media formats."""

from __future__ import annotations

import base64
import io
import math
from dataclasses import dataclass
from .frame_stack import MAX_STACK_FRAMES

import numpy as np

from .protocol import INPUT_RATE, OUTPUT_RATE
from .tools import registry

MAX_IMAGE_BYTES = 512 * 1024
MAX_MESSAGE = 4 * ((MAX_IMAGE_BYTES + 2) // 3) + 32768


class InvalidEvent(ValueError):
    def __init__(self, message, param=None, *, code="invalid_request"):
        super().__init__(message)
        self.param = param
        self.code = code


def fields(obj, allowed, param):
    if not isinstance(obj, dict):
        raise InvalidEvent("Expected a JSON object", param)
    for key in obj.keys() - set(allowed):
        raise InvalidEvent("Unsupported field", f"{param}.{key}", code="not_supported")
    return obj


def identifier(value, param):
    if not isinstance(value, str) or not 1 <= len(value) <= 256:
        raise InvalidEvent(
            "Expected a nonempty identifier of at most 256 characters", param
        )
    return value


def functions(tools):
    if not isinstance(tools, list):
        raise InvalidEvent("Expected a list of flat function tools", "session.tools")
    for tool in tools:
        fields(tool, ("type", "name", "description", "parameters"), "session.tools")
        if tool.get("type") != "function":
            raise InvalidEvent("Expected a flat function tool", "session.tools.type")
        schema = fields(
            tool.get("parameters"),
            ("type", "properties", "required", "additionalProperties"),
            "parameters",
        )
        if schema.get("additionalProperties", False) is not False:
            raise InvalidEvent(
                "Extra arguments are not supported", "parameters.additionalProperties"
            )
        props = schema.get("properties")
        if not isinstance(props, dict):
            raise InvalidEvent("Expected named properties", "parameters.properties")
        for spec in props.values():
            fields(spec, ("type", "default", "description"), "properties")
            if not isinstance(spec.get("description", ""), str):
                raise InvalidEvent(
                    "Expected a property description string", "description"
                )
    try:
        return registry(tools)
    except (TypeError, ValueError) as e:
        raise InvalidEvent(str(e), "session.tools") from e


def pcm(rate):
    return {"type": "audio/pcm", "rate": rate}


@dataclass(frozen=True)
class Settings:
    rate: int
    omni: bool
    tools: list
    registry: dict
    stack_frames: int = 1

    @classmethod
    def parse(cls, session, model):
        fields(
            session,
            (
                "type",
                "model",
                "output_modalities",
                "tools",
                "tool_choice",
                "audio",
                "sglang",
            ),
            "session",
        )
        if (
            session.get("type", "realtime") != "realtime"
            or session.get("model", model) != model
        ):
            raise InvalidEvent("Wrong session type or model", "session")
        if session.get("output_modalities", ["audio"]) != ["audio"]:
            raise InvalidEvent(
                "Only audio with its transcript is available",
                "session.output_modalities",
            )
        if session.get("tool_choice", "auto") != "auto":
            raise InvalidEvent(
                "Native generation requires auto tool choice", "session.tool_choice"
            )
        extension = fields(
            session.get("sglang", {}),
            ("interaction", "tail_policy", "finish_mode", "stack_frames"),
            "session.sglang",
        )
        for key, expected in (
            ("interaction", "native"),
            ("tail_policy", "pad"),
            ("finish_mode", "input_end"),
        ):
            value = extension.get(key, expected)
            if type(value) is not type(expected) or value != expected:
                raise InvalidEvent(
                    f"Only {expected} is available", "session.sglang." + key
                )
        stack_frames = extension.get("stack_frames", 1)
        if type(stack_frames) is not int or not 1 <= stack_frames <= MAX_STACK_FRAMES:
            raise InvalidEvent(
                f"Expected 1 to {MAX_STACK_FRAMES} frames per unit",
                "session.sglang.stack_frames",
            )
        audio = fields(session.get("audio", {}), ("input", "output"), "session.audio")
        mic = fields(
            audio.get("input", {}), ("format", "turn_detection"), "session.audio.input"
        )
        if mic.get("turn_detection") is not None:
            raise InvalidEvent(
                "This backend uses native continuous input, without turn commits",
                "session.audio.input.turn_detection",
                code="not_supported",
            )
        speaker = fields(audio.get("output", {}), ("format",), "session.audio.output")
        # Omni's native client sends an untyped update and 16 kHz timestamps.
        # GA sends type=realtime and defaults to PCM 24 kHz in both directions.
        native = "sglang" in session or "type" not in session
        fmt = fields(
            mic.get("format", {}),
            ("type", "rate", "channels"),
            "session.audio.input.format",
        )
        out = fields(
            speaker.get("format", {}),
            ("type", "rate", "channels"),
            "session.audio.output.format",
        )
        rate = fmt.get("rate", INPUT_RATE if native else OUTPUT_RATE)
        for f, hz in ((fmt, rate), (out, OUTPUT_RATE)):
            if (
                f.get("type", "audio/pcm") != "audio/pcm"
                or type(f.get("channels", 1)) is not int
                or f.get("channels", 1) != 1
                or type(f.get("rate", hz)) is not int
                or f.get("rate", hz) != hz
                or hz not in (INPUT_RATE, OUTPUT_RATE)
            ):
                raise InvalidEvent(
                    "Expected mono PCM16LE, 16/24 kHz input and 24 kHz output",
                    "session.audio",
                )
        tools = session.get("tools", [])
        return cls(
            rate,
            "sglang" in session or rate == INPUT_RATE,
            tools,
            functions(tools),
            stack_frames,
        )

    def describe(self, key, model, vision):
        result = dict(
            id=key,
            object="realtime.session",
            type="realtime",
            model=model,
            output_modalities=["audio"],
            tools=self.tools,
            tool_choice="auto",
            audio={
                "input": {"format": pcm(self.rate), "turn_detection": None},
                "output": {"format": pcm(OUTPUT_RATE)},
            },
        )
        if self.omni:
            granted = dict(
                interaction="native",
                native_full_duplex=True,
                proactive_output=False,
                turn_control=[None],
                client_commit=False,
                tail_policy="pad",
                native_unit_ms=1000,
                first_unit_ms=1000,
                microturn_ms=None,
                supports_cancel=True,
                supports_server_interrupt=False,
                supports_truncate=False,
                supports_resume=False,
                supports_text_injection=False,
                supports_natural_finish=False,
                supports_instruction_updates=False,
                supports_sampling_updates=False,
                input_audio_format=pcm(self.rate),
                output_audio_format=pcm(OUTPUT_RATE),
                input_modalities=["audio"],
                output_modalities=["audio"],
                pressure_policy="reject",
                strict_order=True,
            )
            if vision:
                granted["input_modalities"].append("image")
                granted["input_image_format"] = dict(
                    types=["image/jpeg", "image/png"],
                    max_bytes=MAX_IMAGE_BYTES,
                    max_frames_per_unit=self.stack_frames,
                    max_slice_nums=1,
                    default_max_slice_nums=1,
                    max_stack_frames=MAX_STACK_FRAMES,
                    max_stack_slice_nums=1,
                )
            result["sglang"] = dict(
                interaction="native",
                tail_policy="pad",
                finish_mode="input_end",
                stack_frames=self.stack_frames,
                granted=granted,
            )
        return result


def decode(value, limit, param):
    if not isinstance(value, str) or not value or len(value) > 4 * ((limit + 2) // 3):
        raise InvalidEvent("Missing or oversized base64 payload", param)
    try:
        data = base64.b64decode(value, validate=True)
    except ValueError as exc:
        raise InvalidEvent("Invalid base64 payload", param) from exc
    if not data or len(data) > limit:
        raise InvalidEvent("Missing or oversized payload", param)
    return data


def decode_image(value, mime=None):
    from PIL import Image

    data = decode(value, MAX_IMAGE_BYTES, "image")
    try:
        with Image.open(io.BytesIO(data), formats=("JPEG", "PNG")) as image:
            w, h = image.size
            if (
                min(w, h) < 1
                or max(w, h) > 1280
                or w * h > 1280 * 720
                or max(w, h) > 8 * min(w, h)
                or getattr(image, "is_animated", False)
                or (mime and mime != "image/" + image.format.lower())
            ):
                raise InvalidEvent(
                    "Unsupported image dimensions or content type", "image"
                )
            return np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise InvalidEvent("Expected one JPEG or PNG image", "image") from exc


def validate_clock(metadata, sequence, start):
    fields(metadata, ("seq", "t_start_ms"), "sglang")
    seq = metadata.get("seq")
    stamp = metadata.get("t_start_ms")
    if (
        type(seq) is not int
        or seq != sequence
        or (
            stamp is not None
            and (
                type(stamp) not in (float, int)
                or not math.isclose(stamp, start, abs_tol=1e-7, rel_tol=0)
            )
        )
    ):
        raise InvalidEvent(
            "Non-contiguous audio sequence or sample clock",
            "sglang",
            code="invalid_state",
        )


class Microphone:
    """Packet-independent 20 ms frames. Only the final frame can be short."""

    def __init__(self, rate):
        self.rate = rate
        self.buffer = bytearray()
        self.frame_bytes = rate // 50 * 2
        # Causal 2:3 low pass at 48 kHz. Its 96-sample delay is 2 ms.
        # Full source frames are multiples of three, so decimation has the
        # same phase on every frame, regardless of WebSocket packet sizes.
        x = np.arange(-96, 97)
        taps = np.sinc(2 * 7200 / 48000 * x) * np.kaiser(193, 8.6)
        self.taps = (2 * taps / taps.sum()).astype(np.float32)
        self.history = np.zeros(len(taps) - 1, dtype=np.float32)

    def frames(self, pcm, *, final=False):
        self.buffer.extend(pcm)
        while len(self.buffer) >= self.frame_bytes or (final and self.buffer):
            raw = self.buffer[: self.frame_bytes]
            del self.buffer[: len(raw)]
            frame = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
            if self.rate == INPUT_RATE:
                yield frame
            else:
                expanded = np.zeros(len(frame) * 2, dtype=np.float32)
                expanded[::2] = frame
                padded = np.concatenate([self.history, expanded])
                self.history[:] = padded[-len(self.history) :]
                yield np.convolve(padded, self.taps, "valid")[::3].copy()
