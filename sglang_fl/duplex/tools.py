# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


"""Bounded, same-session tool calls. An endpoint never executes client code."""

from __future__ import annotations

import json
import math
import re
from copy import deepcopy
from dataclasses import dataclass, field

NAME = re.compile(r"[a-zA-Z_][a-zA-Z_0-9]{0,62}")
TYPES = {"integer": int, "number": (int, float), "string": str, "boolean": bool}
MAX_CALL_TOKENS = 192
MAX_TOOLS = 24


def literal(value) -> str:
    """A result is data, even if a string contains checkpoint control tokens."""
    return (
        json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
    )


def _pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate JSON key")
        out[key] = value
    return out


def strict_json(text):
    def reject(constant):
        raise ValueError(f"invalid JSON number {constant}")

    parsed = json.loads(text, object_pairs_hook=_pairs, parse_constant=reject)
    literal(parsed).encode("utf-8")
    return parsed


def _name(value):
    if not isinstance(value, str) or NAME.fullmatch(value) is None:
        raise ValueError("invalid function or field name")
    return value


@dataclass(frozen=True)
class Function:
    name: str
    description: str
    parameters: dict
    required: frozenset
    defaults: dict = field(default_factory=dict)
    schema: dict = field(default_factory=dict)

    @classmethod
    def parse(cls, spec):
        if not isinstance(spec, dict):
            raise ValueError("expected a function schema")
        name = _name(spec.get("name"))
        description = spec.get("description", "")
        if not isinstance(description, str) or len(description) > 512:
            raise ValueError("invalid function description")
        schema = spec.get("parameters", {})
        if not isinstance(schema, dict) or schema.get("type") != "object":
            raise ValueError("expected object parameters")
        fields = schema.get("properties")
        required = schema.get("required", [])
        if (
            not isinstance(fields, dict)
            or len(fields) > 16
            or not isinstance(required, list)
        ):
            raise ValueError("invalid parameter collection")
        params = {}
        for key, item in fields.items():
            if not isinstance(item, dict) or item.get("type") not in TYPES:
                raise ValueError("expected scalar parameter type")
            params[_name(key)] = item["type"]
        if not all(isinstance(x, str) and x in params for x in required):
            raise ValueError("unknown required parameter")
        defaults = {}
        for key, item in fields.items():
            if "default" in item:
                if key in required:
                    raise ValueError("a required field cannot have a default")
                value = item["default"]
                if value is not None:
                    cls(name, description, params, frozenset()).check({key: value})
                defaults[key] = value
        return cls(
            name, description, params, frozenset(required), defaults, deepcopy(schema)
        )

    def check(self, args):
        if (
            not isinstance(args, dict)
            or not self.required <= args.keys() <= self.parameters.keys()
        ):
            raise ValueError("unexpected or missing argument")
        for key, v in args.items():
            kind = self.parameters[key]
            if v is None and key in self.defaults and self.defaults[key] is None:
                continue
            if not isinstance(v, TYPES[kind]) or (
                isinstance(v, bool) and kind != "boolean"
            ):
                raise ValueError("argument type mismatch")
            if isinstance(v, str) and len(v) > 512:
                raise ValueError("argument too long")
            if type(v) in (int, float) and (abs(v) > 1e15 or not math.isfinite(v)):
                raise ValueError("argument out of bounds")

    def same_invocation(self, first, second):
        """A defaulted argument and its explicit equivalent are one action."""
        return {**self.defaults, **first} == {**self.defaults, **second}

    def compact(self):
        return (
            self.name
            + "("
            + ", ".join(
                k + ("" if k in self.required else "?") + ": " + v
                for k, v in self.parameters.items()
            )
            + ")"
        )


def registry(specs):
    if (
        not isinstance(specs, list)
        or len(specs) > MAX_TOOLS
        or len(literal(specs)) > 16384
    ):
        raise ValueError("invalid function collection")
    functions = {}
    for spec in specs:
        f = Function.parse(spec)
        if f.name in functions:
            raise ValueError("duplicate schema")
        functions[f.name] = f
    return functions


def parse_action(text, functions):
    data = strict_json(text)
    if not isinstance(data, dict) or set(data) != {"name", "arguments"}:
        raise ValueError("expected name and arguments")
    f = functions.get(_name(data["name"]))
    if f is None:
        raise ValueError("unknown tool")
    f.check(data["arguments"])
    return data


def response_tokens(call_id, name, result):
    payload = literal(dict(id=call_id, name=name, result=result))
    if len(payload) > 4096:
        raise ValueError("tool response too large")
    return "<tool_response>\n" + payload + "\n</tool_response>"


class Interceptor:
    """Only tokens outside action spans can condition speech, including on parse failure."""

    def __init__(self, tokenizer, functions):
        self.tokenizer = tokenizer
        self.functions = functions
        self.start = tokenizer.convert_tokens_to_ids("<tool_call>")
        self.stop = tokenizer.convert_tokens_to_ids("</tool_call>")
        self.buffer = None
        self.overrun = False

    def feed(self, token):
        if token == self.start:
            if self.buffer is not None:
                self.overrun = True
            self.buffer = []
            return True, None
        if token == self.stop:
            buf, self.buffer = self.buffer, None
            malformed, self.overrun = self.overrun, False
            if malformed or buf is None:
                return True, dict(error="malformed action frame")
            try:
                text = self.tokenizer.decode(buf, skip_special_tokens=False)
                return True, parse_action(text, self.functions)
            except (ValueError, TypeError, RecursionError) as error:
                return True, dict(error=str(error))
        if self.buffer is None:
            return False, None
        if len(self.buffer) < MAX_CALL_TOKENS:
            self.buffer.append(token)
        else:
            self.overrun = True
        return True, None

    def reset(self):
        self.buffer = None
        self.overrun = False


@dataclass
class RequestWindow:
    """At most one check for an unaddressed spoken request after a long pause."""

    idle_limit: int
    heard: float = 0.0
    units: int = 0
    quiet: int = 0
    awaiting: bool = False

    def observe(self, voiced_seconds):
        if voiced_seconds:
            self.awaiting = True
            self.heard += voiced_seconds
            self.units += 1
            self.quiet = 0
        elif self.awaiting:
            self.quiet += 1

    def consume(self):
        self.awaiting = False
        self.heard = self.units = self.quiet = 0

    def trigger(self, speaking, listening):
        if not self.awaiting:
            return None
        if speaking:
            return "model_speak"
        if (
            listening
            and self.idle_limit
            and self.units >= 2
            and self.heard >= 1.0
            and self.quiet >= self.idle_limit
        ):
            return "unanswered_audio"
        return None
