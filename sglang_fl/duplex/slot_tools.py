# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


"""Validating translation between the slotted model and FL function events."""

from __future__ import annotations

from xml.etree import ElementTree

from .tools import literal, parse_action, strict_json


def instructions(functions):
    prompt = "You are operating in duplex Agent mode."
    if not functions:
        return prompt
    lines = []
    for f in functions.values():
        fields = {key: {"type": kind} for key, kind in f.parameters.items()}
        for key, value in f.defaults.items():
            fields[key]["default"] = value
        schema = dict(type="object", properties=fields, required=sorted(f.required))
        body = dict(name=f.name, description=f.description, parameters=schema)
        lines.append(literal(dict(type="function", function=body)))
    return (
        prompt
        + "\nUse the matching functions for the user's spoken requests, respecting corrections. "
        "Wait for actual results before making dependent calls. Speak in the user's language.\n"
        "<tools>\n" + "\n".join(lines) + "\n</tools>\n"
        "Call functions silently using one XML element per call, for example "
        '<function name="name"><param name="key">value</param></function>. '
        "Use CDATA for multiline text. Exclude parameters the user did not supply."
    )


def decode_call(text, functions):
    raw = text.strip()
    if not raw or len(raw) > 4096:
        raise ValueError("empty or oversized call")
    if raw.startswith("{"):
        return parse_action(raw, functions)
    if "<!DOCTYPE" in raw.upper() or "<!ENTITY" in raw.upper() or "<?" in raw:
        raise ValueError("only a single XML function is allowed")
    try:
        root = ElementTree.fromstring(raw)
    except ElementTree.ParseError as exc:
        raise ValueError("malformed XML function") from exc
    if (
        root.tag != "function"
        or set(root.attrib) != {"name"}
        or (root.text or "").strip()
    ):
        raise ValueError("expected a named function")
    name = root.attrib["name"]
    if name not in functions:
        raise ValueError("unknown function")
    f = functions[name]
    args = {}
    for p in root:
        key = p.get("name")
        if (
            p.tag != "param"
            or set(p.attrib) != {"name"}
            or key not in f.parameters
            or key in args
            or len(p)
            or (p.tail or "").strip()
        ):
            raise ValueError("invalid or repeated function parameter")
        value = p.text or ""
        if f.parameters[key] != "string":
            value = strict_json(value.strip())
        args[key] = value
    f.check(args)
    return dict(name=name, arguments=args)


class Slots:
    def __init__(self, tk):
        self.tk = tk
        self.base = tk.convert_tokens_to_ids("<|endoftext|>")
        self.ids = {}
        for name in (
            "user_video_slot",
            "user_audio_slot",
            "input_event_slot",
            "ai_spoken_slot",
            "ai_non_spoken_slot",
            "tool_response_event",
            "tool_call_id",
            "tool_response",
            "tool_call",
            "think",
            "image",
            "unit",
        ):
            for prefix in ("", "/"):
                tag = f"<{prefix}{name}>"
                self.ids[prefix + name] = self._single(tag)
        for name in (
            "listen",
            "speak",
            "tts_pad",
            "turn_eos",
            "chunk_eos",
            "no_action",
            "non_spoken_eos",
            "non_spoken_budget_reached",
            "im_start",
            "im_end",
        ):
            self.ids[name] = self._single(f"<|{name}|>")
        if self.base != 248044 or len(set(self.ids.values())) != len(self.ids):
            raise ValueError("unsupported special token table")

    def _single(self, tag):
        token = self.tk.convert_tokens_to_ids(tag)
        if not isinstance(token, int) or self.tk.encode(
            tag, add_special_tokens=False
        ) != [token]:
            raise ValueError(f"missing {tag}")
        return token

    def __getitem__(self, name):
        return self.ids[name]

    def text(self, content):
        ids = self.tk.encode(content, add_special_tokens=False)
        if any(token >= self.base for token in ids):
            raise ValueError("unexpected control token in ordinary data")
        return ids

    def system(self, functions):
        return [
            self["im_start"],
            *self.text("system\n" + instructions(functions)),
            self["im_end"],
        ]

    def responses(self, replies):
        if not replies:
            return []
        result = [self["input_event_slot"]]
        for cid, value in replies:
            payload = literal(value)
            if len(payload) > 4096:
                raise ValueError("tool response too large")
            result.extend(
                [
                    self["tool_response_event"],
                    self["tool_call_id"],
                    *self.text(cid),
                    self["/tool_call_id"],
                    self["tool_response"],
                    *self.text(payload),
                    self["/tool_response"],
                    self["/tool_response_event"],
                ]
            )
        return [*result, self["/input_event_slot"]]
