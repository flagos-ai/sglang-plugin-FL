# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


"""Validating translation between the slotted model and FL function events."""

from __future__ import annotations

import json
from xml.etree import ElementTree

from .tools import literal, parse_action, strict_json


def instructions(functions):
    yield "You are operating in duplex Agent mode."
    if not functions:
        return
    # ToolSerializerMiniCPM4Xml, copyright 2026 OpenBMB, Apache-2.0.
    _PREAMBLE = (
        "You are provided with function signatures within <tools></tools> XML tags:\n"
    )
    _DEFINITIONS_WRAP = "<tools>\n{definitions}\n</tools>\n"
    _GUIDELINES = (
        "\nTool usage guidelines:\n"
        "- You may call zero or more functions. If no function calls are needed, "
        "just answer normally and do not include any <function ... </function>.\n"
        "- When calling a function, return an XML object within <function ... </function> using:\n"
        '<function name="function-name"><param name="param-name">param-value</param></function>\n'
        "- param-value may be multi-line. If it contains <, & or newline characters, "
        "wrap it in a CDATA block: "
        '<param name="param-name"><![CDATA[...multi-line value...]]></param>'
    )

    tools = [
        dict(
            type="function",
            function=dict(name=f.name, description=f.description, parameters=f.schema),
        )
        for f in functions.values()
    ]
    yield _PREAMBLE
    yield _DEFINITIONS_WRAP.format(
        definitions=json.dumps(tools, ensure_ascii=False, allow_nan=False)
    )
    yield _GUIDELINES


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
            *self.text("system\n"),
            *(
                token
                for segment in instructions(functions)
                for token in self.text(segment)
            ),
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
