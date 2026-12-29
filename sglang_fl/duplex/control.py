# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


"""In-context action selection over the live Thinker's audio and tool-result KV."""

from __future__ import annotations

import math

from .tools import literal, parse_action, strict_json

ASK = (
    "Listen to the user's request, including corrections. Choose the next required function. "
    "Do not ask a question. Do not make up answers. Return one JSON object with keys "
    '"name" and "arguments" for that function only, or null if no action is required.'
)
NEXT = (
    "Use the user's original spoken request and the real tool results above. "
    "Return null if all the requested actions are complete. Otherwise choose the next "
    "unperformed function. Use identifiers from the tool results. Never repeat an "
    'already completed action. Return one JSON object with keys "name" and "arguments", or null.'
)


def _question(text):
    return (
        "<|im_start|>user\n"
        + text
        + "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def _pending(dialog, trace):
    """A constrained two-way decision by the same Thinker, with no external planner."""
    q = dialog.q
    start = q.length
    check = "The following calls already succeeded: " + literal(dialog.completed)
    check += "\nWhat should happen next? Reply STOP if you have completed the user's tasks. Reply CALL only if another function is still needed."
    step = q.push(dialog.encode(_question(check)))
    choices = [dialog.encode(word)[0] for word in ("STOP", "CALL")]
    stop, more = step.logits[choices].float().tolist()
    q.rewind(start)
    # An additional unrequested side effect is expensive. Bias the binary
    # branch toward stopping when the model's own scores are close.
    odds = getattr(dialog.engine.opts, "followup_min_odds", 19.0)
    trace["branch"] = {
        "stop_logit": stop,
        "call_logit": more,
        "min_odds": odds,
        "kv": start,
    }
    return more - stop > math.log(odds)


def propose(dialog, followup, cancel=None, trigger="tool_result"):
    """Use a reversible control span, committing only a verified model action."""
    q = dialog.q
    tk = dialog.tk
    m = dialog.m
    saved = q.length
    prompt = _question(NEXT if followup else ASK)
    preamble = '{"name":"'
    header = "<tool_call>\n" + preamble
    skip = {
        m.listen,
        m.speak,
        m.chunk_eos,
        m.chunk_tts_eos,
        m.tts_bos,
        m.tts_eos,
        dialog.actions.start,
    }
    stop = {
        dialog.actions.stop,
        m.turn_eos,
        tk.convert_tokens_to_ids("<|im_end|>"),
        tk.eos_token_id,
    }
    raw = []
    ids = []
    trace = dict(followup=followup, kv=saved, raw=raw, trigger=trigger)
    event = None
    try:
        if cancel is not None and cancel.is_set():
            return None
        if followup and not _pending(dialog, trace):
            trace["decoded"] = "STOP"
            dialog.decisions.append(trace)
            return None
        if followup:
            out = q.push(dialog.encode(prompt + header))
        else:
            step = q.push(dialog.encode(prompt))
            no_call, invoke = (
                step.logits[[dialog.encode("null")[0], dialog.actions.start]]
                .float()
                .tolist()
            )
            trace["intent"] = {"no_tool": no_call, "tool": invoke}
            if no_call > invoke:
                trace["decoded"] = "null"
                dialog.decisions.append(trace)
                return None
            out = q.push(dialog.encode(header))
        for _ in range(80):
            if cancel is not None and cancel.is_set():
                trace.update(
                    cancelled=True, decoded=tk.decode(ids, skip_special_tokens=False)
                )
                dialog.decisions.append(trace)
                return None
            token = int(out.logits.argmax().item())
            raw.append(token)
            if len(raw) >= 6 and all(t == token for t in raw[-6:]):
                break
            if token in stop:
                break
            if token not in skip:
                ids.append(token)
                text = (preamble + tk.decode(ids, skip_special_tokens=False)).strip()
                if text == "null":
                    break
                if text.endswith("}"):
                    try:
                        strict_json(text)
                    except ValueError:
                        pass
                    else:
                        break
            out = q.push([token])
    finally:
        if not q.failed:
            q.rewind(saved)
    text = (preamble + tk.decode(ids, skip_special_tokens=False)).strip()
    trace["decoded"] = text
    if cancel is not None and cancel.is_set():
        trace["cancelled"] = True
    elif text != "null":
        try:
            parsed = parse_action(text, dialog.functions)
            if dialog.duplicate(parsed):
                event = dict(
                    error="duplicate tool action",
                    reason="duplicate",
                    name=parsed["name"],
                )
            else:
                q.push(
                    dialog.encode("<tool_call>\n" + literal(parsed) + "\n</tool_call>")
                )
                trace["committed_kv"] = q.length
                event = dialog.action(parsed)
        except (ValueError, TypeError, RecursionError) as exc:
            event = dict(error=str(exc))
    dialog.decisions.append(trace)
    return event
