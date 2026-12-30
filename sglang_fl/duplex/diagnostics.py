# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic on-device proofs. These are not benchmark samples."""

import hashlib
import json
import logging
from time import perf_counter

import numpy as np
import torch
from sglang.srt import runtime_context as rt
from .tokenizer import load_tokenizer

logger = logging.getLogger(__name__)


def _compare(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return {
        "cosine": float(torch.nn.functional.cosine_similarity(a, b, dim=0)),
        "max_abs": float((a - b).abs().max()),
        "l2": float((a - b).norm()),
    }


def _array(x):
    out = x.detach().float().cpu().numpy().copy()
    if not np.isfinite(out).all():
        raise RuntimeError("non-finite real checkpoint output")
    return out


def _steps(decoder, output, n, teacher, trace):
    ids, states = [], []
    if teacher is not None and (
        len(teacher) != n
        or any(
            type(x) is not int or not 0 <= x < decoder.decoder.vocab for x in teacher
        )
    ):
        raise ValueError("invalid teacher IDs")
    for i in range(n):
        scores, choices = output.logits.topk(2)
        trace.append(dict(top=choices.tolist(), margin=float(scores[0] - scores[1])))
        token = int(output.logits.argmax().item()) if teacher is None else teacher[i]
        ids.append(token)
        # A token's conditioning is the state produced *after* consuming that token.
        output = decoder.push([token])
        if output.hidden is not None:
            states.append(output.hidden)
    return ids, states, output


def verify_pair(pair):
    t, v = pair.thinker, pair.talker
    context = rt.get_context()
    if t.ctx is v.ctx or t.ctx.parallel.world_group is not v.ctx.parallel.world_group:
        raise RuntimeError("invalid model context or parallel group sharing")
    if t.runner.token_to_kv_pool is v.runner.token_to_kv_pool:
        raise RuntimeError("decoder KV pools are aliased")
    if pair.opts.graph:
        if not all(d.runner.decode_cuda_graph_captured for d in (t, v)):
            raise RuntimeError("requested decode graphs were not captured")
        if t.runner.decode_cuda_graph_runner is v.runner.decode_cuda_graph_runner:
            raise RuntimeError("decoder graphs are aliased")
    tok = load_tokenizer(pair.checkpoint.root)
    prompts = [
        "<|im_start|>user\nSay a friendly greeting.<|im_end|>\n<|im_start|>assistant\n",
        "<|im_end|>\n<|im_start|>user\nNow say goodbye.<|im_end|>\n<|im_start|>assistant\n",
    ]
    ref = getattr(pair.opts, "teacher", None)
    frozen = json.loads(ref.read_text())["proof"]["rounds"] if ref else [{}, {}]
    if len(frozen) != 2 or (
        ref and not all("codes" in r and "text" in r for r in frozen)
    ):
        raise ValueError("need two complete diagnostic rounds")
    before = [t.available(), v.available()]
    rounds = []
    arrays = {}
    start = perf_counter()
    with pair.session() as (q, a):
        for i, prompt in enumerate(prompts):
            source = tok.encode(prompt, add_special_tokens=False)
            q0, a0 = q.length, a.length
            first = q.push(source)
            text_trace = []
            codec_trace = []
            ids, hidden, qlast = _steps(q, first, 4, frozen[i].get("text"), text_trace)
            h = torch.stack(hidden)
            cond = pair.condition(ids, h)
            if (
                h.shape != (4, t.width)
                or cond.shape != (5, v.width)
                or cond.device != pair.device
            ):
                raise RuntimeError("wrong conditioning shape or device")
            placeholders = [v.vocab - 1] * len(cond)
            saved_cond = cond.clone()
            if i == 0:
                empty = pair.condition(ids, torch.zeros_like(h))
                alt = a.push(placeholders, empty)
                a.rewind(a0)
            first_codec = a.push(placeholders, cond)
            if not torch.equal(saved_cond, cond):
                raise RuntimeError("decoder changed a session-owned tensor")
            if i == 0:
                effect = {
                    "conditions": _compare(cond, empty),
                    "codec_logits": _compare(first_codec.logits, alt.logits),
                }
                if (
                    effect["conditions"]["l2"] > 4.3
                    or effect["conditions"]["max_abs"] > 2.1
                ):
                    raise RuntimeError(f"invalid normalized condition delta {effect}")
                if min(row["l2"] for row in effect.values()) <= 0:
                    raise RuntimeError("speech decoder ignored hidden state")
            codes, _, alast = _steps(
                a, first_codec, 5, frozen[i].get("codes"), codec_trace
            )
            if (q.length, a.length) != (
                q0 + len(source) + len(ids),
                a0 + len(cond) + len(codes),
            ):
                raise RuntimeError("KV cursor mismatch")
            if rt.get_context() is not context:
                raise RuntimeError("runner leaked its runtime context")
            for name, tensor in {
                "prompt": first.logits,
                "thought": qlast.logits,
                "hidden": h,
                "condition": cond,
                "codec": first_codec.logits,
                "speech": alast.logits,
            }.items():
                arrays[f"r{i}_{name}"] = _array(tensor)
            rounds.append(
                {
                    "text": ids,
                    "codes": codes,
                    "thinker_scores": text_trace,
                    "talker_scores": codec_trace,
                    "hidden": list(h.shape),
                    "condition": list(cond.shape),
                    "hidden_dtype": str(h.dtype),
                    "condition_dtype": str(cond.dtype),
                    "before": [q0, a0],
                    "after": [q.length, a.length],
                    "thinker_row": q.rows[0],
                    "talker_row": a.rows[0],
                }
            )
            logger.info("dual decoder round %s", rounds[-1])
        # Abandon a partially decoded turn and verify that future tokens are invisible.
        with q.speculative(), a.speculative():
            next_q = q.push([ids[-1]])
            next_a = a.push([codes[-1]])
        cancels = [
            _compare(next_q.logits, q.push([ids[-1]]).logits),
            _compare(next_a.logits, a.push([codes[-1]]).logits),
        ]
        if any(c["max_abs"] > 0.05 for c in cancels):
            raise RuntimeError(f"rewind mismatch: {cancels}")
    if [t.available(), v.available()] != before:
        raise RuntimeError("KV leak on session close")
    with pair.session() as (q, a):
        first = q.push(tok.encode(prompts[0], add_special_tokens=False))
        restored = _compare(
            first.logits, torch.from_numpy(arrays["r0_prompt"]).to(pair.device)
        )
        if restored["max_abs"] > 0.05 or a.length != 0:
            raise RuntimeError(f"stale session state: {restored}")
    if [t.available(), v.available()] != before:
        raise RuntimeError("KV leak after reuse")
    if pair.opts.graph and any(d.calls["replay"] == 0 for d in (t, v)):
        raise RuntimeError("captured graph was never replayed")
    vision = None
    if pair.checkpoint.slotted:
        from .vision import FrameEncoder

        with t.scope():
            frame_encoder = FrameEncoder(pair.checkpoint, pair.device)
            image = np.zeros((360, 640, 3), dtype=np.uint8)
            image[:180, :, 1] = 255
            left, h, w = frame_encoder(image)
            right, _, _ = frame_encoder(image[::-1].copy())
            diff = _compare(left, right)
            if not torch.isfinite(left).all() or not diff["l2"] > 0:
                raise RuntimeError("vision input did not affect frame embeddings")
            vision = dict(
                weights=frame_encoder.counts,
                grid=[h, w],
                device=str(left.device),
                difference=diff,
            )
    if pair.opts.report:
        np.savez(pair.opts.report.with_suffix(".npz"), **arrays)
    return {
        "teacher_forced": bool(ref),
        "vision": vision,
        "seconds": perf_counter() - start,
        "rounds": rounds,
        "independent_contexts": True,
        "shared_world_size": t.ctx.parallel.world_group.world_size,
        "released": True,
        "restored": restored,
        "cancel_replay": cancels,
        "hidden_effect": effect,
        "thinker": t.info(),
        "talker": v.info(),
        "sha256": {
            k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in arrays.items()
        },
    }
