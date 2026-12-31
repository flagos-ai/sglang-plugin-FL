# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


"""MiniCPM-o 5 native spoken and non-spoken slots in the FL unit scheduler."""

from __future__ import annotations

from contextlib import ExitStack
from time import monotonic

import torch

from .audio import AudioState
from .frame_stack import FrameStack
from .engine import Dialog
from .slot_tools import decode_call
from .sampling import Sampler
from .tools import MAX_CALL_TOKENS


def canvas(start, prefix, grid, suffix, device):
    """Return the T/H/W axes, including the image's one-cell boundary halo."""
    h, w = grid
    if min(h, w) < 1 or min(prefix, suffix, start) < 0:
        raise ValueError("invalid visual canvas")
    base = start + prefix
    lo = max(base - 1, 0)
    after = base + max(h, w) + 1
    left = list(range(start, base))
    right = list(range(after, after + suffix))
    axes = [
        left + [base] * (h * w + 2) + right,
        left + [lo] + [base + j // w for j in range(h * w)] + [base + h] + right,
        left + [lo] + [base + j % w for j in range(h * w)] + [base + w] + right,
    ]
    return torch.tensor(axes, device=device, dtype=torch.long), after + suffix


class WaveWindow:
    """One complete 25 Hz window can become ready before the Talker finishes.

    The sole SRT owner launches both decoders. A separate worker only sees the
    per-turn synthesis cache and immutable codec IDs. Always join the worker
    before advancing to the next unit, replacing session state, or unwinding.
    """

    def __init__(self, dialog):
        self.dialog = dialog
        self.engine = dialog.engine
        self.future = None
        self.consumed = 0
        self.held = None

    def send(self, codes):
        if self.future is not None or self.engine.wave_pool is None:
            return
        state = self.dialog.synth
        if len(codes) < self.engine.vocoder.needed(state):
            return
        # The cache originated on the Talker stream. Keep the storage alive
        # until the consuming stream is done even when push replaces tensors.
        self.held = (*state.cache.values(), *vars(state.causal).values())
        self.consumed = len(codes)
        self.engine.wave_stream.wait_stream(self.engine.codec_stream)
        self.future = self.engine.wave_pool.submit(self.render, tuple(codes))

    def render(self, codes):
        start = monotonic()
        xp = self.engine.xp
        xp.set_device(0)
        stream = self.engine.wave_stream
        with torch.inference_mode(), xp.stream(stream):
            try:
                wave = self.dialog.emit(codes, False)
            finally:
                stream.synchronize()
        return wave, start, monotonic()

    def join(self):
        if self.future is None:
            return b"", None, None
        try:
            return self.future.result()
        finally:
            self.held = None
            self.future = None


class SlotDialog(Dialog):
    """Session-owned hybrid state, speech stream and pending tool transactions."""

    def __init__(self, engine, functions, mode):
        self.engine = engine
        self.pair = engine.pair
        self.tk = engine.tk
        self.m = engine.slots
        self.mode = mode
        self.seed = engine.opts.seed
        self.graph_controls = engine.opts.graph
        self.sample = Sampler(engine.device, engine.marks, self.seed, True)
        self.functions = functions
        self.pending = {}
        self.inbox = []
        self.next_call = 0
        self.reply_epoch = None
        self.wrapper = None
        self.payload = []
        self.owed = False
        self.overflow = False
        self.turn_open = False
        self.audio = AudioState()
        self.index = self.turn = self.drain = self.epoch = 0
        self.synth = None
        self.kv = ExitStack()
        self.allowed = {}
        try:
            self.q, self.a = self.kv.enter_context(self.pair.session())
            self.q.push(self.m.system(functions))
            self.engine.xp.synchronize()
        except BaseException:
            self.close()
            raise

    def select(self, scores, specials, ordinary=False):
        """Return a device scalar so the other decoder may run before the host wait."""
        if specials not in self.allowed:
            self.allowed[specials] = torch.tensor(
                [self.m[name] for name in specials],
                dtype=torch.long,
                device=scores.device,
            )
        indices = self.allowed[specials]
        choices = scores.index_select(0, indices)
        best = choices.argmax()
        token = indices.gather(0, best.view(1))[0]
        if ordinary:
            value, word = scores[: self.m.base].max(dim=0)
            return torch.where(value >= choices.max(), word, token)
        return token

    def interrupt(self, epoch):
        if epoch != self.epoch:
            self.reset_voice()
            self.turn_open = False
            self.reply_epoch = None
            self.epoch = epoch
            # Never execute a tool whose opening span was cancelled.
            if self.wrapper is not None:
                self.overflow = True

    def react(self, reply, epoch, cancel):
        clock = monotonic()
        cid, _ = reply
        if cid not in self.pending or any(c == cid for c, _ in self.inbox):
            raise ValueError("unknown or duplicate tool result")
        self.inbox.append(reply)
        if epoch == self.epoch and not cancel.is_set():
            self.reply_epoch = epoch
        return dict(
            epoch=epoch,
            _worker_clock=clock,
            accepted=[],
            actions=[],
            decisions=[],
            kv=self.q.length,
            reply_due=self.reply_epoch == epoch,
            ms=dict(results=0.0, decision=0.0),
            queued=True,
        )

    def acknowledge(self, before, after):
        accepted = []
        for cid, _ in self.inbox:
            call = self.pending.pop(cid)
            accepted.append(
                dict(id=cid, name=call["name"], kv_before=before, kv_after=after)
            )
        self.inbox.clear()
        return accepted

    def finish(self, epoch, cancel, replies):
        self.interrupt(epoch)
        for item in replies:
            self.react(item, epoch, cancel)
        accepted = []
        if self.inbox:
            # Tool output can arrive after input.end. Close an event-only unit,
            # never synthesize an extra microphone packet or a fabricated answer.
            m = self.m
            before = self.q.length
            self.q.push(
                [
                    m["unit"],
                    *m.responses(self.inbox),
                    m["ai_spoken_slot"],
                    m["listen"],
                    m["/ai_spoken_slot"],
                    m["ai_non_spoken_slot"],
                    m["non_spoken_budget_reached"],
                    m["/ai_non_spoken_slot"],
                    m["/unit"],
                ]
            )
            self.engine.xp.synchronize()
            accepted = self.acknowledge(before, self.q.length)
        opened = self.synth is not None
        pcm = self.emit([], True) if opened and not cancel.is_set() else b""
        self.reset_voice()
        return dict(turn=self.turn, accepted=accepted, opened=opened), pcm

    def prefill(self, features, vision):
        m = self.m
        ids = [m["unit"]]
        axes = None
        spans = []
        if vision is not None:
            # A single encoded image is the legacy (tensor, h, w) tuple.
            images = vision if isinstance(vision, list) else [vision]
            ids.append(m["user_video_slot"])
            for pixels, h, w in images:
                ids.append(m["image"])
                anchor = len(ids)
                ids.extend([0] * len(pixels))
                ids.append(m["/image"])
                spans.append((anchor, pixels, h, w))
            ids.append(m["/user_video_slot"])
        ids.append(m["user_audio_slot"])
        sound = len(ids)
        ids.extend([0] * len(features))
        ids.append(m["/user_audio_slot"])
        before = self.q.length + len(ids)
        ids.extend(m.responses(self.inbox))
        after = self.q.length + len(ids)
        ids.append(m["ai_spoken_slot"])
        ids = self.pair.thinker.ids(ids)
        embeddings = self.pair.thinker.embed(ids)
        embeddings[sound : sound + len(features)].copy_(features)
        if spans:
            cursor, offset, pieces = self.q.canvas_pos, 0, []
            for i, (anchor, pixels, h, w) in enumerate(spans):
                embeddings[anchor : anchor + len(pixels)].copy_(pixels)
                end = anchor + len(pixels) + 1
                axis, cursor = canvas(
                    cursor,
                    anchor - 1 - offset,
                    (h, w),
                    len(ids) - end if i == len(spans) - 1 else 0,
                    self.engine.device,
                )
                pieces.append(axis)
                offset = end
            axes = (pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=1), cursor)
        result = self.q.push(ids, embeddings, canvas=axes)
        return result, self.acknowledge(before, after), len(ids)

    def structure(self, ids):
        """Reuse the warmed one-token decode graph for short fixed delimiters."""
        if not self.graph_controls:
            return self.q.push(ids)
        for token in ids:
            out = self.q.push([token])
        return out

    def spoken(self, out, cancel):
        """Revised pad protocol. Only generated speech tokens enter the talker."""
        m = self.m
        ongoing = self.turn_open
        if ongoing:
            first = m["speak"]
        elif self.functions:
            # The checkpoint's binary listen/speak decision uses P(speak) > 0.3.
            logits = out.logits
            odds = logits[m["speak"]].float() - logits[m["listen"]].float()
            first = m["speak"] if odds.sigmoid().item() > 0.3 else m["listen"]
        else:
            first = int(self.select(out.logits, ("listen", "speak")).item())
        if cancel.is_set() and not ongoing:
            first = m["listen"]
        ids = [first]
        tokens, hidden = [], []
        listen = first == m["listen"]
        ended = False
        if not listen:
            self.turn_open = True
            current = self.q.push(ids)
            for _ in range(23):
                legal = ("turn_eos",)
                if tokens:
                    legal += ("chunk_eos",)
                elif ongoing:
                    legal += ("tts_pad",)
                token = int(self.select(current.logits, legal, True).item())
                ids.append(token)
                if token == m["chunk_eos"]:
                    break
                current = self.q.push([token])
                tokens.append(token)
                hidden.append(current.hidden)
                if token == m["turn_eos"]:
                    ended = True
                    self.turn_open = False
                if ended or token == m["tts_pad"] or cancel.is_set():
                    ids.append(m["chunk_eos"])
                    break
            else:
                ids.append(m["chunk_eos"])
        nxt = self.structure([ids[-1], m["/ai_spoken_slot"], m["ai_non_spoken_slot"]])
        return ids, tokens, hidden, listen, ended, nxt

    def close_wrapper(self, cancel, actions):
        if self.wrapper == "tool_call" and not cancel.is_set():
            if self.overflow:
                actions.append(dict(error="aborted or oversized tool action"))
            else:
                try:
                    call = decode_call(self.tk.decode(self.payload), self.functions)
                    if self.next_call >= 64:
                        raise ValueError("tool budget exceeded")
                    self.next_call += 1
                    cid = f"call-{self.next_call}"
                    self.pending[cid] = call
                    actions.append(dict(id=cid, **call))
                except ValueError as exc:
                    actions.append(dict(error=str(exc)[:160]))
        self.wrapper = None
        self.payload.clear()
        self.overflow = False

    def silent_steps(self, out, cancel, actions, deadline, stats):
        m = self.m
        closing = []
        count = 0
        for i in range(16 if self.functions else 25):
            if cancel.is_set() or (i and monotonic() >= deadline):
                break
            if self.wrapper:
                closer = "/" + self.wrapper
                if self.wrapper == "tool_call" and not self.payload:
                    chosen = out.logits[: m.base].argmax()
                else:
                    chosen = self.select(out.logits, (closer,), True)
            else:
                # A completed span permits another wrapper before the delimiter.
                end = "non_spoken_eos" if i or self.owed else "no_action"
                choices = (end, "think")
                if self.functions:
                    choices += ("tool_call",)
                chosen = self.select(out.logits, choices)
            yield True
            token = int(chosen.item())
            count += 1
            if token in (m["no_action"], m["non_spoken_eos"]):
                closing = [token]
                self.owed = False
                break
            if self.wrapper:
                if token == m["/" + self.wrapper]:
                    self.close_wrapper(cancel, actions)
                elif len(self.payload) < MAX_CALL_TOKENS:
                    self.payload.append(token)
                else:
                    self.overflow = True
            else:
                self.wrapper = "tool_call" if token == m["tool_call"] else "think"
            out = self.q.push([token])
        if not closing:
            self.owed = self.wrapper is None
            closing = [m["non_spoken_budget_reached"]]
            stats["budget_exhausted"] = True
        self.structure([*closing, m["/ai_non_spoken_slot"], m["/unit"]])
        stats["non_spoken_count"] = count

    def audio_steps(self, tokens, hidden, ended, cancel, codes, wave):
        if not tokens or cancel.is_set():
            return
        start = self.synth is None
        if start:
            self.turn += 1
            self.synth = self.engine.vocoder.open(self.seed + self.turn)
        eos = self.pair.talker.vocab - 1
        cond = self.pair.condition(tokens, torch.stack(hidden), turn_end=ended)
        if self.a.length + len(cond) + 25 > self.pair.talker.capacity:
            raise BufferError("speech turn exceeds the codec context")
        out = self.a.push([eos] * len(cond), cond)
        for _ in range(25):
            if cancel.is_set():
                break
            choice = self.sample.speech_choice(out.logits, codes, eos, start or ended)
            yield True
            token = int(choice.item())
            if token == eos:
                break
            codes.append(token)
            wave.send(codes)
            out = self.a.push([token])

    def decode(self, out, tokens, hidden, ended, final, cancel, deadline):
        """Alternate unsynchronized launches, keeping both SRT contexts thread-local."""
        xp = self.engine.xp
        owner = xp.current_stream()
        aux = self.engine.codec_stream
        codes, actions = [], []
        stats = dict(non_spoken_count=0, budget_exhausted=False, interleaved_steps=0)
        wave = WaveWindow(self)
        pcm = b""
        wave_start = wave_end = None
        audio = self.audio_steps(tokens, hidden, ended, cancel, codes, wave)
        quiet = self.silent_steps(out, cancel, actions, deadline, stats)
        start = monotonic()
        if aux is None:
            for _ in audio:
                pass
            audio_done = monotonic()
            for _ in quiet:
                pass
            quiet_done = monotonic()
        else:
            aux.wait_stream(owner)
            audio_done = quiet_done = None
            # Each generator yields a device-side choice before reading its
            # scalar. Interleave the other graph on its own stream in that gap.
            try:
                while audio_done is None or quiet_done is None:
                    if audio_done is None:
                        # Get enough codes for a flow block while the Thinker
                        # has a long non-spoken chain. No change to token limits.
                        burst = self.engine.codec_burst if self.wrapper else 1
                        with xp.stream(aux):
                            for _ in range(burst):
                                if next(audio, False) is False:
                                    audio_done = monotonic()
                                    break
                    if quiet_done is None:
                        if next(quiet, False) is False:
                            quiet_done = monotonic()
                    if audio_done is None and quiet_done is None:
                        stats["interleaved_steps"] += 1
            finally:
                owner.wait_stream(aux)
                pcm, wave_start, wave_end = wave.join()
        xp.synchronize()
        stats.update(
            talker_window_ms=1000 * (audio_done - start),
            silent_window_ms=1000 * (quiet_done - start),
            overlap_enabled=aux is not None,
        )
        end_voice = (ended or final) and self.synth is not None
        t = monotonic()
        if self.synth is not None and not cancel.is_set():
            pcm += self.emit(codes[wave.consumed :], end_voice)
        elif cancel.is_set():
            pcm = b""
        duration = monotonic() - t
        overlap = 0.0
        if wave_start is not None:
            overlap = max(0.0, min(wave_end, max(audio_done, quiet_done)) - wave_start)
            duration += wave_end - wave_start
        stats.update(
            vocoder_ms=1000 * duration,
            early_codes=wave.consumed,
            vocoder_host_overlap_ms=1000 * overlap,
        )
        length = self.a.length
        if end_voice or cancel.is_set():
            self.reset_voice()
        return codes, actions, stats, end_voice, length, pcm

    def step(self, samples, epoch, cancel, heard, final=False, frame=None):
        begin = monotonic()
        interrupted = epoch != self.epoch
        self.interrupt(epoch)
        reply = self.reply_epoch == epoch and bool(self.inbox)
        self.reply_epoch = None
        if self.mode != "realtime" and (frame is not None) != (self.mode == "omni"):
            raise ValueError("unit modalities changed")
        features = self.engine.encoder.stream(self.audio, samples)
        if (
            features.shape != (10, self.pair.thinker.width)
            or not torch.isfinite(features).all().item()
        ):
            raise ValueError("bad streaming audio embeddings")
        sound = monotonic()
        vision = None
        frame_count = 0
        if frame is not None:
            images = frame.images if isinstance(frame, FrameStack) else (frame,)
            frame_count = frame.count if isinstance(frame, FrameStack) else 1
            with self.pair.thinker.scope():
                encoded = [self.engine.vision(image) for image in images]
            if any(not torch.isfinite(x[0]).all().item() for x in encoded):
                raise ValueError("bad video embeddings")
            vision = encoded if len(encoded) > 1 else encoded[0]
        video = monotonic()
        first, accepted, ninput = self.prefill(features, vision)
        self.engine.xp.synchronize()
        prefill = monotonic()
        for ack in accepted:
            ack["apply_offset_ms"] = 1000 * (prefill - begin)
        ids, tokens, hidden, listen, ended, out = self.spoken(first, cancel)
        spoken = monotonic()
        codes, actions, stats, end_voice, length, pcm = self.decode(
            out, tokens, hidden, ended, final, cancel, begin + 0.90
        )
        finish = monotonic()
        trace = dict(
            index=self.index,
            epoch=epoch,
            turn=self.turn,
            listen=listen,
            turn_end=ended,
            _worker_clock=begin,
            voice_end=end_voice,
            draining=0,
            heard=bool(heard),
            voiced_samples=heard,
            interrupted=interrupted,
            stale=cancel.is_set(),
            text=self.tk.decode(
                [t for t in tokens if t < self.m.base], skip_special_tokens=True
            ),
            thinker_ids=ids,
            conditions=len(tokens),
            codec=codes,
            audio_samples=len(pcm) // 2,
            input_mode=self.mode,
            visual_grid=list(vision[0][1:] if isinstance(vision, list) else vision[1:])
            if vision
            else None,
            visual_grids=[
                list(x[1:]) for x in (vision if isinstance(vision, list) else [vision])
            ]
            if vision
            else [],
            input_frames=frame_count,
            prefill_tokens=ninput,
            canvas_cursor=self.q.canvas_pos,
            kv=[self.q.length, length],
            whisper_frames=self.audio.frames,
            whisper_resets=self.audio.resets,
            accepted=accepted,
            actions=actions,
            decisions=[],
            reply_from_tool=reply,
            pipeline=stats,
            ms=dict(
                encoder=1000 * (sound - begin),
                vision=1000 * (video - sound),
                prefill=1000 * (prefill - video),
                thinker=1000 * (spoken - prefill),
                talker=stats["talker_window_ms"],
                vocoder=stats["vocoder_ms"],
                all=1000 * (finish - begin),
            ),
        )
        self.index += 1
        return trace, pcm
