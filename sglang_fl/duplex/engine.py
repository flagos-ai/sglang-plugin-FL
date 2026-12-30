# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


"""Fixed streaming pipeline. One owner thread drives both SRT decoders."""

from __future__ import annotations

from contextlib import ExitStack
from time import monotonic, perf_counter
import logging

import numpy as np
import torch

from .audio import AudioState, Perception, read_reference
from .checkpoint import Checkpoint
from .control import propose
from .protocol import INPUT_RATE
from .sampling import Marks, Sampler
from .tokenizer import load_tokenizer
from .tools import Interceptor, RequestWindow, response_tokens

logger = logging.getLogger(__name__)
MAX_DRAIN = 3
PREFIX = "Streaming Omni Conversation."


def instructions(functions):
    if not functions:
        return PREFIX
    return (
        PREFIX
        + "\n"
        + (
            "You are a voice assistant. Listen to the user's actual words and corrections. "
            "Use the matching functions instead of inventing results. "
            "For each function emit an unspoken <tool_call> followed by a JSON object "
            'with keys "name" and "arguments", then </tool_call>. '
            "Wait for <tool_response> before continuing a dependent task. "
            "Never speak JSON. Summarize the real results briefly in English.\n"
            + "Available functions (? means optional):\n"
            + "\n".join(f.compact() for f in functions.values())
        )
    )


class Engine:
    def __init__(self, opts, facts):
        from .runners import Pair
        from .audio.synthesis import Synthesizer

        self.stack = ExitStack()
        self.facts = facts
        self.opts = opts
        self.sessions = {}
        self.device = torch.device(facts["device"])
        self.codec_burst = getattr(opts, "codec_burst", None) or (
            4 if self.device.type == "musa" else 1
        )
        self.xp = torch.get_device_module(self.device)
        self.xp.set_device(0)
        try:
            self.stack.enter_context(torch.inference_mode())
            self.checkpoint = Checkpoint(opts.model_path)
            if self.checkpoint.slotted and self.device.type != "cuda":
                raise ValueError("MiniCPM-o 5.5 full-duplex currently requires CUDA")
            self.tk = load_tokenizer(opts.model_path)
            self.marks = Marks(self.tk)
            self.pair = self.stack.enter_context(
                Pair(self.checkpoint, opts, self.device)
            )
            ref = read_reference(self.checkpoint, self.device)
            self.encoder = Perception(self.checkpoint, self.device, torch.bfloat16)
            self.reference = self.encoder.reference(ref)
            self.vision = None
            self.codec_stream = None
            self.wave_stream = None
            self.wave_pool = None
            if self.checkpoint.slotted:
                from .slot_tools import Slots
                from .vision import FrameEncoder

                self.slots = Slots(self.tk)
                with self.pair.thinker.scope():
                    self.vision = FrameEncoder(self.checkpoint, self.device)
                if getattr(opts, "duplex_overlap", True):
                    from concurrent.futures import ThreadPoolExecutor

                    self.codec_stream = self.xp.Stream()
                    self.wave_stream = self.xp.Stream()
                    self.wave_pool = self.stack.enter_context(
                        ThreadPoolExecutor(1, thread_name_prefix="fl-token2wav")
                    )
            self.dit_projections = getattr(opts, "dit_projections", None) or (
                "fused" if self.checkpoint.slotted else "native"
            )
            if self.dit_projections != "native" and not self.checkpoint.slotted:
                raise ValueError("DiT projection tuning requires MiniCPM-o 5")
            self.vocoder = Synthesizer(self.checkpoint, self.device, ref)
            if self.dit_projections != "native":
                for block in self.vocoder.flow.decoder.estimator.blocks:
                    block.prepare_projections(self.dit_projections)
            if (
                self.checkpoint.slotted
                and opts.graph
                and getattr(opts, "synthesis_graph", True)
            ):
                self.vocoder.capture_chunks()
            self.base_pool = self.pool()
            self.warmup()
        except BaseException:
            self.close()
            raise

    def warmup(self):
        # Exercise both decoders and streaming audio before the first media clock.
        q = self.pair
        with q.session() as (s, v):
            prefix = self.tk.encode(PREFIX, add_special_tokens=False)
            s.push(prefix)
            out = s.push([self.marks.speak])
            cond = q.condition([self.marks.speak], out.hidden[None])
            v.push([q.talker.vocab - 1] * len(cond), cond)
            v.push([4218])
            if q.talker.media_runner is not None:
                self.warm_speech_prefills(v, cond)
        features = self.encoder.stream(AudioState(), np.zeros(16000, dtype=np.float32))
        if self.vision is not None:
            from .slots import SlotDialog

            # Exercise both multimodal extension shapes, with the real position
            # layout and an isolated recurrent state, before accepting clients.
            with self.pair.thinker.scope():
                image = self.vision(np.zeros((360, 640, 3), dtype=np.uint8))
            dialog = SlotDialog(self, {}, "omni")
            try:
                media = q.thinker.media_runner
                if media is not None:
                    media.warm(dialog.q, lambda: dialog.prefill(features, image)[0])
                dialog.prefill(features, image)
                if media is not None:
                    media.warm(dialog.q, lambda: dialog.prefill(features, None)[0])
                dialog.prefill(features, None)
                self.xp.synchronize()
            finally:
                dialog.close()
        codes = self.vocoder.prompt_codes[0, :50].tolist()
        state = self.vocoder.open()
        list(self.vocoder.push(state, codes[:25]))
        list(self.vocoder.push(state, codes[25:], final=True))
        self.xp.synchronize()
        if self.pool() != self.base_pool:
            raise RuntimeError("KV leak during warmup")

    def warm_speech_prefills(self, stream, cond):
        # Bounded capture cost. Longer sentences and rare shapes remain eager.
        runner = self.pair.talker.media_runner
        for n in range(2, 10):
            x = torch.cat((cond[:1].expand(n - 1, -1), cond[-1:]))
            ids = [self.pair.talker.vocab - 1] * n
            runner.warm(stream, lambda ids=ids, x=x: stream.push(ids, x))
        stream.rewind()
        runner.warm(
            stream, lambda: stream.push([self.pair.talker.vocab - 1] * len(cond), cond)
        )

    def pool(self):
        return [self.pair.thinker.available(), self.pair.talker.available()]

    def status(self):
        return dict(
            runtime=self.facts,
            input_isolation=self.pair.input_isolation,
            checkpoint_version=self.checkpoint.config["version"],
            vision_weights=self.vision.counts if self.vision is not None else None,
            codec_stream=self.codec_stream is not None,
            wave_stream=self.wave_stream is not None,
            policy=dict(
                seed=self.opts.seed,
                greedy=self.checkpoint.slotted or self.opts.greedy,
                max_sessions=self.opts.max_sessions,
                attention=self.opts.attention_backend,
                graph=self.opts.graph,
                followup_min_odds=None
                if self.checkpoint.slotted
                else getattr(self.opts, "followup_min_odds", 19.0),
                tool_idle_units=0
                if self.checkpoint.slotted
                else getattr(self.opts, "tool_idle_units", 3),
            ),
            thinker=self.pair.thinker.info(),
            talker=self.pair.talker.info(),
            encoder_device=str(self.reference.device),
            encoder_weights=self.encoder.weight_counts,
            dit_projections=self.dit_projections,
            codec_burst=self.codec_burst,
            playout_reserve_ms=getattr(self.opts, "playout_reserve_ms", 40),
            synthesis_devices=self.vocoder.devices,
            synthesis_weights=self.vocoder.weights,
            synthesis_graphs=self.vocoder.graph_info(),
            memory_allocated=self.xp.memory_allocated(),
            peak_allocated=self.xp.max_memory_allocated(),
            active=len(self.sessions),
            pool=self.pool(),
        )

    def start(self, key, functions, mode="audio"):
        if len(self.sessions) >= self.opts.max_sessions or key in self.sessions:
            raise BufferError("session limit")
        if self.checkpoint.slotted:
            from .slots import SlotDialog

            session = SlotDialog(self, functions, mode)
            self.sessions[key] = session
            return dict(
                prefix=session.q.length,
                seed=self.opts.seed,
                input_mode=mode,
                checkpoint_version=self.checkpoint.config["version"],
                slot_protocol=True,
                tool_idle_units=0,
                followup_min_odds=None,
            )
        if mode != "audio":
            raise ValueError("the selected checkpoint supports audio sessions only")
        session = Dialog(self, functions)
        self.sessions[key] = session
        return dict(
            prefix=session.q.length,
            seed=self.opts.seed,
            tool_idle_units=session.window.idle_limit,
            followup_min_odds=getattr(self.opts, "followup_min_odds", 19.0),
        )

    def step(self, key, *args):
        return self.sessions[key].step(*args)

    def react(self, key, *args):
        return self.sessions[key].react(*args)

    def discard(self, key, cid):
        # A cancellation may overtake a just-finished unit on the device queue.
        # It is too late to send that unit's actions to the external client.
        self.sessions[key].pending.pop(cid)

    def finish(self, key, epoch, cancel, replies):
        return self.sessions[key].finish(epoch, cancel, replies)

    def stop(self, key):
        session = self.sessions.pop(key, None)
        if session:
            session.close()
        if not self.sessions and self.pool() != self.base_pool:
            raise RuntimeError("KV reservation leaked")
        return self.status()

    def close(self):
        for key in tuple(self.sessions):
            self.stop(key)
        self.stack.close()


class Dialog:
    def __init__(self, engine, functions):
        self.engine = engine
        self.pair = engine.pair
        self.tk = engine.tk
        self.m = engine.marks
        self.seed = engine.opts.seed
        self.sample = Sampler(engine.device, self.m, self.seed, engine.opts.greedy)
        self.functions = functions
        self.actions = Interceptor(self.tk, functions)
        self.next_call = 0
        self.reply_epoch = None
        self.pending = {}
        self.completed = []
        self.decisions = []
        self.window = RequestWindow(getattr(engine.opts, "tool_idle_units", 3))
        self.actions_in_turn = 0
        self.audio = AudioState()
        self.index = self.turn = self.drain = self.epoch = 0
        self.synth = None
        self.kv = ExitStack()
        try:
            self.q, self.a = self.kv.enter_context(self.pair.session())
            prefix = self.encode(
                "<|im_start|>system\n" + instructions(functions) + "\n<|audio_start|>"
            )
            suffix = self.encode("<|audio_end|><|im_end|>")
            self.features(prefix, engine.reference, suffix)
            self.engine.xp.synchronize()
        except BaseException:
            self.close()
            raise

    def close(self):
        self.kv.close()
        self.synth = None
        self.audio = None

    def encode(self, text):
        return self.tk.encode(text, add_special_tokens=False)

    def features(self, prefix, features, suffix=()):
        ids = [*prefix, *([0] * len(features)), *suffix]
        inputs = self.pair.thinker.embed(ids)
        inputs[len(prefix) : len(prefix) + len(features)].copy_(features)
        return self.q.push(ids, inputs)

    def reset_voice(self):
        self.a.rewind()
        self.synth = None
        self.drain = 0

    def interrupt(self, epoch):
        if epoch == self.epoch:
            return
        self.reset_voice()
        self.actions.reset()
        if not self.sample.ended:
            self.q.push(
                [
                    self.m.begin,
                    self.m.speak,
                    self.m.turn_eos,
                    self.m.chunk_eos,
                    self.m.end,
                ]
            )
            self.sample.ended = True
        self.epoch = epoch

    def accept_results(self, replies):
        accepted = []
        for call_id, result in replies:
            if call_id not in self.pending:
                raise ValueError("unknown or duplicate call ID")
            original = self.pending.pop(call_id)
            name = original["name"]
            if isinstance(result, dict) and result.get("status") == "success":
                self.completed.append(original)
            tokens = self.encode(response_tokens(call_id, name, result))
            length = self.q.length
            self.q.push(tokens)
            accepted.append(
                dict(id=call_id, name=name, kv_before=length, kv_after=self.q.length)
            )
        return accepted

    def duplicate(self, event):
        function = self.functions[event["name"]]
        candidates = [*self.completed, *self.pending.values()]
        return any(
            old["name"] == function.name
            and function.same_invocation(old["arguments"], event["arguments"])
            for old in candidates
        )

    def action(self, event):
        if "error" in event:
            return event
        if self.duplicate(event):
            return dict(
                error="duplicate tool action", reason="duplicate", name=event["name"]
            )
        self.window.consume()
        self.actions_in_turn += 1
        self.next_call += 1
        call_id = f"call-{self.next_call}"
        self.pending[call_id] = event
        return dict(id=call_id, **event)

    def think(self, features, cancel, forced, reply=False):
        m = self.m
        state = self.sample
        new_turn = state.ended
        out = self.features([m.begin], features)
        codes = []
        tokens = []
        hidden = []
        events = []
        listen = ended = False
        for i in range(20):
            if i == 19:
                token = m.chunk_eos
            elif i == 0 and reply and not cancel.is_set():
                token = m.speak
                state.ended = False
            elif forced or self.index < 3 or (i == 0 and cancel.is_set()):
                token = m.listen
            else:
                token = state.think(out.logits)
            trigger = None
            if (
                i == 0
                and new_turn
                and self.functions
                and not (reply or forced or cancel.is_set() or self.index < 3)
            ):
                trigger = self.window.trigger(
                    token == m.speak, token == m.listen and state.ended
                )
            if trigger is not None:
                # Most calls happen when the model starts speaking. If it keeps
                # listening after an utterance, allow one explicit action check
                # in that same live KV. The model can always choose no tool.
                before = self.q.length
                self.q.push([m.listen, m.end])
                self.completed.clear()
                self.actions_in_turn = 0
                event = propose(self, False, cancel, trigger)
                self.window.consume()
                if event is not None:
                    events.append(event)
                    if "error" not in event:
                        state.ended = True
                        return [m.listen], [], [], events, True, False
                self.q.rewind(before)
            codes.append(token)
            if token in m.terminators:
                listen = token == m.listen
                self.q.push([token, m.end])
                break
            out = self.q.push([token])
            ended = token == m.turn_eos
            if token not in (m.speak, m.turn_eos, m.tts_bos, m.tts_eos):
                intercepted, action = self.actions.feed(token)
                if action is not None:
                    events.append(self.action(action))
                if intercepted:
                    continue
            if i != 0 and self.actions.buffer is None:
                tokens.append(token)
                hidden.append(out.hidden)
        return codes, tokens, hidden, events, listen, ended

    def speak(self, tokens, hidden, end, cancel):
        start = self.synth is None
        if start:
            self.turn += 1
            self.synth = self.engine.vocoder.open(self.seed + self.turn)
        eos = self.pair.talker.vocab - 1
        condition = self.pair.condition(tokens, torch.stack(hidden) if tokens else None)
        if self.a.length + len(condition) + 25 > self.pair.talker.capacity:
            raise BufferError("speech turn exceeds the codec context")
        out = self.a.push([eos] * len(condition), condition)
        codes = []
        for _ in range(25):
            if cancel.is_set():
                break
            token = self.sample.speech(out.logits, codes, eos, start or end)
            if token == eos:
                break
            codes.append(token)
            out = self.a.push([token])
        return codes

    def emit(self, codes, final):
        outputs = []
        for audio in self.engine.vocoder.push(self.synth, codes, final=final):
            if audio.device != self.engine.device:
                raise RuntimeError("unexpected output device")
            wave = audio.float().cpu().numpy()
            if wave.ndim != 1 or not np.isfinite(wave).all():
                raise RuntimeError("invalid speech waveform")
            outputs.append((wave.clip(-1, 1) * 32767).round().astype("<i2").tobytes())
        return b"".join(outputs)

    def finish(self, epoch, cancel, replies):
        """Drain the remaining lookahead without inventing an extra input unit."""
        self.interrupt(epoch)
        acks = self.accept_results(replies)
        pcm = b""
        opened = self.synth is not None
        if opened and not cancel.is_set():
            pcm = self.emit([], True)
        self.reset_voice()
        self.engine.xp.synchronize()
        return dict(turn=self.turn, accepted=acks, opened=opened), pcm

    def react(self, reply, epoch, cancel):
        """Commit a real tool result on the owning thread between native units."""
        clock = monotonic()
        self.decisions = []
        received = self.accept_results([reply])
        self.engine.xp.synchronize()
        applied = monotonic()
        received[0]["apply_offset_ms"] = 1000 * (applied - clock)
        actions = []
        if not self.pending and epoch == self.epoch and not cancel.is_set():
            if self.actions_in_turn < 8:
                followup = propose(self, True, cancel)
            else:
                followup = dict(error="tool turn reached the action budget")
            if followup:
                actions.append(followup)
            if not self.pending and not cancel.is_set():
                self.reply_epoch = epoch
            self.window.consume()
        self.engine.xp.synchronize()
        return dict(
            epoch=epoch,
            _worker_clock=clock,
            accepted=received,
            actions=actions,
            decisions=self.decisions,
            kv=self.q.length,
            reply_due=self.reply_epoch == epoch,
            ms=dict(
                results=1000 * (applied - clock),
                decision=1000 * (monotonic() - applied),
            ),
        )

    def step(self, samples, epoch, cancel, heard, final=False):
        clock = monotonic()
        begin = perf_counter()
        interrupted = epoch != self.epoch
        self.interrupt(epoch)
        self.decisions = []
        if interrupted:
            self.window.consume()
        self.window.observe(heard / INPUT_RATE)
        reply = self.reply_epoch == epoch and not self.pending
        self.reply_epoch = None
        tm0 = perf_counter()
        features = self.engine.encoder.stream(self.audio, samples)
        self.engine.xp.synchronize()
        if not bool(torch.isfinite(features).all().item()):
            raise FloatingPointError(
                f"non-finite streaming Whisper output at unit {self.index}"
            )
        tm1 = perf_counter()
        ids, tokens, hidden, events, listen, ended = self.think(
            features, cancel, interrupted or bool(self.pending), reply
        )
        self.engine.xp.synchronize()
        tm2 = perf_counter()
        text = self.tk.decode(tokens, skip_special_tokens=True)
        content = bool(tokens) and (not listen or ended)
        if events or self.actions.buffer is not None:
            # A control-only unit must not emit synthetic boundary sounds.
            if not text.strip():
                content = False
        draining = bool(self.drain)
        if draining and (heard or content):
            self.reset_voice()
            draining = False
        should_speak = content or draining or (ended and self.synth is not None)
        final_voice = False
        encoded = []
        pcm = b""
        tm3 = tm2
        if should_speak and not cancel.is_set():
            encoded = self.speak(
                tokens if content else [],
                hidden if content else [],
                ended or draining or final,
                cancel,
            )
            self.engine.xp.synchronize()
            tm3 = perf_counter()
            if draining:
                self.drain -= 1
            if ended and not draining and len(encoded) >= 25:
                self.drain = MAX_DRAIN
            final_voice = final or (
                (ended or draining) and (not self.drain or len(encoded) < 25)
            )
            if not cancel.is_set():
                pcm = self.emit(encoded, final_voice)
        elif final and self.synth is not None and not cancel.is_set():
            pcm = self.emit([], True)
            final_voice = True
        a_size = self.a.length
        if final_voice or cancel.is_set():
            self.reset_voice()
        stop = perf_counter()
        trace = dict(
            index=self.index,
            epoch=epoch,
            turn=self.turn,
            listen=listen,
            turn_end=ended,
            _worker_clock=clock,
            voice_end=final_voice,
            draining=self.drain,
            heard=bool(heard),
            voiced_samples=heard,
            interrupted=interrupted,
            stale=cancel.is_set(),
            text=text,
            thinker_ids=ids,
            conditions=len(tokens),
            codec=encoded,
            audio_samples=len(pcm) // 2,
            kv=[self.q.length, a_size],
            whisper_frames=self.audio.frames,
            whisper_resets=self.audio.resets,
            accepted=[],
            actions=events,
            decisions=self.decisions,
            reply_from_tool=reply,
            ms=dict(
                encoder=1000 * (tm1 - tm0),
                thinker=1000 * (tm2 - tm1),
                talker=1000 * (tm3 - tm2),
                vocoder=1000 * (stop - tm3),
                all=1000 * (stop - begin),
            ),
        )
        self.index += 1
        return trace, pcm
