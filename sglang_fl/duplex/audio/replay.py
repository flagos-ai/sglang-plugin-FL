# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Fixed-shape graphs for the slotted model's causal vocoder.

Only dense network calls are captured. The diffusion schedule, chunk boundaries,
session cache ownership, waveform assembly and per-turn RNG stay in eager code.
"""

from __future__ import annotations

from collections import Counter
import torch

from .token2wav.dit import DiTState


class _Call:
    def __init__(self, device, fn, inputs):
        xp = torch.get_device_module(device)
        factory = getattr(xp, f"{device.type.upper()}Graph")
        self.inputs = tuple(x.contiguous().clone() for x in inputs)
        self.graph = factory()
        self.xp = xp
        self.event = xp.Event()
        self.used = False
        self.stream = xp.Stream()
        self.stream.wait_stream(xp.current_stream())
        with xp.stream(self.stream):
            for _ in range(2):
                fn(*self.inputs)
        self.stream.synchronize()
        with xp.graph(self.graph, stream=self.stream):
            self.outputs = fn(*self.inputs)

    def replay(self, inputs):
        stream = self.xp.current_stream()
        # One host at a time drives synthesis. The next invocation can move
        # from the sound worker to the main stream at the end of a turn.
        if self.used:
            stream.wait_event(self.event)
        for target, value in zip(self.inputs, inputs, strict=True):
            target.copy_(value)
        self.graph.replay()
        # Nothing owned by the graph is handed out to a live session.
        result = tuple(value.clone() for value in self.outputs)
        self.event.record(stream)
        self.used = True
        return result


class ChunkGraphs:
    """A bounded set of exact shapes. Never capture from a client append."""

    def __init__(self, device):
        self.device = device
        self.building = True
        self.calls = {}
        self.counts = Counter()

    def info(self):
        return dict(shapes=len(self.calls), calls=dict(self.counts))

    def _run(self, name, fn, *args):
        key = (name, tuple((x.shape, x.dtype) for x in args))
        if key not in self.calls:
            if not self.building:
                self.counts[name + "_eager"] += 1
                return None
            self.calls[key] = _Call(self.device, fn, args)
        self.counts[name + "_replay"] += 1
        return self.calls[key].replay(args)

    def dit(self, model, x, mu, t, speaker, condition, state, modulation):
        if (
            state.attention is None
            or state.attention_mask is not None
            or state.valid_frame_counts is not None
        ):
            return model.forward_chunk(x, mu, t, speaker, condition, state)

        def step(
            features, conditioning, time, voice, mel, conv, attention, layers, final
        ):
            derivative, updated = model.forward_chunk(
                features,
                conditioning,
                time,
                voice,
                mel,
                DiTState(convolution=conv, attention=attention),
                (layers, final),
            )
            # The step writes only the new keys and values to the left edge.
            return (
                derivative,
                updated.convolution,
                attention[..., : features.shape[-1], :],
            )

        out = self._run(
            "dit",
            step,
            x,
            mu,
            t,
            speaker,
            condition,
            state.convolution,
            state.attention,
            *modulation,
        )
        if out is None:
            return model.forward_chunk(x, mu, t, speaker, condition, state, modulation)
        derivative, convolution, update = out
        state.attention[..., : x.shape[-1], :].copy_(update)
        return derivative, DiTState(convolution=convolution, attention=state.attention)

    def hift(self, fn, x, spectrum):
        out = self._run("hift", fn, x, spectrum)
        return fn(x, spectrum) if out is None else out
