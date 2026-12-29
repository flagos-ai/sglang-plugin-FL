# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


"""Audio clocks and input-side voice activity detection."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

PATH = "/v1/realtime"
INPUT_RATE = 16000
OUTPUT_RATE = 24000
FRAME_MS = 20
FRAME_IN = INPUT_RATE * FRAME_MS // 1000
FRAME_OUT = OUTPUT_RATE * FRAME_MS // 1000
AUDIBLE_RMS = 0.005


def level(frame):
    return float(np.sqrt(np.mean(frame * frame)))


def periodicity(samples):
    """Pitch evidence on 40 ms of already received audio, at 16 kHz."""
    if len(samples) < 2 * FRAME_IN:
        return 0.0
    x = samples.astype(np.float64)
    x -= x.mean()
    energy = np.r_[0.0, np.cumsum(x * x)]
    if energy[-1] < 1e-8:
        return 0.0
    # Normalized autocorrelation across roughly 70 to 440 Hz.
    lag = np.arange(36, 230)
    left = energy[-1 - lag]
    right = energy[-1] - energy[lag]
    corr = np.correlate(x, x, "full")[len(x) - 1 + lag]
    return float(np.max(corr / np.sqrt(np.maximum(1e-12, left * right))))


@dataclass
class SpeechDetector:
    """Online onset detector. It never trims, gates or replaces model input."""

    ambient: deque = field(default_factory=lambda: deque(maxlen=150))
    peak: float = 0.0
    hot: int = 0
    cold: int = 0
    active: bool = False
    onset: int = 0
    previous: np.ndarray | None = None
    pitched: deque = field(default_factory=lambda: deque(maxlen=6))
    confirmed: bool = False
    just_confirmed: bool = False

    def update(self, samples, offset):
        power = level(samples)
        self.peak = max(power, self.peak * 0.997)
        self.ambient.append(power)
        estimate = (
            sorted(self.ambient)[len(self.ambient) // 10]
            if len(self.ambient) > 20
            else 0
        )
        threshold = max(0.005, min(0.18 * self.peak, 3.5 * estimate), 0.055 * self.peak)
        voiced = power >= threshold
        before = self.active
        self.just_confirmed = False
        if voiced and not self.confirmed and self.previous is not None:
            score = periodicity(np.concatenate((self.previous, samples)))
            self.pitched.append(score >= 0.70)
        self.previous = samples
        if voiced:
            if self.hot == 0:
                self.onset = offset
            self.hot += 1
            self.cold = 0
            if self.hot >= 6:
                self.active = True
                # A run of background noise can cross the energy threshold.
                # A stronger cue is needed to cut off audible speech. Never
                # remove any microphone samples from Whisper or delay its clock.
                if not self.confirmed and (sum(self.pitched) >= 2 or self.hot >= 25):
                    self.confirmed = self.just_confirmed = True
        else:
            self.hot = 0
            self.pitched.clear()
            self.cold += 1
            if self.cold >= 16:
                self.active = False
                self.confirmed = False
        if self.active != before:
            return dict(
                type="speech.start" if self.active else "speech.end",
                sample=self.onset
                if self.active
                else max(0, offset - (self.cold - 1) * FRAME_IN),
                detected_at=offset + len(samples),
                rms=power,
                threshold=threshold,
            )
        return None
