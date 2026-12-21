# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


import numpy as np
import pytest
from sglang_fl.duplex.protocol import FRAME_IN, INPUT_RATE, SpeechDetector, periodicity


def collect(samples):
    detector = SpeechDetector()
    confirmations = []
    for start in range(0, len(samples), FRAME_IN):
        detector.update(samples[start : start + FRAME_IN], start)
        if detector.just_confirmed:
            confirmations.append((detector.onset, start))
    return confirmations


@pytest.mark.parametrize("frequency", [85, 115, 185, 250, 310])
def test_voice_confirmation_and_release(frequency):
    blank = np.zeros(FRAME_IN * 24)
    x = np.arange(FRAME_IN * 14) / INPUT_RATE
    signal = 0.08 * np.sin(2 * np.pi * frequency * x)
    assert periodicity(signal[:640]) > 0.93
    data = np.concatenate([blank, signal, blank, signal, blank])
    marks = collect(data)
    assert len(marks) == 2
    assert marks[0][0] == len(blank)
    assert marks[1][0] == 2 * len(blank) + len(signal)
    assert all(detected - start == 5 * FRAME_IN for start, detected in marks)


def test_short_unvoiced_noise_does_not_interrupt():
    rng = np.random.default_rng(81)
    noise = rng.normal(0, 0.04, 320 * 10)
    blank = np.zeros(FRAME_IN * 30)
    assert not collect(np.concatenate([blank, noise, blank]))
    assert not collect(np.full(FRAME_IN * 20, 0.1))
    assert periodicity(np.zeros(FRAME_IN * 2)) == 0


def test_sustained_unvoiced_signal_eventually_reaches_gate():
    noise = np.random.default_rng(104).normal(0, 0.05, FRAME_IN * 32)
    assert len(collect(noise)) == 1
