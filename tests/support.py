"""Shared helpers for the tests: which optional packages exist, and small synthetic signals.

Tests that need the audio packages use `needs_audio`; without them they are
skipped with a reason instead of failing. Everything here uses fixed seeds.
"""
from __future__ import annotations

import os
import unittest

from splitter.__main__ import missing_audio_packages

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")

MISSING = missing_audio_packages()
SKIP_REASON = (
    "needs " + ", ".join(MISSING) + " (python3 -m pip install -r requirements.txt)" if MISSING else ""
)


def needs_audio(test_item):
    """Skip a test case or test when any audio package (numpy, scipy, librosa, ...) is missing."""
    return unittest.skipIf(bool(MISSING), SKIP_REASON)(test_item)


def tone(seconds: float, sr: int, frequency: float = 220.0, peak: float = 0.8, phase: float = 0.0):
    """A tone with three harmonics, scaled to `peak`."""
    import numpy as np

    t = np.arange(int(seconds * sr)) / sr
    wave = (
        np.sin(2 * np.pi * frequency * t + phase)
        + 0.5 * np.sin(2 * np.pi * 2 * frequency * t + 0.3)
        + 0.25 * np.sin(2 * np.pi * 3 * frequency * t + 1.0)
    )
    return peak * wave / np.abs(wave).max()


def percussive(seconds: float, sr: int, seed: int = 3, rate: float = 4.0):
    """Random drum-like hits: decaying noise bursts at random times, over faint noise."""
    import numpy as np

    rng = np.random.RandomState(seed)
    count = int(seconds * sr)
    out = 0.01 * rng.standard_normal(count)
    length = int(0.05 * sr)
    decay = np.exp(-np.arange(length) / (0.0075 * sr))
    when = 0.0
    while True:
        when += rng.exponential(1.0 / rate)
        start = int(when * sr)
        if start + length >= count:
            break
        out[start : start + length] += rng.uniform(0.2, 1.0) * rng.standard_normal(length) * decay
    return out


def snr_db(clean, test) -> float:
    """Signal-to-error ratio of `test` against `clean`, in dB."""
    import numpy as np

    error = float(np.sum((np.asarray(test, dtype=np.float64) - clean) ** 2))
    return float("inf") if error == 0 else 10 * np.log10(float(np.sum(np.square(clean))) / error)
