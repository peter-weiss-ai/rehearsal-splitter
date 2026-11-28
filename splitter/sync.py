"""Line up two recordings of the same performance: offset and clock drift.

Typical use: one device captured good audio, and another captured video
with its own, worse, microphone. To put the good audio under the video you
need two numbers:

* the offset: where the second recording starts on the first one's clock;
* the rate: how fast the second device's clock runs against the first. Two
  devices that both claim 48 kHz differ by tens of parts per million (ppm),
  which adds up to several milliseconds per minute.

The method, in two stages:

1. Coarse. Both recordings are reduced to an onset envelope (how sharply the
   sound changes, 200 values per second, on a log scale so that quiet and
   loud passages both count). The second recording is cut into windows
   (30 seconds by default) and each window is found on the first recording
   by normalised cross-correlation. A window is *weak* when its best
   correlation is low, or when another position more than two seconds away
   scores almost as well (silence, a repeated groove). Weak windows are not
   used.
2. Fine. Around each coarse position, the window is matched again on a
   linear-power onset curve with 1 ms resolution. A log scale is robust but
   lets a noisy microphone shift its onsets by several milliseconds (a high
   noise floor hides the first part of every attack); on a linear scale a
   steady noise floor only adds a constant, which the correlation ignores.

A straight line, first time = offset + rate * second time, is then fitted to
the window centres: a robust line first (median of pairwise slopes), then
least squares on the windows close to it. Windows far from the robust line
are reported as outliers and not used. The result says how many windows
agreed and how far they scatter around the line, so a person can judge
whether to trust it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from . import SplitterError

SYNC_SR = 8000
"""Sample rate, in Hz, at which both recordings are analysed."""

ENVELOPE_HOP = 40
"""Samples between coarse envelope frames (200 frames per second)."""

ENVELOPE_RATE = SYNC_SR / ENVELOPE_HOP
"""Coarse envelope frames per second."""

FINE_HOP = 8
"""Samples between fine onset frames (1000 frames per second)."""

FINE_RATE = SYNC_SR / FINE_HOP
"""Fine onset frames per second."""

DEFAULT_WINDOW = 30.0
DEFAULT_MIN_SCORE = 0.25
DEFAULT_MIN_MARGIN = 0.08

_FAR_SECONDS = 2.0
"""A competing peak at least this far from the best one makes a window ambiguous."""

_FINE_SEARCH_S = 0.05
"""The fine stage looks this far (50 ms) either side of the coarse position."""

_FINE_MIN_SCORE = 0.5
"""Below this correlation the fine result is ignored and the coarse one kept."""

_OUTLIER_FLOOR_S = 0.020
"""Residuals below this (20 ms) never count as outliers."""

_MIN_WINDOW_SECONDS = 5.0


class SyncError(SplitterError):
    """The two recordings could not be lined up."""


@dataclass(frozen=True)
class WindowMatch:
    """Where one window of the second recording was found on the first.

    Attributes:
        time: centre of the window on the second recording, in seconds.
        position: the matching moment on the first recording, in seconds.
        score: coarse normalised cross-correlation (1 is a perfect match).
        margin: how far the score is ahead of the best position more than 2 s away.
        refined: True when the fine stage confirmed and sharpened the position.
        status: 'used', 'weak' (score or margin too low) or 'outlier' (off the fitted line).
    """

    time: float
    position: float
    score: float
    margin: float
    refined: bool
    status: str


@dataclass(frozen=True)
class SyncResult:
    """The fitted relation between the two clocks.

    first time = offset + rate * second time, both in seconds.

    Attributes:
        offset: where the second recording starts on the first one's clock.
        rate: seconds of the first recording per second of the second.
        drift_ppm: (rate - 1) in parts per million; positive means the first
            device's clock runs fast compared with the second's.
        windows: every window, with its status.
        rms_error_ms: root-mean-square distance of the used windows from the line.
        max_error_ms: largest distance of a used window from the line.
        confidence: 'high', 'medium' or 'low'; see `confidence_label`.
    """

    offset: float
    rate: float
    drift_ppm: float
    windows: Tuple[WindowMatch, ...]
    rms_error_ms: float
    max_error_ms: float
    confidence: str

    @property
    def used(self) -> int:
        """Number of windows the fit is based on."""
        return sum(1 for window in self.windows if window.status == "used")

    def to_first(self, second_time: float) -> float:
        """Convert a time on the second recording to the first recording's clock."""
        return self.offset + self.rate * second_time


def to_sync_rate(y: np.ndarray, sr: int) -> np.ndarray:
    """Return mono audio resampled to `SYNC_SR` as float64.

    Raises:
        SyncError: the audio is not mono, the rate is not positive, or the
            recording is shorter than one second.
    """
    from scipy.signal import resample_poly

    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 1:
        raise SyncError("sync needs mono audio")
    if int(sr) != sr or sr <= 0:
        raise SyncError(f"sample rate must be a positive whole number, got {sr}")
    if len(y) < sr:
        raise SyncError(f"recording is too short to sync: {len(y) / sr:.2f} s")
    sr = int(sr)
    if sr == SYNC_SR:
        return y
    divisor = int(np.gcd(sr, SYNC_SR))
    return resample_poly(y, SYNC_SR // divisor, sr // divisor)


def onset_envelope(y: np.ndarray) -> np.ndarray:
    """Coarse, log-scale onset envelope of audio at `SYNC_SR`, standardised.

    One value per `ENVELOPE_HOP` samples.
    """
    import librosa

    envelope = librosa.onset.onset_strength(
        y=np.asarray(y, dtype=np.float32), sr=SYNC_SR, hop_length=ENVELOPE_HOP, n_fft=512
    ).astype(np.float64)
    spread = envelope.std()
    return (envelope - envelope.mean()) / (spread if spread > 1e-12 else 1.0)


def power_flux(y: np.ndarray, n_fft: int = 256) -> np.ndarray:
    """Fine, linear-power onset curve of audio at `SYNC_SR`: one value per `FINE_HOP` samples.

    Each value is the summed increase in spectral power since the previous
    frame. A constant noise floor adds the same amount everywhere, so it
    cannot move the peaks.
    """
    import librosa

    spectrum = np.abs(
        librosa.stft(np.asarray(y, dtype=np.float32), n_fft=n_fft, hop_length=FINE_HOP, center=True)
    ) ** 2
    rise = np.maximum(0.0, np.diff(spectrum.astype(np.float64), axis=1)).sum(axis=0)
    return np.concatenate(([0.0], rise))


def best_offset(
    window: np.ndarray, target: np.ndarray, frame_rate: float = ENVELOPE_RATE
) -> Tuple[float, float, float]:
    """Find `window` inside `target` by normalised cross-correlation.

    The correlation at every position is the Pearson correlation between the
    window and the stretch of target under it, so loud and quiet stretches
    compete fairly.

    Args:
        window: the curve to look for.
        target: the curve to search in, at least as long as `window`.
        frame_rate: values per second of both curves.

    Returns:
        (start in seconds, score, margin): where the window starts in the
        target, with sub-frame precision from a parabola through the peak;
        its correlation; and its lead over the best position more than two
        seconds away (the score itself when the target is too short to have one).

    Raises:
        SyncError: the window is longer than the target or has no variation.
    """
    from scipy.signal import fftconvolve

    window = np.asarray(window, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    size = len(window)
    if size < 2 or size > len(target):
        raise SyncError("the window must be shorter than the recording it is searched in")
    spread = window.std()
    if spread < 1e-12:
        raise SyncError("the window has no variation (digital silence?)")
    window = (window - window.mean()) / spread
    ones = np.ones(size)
    products = fftconvolve(target, window[::-1], mode="valid")
    sums = fftconvolve(target, ones, mode="valid")
    squares = fftconvolve(target**2, ones, mode="valid")
    local_std = np.sqrt(np.maximum(squares / size - (sums / size) ** 2, 0.0))
    usable = local_std > 1e-9 * max(1.0, float(np.abs(target).max()))
    scores = np.where(usable, products / (size * np.where(usable, local_std, 1.0)), -1.0)
    best = int(np.argmax(scores))
    fraction = 0.0
    if 0 < best < len(scores) - 1:
        left, middle, right = scores[best - 1], scores[best], scores[best + 1]
        curvature = left - 2.0 * middle + right
        if curvature < 0:
            fraction = float(np.clip(0.5 * (left - right) / curvature, -0.5, 0.5))
    far = int(_FAR_SECONDS * frame_rate)
    others = np.concatenate((scores[: max(0, best - far)], scores[best + far :]))
    score = float(scores[best])
    runner_up = float(others.max()) if others.size else 0.0
    return (best + fraction) / frame_rate, score, score - runner_up


def _refine(
    first: np.ndarray, second: np.ndarray, start: float, length: float, coarse: float
) -> Optional[float]:
    """Sharpen a coarse match with the linear-power onset curve.

    Args:
        first: first recording at `SYNC_SR`.
        second: second recording at `SYNC_SR`.
        start: window start on the second recording, in seconds.
        length: window length in seconds.
        coarse: coarse start of the match on the first recording, in seconds.

    Returns:
        The refined start on the first recording, or None when the fine
        match is poor or the search range runs off the recording.
    """
    a = int(round(start * SYNC_SR))
    n = int(round(length * SYNC_SR))
    search = int(round(_FINE_SEARCH_S * SYNC_SR))
    b = int(round(coarse * SYNC_SR)) - search
    if b < 0 or b + n + 2 * search > len(first) or a + n > len(second):
        return None
    piece = power_flux(second[a : a + n])
    stretch = power_flux(first[b : b + n + 2 * search])
    if piece.std() < 1e-12:
        return None
    lag, score, _ = best_offset(piece, stretch, FINE_RATE)
    if score < _FINE_MIN_SCORE:
        return None
    return b / SYNC_SR + lag


def _theil_sen(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Robust line fit: median of pairwise slopes, then median intercept."""
    slopes = [
        (y[j] - y[i]) / (x[j] - x[i])
        for i in range(len(x))
        for j in range(i + 1, len(x))
        if x[j] != x[i]
    ]
    slope = float(np.median(slopes)) if slopes else 1.0
    return slope, float(np.median(y - slope * x))


def confidence_label(used: int, rms_error_ms: float, median_score: float) -> str:
    """Summarise a fit in one word.

    'high': at least four windows, scattering by at most 5 ms rms, with a
    median correlation of at least 0.5. 'medium': at least two windows within
    20 ms rms. 'low': anything else, including a single window, which gives
    an offset but no drift.
    """
    if used >= 4 and rms_error_ms <= 5.0 and median_score >= 0.5:
        return "high"
    if used >= 2 and rms_error_ms <= 20.0:
        return "medium"
    return "low"


def fit(
    matches: List[Tuple[float, float, float, float, bool]],
    min_score: float = DEFAULT_MIN_SCORE,
    min_margin: float = DEFAULT_MIN_MARGIN,
) -> SyncResult:
    """Fit offset and rate to window matches.

    Args:
        matches: (centre on second, matching moment on first, score, margin,
            refined) for every window.
        min_score: lowest correlation a window needs to be used.
        min_margin: smallest lead over a distant competing position.

    Raises:
        SyncError: no window is strong enough.
    """
    strong = [i for i, m in enumerate(matches) if m[2] >= min_score and m[3] >= min_margin]
    if not strong:
        best = max((m[2] for m in matches), default=0.0)
        raise SyncError(
            f"no window matched well enough (best correlation {best:.2f}, need {min_score:g} "
            f"with a margin of {min_margin:g}); are these recordings of the same performance?"
        )
    x = np.array([matches[i][0] for i in strong])
    y = np.array([matches[i][1] for i in strong])
    if len(strong) == 1:
        slope, intercept = 1.0, float(y[0] - x[0])
        inlier = np.array([True])
    else:
        slope, intercept = _theil_sen(x, y)
        residual = y - (intercept + slope * x)
        spread = 1.4826 * float(np.median(np.abs(residual - np.median(residual))))
        inlier = np.abs(residual) <= max(_OUTLIER_FLOOR_S, 5.0 * spread)
        if inlier.sum() >= 2 and np.ptp(x[inlier]) > 0:
            slope, intercept = (float(v) for v in np.polyfit(x[inlier], y[inlier], 1))
        else:
            # Too few agreeing windows for a slope: keep the clocks equal and
            # take the offset from the windows that agree with the median.
            slope, intercept = 1.0, float(np.median(y - x))
            inlier = np.abs(y - x - intercept) <= _OUTLIER_FLOOR_S
            if not inlier.any():
                inlier = np.abs(y - x - intercept) <= np.abs(y - x - intercept).min()
    errors = (y - (intercept + slope * x))[inlier]
    rms_ms = float(np.sqrt(np.mean(errors**2)) * 1000.0)
    max_ms = float(np.abs(errors).max() * 1000.0)
    status = ["weak"] * len(matches)
    for k, index in enumerate(strong):
        status[index] = "used" if inlier[k] else "outlier"
    windows = tuple(
        WindowMatch(
            time=float(m[0]),
            position=float(m[1]),
            score=float(m[2]),
            margin=float(m[3]),
            refined=bool(m[4]),
            status=status[i],
        )
        for i, m in enumerate(matches)
    )
    used_scores = [matches[index][2] for k, index in enumerate(strong) if inlier[k]]
    return SyncResult(
        offset=float(intercept),
        rate=float(slope),
        drift_ppm=(float(slope) - 1.0) * 1e6,
        windows=windows,
        rms_error_ms=rms_ms,
        max_error_ms=max_ms,
        confidence=confidence_label(int(inlier.sum()), rms_ms, float(np.median(used_scores))),
    )


def estimate(
    first: np.ndarray,
    first_sr: int,
    second: np.ndarray,
    second_sr: int,
    window: float = DEFAULT_WINDOW,
    min_score: float = DEFAULT_MIN_SCORE,
    min_margin: float = DEFAULT_MIN_MARGIN,
) -> SyncResult:
    """Estimate offset and drift of `second` against `first` (mono arrays).

    Args:
        first: the reference recording (the one whose clock is kept).
        first_sr: its sample rate.
        second: the recording to place on the first one's clock.
        second_sr: its sample rate.
        window: window length in seconds; longer windows are more reliable
            and give fewer points for the drift fit.
        min_score: lowest correlation a window needs to be used.
        min_margin: smallest lead over a distant competing position.

    Raises:
        SyncError: the recordings are too short or do not match.
    """
    if window < _MIN_WINDOW_SECONDS:
        raise SyncError(f"window must be at least {_MIN_WINDOW_SECONDS:g} seconds")
    first8 = to_sync_rate(first, first_sr)
    second8 = to_sync_rate(second, second_sr)
    target = onset_envelope(first8)
    source = onset_envelope(second8)
    size = int(round(window * ENVELOPE_RATE))
    if len(source) < size:
        size = len(source)
        if size < _MIN_WINDOW_SECONDS * ENVELOPE_RATE:
            raise SyncError("second recording is shorter than 5 seconds")
    if size > len(target):
        raise SyncError(
            f"first recording ({len(target) / ENVELOPE_RATE:.1f} s) is shorter than one "
            f"window ({size / ENVELOPE_RATE:.1f} s); use a shorter window or swap the files"
        )
    length = size / ENVELOPE_RATE
    matches: List[Tuple[float, float, float, float, bool]] = []
    for frame in range(0, len(source) - size + 1, size):
        start = frame / ENVELOPE_RATE
        piece = source[frame : frame + size]
        if piece.std() < 1e-12:
            matches.append((start + length / 2, 0.0, 0.0, 0.0, False))
            continue
        position, score, margin = best_offset(piece, target)
        refined = None
        if score >= min_score and margin >= min_margin:
            refined = _refine(first8, second8, start, length, position)
        if refined is not None:
            position = refined
        matches.append((start + length / 2, position + length / 2, score, margin, refined is not None))
    return fit(matches, min_score=min_score, min_margin=min_margin)


def estimate_files(
    first_path: str,
    second_path: str,
    window: float = DEFAULT_WINDOW,
    min_score: float = DEFAULT_MIN_SCORE,
    min_margin: float = DEFAULT_MIN_MARGIN,
) -> SyncResult:
    """Load two audio files as mono at `SYNC_SR` and run `estimate` on them."""
    from .features import load_mono

    first = load_mono(first_path, sr=SYNC_SR)
    second = load_mono(second_path, sr=SYNC_SR)
    return estimate(first, SYNC_SR, second, SYNC_SR, window, min_score, min_margin)


def _number(value: float, spec: str) -> str:
    """Format a number without a minus sign on zero: -0.00004 with '.4f' gives '0.0000'."""
    digits = int(spec.rstrip("f").split(".")[-1])
    return format(round(value, digits) + 0.0, spec)


def describe(result: SyncResult, first_name: str = "first", second_name: str = "second") -> List[str]:
    """Return a short human-readable report of a sync result, one line per item."""
    from .features import format_time

    lines = [
        f"{first_name} time = {_number(result.offset, '.4f')} s + {result.rate:.8f} x {second_name} time",
        f"offset {_number(result.offset * 1000, '.1f')} ms, drift {_number(result.drift_ppm, '+.1f')} ppm "
        f"({_number(result.drift_ppm * 60 / 1000, '+.2f')} ms per minute)",
        f"windows used {result.used} of {len(result.windows)}, scatter "
        f"{result.rms_error_ms:.2f} ms rms, worst {result.max_error_ms:.2f} ms, "
        f"confidence {result.confidence}",
    ]
    for window in result.windows:
        if window.status != "used":
            lines.append(
                f"  window around {format_time(window.time)}: {window.status} "
                f"(score {window.score:.2f}, margin {window.margin:.2f})"
            )
    return lines
