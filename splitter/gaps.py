"""Where does the music stop? Loudness dips and stretches of music.

Works on the frame loudness (`rms`) from `features`. Levels are measured in
dB relative to the take's own loud level (the 95th percentile of the frame
loudness), so nothing depends on how hot the recording is.

A real gap between songs is a dip that stays below the threshold for a couple
of seconds. If the level never drops, the band never stopped, and this module
reports no gap: it does not invent a cut inside continuous playing.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

from . import SplitterError
from .features import FRAME_RATE

DEFAULT_QUIET_DB = -16.0
DEFAULT_MIN_GAP = 2.0
DEFAULT_MIN_MUSIC = 1.0
_FLOOR = 1e-7


@dataclass(frozen=True)
class Span:
    """A stretch of music.

    Attributes:
        start: where it starts, in seconds.
        end: where it ends, in seconds.
        level_db: its mean level relative to the take's loud level.
    """

    start: float
    end: float
    level_db: float


@dataclass(frozen=True)
class Gap:
    """A quiet stretch between two stretches of music.

    Attributes:
        start: end of the music before it, in seconds.
        end: start of the music after it, in seconds.
        cut: the quietest moment inside the gap: the candidate cut point.
        depth_db: level at that moment relative to the take's loud level.
    """

    start: float
    end: float
    cut: float
    depth_db: float


def _moving_average(values: np.ndarray, width: int) -> np.ndarray:
    """Centred moving average that shrinks its window at the edges instead of padding with zeros."""
    if width <= 1:
        return values.astype(np.float64)
    kernel = np.ones(width)
    total = np.convolve(values, kernel, mode="same")
    count = np.convolve(np.ones(len(values)), kernel, mode="same")
    return total / count


def loudness_db(rms: np.ndarray, frame_rate: float = FRAME_RATE, smooth_s: float = 1.0) -> np.ndarray:
    """Return the level of every frame in dB relative to the take's loud level.

    Args:
        rms: frame loudness.
        frame_rate: frames per second of `rms`.
        smooth_s: length of the power average in seconds; 0 for no smoothing.

    A silent recording has no loud level; every frame is then reported at -140 dB.
    """
    rms = np.asarray(rms, dtype=np.float64)
    if rms.ndim != 1:
        raise ValueError("rms must be one-dimensional")
    if rms.size == 0:
        return np.zeros(0)
    reference = float(np.percentile(rms, 95))
    if reference <= _FLOOR:
        return np.full(len(rms), -140.0)
    width = max(1, int(round(smooth_s * frame_rate)))
    power = _moving_average(rms**2, width)
    return 10.0 * np.log10(np.maximum(power, _FLOOR**2) / reference**2)


def _runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    """Return (first, one past last) of every run of True in a boolean array."""
    edges = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return list(zip(np.where(edges == 1)[0].tolist(), np.where(edges == -1)[0].tolist()))


def music_spans(
    rms: np.ndarray,
    frame_rate: float = FRAME_RATE,
    quiet_db: float = DEFAULT_QUIET_DB,
    min_gap: float = DEFAULT_MIN_GAP,
    min_music: float = DEFAULT_MIN_MUSIC,
) -> List[Span]:
    """Split a take into stretches of music.

    A frame is quiet when its level, averaged over one second, is below
    `quiet_db`. Quiet runs shorter than `min_gap` are pauses inside a song and
    stay part of the music. Loud runs shorter than `min_music` (a cough, a
    stick click) are dropped. The edges of each stretch are then tightened to
    the first and last frame that is loud on its own.

    Args:
        rms: frame loudness from `features`.
        frame_rate: frames per second of `rms`.
        quiet_db: threshold relative to the take's loud level.
        min_gap: shortest quiet run, in seconds, that separates two stretches.
        min_music: shortest loud run, in seconds, that counts as music.
    """
    if min_gap < 0 or min_music < 0:
        raise SplitterError("min_gap and min_music must not be negative")
    smooth = loudness_db(rms, frame_rate)
    if smooth.size == 0:
        return []
    raw = loudness_db(rms, frame_rate, smooth_s=0.0)
    loud = smooth >= quiet_db
    for first, last in _runs(~loud):
        inside = first > 0 and last < len(loud)
        if inside and (last - first) / frame_rate < min_gap:
            loud[first:last] = True
    spans: List[Span] = []
    for first, last in _runs(loud):
        own = np.where(raw[first:last] >= quiet_db)[0]
        if own.size == 0:
            continue
        first, last = first + int(own[0]), first + int(own[-1]) + 1
        if (last - first) / frame_rate < min_music:
            continue
        spans.append(
            Span(
                start=first / frame_rate,
                end=last / frame_rate,
                level_db=float(raw[first:last].mean()),
            )
        )
    return spans


def quietest_point(
    rms: np.ndarray,
    start: float,
    end: float,
    frame_rate: float = FRAME_RATE,
) -> Tuple[float, float]:
    """Return (time in seconds, level in dB) of the quietest moment between `start` and `end`.

    If several frames are equally quiet (digital silence), the middle one is returned.

    Raises:
        SplitterError: the range is empty or lies outside the recording.
    """
    smooth = loudness_db(rms, frame_rate)
    first, last = int(np.floor(start * frame_rate)), int(np.ceil(end * frame_rate))
    first, last = max(first, 0), min(last, len(smooth))
    if end <= start or last <= first:
        raise SplitterError(
            f"range {start:g}:{end:g} is empty or outside the recording "
            f"({len(smooth) / frame_rate:.1f} s long)"
        )
    piece = smooth[first:last]
    lowest = np.where(piece <= piece.min() + 0.5)[0]
    index = int(lowest[len(lowest) // 2])
    return (first + index) / frame_rate, float(piece[index])


def gaps_between(
    spans: Sequence[Span], rms: np.ndarray, frame_rate: float = FRAME_RATE
) -> List[Gap]:
    """Return the gap between each pair of neighbouring stretches, with its candidate cut point."""
    found: List[Gap] = []
    for before, after in zip(spans, spans[1:]):
        cut, depth = quietest_point(rms, before.end, after.start, frame_rate)
        found.append(Gap(start=before.end, end=after.start, cut=cut, depth_db=depth))
    return found


def cut_times(
    spans: Sequence[Span],
    gaps: Sequence[Gap],
    duration: float,
    lead_in: float = 0.5,
    tail: float = 1.5,
) -> List[Tuple[float, float]]:
    """Propose (start, end) cut times around each stretch of music.

    Each cut starts `lead_in` seconds before the music and ends `tail` seconds
    after it, to leave room for the fades, but never crosses the candidate
    cut point of the neighbouring gap. Cuts therefore never overlap.

    Args:
        spans: stretches of music, in order.
        gaps: the gaps between them, from `gaps_between`.
        duration: length of the recording in seconds.
        lead_in: seconds kept before the music starts.
        tail: seconds kept after the music ends.
    """
    if len(gaps) != max(0, len(spans) - 1):
        raise ValueError("need exactly one gap between each pair of spans")
    cuts: List[Tuple[float, float]] = []
    for index, span in enumerate(spans):
        earliest = gaps[index - 1].cut if index > 0 else 0.0
        latest = gaps[index].cut if index < len(gaps) else duration
        start = max(earliest, span.start - lead_in)
        end = min(latest, span.end + tail)
        cuts.append((round(start, 2), round(end, 2)))
    return cuts
