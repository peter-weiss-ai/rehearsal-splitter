"""Tone matching: make one recording of a performance sound more like another.

A camera or phone at the back of a room records the same songs as a recorder
at the mixing desk, but boomier and duller. This module measures how the two
differ, proposes an EQ curve that closes part of the difference, and applies
a curve to a whole file:

* `band_levels` measures the level of a recording in third-octave bands,
  relative to its own level around 1 kHz, so loudness does not matter.
* `match_curve` turns two such measurements into a list of (frequency, gain)
  points. It is deliberately cautious: it closes only part of the gap, limits
  every cut and boost, never cuts the range that carries voices, and does
  half as much at the top, where a room recording is mostly hiss.
* `clean_file` applies a curve with a linear-phase filter, so every frequency
  is delayed by the same amount and that delay is removed: the output has
  the same length as the input and lines up with it sample for sample (it can
  go back under the same video). It then restores the level and holds peaks
  under a ceiling with a look-ahead limiter.

The curve is a small JSON file (`curve_document`, `load_curve`) so that a
person can read and change it before it is applied, and use it again on
another recording made with the same device in the same room.

Memory stays bounded however long the recording is: both the measuring and
the filtering read the file in blocks. A block is filtered together with
enough audio on both sides that the result is the same at any block length.
"""
from __future__ import annotations

import json
import math
import os
import wave
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

from . import SplitterError
from .atomic import atomic_open

PathLike = Union[str, "os.PathLike[str]"]
Point = Tuple[float, float]
"""One point of an EQ curve: (frequency in Hz, gain in dB)."""

BAND_CENTERS: Tuple[float, ...] = tuple(1000.0 * 2.0 ** (n / 3.0) for n in range(-15, 13))
"""Third-octave band centers from 31 Hz to 16 kHz."""

REFERENCE_HZ = (794.0, 1260.0)
"""Bands with a center in this range (800, 1000 and 1250 Hz) define a recording's 0 dB."""

SEGMENT_FRAMES = 16384
"""Frames per spectrum (about a third of a second at 48 kHz), half overlapped."""

STRENGTH = 0.65
"""Share of the measured difference a proposed curve removes: some of the room stays."""

MAX_CUT_DB = 9.0
MAX_BOOST_DB = 4.5
"""Largest cut and boost of a proposed curve. Boosts are kept smaller: they raise noise too."""

PRESENCE_HZ = (1000.0, 4000.0)
"""A proposed curve never cuts in this range, which carries the clarity of voices."""

AIR_HZ = 10000.0
"""From here up a proposed curve does half as much: the difference there is mostly hiss."""

MAX_POINTS = 200
MAX_GAIN_DB = 24.0
"""Limits of a curve file: number of points, and the largest cut or boost of one point."""

FILTER_SECONDS = 0.17
"""Length of the EQ filter. Long enough to shape the lowest bands (about 6 Hz resolution)."""

LOOKAHEAD_MS = 20.0
"""How far ahead of a peak the limiter starts turning down, and how long it takes to recover."""

CEILING_DB = -2.0
"""Default peak ceiling in dBFS."""

BLOCK_SECONDS = 30.0
"""Audio filtered at a time."""


@dataclass(frozen=True)
class CleanResult:
    """What `clean_file` did.

    Attributes:
        frames, sr, channels: the format of the file written (same as the input).
        gain_db: gain applied after the EQ.
        limited_share: share of samples the limiter turned down by more than 0.1 dB.
        max_reduction_db: the most the limiter turned any sample down.
        peak_db: highest peak written, in dBFS (None for a silent file).
    """

    frames: int
    sr: int
    channels: int
    gain_db: float
    limited_share: float
    max_reduction_db: float
    peak_db: Optional[float]


def _info(path: PathLike):
    """soundfile's description of an audio file, or a SplitterError that says what is wrong."""
    import soundfile

    from .export import CONVERT_HINT, audio_error_reason

    if not os.path.isfile(path):
        raise SplitterError(f"audio file not found: {path}")
    try:
        info = soundfile.info(os.fspath(path))
    except Exception as exc:  # libsndfile reports format problems as several types
        raise SplitterError(f"cannot read {path}: {audio_error_reason(exc)}; {CONVERT_HINT}") from exc
    if info.frames <= 0:
        raise SplitterError(f"audio file is empty: {path}")
    return info


def _read(handle, start: int, frames: int, path: PathLike):
    """`frames` frames from `start` as float64 (frames, channels); a short read is an error."""
    from .export import audio_error_reason

    try:
        handle.seek(start)
        block = handle.read(frames, dtype="float64", always_2d=True)
    except Exception as exc:
        raise SplitterError(
            f"cannot read {path}: {audio_error_reason(exc)}; the file may be damaged"
        ) from exc
    if len(block) != frames:
        raise SplitterError(f"{path} is shorter than its header says; the file may be damaged")
    return block


def band_levels(
    path: PathLike, start: float = 0.0, end: Optional[float] = None
) -> List[Point]:
    """Third-octave levels of a recording, in dB relative to its own level around 1 kHz.

    The channels are averaged to mono and the power spectrum is averaged over
    half-overlapping segments, read one at a time. Bands that reach past half
    the sample rate are left out.

    Args:
        path: any file libsndfile reads.
        start, end: the part to measure, in seconds; `end` None means the end of the file.

    Returns:
        (band center in Hz, level in dB) from low to high.

    Raises:
        SplitterError: the file cannot be read, the part is shorter than one
            segment, or it is silent around 1 kHz.
    """
    import numpy as np
    import soundfile

    info = _info(path)
    sr = int(info.samplerate)
    first = int(round(start * sr))
    last = int(info.frames) if end is None else min(int(round(end * sr)), int(info.frames))
    if last - first < SEGMENT_FRAMES:
        raise SplitterError(
            f"{path}: the part to measure is {max(last - first, 0) / sr:.2f} s long; "
            f"it needs at least {SEGMENT_FRAMES / sr:.2f} s"
        )
    window = np.hanning(SEGMENT_FRAMES)
    power = np.zeros(SEGMENT_FRAMES // 2 + 1)
    with soundfile.SoundFile(os.fspath(path)) as handle:
        for at in range(first, last - SEGMENT_FRAMES + 1, SEGMENT_FRAMES // 2):
            mono = _read(handle, at, SEGMENT_FRAMES, path).mean(axis=1)
            power += np.abs(np.fft.rfft(mono * window)) ** 2
    hz = np.fft.rfftfreq(SEGMENT_FRAMES, 1.0 / sr)
    edge = 2.0 ** (1.0 / 6.0)
    centers = [c for c in BAND_CENTERS if c * edge <= sr / 2.0]
    sums = [float(power[(hz >= c / edge) & (hz < c * edge)].sum()) for c in centers]
    middle = [s for c, s in zip(centers, sums) if REFERENCE_HZ[0] <= c <= REFERENCE_HZ[1]]
    if not middle or min(middle) <= 0.0:
        raise SplitterError(f"{path}: nothing to measure around 1 kHz (is this part silent?)")
    zero = sum(10.0 * math.log10(s) for s in middle) / len(middle)
    floor = zero - 120.0
    return [(c, (10.0 * math.log10(s) if s > 0.0 else floor) - zero) for c, s in zip(centers, sums)]


def match_curve(
    own: Sequence[Point],
    target: Sequence[Point],
    strength: float = STRENGTH,
    max_cut_db: float = MAX_CUT_DB,
    max_boost_db: float = MAX_BOOST_DB,
) -> List[Point]:
    """Propose an EQ curve that moves a recording's tone toward a target's.

    For every band both measurements have, the difference (own minus target)
    is smoothed over its two neighbors, so that one odd band does not carve a
    notch, and `strength` times it is taken away. Then the cautions apply, in
    this order: half the gain from `AIR_HZ` up, no cut inside `PRESENCE_HZ`,
    and the limits.

    Args:
        own: `band_levels` of the recording to change.
        target: `band_levels` of the recording it should sound like.
        strength: 0 changes nothing, 1 removes the whole smoothed difference.
        max_cut_db, max_boost_db: limits of the gain, both given as positive numbers.

    Returns:
        (band center in Hz, gain in dB) from low to high.

    Raises:
        SplitterError: an argument is out of range, or fewer than three bands are shared.
    """
    if not 0.0 <= strength <= 1.0:
        raise SplitterError(f"strength must be from 0 to 1, got {strength:g}")
    for name, limit in (("largest cut", max_cut_db), ("largest boost", max_boost_db)):
        if not 0.0 <= limit <= MAX_GAIN_DB:
            raise SplitterError(f"the {name} must be from 0 to {MAX_GAIN_DB:g} dB, got {limit:g}")
    wanted = dict(target)
    shared = [(hz, level - wanted[hz]) for hz, level in own if hz in wanted]
    if len(shared) < 3:
        raise SplitterError("the two measurements share fewer than three bands")
    excess = [difference for _, difference in shared]
    smooth = (
        [excess[0]]
        + [0.25 * excess[i - 1] + 0.5 * excess[i] + 0.25 * excess[i + 1] for i in range(1, len(excess) - 1)]
        + [excess[-1]]
    )
    curve = []
    for (hz, _), difference in zip(shared, smooth):
        gain = -strength * difference
        if hz >= AIR_HZ:
            gain *= 0.5
        if PRESENCE_HZ[0] <= hz <= PRESENCE_HZ[1]:
            gain = max(gain, 0.0)
        curve.append((hz, min(max(gain, -max_cut_db), max_boost_db) + 0.0))
    return curve


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def parse_curve(data: Any, name: str = "curve file") -> List[Point]:
    """Check a curve document and return its points.

    Raises:
        SplitterError: with the place and the rule that was broken.
    """
    if not isinstance(data, dict):
        raise SplitterError(f"{name}: expected an object with a 'points' list")
    unknown = sorted(set(data) - {"note", "points"})
    if unknown:
        raise SplitterError(f"{name}: unknown key {unknown[0]!r} (allowed: note, points)")
    points = data.get("points")
    if not isinstance(points, list) or not 2 <= len(points) <= MAX_POINTS:
        raise SplitterError(f"{name}: 'points' must be a list of 2 to {MAX_POINTS} points")
    curve: List[Point] = []
    for number, point in enumerate(points, start=1):
        where = f"{name}: point {number}"
        if not isinstance(point, dict) or set(point) != {"hz", "db"}:
            raise SplitterError(f"{where} must be an object with exactly 'hz' and 'db'")
        hz, db = point["hz"], point["db"]
        if not _is_number(hz) or not 1.0 <= hz <= 100000.0:
            raise SplitterError(f"{where}: 'hz' must be a number from 1 to 100000")
        if not _is_number(db) or abs(db) > MAX_GAIN_DB:
            raise SplitterError(f"{where}: 'db' must be a number from -{MAX_GAIN_DB:g} to {MAX_GAIN_DB:g}")
        if curve and hz <= curve[-1][0]:
            raise SplitterError(f"{where}: 'hz' must be higher than the point before it")
        curve.append((float(hz), float(db)))
    return curve


def load_curve(path: PathLike) -> List[Point]:
    """Read and check a curve file.

    Raises:
        SplitterError: the file is missing, is not JSON, or breaks a rule of `parse_curve`.
    """
    if not os.path.isfile(path):
        raise SplitterError(f"curve file not found: {path}")
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (ValueError, RecursionError) as exc:
        raise SplitterError(f"{path}: not valid JSON ({exc})") from None
    return parse_curve(data, os.fspath(path))


def curve_document(points: Sequence[Point], note: str = "") -> Dict[str, Any]:
    """A curve as a JSON document, frequencies to 0.1 Hz and gains to 0.01 dB."""
    document: Dict[str, Any] = {}
    if note:
        document["note"] = note
    document["points"] = [{"hz": round(hz, 1), "db": round(db, 2) + 0.0} for hz, db in points]
    return document


def design_filter(points: Sequence[Point], sr: int) -> "np.ndarray":
    """A linear-phase FIR filter with the gains of `points`.

    Between points the gain in dB follows a straight line over log
    frequency; below the first and above the last point it stays level. The
    filter has an odd number of taps and is symmetric, so it delays every
    frequency by exactly (taps - 1) / 2 samples.
    """
    import numpy as np
    from scipy.signal import firwin2

    taps = 2 * int(FILTER_SECONDS * sr / 2.0) + 1
    grid = np.concatenate(([0.0], np.geomspace(10.0, sr / 2.0, 1024)))
    gains = np.interp(
        np.log10(np.maximum(grid, 1.0)),
        np.log10([hz for hz, _ in points]),
        [db for _, db in points],
    )
    return firwin2(taps, grid, 10.0 ** (gains / 20.0), fs=sr, window="hann")


def _filtered_blocks(
    path: PathLike, info, taps: "np.ndarray", margin: int, block: int
) -> Iterator[Tuple[int, "np.ndarray"]]:
    """Yield (start, audio) for each block: the EQ'd frames from start - margin to end + margin.

    Frames outside the file are zeros, before and after the filter.
    """
    import numpy as np
    import soundfile
    from scipy.signal import fftconvolve

    total = int(info.frames)
    half = (len(taps) - 1) // 2
    with soundfile.SoundFile(os.fspath(path)) as handle:
        for start in range(0, total, block):
            end = min(start + block, total)
            low, high = start - margin - half, end + margin + half
            inside_low, inside_high = max(low, 0), min(high, total)
            audio = _read(handle, inside_low, inside_high - inside_low, path)
            audio = np.pad(audio, ((inside_low - low, high - inside_high), (0, 0)))
            out = np.stack(
                [fftconvolve(audio[:, ch], taps, mode="valid") for ch in range(audio.shape[1])], axis=1
            )
            out[: max(0, -(start - margin))] = 0.0
            past_end = end + margin - total
            if past_end > 0:
                out[len(out) - past_end :] = 0.0
            yield start, out


def _reduction_db(audio: "np.ndarray", ceiling: float, lookahead: int) -> "np.ndarray":
    """Per frame, how many dB to turn down so that no channel passes `ceiling`.

    What each frame needs on its own is held for `lookahead` frames before
    and after it, then averaged over a window no wider than the hold. Every
    value in that window is at least what the frame needs, so the smooth
    curve never asks for less.
    """
    import numpy as np
    from scipy.ndimage import maximum_filter1d, uniform_filter1d

    peak = np.abs(audio).max(axis=1)
    need = 20.0 * np.log10(np.maximum(peak / ceiling, 1.0))
    held = maximum_filter1d(need, size=2 * lookahead + 1, mode="constant")
    smooth = uniform_filter1d(held, size=2 * (lookahead // 2) + 1, mode="constant")
    return np.maximum(smooth, need)  # rounding only


def clean_file(
    source: PathLike,
    target: PathLike,
    points: Sequence[Point],
    gain_db: Optional[float] = None,
    ceiling_db: float = CEILING_DB,
    block_seconds: float = BLOCK_SECONDS,
) -> CleanResult:
    """Apply an EQ curve to an audio file and write a 16-bit WAV of the same length and timing.

    After the EQ the audio gets `gain_db`, or, when that is None, the gain
    that gives the result the same overall RMS level the input had (found in
    a first pass over the file). A look-ahead limiter then turns down only
    the moments that would pass the ceiling. The target is written through a
    temporary file and a rename, so it is never left half-written.

    Args:
        source: any file libsndfile reads.
        target: the WAV file to write; must differ from `source`.
        points: the curve, as from `load_curve` or `match_curve`.
        gain_db: gain after the EQ; None matches the input's level.
        ceiling_db: highest peak allowed, in dBFS (0 or lower).
        block_seconds: audio filtered at a time.

    Raises:
        SplitterError: a path, the curve or the ceiling is unusable, or the source is damaged.
    """
    import numpy as np
    import soundfile

    from .export import pcm16_bytes

    info = _info(source)
    if os.path.isdir(target):
        raise SplitterError(f"{target} is a folder; give the name of the WAV file to write")
    if os.path.exists(target) and os.path.samefile(source, target):
        raise SplitterError("the output must be a different file from the input")
    if not -60.0 <= ceiling_db <= 0.0:
        raise SplitterError(f"the ceiling must be from -60 to 0 dBFS, got {ceiling_db:g}")
    if gain_db is not None and not abs(gain_db) <= 60.0:
        raise SplitterError(f"the gain must be from -60 to 60 dB, got {gain_db:g}")
    points = parse_curve({"points": [{"hz": hz, "db": db} for hz, db in points]}, "curve")
    sr, total = int(info.samplerate), int(info.frames)
    taps = design_filter(points, sr)
    block = max(int(block_seconds * sr), 1)
    lookahead = max(int(LOOKAHEAD_MS * sr / 1000.0), 1)
    margin = 2 * lookahead
    ceiling = 10.0 ** (ceiling_db / 20.0)

    if gain_db is None:
        before = after = 0.0
        with soundfile.SoundFile(os.fspath(source)) as handle:
            for start in range(0, total, block):
                before += float(np.sum(_read(handle, start, min(block, total - start), source) ** 2))
        for _, audio in _filtered_blocks(source, info, taps, 0, block):
            after += float(np.sum(audio**2))
        gain_db = 10.0 * math.log10(before / after) if before > 0.0 and after > 0.0 else 0.0
        gain_db = min(max(gain_db, -60.0), 60.0)
    gain = 10.0 ** (gain_db / 20.0)

    limited = 0
    most = peak = 0.0
    with atomic_open(target, "wb") as handle:
        with wave.open(handle, "wb") as out:
            out.setnchannels(int(info.channels))
            out.setsampwidth(2)
            out.setframerate(sr)
            for start, audio in _filtered_blocks(source, info, taps, margin, block):
                audio *= gain
                reduction = _reduction_db(audio, ceiling, lookahead)
                count = min(block, total - start)
                used = reduction[margin : margin + count]
                core = audio[margin : margin + count] * (10.0 ** (-used / 20.0))[:, None]
                np.clip(core, -ceiling, ceiling, out=core)  # rounding only
                limited += int(np.count_nonzero(used > 0.1))
                most = max(most, float(used.max()))
                peak = max(peak, float(np.abs(core).max()))
                out.writeframes(pcm16_bytes(core))
    return CleanResult(
        frames=total,
        sr=sr,
        channels=int(info.channels),
        gain_db=float(gain_db),
        limited_share=limited / total,
        max_reduction_db=most,
        peak_db=20.0 * math.log10(peak) if peak > 0.0 else None,
    )
