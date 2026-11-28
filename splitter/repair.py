"""Repair for overloaded recordings: rebuild clipped peaks, remove clicks.

Both repairs are deliberately conservative. They touch only samples that are
almost certainly damaged and leave every other sample as it was:

* `declip` looks for runs of samples stuck at full scale and redraws each one
  with a cubic spline through the good samples on either side.
* `declick` looks for a sample or a few samples that jump far off their
  neighbours and come straight back. A jump that stays (the edge of a drum
  hit) is not a click and is left alone.

Audio is float, nominally in -1..1, either mono with shape (samples,) or
multi-channel with shape (samples, channels). Any sample rate works; the
time-based settings are given in milliseconds. Inputs are never modified.

Memory stays bounded however long the recording is: the audio is processed
in blocks of `BLOCK_SECONDS`, each read with `PAD_SECONDS` of extra audio on
both sides so that a repair near the edge of a block sees the same
neighbourhood it would see in one pass. Only damage that starts inside a
block is counted for that block. `repair_file` streams a file through the
same blocks, so a whole set never has to fit in memory.
"""
from __future__ import annotations

import os
import wave
from collections import deque
from dataclasses import dataclass
from typing import Deque, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.interpolate import CubicSpline

from . import SplitterError
from .atomic import atomic_open

PathLike = Union[str, "os.PathLike[str]"]

CLIP_LEVEL = 32700 / 32768
"""Samples at or above this magnitude count as clipped (just under 16-bit full scale)."""

BLOCK_SECONDS = 10.0
"""Audio repaired per block."""

PAD_SECONDS = 0.5
"""Extra audio read on each side of a block, far more than any repair looks at."""

_CONTEXT = 8
"""Good samples used on each side of a damaged run to fit the spline."""

_HEADROOM = 10.0 ** (-1.0 / 20.0)
"""Peak that `repair_file` scales to when rebuilt peaks would not fit (-1 dBFS)."""


@dataclass(frozen=True)
class RepairResult:
    """Outcome of `repair`.

    Attributes:
        audio: the repaired audio, same shape as the input: float32, or the
            input array itself when repaired in place. Rebuilt peaks may
            exceed full scale; see `peak`.
        clipped_runs: number of clipped runs that were rebuilt.
        clicks: number of clicks that were removed.
        peak: largest magnitude in `audio`. Above 1.0 the audio needs to be
            scaled down before it is written to a fixed-point file.
    """

    audio: np.ndarray
    clipped_runs: int
    clicks: int
    peak: float


@dataclass(frozen=True)
class FileRepairResult:
    """Outcome of `repair_file`.

    Attributes:
        frames: length of the recording in samples per channel.
        sr: its sample rate.
        channels: its number of channels.
        clipped_runs: number of clipped runs that were rebuilt.
        clicks: number of clicks that were removed.
        peak: largest magnitude after repair, before any scaling.
        scale_db: gain applied so that rebuilt peaks fit the 16-bit file:
            0 when the repaired audio already fits, otherwise negative.
    """

    frames: int
    sr: int
    channels: int
    clipped_runs: int
    clicks: int
    peak: float
    scale_db: float


@dataclass(frozen=True)
class _Settings:
    """Sample counts derived from the time-based settings at one sample rate."""

    clip_level: float
    max_run: int
    sensitivity: float
    floor: float
    width: int
    widen: int
    max_click: int
    block: int
    pad: int


def _settings(
    sr: int,
    clip_level: float = CLIP_LEVEL,
    max_run_ms: float = 9.0,
    sensitivity: float = 10.0,
    floor: float = 0.25,
    max_click_ms: float = 0.55,
    block_seconds: float = BLOCK_SECONDS,
) -> _Settings:
    if not sr > 0:
        raise ValueError("sr must be positive")
    if not block_seconds > 0:
        raise ValueError("block_seconds must be positive")
    max_run = max(2, int(round(max_run_ms * sr / 1000.0)))
    width = max(16, int(round(0.005 * sr)))
    widen = max(1, int(round(2 * sr / 44100.0)))
    max_click = max(3, int(round(max_click_ms * sr / 1000.0))) + 2 * widen
    # Every decision about a sample depends on samples at most this far away.
    reach = max_run + max_click + width + 2 * widen + _CONTEXT + 4
    pad = max(int(round(PAD_SECONDS * sr)), 4 * reach)
    block = max(1, int(round(block_seconds * sr)))
    return _Settings(
        clip_level=clip_level,
        max_run=max_run,
        sensitivity=sensitivity,
        floor=floor,
        width=width,
        widen=widen,
        max_click=max_click,
        block=block,
        pad=pad,
    )


def _runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    """Return (first, one past last) of every run of True."""
    edges = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return list(zip(np.where(edges == 1)[0].tolist(), np.where(edges == -1)[0].tolist()))


def _spline_fill(x: np.ndarray, first: int, last: int) -> Optional[np.ndarray]:
    """Values for x[first:last] from a cubic spline through the samples around it.

    Returns None when there are fewer than two good samples on either side.
    """
    left = np.arange(max(0, first - _CONTEXT), first)
    right = np.arange(last, min(len(x), last + _CONTEXT))
    if len(left) < 2 or len(right) < 2:
        return None
    knots = np.concatenate((left, right))
    return CubicSpline(knots, x[knots])(np.arange(first, last))


def _side_roughness(jump: np.ndarray, width: int, gap: int) -> np.ndarray:
    """For each sample, the mean |jump| on its rougher side.

    The two sides are the `width` samples before and after it, excluding
    the `gap` samples next to it so that a click does not raise its own
    threshold. Taking the rougher side means the first sample of a snare or
    cymbal hit is judged against the noise that follows it, not against the
    quiet before it. Near the ends of the array the windows shrink.
    """
    size = len(jump)
    total = np.concatenate(([0.0], np.cumsum(np.abs(jump))))
    index = np.arange(size)

    def mean(first: np.ndarray, last: np.ndarray) -> np.ndarray:
        first = np.clip(first, 0, size)
        last = np.clip(last, 0, size)
        count = last - first
        return np.where(count > 0, (total[last] - total[first]) / np.maximum(count, 1), 0.0)

    before = mean(index - gap - width, index - gap)
    after = mean(index + gap + 1, index + gap + 1 + width)
    return np.maximum(before, after)


def _declip_mono(x: np.ndarray, s: _Settings, own: Tuple[int, int]) -> int:
    """Rebuild the clipped runs of a float64 channel in place.

    Returns the number of rebuilt runs that start inside `own` (first, last).
    """
    fixed = 0
    for first, last in _runs(np.abs(x) >= s.clip_level):
        if last - first < 2 or last - first > s.max_run:
            continue
        values = _spline_fill(x, first, last)
        if values is None:
            continue
        sign = np.sign(x[first:last])
        x[first:last] = sign * np.clip(np.abs(values), s.clip_level, 2.0)
        if own[0] <= first < own[1]:
            fixed += 1
    return fixed


def _declick_mono(x: np.ndarray, s: _Settings, own: Tuple[int, int]) -> int:
    """Remove the clicks of a float64 channel in place.

    Returns the number of removed clicks that start inside `own` (first, last).
    """
    if len(x) < 3:
        return 0
    jump = np.zeros_like(x)
    jump[1:-1] = x[1:-1] - (x[:-2] + x[2:]) / 2.0
    roughness = _side_roughness(jump, s.width, s.widen + 1)
    suspicious = (np.abs(jump) > np.maximum(s.sensitivity * roughness, s.floor)) & (
        np.abs(x) < s.clip_level
    )
    if not suspicious.any():
        return 0
    widened = np.convolve(suspicious, np.ones(2 * s.widen + 1), mode="same") > 0
    fixed = 0
    for first, last in _runs(widened):
        if last - first > s.max_click or first < 1 or last >= len(x):
            continue
        before, after = x[first - 1], x[last]
        ramp = np.linspace(before, after, last - first + 2)[1:-1]
        sticks_out = float(np.abs(x[first:last] - ramp).max())
        if abs(after - before) > sticks_out:
            continue  # the level changed and stayed changed: an edge, not a click
        values = _spline_fill(x, first, last)
        if values is None:
            continue
        x[first:last] = values
        if own[0] <= first < own[1]:
            fixed += 1
    return fixed


def _check_audio(x: np.ndarray) -> np.ndarray:
    """Validate audio without copying it."""
    array = np.asarray(x)
    if array.dtype.kind != "f":
        raise TypeError(
            f"audio must be float samples in -1..1, got dtype {array.dtype}; "
            "convert integer PCM first"
        )
    if array.ndim not in (1, 2):
        raise ValueError(f"audio must have shape (samples,) or (samples, channels), got {array.shape}")
    return array


def _plan(frames: int, s: _Settings) -> Iterator[Tuple[int, int, int, int]]:
    """Yield (block start, block end, region start, region end) covering `frames` samples."""
    for lo in range(0, frames, s.block):
        hi = min(frames, lo + s.block)
        yield lo, hi, max(0, lo - s.pad), min(frames, hi + s.pad)


def _repair_region(
    region: np.ndarray, s: _Settings, own: Tuple[int, int], stages: Sequence[str]
) -> Tuple[np.ndarray, int, int]:
    """Run the stages on a float64 (samples, channels) region in place.

    Returns (region, clipped runs, clicks), counting damage that starts inside `own`.
    """
    runs = clicks = 0
    for channel in range(region.shape[1]):
        data = np.ascontiguousarray(region[:, channel])
        if "declip" in stages:
            runs += _declip_mono(data, s, own)
        if "declick" in stages:
            clicks += _declick_mono(data, s, own)
        region[:, channel] = data
    return region, runs, clicks


def _process(
    x: np.ndarray, s: _Settings, stages: Sequence[str], dtype: type, in_place: bool = False
) -> Tuple[np.ndarray, int, int, float]:
    """Repair `x` block by block.

    Each block is repaired from a float64 copy of its region, so a block
    always sees the original samples around it. With `in_place`, a repaired
    block is written back only once no later region reaches it, which gives
    exactly the result of the copying version without a second full-length
    array.

    Returns:
        (repaired audio, clipped runs, clicks, peak of the repaired audio).
        The audio is `x` itself with `in_place`, otherwise a new array of `dtype`.
    """
    data = _check_audio(x)
    if in_place and not data.flags.writeable:
        raise ValueError("in_place needs a writeable array")
    mono = data.ndim == 1
    frames = data.shape[0]
    out = data if in_place else np.empty(data.shape, dtype=dtype)
    runs = clicks = 0
    peak = 0.0
    pending: Deque[Tuple[int, int, np.ndarray]] = deque()

    def write(lo: int, hi: int, core: np.ndarray) -> None:
        nonlocal peak
        out[lo:hi] = core[:, 0] if mono else core
        peak = max(peak, float(np.abs(out[lo:hi]).max()))

    for lo, hi, rlo, rhi in _plan(frames, s):
        while pending and pending[0][1] <= rlo:  # no region from here on reaches it
            write(*pending.popleft())
        region = np.array(data[rlo:rhi], dtype=np.float64)
        if mono:
            region = region[:, np.newaxis]
        region, block_runs, block_clicks = _repair_region(region, s, (lo - rlo, hi - rlo), stages)
        pending.append((lo, hi, region[lo - rlo : hi - rlo]))
        runs += block_runs
        clicks += block_clicks
    while pending:
        write(*pending.popleft())
    return out, runs, clicks, peak


def declip(
    x: np.ndarray,
    sr: int,
    clip_level: float = CLIP_LEVEL,
    max_run_ms: float = 9.0,
    block_seconds: float = BLOCK_SECONDS,
) -> Tuple[np.ndarray, int]:
    """Rebuild clipped peaks.

    Every run of two or more samples at or above `clip_level` is replaced by
    a spline through its neighbours. The rebuilt samples are kept at or above
    the clip level, so a peak can only grow back, never shrink. Runs longer
    than `max_run_ms` are left alone: that much missing signal cannot be
    guessed.

    Args:
        x: float audio, mono or (samples, channels).
        sr: sample rate in Hz.
        clip_level: magnitude at which the recording clipped.
        max_run_ms: longest run that is rebuilt, in milliseconds.
        block_seconds: audio processed at a time; it only bounds memory.

    Returns:
        (repaired copy as float64, number of runs rebuilt). The copy may
        exceed full scale where peaks were rebuilt.
    """
    s = _settings(sr, clip_level=clip_level, max_run_ms=max_run_ms, block_seconds=block_seconds)
    out, runs, _, _ = _process(x, s, ("declip",), np.float64)
    return out, runs


def declick(
    x: np.ndarray,
    sr: int,
    sensitivity: float = 10.0,
    floor: float = 0.25,
    max_click_ms: float = 0.55,
    clip_level: float = CLIP_LEVEL,
    block_seconds: float = BLOCK_SECONDS,
) -> Tuple[np.ndarray, int]:
    """Remove short clicks.

    A sample is suspicious when it sits further from the average of its two
    neighbours than both `floor` (a quarter of full scale) and `sensitivity`
    times what is normal around it: the mean jump over 5 ms on each side,
    whichever side is rougher. A suspicious run is only repaired if the
    signal comes back to where it was: if the level after the run differs
    from the level before it by more than the run sticks out, it is an edge
    (a hard drum onset), not a click.

    Args:
        x: float audio, mono or (samples, channels).
        sr: sample rate in Hz.
        sensitivity: multiple of the local roughness a sample must exceed.
        floor: absolute size a jump must exceed, as a fraction of full scale.
        max_click_ms: longest run that is repaired, in milliseconds.
        clip_level: samples at this magnitude are left to `declip`.
        block_seconds: audio processed at a time; it only bounds memory.

    Returns:
        (repaired copy as float64, number of clicks removed).
    """
    s = _settings(
        sr,
        clip_level=clip_level,
        sensitivity=sensitivity,
        floor=floor,
        max_click_ms=max_click_ms,
        block_seconds=block_seconds,
    )
    out, _, clicks, _ = _process(x, s, ("declick",), np.float64)
    return out, clicks


def repair(
    x: np.ndarray, sr: int, block_seconds: float = BLOCK_SECONDS, in_place: bool = False
) -> RepairResult:
    """Declip, then declick, and report what was done.

    The result is not limited or normalised. Rebuilt peaks need headroom, so
    the audio may exceed full scale; scale it down (as `export` does) rather
    than clipping it again.

    Args:
        x: float audio, mono or (samples, channels). Not modified unless `in_place`.
        sr: sample rate in Hz.
        block_seconds: audio processed at a time; it only bounds memory.
        in_place: repair `x` itself (which must be writeable) instead of a
            float32 copy, so a long cut is held in memory only once. The
            samples are the same either way.
    """
    s = _settings(sr, block_seconds=block_seconds)
    out, runs, clicks, peak = _process(x, s, ("declip", "declick"), np.float32, in_place=in_place)
    return RepairResult(audio=out, clipped_runs=runs, clicks=clicks, peak=peak)


def _file_blocks(
    path: PathLike, s: _Settings
) -> Iterator[Tuple[np.ndarray, int, int]]:
    """Yield (repaired float64 block of shape (samples, channels), runs, clicks) for a file.

    Raises:
        SplitterError: the file cannot be opened, or its audio data is damaged or short.
    """
    import soundfile

    from .export import CONVERT_HINT, audio_error_reason

    try:
        source = soundfile.SoundFile(os.fspath(path))
    except Exception as exc:  # libsndfile reports format problems as several types
        raise SplitterError(f"cannot read {path}: {audio_error_reason(exc)}; {CONVERT_HINT}") from exc
    with source:
        frames = source.frames
        for lo, hi, rlo, rhi in _plan(frames, s):
            try:
                source.seek(rlo)
                region = source.read(rhi - rlo, dtype="float64", always_2d=True)
            except Exception as exc:  # libsndfile reports damaged data as several types
                raise SplitterError(
                    f"cannot read {path} between {rlo / source.samplerate:.1f} s and "
                    f"{rhi / source.samplerate:.1f} s: {audio_error_reason(exc)}; the file may be damaged"
                ) from exc
            if region.shape[0] != rhi - rlo:
                raise SplitterError(
                    f"{path} ended early, at {(rlo + region.shape[0]) / source.samplerate:.1f} s "
                    f"of {frames / source.samplerate:.1f} s; the file may be damaged"
                )
            region, runs, clicks = _repair_region(region, s, (lo - rlo, hi - rlo), ("declip", "declick"))
            yield region[lo - rlo : hi - rlo], runs, clicks


def repair_file(
    source: PathLike, target: PathLike, block_seconds: float = BLOCK_SECONDS
) -> FileRepairResult:
    """Declip and declick an audio file into a 16-bit WAV file, block by block.

    Memory use depends on the block length, not on the length of the
    recording. If the repaired audio would not fit in 16 bits (rebuilt peaks,
    or a floating-point file that goes above full scale), it is repaired a
    second time and scaled so that its peak is -1 dBFS; audio that fits is
    written unscaled. The target is written through a temporary file
    and a rename, so it is never left half-written.

    Args:
        source: any file libsndfile reads (WAV, FLAC, AIFF, Ogg, ...).
        target: the WAV file to write; must differ from `source`.
        block_seconds: audio processed at a time.

    Raises:
        SplitterError: the source is missing, unreadable, damaged or shorter
            than its header says.
    """
    import soundfile

    from .export import CONVERT_HINT, audio_error_reason, pcm16_bytes

    if not os.path.isfile(source):
        raise SplitterError(f"audio file not found: {source}")
    if os.path.isdir(target):
        raise SplitterError(f"{target} is a folder; give the name of the WAV file to write")
    if os.path.exists(target) and os.path.samefile(source, target):
        raise SplitterError("the output must be a different file from the input")
    try:
        info = soundfile.info(os.fspath(source))
    except Exception as exc:  # libsndfile reports format problems as several types
        raise SplitterError(f"cannot read {source}: {audio_error_reason(exc)}; {CONVERT_HINT}") from exc
    if info.frames <= 0:
        raise SplitterError(f"audio file is empty: {source}")
    s = _settings(int(info.samplerate), block_seconds=block_seconds)
    with atomic_open(target, "wb") as handle:
        scale = 1.0
        for attempt in range(2):
            handle.seek(0)
            handle.truncate()
            runs = clicks = 0
            peak = 0.0
            with wave.open(handle, "wb") as out:
                out.setnchannels(int(info.channels))
                out.setsampwidth(2)
                out.setframerate(int(info.samplerate))
                for block, block_runs, block_clicks in _file_blocks(source, s):
                    peak = max(peak, float(np.abs(block).max()))
                    runs += block_runs
                    clicks += block_clicks
                    out.writeframes(pcm16_bytes(block * scale if scale != 1.0 else block))
            if attempt == 0 and peak > 1.0:
                scale = _HEADROOM / peak
                continue
            break
    return FileRepairResult(
        frames=int(info.frames),
        sr=int(info.samplerate),
        channels=int(info.channels),
        clipped_runs=runs,
        clicks=clicks,
        peak=peak,
        scale_db=0.0 if scale == 1.0 else float(20.0 * np.log10(scale)),
    )
