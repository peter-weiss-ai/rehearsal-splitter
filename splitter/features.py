"""Audio loading and the two features everything else is built on.

Every recording is reduced to:

* chroma: how much energy each of the 12 pitch classes has, about 5 times a
  second (CENS chroma, which is smoothed and normalized so that it reflects
  harmony and ignores loudness and timbre);
* rms: the loudness of each frame, on the same time grid.

`gaps`, `match`, `timeline` and `propose` all start from them, so they are
cached on disk and a recording is resampled and transformed only once. The
cache key is a hash of the file's content, of the analysis settings and of
the versions of the libraries that compute them, never the file name: a
renamed file reuses its entry, and a re-recorded file with an old name, or a
library upgrade, cannot pick up stale features.
"""
from __future__ import annotations

import contextlib
import hashlib
import logging
import math
import os
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Union

import numpy as np

from . import SplitterError
from .atomic import atomic_open
from .export import CONVERT_HINT, audio_error_reason

SR = 22050
"""Analysis sample rate in Hz. Recordings are resampled to this rate, in mono."""

HOP = 4096
"""Samples between feature frames."""

FRAME_RATE = SR / HOP
"""Feature frames per second (about 5.4)."""

MATCH_DOWNSAMPLE = 2
"""Chroma frames averaged together before matching."""

MATCH_RATE = FRAME_RATE / MATCH_DOWNSAMPLE
"""Frames per second of the chroma used for matching (about 2.7)."""

CENS_SMOOTHING = 11
"""Frames in the CENS smoothing window (about 2 seconds)."""

BLOCK_FRAMES = 1264
"""Frames per chroma block (about 4 minutes) when a recording is processed in pieces."""

PAD_FRAMES = 54
"""Frames of extra audio (about 10 seconds) read on each side of a block."""

_CACHE_VERSION = "features-v2"

_READ_FRAMES = 1 << 20
"""Frames read from an audio file at a time (about 20 seconds at 48 kHz)."""

PathLike = Union[str, "os.PathLike[str]"]


class AudioError(SplitterError):
    """An audio file could not be read."""


@dataclass(frozen=True)
class Features:
    """Chroma and loudness of one recording.

    Attributes:
        chroma: array of shape (12, frames), one unit-length column per frame.
        rms: array of shape (frames,), root-mean-square level per frame.
        duration: length of the recording in seconds.
    """

    chroma: np.ndarray
    rms: np.ndarray
    duration: float


def format_time(seconds: float) -> str:
    """Format seconds as m:ss for tables, for example 125.4 -> '2:05'."""
    seconds = max(0.0, float(seconds))
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


@contextlib.contextmanager
def short_signal_warnings_off() -> Iterator[None]:
    """Hide librosa's warning that a signal is shorter than its FFT window.

    librosa pads such a signal and carries on, so the result is usable; the
    warning itself (a library path and an FFT size) would only confuse
    someone running the command line on a very short file or section.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"n_fft=\d+ is too large", category=UserWarning)
        yield


def default_cache_dir() -> Path:
    """Return the per-user cache folder (XDG_CACHE_HOME or ~/.cache)."""
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return Path(base) / "rehearsal-splitter"


def _describe(exc: BaseException) -> str:
    """The message of an exception, or its type when it has none."""
    return str(exc) or type(exc).__name__


def load_mono(
    path: PathLike,
    sr: int = SR,
    offset: float = 0.0,
    duration: Optional[float] = None,
) -> np.ndarray:
    """Load any audio file libsndfile can read as mono float32 at `sr` Hz.

    Stereo and multi-channel files are averaged to one channel. The file is
    read and resampled piece by piece (with the same high-quality soxr
    resampler `librosa.load` uses), so only the mono result at `sr` is held
    in memory, never the whole recording at its own rate and channel count.

    Args:
        path: the audio file.
        sr: sample rate to resample to.
        offset: seconds to skip at the start, rounded to the nearest sample.
        duration: seconds to read; None reads to the end.

    Raises:
        AudioError: the file is missing, unreadable, or has no audio in the
            requested range.
    """
    import soundfile
    import soxr

    if not os.path.isfile(path):
        raise AudioError(f"audio file not found: {path}")
    if not (math.isfinite(offset) and offset >= 0) or (
        duration is not None and not (math.isfinite(duration) and duration > 0)
    ):
        raise AudioError("offset must not be negative and duration must be positive")
    try:
        source = soundfile.SoundFile(os.fspath(path))
    except Exception as exc:  # libsndfile reports format problems as several types
        raise AudioError(
            f"cannot read audio file {path}: {audio_error_reason(exc)}; {CONVERT_HINT}"
        ) from exc
    with source:
        native = int(source.samplerate)
        first = int(round(offset * native))
        remaining = max(0, source.frames - first)
        if duration is not None:
            remaining = min(remaining, int(round(duration * native)))
        if remaining == 0:
            if offset > 0:
                raise AudioError(f"no audio at or after {offset:g} s in {path}")
            raise AudioError(f"audio file is empty: {path}")
        try:
            if first:
                source.seek(first)
            stream = None if native == sr else soxr.ResampleStream(native, sr, 1, dtype="float32")
            pieces = []
            left = remaining
            while left > 0:
                block = source.read(min(left, _READ_FRAMES), dtype="float32", always_2d=True)
                if block.shape[0] == 0:
                    break
                left -= block.shape[0]
                mono = np.ascontiguousarray(block.mean(axis=1), dtype=np.float32)
                pieces.append(mono if stream is None else stream.resample_chunk(mono, last=left <= 0))
            if stream is not None and left > 0:  # the file ended early: flush the resampler
                pieces.append(stream.resample_chunk(np.zeros(0, dtype=np.float32), last=True))
        except Exception as exc:  # libsndfile reports read problems as several types
            raise AudioError(f"cannot read audio file {path}: {audio_error_reason(exc)}") from exc
    y = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
    if y.size == 0:
        raise AudioError(f"audio file is empty: {path}")
    if stream is not None:
        # Same length as librosa.resample gives: ceil(samples * ratio).
        read = remaining - max(0, left)
        wanted = int(np.ceil(read * sr / native))
        if len(y) > wanted:
            y = y[:wanted]
        elif len(y) < wanted:
            y = np.concatenate((y, np.zeros(wanted - len(y), dtype=np.float32)))
    return np.ascontiguousarray(y, dtype=np.float32)


def frame_rms(y: np.ndarray, block_frames: int = BLOCK_FRAMES) -> np.ndarray:
    """Loudness of every feature frame: RMS over 2 * HOP samples centered on each frame.

    Gives the same values as `librosa.feature.rms(y=y, frame_length=2 * HOP,
    hop_length=HOP)` (centered frames, zero padding at the ends), but works
    block by block instead of building a frame matrix twice the size of the
    recording.
    """
    import librosa

    y = np.asarray(y, dtype=np.float32)
    frames = 1 + len(y) // HOP
    out = np.empty(frames, dtype=np.float32)
    for f0 in range(0, frames, block_frames):
        f1 = min(frames, f0 + block_frames)
        lo, hi = f0 * HOP - HOP, (f1 - 1) * HOP + HOP  # samples under frames f0..f1-1
        chunk = np.zeros(hi - lo, dtype=np.float32)
        a, b = max(0, lo), min(len(y), hi)
        if b > a:
            chunk[a - lo : b - lo] = y[a:b]
        with short_signal_warnings_off():
            out[f0:f1] = librosa.feature.rms(
                y=chunk, frame_length=2 * HOP, hop_length=HOP, center=False
            )[0]
    return out


def compute_features(
    y: np.ndarray,
    block_frames: int = BLOCK_FRAMES,
    pad_frames: int = PAD_FRAMES,
) -> Features:
    """Compute chroma and loudness for mono audio sampled at `SR`.

    The chroma is computed block by block, with `pad_frames` of overlap on each
    side, so that an hour-long recording does not need gigabytes of memory. The
    overlap is longer than the smoothing window, which keeps the seams between
    blocks close to what one pass over the whole recording would give.

    Args:
        y: mono samples at `SR` Hz (see `load_mono`).
        block_frames: frames per block.
        pad_frames: frames of context read before and after each block.

    Raises:
        ValueError: `y` is not one-dimensional or is empty.
    """
    import librosa

    y = np.asarray(y, dtype=np.float32)
    if y.ndim != 1 or y.size == 0:
        raise ValueError("compute_features needs non-empty mono audio")
    if block_frames < 1 or pad_frames < 0:
        raise ValueError("block_frames must be positive and pad_frames non-negative")

    n_frames = 1 + len(y) // HOP
    block = block_frames * HOP
    pad = pad_frames * HOP
    pieces = []
    for start in range(0, len(y), block):
        lo = max(0, start - pad)
        hi = min(len(y), start + block + pad)
        # tuning=0.0 skips librosa's tuning estimate: it is slow on long files and
        # has crashed inside numba during development. Instruments are assumed to
        # be tuned close to concert pitch.
        with short_signal_warnings_off():
            cens = librosa.feature.chroma_cens(
                y=y[lo:hi],
                sr=SR,
                hop_length=HOP,
                win_len_smooth=CENS_SMOOTHING,
                tuning=0.0,
            )
        skip = (start - lo) // HOP
        pieces.append(cens[:, skip : skip + block_frames])
    chroma = np.concatenate(pieces, axis=1)[:, :n_frames]
    rms = frame_rms(y, block_frames)[: chroma.shape[1]]
    return Features(
        chroma=chroma.astype(np.float32),
        rms=rms.astype(np.float32),
        duration=len(y) / float(SR),
    )


def content_key(path: PathLike) -> str:
    """Return the cache key for a file: a hash of its bytes and the analysis settings."""
    import librosa
    import soxr

    digest = hashlib.sha256()
    settings = (
        f"{_CACHE_VERSION}|sr={SR}|hop={HOP}|smooth={CENS_SMOOTHING}|"
        f"librosa={librosa.__version__}|soxr={soxr.__version__}|numpy={np.__version__.split('.')[0]}|"
    )
    digest.update(settings.encode("ascii"))
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:40]


def _read_cache(cache_file: Path) -> Optional[Features]:
    """Load a cache entry, or return None if it is missing or damaged."""
    try:
        with np.load(cache_file, allow_pickle=False) as data:
            feats = Features(
                chroma=data["chroma"],
                rms=data["rms"],
                duration=float(data["duration"]),
            )
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return None
    if feats.chroma.ndim != 2 or feats.chroma.shape[0] != 12 or feats.rms.ndim != 1:
        return None
    return feats


def _write_cache(cache_file: Path, feats: Features) -> None:
    """Write a cache entry atomically (temporary file, then rename)."""
    with atomic_open(cache_file, "wb") as handle:
        np.savez(handle, chroma=feats.chroma, rms=feats.rms, duration=np.float64(feats.duration))


def features(path: PathLike, cache_dir: Optional[PathLike] = None) -> Features:
    """Return the features of an audio file, using the cache when possible.

    Args:
        path: the audio file.
        cache_dir: folder for cached features; None disables caching.

    Raises:
        AudioError: the file is missing, unreadable or empty.
    """
    if not os.path.isfile(path):
        raise AudioError(f"audio file not found: {path}")
    cache_file = None
    if cache_dir is not None:
        cache_file = Path(cache_dir) / (content_key(path) + ".npz")
        cached = _read_cache(cache_file)
        if cached is not None:
            return cached
    feats = compute_features(load_mono(path))
    if cache_file is not None:
        try:
            _write_cache(cache_file, feats)
        except OSError as exc:
            # The features are fine; only the cache could not be written.
            logging.getLogger(__name__).warning(
                "warning: could not write the feature cache in %s (%s); continuing without it",
                cache_dir,
                _describe(exc),
            )
    return feats


def downsample(chroma: np.ndarray, factor: int = MATCH_DOWNSAMPLE) -> np.ndarray:
    """Average groups of `factor` frames and re-normalize each column to unit length.

    Halving the frame rate halves the cost of every comparison in `match`.
    A recording shorter than one group is returned as a single averaged frame.
    """
    if factor < 1:
        raise ValueError("factor must be at least 1")
    chroma = np.asarray(chroma, dtype=np.float64)
    groups = chroma.shape[1] // factor
    if groups == 0:
        averaged = chroma.mean(axis=1, keepdims=True)
    else:
        averaged = chroma[:, : groups * factor].reshape(chroma.shape[0], groups, factor).mean(axis=2)
    norms = np.linalg.norm(averaged, axis=0, keepdims=True)
    return averaged / np.maximum(norms, 1e-9)
