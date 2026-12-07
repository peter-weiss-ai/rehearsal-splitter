"""Cut a recording into songs from a cuts file: repair, fade, level, write WAV.

The cuts file is the hand-off between the analysis and a person. The tools
propose one (`python3 -m splitter propose`), a person corrects titles and
times, and this module turns it into one WAV file per song. The format is
described in examples/cuts.schema.md; `load_cuts` checks every field and
says exactly what is wrong, before any audio is read.

Validation is plain Python. numpy, scipy and soundfile are imported only by
the functions that process audio, so `python3 -m splitter validate` works
without them.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import unicodedata
import wave
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from . import SplitterError
from .atomic import atomic_open

if TYPE_CHECKING:  # pragma: no cover - for type hints only
    import numpy as np

PathLike = Union[str, "os.PathLike[str]"]

DEFAULTS: Dict[str, Any] = {
    "fade_in": 0.3,
    "fade_out": 1.5,
    "target_rms_db": -20.0,
    "peak_db": -1.0,
    "max_gain_db": 12.0,
    "repair": True,
    "joined": False,
}
"""Settings a cuts file may override."""

_RANGES: Dict[str, Tuple[float, float]] = {
    "fade_in": (0.0, 30.0),
    "fade_out": (0.0, 30.0),
    "target_rms_db": (-60.0, 0.0),
    "peak_db": (-30.0, 0.0),
    "max_gain_db": (0.0, 40.0),
}

TOP_LEVEL_KEYS = ("source", "cuts", "note") + tuple(DEFAULTS)
CUT_KEYS = ("title", "start", "end", "skip", "note")
MAX_TITLE_LENGTH = 200
MAX_TIME_SECONDS = 7 * 24 * 3600
"""Latest start or end a cuts file may give (a week): anything larger is a typo."""
JOINED_NAME = "00 All songs.wav"
"""File that `"joined": true` adds: every exported song in playing order. '00' sorts it before the songs."""
JOINED_GAP_SECONDS = 2.0
"""Silence between two songs in the joined file."""
MAX_NAME_CHARACTERS = 120
MAX_NAME_BYTES = 200
"""Longest title part of an exported file name, in characters and in bytes of UTF-8.

Linux file systems allow 255 bytes per name, and a title in a non-Latin
script takes two to four bytes a character, so '05 <title>.wav' stays well
under that limit."""

_BLOCK_SECONDS = 0.4
_ABSOLUTE_GATE_DB = -70.0
_RELATIVE_GATE_DB = -20.0
_FORBIDDEN_IN_NAMES = '<>:"/\\|?*'
_CHUNK_FRAMES = 1 << 18
"""Samples per channel converted or measured at a time."""


class CutsError(SplitterError):
    """A cuts file is malformed, or a cut does not fit the recording."""


@dataclass(frozen=True)
class Cut:
    """One song to export.

    Attributes:
        number: track number, counting only the cuts that are exported.
        title: song title.
        start: start in seconds on the source recording.
        end: end in seconds, or None for the end of the recording.
        note: free text kept for the person reviewing the file.
    """

    number: int
    title: str
    start: float
    end: Optional[float]
    note: str = ""


@dataclass(frozen=True)
class CutList:
    """A validated cuts file.

    Attributes:
        source: path of the recording, resolved against the cuts file's folder.
        cuts: the cuts to export, in playing order.
        skipped: number of cuts marked "skip": true.
        fade_in: seconds of fade-in at the start of each song.
        fade_out: seconds of fade-out at the end of each song.
        target_rms_db: loudness each song is leveled to (gated RMS, dBFS).
        peak_db: highest peak allowed after leveling (dBFS).
        max_gain_db: most gain leveling may add.
        repair: whether to declip and declick before leveling.
        joined: whether to also write every song back to back in one file.
    """

    source: str
    cuts: Tuple[Cut, ...]
    skipped: int = 0
    fade_in: float = DEFAULTS["fade_in"]
    fade_out: float = DEFAULTS["fade_out"]
    target_rms_db: float = DEFAULTS["target_rms_db"]
    peak_db: float = DEFAULTS["peak_db"]
    max_gain_db: float = DEFAULTS["max_gain_db"]
    repair: bool = DEFAULTS["repair"]
    joined: bool = DEFAULTS["joined"]


@dataclass(frozen=True)
class ExportedSong:
    """What `export` wrote for one cut.

    Attributes:
        path: the WAV file.
        cut: the cut it came from.
        duration: length in seconds.
        gain_db: gain applied by leveling.
        peak_limited: True when the peak ceiling, not the loudness target, set the gain.
        clipped_runs: clipped passages rebuilt by the repair.
        clicks: clicks removed by the repair.
        end_clamped: True when the cut's end was past the end of the recording.
        joined_start: where the song starts in the joined file, in seconds, or
            None when no joined file was written.
    """

    path: str
    cut: Cut
    duration: float
    gain_db: float
    peak_limited: bool
    clipped_runs: int
    clicks: int
    end_clamped: bool
    joined_start: Optional[float] = None


def _is_number(value: Any) -> bool:
    """True for an int or a finite float, not a bool.

    An int is never converted here: one too large for a float is still a
    number, and the range checks that follow reject it with a clear message.
    """
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, float) and math.isfinite(value)


def _no_duplicate_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise CutsError(f"key {key!r} appears twice in the same object")
        result[key] = value
    return result


def _check_keys(obj: Dict[str, Any], allowed: Sequence[str], where: str) -> None:
    unknown = sorted(set(obj) - set(allowed))
    if unknown:
        raise CutsError(
            f"{where}: unknown key(s) {', '.join(map(repr, unknown))}; "
            f"allowed keys are {', '.join(allowed)}"
        )


def parse_cuts(data: Any, base_dir: PathLike = ".", name: str = "cuts file") -> CutList:
    """Validate the parsed JSON of a cuts file and return a `CutList`.

    Args:
        data: the object read from the JSON file.
        base_dir: folder that a relative "source" path is resolved against.
        name: how to refer to the file in error messages.

    Raises:
        CutsError: with a message naming the field and the cut that is wrong.
    """
    if not isinstance(data, dict):
        raise CutsError(f"{name}: the top level must be a JSON object")
    _check_keys(data, TOP_LEVEL_KEYS, name)
    source = data.get("source")
    if not isinstance(source, str) or not source.strip():
        raise CutsError(f'{name}: "source" must be the path of the recording')
    settings: Dict[str, Any] = dict(DEFAULTS)
    for key, (low, high) in _RANGES.items():
        if key in data:
            value = data[key]
            if not _is_number(value) or not low <= value <= high:
                raise CutsError(f'{name}: "{key}" must be a number from {low:g} to {high:g}')
            settings[key] = float(value)
    for key in ("repair", "joined"):
        if key in data:
            if not isinstance(data[key], bool):
                raise CutsError(f'{name}: "{key}" must be true or false')
            settings[key] = data[key]
    if "note" in data and not isinstance(data["note"], str):
        raise CutsError(f'{name}: "note" must be text')

    raw_cuts = data.get("cuts")
    if not isinstance(raw_cuts, list) or not raw_cuts:
        raise CutsError(f'{name}: "cuts" must be a non-empty list')
    cuts: List[Cut] = []
    skipped = 0
    previous: Optional[Cut] = None
    for index, raw in enumerate(raw_cuts, start=1):
        where = f"{name}, cut {index}"
        if not isinstance(raw, dict):
            raise CutsError(f"{where}: each cut must be a JSON object")
        _check_keys(raw, CUT_KEYS, where)
        title = raw.get("title")
        if not isinstance(title, str) or not title.strip():
            raise CutsError(f'{where}: "title" must be non-empty text')
        title = " ".join(title.split())
        where = f"{name}, cut {index} ({title!r})"
        if len(title) > MAX_TITLE_LENGTH:
            raise CutsError(f"{where}: title is longer than {MAX_TITLE_LENGTH} characters")
        start = raw.get("start")
        if not _is_number(start) or start < 0:
            raise CutsError(f'{where}: "start" must be a number of seconds, 0 or more')
        if start > MAX_TIME_SECONDS:
            raise CutsError(f'{where}: "start" must be at most {MAX_TIME_SECONDS} seconds')
        end = raw.get("end")
        if end is not None and (not _is_number(end) or end <= start):
            raise CutsError(f'{where}: "end" must be a number of seconds after start, or null')
        if end is not None and end > MAX_TIME_SECONDS:
            raise CutsError(f'{where}: "end" must be at most {MAX_TIME_SECONDS} seconds')
        skip = raw.get("skip", False)
        if not isinstance(skip, bool):
            raise CutsError(f'{where}: "skip" must be true or false')
        note = raw.get("note", "")
        if not isinstance(note, str):
            raise CutsError(f'{where}: "note" must be text')
        if skip:
            skipped += 1
            continue
        cut = Cut(
            number=len(cuts) + 1,
            title=title,
            start=float(start),
            end=None if end is None else float(end),
            note=note,
        )
        if previous is not None:
            if previous.end is None:
                raise CutsError(
                    f"{where}: the cut before it has no end (runs to the end of the "
                    "recording), so it must be the last one"
                )
            if cut.start < previous.end:
                raise CutsError(
                    f"{where}: starts at {cut.start:g} s, before the previous cut ends at "
                    f"{previous.end:g} s; cuts must be in playing order and must not overlap"
                )
        cuts.append(cut)
        previous = cut
    if not cuts:
        raise CutsError(f"{name}: every cut is marked skip, so there is nothing to export")
    source_path = os.path.normpath(os.path.join(os.fspath(base_dir), os.path.expanduser(source)))
    return CutList(source=source_path, cuts=tuple(cuts), skipped=skipped, **settings)


def load_cuts(path: PathLike) -> CutList:
    """Read and validate a cuts file. A relative source path is taken from the file's folder.

    Raises:
        CutsError: the file is missing, is not valid JSON, or fails validation.
    """
    name = os.path.basename(os.fspath(path))
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle, object_pairs_hook=_no_duplicate_keys)
    except FileNotFoundError:
        raise CutsError(f"cuts file not found: {path}") from None
    except json.JSONDecodeError as exc:
        raise CutsError(
            f"{name} is not valid JSON: {exc.msg} at line {exc.lineno} column {exc.colno}"
        ) from None
    except RecursionError:
        raise CutsError(f"{name} is not valid JSON for a cuts file: it is nested too deeply") from None
    except CutsError as exc:
        raise CutsError(f"{name}: {exc}") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise CutsError(f"cannot read cuts file {path}: {exc}") from None
    except ValueError as exc:
        # Python 3.11 and later (and 3.9.14+, 3.10.7+) refuse an integer of more
        # than 4300 digits with a plain ValueError, not a JSONDecodeError.
        detail = "a number in it has too many digits" if "digits" in str(exc) else _describe(exc)
        raise CutsError(f"{name} is not valid JSON for a cuts file: {detail}") from None
    folder = os.path.dirname(os.path.abspath(os.fspath(path)))
    return parse_cuts(data, base_dir=folder, name=name)


def cuts_document(
    source: str,
    cuts: Iterable[Tuple[str, float, Optional[float], str]],
    note: str = "",
) -> Dict[str, Any]:
    """Build the JSON object of a cuts file from (title, start, end, note) tuples."""
    document: Dict[str, Any] = {"source": source}
    if note:
        document["note"] = note
    document["cuts"] = [
        {"title": title, "start": start, "end": end, **({"note": text} if text else {})}
        for title, start, end, text in cuts
    ]
    return document


def write_json(path: PathLike, document: Dict[str, Any]) -> None:
    """Write a JSON document atomically (temporary file in the same folder, then rename)."""
    with atomic_open(path, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def safe_filename(title: str) -> str:
    """Turn a song title into a file name that is valid on Windows, macOS and Linux.

    Reserved and control characters become '_', runs of white space become one
    space, and the result has no leading or trailing dots or spaces. It is cut
    to `MAX_NAME_CHARACTERS` characters and `MAX_NAME_BYTES` bytes of UTF-8,
    always between two characters.
    """
    text = unicodedata.normalize("NFC", title)
    text = "".join(
        "_" if ch in _FORBIDDEN_IN_NAMES or unicodedata.category(ch).startswith("C") else ch
        for ch in text
    )
    text = " ".join(text.split()).strip(" .")[:MAX_NAME_CHARACTERS]
    # Lone surrogates are category Cs and were replaced above, so this encodes.
    text = text.encode("utf-8")[:MAX_NAME_BYTES].decode("utf-8", "ignore")
    return text.rstrip(" .") or "untitled"


def output_name(cut: Cut) -> str:
    """File name for an exported cut, for example '03 Song title.wav'."""
    return f"{cut.number:02d} {safe_filename(cut.title)}.wav"


def _fade_in_place(out: "np.ndarray", sr: int, fade_in: float, fade_out: float) -> None:
    """Apply the fades of `fade` to a float array in place."""
    import numpy as np

    count = out.shape[0]
    fade_in, fade_out = max(0.0, fade_in), max(0.0, fade_out)
    first = int(round(fade_in * sr))
    last = int(round(fade_out * sr))
    if first + last > count:
        total = fade_in + fade_out
        first = int(round(count * fade_in / total))
        last = count - first
        if fade_in > 0:
            first = max(first, 1)
        if fade_out > 0:
            last = max(last, 1)
    first, last = min(first, count), min(last, count)
    shape = (-1,) + (1,) * (out.ndim - 1)
    if first > 0:  # 0 at the first sample, rising towards 1
        out[:first] *= np.linspace(0.0, 1.0, first, endpoint=False).reshape(shape)
    if last > 0:  # falling to exactly 0 at the last sample
        out[count - last :] *= np.linspace(1.0, 0.0, last + 1)[1:].reshape(shape)


def fade(y: "np.ndarray", sr: int, fade_in: float, fade_out: float) -> "np.ndarray":
    """Return a copy of `y` with a linear fade-in and fade-out.

    The first and last samples are always exactly 0. When the clip is shorter
    than the two fades together, both are shortened in proportion so that
    they meet in the middle; a clip of a few samples is still faded rather
    than rejected.

    Args:
        y: audio of shape (samples,) or (samples, channels).
        sr: sample rate.
        fade_in: fade-in length in seconds.
        fade_out: fade-out length in seconds.
    """
    import numpy as np

    out = np.array(y, dtype=np.float64, copy=True)
    _fade_in_place(out, sr, fade_in, fade_out)
    return out


def _chunks(count: int, size: int = _CHUNK_FRAMES) -> Iterable[Tuple[int, int]]:
    """(first, last) pairs that cover `count` items in pieces of at most `size`."""
    for first in range(0, count, size):
        yield first, min(count, first + size)


def _peak(y: "np.ndarray") -> float:
    """Largest magnitude in `y`, computed piece by piece; 0 for an empty array."""
    import numpy as np

    data = np.asarray(y)
    peak = 0.0
    for first, last in _chunks(data.shape[0] if data.ndim else 0):
        peak = max(peak, float(np.abs(data[first:last]).max()))
    return peak


def loudness_db(y: "np.ndarray", sr: int) -> Optional[float]:
    """Gated RMS loudness in dBFS, or None for silence.

    The audio is split into 0.4 s blocks. Blocks below -70 dBFS are ignored,
    then blocks more than 20 dB below the average of the rest, so that
    silence and long quiet tails do not drag the figure down. This is the
    gating idea of EBU R128 without its frequency weighting: a simple,
    explainable level, not a LUFS meter. Long audio is measured piece by
    piece, so no full-length temporary array is made.
    """
    import numpy as np

    data = np.asarray(y)
    count = data.shape[0]
    block = max(1, int(_BLOCK_SECONDS * sr))
    usable = count // block * block

    def power(first: int, last: int) -> "np.ndarray":
        piece = np.asarray(data[first:last], dtype=np.float64) ** 2
        return piece if piece.ndim == 1 else piece.mean(axis=1)

    if usable == 0:
        blocks = np.array([power(0, count).mean()]) if count else np.zeros(0)
    else:
        step = max(1, _CHUNK_FRAMES // block) * block
        blocks = np.concatenate(
            [power(first, last).reshape(-1, block).mean(axis=1) for first, last in _chunks(usable, step)]
        )
    threshold = 10.0 ** (_ABSOLUTE_GATE_DB / 10.0)
    kept = blocks[blocks > threshold]
    if kept.size == 0:
        return None
    relative = kept.mean() * 10.0 ** (_RELATIVE_GATE_DB / 10.0)
    kept = kept[kept >= relative]
    return float(10.0 * np.log10(kept.mean()))


def _level_gain(
    y: "np.ndarray", sr: int, target_rms_db: float, peak_db: float, max_gain_db: float
) -> Tuple[float, bool]:
    """(gain in dB, True if the peak ceiling set it) for `level`."""
    loudness = loudness_db(y, sr)
    peak = _peak(y)
    if loudness is None or peak <= 0.0:
        return 0.0, False
    wanted = min(target_rms_db - loudness, max_gain_db)
    ceiling = peak_db - 20.0 * math.log10(peak)
    return float(min(wanted, ceiling)), ceiling < wanted


def level(
    y: "np.ndarray",
    sr: int,
    target_rms_db: float = DEFAULTS["target_rms_db"],
    peak_db: float = DEFAULTS["peak_db"],
    max_gain_db: float = DEFAULTS["max_gain_db"],
) -> Tuple["np.ndarray", float, bool]:
    """Scale audio towards a loudness target without letting the peak pass a ceiling.

    Returns:
        (scaled copy, gain in dB, True if the peak ceiling set the gain).
        Silence is returned unchanged with a gain of 0 dB.
    """
    import numpy as np

    data = np.array(y, dtype=np.float64, copy=True)
    gain, limited = _level_gain(data, sr, target_rms_db, peak_db, max_gain_db)
    if gain != 0.0:
        data *= 10.0 ** (gain / 20.0)
    return data, gain, limited


def pcm16_bytes(y: "np.ndarray") -> bytes:
    """Little-endian 16-bit PCM bytes of float audio in -1..1 (samples outside are clipped).

    Uses the same scale as reading: libsndfile reads a 16-bit sample v as
    v / 32768, so writing x * 32768 gives back exactly the samples that were
    read, and a sample that was not changed is copied bit for bit. +1.0
    itself becomes 32767.
    """
    import numpy as np

    data = np.asarray(y, dtype=np.float64)
    return np.clip(np.round(data * 32768.0), -32768, 32767).astype("<i2").tobytes()


def write_wav(path: PathLike, y: "np.ndarray", sr: int) -> None:
    """Write float audio in -1..1 as a 16-bit PCM WAV file, atomically.

    Samples outside -1..1 are clipped; `level` keeps them inside. The audio
    is converted piece by piece, so no full-length temporary array is made.
    """
    import numpy as np

    data = np.asarray(y)
    if data.ndim not in (1, 2):
        raise ValueError(f"audio must have shape (samples,) or (samples, channels), got {data.shape}")
    channels = 1 if data.ndim == 1 else data.shape[1]
    with atomic_open(path, "wb") as handle:
        with wave.open(handle, "wb") as out:
            out.setnchannels(channels)
            out.setsampwidth(2)
            out.setframerate(int(sr))
            for first, last in _chunks(data.shape[0]):
                out.writeframes(pcm16_bytes(np.ascontiguousarray(data[first:last])))


def _describe(exc: BaseException) -> str:
    """The message of an exception, or its type when it has none."""
    return str(exc) or type(exc).__name__


CONVERT_HINT = "if it is not WAV, FLAC, Ogg or AIFF, convert it to WAV first"
"""Advice added to every 'cannot read' message about an audio file."""


def audio_error_reason(exc: BaseException) -> str:
    """The reason libsndfile gives, without the repeated file name, an 'Error :' prefix or a final full stop."""
    text = _describe(exc).strip()
    if text.startswith("Error opening ") and "': " in text:
        text = text.split("': ", 1)[1]
    if text.startswith("Error :"):  # libsndfile's wording for a damaged stream
        text = text[len("Error :") :].strip()
    return text.rstrip(". ") or type(exc).__name__


def _source_info(path: str) -> Tuple[int, int]:
    """Return (sample rate, frames) of the source recording."""
    import soundfile

    if not os.path.isfile(path):
        raise CutsError(f"source recording not found: {path}")
    try:
        info = soundfile.info(path)
    except Exception as exc:  # libsndfile reports format problems as several types
        raise CutsError(
            f"cannot read source recording {path}: {audio_error_reason(exc)}; {CONVERT_HINT}"
        ) from exc
    if info.frames <= 0:
        raise CutsError(f"source recording is empty: {path}")
    return int(info.samplerate), int(info.frames)


def export(
    cutlist: CutList,
    out_dir: PathLike,
    only: Optional[Iterable[int]] = None,
) -> List[ExportedSong]:
    """Write one WAV file per cut into `out_dir`.

    Each cut is read from the source at its own sample rate and channel
    count, repaired (unless the cuts file says "repair": false), faded,
    leveled and written as 16-bit PCM. Only one cut is in memory at a time,
    as 32-bit floats, and the steps work on it in place.

    With "joined": true, each song is also appended to `JOINED_NAME` as it is
    written, `JOINED_GAP_SECONDS` of silence apart: the recording as it would
    sound with the cuts applied, for listening straight through. It is only
    written when every song is exported (not with `only`), and it appears
    only once complete, so a failed export never leaves half of one.

    Args:
        cutlist: a validated cuts file (see `load_cuts`).
        out_dir: folder for the WAV files; created if needed.
        only: track numbers to export; None exports all.

    Raises:
        CutsError: the source is missing, unreadable, damaged or shorter than
            its header says, a track number in `only` does not exist, or a cut
            starts after the recording ends.
        SplitterError: `out_dir` exists but is not a folder or cannot be
            created, or a file to write would replace the source recording.
    """
    import soundfile

    folder = os.fspath(out_dir)
    if os.path.exists(folder) and not os.path.isdir(folder):
        raise SplitterError(f"{folder} exists and is not a folder; give a folder for the WAV files")
    sr, frames = _source_info(cutlist.source)
    wanted = None if only is None else set(only)
    numbers = {cut.number for cut in cutlist.cuts}
    if wanted is not None and not wanted:
        raise CutsError("no track numbers given to export")
    if wanted is not None and not wanted <= numbers:
        missing = ", ".join(str(n) for n in sorted(wanted - numbers))
        raise CutsError(f"no cut with track number {missing} (there are {len(numbers)})")
    duration = frames / sr
    for cut in cutlist.cuts:
        if int(round(cut.start * sr)) >= frames:
            raise CutsError(
                f"cut {cut.number} ({cut.title!r}) starts at {cut.start:g} s, "
                f"after the recording ends ({duration:.2f} s)"
            )
        path = os.path.join(folder, output_name(cut))
        if os.path.exists(path) and os.path.samefile(path, cutlist.source):
            raise SplitterError(f"exporting cut {cut.number} would overwrite the source recording {path}")
    joined_path = os.path.join(folder, JOINED_NAME) if cutlist.joined and wanted is None else None
    if joined_path and os.path.exists(joined_path) and os.path.samefile(joined_path, cutlist.source):
        raise SplitterError(f"writing {JOINED_NAME} would overwrite the source recording {joined_path}")
    try:
        os.makedirs(folder, exist_ok=True)
    except OSError as exc:
        raise SplitterError(f"cannot create the folder {folder}: {exc.strerror or _describe(exc)}") from None
    with contextlib.ExitStack() as stack:
        joined = None
        if joined_path:
            joined = stack.enter_context(wave.open(stack.enter_context(atomic_open(joined_path, "wb")), "wb"))
            joined.setnchannels(soundfile.info(cutlist.source).channels)
            joined.setsampwidth(2)
            joined.setframerate(sr)
        return _export_cuts(cutlist, folder, wanted, sr, frames, joined)


def _export_cuts(
    cutlist: CutList,
    folder: str,
    wanted: Optional[set],
    sr: int,
    frames: int,
    joined: Optional["wave.Wave_write"],
) -> List[ExportedSong]:
    """The loop of `export`: read, repair, fade, level and write each cut, and append it to `joined` if given."""
    import numpy as np
    import soundfile

    from .repair import repair

    duration = frames / sr
    joined_frames = 0
    written: List[ExportedSong] = []
    for cut in cutlist.cuts:
        if wanted is not None and cut.number not in wanted:
            continue
        first = int(round(cut.start * sr))
        stop = frames if cut.end is None else int(round(cut.end * sr))
        clamped = stop > frames
        stop = min(stop, frames)
        if stop <= first:
            stop = first + 1
        try:
            audio, _ = soundfile.read(
                cutlist.source, start=first, stop=stop, dtype="float32", always_2d=False
            )
        except Exception as exc:  # libsndfile reports damaged data as several types
            raise CutsError(
                f"cannot read source recording {cutlist.source} at cut {cut.number} "
                f"({cut.title!r}): {audio_error_reason(exc)}; the file may be damaged"
            ) from exc
        if audio.shape[0] < stop - first:
            raise CutsError(
                f"source recording {cutlist.source} ended early, at "
                f"{(first + audio.shape[0]) / sr:.1f} s of {duration:.1f} s, in cut {cut.number} "
                f"({cut.title!r}); the file may be damaged"
            )
        clipped_runs = clicks = 0
        if cutlist.repair:
            result = repair(audio, sr, in_place=True)
            audio = result.audio
            clipped_runs, clicks = result.clipped_runs, result.clicks
        _fade_in_place(audio, sr, cutlist.fade_in, cutlist.fade_out)
        gain, limited = _level_gain(
            audio, sr, cutlist.target_rms_db, cutlist.peak_db, cutlist.max_gain_db
        )
        if gain != 0.0:
            audio *= audio.dtype.type(10.0 ** (gain / 20.0))
        path = os.path.join(folder, output_name(cut))
        write_wav(path, audio, sr)
        joined_start = None
        if joined is not None:
            if joined_frames:
                gap = int(round(JOINED_GAP_SECONDS * sr))
                joined.writeframes(bytes(2 * gap * joined.getnchannels()))
                joined_frames += gap
            joined_start = joined_frames / sr
            for start, end in _chunks(audio.shape[0]):
                joined.writeframes(pcm16_bytes(np.ascontiguousarray(audio[start:end])))
            joined_frames += audio.shape[0]
        written.append(
            ExportedSong(
                path=path,
                cut=cut,
                duration=audio.shape[0] / sr,
                gain_db=gain,
                peak_limited=limited,
                clipped_runs=clipped_runs,
                clicks=clicks,
                end_clamped=clamped,
                joined_start=joined_start,
            )
        )
    return written
