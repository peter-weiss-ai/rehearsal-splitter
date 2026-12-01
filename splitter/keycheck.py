"""Key check: which song's chord chart best fits the notes in a section?

This check uses no reference recording. A chord chart is turned into a
12-number profile (how often each pitch class is a chord tone), the audio is
turned into the same kind of profile (average constant-Q chroma of the louder
frames), and the two are correlated.

It needs no recording of the song, only its chart, so it is an independent
second opinion on what the chroma matcher proposes. It tells songs in
different keys apart; it cannot separate songs that share a key (the same
notes), and it knows nothing about songs without a chart.

Chart file: tab-separated text, one song per line, `#` starts a comment:

    song <TAB> tempo in bpm <TAB> key <TAB> chords separated by spaces

Each chord counts once, so write one chord per bar. `|` may be used between
sections and is ignored.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple, Union

from . import SplitterError

if TYPE_CHECKING:  # pragma: no cover - for type hints only
    import numpy as np

PathLike = Union[str, "os.PathLike[str]"]

NOTE_NAMES: Tuple[str, ...] = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")

_NOTE_TO_PITCH_CLASS: Dict[str, int] = {
    "C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "Fb": 4, "E#": 5,
    "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10,
    "B": 11, "Cb": 11, "B#": 0,
}  # fmt: skip

# Semitones above the root. The first three tones define the chord and get
# full weight in a profile; later ones (sevenths, ninths) get half weight.
QUALITIES: Dict[str, Tuple[int, ...]] = {
    "": (0, 4, 7),
    "maj": (0, 4, 7),
    "m": (0, 3, 7),
    "min": (0, 3, 7),
    "5": (0, 7),
    "6": (0, 4, 7, 9),
    "m6": (0, 3, 7, 9),
    "7": (0, 4, 7, 10),
    "m7": (0, 3, 7, 10),
    "maj7": (0, 4, 7, 11),
    "9": (0, 4, 7, 10, 2),
    "m9": (0, 3, 7, 10, 2),
    "add9": (0, 4, 7, 2),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
    "sus": (0, 5, 7),
    "dim": (0, 3, 6),
    "dim7": (0, 3, 6, 9),
    "m7b5": (0, 3, 6, 10),
    "aug": (0, 4, 8),
}

_FULL_WEIGHT_TONES = 3
_EXTENSION_WEIGHT = 0.5

MIN_SECTION_SECONDS = 4.0
"""Shortest section a key check is made on; shorter ones rank the charts unreliably."""

SILENCE_DB = -70.0
"""A section whose loudest frame is below this level (dBFS RMS) has no notes to check."""


class ChartError(SplitterError):
    """A chord chart is malformed or uses a chord this module does not know."""


class SectionTooShortError(SplitterError):
    """A section is too short for a meaningful key check."""


class NoNotesError(SplitterError):
    """A section has no notes to compare with the charts (for example, it is silent)."""


@dataclass(frozen=True)
class Chart:
    """One line of a chart file."""

    song: str
    tempo: float
    key: str
    chords: Tuple[str, ...]


@dataclass(frozen=True)
class KeyMatch:
    """How well one chart fits a section: a correlation from -1 to 1."""

    song: str
    score: float


def _split_root(text: str, chord: str) -> Tuple[int, str]:
    """Split 'F#m7' into (pitch class of F#, 'm7')."""
    if not text or text[0] not in "ABCDEFG":
        raise ChartError(f"chord {chord!r} does not start with a note name A to G")
    size = 2 if len(text) > 1 and text[1] in "#b" else 1
    return _NOTE_TO_PITCH_CLASS[text[:size]], text[size:]


def chord_tones(chord: str) -> List[Tuple[int, float]]:
    """Return (pitch class, weight) pairs for a chord symbol such as 'Em7' or 'D/F#'.

    Raises:
        ChartError: the root is not a note name or the quality is not in `QUALITIES`.
    """
    symbol = chord.strip()
    body, slash, bass_text = symbol.partition("/")
    root, quality = _split_root(body, symbol)
    if quality not in QUALITIES:
        known = ", ".join(repr(q) if q else "'' (major)" for q in sorted(QUALITIES))
        raise ChartError(
            f"unknown chord quality {quality!r} in chord {symbol!r}. Known qualities: {known}"
        )
    tones = [
        ((root + interval) % 12, 1.0 if index < _FULL_WEIGHT_TONES else _EXTENSION_WEIGHT)
        for index, interval in enumerate(QUALITIES[quality])
    ]
    if slash:
        bass, rest = _split_root(bass_text, symbol)
        if rest:
            raise ChartError(f"bass note of chord {symbol!r} must be a plain note name")
        if bass not in [pitch_class for pitch_class, _ in tones]:
            tones.append((bass, _EXTENSION_WEIGHT))
    return tones


def _standardize(values: "np.ndarray") -> "np.ndarray":
    """Shift to zero mean and scale to unit spread; a flat profile becomes all zeros."""
    import numpy as np

    centered = values - values.mean()
    spread = centered.std()
    if spread < 1e-12:
        return np.zeros_like(centered)
    return centered / spread


def chart_profile(chords: Sequence[str]) -> "np.ndarray":
    """Return the standardized 12-number pitch-class profile of a chord sequence."""
    import numpy as np

    weights = np.zeros(12)
    for chord in chords:
        for pitch_class, weight in chord_tones(chord):
            weights[pitch_class] += weight
    return _standardize(weights)


def parse_charts(text: str, source: str = "chart file") -> List[Chart]:
    """Parse chart-file text.

    Raises:
        ChartError: a line has the wrong number of fields, a bad tempo, a bad
            chord, or a song name that was already used; or there are no songs.
    """
    charts: List[Chart] = []
    seen = set()
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        where = f"{source}, line {number}"
        fields = [field.strip() for field in raw.split("\t")]
        if len(fields) != 4:
            raise ChartError(
                f"{where}: expected 4 tab-separated fields (song, tempo, key, chords), "
                f"found {len(fields)}"
            )
        song, tempo_text, key, chord_text = fields
        if not song:
            raise ChartError(f"{where}: the song name is empty")
        if song in seen:
            raise ChartError(f"{where}: song {song!r} is listed twice")
        try:
            tempo = float(tempo_text)
        except ValueError:
            raise ChartError(f"{where}: tempo {tempo_text!r} is not a number") from None
        if not math.isfinite(tempo) or tempo <= 0:
            raise ChartError(f"{where}: tempo must be a positive number, got {tempo_text!r}")
        chords = tuple(token for token in chord_text.split() if token != "|")
        if not chords:
            raise ChartError(f"{where}: song {song!r} has no chords")
        for chord in chords:
            try:
                chord_tones(chord)
            except ChartError as exc:
                raise ChartError(f"{where}: {exc}") from None
        seen.add(song)
        charts.append(Chart(song=song, tempo=tempo, key=key, chords=chords))
    if not charts:
        raise ChartError(f"{source}: no songs found")
    return charts


def load_charts(path: PathLike) -> List[Chart]:
    """Read and parse a chart file.

    Raises:
        ChartError: the file is missing, not UTF-8 text, or malformed.
    """
    try:
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
    except FileNotFoundError:
        raise ChartError(f"chart file not found: {path}") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise ChartError(f"cannot read chart file {path}: {exc}") from None
    return parse_charts(text, source=os.path.basename(os.fspath(path)))


def section_profile(y: "np.ndarray", sr: int) -> "np.ndarray":
    """Return the standardized pitch-class profile of mono audio.

    The quietest 30 percent of frames are ignored, so pauses and count-ins do
    not dilute the profile.

    Raises:
        SectionTooShortError: the audio is shorter than `MIN_SECTION_SECONDS`.
        NoNotesError: the audio is silent, or no pitch class stands out, so
            every chart would score 0.
    """
    import librosa
    import numpy as np

    from .features import short_signal_warnings_off

    y = np.asarray(y, dtype=np.float32)
    if y.ndim != 1:
        raise ValueError("section_profile needs mono audio")
    if len(y) < MIN_SECTION_SECONDS * sr:
        raise SectionTooShortError(
            f"section is too short for a key check: {len(y) / sr:.1f} s, "
            f"need at least {MIN_SECTION_SECONDS:g} s"
        )
    hop = 2048
    with short_signal_warnings_off():
        rms = librosa.feature.rms(y=y, frame_length=2 * hop, hop_length=hop)[0]
        if rms.size == 0 or float(rms.max()) < 10.0 ** (SILENCE_DB / 20.0):
            raise NoNotesError(f"no notes found: the section is silent (below {SILENCE_DB:g} dBFS)")
        # tuning=0.0: see the note in features.compute_features.
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop, tuning=0.0)
    frames = min(chroma.shape[1], len(rms))
    chroma, rms = chroma[:, :frames], rms[:frames]
    loud = rms > np.percentile(rms, 30)
    if not loud.any():  # constant level, for example a steady tone
        loud = np.ones(frames, dtype=bool)
    profile = _standardize(chroma[:, loud].mean(axis=1).astype(np.float64))
    if not profile.any():
        raise NoNotesError("no notes found: every pitch class is equally strong in the section")
    return profile


def rank_charts(profile: "np.ndarray", charts: Sequence[Chart]) -> List[KeyMatch]:
    """Correlate a section profile with every chart, best match first.

    The score is the Pearson correlation of the two 12-number profiles.
    """
    import numpy as np

    matches = [
        KeyMatch(song=chart.song, score=float(np.dot(profile, chart_profile(chart.chords)) / 12.0))
        for chart in charts
    ]
    return sorted(matches, key=lambda match: match.score, reverse=True)


def check_file(
    path: PathLike,
    charts: Sequence[Chart],
    start: float = 0.0,
    end: Optional[float] = None,
) -> List[KeyMatch]:
    """Rank the charts for the part of an audio file between `start` and `end` seconds.

    Only the section is read from the file.

    Raises:
        SectionTooShortError: the section is shorter than `MIN_SECTION_SECONDS`.
        NoNotesError: the section is silent or no pitch class stands out.
        SplitterError: the range is empty or the file cannot be read.
    """
    from .features import SR, load_mono

    if start < 0 or (end is not None and end <= start):
        raise SplitterError(f"bad section {start}:{end}: need 0 <= start < end")
    if end is not None and end - start < MIN_SECTION_SECONDS:
        raise SectionTooShortError(
            f"section is too short for a key check: {end - start:.1f} s, "
            f"need at least {MIN_SECTION_SECONDS:g} s"
        )
    section = load_mono(path, offset=start, duration=None if end is None else end - start)
    return rank_charts(section_profile(section, SR), charts)

