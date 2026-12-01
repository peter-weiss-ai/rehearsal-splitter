"""Song identification: compare a take's chroma with reference recordings.

Two views of the same question, "which song is this?":

* `align` and `rank_takes` line up a whole reference song against a take with
  subsequence dynamic time warping (DTW). The result is one cost per
  reference and the place in the take where the song sits. Tempo may differ
  from the reference by up to a factor of two.
* `timeline` gives a coarse picture over time: for every 20 seconds of the
  take, which reference it resembles most, and by how much.

Neither view decides anything on its own. `label_spans` turns the costs into
a proposal and says "Unknown" when the evidence is thin, so that a person
looks at it.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from . import SplitterError
from .features import MATCH_RATE, downsample, features

PathLike = Union[str, "os.PathLike[str]"]

AUDIO_SUFFIXES: Tuple[str, ...] = (".wav", ".flac", ".ogg", ".aiff", ".aif", ".mp3")

# With fewer takes than this there is no meaningful spread across takes, so
# costs are standardized across songs within each take instead.
MIN_TAKES_FOR_PER_SONG_Z = 3

# Defaults of the labeling rule in `label_spans`. They were set on the
# synthetic demo and are parameters, not constants of nature.
DEFAULT_MAX_COST = 0.12
DEFAULT_MIN_MARGIN = 0.03

TIMELINE_BASELINE_PERCENTILE = 20.0

_SMALL = 1e-9


@dataclass(frozen=True)
class Reference:
    """A known recording of one song, as downsampled chroma of shape (12, frames)."""

    song: str
    chroma: np.ndarray


@dataclass(frozen=True)
class Alignment:
    """Where the shorter sequence sits inside the longer one.

    Attributes:
        cost: mean cosine distance along the warping path; 0 is identical.
        start: start of the match in seconds, on the longer sequence's clock.
        end: end of the match in seconds, on the longer sequence's clock.
    """

    cost: float
    start: float
    end: float


@dataclass(frozen=True)
class Candidate:
    """One song's score for one take.

    Attributes:
        song: the reference song.
        cost: lowest alignment cost among the references of the song (lower is better).
        z: the cost standardized as described in `standardize_costs` (lower is better).
        start: where the song sits in the take, in seconds.
        end: where it ends, in seconds.
    """

    song: str
    cost: float
    z: float
    start: float
    end: float


@dataclass(frozen=True)
class Label:
    """A proposed name for one stretch of music.

    Attributes:
        start: start of the stretch in seconds.
        end: end of the stretch in seconds.
        title: the best-matching song, or 'Unknown N' when the match is weak.
        confident: True when the best cost is low and clearly ahead of the runner-up.
        candidates: every song's score for this stretch, best first.
    """

    start: float
    end: float
    title: str
    confident: bool
    candidates: Tuple[Candidate, ...]


@dataclass(frozen=True)
class TimelineRow:
    """What one window of a take sounds like.

    Attributes:
        start: window start in seconds.
        song: the best-scoring song in this window.
        z: how far its similarity is above its own baseline, in units of
            the spread of all scores (higher is better; see `timeline`).
        runner_up: the second-best song, or None when there is only one.
        runner_up_z: the same measure for the runner-up, or None.
        level_db: loudness of the window relative to the loudest frame of the take.
    """

    start: float
    song: str
    z: float
    runner_up: Optional[str]
    runner_up_z: Optional[float]
    level_db: float


def _check_chroma(chroma: np.ndarray, what: str) -> np.ndarray:
    chroma = np.asarray(chroma, dtype=np.float64)
    if chroma.ndim != 2 or chroma.shape[0] != 12 or chroma.shape[1] == 0:
        raise SplitterError(f"{what} has no usable audio (chroma shape {chroma.shape})")
    return chroma


def align(query: np.ndarray, target: np.ndarray) -> Alignment:
    """Find the shorter chroma sequence inside the longer one.

    Uses subsequence DTW over cosine distance. Every step moves forward in
    both sequences by one or two frames, so one sequence may be played up to
    twice as fast as the other, and neither may stall. A step that skips a
    frame counts its cost twice, standing in for the frame it skips;
    otherwise a zig-zag of skipping steps would be cheaper than the diagonal
    and the path would avoid it even when the tempos match.

    Args:
        query: chroma of shape (12, frames), unit-length columns.
        target: chroma of shape (12, frames), unit-length columns.

    Returns:
        The cost and the matched range. The range is given on the clock of
        the longer sequence; if `query` is the longer one, the range refers
        to `query`.
    """
    import librosa

    query = _check_chroma(query, "query")
    target = _check_chroma(target, "target")
    short, long_ = (query, target) if query.shape[1] <= target.shape[1] else (target, query)
    # np.dot rather than the @ operator: with numpy 2.0 on macOS, @ emits spurious
    # floating-point warnings for perfectly finite input.
    distance = 1.0 - np.dot(short.T, long_)
    _, path = librosa.sequence.dtw(
        C=distance,
        subseq=True,
        step_sizes_sigma=np.array([[1, 1], [2, 1], [1, 2]]),
        weights_add=np.zeros(3),
        weights_mul=np.array([1.0, 2.0, 2.0]),
        backtrack=True,
    )
    cost = float(distance[path[:, 0], path[:, 1]].mean())
    first, last = int(path[:, 1].min()), int(path[:, 1].max())
    return Alignment(cost=cost, start=first / MATCH_RATE, end=(last + 1) / MATCH_RATE)


def standardize_costs(costs: np.ndarray) -> np.ndarray:
    """Turn a (takes x songs) cost matrix into z-scores that are always finite.

    Some references match everything a little (a drone, a very common chord
    loop). With three or more takes, each song's costs are therefore
    standardized across the takes: z says how unusually close the match to
    one take is, compared with the other takes.

    With one or two takes that spread does not exist (the standard deviation
    is zero or meaningless), so costs are standardized across the songs within
    each take instead. Where there is still no spread, for example a single
    take and a single reference, z is 0 rather than NaN.
    """
    costs = np.asarray(costs, dtype=np.float64)
    if costs.ndim != 2:
        raise ValueError("costs must be a (takes x songs) matrix")
    axis = 0 if costs.shape[0] >= MIN_TAKES_FOR_PER_SONG_Z else 1
    centered = costs - costs.mean(axis=axis, keepdims=True)
    spread = costs.std(axis=axis, keepdims=True)
    usable = spread > _SMALL
    return np.where(usable, centered / np.where(usable, spread, 1.0), 0.0)


def song_names(references: Sequence[Reference]) -> List[str]:
    """Return the distinct song names of a reference list, in first-seen order."""
    names: List[str] = []
    for reference in references:
        if reference.song not in names:
            names.append(reference.song)
    return names


def _best_per_song(chroma: np.ndarray, references: Sequence[Reference]) -> Dict[str, Alignment]:
    """Align every reference with a take and keep each song's best alignment."""
    best: Dict[str, Alignment] = {}
    for reference in references:
        result = align(reference.chroma, chroma)
        if reference.chroma.shape[1] > chroma.shape[1]:
            # The take is the shorter one: the match covers all of it.
            result = Alignment(result.cost, 0.0, chroma.shape[1] / MATCH_RATE)
        if reference.song not in best or result.cost < best[reference.song].cost:
            best[reference.song] = result
    return best


def rank_takes(
    takes: Sequence[np.ndarray], references: Sequence[Reference]
) -> List[List[Candidate]]:
    """Score every reference song against every take.

    Args:
        takes: downsampled chroma of each take, shape (12, frames).
        references: the known songs; several references may share a song name.

    Returns:
        One list per take, best candidate first (lowest z, then lowest cost).

    Raises:
        SplitterError: there are no references, or a take is empty.
    """
    if not references:
        raise SplitterError("no reference recordings to compare with")
    names = song_names(references)
    alignments = [_best_per_song(_check_chroma(take, "take"), references) for take in takes]
    if not alignments:
        return []
    costs = np.array([[per_song[name].cost for name in names] for per_song in alignments])
    z = standardize_costs(costs)
    ranked: List[List[Candidate]] = []
    for row, per_song in enumerate(alignments):
        candidates = [
            Candidate(
                song=name,
                cost=float(costs[row, col]),
                z=float(z[row, col]),
                start=per_song[name].start,
                end=per_song[name].end,
            )
            for col, name in enumerate(names)
        ]
        ranked.append(sorted(candidates, key=lambda c: (c.z, c.cost)))
    return ranked


def section(chroma: np.ndarray, start: float, end: Optional[float]) -> np.ndarray:
    """Cut downsampled chroma to the range `start`..`end` seconds.

    Raises:
        SplitterError: the range is empty or lies outside the recording.
    """
    total = chroma.shape[1] / MATCH_RATE
    stop = total if end is None else end
    if start < 0 or stop <= start:
        raise SplitterError(f"bad section {start}:{end}: need 0 <= start < end")
    first, last = int(start * MATCH_RATE), int(np.ceil(stop * MATCH_RATE))
    piece = chroma[:, first:last]
    if piece.shape[1] == 0:
        raise SplitterError(
            f"section {start}:{end} lies outside the recording ({total:.1f} s long)"
        )
    return piece


def label_spans(
    chroma: np.ndarray,
    spans: Sequence[Tuple[float, float]],
    references: Sequence[Reference],
    max_cost: float = DEFAULT_MAX_COST,
    min_margin: float = DEFAULT_MIN_MARGIN,
) -> List[Label]:
    """Propose a song name for each stretch of music.

    A stretch gets a song's name only if that song's cost is at most
    `max_cost` and beats the runner-up by at least `min_margin`. Anything else
    is called 'Unknown N', with the candidates attached, so that nothing is
    named by elimination.

    Args:
        chroma: downsampled chroma of the whole take.
        spans: (start, end) of each stretch in seconds.
        references: the known songs.
        max_cost: highest alignment cost that still counts as a match.
        min_margin: smallest lead over the second-best song.
    """
    labels: List[Label] = []
    unknown = 0
    for start, end in spans:
        candidates = rank_takes([section(chroma, start, end)], references)[0]
        candidates = sorted(candidates, key=lambda c: c.cost)
        best = candidates[0]
        lead = candidates[1].cost - best.cost if len(candidates) > 1 else float("inf")
        confident = best.cost <= max_cost and lead >= min_margin
        if confident:
            title = best.song
        else:
            unknown += 1
            title = f"Unknown {unknown}"
        labels.append(Label(float(start), float(end), title, confident, tuple(candidates)))
    return labels


def similarity_scores(
    chroma: np.ndarray,
    references: Sequence[Reference],
    block_frames: int = 1600,
    overlap_frames: int = 40,
) -> Tuple[List[str], np.ndarray]:
    """Score how much each frame of a take resembles each song.

    For every reference the frame-by-frame similarity matrix is smoothed along
    diagonals (tempo ratios 0.8 to 1.25), which keeps runs of frames that
    match in order and suppresses isolated hits. A frame's score for a song is
    the best value in its row. The take is processed in blocks of about ten
    minutes to bound memory.

    Returns:
        (song names, scores of shape (songs, frames)).
    """
    import librosa

    if not references:
        raise SplitterError("no reference recordings to compare with")
    chroma = _check_chroma(chroma, "take")
    names = song_names(references)
    frames = chroma.shape[1]
    scores = np.zeros((len(names), frames))
    for reference in references:
        row = names.index(reference.song)
        for start in range(0, frames, block_frames):
            lo = max(0, start - overlap_frames)
            hi = min(frames, start + block_frames + overlap_frames)
            similarity = np.dot(chroma[:, lo:hi].T, reference.chroma)  # see the note in align
            enhanced = librosa.segment.path_enhance(
                similarity,
                13,
                window="hann",
                n_filters=5,
                min_ratio=0.8,
                max_ratio=1.25,
                zero_mean=False,
            )
            best = enhanced.max(axis=1)[start - lo : start - lo + block_frames]
            stop = start + len(best)
            scores[row, start:stop] = np.maximum(scores[row, start:stop], best)
    return names, scores


def timeline(
    chroma: np.ndarray,
    rms: np.ndarray,
    references: Sequence[Reference],
    window_s: float = 20.0,
) -> List[TimelineRow]:
    """Summarize, window by window, which song a take sounds like.

    Some references resemble everything a little (common chords), so raw
    scores are not compared directly. Each song's baseline is its own 20th
    percentile over the take, which is how much it resembles music that is
    not that song; the unit is the spread of all scores together. A song
    therefore stands out even when it fills most of the take, and a song
    whose scores barely vary cannot win on noise. A steady run of one song
    well ahead of the runner-up is a solid hint; flip-flopping between songs
    means the timeline cannot tell.

    Args:
        chroma: downsampled chroma of the take.
        rms: frame loudness of the take from `features` (not downsampled).
        references: the known songs.
        window_s: window length in seconds.
    """
    if window_s <= 0:
        raise SplitterError("window length must be positive")
    names, scores = similarity_scores(chroma, references)
    center = np.percentile(scores, TIMELINE_BASELINE_PERCENTILE, axis=1, keepdims=True)
    spread = float(scores.std())
    z = (scores - center) / (spread if spread > _SMALL else 1.0)

    rms = np.asarray(rms, dtype=np.float64)
    loudest = float(rms.max()) if rms.size else 0.0
    per_window = max(1, int(round(window_s * MATCH_RATE)))
    ratio = max(1, int(round(len(rms) / max(1, scores.shape[1]))))
    rows: List[TimelineRow] = []
    for first in range(0, scores.shape[1], per_window):
        means = z[:, first : first + per_window].mean(axis=1)
        order = np.argsort(means)[::-1]
        level = rms[first * ratio : (first + per_window) * ratio]
        if level.size and loudest > 0:
            level_db = 20.0 * np.log10(max(float(level.mean()), 1e-6 * loudest) / loudest)
        else:
            level_db = -120.0
        second = order[1] if len(order) > 1 else None
        rows.append(
            TimelineRow(
                start=first / MATCH_RATE,
                song=names[order[0]],
                z=float(means[order[0]]),
                runner_up=None if second is None else names[second],
                runner_up_z=None if second is None else float(means[second]),
                level_db=float(level_db),
            )
        )
    return rows


def reference_song(path: PathLike) -> str:
    """Return the song name of a reference file: the file stem up to a double underscore.

    'Song name__2.wav' and 'Song name.wav' are two references for 'Song name'.
    """
    return Path(path).stem.split("__")[0].strip()


def load_references(folder: PathLike, cache_dir: Optional[PathLike] = None) -> List[Reference]:
    """Load every audio file in a folder as a reference.

    Raises:
        SplitterError: the folder is missing or holds no audio files.
    """
    root = Path(folder)
    if not root.is_dir():
        raise SplitterError(f"reference folder not found: {folder}")
    files = sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_SUFFIXES)
    if not files:
        raise SplitterError(
            f"no audio files in reference folder {folder} "
            f"(looked for {', '.join(AUDIO_SUFFIXES)})"
        )
    return [
        Reference(song=reference_song(path), chroma=downsample(features(path, cache_dir).chroma))
        for path in files
    ]
