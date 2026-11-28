"""From features to a proposed cuts file: stretches, names, key checks and notes.

`propose` is what `python3 -m splitter propose` and the demo both run. It
decides nothing for good: every row carries the evidence (costs, runner-up,
key check) so that a person can check it before anything is exported.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple, Union

from . import SplitterError, gaps, keycheck, match
from .features import Features, downsample

PathLike = Union[str, "os.PathLike[str]"]


@dataclass(frozen=True)
class Proposal:
    """One proposed cut.

    Attributes:
        title: the proposed name, or 'Unknown N'.
        start: proposed cut start in seconds (a little before the music).
        end: proposed cut end in seconds (a little after the music).
        label: the matcher's evidence for the stretch of music inside the cut.
        key: the key check, best chart first; None without charts, or when
            the stretch is too short or has no notes to check.
        note: one line of evidence for the cuts file.
    """

    title: str
    start: float
    end: float
    label: match.Label
    key: Optional[Tuple[keycheck.KeyMatch, ...]]
    note: str


@dataclass(frozen=True)
class ProposalSet:
    """Everything `propose` found in one recording."""

    spans: Tuple[gaps.Span, ...]
    found_gaps: Tuple[gaps.Gap, ...]
    proposals: Tuple[Proposal, ...]


def _note(label: match.Label, key: Optional[List[keycheck.KeyMatch]], skipped: str) -> str:
    best = label.candidates[0]
    note = f"best {best.song} (cost {best.cost:.3f})"
    if len(label.candidates) > 1:
        runner_up = label.candidates[1]
        note += f", next {runner_up.song} ({runner_up.cost:.3f})"
    if key is not None:
        note += f"; key check {key[0].song} {key[0].score:+.2f}"
    elif skipped:
        note += f"; key check skipped ({skipped})"
    return note


def _key_check(
    audio_path: PathLike, charts: Sequence[keycheck.Chart], start: float, end: float
) -> Tuple[Optional[List[keycheck.KeyMatch]], str]:
    """(ranking, '') or (None, why the stretch was not checked)."""
    try:
        return keycheck.check_file(audio_path, charts, start, end), ""
    except keycheck.SectionTooShortError:
        return None, f"stretch under {keycheck.MIN_SECTION_SECONDS:g} s"
    except keycheck.NoNotesError:
        return None, "no notes found"


def propose(
    feats: Features,
    references: Sequence[match.Reference],
    audio_path: Optional[PathLike] = None,
    charts: Optional[Sequence[keycheck.Chart]] = None,
    quiet_db: float = gaps.DEFAULT_QUIET_DB,
    min_gap: float = gaps.DEFAULT_MIN_GAP,
    max_cost: float = match.DEFAULT_MAX_COST,
    min_margin: float = match.DEFAULT_MIN_MARGIN,
) -> ProposalSet:
    """Propose a cut, a name and a note for every stretch of music.

    Args:
        feats: features of the recording.
        references: the known songs.
        audio_path: the recording itself, read section by section for the
            key check; needed only with `charts`.
        charts: chord charts; None skips the key check.
        quiet_db: gap threshold relative to the recording's loud level.
        min_gap: shortest pause, in seconds, that separates two songs.
        max_cost: highest alignment cost that still names a song.
        min_margin: smallest lead over the runner-up that still names a song.

    Raises:
        SplitterError: the recording has no music, or charts were given
            without the recording.
    """
    if charts is not None and audio_path is None:
        raise SplitterError("the key check needs the recording itself")
    spans = gaps.music_spans(feats.rms, quiet_db=quiet_db, min_gap=min_gap)
    if not spans:
        raise SplitterError("no music found in the recording (is it silent?)")
    found = gaps.gaps_between(spans, feats.rms)
    cuts = gaps.cut_times(spans, found, feats.duration)
    labels = match.label_spans(
        downsample(feats.chroma), [(s.start, s.end) for s in spans], references, max_cost, min_margin
    )
    proposals: List[Proposal] = []
    for label, (start, end) in zip(labels, cuts):
        key, skipped = None, ""
        if charts is not None and audio_path is not None:
            key, skipped = _key_check(audio_path, charts, label.start, label.end)
        proposals.append(
            Proposal(
                title=label.title,
                start=start,
                end=end,
                label=label,
                key=None if key is None else tuple(key),
                note=_note(label, key, skipped),
            )
        )
    return ProposalSet(spans=tuple(spans), found_gaps=tuple(found), proposals=tuple(proposals))
