"""Square SVG covers for a recording set, in five generative styles.

A cover is drawn from a title, an artist and a date line that the user gives,
in one of these styles:

* tiles: a grid of squares, each holding a quarter circle, a half circle, a
  triangle or a disc;
* bands: gradient bands across the cover at an angle;
* rings: dashed concentric rings around a point;
* type: the title set large, under rows of the artist's name in outline;
* waveform: one bar per slice of a recording, as tall as that slice is loud.

The same text, style, seed and audio give the same SVG, byte for byte. A
small log remembers the style of each cover made, and the rotation never
gives a cover the style of the one before it.

Plain Python only. The waveform reads 8, 16, 24 and 32-bit PCM WAV files
with the `wave` module, and other formats through soundfile when it is
installed. All user text is XML-escaped, and fonts are named by generic
family only (sans-serif, serif, monospace), so the SVG refers to nothing
outside itself. A PNG copy is made only if cairosvg can be imported or
rsvg-convert is on the PATH.
"""
from __future__ import annotations

import array
import hashlib
import itertools
import json
import math
import operator
import os
import random
import shutil
import subprocess
import sys
import unicodedata
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
from xml.sax.saxutils import escape

from . import SplitterError
from .atomic import atomic_open

PathLike = Union[str, "os.PathLike[str]"]

STYLES: Tuple[str, ...] = ("tiles", "bands", "rings", "type", "waveform")
"""Every cover style, in rotation order."""

AUDIO_STYLES: Tuple[str, ...] = ("waveform",)
"""Styles drawn from a recording; the rotation offers them only when one is given."""

DEFAULT_TITLE = "Rehearsal"
DEFAULT_ARTIST = "The Demo Band"

MAX_SEED = 1_000_000
"""Largest seed (the same limit as the demo's)."""

TITLE_LIMIT, ARTIST_LIMIT, DATE_LIMIT = 120, 80, 40
"""Longest title, artist and date line, in characters."""

SIZE = 1000
"""Width and height of the SVG canvas, in user units."""

MARGIN = 70
"""Space kept clear on the left and right of the text."""

BARS = 90
"""Bars in the waveform style: the recording is cut into this many slices."""

RANGE_DB = 40.0
"""Loudness range of the waveform: a slice this far below the loudest is drawn as a dot."""

MAX_LOG_ENTRIES = 50
"""Covers the log remembers; older entries are dropped."""

PNG_SIZE = 1500
MIN_PNG_SIZE, MAX_PNG_SIZE = 64, 6000
PNG_TIMEOUT = 120.0
"""Seconds rsvg-convert may take before it is stopped."""

GENERIC_FONTS = ("sans-serif", "serif", "monospace")

_MAX_SAMPLES_PER_SLICE = 48_000
"""Samples summed per slice. Longer slices use every k-th sample (k coprime with the channel count)."""

_READ_FRAMES = 1 << 16
"""Frames read from an audio file at a time."""


@dataclass(frozen=True)
class Palette:
    """Colours of one cover.

    Attributes:
        name: a short name, shown in the command's output.
        background: canvas and text-panel colour.
        colours: four colours for the artwork.
        ink: text colour; at least 4.5:1 contrast with `background`.
    """

    name: str
    background: str
    colours: Tuple[str, str, str, str]
    ink: str


PALETTES: Tuple[Palette, ...] = (
    Palette("harbor", "#0f2a3d", ("#1f5f7a", "#3e9fb0", "#9fd3c7", "#e9c46a"), "#f4efe6"),
    Palette("moss", "#1c261d", ("#3d5a3a", "#7a9a5a", "#c6d6a0", "#e9dfc4"), "#f3f0e4"),
    Palette("slate", "#24272d", ("#434a55", "#77808c", "#e2c044", "#d9d4c7"), "#f0eee8"),
    Palette("paper", "#f5f0e6", ("#d9c7a7", "#a63d40", "#2f5d62", "#1f2a2e"), "#1b1f22"),
    Palette("sky", "#eaf2f8", ("#a9c9e2", "#5b8fbd", "#2b507a", "#f2c14e"), "#13263b"),
    Palette("rose", "#fbf1ee", ("#efb8b0", "#d0605a", "#7a2e35", "#3b6e6a"), "#2a1416"),
    Palette("night", "#111418", ("#2a3a4a", "#4f7cac", "#c0d6df", "#e6e6e1"), "#f2f2ee"),
    Palette("mono", "#f3f3f1", ("#d4d4d0", "#9a9a95", "#55554f", "#1e1e1c"), "#121212"),
)


@dataclass(frozen=True)
class CoverText:
    """The words on a cover, already cleaned by `cover_text`."""

    title: str
    artist: str
    date: str


@dataclass(frozen=True)
class Envelope:
    """Loudness of a recording, slice by slice.

    Attributes:
        levels: RMS of each slice, where 1.0 is a full-scale square wave.
        duration: length of the recording in seconds.
        source: the file's name, without its folder.
    """

    levels: Tuple[float, ...]
    duration: float
    source: str


@dataclass(frozen=True)
class Cover:
    """A rendered cover.

    Attributes:
        svg: the SVG document.
        style: its style.
        seed: the seed it was drawn with.
        palette: the palette's name.
        heights: waveform bar heights from 0 to 1, empty for the other styles.
    """

    svg: str
    style: str
    seed: int
    palette: str
    heights: Tuple[float, ...]


@dataclass(frozen=True)
class Plan:
    """What `plan_cover` decided.

    Attributes:
        style: the style to draw.
        seed: the seed to draw it with.
        reason: why this style, in a few words.
        entries: the log as it should be after this cover.
        changed: False when the log stays as it was.
        repeats_previous: the style was chosen by hand and is the same as the
            previous cover's.
    """

    style: str
    seed: int
    reason: str
    entries: Tuple[Dict[str, Any], ...]
    changed: bool
    repeats_previous: bool


@dataclass(frozen=True)
class MadeCover:
    """What `make_cover` wrote.

    Attributes:
        path: the SVG file.
        cover: the rendered cover.
        reason: why this style.
        envelope: the loudness the waveform was drawn from, or None.
        logged: number of covers in the log afterwards, or None without a log.
        repeats_previous: see `Plan`.
        png: the PNG file, or None if none was asked for or none could be made.
        png_tool: the rasterizer used, or None.
    """

    path: str
    cover: Cover
    reason: str
    envelope: Optional[Envelope]
    logged: Optional[int]
    repeats_previous: bool
    png: Optional[str]
    png_tool: Optional[str]


# --- text ------------------------------------------------------------------


def clean_text(value: str, what: str, limit: int) -> str:
    """Return `value` fit for a cover: one line, no control characters, NFC.

    Tabs and line breaks become spaces, runs of spaces become one, and
    characters that XML cannot hold (control characters, lone surrogates,
    U+FFFE and U+FFFF) are removed.

    Raises:
        SplitterError: the cleaned text is longer than `limit` characters.
    """
    kept = []
    for ch in str(value):
        if ch.isspace():
            kept.append(" ")
        elif unicodedata.category(ch) in ("Cc", "Cs") or ch in ("\ufffe", "\uffff"):
            continue
        else:
            kept.append(ch)
    text = unicodedata.normalize("NFC", " ".join("".join(kept).split()))
    if len(text) > limit:
        raise SplitterError(f"the {what} is {len(text)} characters long; the limit is {limit}")
    return text


def cover_text(title: str = DEFAULT_TITLE, artist: str = DEFAULT_ARTIST, date: str = "") -> CoverText:
    """Clean and check the three lines of a cover. Only the title is required.

    Raises:
        SplitterError: the title is empty, or a line is too long.
    """
    text = CoverText(
        title=clean_text(title, "title", TITLE_LIMIT),
        artist=clean_text(artist, "artist", ARTIST_LIMIT),
        date=clean_text(date, "date", DATE_LIMIT),
    )
    if not text.title:
        raise SplitterError("the title is empty; give the cover a title")
    return text


def _esc(text: str) -> str:
    """Escape text for XML element content and attribute values."""
    return escape(text, {'"': "&quot;", "'": "&apos;"})


_NARROW = frozenset("ijlI.,:;'!|ft()[]{}`")
_WIDE = frozenset("mwMW@%")


def em_width(text: str, monospace: bool = False) -> float:
    """Estimated width of `text` in ems, for a bold sans-serif or a monospace font.

    The estimate errs on the wide side (it is close to DejaVu Sans Bold,
    which is wider than most system fonts), so text laid out with it fits.
    """
    total = 0.0
    for ch in text:
        if unicodedata.combining(ch):
            continue
        if unicodedata.east_asian_width(ch) in ("W", "F"):
            total += 1.05
        elif monospace:
            total += 0.62
        elif ch == " ":
            total += 0.35
        elif ch in _NARROW:
            total += 0.42
        elif ch in _WIDE:
            total += 1.0
        elif ch.isupper():
            total += 0.8
        else:  # lower-case letters, digits and the rest
            total += 0.7
    return total


def _wrap(words: Sequence[str], limit_em: float) -> List[str]:
    """Greedy word wrap; a word wider than the limit gets a line of its own."""
    lines: List[str] = []
    current = ""
    for word in words:
        trial = f"{current} {word}" if current else word
        if current and em_width(trial) > limit_em:
            lines.append(current)
            current = word
        else:
            current = trial
    if current:
        lines.append(current)
    return lines


def _ellipsize(line: str, limit_em: float) -> str:
    """Shorten `line` until it and a trailing ellipsis fit in `limit_em`."""
    while line and em_width(line.rstrip() + " …") > limit_em:
        line = line[:-1]
    return (line.rstrip() + " …").strip()


def _balanced(words: Sequence[str], count: int) -> List[str]:
    """Split `words` into `count` lines so that the widest line is as narrow as possible."""
    space = em_width(" ")
    ends = [0.0]  # ends[i]: width of the first i words, each followed by a space
    for word in words:
        ends.append(ends[-1] + em_width(word) + space)
    best: Optional[Tuple[float, Tuple[int, ...]]] = None
    for breaks in itertools.combinations(range(1, len(words)), count - 1):
        bounds = (0,) + breaks + (len(words),)
        widest = max(ends[b] - ends[a] - space for a, b in zip(bounds, bounds[1:]))
        if best is None or widest < best[0]:
            best = (widest, bounds)
    assert best is not None
    bounds = best[1]
    return [" ".join(words[a:b]) for a, b in zip(bounds, bounds[1:])]


_LARGE_ENOUGH = 0.72
"""A layout whose font is at least this share of the largest size is not split further."""


def _size(value: float) -> float:
    """A font size rounded down to one decimal, as it is written, so text never grows past its width."""
    return math.floor(value * 10.0) / 10.0


def fit_lines(
    text: str, width: float, max_size: float, min_size: float, max_lines: int
) -> Tuple[List[str], float]:
    """Break `text` into at most `max_lines` lines that fit `width`, in a large font.

    One line is tried first, then two, and so on, each with breaks that make
    the lines as even as possible. The first layout whose font size reaches
    72% of `max_size` is used; otherwise the one with the largest font. If
    even that is below `min_size`, the text is wrapped at `min_size` and the
    last line ends in an ellipsis; a single word too wide for a line shrinks
    the size below `min_size`.

    Returns:
        The lines and the font size.
    """
    words = text.split()
    if not words:
        return [], float(max_size)
    options: List[Tuple[List[str], float]] = []
    for count in range(1, min(max_lines, len(words)) + 1):
        lines = _balanced(words, count)
        # A line of only combining marks has no width; it gets the largest size.
        widest = max(max(em_width(line) for line in lines), 1e-9)
        size = _size(min(float(max_size), width / widest))
        if size >= _LARGE_ENOUGH * max_size:
            return lines, size
        options.append((lines, size))
    lines, size = max(options, key=lambda option: option[1])
    if size >= min_size:
        return lines, size
    lines = _wrap(words, width / min_size)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = _ellipsize(lines[-1], width / min_size)
    widest = max(em_width(line) for line in lines)
    return lines, _size(min(float(min_size), width / widest))


# --- SVG helpers -----------------------------------------------------------


def _n(value: float) -> str:
    """A coordinate with at most one decimal: 12.0 -> '12', 3.14159 -> '3.1'."""
    text = f"{value:.1f}"
    if text.endswith(".0"):
        text = text[:-2]
    return "0" if text == "-0" else text


def _text(
    x: float,
    y: float,
    content: str,
    size: float,
    fill: str,
    family: str = "sans-serif",
    weight: str = "bold",
    anchor: str = "start",
    extra: str = "",
) -> str:
    return (
        f'<text x="{_n(x)}" y="{_n(y)}" font-family="{family}" font-size="{_n(size)}" '
        f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}"{extra}>{_esc(content)}</text>'
    )


def _caption(text: CoverText, palette: Palette, accent: str) -> Tuple[List[str], float]:
    """The text panel at the bottom of a cover: its elements and its height."""
    width = SIZE - 2 * MARGIN
    lines, size = fit_lines(text.title, width, 84, 40, 3)
    rows: List[Tuple[float, str, float, str, str]] = []  # (offset, text, size, family, weight)
    y = 64.0
    for index, line in enumerate(lines):
        y += size * (0.9 if index == 0 else 1.08)
        rows.append((y, line, size, "sans-serif", "bold"))
    if text.artist:
        (artist,), artist_size = fit_lines(text.artist, width, 40, 16, 1)
        y += 18 + artist_size
        rows.append((y, artist, artist_size, "sans-serif", "normal"))
    if text.date:
        date_size = _size(min(30.0, width / max(em_width(text.date, monospace=True), 1.0)))
        y += 12 + date_size
        rows.append((y, text.date, date_size, "monospace", "normal"))
    height = y + 56
    top = SIZE - height
    elements = [
        f'<rect x="0" y="{_n(top)}" width="{SIZE}" height="{_n(height)}" fill="{palette.background}"/>',
        f'<rect x="0" y="{_n(top)}" width="{SIZE}" height="8" fill="{accent}"/>',
    ]
    for offset, line, line_size, family, weight in rows:
        elements.append(_text(MARGIN, top + offset, line, line_size, palette.ink, family, weight))
    return elements, height


# --- styles ----------------------------------------------------------------


def _tiles(rng: random.Random, palette: Palette, art_height: float) -> Tuple[List[str], List[str]]:
    """A grid of squares, each with one shape. Uses no trigonometry, so it is exact everywhere."""
    across = rng.choice((4, 5, 8, 10))
    cell = SIZE // across
    rows = -(-int(math.ceil(art_height)) // cell)
    colours = list(palette.colours) + [palette.background]
    body: List[str] = []
    for row in range(rows):
        for column in range(across):
            x, y = column * cell, row * cell
            base = rng.choice(colours)
            fore = rng.choice([colour for colour in colours if colour != base])
            body.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{base}"/>')
            kind = rng.choice(("quarter", "quarter", "half", "triangle", "disc"))
            corners = ((x, y), (x + cell, y), (x + cell, y + cell), (x, y + cell))
            turn = rng.randrange(4)
            if kind == "quarter":
                # Centre on a corner; the arc runs clockwise between the two neighbouring corners.
                cx, cy = corners[turn]
                ax, ay = corners[(turn + 1) % 4]
                bx, by = corners[(turn + 3) % 4]
                body.append(
                    f'<path d="M{cx} {cy}L{ax} {ay}A{cell} {cell} 0 0 1 {bx} {by}Z" fill="{fore}"/>'
                )
            elif kind == "half":
                # A half disc on one side, bulging into the square.
                ax, ay = corners[turn]
                bx, by = corners[(turn + 1) % 4]
                half = cell / 2
                body.append(
                    f'<path d="M{ax} {ay}A{_n(half)} {_n(half)} 0 0 0 {bx} {by}Z" fill="{fore}"/>'
                )
            elif kind == "triangle":
                kept = (corners[turn], corners[(turn + 1) % 4], corners[(turn + 2) % 4])
                points = " ".join(f"{px},{py}" for px, py in kept)
                body.append(f'<polygon points="{points}" fill="{fore}"/>')
            else:
                radius = cell * rng.choice((0.25, 0.35, 0.45))
                middle_x, middle_y = _n(x + cell / 2), _n(y + cell / 2)
                body.append(f'<circle cx="{middle_x}" cy="{middle_y}" r="{_n(radius)}" fill="{fore}"/>')
    return [], body


def _bands(rng: random.Random, palette: Palette, art_height: float) -> Tuple[List[str], List[str]]:
    """Gradient bands, turned by up to 30 degrees, with an optional disc in front."""
    count = rng.randint(8, 12)
    angle = rng.choice((-30, -18, -8, 0, 8, 18, 30))
    weights = [rng.uniform(0.6, 1.6) for _ in range(count)]
    total = sum(weights)
    colours = list(palette.colours) + [palette.background]
    # Turned about the middle of the artwork, bands spanning 280 units beyond its
    # top and bottom, and 400 beyond its sides, still cover it at 30 degrees.
    centre = art_height / 2
    first_y, span = -280.0, art_height + 560.0
    defs: List[str] = []
    bands: List[str] = []
    y = first_y
    previous = None
    for index, weight in enumerate(weights):
        height = weight / total * span
        first = rng.choice([colour for colour in colours if colour != previous])
        second = rng.choice([colour for colour in colours if colour != first])
        previous = second
        defs.append(
            f'<linearGradient id="band{index}" x1="0" y1="0" x2="1" y2="0">'
            f'<stop offset="0" stop-color="{first}"/><stop offset="1" stop-color="{second}"/>'
            "</linearGradient>"
        )
        # One unit of overlap hides hairline seams between neighbouring bands.
        bands.append(
            f'<rect x="-400" y="{_n(y)}" width="1800" height="{_n(height + 1)}" fill="url(#band{index})"/>'
        )
        y += height
    body = [f'<g transform="rotate({angle} 500 {_n(centre)})">'] + bands + ["</g>"]
    if rng.random() < 0.6:
        radius = rng.uniform(90, 200)
        cx = rng.uniform(MARGIN + radius, SIZE - MARGIN - radius)
        cy = rng.uniform(80 + radius, max(80 + radius, art_height - 40 - radius))
        body.append(
            f'<circle cx="{_n(cx)}" cy="{_n(cy)}" r="{_n(radius)}" fill="{rng.choice(colours)}" '
            'fill-opacity="0.92"/>'
        )
    return defs, body


def _rings(rng: random.Random, palette: Palette, art_height: float) -> Tuple[List[str], List[str]]:
    """Concentric rings of varying width, dashed and turned at random."""
    cx = rng.uniform(220, 780)
    cy = rng.uniform(160, max(160.0, art_height - 160))
    farthest = max((cx - x) ** 2 + (cy - y) ** 2 for x in (0, SIZE) for y in (0, SIZE))
    radius = rng.uniform(16, 48)
    body: List[str] = []
    while radius * radius < farthest:
        width = rng.uniform(6, 36)
        colour = rng.choice(palette.colours)
        attributes = f'fill="none" stroke="{colour}" stroke-width="{_n(width)}"'
        if rng.random() < 0.7:
            attributes += f' stroke-dasharray="{_n(rng.uniform(20, 320))} {_n(rng.uniform(8, 90))}"'
        turn = _n(rng.uniform(0, 360))
        body.append(
            f'<circle cx="{_n(cx)}" cy="{_n(cy)}" r="{_n(radius)}" {attributes} '
            f'transform="rotate({turn} {_n(cx)} {_n(cy)})"/>'
        )
        radius += width + rng.uniform(4, 28)
    return [], body


def _type(rng: random.Random, palette: Palette, text: CoverText) -> Tuple[List[str], List[str]]:
    """The title set large at the bottom, rows of outlined text above it, artist and date on top."""
    width = SIZE - 2 * MARGIN
    family = rng.choice(("sans-serif", "serif"))
    accent = rng.choice(palette.colours)
    body: List[str] = []
    top_y = 110.0
    if text.artist:
        (artist,), artist_size = fit_lines(text.artist, width, 40, 16, 1)
        body.append(_text(MARGIN, top_y, artist, artist_size, palette.ink))
        top_y += 46
    if text.date:
        date_size = _size(min(28.0, width / max(em_width(text.date, monospace=True), 1.0)))
        body.append(_text(MARGIN, top_y, text.date, date_size, palette.ink, "monospace", "normal"))
    lines, size = fit_lines(text.title, width, 200, 56, 4)
    baseline = SIZE - 90.0
    # The title block (cap height 0.8, line spacing 1.02) must stay below y = 250,
    # clear of the artist, the date and the accent bar above it.
    size = min(size, _size((baseline - 250.0) / ((len(lines) - 1) * 1.02 + 0.8)))
    title_top = baseline - (len(lines) - 1) * size * 1.02 - size * 0.8
    for index, line in enumerate(lines):
        y = baseline - (len(lines) - 1 - index) * size * 1.02
        body.append(_text(MARGIN, y, line, size, palette.ink, family))
    body.append(f'<rect x="{MARGIN}" y="{_n(title_top - 44)}" width="150" height="12" fill="{accent}"/>')
    unit = (text.artist or text.title)[:40]
    pattern_size = 64.0
    repeats = min(40, int(1600 / max(em_width(unit + " · ") * pattern_size, 1.0)) + 2)
    row_text = " · ".join([unit] * repeats)
    rows: List[str] = []
    y = 230.0
    while y + 20 < title_top - 70:
        rows.append(
            _text(
                -rng.uniform(0, 320),
                y,
                row_text,
                pattern_size,
                "none",
                extra=f' stroke="{rng.choice(palette.colours)}" stroke-width="1.6" stroke-opacity="0.75"',
            )
        )
        y += 84
    return [], rows + body


def bar_heights(levels: Sequence[float], range_db: float = RANGE_DB) -> List[float]:
    """Map slice loudness to bar heights from 0 to 1 on a decibel scale.

    The loudest slice gets 1. A slice `range_db` or more below it, or a
    silent one, gets 0. A silent recording gives all zeros.
    """
    if range_db <= 0:
        raise ValueError("range_db must be positive")
    decibels = [20.0 * math.log10(level) if level > 0 else -math.inf for level in levels]
    top = max(decibels, default=-math.inf)
    if top == -math.inf:
        return [0.0 for _ in decibels]
    return [
        max(0.0, min(1.0, (db - top + range_db) / range_db)) if db > -math.inf else 0.0 for db in decibels
    ]


def _waveform(
    rng: random.Random, palette: Palette, art_height: float, heights: Sequence[float]
) -> Tuple[List[str], List[str]]:
    """Mirrored bars along a centre line, one per slice of the recording."""
    first = rng.randrange(4)
    second = (first + 1 + rng.randrange(3)) % 4
    defs = [
        f'<linearGradient id="wave" gradientUnits="userSpaceOnUse" x1="{MARGIN}" y1="0" '
        f'x2="{SIZE - MARGIN}" y2="0"><stop offset="0" stop-color="{palette.colours[first]}"/>'
        f'<stop offset="1" stop-color="{palette.colours[second]}"/></linearGradient>'
    ]
    top, bottom = 70.0, art_height - 50.0
    centre = (top + bottom) / 2
    tallest = bottom - top
    step = (SIZE - 2 * MARGIN) / len(heights)
    bar = step * rng.choice((0.5, 0.62, 0.74))
    body = [
        f'<rect x="{MARGIN}" y="{_n(centre - 1)}" width="{SIZE - 2 * MARGIN}" height="2" '
        f'fill="{palette.colours[first]}" fill-opacity="0.5"/>'
    ]
    for index, height in enumerate(heights):
        drawn = bar + height * (tallest - bar)
        x = MARGIN + index * step + (step - bar) / 2
        body.append(
            f'<rect class="bar" x="{_n(x)}" y="{_n(centre - drawn / 2)}" width="{_n(bar)}" '
            f'height="{_n(drawn)}" rx="{_n(bar / 2)}" fill="url(#wave)"/>'
        )
    return defs, body


def _check_style(style: str) -> None:
    if style not in STYLES:
        raise SplitterError(f"unknown cover style {style!r}; choose from {', '.join(STYLES)}")


def _check_seed(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= MAX_SEED:
        raise SplitterError(f"seed must be a whole number from 0 to {MAX_SEED}, got {seed!r}")


def render(style: str, text: CoverText, seed: int, envelope: Optional[Envelope] = None) -> Cover:
    """Draw a cover. The same arguments always give the same SVG.

    Args:
        style: one of `STYLES`.
        text: the words, from `cover_text`.
        seed: 0 to `MAX_SEED`; picks the palette and every random choice.
        envelope: the recording's loudness; required by the waveform style.

    Raises:
        SplitterError: unknown style, bad seed, or a waveform without an envelope.
    """
    _check_style(style)
    _check_seed(seed)
    if style in AUDIO_STYLES and envelope is None:
        raise SplitterError(f"the {style} style needs an audio file")
    rng = random.Random(seed)
    palette = PALETTES[rng.randrange(len(PALETTES))]
    heights: Tuple[float, ...] = ()
    if style == "type":
        defs, body = _type(rng, palette, text)
    else:
        caption, panel = _caption(text, palette, rng.choice(palette.colours))
        art_height = SIZE - panel
        if style == "tiles":
            defs, body = _tiles(rng, palette, art_height)
        elif style == "bands":
            defs, body = _bands(rng, palette, art_height)
        elif style == "rings":
            defs, body = _rings(rng, palette, art_height)
        else:
            assert envelope is not None
            heights = tuple(bar_heights(envelope.levels))
            defs, body = _waveform(rng, palette, art_height, heights)
        body = body + caption
    label = " - ".join(part for part in (text.title, text.artist, text.date) if part)
    about = f"Cover in the {style} style, seed {seed}, palette {palette.name}."
    if envelope is not None and style in AUDIO_STYLES:
        # The limit allows for NFC, which at most triples the length.
        source = clean_text(envelope.source, "file name", 3 * len(envelope.source))
        about += f" Bars show the loudness of {source}, {len(heights)} slices."
    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{SIZE}" height="{SIZE}" '
        f'viewBox="0 0 {SIZE} {SIZE}" role="img" aria-labelledby="cover-title cover-desc">',
        f'<title id="cover-title">{_esc(label)}</title>',
        f'<desc id="cover-desc">{_esc(about)}</desc>',
    ]
    if defs:
        parts.append("<defs>" + "".join(defs) + "</defs>")
    parts.append(f'<rect width="{SIZE}" height="{SIZE}" fill="{palette.background}"/>')
    parts.extend(body)
    parts.append("</svg>")
    return Cover("\n".join(parts) + "\n", style, seed, palette.name, heights)


# --- loudness envelope -----------------------------------------------------


_UNSIGNED_TO_SIGNED = bytes((value + 128) % 256 for value in range(256))
"""Byte table that turns unsigned 8-bit samples (silence is 128) into signed ones."""


def _samples(data: bytes, width: int, little_endian: bool = True) -> Tuple["array.array[int]", float]:
    """Signed integer samples of PCM bytes, and the value of full scale.

    Args:
        data: whole samples, `width` bytes each.
        width: bytes per sample, 1 to 4. 8-bit samples are unsigned, as in WAV.
        little_endian: byte order of 16 and 32-bit samples. 24-bit samples
            are always little-endian (WAV) and keep their top 16 bits, which
            is plenty for a loudness bar.
    """
    if width == 1:
        values = array.array("b")
        values.frombytes(data.translate(_UNSIGNED_TO_SIGNED))
        return values, 128.0
    if width == 3:
        count = len(data) // 3
        high = bytearray(count * 2)
        high[0::2] = data[1 : count * 3 : 3]
        high[1::2] = data[2 : count * 3 : 3]
        values = array.array("h")
        values.frombytes(bytes(high))
        if sys.byteorder != "little":
            values.byteswap()
        return values, 32768.0
    if width == 2:
        values = array.array("h")
        scale = 32768.0
    elif width == 4:
        values = array.array("i" if array.array("i").itemsize == 4 else "l")
        scale = 2147483648.0
    else:
        raise SplitterError(f"{8 * width}-bit samples are not supported; convert the file to 16-bit WAV")
    values.frombytes(data)
    if little_endian != (sys.byteorder == "little"):
        values.byteswap()
    return values, scale


def _levels(
    read: Callable[[int], bytes],
    frames: int,
    channels: int,
    width: int,
    slices: int,
    little_endian: bool = True,
) -> List[float]:
    """RMS level of each of `slices` equal parts of `frames` frames, read through `read`."""
    frame_bytes = channels * width
    levels: List[float] = []
    for index in range(slices):
        start = index * frames // slices
        stop = (index + 1) * frames // slices
        stride = max(1, -(-(stop - start) * channels // _MAX_SAMPLES_PER_SLICE))
        while math.gcd(stride, channels) != 1:
            stride += 1
        total, count = 0, 0
        left = stop - start
        while left > 0:
            data = read(min(left, _READ_FRAMES))
            usable = len(data) - len(data) % frame_bytes
            if usable <= 0:
                left = 0  # the file ends before its header says it does
                break
            left -= usable // frame_bytes
            values, scale = _samples(data[:usable], width, little_endian)
            picked = values[::stride]
            total += sum(map(operator.mul, picked, picked))
            count += len(picked)
        levels.append(math.sqrt(total / count) / scale if count else 0.0)
    return levels


def _describe(exc: BaseException) -> str:
    return str(exc) or type(exc).__name__


def loudness_envelope(path: PathLike, slices: int = BARS) -> Envelope:
    """Measure the loudness of `slices` equal parts of a recording.

    PCM WAV files (8, 16, 24 or 32-bit, any channel count) are read with the
    standard library. Other formats need soundfile. Each slice's level is
    the RMS of its samples over all channels; a slice with more than 48,000
    samples uses every k-th one.

    Raises:
        SplitterError: the file is missing, unreadable, empty or shorter
            than `slices` samples.
    """
    from .export import CONVERT_HINT, audio_error_reason

    if slices < 1:
        raise ValueError("slices must be at least 1")
    name = os.fspath(path)
    if not os.path.isfile(name):
        raise SplitterError(f"audio file not found: {name}")
    try:
        reader = wave.open(name, "rb")
    except (wave.Error, EOFError, RuntimeError) as exc:
        # The wave module raises a bare RuntimeError for a chunk that runs past the end of the file.
        reason = "a chunk runs past the end of the file" if isinstance(exc, RuntimeError) else _describe(exc)
        try:
            import numpy
            import soundfile
        except (ImportError, OSError):  # OSError: soundfile is installed but libsndfile is not
            raise SplitterError(
                f"cannot read {name} as a PCM WAV file ({reason}). Other formats need soundfile "
                "(python3 -m pip install -r requirements.txt); or convert the file to 16-bit WAV"
            ) from None
        try:
            source = soundfile.SoundFile(name)
        except Exception as exc2:  # libsndfile reports format problems as several types
            raise SplitterError(
                f"cannot read audio file {name}: {audio_error_reason(exc2)}; {CONVERT_HINT}"
            ) from None
        with source:
            frames, channels, rate = int(source.frames), int(source.channels), int(source.samplerate)
            _check_length(name, frames, slices)

            def read_sf(count: int) -> bytes:
                # Read as floats: libsndfile does not scale float files read as int16.
                block = source.read(count, dtype="float32", always_2d=True)
                return numpy.clip(numpy.round(block * 32768.0), -32768, 32767).astype("<i2").tobytes()

            try:
                levels = _levels(read_sf, frames, channels, 2, slices)
            except Exception as exc2:  # libsndfile reports read problems as several types
                raise SplitterError(f"cannot read audio file {name}: {audio_error_reason(exc2)}") from None
        return Envelope(tuple(levels), frames / float(rate), os.path.basename(name))
    with reader:
        channels, width, rate = reader.getnchannels(), reader.getsampwidth(), reader.getframerate()
        if channels < 1 or rate < 1 or width not in (1, 2, 3, 4):
            raise SplitterError(
                f"{name}: unsupported WAV format ({channels} channels, {8 * width}-bit, {rate} Hz); "
                "convert it to 16-bit WAV"
            )
        # A recorder that stopped mid-file can leave a header claiming more data than
        # there is; the file size bounds the real count.
        frames = min(reader.getnframes(), os.path.getsize(name) // (channels * width))
        _check_length(name, frames, slices)
        levels = _levels(reader.readframes, frames, channels, width, slices)
    return Envelope(tuple(levels), frames / float(rate), os.path.basename(name))


def _check_length(name: str, frames: int, slices: int) -> None:
    """Refuse a recording with no frames or fewer frames than slices."""
    if frames <= 0:
        raise SplitterError(f"audio file is empty: {name}")
    if frames < slices:
        raise SplitterError(f"{name} is too short for a waveform: it needs at least {slices} samples")


# --- rotation and log ------------------------------------------------------


def default_seed(text: CoverText) -> int:
    """A seed derived from the cover's words, so the same set always gets the same cover."""
    joined = "\x1f".join((text.title, text.artist, text.date)).encode("utf-8")
    return int(hashlib.sha256(joined).hexdigest()[:12], 16) % (MAX_SEED + 1)


def choose_style(history: Sequence[str], seed: int, have_audio: bool) -> str:
    """Pick the next style: never the last one in `history`, the longest unused first.

    Styles in `AUDIO_STYLES` are offered only when `have_audio` is true. Among
    styles unused for equally long, `seed` decides.
    """
    available = [style for style in STYLES if have_audio or style not in AUDIO_STYLES]
    last = history[-1] if history else None
    candidates = [style for style in available if style != last]

    def last_use(style: str) -> int:
        for position in range(len(history) - 1, -1, -1):
            if history[position] == style:
                return position
        return -1

    oldest = min(last_use(style) for style in candidates)
    pool = [style for style in candidates if last_use(style) == oldest]
    return pool[seed % len(pool)]


def _key(entry: Dict[str, Any]) -> Tuple[str, str, str]:
    return (entry["title"], entry["artist"], entry["date"])


def plan_cover(
    entries: Sequence[Dict[str, Any]],
    text: CoverText,
    style: Optional[str] = None,
    seed: Optional[int] = None,
    have_audio: bool = False,
) -> Plan:
    """Decide the style and seed of a cover, given the log of earlier covers.

    * A set already in the log, with no style or seed given, gets its logged
      cover again and the log is left alone.
    * Otherwise the style is `style` if given, or the next in the rotation
      over the other sets' covers; the seed is `seed` if given, or one derived
      from the words. The set's entry moves to the end of the log, so a set
      has one entry however often its cover is redrawn.
    """
    if style is not None:
        _check_style(style)
        if style in AUDIO_STYLES and not have_audio:
            raise SplitterError(f"the {style} style needs an audio file")
    if seed is not None:
        _check_seed(seed)
    key = (text.title, text.artist, text.date)
    previous = None
    for entry in entries:
        if _key(entry) == key:
            previous = entry
    if (
        style is None
        and seed is None
        and previous is not None
        and (have_audio or previous["style"] not in AUDIO_STYLES)
    ):
        reason = "the logged cover of this set"
        return Plan(previous["style"], previous["seed"], reason, tuple(entries), False, False)
    others = [entry for entry in entries if _key(entry) != key]
    history = [entry["style"] for entry in others]
    chosen_seed = default_seed(text) if seed is None else seed
    if style is None:
        chosen_style = choose_style(history, chosen_seed, have_audio)
        reason = "next in the rotation"
    else:
        chosen_style = style
        reason = "chosen by hand"
    entry = {
        "title": text.title,
        "artist": text.artist,
        "date": text.date,
        "style": chosen_style,
        "seed": chosen_seed,
    }
    after = (others + [entry])[-MAX_LOG_ENTRIES:]
    repeats = style is not None and bool(history) and history[-1] == chosen_style
    return Plan(chosen_style, chosen_seed, reason, tuple(after), True, repeats)


def default_log_path() -> Path:
    """The per-user covers log: $XDG_STATE_HOME or ~/.local/state, then rehearsal-splitter/covers-log.json."""
    base = os.environ.get("XDG_STATE_HOME") or os.path.join(os.path.expanduser("~"), ".local", "state")
    return Path(base) / "rehearsal-splitter" / "covers-log.json"


def read_log(path: PathLike) -> List[Dict[str, Any]]:
    """Read the covers log; a missing file is an empty log.

    Raises:
        SplitterError: the file is not a covers log.
    """
    name = os.fspath(path)
    if not os.path.exists(name):
        return []
    hint = "delete it to start a new log, or leave the log out with --no-log"
    try:
        with open(name, encoding="utf-8") as handle:
            document = json.load(handle)
    except (ValueError, UnicodeDecodeError) as exc:
        raise SplitterError(f"{name} is not a covers log ({_describe(exc)}); {hint}") from None
    except RecursionError:
        raise SplitterError(f"{name} is not a covers log (it is nested too deeply); {hint}") from None
    covers = document.get("covers") if isinstance(document, dict) else None
    if not isinstance(covers, list):
        raise SplitterError(f'{name} is not a covers log (no "covers" list); {hint}')
    for number, entry in enumerate(covers, start=1):
        valid = (
            isinstance(entry, dict)
            and all(isinstance(entry.get(field), str) for field in ("title", "artist", "date"))
            and entry.get("style") in STYLES
            and isinstance(entry.get("seed"), int)
            and not isinstance(entry.get("seed"), bool)
            and 0 <= entry["seed"] <= MAX_SEED
        )
        if not valid:
            raise SplitterError(
                f"{name}: entry {number} is not a cover "
                f"(it needs title, artist, date, style and seed); {hint}"
            )
    return [dict(entry) for entry in covers]


def write_log(path: PathLike, entries: Sequence[Dict[str, Any]]) -> None:
    """Write the covers log atomically."""
    document = {"version": 1, "covers": list(entries)}
    with atomic_open(path, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=1, ensure_ascii=False)
        handle.write("\n")


# --- PNG -------------------------------------------------------------------


def _cairosvg() -> Any:
    """The cairosvg module, or None when it (or the cairo library under it) is missing."""
    try:
        import cairosvg  # type: ignore[import-not-found]
    except Exception:  # ImportError, or OSError when libcairo cannot be loaded
        return None
    return cairosvg


def _rsvg_convert() -> Optional[str]:
    """Path of rsvg-convert, or None."""
    return shutil.which("rsvg-convert")


def rasterize(
    svg_path: PathLike, png_path: PathLike, size: int = PNG_SIZE, timeout: float = PNG_TIMEOUT
) -> Optional[str]:
    """Write a `size` x `size` PNG of an SVG file with cairosvg or rsvg-convert.

    Returns:
        The name of the tool used, or None if neither is available (nothing is written).

    Raises:
        SplitterError: the tool failed or took longer than `timeout` seconds.
    """
    module = _cairosvg()
    if module is not None:
        with open(svg_path, "rb") as handle:
            data = handle.read()
        try:
            png = module.svg2png(bytestring=data, output_width=size, output_height=size)
        except Exception as exc:  # cairosvg raises many types
            raise SplitterError(
                f"cairosvg could not convert {os.fspath(svg_path)}: {_describe(exc)}"
            ) from None
        with atomic_open(png_path, "wb") as out:
            out.write(png)
        return "cairosvg"
    program = _rsvg_convert()
    if program is None:
        return None
    # An absolute path cannot be mistaken for an option, even if the name starts with "-".
    command = [program, "-w", str(size), "-h", str(size), os.path.abspath(svg_path)]
    try:
        with atomic_open(png_path, "wb") as out:
            done = subprocess.run(command, stdout=out, stderr=subprocess.PIPE, timeout=timeout, check=False)
            if done.returncode != 0:
                message = done.stderr.decode("utf-8", "replace").strip().splitlines()
                detail = f": {message[-1]}" if message else ""
                raise SplitterError(f"rsvg-convert failed with status {done.returncode}{detail}")
    except subprocess.TimeoutExpired:
        raise SplitterError(f"rsvg-convert did not finish within {timeout:g} s") from None
    return "rsvg-convert"


# --- all together ----------------------------------------------------------


def make_cover(
    out: PathLike,
    title: str = DEFAULT_TITLE,
    artist: str = DEFAULT_ARTIST,
    date: str = "",
    audio: Optional[PathLike] = None,
    style: Optional[str] = None,
    seed: Optional[int] = None,
    log_path: Optional[PathLike] = None,
    png_size: Optional[int] = None,
) -> MadeCover:
    """Choose a style, draw the cover, write it as SVG and update the log.

    Args:
        out: the SVG file to write (its name must end in .svg).
        title, artist, date: the words on the cover; only the title is required.
        audio: a recording, for the waveform style (and to offer it in the rotation).
        style: a style from `STYLES`, or None for the next in the rotation.
        seed: 0 to `MAX_SEED`, or None for one derived from the words.
        log_path: the covers log, or None to use no log.
        png_size: also write a PNG of this many pixels square next to the SVG,
            if a rasterizer is available.

    Raises:
        SplitterError: a bad argument, an unreadable recording or log, or a
            rasterizer that failed (the SVG and the log are written by then).
    """
    text = cover_text(title, artist, date)
    target = os.fspath(out)
    if not target.lower().endswith(".svg"):
        raise SplitterError(f"{target}: covers are written as SVG; give a file name ending in .svg")
    if os.path.isdir(target):
        raise SplitterError(f"{target} is a folder; give the name of the cover to write")
    if audio is not None and not os.path.isfile(audio):
        raise SplitterError(f"audio file not found: {os.fspath(audio)}")
    if png_size is not None and not MIN_PNG_SIZE <= png_size <= MAX_PNG_SIZE:
        raise SplitterError(f"the PNG size must be from {MIN_PNG_SIZE} to {MAX_PNG_SIZE} pixels")
    entries = read_log(log_path) if log_path is not None else []
    plan = plan_cover(entries, text, style, seed, have_audio=audio is not None)
    envelope = loudness_envelope(audio) if plan.style in AUDIO_STYLES and audio is not None else None
    cover = render(plan.style, text, plan.seed, envelope)
    with atomic_open(target, "wb") as handle:
        handle.write(cover.svg.encode("utf-8"))
    logged = None
    if log_path is not None:
        if plan.changed:
            write_log(log_path, plan.entries)
        logged = len(plan.entries)
    png = tool = None
    if png_size is not None:
        png = os.path.splitext(target)[0] + ".png"
        try:
            tool = rasterize(target, png, png_size)
        except SplitterError as exc:
            raise SplitterError(f"wrote {target}, but the PNG could not be made: {exc}") from None
        if tool is None:
            png = None
    return MadeCover(target, cover, plan.reason, envelope, logged, plan.repeats_previous, png, tool)
