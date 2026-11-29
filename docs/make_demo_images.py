"""Draw the demo images in docs/images/ from the synthetic demo's own numbers.

Two SVG files, used by the README and docs/DEMO.md:

* split.svg: the demo's five-minute recording as a loudness strip, the songs
  it found lined up against the true ones, and the five tracks it becomes,
  each with its name, its length and a cover from splitter.covers;
* sync.svg: the first seconds of both recordings of the same performance,
  with the same moment marked on each, and the offset and clock drift that
  `sync` measured.

Running the demo needs the audio packages (numpy, scipy, librosa, soundfile,
soxr), but drawing does not, so the work is split in two steps:

    python3 docs/make_demo_images.py --refresh   # needs the audio packages
    python3 docs/make_demo_images.py             # standard library only
    python3 docs/make_demo_images.py --check     # standard library only

--refresh runs the demo (`splitter.demo.run`, seed 7) in a temporary folder,
reads back what it found and wrote, stores the numbers the images show in
docs/images/demo-numbers.json, and draws both images from that file. Run it
after changing anything the demo depends on.

Without options, the images are drawn again from demo-numbers.json and
written where they differ. --check draws them in memory and exits with
status 1 if a file on disk is missing or differs; tests/test_demo.py runs it,
also where the audio packages are not installed. Nothing in
demo-numbers.json is typed by hand.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import sys
import tempfile
import wave
from typing import Any, Dict, List, Sequence, Tuple
from xml.sax.saxutils import escape

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from splitter import covers  # noqa: E402  (standard library only)

IMAGES = os.path.join(ROOT, "docs", "images")
NUMBERS = os.path.join(IMAGES, "demo-numbers.json")

STRIP_BARS = 300
"""Slices of the loudness strip in split.svg (one per second of the demo)."""

ZOOM_SECONDS = 8.0
"""Seconds of the start of both recordings shown in sync.svg."""

ZOOM_STEP = 0.1
"""Seconds per bar in the sync.svg strips."""

RANGE_DB = covers.RANGE_DB
"""A slice this far below the loudest is drawn as a dot, as on the waveform cover."""

ZOOM_RANGE_DB = 20.0
"""The same for the sync.svg strips: the second device's noise floor is only about 15 dB down."""

WIDTH = 960
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Helvetica Neue', Helvetica, Arial, sans-serif"
INK = "#1f2328"
MUTED = "#59636e"
GRID = "#e4e8ec"
LINE = "#d1d9e0"
GREY = "#8c959f"
QUIET = "#c2c9d1"
BLUE = "#0969da"
ORANGE = "#bc4c00"


# --- collecting the numbers (needs the audio packages) ----------------------


def _db(levels: Sequence[float]) -> List[float]:
    """Levels in dB relative to the loudest, rounded to 0.1 dB; silence is -99."""
    top = max(levels)
    return [round(max(-99.0, 20.0 * math.log10(level / top)), 1) if level > 0 else -99.0 for level in levels]


def _zoom_levels(path: str, seconds: float) -> List[float]:
    """RMS level of each `ZOOM_STEP` slice of the first `seconds` of a recording."""
    import numpy as np
    import soundfile

    audio, sr = soundfile.read(path, dtype="float64", always_2d=True)
    mono = audio.mean(axis=1)
    step = int(round(ZOOM_STEP * sr))
    count = int(seconds / ZOOM_STEP + 1e-9)
    piece = mono[: count * step].reshape(count, step)
    return [float(value) for value in np.sqrt(np.mean(piece**2, axis=1))]


def _wav_seconds(path: str) -> float:
    """Length of a WAV file in seconds."""
    with wave.open(path, "rb") as handle:
        return handle.getnframes() / handle.getframerate()


def collect(folder: str) -> Dict[str, Any]:
    """Run the demo in `folder` and return the numbers both images show."""
    from splitter import demo, features, keycheck, match, sync
    from splitter.propose import propose

    report = demo.run(folder, out=io.StringIO())
    rehearsal = os.path.join(folder, "rehearsal.wav")
    second = os.path.join(folder, "second-recording.wav")
    with open(os.path.join(folder, "truth.json"), encoding="utf-8") as handle:
        truth = json.load(handle)

    # The same call the demo makes, for the spans and labels it does not return.
    found = propose(
        features.features(rehearsal),
        match.load_references(os.path.join(folder, "refs")),
        audio_path=rehearsal,
        charts=keycheck.load_charts(os.path.join(folder, "songs.tsv")),
    )
    errors = []
    for span in found.spans:
        real = _nearest(truth["songs"], {"start": span.start, "end": span.end})
        errors.extend((abs(span.start - real["start"]), abs(span.end - real["end"])))
    if len(errors) != len(report.boundary_errors) or any(
        abs(mine - theirs) > 0.002 for mine, theirs in zip(errors, report.boundary_errors)
    ):
        raise SystemExit("propose found different spans from the demo's")
    songs_dir = os.path.join(folder, "songs")
    files = sorted(os.listdir(songs_dir))
    if len(files) != len(found.proposals):
        raise SystemExit(f"the demo exported {len(files)} files for {len(found.proposals)} proposals")
    tracks = []
    for name, proposal in zip(files, found.proposals):
        tracks.append(
            {
                "file": name,
                "title": proposal.title,
                "named": proposal.label.confident,
                "start": proposal.start,
                "end": proposal.end,
                "length": round(_wav_seconds(os.path.join(songs_dir, name)), 2),
            }
        )

    envelope = covers.loudness_envelope(rehearsal, slices=STRIP_BARS)
    result = sync.estimate_files(rehearsal, second)
    offset_error_ms = (result.offset - truth["second_recording"]["offset_s"]) * 1000.0
    if abs(offset_error_ms - report.sync_offset_error_ms) > 1e-6:
        raise SystemExit("sync gave a different offset from the demo's")

    return {
        "about": (
            "Numbers from the synthetic demo (python3 -m splitter demo), collected by "
            "docs/make_demo_images.py --refresh. Do not edit by hand."
        ),
        "seed": demo.DEFAULT_SEED,
        "recording": {"file": "rehearsal.wav", "duration": round(envelope.duration, 3)},
        "true_songs": truth["songs"],
        "found": [{"start": round(s.start, 3), "end": round(s.end, 3)} for s in found.spans],
        "boundary_errors": [round(error, 4) for error in report.boundary_errors],
        "tracks": tracks,
        "loudness_db": _db(envelope.levels),
        "sync": {
            "true_offset_s": truth["second_recording"]["offset_s"],
            "true_drift_ppm": truth["second_recording"]["drift_ppm"],
            "offset_s": round(result.offset, 6),
            "rate": round(result.rate, 9),
            "drift_ppm": round(result.drift_ppm, 3),
            "rms_error_ms": round(result.rms_error_ms, 3),
            "confidence": result.confidence,
            "second_duration": round(_wav_seconds(second), 3),
            "windows": [
                {"time": round(w.time, 3), "position": round(w.position, 6), "status": w.status}
                for w in result.windows
            ],
            "zoom_step": ZOOM_STEP,
            "first_db": _db(_zoom_levels(rehearsal, ZOOM_SECONDS)),
            "second_db": _db(_zoom_levels(second, ZOOM_SECONDS)),
        },
    }


def dump_numbers(numbers: Dict[str, Any]) -> str:
    """JSON text with lists of numbers kept on one line each."""
    text = json.dumps(numbers, indent=2, ensure_ascii=False)
    return re.sub(
        r"\[\s+(-?[0-9.]+(?:,\s+-?[0-9.]+)*)\s+\]",
        lambda m: "[" + ", ".join(part.strip() for part in m.group(1).split(",")) + "]",
        text,
    ) + "\n"


# --- drawing (standard library only) ----------------------------------------


def _n(value: float) -> str:
    """A coordinate with at most one decimal."""
    text = f"{value:.1f}"
    if text.endswith(".0"):
        text = text[:-2]
    return "0" if text == "-0" else text


def _clock(seconds: float) -> str:
    """m:ss, rounded down as `splitter.features.format_time` does."""
    seconds = int(max(0.0, seconds))
    return f"{seconds // 60}:{seconds % 60:02d}"


def _clock_fine(seconds: float) -> str:
    """m:ss.ss, as the demo prints found and true times."""
    hundredths = int(round(max(0.0, seconds) * 100))
    return f"{hundredths // 6000}:{hundredths % 6000 / 100:05.2f}"


def _text(
    x: float,
    y: float,
    content: str,
    size: int = 13,
    fill: str = INK,
    weight: str = "normal",
    anchor: str = "start",
) -> str:
    bold = ' font-weight="bold"' if weight == "bold" else ""
    end = "" if anchor == "start" else f' text-anchor="{anchor}"'
    return f'<text x="{_n(x)}" y="{_n(y)}" font-size="{size}" fill="{fill}"{bold}{end}>{escape(content)}</text>'


def _document(height: int, label: str, about: str, body: List[str]) -> str:
    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
        f'viewBox="0 0 {WIDTH} {height}" role="img" aria-labelledby="title desc" font-family="{FONT}">',
        f'<title id="title">{escape(label)}</title>',
        f'<desc id="desc">{escape(about)}</desc>',
        f'<rect width="{WIDTH}" height="{height}" fill="#ffffff"/>',
    ]
    parts.extend(body)
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def _heights(levels_db: Sequence[float], range_db: float = RANGE_DB) -> List[float]:
    """Bar heights from 0 to 1: the loudest slice is 1, `range_db` below it is 0."""
    return [max(0.0, min(1.0, (db + range_db) / range_db)) for db in levels_db]


def _bars(xs: Sequence[float], heights: Sequence[float], centre: float, tallest: float, width: float) -> str:
    """Path data for mirrored vertical bars along a centre line (drawn with a stroke)."""
    shortest = 1.6
    return "".join(
        f"M{_n(x)} {_n(centre - drawn / 2)}V{_n(centre + drawn / 2)}"
        for x, drawn in ((x, shortest + h * (tallest - shortest)) for x, h in zip(xs, heights))
    )


def _stroke_path(data: str, colour: str, width: float) -> str:
    return f'<path d="{data}" stroke="{colour}" stroke-width="{_n(width)}" fill="none"/>' if data else ""


def _nested_cover(svg: str, prefix: str, x: float, y: float, size: float) -> str:
    """A cover from `covers.render`, as an element placed inside another SVG.

    The XML declaration, title and description are dropped, and every id
    gets `prefix` so that several covers can share one document.
    """
    lines = svg.strip().splitlines()
    if not (lines[0].startswith("<?xml") and lines[1].startswith("<svg ") and lines[-1] == "</svg>"):
        raise ValueError("unexpected cover layout")
    viewbox = re.search(r'viewBox="([^"]+)"', lines[1])
    if viewbox is None:
        raise ValueError("cover without a viewBox")
    body = [line for line in lines[2:-1] if not line.startswith(("<title", "<desc"))]
    inner = re.sub(r'(?<=\s)id="', f'id="{prefix}', "\n".join(body)).replace("url(#", f"url(#{prefix}")
    return (
        f'<svg x="{_n(x)}" y="{_n(y)}" width="{_n(size)}" height="{_n(size)}" '
        f'viewBox="{viewbox.group(1)}">\n{inner}\n</svg>'
    )


def track_covers(titles: Sequence[str]) -> List[covers.Cover]:
    """One cover per track, as `covers` would choose them for five sets in a row.

    Each cover's seed comes from its words and its style is the next in the
    rotation, so no two neighbouring tracks share a style.
    """
    history: List[str] = []
    made = []
    for title in titles:
        text = covers.cover_text(title=title, artist=covers.DEFAULT_ARTIST)
        seed = covers.default_seed(text)
        style = covers.choose_style(history, seed, have_audio=False)
        history.append(style)
        made.append(covers.render(style, text, seed))
    return made


def _nearest(songs: Sequence[Dict[str, Any]], span: Dict[str, Any]) -> Dict[str, Any]:
    """The true song that overlaps a found span the most, as the demo pairs them."""
    return max(songs, key=lambda s: min(s["end"], span["end"]) - max(s["start"], span["start"]))


def worst_boundary(numbers: Dict[str, Any]) -> Tuple[float, int, str, float, float]:
    """(error, track index, 'start' or 'end', found time, true time) of the largest boundary error.

    The error is the one the demo reports; the found and true times are
    those of the span and of its nearest true song.
    """
    errors = numbers["boundary_errors"]
    index = max(range(len(errors)), key=lambda i: errors[i])
    span = numbers["found"][index // 2]
    real = _nearest(numbers["true_songs"], span)
    side = "start" if index % 2 == 0 else "end"
    return errors[index], index // 2, side, span[side], real[side]


def draw_split(numbers: Dict[str, Any]) -> str:
    """The hero image: the loudness strip, true and found songs, and one tile per track."""
    duration = numbers["recording"]["duration"]
    tracks = numbers["tracks"]
    x0, x1 = 104.0, 936.0

    def x(seconds: float) -> float:
        return x0 + (x1 - x0) * seconds / duration

    body: List[str] = []
    count = len(tracks)
    body.append(_text(24, 34, "One recording in, named songs out", 16, INK, "bold"))
    body.append(
        _text(
            24,
            56,
            f"The demo's {_clock(duration)} synthetic recording, the songs it found against the true ones, "
            "and the tracks it proposes for a person to check.",
            13,
            MUTED,
        )
    )

    # Minute grid and labels across the top.
    minute = 0
    while minute * 60 <= duration:
        gx = x(minute * 60)
        body.append(f'<rect x="{_n(gx - 0.5)}" y="92" width="1" height="118" fill="{GRID}"/>')
        body.append(_text(gx, 84, f"{minute}:00", 12, MUTED, anchor="middle"))
        minute += 1

    # True songs above the strip, found stretches below it.
    body.append(_text(92, 104, "true songs", 12, MUTED, anchor="end"))
    for song in numbers["true_songs"]:
        width = x(song["end"]) - x(song["start"])
        body.append(
            f'<rect x="{_n(x(song["start"]))}" y="96" width="{_n(width)}" height="8" rx="2" fill="{GREY}"/>'
        )
    body.append(_text(92, 156, "loudness", 12, MUTED, anchor="end"))
    body.append(_text(92, 208, "found", 12, MUTED, anchor="end"))
    colours = []
    for span, track in zip(numbers["found"], tracks):
        colour = BLUE if track["named"] else ORANGE
        colours.append(colour)
        width = x(span["end"]) - x(span["start"])
        body.append(
            f'<rect x="{_n(x(span["start"]))}" y="200" width="{_n(width)}" height="8" rx="2" fill="{colour}"/>'
        )

    # The loudness strip: one bar per slice, coloured by the found stretch it overlaps.
    heights = _heights(numbers["loudness_db"])
    step = duration / len(heights)
    groups: Dict[str, Tuple[List[float], List[float]]] = {QUIET: ([], [])}
    for colour in colours:
        groups.setdefault(colour, ([], []))
    for index, height in enumerate(heights):
        first, last = index * step, (index + 1) * step
        colour = QUIET
        for span, span_colour in zip(numbers["found"], colours):
            if span["start"] < last and first < span["end"]:
                colour = span_colour
        groups[colour][0].append(x((first + last) / 2))
        groups[colour][1].append(height)
    pitch = (x1 - x0) / len(heights)
    for colour, (xs, hs) in groups.items():
        body.append(_stroke_path(_bars(xs, hs, 152.0, 76.0, pitch * 0.68), colour, pitch * 0.68))

    # Each proposed cut fans out to its track.
    gap = 13.0
    tile_w = (912.0 - gap * (count - 1)) / count
    tile_top, tile_h = 290.0, 132.0
    for index, (track, colour) in enumerate(zip(tracks, colours)):
        tx = 24.0 + index * (tile_w + gap)
        end = track["end"] if track["end"] is not None else duration
        body.append(
            f'<polygon points="{_n(x(track["start"]))},212 {_n(x(end))},212 '
            f'{_n(tx + tile_w)},{_n(tile_top)} {_n(tx)},{_n(tile_top)}" fill="{colour}" fill-opacity="0.08"/>'
        )

    made = track_covers([t["title"] for t in tracks])
    for index, (track, colour, cover) in enumerate(zip(tracks, colours, made)):
        tx = 24.0 + index * (tile_w + gap)
        border = LINE if track["named"] else ORANGE
        body.append(
            f'<rect x="{_n(tx + 0.5)}" y="{_n(tile_top + 0.5)}" width="{_n(tile_w - 1)}" height="{_n(tile_h - 1)}" '
            f'rx="6" fill="#ffffff" stroke="{border}"/>'
        )
        body.append(_nested_cover(cover.svg, f"t{index + 1}-", tx + 12, tile_top + 12, 64))
        body.append(
            f'<rect x="{_n(tx + 12)}" y="{_n(tile_top + 12)}" width="64" height="64" fill="none" '
            f'stroke="{INK}" stroke-opacity="0.12"/>'
        )
        body.append(_text(tx + 88, tile_top + 30, "length", 12, MUTED))
        body.append(_text(tx + 88, tile_top + 50, f"{track['length']:.1f} s", 14, INK, "bold"))
        body.append(_text(tx + 88, tile_top + 70, f"from {_clock(track['start'])}", 12, MUTED))
        body.append(_text(tx + 12, tile_top + 102, track["title"], 14, INK if track["named"] else ORANGE, "bold"))
        body.append(_text(tx + 12, tile_top + 120, track["file"], 12, MUTED))

    error, which, side, found_at, true_at = worst_boundary(numbers)
    body.append(
        _text(
            24,
            452,
            f"Every found start and end is within {error:.2f} s of the true one. The farthest is the {side} of "
            f"{tracks[which]['title']}: {_clock_fine(found_at)} found, {_clock_fine(true_at)} true.",
            13,
            INK,
        )
    )
    for line, (index, track) in enumerate((i, t) for i, t in enumerate(tracks) if not t["named"]):
        real = _nearest(numbers["true_songs"], numbers["found"][index])
        body.append(
            _text(
                24,
                472 + 20 * line,
                f"{track['title']} is the {real['title'].lower()}, which has no reference recording, so the tool "
                "does not guess a name; a person adds one in the cuts file.",
                13,
                INK,
            )
        )

    titles = ", ".join(t["title"] for t in tracks)
    label = "One recording in, named songs out"
    about = (
        f"The {_clock(duration)} synthetic demo recording drawn as a loudness strip, with the true songs above "
        f"it and the stretches of music found below it, fanning out to {count} tracks: {titles}. "
        f"Every found boundary is within {error:.2f} s of the true one."
    )
    return _document(492, label, about, body)


def _arrow(x_from: float, x_to: float, y: float, colour: str) -> List[str]:
    """A horizontal arrow from `x_from` to `x_to` (pointing right)."""
    return [
        f'<rect x="{_n(x_from)}" y="{_n(y - 1)}" width="{_n(x_to - x_from - 7)}" height="2" fill="{colour}"/>',
        f'<rect x="{_n(x_from)}" y="{_n(y - 6)}" width="2" height="12" fill="{colour}"/>',
        f'<polygon points="{_n(x_to)},{_n(y)} {_n(x_to - 9)},{_n(y - 5)} {_n(x_to - 9)},{_n(y + 5)}" fill="{colour}"/>',
    ]


def draw_sync(numbers: Dict[str, Any]) -> str:
    """The sync panel: the offset between the two recordings' starts, and the drift of their clocks."""
    s = numbers["sync"]
    body: List[str] = []
    body.append(_text(24, 34, "Line up a second recording", 16, INK, "bold"))
    body.append(
        _text(
            24,
            56,
            "sync measures where a second device's recording starts and how fast its clock runs. "
            "It does not edit audio or video.",
            13,
            MUTED,
        )
    )

    # Left: the first seconds of both recordings, each on its own clock.
    lx0, lx1 = 128.0, 444.0
    step = s["zoom_step"]
    zoom = len(s["first_db"]) * step

    def lx(seconds: float) -> float:
        return lx0 + (lx1 - lx0) * seconds / zoom

    offset_ms = s["offset_s"] * 1000.0
    true_ms = s["true_offset_s"] * 1000.0
    body.append(_text(24, 92, f"Offset {offset_ms:.1f} ms", 14, INK, "bold"))
    body.append(_text(152, 92, f"true {true_ms:.1f} ms", 12, MUTED))
    tick = 0
    while tick <= zoom + 1e-9:
        gx = lx(tick)
        body.append(f'<rect x="{_n(gx - 0.5)}" y="108" width="1" height="134" fill="{GRID}"/>')
        body.append(_text(gx, 260, f"{tick} s", 12, MUTED, anchor="middle"))
        tick += 2
    pitch = (lx1 - lx0) * step / zoom
    first_centre, second_centre = 132.0, 220.0
    body.append(_text(116, first_centre + 4, "first recording", 12, MUTED, anchor="end"))
    body.append(_text(116, second_centre + 4, "second device", 12, MUTED, anchor="end"))
    for levels, centre, colour in ((s["first_db"], first_centre, BLUE), (s["second_db"], second_centre, ORANGE)):
        xs = [lx((i + 0.5) * step) for i in range(len(levels))]
        heights = _heights(levels, ZOOM_RANGE_DB)
        body.append(_stroke_path(_bars(xs, heights, centre, 40.0, pitch * 0.6), colour, pitch * 0.6))
    # The same moment, the start of the first song, on both clocks.
    on_first = numbers["true_songs"][0]["start"]
    on_second = (on_first - s["offset_s"]) / s["rate"]
    for at, centre in ((on_first, first_centre), (on_second, second_centre)):
        body.append(
            f'<line x1="{_n(lx(at))}" y1="{_n(centre - 26)}" x2="{_n(lx(at))}" y2="{_n(centre + 26)}" '
            f'stroke="{INK}" stroke-width="1.5" stroke-dasharray="3 3"/>'
        )
    body.extend(_arrow(lx(on_second), lx(on_first), 176.0, INK))
    body.append(_text(lx(on_first) + 8, 180, f"same moment, {offset_ms:.1f} ms later", 12, INK))

    # Right: how far the second clock falls behind, window by window.
    rx0, rx1, ry0, ry1 = 540.0, 920.0, 108.0, 242.0
    length = s["second_duration"]
    windows = s["windows"]
    used = [w for w in windows if w["status"] == "used"]
    per_minute = s["drift_ppm"] * 60.0 / 1000.0
    true_per_minute = s["true_drift_ppm"] * 60.0 / 1000.0
    true_start = (s["true_offset_s"] - s["offset_s"]) * 1000.0
    true_end = true_start + s["true_drift_ppm"] * length / 1000.0
    fitted_end = (s["rate"] - 1.0) * length * 1000.0
    top = 5.0 * math.ceil(max(true_end, fitted_end) / 5.0)
    bottom = -2.0

    def px(seconds: float) -> float:
        return rx0 + (rx1 - rx0) * seconds / length

    def py(ms: float) -> float:
        return ry1 - (ry1 - ry0) * (ms - bottom) / (top - bottom)

    body.append(_text(500, 92, f"Drift {s['drift_ppm']:+.1f} ppm", 14, INK, "bold"))
    body.append(_text(616, 92, f"true {s['true_drift_ppm']:+.1f} ppm", 12, MUTED))
    level = 0.0
    while level <= top + 1e-9:
        body.append(
            f'<rect x="{_n(rx0)}" y="{_n(py(level) - 0.5)}" width="{_n(rx1 - rx0)}" height="1" fill="{GRID}"/>'
        )
        body.append(_text(rx0 - 8, py(level) + 4, f"{level:g} ms", 12, MUTED, anchor="end"))
        level += 5.0
    minute = 0
    while minute * 60 <= length:
        body.append(_text(px(minute * 60), 260, f"{minute}:00", 12, MUTED, anchor="middle"))
        minute += 1
    body.append(
        f'<line x1="{_n(px(0))}" y1="{_n(py(true_start))}" x2="{_n(px(length))}" y2="{_n(py(true_end))}" '
        f'stroke="{GREY}" stroke-width="1.5" stroke-dasharray="5 4"/>'
    )
    body.append(
        f'<line x1="{_n(px(0))}" y1="{_n(py(0))}" x2="{_n(px(length))}" y2="{_n(py(fitted_end))}" '
        f'stroke="{BLUE}" stroke-width="2"/>'
    )
    for window in used:
        behind = (window["position"] - window["time"] - s["offset_s"]) * 1000.0
        body.append(
            f'<circle cx="{_n(px(window["time"]))}" cy="{_n(py(behind))}" r="4" fill="#ffffff" '
            f'stroke="{BLUE}" stroke-width="2"/>'
        )
    body.append(_text(rx0 + 10, ry0 + 16, "how far the second clock falls behind", 12, INK))
    body.append(f'<rect x="{_n(rx0 + 10)}" y="{_n(ry0 + 30)}" width="20" height="2" fill="{BLUE}"/>')
    body.append(_text(rx0 + 38, ry0 + 35, f"measured, {per_minute:+.2f} ms a minute", 12, MUTED))
    body.append(
        f'<line x1="{_n(rx0 + 10)}" y1="{_n(ry0 + 49)}" x2="{_n(rx0 + 30)}" y2="{_n(ry0 + 49)}" '
        f'stroke="{GREY}" stroke-width="1.5" stroke-dasharray="5 4"/>'
    )
    body.append(_text(rx0 + 38, ry0 + 53, f"true, {true_per_minute:+.2f} ms a minute", 12, MUTED))

    window_s = windows[1]["time"] - windows[0]["time"] if len(windows) > 1 else 2 * windows[0]["time"]
    body.append(
        _text(
            24,
            296,
            f"Circles: the {len(used)} windows (of {len(windows)}, {window_s:g} s each) that matched clearly; the songs "
            f"repeat the same bars, so the rest were ambiguous. Confidence: {s['confidence']}.",
            12,
            MUTED,
        )
    )
    label = "Line up a second recording"
    about = (
        f"The second device's recording starts {offset_ms:.1f} ms into the first (true {true_ms:.1f} ms) and its "
        f"clock drifts by {s['drift_ppm']:+.1f} ppm (true {s['true_drift_ppm']:+.1f} ppm), measured from "
        f"{len(used)} of {len(windows)} windows. sync measures these two numbers; it does not edit audio or video."
    )
    return _document(316, label, about, body)


def draw(numbers: Dict[str, Any]) -> Dict[str, str]:
    """Every image, by file name, drawn from the collected numbers."""
    return {"split.svg": draw_split(numbers), "sync.svg": draw_sync(numbers)}


def _read(path: str) -> str:
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def _write(path: str, text: str) -> bool:
    """Write `text` unless the file already holds it; True when it was written."""
    if os.path.exists(path) and _read(path) == text:
        return False
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    return True


def main(argv: Sequence[str] = ()) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="exit 1 if an image is missing or out of date")
    mode.add_argument(
        "--refresh", action="store_true", help="run the demo first and rewrite demo-numbers.json (audio packages)"
    )
    args = parser.parse_args(list(argv))
    relative = os.path.relpath(NUMBERS, ROOT)
    if args.refresh:
        from splitter.__main__ import missing_audio_packages

        missing = missing_audio_packages()
        if missing:
            print(
                f"--refresh runs the demo, which needs {', '.join(missing)} "
                "(python3 -m pip install -r requirements.txt)",
                file=sys.stderr,
            )
            return 3
        with tempfile.TemporaryDirectory(prefix="demo-images-") as folder:
            numbers = collect(folder)
        os.makedirs(IMAGES, exist_ok=True)
        if _write(NUMBERS, dump_numbers(numbers)):
            print(f"wrote {relative}")
    if not os.path.exists(NUMBERS):
        print(f"{relative} is missing; run python3 docs/make_demo_images.py --refresh", file=sys.stderr)
        return 1
    numbers = json.loads(_read(NUMBERS))
    images = draw(numbers)
    stale = []
    for name, text in images.items():
        path = os.path.join(IMAGES, name)
        shown = os.path.relpath(path, ROOT)
        if args.check:
            if not os.path.exists(path) or _read(path) != text:
                stale.append(shown)
        elif _write(path, text):
            print(f"wrote {shown} ({len(text.encode('utf-8'))} bytes)")
    if stale:
        print(
            "out of date: " + ", ".join(stale) + "; run python3 docs/make_demo_images.py to draw them again",
            file=sys.stderr,
        )
        return 1
    if args.check:
        print(f"up to date: {', '.join(sorted(images))}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
