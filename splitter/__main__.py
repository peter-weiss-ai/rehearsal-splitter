"""Command line: python3 -m splitter COMMAND --help.

Every command prints what it found and, where a decision is needed, leaves
it to a person: `propose` writes a cuts file to be checked and edited,
`export` cuts exactly what the file says.

Exit status: 0 on success, 2 for a mistake the user can fix (a bad file,
argument or cuts file), 1 when the operating system refuses a read or a
write, 3 when the audio packages are not installed.
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import os
import sys
import unicodedata
from typing import Callable, List, Optional, Sequence, Tuple

from . import SplitterError, __version__, plural

AUDIO_PACKAGES: Tuple[str, ...] = ("numpy", "scipy", "librosa", "soundfile", "soxr", "numba")
"""Third-party packages the audio commands need (soxr and numba come with librosa)."""

PURE_PYTHON_COMMANDS = ("validate", "tag", "covers")
"""Commands that work without any third-party package."""

MAX_SEED = 1_000_000
"""Largest demo seed (the same limit as `splitter.demo.MAX_SEED`)."""

REFS_HELP = "folder of reference recordings, one file per song ('Song__2.wav' is a second take)"
CHARTS_HELP = "chord chart file (see examples/songs.example.tsv)"

_find_spec: Callable[[str], object] = importlib.util.find_spec


def shown(text: object) -> str:
    """`text` safe to print: control, format and line-separator characters become '?'.

    The Unicode categories replaced are Cc, Cf, Zl and Zp. Song names,
    titles and paths can come from a cuts file or a file name written by
    someone else; printed raw, an escape sequence in them could rewrite what
    the terminal shows.
    """
    return "".join(
        "?" if unicodedata.category(ch) in ("Cc", "Cf", "Zl", "Zp") else ch for ch in str(text)
    )


def missing_audio_packages() -> List[str]:
    """Return the audio packages that cannot be imported, in `AUDIO_PACKAGES` order."""
    missing = []
    for name in AUDIO_PACKAGES:
        try:
            found = _find_spec(name) is not None
        except (ImportError, ValueError):
            found = False
        if not found:
            missing.append(name)
    return missing


def parse_time(text: str) -> float:
    """Parse '75', '75.5', '1:15' or '1:02:03' into seconds.

    Raises:
        SplitterError: the text is not a finite, non-negative time.
    """
    message = f"not a time: {text!r} (use seconds, m:ss or h:mm:ss)"
    parts = text.strip().split(":")
    try:
        if len(parts) > 3 or any(part.strip() == "" for part in parts):
            raise ValueError
        values = [float(part) for part in parts]
    except ValueError:
        raise SplitterError(message) from None
    if not all(math.isfinite(value) and value >= 0 for value in values):
        raise SplitterError(message)
    if any(value >= 60 for value in values[1:]):
        raise SplitterError(message)
    seconds = 0.0
    for value in values:
        seconds = seconds * 60.0 + value
    return seconds


def parse_range(text: str) -> Tuple[float, Optional[float]]:
    """Parse 'START-END' (either part in seconds or m:ss); 'START-' runs to the end.

    Raises:
        SplitterError: the text is not a range, or END is not after START.
    """
    start_text, dash, end_text = text.partition("-")
    if not dash:
        raise SplitterError(f"not a range: {text!r} (use START-END, for example 1:05-2:30)")
    start = parse_time(start_text)
    end = parse_time(end_text) if end_text.strip() else None
    if end is not None and end <= start:
        raise SplitterError(f"range {text!r} ends before it starts")
    return start, end


def parse_tracks(text: str) -> List[int]:
    """Parse '2,5' into [2, 5]: track numbers of 1 or more, separated by commas.

    Raises:
        SplitterError: a part is not a whole number of 1 or more, or there is none.
    """
    numbers = []
    for part in text.split(","):
        if not part.strip():
            continue
        try:
            number = int(part)
        except ValueError:
            number = 0
        if number < 1:
            raise SplitterError(
                f"--only takes track numbers of 1 or more separated by commas, got {text!r}"
            )
        numbers.append(number)
    if not numbers:
        raise SplitterError(f"--only needs at least one track number, for example --only 2,5; got {text!r}")
    return numbers


def _number(text: str) -> float:
    """argparse type: a finite number."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(f"must be a finite number, got {text!r}")
    return value


def _positive(text: str) -> float:
    """argparse type: a finite number above 0."""
    value = _number(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be more than 0, got {text!r}")
    return value


def _not_negative(text: str) -> float:
    """argparse type: a finite number of 0 or more."""
    value = _number(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be 0 or more, got {text!r}")
    return value


def _whole(low: int, high: Optional[int] = None) -> Callable[[str], int]:
    """argparse type: a whole number from `low` to `high`."""

    def convert(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not a whole number: {text!r}") from None
        if value < low or (high is not None and value > high):
            limit = f"from {low} to {high}" if high is not None else f"of {low} or more"
            raise argparse.ArgumentTypeError(f"must be a whole number {limit}, got {text!r}")
        return value

    return convert


def _same_file(first: str, second: str) -> bool:
    """True if two paths name the same file (or the same not-yet-existing path)."""
    if os.path.abspath(first) == os.path.abspath(second):
        return True
    try:
        return os.path.exists(first) and os.path.exists(second) and os.path.samefile(first, second)
    except OSError:
        return False


def check_output_file(path: str, inputs: Sequence[Optional[str]], what: str) -> None:
    """Refuse an output path that is a folder or one of the command's input files.

    Checked before any work is done, so a mistake does not cost a whole
    analysis, and so no option (not even --force) can overwrite an input.

    Raises:
        SplitterError: `path` is a folder or names an input file.
    """
    if os.path.isdir(path):
        raise SplitterError(f"{path} is a folder; give the name of the {what} to write")
    for source in inputs:
        if source and _same_file(path, source):
            raise SplitterError(
                f"{path} is one of the input files; give a different name for the {what}"
            )


def _cache_dir(args: argparse.Namespace) -> Optional[str]:
    from .features import default_cache_dir

    if args.no_cache:
        return None
    return args.cache or str(default_cache_dir())


def _add_cache_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--cache", metavar="DIR", help="feature cache folder (default ~/.cache/rehearsal-splitter)"
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="do not read or write the feature cache"
    )


def _add_gap_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--quiet-db",
        type=_number,
        default=-16.0,
        metavar="DB",
        help="quiet threshold relative to the recording's loud level, in dB (default -16)",
    )
    parser.add_argument(
        "--min-gap",
        type=_not_negative,
        default=2.0,
        metavar="SECONDS",
        help="shortest pause that separates two songs (default 2)",
    )


def _add_match_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--max-cost",
        type=_not_negative,
        default=0.12,
        help="highest alignment cost that still names a song (default 0.12)",
    )
    parser.add_argument(
        "--min-margin",
        type=_not_negative,
        default=0.03,
        help="smallest lead over the runner-up that still names a song (default 0.03)",
    )


def _cmd_demo(args: argparse.Namespace) -> int:
    from . import demo

    demo.run(args.out, seed=args.seed, force=args.force)
    return 0


def _cmd_gaps(args: argparse.Namespace) -> int:
    from . import features, gaps

    t = features.format_time
    feats = features.features(args.audio, _cache_dir(args))
    spans = gaps.music_spans(feats.rms, quiet_db=args.quiet_db, min_gap=args.min_gap)
    stretches = plural(len(spans), "stretch", "stretches")
    print(f"{os.path.basename(args.audio)}: {t(feats.duration)} long, {stretches} of music")
    if not spans:
        print("no music found: the recording is silent, or no sound lasts a second")
        return 0
    print("   #  start    end   length  level")
    for number, span in enumerate(spans, start=1):
        print(
            f"  {number:2d}  {t(span.start):>5}  {t(span.end):>5}  {span.end - span.start:5.1f} s"
            f"  {span.level_db:+4.0f} dB"
        )
    found = gaps.gaps_between(spans, feats.rms)
    if not found:
        print("no gaps: the music never stops for long enough to cut")
        return 0
    print("gaps, with the quietest moment as the candidate cut point:")
    for gap in found:
        print(
            f"  {t(gap.start):>5} - {t(gap.end):<5}  cut at {gap.cut:7.1f} s ({gap.depth_db:+.0f} dB)"
        )
    return 0


def _load_take(args: argparse.Namespace):
    from . import features, match

    feats = features.features(args.audio, _cache_dir(args))
    references = match.load_references(args.refs, _cache_dir(args))
    return feats, features.downsample(feats.chroma), references


def _spans_or_sections(args: argparse.Namespace, feats) -> List[Tuple[float, float]]:
    from . import gaps

    if args.section:
        ranges = [parse_range(text) for text in args.section]
        return [(start, feats.duration if end is None else end) for start, end in ranges]
    spans = gaps.music_spans(feats.rms, quiet_db=args.quiet_db, min_gap=args.min_gap)
    if not spans:
        raise SplitterError("no music found in the recording (is it silent?)")
    return [(span.start, span.end) for span in spans]


def _cmd_match(args: argparse.Namespace) -> int:
    from . import features, match

    t = features.format_time
    if args.section:
        for text in args.section:
            parse_range(text)  # a typo is reported before the slow part
    feats, chroma, references = _load_take(args)
    sections = _spans_or_sections(args, feats)
    labels = match.label_spans(chroma, sections, references, args.max_cost, args.min_margin)
    print(f"{plural(len(references), 'reference')}; lower cost is a closer match")
    for label in labels:
        others = "  ".join(f"{shown(c.song)} {c.cost:.3f}" for c in label.candidates[: args.top])
        flag = "" if label.confident else "  (check by ear)"
        print(f"  {t(label.start):>5}-{t(label.end):<5}  {shown(label.title):<16} {others}{flag}")
    return 0


def _cmd_timeline(args: argparse.Namespace) -> int:
    from . import features, match

    t = features.format_time
    feats, chroma, references = _load_take(args)
    rows = match.timeline(chroma, feats.rms, references, window_s=args.window)
    print(f"every {args.window:g} s: best song (z), runner-up (z), level")
    for row in rows:
        second = "" if row.runner_up is None else f"{shown(row.runner_up):<12} {row.runner_up_z:+5.1f}"
        print(f"  {t(row.start):>5}  {shown(row.song):<12} {row.z:+5.1f}   {second}  {row.level_db:4.0f} dB")
    return 0


def _cmd_keycheck(args: argparse.Namespace) -> int:
    from . import features, keycheck

    t = features.format_time
    charts = keycheck.load_charts(args.charts)
    if args.section:
        sections = [parse_range(text) for text in args.section]
    else:
        sections = [(0.0, None)]
    rows = []
    for start, end in sections:
        where = f"{t(start)}-{'end' if end is None else t(end)}"
        try:
            rows.append((where, keycheck.check_file(args.audio, charts, start, end)))
        except (keycheck.SectionTooShortError, keycheck.NoNotesError) as exc:
            raise SplitterError(f"{where}: {exc}") from None
    print("correlation of each section's notes with each chart (1 = perfect, 0 = unrelated)")
    for where, ranking in rows:
        print(f"  {where:<11} " + "  ".join(f"{shown(m.song)} {m.score:+.2f}" for m in ranking[: args.top]))
    return 0


def _reference_files(folder: str) -> List[str]:
    """The audio files `match.load_references` would read from `folder` (none if it is not a folder)."""
    from .match import AUDIO_SUFFIXES

    if not os.path.isdir(folder):
        return []
    return [
        os.path.join(folder, name)
        for name in os.listdir(folder)
        if os.path.splitext(name)[1].lower() in AUDIO_SUFFIXES
    ]


def _cmd_propose(args: argparse.Namespace) -> int:
    check_output_file(args.out, [args.audio, args.charts] + _reference_files(args.refs), "cuts file")
    if not args.out.lower().endswith(".json"):
        raise SplitterError(f"{args.out}: a cuts file is JSON; give a file name ending in .json")
    if os.path.exists(args.out) and not args.force:
        raise SplitterError(f"{args.out} exists; it may hold someone's edits. Use --force to replace it")
    from . import export, features, keycheck, match
    from .propose import propose

    t = features.format_time
    charts = keycheck.load_charts(args.charts) if args.charts else None
    feats = features.features(args.audio, _cache_dir(args))
    references = match.load_references(args.refs, _cache_dir(args))
    found = propose(
        feats,
        references,
        audio_path=args.audio,
        charts=charts,
        quiet_db=args.quiet_db,
        min_gap=args.min_gap,
        max_cost=args.max_cost,
        min_margin=args.min_margin,
    )
    for proposal in found.proposals:
        title, note = shown(proposal.title), shown(proposal.note)
        print(f"  {t(proposal.start):>5}-{t(proposal.end):<5}  {title:<16} {note}")
    source = os.path.relpath(
        os.path.abspath(args.audio), os.path.dirname(os.path.abspath(args.out))
    )
    document = export.cuts_document(
        source,
        [(p.title, p.start, p.end, p.note) for p in found.proposals],
        note="Proposed automatically. Check every title and time before exporting.",
    )
    export.write_json(args.out, document)
    count = plural(len(found.proposals), "proposed cut")
    print(f"wrote {args.out}: {count}. Check and edit it, then run:")
    print(f"  python3 -m splitter export {args.out} --out DIR")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    from . import export

    cutlist = export.load_cuts(args.cuts)
    count = plural(len(cutlist.cuts), "cut")
    print(f"{args.cuts}: valid, {count} to export, {cutlist.skipped} skipped")
    for cut in cutlist.cuts:
        end = "end of recording" if cut.end is None else f"{cut.end:.2f} s"
        print(f"  {shown(export.output_name(cut)):<32} {cut.start:8.2f} s - {end}")
    if os.path.isdir(cutlist.source):
        print(f"note: the source {shown(cutlist.source)} is a folder, not a recording")
    elif not os.path.isfile(cutlist.source):
        print(f"note: the source recording {shown(cutlist.source)} does not exist yet")
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    only = parse_tracks(args.only) if args.only is not None else None
    from . import export

    cutlist = export.load_cuts(args.cuts)
    songs = export.export(cutlist, args.out, only)
    for song in songs:
        extras = []
        if song.clipped_runs or song.clicks:
            extras.append(
                f"repaired {plural(song.clipped_runs, 'clipped run')}, {plural(song.clicks, 'click')}"
            )
        if song.peak_limited:
            extras.append("gain held back by the peak ceiling")
        if song.end_clamped:
            extras.append("end was past the end of the recording")
        print(
            f"  {shown(os.path.basename(song.path)):<32} {song.duration:7.1f} s  gain {song.gain_db:+5.1f} dB"
            + (f"  ({'; '.join(extras)})" if extras else "")
        )
    if songs and songs[0].joined_start is not None:
        print(f"  {export.JOINED_NAME}: every song above, {export.JOINED_GAP_SECONDS:g} s apart. Song starts:")
        for song in songs:
            at = int(song.joined_start)
            print(f"    {at // 3600}:{at % 3600 // 60:02d}:{at % 60:02d}  {shown(song.cut.title)}")
    elif cutlist.joined:
        print(f"  {export.JOINED_NAME} not written: it needs every song, and --only picks some")
    return 0


def _cmd_sync(args: argparse.Namespace) -> int:
    if args.json:
        check_output_file(args.json, [args.first, args.second], "JSON file")
    from . import export, sync

    result = sync.estimate_files(
        args.first, args.second, args.window, args.min_score, args.min_margin
    )
    for line in sync.describe(result, os.path.basename(args.first), os.path.basename(args.second)):
        print(line)
    if args.json:
        export.write_json(
            args.json,
            {
                "first": args.first,
                "second": args.second,
                "offset_s": result.offset,
                "rate": result.rate,
                "drift_ppm": result.drift_ppm,
                "windows_used": result.used,
                "windows_total": len(result.windows),
                "rms_error_ms": result.rms_error_ms,
                "max_error_ms": result.max_error_ms,
                "confidence": result.confidence,
            },
        )
        print(f"wrote {args.json}")
    return 0


def _band_table(args: argparse.Namespace):
    """Measure the recording of the `tone` command, and the --like one if given."""
    from . import tone

    start, end = parse_range(args.section) if args.section else (0.0, None)
    own = tone.band_levels(args.audio, start, end)
    if not args.like:
        return own, None
    if args.like_section:
        start, end = parse_range(args.like_section)
    return own, tone.band_levels(args.like, start, end)


def _cmd_tone(args: argparse.Namespace) -> int:
    if args.like is None:
        for option, given in (("--like-section", args.like_section), ("--curve", args.curve)):
            if given:
                raise SplitterError(f"{option} needs --like, the recording to compare with")
    if args.curve:
        check_output_file(args.curve, [args.audio, args.like], "curve file")
        if not args.curve.lower().endswith(".json"):
            raise SplitterError(f"{args.curve}: a curve file is JSON; give a file name ending in .json")
        if os.path.exists(args.curve) and not args.force:
            raise SplitterError(f"{args.curve} exists; it may hold someone's edits. Use --force to replace it")
    from . import export, tone

    own, like = _band_table(args)
    name = shown(os.path.basename(args.audio))
    if like is None:
        print(f"{name}: level of each third-octave band, relative to its level around 1 kHz")
        print("      Hz   level")
        for hz, level in own:
            print(f"  {hz:6.0f}  {level:+6.1f}")
        return 0
    curve = tone.match_curve(own, like, args.strength, args.max_cut, args.max_boost)
    wanted, gains = dict(like), dict(curve)
    print(
        f"{name} against {shown(os.path.basename(args.like))}: level of each third-octave band, "
        "relative to each recording's level around 1 kHz"
    )
    print("      Hz    this    like    diff  proposed EQ")
    for hz, level in own:
        if hz in gains:
            print(
                f"  {hz:6.0f}  {level:+6.1f}  {wanted[hz]:+6.1f}  {level - wanted[hz]:+6.1f}"
                f"  {gains[hz]:+6.1f} dB"
            )
    if args.curve:
        note = (
            f"Proposed from {os.path.basename(args.audio)} against {os.path.basename(args.like)}, "
            f"strength {args.strength:g}. Check it by ear before using it."
        )
        export.write_json(args.curve, tone.curve_document(curve, note))
        print(f"wrote {args.curve}: {plural(len(curve), 'point')}. Check and edit it, then run:")
        print(f"  python3 -m splitter eq {args.audio} OUTPUT.wav --curve {args.curve}")
    return 0


def _cmd_eq(args: argparse.Namespace) -> int:
    check_output_file(args.output, [args.input, args.curve], "WAV file")
    from . import tone

    points = tone.load_curve(args.curve)
    result = tone.clean_file(args.input, args.output, points, args.gain, args.ceiling)
    how = "given" if args.gain is not None else "to keep the input's level"
    if result.limited_share:
        limiter = (
            f"the limiter turned down {100.0 * result.limited_share:.2f}% of the samples, "
            f"by up to {result.max_reduction_db:.1f} dB"
        )
    else:
        limiter = "the limiter had nothing to do"
    peak = "silent" if result.peak_db is None else f"peak {result.peak_db:+.1f} dBFS"
    print(
        f"wrote {args.output}: same length and timing as the input, gain {result.gain_db:+.1f} dB "
        f"({how}), {peak}; {limiter}"
    )
    return 0


def _cmd_repair(args: argparse.Namespace) -> int:
    check_output_file(args.output, [args.input], "WAV file")
    from . import repair

    result = repair.repair_file(args.input, args.output)
    note = ""
    if result.scale_db < 0:
        what = "the rebuilt peaks fit" if result.clipped_runs else "the peaks fit in 16 bits"
        note = f"; scaled down {-result.scale_db:.1f} dB so {what}"
    print(
        f"wrote {args.output}: {plural(result.clipped_runs, 'clipped run')} rebuilt, "
        f"{plural(result.clicks, 'click')} removed{note}"
    )
    return 0


_TAG_FIELDS = ("title", "artist", "album", "track", "track_total", "year", "genre", "cover")


def _cmd_tag(args: argparse.Namespace) -> int:
    from . import id3

    given = [name for name in _TAG_FIELDS if getattr(args, name) is not None]
    if not given and not args.clear:
        raise SplitterError(
            "nothing to change: give at least one field, for example --title, "
            "or --clear to remove the old tag's fields"
        )
    cover = id3.read_cover(args.cover) if args.cover else None
    tags = id3.Tags(
        title=args.title,
        artist=args.artist,
        album=args.album,
        track=args.track,
        track_total=args.track_total,
        year=args.year,
        genre=args.genre,
        cover=cover,
    )
    result = id3.retag(args.mp3, tags, keep_existing=not args.clear)

    def names(fields: Sequence[str]) -> str:
        return ", ".join(field.replace("_", " ") for field in fields)

    words = [f"wrote {names(given) if given else 'an empty tag'}"]
    if result.kept:
        words.append(f"kept {names(result.kept)} from the old tag")
    if result.dropped:
        words.append(f"dropped {', '.join(result.dropped)}")
    if result.dropped_track_total is not None:
        why = (
            "no track number to go with it"
            if result.track is None
            else f"smaller than the track number {result.track}"
        )
        words.append(f"dropped the old track total {result.dropped_track_total} ({why})")
    if not result.old_tag_complete:
        words.append("part of the old tag could not be read")
    print(f"tagged {args.mp3}: {'; '.join(words)}. Audio bytes unchanged.")
    return 0


def _cmd_covers(args: argparse.Namespace) -> int:
    from . import covers

    log = None if args.no_log else (args.log or str(covers.default_log_path()))
    check_output_file(args.out, [args.audio, log], "cover")
    made = covers.make_cover(
        args.out,
        title=args.title,
        artist=args.artist,
        date=args.date,
        audio=args.audio,
        style=args.style,
        seed=args.seed,
        log_path=log,
        png_size=args.png_size if args.png else None,
    )
    cover = made.cover
    drawn = ""
    if made.envelope is not None:
        drawn = f" from the loudness of {shown(made.envelope.source)} ({plural(len(cover.heights), 'bar')})"
    print(
        f"wrote {made.path}: {cover.style} style{drawn}, seed {cover.seed}, "
        f"palette {cover.palette} ({made.reason})"
    )
    if made.repeats_previous:
        print(
            f"note: the previous cover in the log is also in the {cover.style} style "
            "(--style overrides the rotation)"
        )
    elif args.audio and made.envelope is None:
        print("note: only the waveform style draws the recording; --style waveform asks for it")
    if made.logged is not None:
        print(f"log: {log} ({plural(made.logged, 'cover')})")
    if args.png:
        if made.png:
            print(f"wrote {made.png}: {args.png_size} x {args.png_size} px with {made.png_tool}")
        else:
            print(
                "PNG skipped: no SVG rasterizer found. Install the cairosvg package or "
                "rsvg-convert (part of librsvg) and run this again, or export the SVG as PNG "
                "from a browser or vector editor."
            )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser for all commands."""
    parser = argparse.ArgumentParser(
        prog="python3 -m splitter",
        description=(
            "Help split a long rehearsal or live recording into songs. The tools propose "
            "which song each stretch is and where the gaps are; a person confirms the cut times."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")
    commands.required = True

    demo = commands.add_parser("demo", help="build a synthetic rehearsal and run every step on it")
    demo.add_argument("--out", required=True, metavar="DIR", help="folder for the demo files")
    demo.add_argument(
        "--seed",
        type=_whole(0, MAX_SEED),
        default=7,
        help=f"seed of the synthetic audio, 0 to {MAX_SEED} (default 7)",
    )
    demo.add_argument(
        "--force",
        action="store_true",
        help="write into a folder that is not empty, replacing the demo's own files there",
    )
    demo.set_defaults(func=_cmd_demo)

    gaps = commands.add_parser("gaps", help="list stretches of music and candidate cut points")
    gaps.add_argument("audio", help="the recording")
    _add_gap_options(gaps)
    _add_cache_options(gaps)
    gaps.set_defaults(func=_cmd_gaps)

    match = commands.add_parser("match", help="propose a song for each stretch of music")
    match.add_argument("audio", help="the recording")
    match.add_argument("--refs", required=True, metavar="DIR", help=REFS_HELP)
    match.add_argument(
        "--section",
        action="append",
        metavar="START-END",
        help="score this range instead of the detected stretches; repeatable",
    )
    match.add_argument("--top", type=_whole(1), default=3, help="candidates to show (default 3)")
    _add_gap_options(match)
    _add_match_options(match)
    _add_cache_options(match)
    match.set_defaults(func=_cmd_match)

    timeline = commands.add_parser(
        "timeline", help="show which song each window of the recording resembles"
    )
    timeline.add_argument("audio", help="the recording")
    timeline.add_argument("--refs", required=True, metavar="DIR", help=REFS_HELP)
    timeline.add_argument(
        "--window", type=_positive, default=20.0, help="window length in seconds (default 20)"
    )
    _add_cache_options(timeline)
    timeline.set_defaults(func=_cmd_timeline)

    keycheck = commands.add_parser(
        "keycheck", help="rank chord charts by how well they fit a section"
    )
    keycheck.add_argument("audio", help="the recording")
    keycheck.add_argument("--charts", required=True, metavar="FILE", help=CHARTS_HELP)
    keycheck.add_argument(
        "--section",
        action="append",
        metavar="START-END",
        help="range to check, for example 1:05-2:30; repeatable (default: the whole file)",
    )
    keycheck.add_argument("--top", type=_whole(1), default=3, help="charts to show (default 3)")
    keycheck.set_defaults(func=_cmd_keycheck)

    propose = commands.add_parser(
        "propose", help="write a cuts file of proposed songs and times for a person to check"
    )
    propose.add_argument("audio", help="the recording")
    propose.add_argument("--refs", required=True, metavar="DIR", help=REFS_HELP)
    propose.add_argument(
        "--charts", metavar="FILE", help="chord charts, to add a key check to each note"
    )
    propose.add_argument(
        "--out", required=True, metavar="FILE", help="cuts file to write (ending in .json)"
    )
    propose.add_argument(
        "--force", action="store_true", help="replace an existing cuts file (never an input file)"
    )
    _add_gap_options(propose)
    _add_match_options(propose)
    _add_cache_options(propose)
    propose.set_defaults(func=_cmd_propose)

    validate = commands.add_parser("validate", help="check a cuts file without reading any audio")
    validate.add_argument("cuts", help="the cuts file")
    validate.set_defaults(func=_cmd_validate)

    export = commands.add_parser(
        "export", help="cut, repair, fade and level the songs in a cuts file"
    )
    export.add_argument("cuts", help="the cuts file (see examples/cuts.schema.md)")
    export.add_argument("--out", required=True, metavar="DIR", help="folder for the WAV files")
    export.add_argument("--only", metavar="N,N", help="export only these track numbers")
    export.set_defaults(func=_cmd_export)

    sync = commands.add_parser(
        "sync", help="estimate offset and clock drift between two recordings"
    )
    sync.add_argument("first", help="recording whose clock is kept")
    sync.add_argument("second", help="recording to place on the first one's clock")
    sync.add_argument(
        "--window", type=_positive, default=30.0, help="window length in seconds (default 30)"
    )
    sync.add_argument(
        "--min-score",
        type=_number,
        default=0.25,
        help="lowest correlation for a window to count (default 0.25)",
    )
    sync.add_argument(
        "--min-margin",
        type=_not_negative,
        default=0.08,
        help="smallest lead over a match more than 2 s away (default 0.08)",
    )
    sync.add_argument("--json", metavar="FILE", help="also write the result as JSON")
    sync.set_defaults(func=_cmd_sync)

    repair = commands.add_parser(
        "repair",
        help="declip and declick a whole audio file",
        description=(
            "Declip and declick a whole audio file into a 16-bit WAV file, block by block. "
            "Samples that are not damaged are left as they are (a 16-bit input keeps its exact "
            "values; a deeper one is rounded to 16 bits). Only if rebuilt peaks would pass full "
            "scale is the whole file scaled down, to a peak of -1 dBFS."
        ),
    )
    repair.add_argument("input", help="audio file to repair")
    repair.add_argument("output", help="WAV file to write (16-bit)")
    repair.set_defaults(func=_cmd_repair)

    from .tone import CEILING_DB, MAX_BOOST_DB, MAX_CUT_DB, MAX_GAIN_DB, STRENGTH

    tone = commands.add_parser(
        "tone",
        help="measure a recording's tone, or propose an EQ curve toward another recording",
        description=(
            "Print the level of each third-octave band of a recording. With --like, print the "
            "same for a second recording of the same music (for example the mixing desk's), "
            "the difference, and an EQ curve that would close part of it; --curve writes that "
            "curve to a file for a person to check, and `eq` applies it."
        ),
    )
    tone.add_argument("audio", help="the recording")
    tone.add_argument(
        "--section", metavar="START-END", help="part to measure, for example 1:05-2:30 (default: all)"
    )
    tone.add_argument("--like", metavar="FILE", help="recording whose tone is the target")
    tone.add_argument(
        "--like-section",
        metavar="START-END",
        help="the same music in the --like recording (default: the same times as --section)",
    )
    tone.add_argument("--curve", metavar="FILE", help="write the proposed curve (ending in .json)")
    tone.add_argument(
        "--force", action="store_true", help="replace an existing curve file (never an input file)"
    )
    tone.add_argument(
        "--strength",
        type=_number,
        default=STRENGTH,
        help=f"share of the difference to remove, 0 to 1 (default {STRENGTH:g})",
    )
    tone.add_argument(
        "--max-cut", type=_not_negative, default=MAX_CUT_DB, metavar="DB",
        help=f"largest cut (default {MAX_CUT_DB:g}; at most {MAX_GAIN_DB:g})",
    )
    tone.add_argument(
        "--max-boost", type=_not_negative, default=MAX_BOOST_DB, metavar="DB",
        help=f"largest boost (default {MAX_BOOST_DB:g}; at most {MAX_GAIN_DB:g})",
    )
    tone.set_defaults(func=_cmd_tone)

    eq = commands.add_parser(
        "eq",
        help="apply an EQ curve to a whole file without shifting it in time",
        description=(
            "Apply the EQ curve in a curve file to an audio file and write a 16-bit WAV file "
            "with the same length and timing, so it can replace the sound of the same video. "
            "The filter is linear-phase. Afterwards the level is restored and a look-ahead "
            "limiter holds the peaks under the ceiling."
        ),
    )
    eq.add_argument("input", help="audio file to change")
    eq.add_argument("output", help="WAV file to write (16-bit)")
    eq.add_argument("--curve", required=True, metavar="FILE", help="curve file, as written by `tone --curve`")
    eq.add_argument(
        "--gain", type=_number, metavar="DB",
        help="gain after the EQ (default: whatever keeps the input's overall level)",
    )
    eq.add_argument(
        "--ceiling", type=_number, default=CEILING_DB, metavar="DBFS",
        help=f"highest peak allowed (default {CEILING_DB:g})",
    )
    eq.set_defaults(func=_cmd_eq)

    tag = commands.add_parser(
        "tag",
        help="write an ID3v2.3 tag into an MP3 without re-encoding",
        description=(
            "Write an ID3v2.3 tag into an MP3 file, in place, without touching the audio. "
            "Fields of the old tag that are not given here are kept (title, artist, album, "
            "track, year, genre and front cover); other frames, such as comments or lyrics, "
            "cannot be carried over and are listed as dropped. --clear starts from an empty tag."
        ),
    )
    tag.add_argument("mp3", help="the MP3 file (changed in place)")
    tag.add_argument("--title")
    tag.add_argument("--artist")
    tag.add_argument("--album")
    tag.add_argument("--track", type=_whole(1))
    tag.add_argument("--track-total", type=_whole(1))
    tag.add_argument("--year", type=_whole(1000, 9999))
    tag.add_argument("--genre")
    tag.add_argument("--cover", metavar="IMAGE", help="JPEG or PNG front cover")
    tag.add_argument(
        "--clear", action="store_true", help="discard the old tag instead of keeping its fields"
    )
    tag.set_defaults(func=_cmd_tag)

    from .covers import (
        DEFAULT_ARTIST,
        DEFAULT_TITLE,
        MAX_PNG_SIZE,
        MIN_PNG_SIZE,
        PNG_SIZE,
        STYLES,
    )

    covers = commands.add_parser(
        "covers",
        help="draw a square SVG cover for a recording set",
        description=(
            "Draw a square SVG cover from a title, an artist and a date line, in one of "
            f"these styles: {', '.join(STYLES)}. The waveform style draws the loudness of "
            "the recording given with --audio. Without --style, the next style in the "
            "rotation is used, never the style of the previous cover in the log; a set "
            "already in the log gets its logged cover again. The same words, style, seed "
            "and audio always give the same SVG."
        ),
    )
    covers.add_argument("--out", required=True, metavar="FILE", help="SVG file to write (ending in .svg)")
    covers.add_argument("--title", default=DEFAULT_TITLE, help=f"title (default {DEFAULT_TITLE!r})")
    covers.add_argument(
        "--artist", default=DEFAULT_ARTIST, help=f"artist (default {DEFAULT_ARTIST!r}; '' for none)"
    )
    covers.add_argument("--date", default="", help="date or other short line under the artist (default none)")
    covers.add_argument(
        "--audio",
        metavar="FILE",
        help="the recording, for the waveform style (WAV; other formats need soundfile)",
    )
    covers.add_argument("--style", choices=STYLES, help="style to draw (default: next in the rotation)")
    covers.add_argument(
        "--seed",
        type=_whole(0, MAX_SEED),
        help=f"seed, 0 to {MAX_SEED} (default: derived from the title, artist and date)",
    )
    covers.add_argument(
        "--log",
        metavar="FILE",
        help=(
            "covers log that keeps the rotation (default "
            "$XDG_STATE_HOME/rehearsal-splitter/covers-log.json, or under ~/.local/state)"
        ),
    )
    covers.add_argument("--no-log", action="store_true", help="neither read nor write the covers log")
    covers.add_argument(
        "--png",
        action="store_true",
        help="also write a PNG next to the SVG, if cairosvg or rsvg-convert is available",
    )
    covers.add_argument(
        "--png-size",
        type=_whole(MIN_PNG_SIZE, MAX_PNG_SIZE),
        default=PNG_SIZE,
        metavar="PX",
        help=f"width and height of the PNG in pixels (default {PNG_SIZE})",
    )
    covers.set_defaults(func=_cmd_covers)
    return parser


def _os_message(exc: OSError) -> str:
    """'PATH: reason' for an operating-system error, or its text."""
    if exc.filename and exc.strerror:
        return f"{exc.filename}: {exc.strerror}"
    return str(exc) or type(exc).__name__


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the command line and return the exit status."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command not in PURE_PYTHON_COMMANDS:
        missing = missing_audio_packages()
        if missing:
            print(
                f"error: the '{args.command}' command needs {', '.join(missing)}, which "
                f"{'is' if len(missing) == 1 else 'are'} not installed. Install the audio "
                "packages with: python3 -m pip install -r requirements.txt",
                file=sys.stderr,
            )
            return 3
    try:
        return int(args.func(args) or 0)
    except SplitterError as exc:
        print(f"error: {shown(exc)}", file=sys.stderr)
        return 2
    except ModuleNotFoundError as exc:
        if exc.name in AUDIO_PACKAGES:
            print(
                f"error: the '{args.command}' command needs {exc.name}, which is not installed. "
                "Install the audio packages with: python3 -m pip install -r requirements.txt",
                file=sys.stderr,
            )
            return 3
        raise
    except OSError as exc:
        print(f"error: {shown(_os_message(exc))}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
