"""A synthetic rehearsal with known answers, and the demo that runs on it.

Nothing here is a real recording. Each "song" is a chord progression played
by a simple additive synthesiser with a noise-burst beat. Songs differ in key
and tempo, every performance uses its own random accents, and the rehearsal
plays each song at a different tempo from its reference recording. That makes
the matching problem easy compared with a real room, but it gives exact
ground truth: where every song starts and ends, where the recording clips,
and the offset and clock drift of the second recording.

`numpy.random.RandomState` is used on purpose: its output for a given seed is
frozen, so the demo audio is the same on every numpy version.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import List, Optional, Sequence, TextIO, Tuple, Union

import numpy as np

from . import SplitterError, plural
from .keycheck import chord_tones

PathLike = Union[str, "os.PathLike[str]"]

DEMO_SR = 22050
DEFAULT_SEED = 7
MAX_SEED = 1_000_000
"""Largest seed: every random generator in the demo is seeded from it, and numpy needs seeds below 2**32."""

SONG_LEVEL = 0.5
"""Peak level of every synthetic performance before clipping is applied."""

DRUM_LEVEL = 1.0
"""Loudness of the noise-burst drum relative to the chords."""

ROOM_NOISE = 0.002
"""Amplitude of the noise that runs under the whole rehearsal, gaps included."""


@dataclass(frozen=True)
class Song:
    """A synthetic song: two chord progressions and the order they are played in.

    Attributes:
        name: the song's title.
        key: its key, for the chord chart.
        tempo: beats per minute of the reference performance.
        verse: chords of the verse, one bar (four beats) each.
        chorus: chords of the chorus, one bar each.
        form: the order of sections, 'V' for verse and 'C' for chorus.
    """

    name: str
    key: str
    tempo: float
    verse: Tuple[str, ...]
    chorus: Tuple[str, ...]
    form: str

    def bars(self) -> List[str]:
        """Return the chord of every bar, in playing order."""
        chords: List[str] = []
        for letter in self.form:
            chords.extend(self.verse if letter == "V" else self.chorus)
        return chords

    def chart_line(self) -> str:
        """Return this song's line for a chart file (see `keycheck`)."""
        chords = " ".join(self.verse) + " | " + " ".join(self.chorus)
        return f"{self.name}\t{self.tempo:g}\t{self.key}\t{chords}"


SONGS: Tuple[Song, ...] = (
    Song("Song A", "G", 96.0, ("G", "Em", "C", "D"), ("C", "G", "D", "G"), "VVCVCC"),
    Song("Song B", "Dm", 120.0, ("Dm", "Bb", "F", "C"), ("Gm", "Dm", "A7", "Dm"), "VVCVCCVC"),
    Song("Song C", "A", 84.0, ("A", "F#m", "D", "E"), ("D", "A", "E7", "A"), "VCVCC"),
    # Song D shares its key signature with Song A on purpose: they use the same
    # seven notes, so the key check barely separates them and the chroma
    # matcher has to.
    Song("Song D", "Em", 132.0, ("Em", "C", "G", "D"), ("Am", "Em", "D", "Em"), "VVCVCCVC"),
)
"""The songs that have a reference recording and a chord chart."""

JAM = Song("Jam", "Eb", 104.0, ("Eb", "Cm", "Ab", "Bb"), ("Ab", "Eb", "Bb", "Cm"), "VCV")
"""Played in the rehearsal but has no reference and no chart: it should stay 'Unknown'."""

# (song, tempo relative to the reference, seconds of quiet before it)
REHEARSAL_PLAN: Tuple[Tuple[Song, float, float], ...] = (
    (SONGS[0], 1.05, 3.0),
    (SONGS[1], 0.92, 6.0),
    (SONGS[2], 1.10, 4.5),
    (JAM, 1.00, 8.0),
    (SONGS[3], 0.96, 5.0),
)
TAIL_SILENCE = 3.0
CLIPPED_SONG = "Song B"
CLIP_START, CLIP_LENGTH, CLIP_GAIN = 20.0, 8.0, 6.0
"""The overloaded passage: seconds into the song, its length, and the gain applied."""

SYNC_OFFSET = 2.75
"""Seconds of the rehearsal that pass before the second recording starts."""

SYNC_DRIFT_PPM = 50.0
"""How much faster the first recorder's clock runs than the second's, in parts per million."""


@dataclass(frozen=True)
class Segment:
    """Ground truth for one song in the synthetic rehearsal."""

    title: str
    start: float
    end: float
    has_reference: bool


@dataclass(frozen=True)
class Rehearsal:
    """The synthetic rehearsal and everything that is known about it.

    Attributes:
        audio: the recording as it was "captured", clipped passage included.
        clean: the same audio before clipping, for measuring the repair.
        sr: sample rate.
        segments: where each song really starts and ends.
        clipped: (start, end) of the overloaded passage in seconds.
    """

    audio: np.ndarray
    clean: np.ndarray
    sr: int
    segments: Tuple[Segment, ...]
    clipped: Tuple[float, float]


def check_seed(seed: int) -> None:
    """Raise SplitterError unless `seed` is a whole number from 0 to `MAX_SEED`."""
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= MAX_SEED:
        raise SplitterError(f"seed must be a whole number from 0 to {MAX_SEED}, got {seed!r}")


def _tone(
    frequency: float,
    samples: int,
    sr: int,
    levels: Sequence[float] = (1.0, 0.5, 0.33, 0.25),
) -> np.ndarray:
    """A note made of harmonics; `levels` gives the loudness of each one."""
    t = np.arange(samples) / sr
    wave = np.zeros(samples)
    for harmonic, level in enumerate(levels, start=1):
        wave += level * np.sin(2.0 * np.pi * frequency * harmonic * t)
    return wave


def _envelope(samples: int, sr: int, decay_s: float) -> np.ndarray:
    """Fast attack, exponential decay, short release so that notes do not click."""
    t = np.arange(samples) / sr
    env = np.exp(-t / decay_s)
    attack = min(samples, max(1, int(0.008 * sr)))
    env[:attack] *= np.linspace(0.0, 1.0, attack)
    release = min(samples, max(1, int(0.015 * sr)))
    env[-release:] *= np.linspace(1.0, 0.0, release)
    return env


def _midi_to_hz(note: float) -> float:
    return 440.0 * 2.0 ** ((note - 69.0) / 12.0)


def render_song(song: Song, sr: int = DEMO_SR, tempo_scale: float = 1.0, seed: int = 0) -> np.ndarray:
    """Synthesise one performance of a song as mono float64 audio peaking at `SONG_LEVEL`.

    Each beat plays the bar's chord (bass note plus chord tones) with a random
    accent, a noise burst for the drum, and sometimes an off-beat melody note
    (a chord tone or a neighbouring note) and ghost hit. The seed also sets
    the instrument's tone colour. Two calls with different seeds give two
    different performances of the same song.

    Args:
        song: what to play.
        sr: sample rate.
        tempo_scale: 1.1 plays ten percent faster than the song's tempo.
        seed: seed for accents, melody and noise.
    """
    if tempo_scale <= 0:
        raise ValueError("tempo_scale must be positive")
    rng = np.random.RandomState(seed)
    colour = (1.0, rng.uniform(0.3, 0.7), rng.uniform(0.15, 0.45), rng.uniform(0.1, 0.3))
    beat = int(round(sr * 60.0 / (song.tempo * tempo_scale)))
    half = beat // 2
    bars = song.bars()
    out = np.zeros(len(bars) * 4 * beat + beat)
    for bar, chord in enumerate(bars):
        classes = [pitch_class for pitch_class, _ in chord_tones(chord)]
        notes = [36 + classes[0]] + [48 + pitch_class for pitch_class in classes]
        for beat_in_bar in range(4):
            at = (bar * 4 + beat_in_bar) * beat
            accent = rng.uniform(0.55, 1.0)
            strum = sum(_tone(_midi_to_hz(note), beat, sr, colour) for note in notes)
            out[at : at + beat] += accent * strum * _envelope(beat, sr, 0.5)
            out[at : at + beat] += (
                DRUM_LEVEL * rng.uniform(0.6, 1.6) * rng.standard_normal(beat) * _envelope(beat, sr, 0.03)
            )
            if rng.uniform() < 0.6:
                melody = 60 + classes[rng.randint(len(classes))] + rng.choice((0, 0, 0, -2, 2))
                out[at + half : at + half + half] += (
                    1.5 * _tone(_midi_to_hz(melody), half, sr, colour) * _envelope(half, sr, 0.2)
                )
            if rng.uniform() < 0.4:
                out[at + half : at + half + half] += (
                    DRUM_LEVEL * rng.uniform(0.3, 0.7) * rng.standard_normal(half) * _envelope(half, sr, 0.02)
                )
    return out * (SONG_LEVEL / np.abs(out).max())


def _noodle(samples: int, sr: int, rng: np.random.RandomState) -> np.ndarray:
    """A few quiet stray notes, as when someone tunes between songs."""
    out = np.zeros(samples)
    length = min(samples, int(0.6 * sr))
    for _ in range(4):
        at = rng.randint(0, max(1, samples - length))
        note = 52 + rng.randint(0, 12)
        out[at : at + length] += 0.006 * _tone(_midi_to_hz(note), length, sr) * _envelope(length, sr, 0.3)
    return out


def build_rehearsal(sr: int = DEMO_SR, seed: int = DEFAULT_SEED) -> Rehearsal:
    """Build the synthetic rehearsal described by `REHEARSAL_PLAN`.

    The songs are separated by quiet gaps (room noise, plus stray notes in
    the long gap). One passage of one song is amplified and hard-clipped, as
    if the recorder overloaded.
    """
    rng = np.random.RandomState(seed)
    pieces: List[np.ndarray] = []
    segments: List[Segment] = []
    clipped = (0.0, 0.0)
    position = 0
    known = {song.name for song in SONGS}
    for index, (song, tempo_scale, quiet) in enumerate(REHEARSAL_PLAN):
        gap = np.zeros(int(quiet * sr))
        if quiet >= 7.0:
            gap += _noodle(len(gap), sr, rng)
        pieces.append(gap)
        position += len(gap)
        performance = render_song(song, sr, tempo_scale, seed=seed * 100 + index)
        if song.name == CLIPPED_SONG:
            first = int(CLIP_START * sr)
            last = first + int(CLIP_LENGTH * sr)
            performance[first:last] *= CLIP_GAIN
            clipped = ((position + first) / sr, (position + last) / sr)
        segments.append(
            Segment(song.name, position / sr, (position + len(performance)) / sr, song.name in known)
        )
        pieces.append(performance)
        position += len(performance)
    pieces.append(np.zeros(int(TAIL_SILENCE * sr)))
    clean = np.concatenate(pieces)
    clean += ROOM_NOISE * rng.standard_normal(len(clean))
    return Rehearsal(
        audio=np.clip(clean, -1.0, 1.0),
        clean=clean,
        sr=sr,
        segments=tuple(segments),
        clipped=clipped,
    )


def second_recording(
    audio: np.ndarray,
    sr: int,
    offset: float = SYNC_OFFSET,
    drift_ppm: float = SYNC_DRIFT_PPM,
    seed: int = DEFAULT_SEED,
) -> np.ndarray:
    """Simulate another device recording the same performance.

    The second device starts `offset` seconds late and its clock runs slow by
    `drift_ppm` parts per million, so that

        time on the first recording = offset + (1 + drift_ppm / 1e6) * time on the second

    Its microphone is duller (a one-pole low-pass) and noisier, and its
    automatic gain scales the whole recording to peak at 0.5, so it does not
    clip where the first recorder did.
    """
    from scipy.signal import lfilter

    rate = 1.0 + drift_ppm / 1e6
    count = int((len(audio) / sr - offset) / rate * sr)
    if count <= 0:
        raise ValueError("offset is longer than the recording")
    times = offset + rate * np.arange(count) / sr
    copy = np.interp(times * sr, np.arange(len(audio)), audio)
    copy = lfilter([0.25], [1.0, -0.75], copy)
    peak = float(np.abs(copy).max())
    if peak > 0:
        copy *= 0.5 / peak
    rng = np.random.RandomState(seed + 1)
    return copy + 0.005 * rng.standard_normal(count)


def chart_text(songs: Sequence[Song] = SONGS) -> str:
    """Return the chart file for the synthetic songs."""
    header = "# song\ttempo\tkey\tchords (one per bar; | separates verse and chorus)\n"
    return header + "".join(song.chart_line() + "\n" for song in songs)


def snr_db(clean: np.ndarray, test: np.ndarray) -> float:
    """Signal-to-error ratio of `test` against `clean`, in dB (higher is better)."""
    error = float(np.sum((np.asarray(test, dtype=np.float64) - clean) ** 2))
    signal = float(np.sum(np.asarray(clean, dtype=np.float64) ** 2))
    if error <= 0.0:
        return float("inf")
    return 10.0 * np.log10(signal / error)


@dataclass(frozen=True)
class DemoFiles:
    """Paths of the files `write_demo_files` creates."""

    folder: str
    rehearsal: str
    second: str
    refs: str
    charts: str
    truth: str


@dataclass(frozen=True)
class DemoReport:
    """The numbers the demo prints, for tests and for the README.

    Attributes:
        spans_found: stretches of music found.
        songs: songs actually played.
        boundary_errors: |found - true| for every start and end, in seconds.
        named_correctly: songs with a reference that were given the right name.
        with_reference: songs played that have a reference.
        unknown_kept: songs without a reference that were left as 'Unknown'.
        key_check_top: songs whose own chart ranked first in the key check.
        sync_offset_error_ms: estimated minus true offset.
        sync_drift_error_ppm: estimated minus true drift.
        sync_confidence: the sync result's confidence word.
        snr_before_db: clipped passage against the clean signal.
        snr_after_db: the same passage after repair.
        exported: number of WAV files written.
        cover_bars_in_gaps: waveform-cover bars that lie wholly inside a quiet gap.
        cover_gap_height: their mean height, from 0 to 1.
        cover_bars_in_songs: bars that lie wholly inside a song.
        cover_song_height: their mean height.
    """

    spans_found: int
    songs: int
    boundary_errors: Tuple[float, ...]
    named_correctly: int
    with_reference: int
    unknown_kept: int
    key_check_top: int
    sync_offset_error_ms: float
    sync_drift_error_ppm: float
    sync_confidence: str
    snr_before_db: float
    snr_after_db: float
    exported: int
    cover_bars_in_gaps: int
    cover_gap_height: float
    cover_bars_in_songs: int
    cover_song_height: float


def check_demo_folder(folder: PathLike, force: bool = False) -> None:
    """Refuse a demo folder that is a file, or that already holds files, unless `force`.

    The demo writes a cuts file among others, and a person may have edited
    the one a previous run left there, so it is replaced only on request.

    Raises:
        SplitterError: `folder` is a file, or is not empty and `force` is False.
    """
    root = os.fspath(folder)
    if os.path.exists(root) and not os.path.isdir(root):
        raise SplitterError(f"{root} exists and is not a folder; give a folder for the demo files")
    if not force and os.path.isdir(root) and os.listdir(root):
        raise SplitterError(
            f"{root} is not empty; the demo would replace files in it, cuts.json among them. "
            "Give a new folder, or use --force to write there anyway"
        )


def write_demo_files(
    folder: PathLike, seed: int = DEFAULT_SEED, force: bool = False
) -> Tuple[DemoFiles, Rehearsal]:
    """Write the synthetic rehearsal, a second recording, references, charts and the truth.

    Files written into `folder`:

    * rehearsal.wav: the recording to split, with the overloaded passage;
    * second-recording.wav: another device's copy of the same performance,
      starting `SYNC_OFFSET` seconds late with a clock off by `SYNC_DRIFT_PPM`;
    * refs/<song>.wav: one separate performance of each known song;
    * songs.tsv: chord charts of the known songs;
    * truth.json: where everything really is.

    Raises:
        SplitterError: the seed is out of range, or `folder` is refused by
            `check_demo_folder` (a file, or not empty without `force`).
    """
    from .atomic import atomic_open
    from .export import write_json, write_wav

    check_seed(seed)
    check_demo_folder(folder, force)
    root = os.fspath(folder)
    rehearsal = build_rehearsal(seed=seed)
    files = DemoFiles(
        folder=root,
        rehearsal=os.path.join(root, "rehearsal.wav"),
        second=os.path.join(root, "second-recording.wav"),
        refs=os.path.join(root, "refs"),
        charts=os.path.join(root, "songs.tsv"),
        truth=os.path.join(root, "truth.json"),
    )
    os.makedirs(files.refs, exist_ok=True)
    write_wav(files.rehearsal, rehearsal.audio, rehearsal.sr)
    second = second_recording(rehearsal.clean, rehearsal.sr, seed=seed)
    write_wav(files.second, second, rehearsal.sr)
    noise = np.random.RandomState(seed + 2)
    for index, song in enumerate(SONGS):
        take = render_song(song, rehearsal.sr, seed=seed * 1000 + index)
        take = take + ROOM_NOISE * noise.standard_normal(len(take))
        write_wav(os.path.join(files.refs, f"{song.name}.wav"), take, rehearsal.sr)
    with atomic_open(files.charts, "w", encoding="utf-8") as handle:
        handle.write(chart_text())
    write_json(
        files.truth,
        {
            "songs": [
                {
                    "title": s.title,
                    "start": round(s.start, 3),
                    "end": round(s.end, 3),
                    "has_reference": s.has_reference,
                }
                for s in rehearsal.segments
            ],
            "clipped": [round(rehearsal.clipped[0], 3), round(rehearsal.clipped[1], 3)],
            "second_recording": {"offset_s": SYNC_OFFSET, "drift_ppm": SYNC_DRIFT_PPM},
        },
    )
    return files, rehearsal


def cover_bars(
    heights: Sequence[float], duration: float, segments: Sequence[Segment]
) -> Tuple[List[float], List[float]]:
    """Split waveform bar heights into bars wholly inside a gap and bars wholly inside a song.

    Bar i covers the i-th of len(heights) equal slices of the recording; a
    bar that straddles a song's start or end is in neither list.
    """
    songs = [(s.start, s.end) for s in segments]
    gaps = [(0.0, segments[0].start)] if segments else [(0.0, duration)]
    gaps += [(a.end, b.start) for a, b in zip(segments, segments[1:])]
    if segments:
        gaps.append((segments[-1].end, duration))
    in_gaps: List[float] = []
    in_songs: List[float] = []
    for index, height in enumerate(heights):
        start = index * duration / len(heights)
        end = (index + 1) * duration / len(heights)
        if any(a <= start and end <= b for a, b in gaps):
            in_gaps.append(height)
        elif any(a <= start and end <= b for a, b in songs):
            in_songs.append(height)
    return in_gaps, in_songs


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def _nearest(segments: Sequence[Segment], start: float, end: float) -> Segment:
    """The true segment that overlaps a found span the most."""
    return max(segments, key=lambda s: min(s.end, end) - max(s.start, start))


def _clock(seconds: float) -> str:
    """m:ss.ss, for comparing found and true times to the hundredth of a second."""
    hundredths = int(round(max(0.0, seconds) * 100))
    return f"{hundredths // 6000}:{hundredths % 6000 / 100:05.2f}"


def run(
    folder: PathLike,
    seed: int = DEFAULT_SEED,
    out: Optional[TextIO] = None,
    force: bool = False,
) -> DemoReport:
    """Build the synthetic rehearsal, run every step on it, and print found versus true.

    Steps: write the files, find stretches of music and gaps, name each
    stretch against the references, check keys against the charts, sync the
    second recording, measure the repair, write a proposed cuts file and
    export it, and draw a waveform cover from the rehearsal's loudness.

    Args:
        folder: where to write everything (created if needed). It must be
            empty or new unless `force` is True.
        seed: seed of the synthetic audio.
        out: where to print; standard output by default.
        force: write into a folder that already holds files.

    Raises:
        SplitterError: the seed is out of range, or the folder is refused
            (see `check_demo_folder`).
    """
    from . import covers, export, features, keycheck, match, repair, sync
    from .propose import propose

    out = out or sys.stdout

    def say(line: str = "") -> None:
        print(line, file=out)

    check_seed(seed)
    t = features.format_time
    files, rehearsal = write_demo_files(folder, seed, force)
    truth = rehearsal.segments
    with_reference = sum(s.has_reference for s in truth)
    say(f"Wrote the synthetic rehearsal and its references to {files.folder}")
    say(
        f"  rehearsal.wav {t(len(rehearsal.audio) / rehearsal.sr)} long, "
        f"{plural(len(truth), 'song')} ({with_reference} with a reference recording)"
    )

    feats = features.features(files.rehearsal)
    references = match.load_references(files.refs)
    charts = keycheck.load_charts(files.charts)
    found = propose(feats, references, audio_path=files.rehearsal, charts=charts)
    spans = found.spans

    say()
    say("1. Stretches of music, from loudness (gaps.music_spans)")
    say(f"   {'found':<17}  {'true':<17}  {'start err':>9}  {'end err':>8}")
    errors: List[float] = []
    for span in spans:
        real = _nearest(truth, span.start, span.end)
        errors.extend((abs(span.start - real.start), abs(span.end - real.end)))
        found_text = f"{_clock(span.start)} - {_clock(span.end)}"
        true_text = f"{_clock(real.start)} - {_clock(real.end)}"
        say(
            f"   {found_text:<17}  {true_text:<17}  "
            f"{span.start - real.start:+7.2f} s  {span.end - real.end:+6.2f} s"
        )
    cut_points = ", ".join(f"{g.cut:.1f} s" for g in found.found_gaps) or "none"
    say(f"   candidate cut points: {cut_points}")

    say()
    say("2. Proposed names (match.label_spans) and key check (keycheck.rank_charts)")
    say(f"   {'true':<8} {'proposed':<10} {'cost':>6}  {'runner-up':<13}  key check: best two charts")
    named = unknown_kept = key_top = 0
    for proposal in found.proposals:
        label = proposal.label
        real = _nearest(truth, label.start, label.end)
        best = label.candidates[0]
        if real.has_reference and label.title == real.title:
            named += 1
        if not real.has_reference and not label.confident:
            unknown_kept += 1
        if real.has_reference and proposal.key is not None and proposal.key[0].song == real.title:
            key_top += 1
        if proposal.key is None:
            key_text = "skipped (too short)"
        else:
            key_text = ", ".join(f"{m.song} {m.score:+.2f}" for m in proposal.key[:2])
        if len(label.candidates) > 1:
            second = label.candidates[1]
            runner_up = f"{second.song} {second.cost:.3f}"
        else:
            runner_up = "none"
        say(f"   {real.title:<8} {label.title:<10} {best.cost:6.3f}  {runner_up:<13}  {key_text}")

    result = sync.estimate_files(files.rehearsal, files.second)
    offset_error = (result.offset - SYNC_OFFSET) * 1000.0
    drift_error = result.drift_ppm - SYNC_DRIFT_PPM
    say()
    say("3. Sync of second-recording.wav (sync.estimate)")
    say(f"   offset {result.offset * 1000:8.1f} ms   true {SYNC_OFFSET * 1000:8.1f} ms   "
        f"error {offset_error:+.2f} ms")
    say(f"   drift  {result.drift_ppm:+8.1f} ppm  true {SYNC_DRIFT_PPM:+8.1f} ppm  "
        f"error {drift_error:+.2f} ppm")
    say(f"   {result.used} of {plural(len(result.windows), 'window')} used, scatter "
        f"{result.rms_error_ms:.2f} ms rms, confidence {result.confidence}")
    if result.used < len(result.windows):
        say("   (the other windows were ambiguous: these songs repeat the same bars)")

    first = int(rehearsal.clipped[0] * rehearsal.sr)
    last = int(rehearsal.clipped[1] * rehearsal.sr)
    fixed = repair.repair(rehearsal.audio, rehearsal.sr)
    before = snr_db(rehearsal.clean[first:last], rehearsal.audio[first:last])
    after = snr_db(rehearsal.clean[first:last], fixed.audio[first:last])
    say()
    say(f"4. Repair of the overloaded passage {t(rehearsal.clipped[0])}-{t(rehearsal.clipped[1])} "
        "(repair.repair)")
    say(f"   {plural(fixed.clipped_runs, 'clipped run')} rebuilt, {plural(fixed.clicks, 'click')} removed")
    say(f"   signal-to-error ratio against the clean signal: {before:.1f} dB before, "
        f"{after:.1f} dB after")

    cuts_path = os.path.join(files.folder, "cuts.json")
    export.write_json(
        cuts_path,
        export.cuts_document(
            "rehearsal.wav",
            [(p.title, p.start, p.end, p.note) for p in found.proposals],
            note="Proposed by the demo. A person checks titles and times.",
        ),
    )
    songs_dir = os.path.join(files.folder, "songs")
    written = export.export(export.load_cuts(cuts_path), songs_dir)
    say()
    say("5. Export of the proposed cuts.json (export.export)")
    for song in written:
        say(f"   {os.path.basename(song.path):<16} {song.duration:6.1f} s  gain {song.gain_db:+5.1f} dB"
            + (f"  repaired {plural(song.clipped_runs, 'clipped run')}" if song.clipped_runs else ""))

    made = covers.make_cover(
        os.path.join(files.folder, "cover.svg"),
        title="Rehearsal",
        artist=covers.DEFAULT_ARTIST,
        date=f"Synthetic demo, seed {seed}",
        audio=files.rehearsal,
        style="waveform",
        seed=seed,
    )
    assert made.envelope is not None
    heights = made.cover.heights
    in_gaps, in_songs = cover_bars(heights, made.envelope.duration, truth)
    say()
    say("6. Cover from the loudness of rehearsal.wav (covers.make_cover)")
    say(f"   cover.svg: waveform style, {plural(len(heights), 'bar')}, palette {made.cover.palette}")
    say(
        f"   bar height (0 to 1): mean {_mean(in_gaps):.2f} over the {len(in_gaps)} bars inside gaps, "
        f"{_mean(in_songs):.2f} over the {len(in_songs)} inside songs"
    )

    without_reference = len(truth) - with_reference
    say()
    say(
        f"Summary: {len(spans)} of {plural(len(truth), 'song')} found as stretches of music, "
        f"boundaries within {max(errors):.2f} s; {named} of {with_reference} known songs "
        f"named correctly; {unknown_kept} of {plural(without_reference, 'song')} without a "
        "reference left as Unknown."
    )
    return DemoReport(
        spans_found=len(spans),
        songs=len(truth),
        boundary_errors=tuple(errors),
        named_correctly=named,
        with_reference=with_reference,
        unknown_kept=unknown_kept,
        key_check_top=key_top,
        sync_offset_error_ms=offset_error,
        sync_drift_error_ppm=drift_error,
        sync_confidence=result.confidence,
        snr_before_db=before,
        snr_after_db=after,
        exported=len(written),
        cover_bars_in_gaps=len(in_gaps),
        cover_gap_height=_mean(in_gaps),
        cover_bars_in_songs=len(in_songs),
        cover_song_height=_mean(in_songs),
    )
