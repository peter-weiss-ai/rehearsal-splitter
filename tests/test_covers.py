"""Tests for splitter.covers and the `covers` command: escaping, determinism, rotation, waveform, PNG.

Everything here is plain Python: the test recordings are written with the
`wave` module, so these tests run without numpy.
"""
import array
import contextlib
import hashlib
import io
import json
import math
import os
import random
import shutil
import socket
import subprocess
import sys
import tempfile
import types
import unittest
import wave
import xml.etree.ElementTree as ET
from unittest import mock

from support import ROOT

from splitter import SplitterError, covers
from splitter.__main__ import main

SVG = "{http://www.w3.org/2000/svg}"
ALLOWED_TAGS = {
    "svg", "title", "desc", "defs", "linearGradient", "stop", "rect", "path", "polygon", "circle", "g", "text",
}
NASTY = (
    "Rock & Roll",
    "<script>alert(1)</script>",
    'He said "encore"',
    "It's late",
    "]]> <!-- --> <![CDATA[ x ]]>",
    'a<b>c&d"e\'f',
    "&amp; is already escaped",
    'x" onload="alert(1)',
)
ENVELOPE = covers.Envelope(tuple(0.5 * (1 + math.sin(i / 7.0)) for i in range(covers.BARS)), 300.0, "take.wav")
TILES_SEED_7_SHA256 = "47092b310bc8f271adf71d8971e185535ce0517dd9fd884e031d36c26ad10681"
"""sha256 of the tiles cover of `_text()` with seed 7, recorded with Python 3.9 and 3.13."""


def _text(title="Set one", artist="The Demo Band", date="March 2030"):
    return covers.cover_text(title, artist, date)


def _run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        status = main(list(argv))
    return status, out.getvalue(), err.getvalue()


def write_wav(path, signal, rate=8000, width=2, channels=1):
    """Write mono `signal` (floats in -1..1) as PCM WAV, the same samples on every channel."""
    if width == 1:
        data = bytes(int(round(x * 127)) + 128 for x in signal for _ in range(channels))
    else:
        top = 2 ** (8 * width - 1) - 1
        data = b"".join(
            int(round(x * top)).to_bytes(width, "little", signed=True) for x in signal for _ in range(channels)
        )
    with wave.open(path, "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(width)
        out.setframerate(rate)
        out.writeframes(data)


def sine(seconds, amplitude, rate=8000, frequency=440.0):
    return [amplitude * math.sin(2 * math.pi * frequency * i / rate) for i in range(int(seconds * rate))]


def bar_rects(svg_text):
    root = ET.fromstring(svg_text.encode("utf-8"))
    return [float(rect.get("height")) for rect in root.iter(SVG + "rect") if rect.get("class") == "bar"]


class TextTest(unittest.TestCase):
    def test_titles_with_markup_characters_give_valid_xml(self):
        for style in covers.STYLES:
            for nasty in NASTY:
                with self.subTest(style=style, text=nasty):
                    text = covers.cover_text(nasty, nasty[:40], nasty[:40])
                    svg = covers.render(style, text, 3, ENVELOPE).svg
                    root = ET.fromstring(svg.encode("utf-8"))
                    self.assertEqual(root.tag, SVG + "svg")
                    self.assertEqual({element.tag[len(SVG):] for element in root.iter()} - ALLOWED_TAGS, set())
                    label = root.find(SVG + "title").text
                    self.assertEqual(label, " - ".join((text.title, text.artist, text.date)))
                    shown = " ".join(t.text for t in root.iter(SVG + "text") if t.get("fill") != "none")
                    for word in text.title.split():
                        self.assertIn(word, shown)

    def test_control_characters_and_lone_surrogates_are_removed(self):
        text = covers.cover_text("Tab\there\nnew\x00line\x07 \udcff\ufffe end", "", "")
        self.assertEqual(text.title, "Tab here newline end")
        svg = covers.render("tiles", text, 1).svg
        ET.fromstring(svg.encode("utf-8"))
        # A file name goes into the description; its control characters are removed too.
        named = covers.Envelope(ENVELOPE.levels, 300.0, "take\x1b]0;hi\x07.wav")
        root = ET.fromstring(covers.render("waveform", text, 1, named).svg.encode("utf-8"))
        self.assertIn("loudness of take]0;hi.wav,", root.find(SVG + "desc").text)
        # Only combining marks have no width; every style still draws them.
        for style in covers.STYLES:
            with self.subTest(style=style):
                marks = covers.cover_text("\u0301", "\u0301", "\u0301")
                ET.fromstring(covers.render(style, marks, 1, ENVELOPE).svg.encode("utf-8"))

    def test_empty_and_too_long_text_is_refused(self):
        with self.assertRaisesRegex(SplitterError, "title is empty"):
            covers.cover_text(" \n\t", "x", "")
        with self.assertRaisesRegex(SplitterError, "the limit is 120"):
            covers.cover_text("x" * 121)
        with self.assertRaisesRegex(SplitterError, "artist is 81 characters"):
            covers.cover_text("t", "y" * 81)
        self.assertEqual(covers.cover_text("t", "", "").artist, "")

    def test_fonts_are_generic_and_nothing_outside_the_file_is_referenced(self):
        for style in covers.STYLES:
            with self.subTest(style=style):
                svg = covers.render(style, _text(), 11, ENVELOPE).svg
                root = ET.fromstring(svg.encode("utf-8"))
                families = {t.get("font-family") for t in root.iter(SVG + "text")}
                self.assertTrue(families <= set(covers.GENERIC_FONTS), families)
                banned_words = ("href", "@import", "@font-face", "<image", "<style", "<script", "<foreignObject")
                for banned in banned_words:
                    self.assertNotIn(banned, svg)
                body = svg.split("<svg ", 1)[1].replace('xmlns="http://www.w3.org/2000/svg"', "")
                self.assertNotIn("http", body)
                self.assertEqual(body.count("url("), body.count("url(#"))

    def test_line_fitting(self):
        lines, size = covers.fit_lines("Set number one", 860, 84, 40, 3)
        self.assertEqual(lines, ["Set number one"])
        lines, _ = covers.fit_lines("aaa bbb ccc ddd", 100, 200, 10, 2)
        self.assertEqual(lines, ["aaa bbb", "ccc ddd"])  # even lines, not a greedy 3 + 1
        words = " ".join(["word"] * 40)
        lines, size = covers.fit_lines(words, 860, 84, 40, 3)
        self.assertEqual(len(lines), 3)
        self.assertTrue(lines[-1].endswith("…"))
        self.assertEqual(size, 40)
        lines, size = covers.fit_lines("x" * 100, 860, 84, 40, 3)
        self.assertEqual(lines, ["x" * 100])
        self.assertLess(size, 40)
        self.assertLessEqual(covers.em_width("x" * 100) * size, 860 + 1e-9)

    def test_long_titles_stay_inside_the_cover(self):
        titles = ("w" * 120, "Supercalifragilistic " * 5, "音楽" * 30, "a " * 59 + "z")
        for style in ("tiles", "type", "waveform"):
            for title in titles:
                with self.subTest(style=style, title=title[:12]):
                    text = covers.cover_text(title.strip(), "The Demo Band " * 5, "x" * 40)
                    root = ET.fromstring(covers.render(style, text, 5, ENVELOPE).svg.encode("utf-8"))
                    for element in root.iter(SVG + "text"):
                        if element.get("fill") == "none":
                            continue  # the decorative outline rows run off the edge on purpose
                        x, y, size = (float(element.get(k)) for k in ("x", "y", "font-size"))
                        mono = element.get("font-family") == "monospace"
                        right = x + covers.em_width(element.text, monospace=mono) * size
                        self.assertGreaterEqual(x, 0)
                        self.assertLessEqual(right, covers.SIZE - covers.MARGIN + 0.5)
                        self.assertTrue(size <= y <= covers.SIZE, (y, size))

    def test_palettes_keep_text_readable(self):
        def luminance(colour):
            channels = [int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
            linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
            return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

        for palette in covers.PALETTES:
            with self.subTest(palette=palette.name):
                light, dark = sorted((luminance(palette.ink), luminance(palette.background)), reverse=True)
                self.assertGreaterEqual((light + 0.05) / (dark + 0.05), 4.5)


class DeterminismTest(unittest.TestCase):
    def test_same_seed_gives_the_same_svg(self):
        for style in covers.STYLES:
            with self.subTest(style=style):
                first = covers.render(style, _text(), 42, ENVELOPE).svg
                second = covers.render(style, _text(), 42, ENVELOPE).svg
                self.assertEqual(first, second)
                self.assertNotEqual(first, covers.render(style, _text(), 43, ENVELOPE).svg)

    def test_the_styles_are_distinct(self):
        shapes = {}
        for style in covers.STYLES:
            root = ET.fromstring(covers.render(style, _text(), 42, ENVELOPE).svg.encode("utf-8"))
            shapes[style] = sorted({element.tag[len(SVG):] for element in root.iter()})
        self.assertIn("path", shapes["tiles"])
        self.assertIn("linearGradient", shapes["bands"])
        self.assertIn("circle", shapes["rings"])
        self.assertNotIn("circle", shapes["type"])
        self.assertIn("linearGradient", shapes["waveform"])

    def test_same_svg_in_a_new_process_with_another_hash_seed(self):
        code = (
            "import hashlib, math\n"
            "from splitter import covers\n"
            "levels = tuple(0.5 * (1 + math.sin(i / 7.0)) for i in range(covers.BARS))\n"
            "env = covers.Envelope(levels, 300.0, 'take.wav')\n"
            "text = covers.cover_text('Set one', 'The Demo Band', 'March 2030')\n"
            "svgs = ''.join(covers.render(s, text, 42, env).svg for s in covers.STYLES)\n"
            "print(hashlib.sha256(svgs.encode()).hexdigest())\n"
        )
        here = hashlib.sha256(
            "".join(covers.render(s, _text(), 42, ENVELOPE).svg for s in covers.STYLES).encode()
        ).hexdigest()
        for hash_seed in ("0", "12345"):
            with self.subTest(hash_seed=hash_seed):
                env = dict(os.environ, PYTHONHASHSEED=hash_seed, PYTHONPATH=ROOT, PYTHONDONTWRITEBYTECODE="1")
                done = subprocess.run(
                    [sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=60
                )
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertEqual(done.stdout.strip(), here)

    def test_recorded_digest(self):
        # The tiles style uses only exact arithmetic, so its SVG is the same on every
        # platform and Python version; a change here means every old seed draws differently.
        svg = covers.render("tiles", _text(), 7).svg
        self.assertEqual(hashlib.sha256(svg.encode("utf-8")).hexdigest(), TILES_SEED_7_SHA256)

    def test_bad_style_and_seed(self):
        with self.assertRaisesRegex(SplitterError, "unknown cover style"):
            covers.render("cubist", _text(), 1)
        for seed in (-1, covers.MAX_SEED + 1, 2.5, True):
            with self.subTest(seed=seed):
                with self.assertRaisesRegex(SplitterError, "seed must be a whole number"):
                    covers.render("tiles", _text(), seed)
        with self.assertRaisesRegex(SplitterError, "needs an audio file"):
            covers.render("waveform", _text(), 1)


class RotationTest(unittest.TestCase):
    def test_never_the_same_style_twice_in_a_row(self):
        rng = random.Random(2024)
        entries = []
        titles = [f"Set {number}" for number in range(40)]
        for _ in range(400):
            text = covers.cover_text(rng.choice(titles))
            style = rng.choice((None,) * 6 + covers.STYLES[:4])
            seed = rng.choice((None, None, rng.randrange(1000)))
            plan = covers.plan_cover(entries, text, style, seed, have_audio=rng.random() < 0.5)
            entries = list(plan.entries)
            self.assertLessEqual(len(entries), covers.MAX_LOG_ENTRIES)
            keys = [(e["title"], e["artist"], e["date"]) for e in entries]
            self.assertEqual(len(keys), len(set(keys)))  # one entry per set
            if style is None and plan.changed:
                if len(entries) > 1:
                    self.assertNotEqual(entries[-1]["style"], entries[-2]["style"])
            if style is not None:
                self.assertEqual(plan.style, style)
                self.assertEqual(plan.repeats_previous, len(entries) > 1 and entries[-2]["style"] == style)

    def test_every_style_is_used_before_one_comes_back(self):
        entries = []
        styles = []
        for number in range(25):
            plan = covers.plan_cover(entries, covers.cover_text(f"Set {number}"), have_audio=True)
            entries = list(plan.entries)
            styles.append(plan.style)
        for start in range(len(styles) - 4):
            self.assertEqual(sorted(styles[start : start + 5]), sorted(covers.STYLES))

    def test_waveform_only_with_audio(self):
        entries = []
        for number in range(20):
            plan = covers.plan_cover(entries, covers.cover_text(f"Set {number}"), have_audio=False)
            entries = list(plan.entries)
            self.assertNotEqual(plan.style, "waveform")
        with self.assertRaisesRegex(SplitterError, "waveform style needs an audio file"):
            covers.plan_cover([], _text(), "waveform", have_audio=False)

    def test_a_set_in_the_log_gets_its_cover_again(self):
        first = covers.plan_cover([], _text(), have_audio=True)
        again = covers.plan_cover(first.entries, _text(), have_audio=True)
        self.assertEqual((again.style, again.seed, again.changed), (first.style, first.seed, False))
        other = covers.STYLES[(covers.STYLES.index(first.style) + 1) % len(covers.STYLES)]
        forced = covers.plan_cover(first.entries, _text(), other, have_audio=True)
        self.assertEqual(len(forced.entries), 1)  # replaced, not a second entry for the same set
        after = covers.plan_cover(forced.entries, _text(), have_audio=True)
        self.assertEqual(after.style, other)

    def test_without_a_log_the_seed_picks_the_style(self):
        picks = {covers.plan_cover([], covers.cover_text(f"Set {n}"), have_audio=True).style for n in range(30)}
        self.assertEqual(picks, set(covers.STYLES))

    def test_log_file_round_trip_and_damage(self):
        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder)
        path = os.path.join(folder, "state", "covers-log.json")
        self.assertEqual(covers.read_log(path), [])
        plan = covers.plan_cover([], _text())
        covers.write_log(path, plan.entries)
        self.assertEqual(covers.read_log(path), list(plan.entries))
        self.assertEqual(os.listdir(os.path.dirname(path)), ["covers-log.json"])
        for damage in ("{", "[]", '{"covers": [{"title": "x"}]}', '{"covers": [1]}', "[" * 100000):
            with self.subTest(damage=damage):
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write(damage)
                with self.assertRaisesRegex(SplitterError, "--no-log"):
                    covers.read_log(path)

    def test_default_log_follows_xdg_state_home(self):
        with mock.patch.dict(os.environ, {"XDG_STATE_HOME": "/somewhere/state"}):
            self.assertEqual(
                str(covers.default_log_path()),
                os.path.join("/somewhere/state", "rehearsal-splitter", "covers-log.json"),
            )
        with mock.patch.dict(os.environ, {"XDG_STATE_HOME": ""}):
            ending = os.path.join(".local", "state", "rehearsal-splitter", "covers-log.json")
            self.assertTrue(str(covers.default_log_path()).endswith(ending))


class WaveformTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder)

    def path(self, name):
        return os.path.join(self.folder, name)

    def test_quiet_loud_and_silent_sections_give_different_bar_heights(self):
        # 3 s quiet, 3 s loud, 3 s silent: 30 bars each.
        write_wav(self.path("take.wav"), sine(3, 0.01) + sine(3, 0.5) + [0.0] * 24000)
        made = covers.make_cover(self.path("cover.svg"), audio=self.path("take.wav"), style="waveform", seed=1)
        with open(made.path, encoding="utf-8") as handle:
            heights = bar_rects(handle.read())
        self.assertEqual(len(heights), covers.BARS)
        quiet, loud, silent = heights[:30], heights[30:60], heights[60:]
        self.assertGreater(min(loud), 2 * max(quiet))
        self.assertGreater(min(quiet), 1.5 * max(silent))
        self.assertEqual(len(set(silent)), 1)  # silence is drawn as a dot of the bar's width
        # 0.01 is 34 dB below 0.5, so the quiet bars are (40 - 34) / 40 of the full height.
        self.assertAlmostEqual(made.cover.heights[0], 1 - 20 * math.log10(50) / 40, places=2)
        for height in made.cover.heights[30:60]:
            self.assertAlmostEqual(height, 1.0, places=3)

    def test_bar_heights_scale(self):
        self.assertEqual(covers.bar_heights([1.0, 0.1, 0.01, 0.001, 0.0]), [1.0, 0.5, 0.0, 0.0, 0.0])
        self.assertEqual(covers.bar_heights([0.0, 0.0]), [0.0, 0.0])

    def test_sample_formats_and_channels_agree(self):
        signal = sine(1.0, 0.2) + sine(1.0, 0.6)
        reference = None
        for width in (2, 1, 3, 4):  # 16-bit mono first: the reference
            for channels in (1, 2):
                with self.subTest(width=width, channels=channels):
                    name = self.path(f"take-{width}-{channels}.wav")
                    write_wav(name, signal, width=width, channels=channels)
                    levels = covers.loudness_envelope(name, slices=10).levels
                    if reference is None:
                        reference = levels
                    tolerance = 0.03 if width == 1 else 0.002
                    for got, want in zip(levels, reference):
                        self.assertAlmostEqual(got / want, 1.0, delta=tolerance)
        self.assertAlmostEqual(reference[0], 0.2 / math.sqrt(2), delta=0.002)
        self.assertAlmostEqual(reference[-1], 0.6 / math.sqrt(2), delta=0.002)

    def test_long_slices_sample_every_channel(self):
        # Left channel loud, right silent. A stride that is a multiple of the channel
        # count would read only the left channel; the RMS over both is 0.5 / 2.
        frames = 90_000  # one slice of 180,000 samples: stride 4 before it is made odd
        data = array.array("h", [0] * (2 * frames))
        for i in range(frames):
            data[2 * i] = int(round(0.5 * 32767 * math.sin(2 * math.pi * 440 * i / 8000)))
        if sys.byteorder != "little":
            data.byteswap()
        with wave.open(self.path("stereo.wav"), "wb") as out:
            out.setnchannels(2)
            out.setsampwidth(2)
            out.setframerate(8000)
            out.writeframes(data.tobytes())
        (level,) = covers.loudness_envelope(self.path("stereo.wav"), slices=1).levels
        self.assertAlmostEqual(level, 0.25, delta=0.005)

    def test_truncated_file_and_short_or_empty_recordings(self):
        write_wav(self.path("take.wav"), sine(2, 0.5))
        with open(self.path("take.wav"), "rb") as handle:
            data = handle.read()
        with open(self.path("cut-short.wav"), "wb") as handle:
            handle.write(data[: len(data) // 2])  # the header still claims 2 s
        envelope = covers.loudness_envelope(self.path("cut-short.wav"))
        self.assertEqual(len(envelope.levels), covers.BARS)
        self.assertAlmostEqual(envelope.duration, 1.0, delta=0.01)
        self.assertGreater(min(envelope.levels), 0.3)
        write_wav(self.path("tiny.wav"), sine(0.005, 0.5))
        with self.assertRaisesRegex(SplitterError, "too short for a waveform"):
            covers.loudness_envelope(self.path("tiny.wav"))
        write_wav(self.path("empty.wav"), [])
        with self.assertRaisesRegex(SplitterError, "audio file is empty"):
            covers.loudness_envelope(self.path("empty.wav"))

    def test_unreadable_files_give_a_message(self):
        with self.assertRaisesRegex(SplitterError, "audio file not found"):
            covers.loudness_envelope(self.path("missing.wav"))
        broken = (
            ("zero.wav", b""),
            ("text.wav", b"not audio at all\n" * 10),
            ("riff.wav", b"RIFF\x10\x00\x00\x00WAVEfmt "),
        )
        for name, content in broken:
            with self.subTest(name=name):
                with open(self.path(name), "wb") as handle:
                    handle.write(content)
                with self.assertRaises(SplitterError) as caught:
                    covers.loudness_envelope(self.path(name))
                self.assertIn(self.path(name), str(caught.exception))

    def test_a_chunk_past_the_end_of_the_file_gives_a_message(self):
        # The wave module raises a bare RuntimeError for this one.
        write_wav(self.path("take.wav"), sine(1, 0.5))
        with open(self.path("take.wav"), "rb") as handle:
            data = bytearray(handle.read())
        data[16] = 0x20  # the fmt chunk claims 32 bytes instead of 16
        with open(self.path("bad-chunk.wav"), "wb") as handle:
            handle.write(bytes(data[:60]))
        try:
            covers.loudness_envelope(self.path("bad-chunk.wav"))
        except SplitterError as exc:
            self.assertIn(self.path("bad-chunk.wav"), str(exc))
            try:
                import soundfile  # noqa: F401
            except ImportError:
                self.assertIn("a chunk runs past the end of the file", str(exc))

    def test_float_wav_needs_soundfile(self):
        import struct

        samples = array.array("f", sine(1, 0.5))
        if sys.byteorder != "little":
            samples.byteswap()
        body = samples.tobytes()
        header = b"RIFF" + struct.pack("<I", 36 + len(body)) + b"WAVE"
        header += b"fmt " + struct.pack("<IHHIIHH", 16, 3, 1, 8000, 32000, 4, 32)
        with open(self.path("float.wav"), "wb") as handle:
            handle.write(header + b"data" + struct.pack("<I", len(body)) + body)
        try:
            import soundfile  # noqa: F401
        except ImportError:
            with self.assertRaisesRegex(SplitterError, "need soundfile"):
                covers.loudness_envelope(self.path("float.wav"))
        else:
            levels = covers.loudness_envelope(self.path("float.wav"), slices=4).levels
            for level in levels:
                self.assertAlmostEqual(level, 0.5 / math.sqrt(2), delta=0.002)

    def test_flac_through_soundfile_matches_wav(self):
        try:
            import numpy as np
            import soundfile
        except ImportError:
            self.skipTest("needs numpy and soundfile (python3 -m pip install -r requirements.txt)")
        signal = sine(2, 0.05) + sine(2, 0.7)
        write_wav(self.path("take.wav"), signal, channels=2)
        stereo = np.repeat(np.array(signal)[:, None], 2, axis=1)
        soundfile.write(self.path("take.flac"), stereo, 8000, subtype="PCM_16")
        from_wav = covers.loudness_envelope(self.path("take.wav")).levels
        from_flac = covers.loudness_envelope(self.path("take.flac")).levels
        for a, b in zip(from_wav, from_flac):
            self.assertAlmostEqual(a / b, 1.0, delta=0.01)


class CoversCommandTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder)
        self.log = os.path.join(self.folder, "covers-log.json")
        self.take = os.path.join(self.folder, "take.wav")
        write_wav(self.take, sine(1, 0.1) + sine(1, 0.5))

    def path(self, name):
        return os.path.join(self.folder, name)

    def test_help(self):
        with self.assertRaises(SystemExit) as caught:
            _run("covers", "--help")
        self.assertEqual(caught.exception.code, 0)

    def test_rotation_and_log_through_the_command(self):
        styles = []
        for number in range(1, 7):
            status, out, err = _run(
                "covers", "--out", self.path(f"set{number}.svg"), "--title", f"Set {number}",
                "--audio", self.take, "--log", self.log,
            )
            self.assertEqual(status, 0, err)
            self.assertIn("next in the rotation", out)
            self.assertIn(f"({number} cover", out)
            styles.append(out.split(": ", 1)[1].split(" style", 1)[0])
        self.assertTrue(all(a != b for a, b in zip(styles, styles[1:])), styles)
        self.assertEqual(sorted(styles[:5]), sorted(covers.STYLES))
        with open(self.path("set1.svg"), "rb") as handle:
            first = handle.read()
        status, out, _ = _run(
            "covers", "--out", self.path("set1.svg"), "--title", "Set 1", "--audio", self.take, "--log", self.log
        )
        self.assertIn("the logged cover of this set", out)
        with open(self.path("set1.svg"), "rb") as handle:
            self.assertEqual(handle.read(), first)
        with open(self.log, encoding="utf-8") as handle:
            self.assertEqual(len(json.load(handle)["covers"]), 6)
        expected = ["covers-log.json"] + [f"set{n}.svg" for n in range(1, 7)] + ["take.wav"]
        self.assertEqual(sorted(os.listdir(self.folder)), expected)  # no temporary files left

    def test_forced_style_and_notes(self):
        args = ("--log", self.log, "--style", "rings")
        _run("covers", "--out", self.path("a.svg"), "--title", "A", *args)
        status, out, _ = _run("covers", "--out", self.path("b.svg"), "--title", "B", *args)
        self.assertEqual(status, 0)
        self.assertIn("chosen by hand", out)
        self.assertIn("also in the rings style", out)
        status, out, _ = _run(
            "covers", "--out", self.path("c.svg"), "--title", "C", "--audio", self.take, "--style", "tiles", "--no-log"
        )
        self.assertIn("only the waveform style draws the recording", out)
        self.assertFalse(os.path.exists(self.path("c.png")))

    def test_default_log_lives_under_xdg_state_home(self):
        state = self.path("state")
        with mock.patch.dict(os.environ, {"XDG_STATE_HOME": state}):
            status, out, err = _run("covers", "--out", self.path("a.svg"))
        self.assertEqual(status, 0, err)
        self.assertTrue(os.path.isfile(os.path.join(state, "rehearsal-splitter", "covers-log.json")))
        self.assertIn("(1 cover)", out)

    def test_user_mistakes_give_a_message(self):
        with open(self.log, "w", encoding="utf-8") as handle:
            handle.write("not json")
        cases = (
            (["--out", self.path("cover.png")], "ending in .svg"),
            (["--out", self.folder + os.sep], "is a folder"),
            (["--out", self.path("a.svg"), "--style", "waveform"], "needs an audio file"),
            (["--out", self.path("a.svg"), "--audio", self.path("missing.wav")], "audio file not found"),
            (["--out", self.path("a.svg"), "--log", self.log], "is not a covers log"),
            (["--out", self.path("a.svg"), "--title", "x" * 200, "--no-log"], "the limit is 120"),
        )
        for argv, message in cases:
            with self.subTest(argv=argv):
                status, _, err = _run("covers", *argv)
                self.assertEqual(status, 2, err)
                self.assertTrue(err.startswith("error: "), err)
                self.assertIn(message, err)
        for argv in (["--seed", "-1"], ["--png-size", "10"], ["--style", "cubist"]):
            with self.subTest(argv=argv):
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as caught:
                        main(["covers", "--out", self.path("a.svg"), *argv])
                self.assertEqual(caught.exception.code, 2)

    def test_the_output_may_not_be_the_log(self):
        status, _, err = _run("covers", "--out", self.path("log.svg"), "--log", self.path("log.svg"))
        self.assertEqual(status, 2)
        self.assertIn("one of the input files", err)

    def test_no_network_is_used(self):
        def refuse(*args, **kwargs):
            raise AssertionError("a cover must not open a network connection")

        with mock.patch.object(socket, "socket", refuse), mock.patch.object(
            socket, "create_connection", refuse
        ), mock.patch.object(socket, "getaddrinfo", refuse):
            for style in covers.STYLES:
                with self.subTest(style=style):
                    status, _, err = _run(
                        "covers", "--out", self.path(f"{style}.svg"), "--style", style,
                        "--audio", self.take, "--no-log",
                    )
                    self.assertEqual(status, 0, err)

    def test_works_without_the_audio_packages(self):
        from splitter import __main__ as cli

        with mock.patch.object(cli, "_find_spec", lambda name: None):
            status, out, err = _run(
                "covers", "--out", self.path("a.svg"), "--audio", self.take, "--style", "waveform", "--no-log"
            )
        self.assertEqual(status, 0, err)
        self.assertIn("from the loudness of take.wav (90 bars)", out)


class PngTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder)
        self.svg = os.path.join(self.folder, "cover.svg")
        self.png = os.path.join(self.folder, "cover.png")

    def fake_run(self, calls, returncode=0, stderr=b"", hang=False):
        """A stand-in for subprocess.run that plays rsvg-convert; nothing is executed."""

        def run(command, **options):
            calls.append(list(command))
            self.assertIs(options.get("stderr"), subprocess.PIPE)
            self.assertFalse(options.get("shell", False))
            if hang:
                raise subprocess.TimeoutExpired(command, options["timeout"])
            if returncode == 0:
                options["stdout"].write(b"\x89PNG\r\n\x1a\nfake")
            return subprocess.CompletedProcess(command, returncode, None, stderr)

        return run

    def run_png(self, cairo=None, rsvg=None, *extra, run=None):
        with mock.patch.object(covers, "_cairosvg", lambda: cairo), mock.patch.object(
            covers, "_rsvg_convert", lambda: rsvg
        ), mock.patch.object(covers.subprocess, "run", run or self.fake_run([])):
            return _run("covers", "--out", self.svg, "--no-log", "--png", *extra)

    def test_skipped_cleanly_without_a_rasterizer(self):
        status, out, err = self.run_png()
        self.assertEqual(status, 0, err)
        self.assertIn("PNG skipped: no SVG rasterizer found", out)
        self.assertTrue(os.path.isfile(self.svg))
        self.assertEqual(sorted(os.listdir(self.folder)), ["cover.svg"])

    def test_cairosvg_is_used_when_it_can_be_imported(self):
        calls = []

        def svg2png(bytestring, output_width, output_height):
            calls.append((ET.fromstring(bytestring).tag, output_width, output_height))
            return b"\x89PNG\r\n\x1a\nfake"

        status, out, err = self.run_png(types.SimpleNamespace(svg2png=svg2png), None, "--png-size", "640")
        self.assertEqual(status, 0, err)
        self.assertEqual(calls, [(SVG + "svg", 640, 640)])
        self.assertIn("640 x 640 px with cairosvg", out)
        with open(self.png, "rb") as handle:
            self.assertTrue(handle.read().startswith(b"\x89PNG"))

    def test_rsvg_convert_is_run_with_the_size(self):
        calls = []
        program = os.path.join(os.sep, "opt", "librsvg", "bin", "rsvg-convert")  # never run
        status, out, err = self.run_png(None, program, "--png-size", "320", run=self.fake_run(calls))
        self.assertEqual(status, 0, err)
        self.assertIn("with rsvg-convert", out)
        self.assertEqual(calls, [[program, "-w", "320", "-h", "320", self.svg]])
        with open(self.png, "rb") as handle:
            self.assertEqual(handle.read(), b"\x89PNG\r\n\x1a\nfake")
        self.assertEqual(sorted(os.listdir(self.folder)), ["cover.png", "cover.svg"])

    def test_a_failing_or_hanging_rasterizer_gives_a_message(self):
        program = os.path.join(os.sep, "opt", "librsvg", "bin", "rsvg-convert")
        failing = self.fake_run([], returncode=4, stderr=b"warning: odd\nbad svg\n")
        status, _, err = self.run_png(None, program, run=failing)
        self.assertEqual(status, 2)
        self.assertIn("but the PNG could not be made: rsvg-convert failed with status 4: bad svg", err)
        self.assertEqual(sorted(os.listdir(self.folder)), ["cover.svg"])  # no PNG, no temporary file
        with mock.patch.object(covers, "_cairosvg", lambda: None), mock.patch.object(
            covers, "_rsvg_convert", lambda: program
        ), mock.patch.object(covers.subprocess, "run", self.fake_run([], hang=True)):
            with self.assertRaisesRegex(SplitterError, "did not finish within 0.5 s"):
                covers.rasterize(self.svg, self.png, 64, timeout=0.5)
        self.assertFalse(os.path.exists(self.png))
        self.assertEqual(sorted(os.listdir(self.folder)), ["cover.svg"])


if __name__ == "__main__":
    unittest.main()
