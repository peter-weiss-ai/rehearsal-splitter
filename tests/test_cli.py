"""Tests for the command line in splitter.__main__."""
import contextlib
import io
import os
import shutil
import tempfile
import unittest
from unittest import mock

from support import EXAMPLES, MISSING, SKIP_REASON, needs_audio

from splitter import SplitterError, id3
from splitter import __main__ as cli
from splitter.__main__ import check_output_file, main, parse_range, parse_time, parse_tracks

# Two fake MPEG-1 Layer III frames: enough for the tag command to accept the file.
AUDIO = (b"\xff\xfb\x90\x64" + bytes(range(256)) * 2) * 2


def _run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        status = main(list(argv))
    return status, out.getvalue(), err.getvalue()


def _usage_error(*argv):
    """Exit status of an argument that argparse rejects, and its message."""
    err = io.StringIO()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
        try:
            main(list(argv))
        except SystemExit as stop:
            return stop.code, err.getvalue()
    return None, err.getvalue()


class ParsingTest(unittest.TestCase):
    def test_times(self):
        self.assertEqual(parse_time("75"), 75.0)
        self.assertEqual(parse_time("1:15"), 75.0)
        self.assertEqual(parse_time("1:02:03.5"), 3723.5)
        for bad in ("", "abc", "1:75", "-3", "1::2", "1:2:3:4", "inf", "nan", "1:nan", "-inf"):
            with self.subTest(text=bad):
                with self.assertRaises(SplitterError):
                    parse_time(bad)

    def test_ranges(self):
        self.assertEqual(parse_range("1:05-2:30"), (65.0, 150.0))
        self.assertEqual(parse_range("10-"), (10.0, None))
        for bad in ("10", "30-20", "a-b", "10-inf", "nan-20"):
            with self.subTest(text=bad):
                with self.assertRaises(SplitterError):
                    parse_range(bad)

    def test_track_numbers(self):
        self.assertEqual(parse_tracks("2,5"), [2, 5])
        self.assertEqual(parse_tracks(" 3 ,"), [3])
        for bad in (",", "", "0", "-1", "two", "1,x"):
            with self.subTest(text=bad):
                with self.assertRaises(SplitterError):
                    parse_tracks(bad)

    def test_bad_numbers_are_usage_errors(self):
        cases = (
            (["demo", "--out", "d", "--seed", "-1"], "--seed"),
            (["demo", "--out", "d", "--seed", "99999999999"], "--seed"),
            (["gaps", "take.wav", "--min-gap", "nan"], "--min-gap"),
            (["gaps", "take.wav", "--quiet-db", "inf"], "--quiet-db"),
            (["timeline", "take.wav", "--refs", "r", "--window", "0"], "--window"),
            (["sync", "a.wav", "b.wav", "--min-score", "nan"], "--min-score"),
            (["match", "take.wav", "--refs", "r", "--top", "0"], "--top"),
            (["tag", "song.mp3", "--year", "24"], "--year"),
        )
        for argv, option in cases:
            with self.subTest(argv=argv):
                status, err = _usage_error(*argv)
                self.assertEqual(status, 2)
                self.assertIn(option, err)

    def test_seed_limit_matches_the_demo(self):
        if MISSING:
            self.skipTest(SKIP_REASON)
        from splitter import demo

        self.assertEqual(cli.MAX_SEED, demo.MAX_SEED)


class OutputPathTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder)
        self.take = os.path.join(self.folder, "take.wav")
        with open(self.take, "wb") as handle:
            handle.write(b"RIFF")

    def test_a_folder_or_an_input_file_is_refused(self):
        with self.assertRaisesRegex(SplitterError, "is a folder"):
            check_output_file(self.folder, [self.take], "cuts file")
        with self.assertRaisesRegex(SplitterError, "one of the input files"):
            check_output_file(self.take, [self.take], "cuts file")
        relative = os.path.relpath(self.take)
        with self.assertRaisesRegex(SplitterError, "one of the input files"):
            check_output_file(relative, [None, self.take], "cuts file")
        check_output_file(os.path.join(self.folder, "cuts.json"), [self.take, None], "cuts file")

    @needs_audio
    def test_commands_refuse_bad_outputs_before_any_work(self):
        cases = (
            ["propose", self.take, "--refs", self.folder, "--out", self.folder, "--force"],
            ["propose", self.take, "--refs", self.folder, "--out", self.take, "--force"],
            ["sync", self.take, self.take, "--json", self.folder],
            ["repair", self.take, self.folder],
            ["repair", self.take, self.take],
            ["export", os.path.join(EXAMPLES, "cuts.example.json"), "--out", "x", "--only", ","],
        )
        for argv in cases:
            with self.subTest(argv=argv[0]):
                status, _, err = _run(*argv)
                self.assertEqual(status, 2, err)
                self.assertTrue(err.startswith("error: "), err)
        with open(self.take, "rb") as handle:
            self.assertEqual(handle.read(), b"RIFF")  # the input was never touched


class CommandLineTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder)

    def test_help_and_version(self):
        for argv in (["--help"], ["--version"], ["export", "--help"], ["tag", "--help"]):
            with self.subTest(argv=argv):
                with self.assertRaises(SystemExit) as caught:
                    _run(*argv)
                self.assertEqual(caught.exception.code, 0)

    def test_validate_the_example(self):
        status, out, _ = _run("validate", os.path.join(EXAMPLES, "cuts.example.json"))
        self.assertEqual(status, 0)
        self.assertIn("valid, 5 cuts to export, 1 skipped", out)
        self.assertIn("04 Jam.wav", out)

    def test_user_mistakes_give_a_message_not_a_traceback(self):
        broken = os.path.join(self.folder, "cuts.json")
        with open(broken, "w") as handle:
            handle.write('{"source": "a.wav", "cuts": []}')
        status, _, err = _run("validate", broken)
        self.assertEqual(status, 2)
        self.assertIn('error: cuts.json: "cuts" must be a non-empty list', err)

        status, _, err = _run("tag", os.path.join(self.folder, "missing.mp3"), "--title", "x")
        self.assertEqual(status, 2)
        self.assertIn("error: file not found", err)

    def test_tag_keeps_old_fields_and_needs_something_to_do(self):
        song = os.path.join(self.folder, "song.mp3")
        with open(song, "wb") as handle:
            handle.write(id3.build_tag(id3.Tags(title="Old", artist="Sam Okafor")) + AUDIO)
        status, _, err = _run("tag", song)
        self.assertEqual(status, 2)
        self.assertIn("nothing to change", err)

        status, out, _ = _run("tag", song, "--title", "New", "--track", "2")
        self.assertEqual(status, 0)
        self.assertIn("wrote title, track; kept artist from the old tag", out)
        with open(song, "rb") as handle:
            old = id3.read_tag(handle.read())
        self.assertEqual((old.tags.title, old.tags.artist, old.tags.track), ("New", "Sam Okafor", 2))

        status, out, _ = _run("tag", song, "--clear")
        self.assertEqual(status, 0)
        self.assertIn("dropped TIT2, TPE1, TRCK", out)
        with open(song, "rb") as handle:
            data = handle.read()
        self.assertEqual(id3.read_tag(data).tags, id3.Tags())
        self.assertEqual(id3.audio_bytes(data), AUDIO)

    def test_tag_names_a_track_total_it_drops(self):
        song = os.path.join(self.folder, "song.mp3")
        with open(song, "wb") as handle:
            handle.write(id3.build_tag(id3.Tags(title="Old", track=3, track_total=12)) + AUDIO)
        status, out, _ = _run("tag", song, "--track", "5")
        self.assertEqual(status, 0)
        self.assertIn("wrote track; kept title, track total from the old tag.", out)
        status, out, _ = _run("tag", song, "--track", "13")
        self.assertEqual(status, 0)
        self.assertIn(
            "wrote track; kept title from the old tag; "
            "dropped the old track total 12 (smaller than the track number 13).",
            out,
        )
        with open(song, "rb") as handle:
            tags = id3.read_tag(handle.read()).tags
        self.assertEqual((tags.title, tags.track, tags.track_total), ("Old", 13, None))

    def test_validate_notes_a_source_that_is_a_folder(self):
        cuts = os.path.join(self.folder, "cuts.json")
        with open(cuts, "w") as handle:
            handle.write('{"source": ".", "cuts": [{"title": "A", "start": 0}]}')
        status, out, _ = _run("validate", cuts)
        self.assertEqual(status, 0)
        self.assertIn("is a folder, not a recording", out)
        self.assertNotIn("does not exist yet", out)
        # Escape sequences in the cuts file are not passed to the terminal.
        with open(cuts, "w") as handle:
            source = "a.wav\\u001b]0;x\\u0007\\r\\u2028\\u202e"
            handle.write('{"source": "%s", "cuts": [{"title": "A", "start": 0}]}' % source)
        status, out, _ = _run("validate", cuts)
        self.assertEqual(status, 0)
        self.assertIn("a.wav?]0;x???? does not exist yet", out)
        self.assertEqual(cli.shown("tab\there \u200b é ü"), "tab?here ? é ü")

    @unittest.skipIf(os.name != "posix" or os.geteuid() == 0, "needs a non-root POSIX user")
    def test_a_folder_that_cannot_be_written_gives_a_message(self):
        locked = os.path.join(self.folder, "locked")
        os.mkdir(locked)
        song = os.path.join(locked, "song.mp3")
        with open(song, "wb") as handle:
            handle.write(AUDIO)
        os.chmod(locked, 0o500)
        self.addCleanup(os.chmod, locked, 0o700)
        status, _, err = _run("tag", song, "--title", "x")
        self.assertEqual(status, 1)
        self.assertTrue(err.startswith("error: ") and "Permission denied" in err, err)
        self.assertNotIn("Traceback", err)

    def test_missing_audio_packages_are_named(self):
        real = cli._find_spec

        def without_librosa(name):
            return None if name == "librosa" else real(name)

        with mock.patch.object(cli, "_find_spec", without_librosa):
            status, _, err = _run("gaps", "take.wav")
            self.assertEqual(status, 3)
            if not MISSING:
                self.assertIn("needs librosa, which is not installed", err)
            self.assertIn("librosa", err)
            self.assertIn("pip install -r requirements.txt", err)
            status, _, _ = _run("validate", os.path.join(EXAMPLES, "cuts.example.json"))
            self.assertEqual(status, 0)  # pure-Python commands still work

    @unittest.skipUnless(MISSING, "only meaningful when the audio packages are missing")
    def test_missing_audio_packages_are_explained(self):
        status, _, err = _run("gaps", "take.wav")
        self.assertEqual(status, 3)
        self.assertIn("pip install -r requirements.txt", err)

    @needs_audio
    def test_missing_audio_file(self):
        status, _, err = _run("gaps", "no-such-take.wav", "--no-cache")
        self.assertEqual(status, 2)
        self.assertIn("audio file not found", err)


@needs_audio
class ShortStretchTest(unittest.TestCase):
    """A stray sound between two songs (a shout, one strum) must not stop `propose`."""

    @classmethod
    def setUpClass(cls):
        import numpy as np

        from splitter import demo, export

        sr = 22050
        cls.folder = tempfile.mkdtemp()
        first = demo.Song("Elm", "G", 120.0, ("G", "C", "D", "G"), ("Em", "C", "D", "G"), "VC")
        second = demo.Song("Fern", "Dm", 120.0, ("Dm", "Gm", "A7", "Dm"), ("Bb", "Gm", "A7", "Dm"), "VC")
        stray = 0.4 * np.sin(2 * np.pi * 330.0 * np.arange(int(1.5 * sr)) / sr)
        quiet = np.zeros(5 * sr)
        take = np.concatenate((
            quiet[: 2 * sr], demo.render_song(first, sr, seed=1), quiet, stray, quiet,
            demo.render_song(second, sr, seed=2), quiet[: 2 * sr],
        ))
        take += 0.002 * np.random.RandomState(0).standard_normal(len(take))
        cls.take = os.path.join(cls.folder, "take.wav")
        export.write_wav(cls.take, take, sr)
        cls.refs = os.path.join(cls.folder, "refs")
        for index, song in enumerate((first, second)):
            export.write_wav(os.path.join(cls.refs, f"{song.name}.wav"), demo.render_song(song, sr, seed=10 + index), sr)
        cls.charts = os.path.join(cls.folder, "songs.tsv")
        with open(cls.charts, "w", encoding="utf-8") as handle:
            handle.write(demo.chart_text((first, second)))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.folder)

    def test_propose_with_charts_skips_the_key_check_of_a_short_stretch(self):
        out = os.path.join(self.folder, "cuts.json")
        status, printed, err = _run(
            "propose", self.take, "--refs", self.refs, "--charts", self.charts, "--out", out, "--no-cache"
        )
        self.assertEqual(status, 0, err)
        self.assertIn("key check skipped (stretch under 4 s)", printed)
        self.assertIn("wrote", printed)
        from splitter import export

        titles = [cut.title for cut in export.load_cuts(out).cuts]
        self.assertEqual(titles, ["Elm", "Unknown 1", "Fern"])

    def test_threshold_options_reach_the_matcher(self):
        status, printed, err = _run("gaps", self.take, "--no-cache")
        self.assertEqual(status, 0, err)
        self.assertIn("3 stretches of music", printed)
        status, printed, err = _run("gaps", self.take, "--no-cache", "--min-gap", "12")
        self.assertEqual(status, 0, err)
        self.assertIn("1 stretch of music", printed)
        status, printed, err = _run(
            "match", self.take, "--refs", self.refs, "--no-cache", "--min-gap", "12", "--max-cost", "0.5"
        )
        self.assertEqual(status, 0, err)
        self.assertEqual(printed.count("\n"), 2)  # the header and one stretch

    def test_propose_never_overwrites_a_reference_and_writes_only_json(self):
        reference = os.path.join(self.refs, "Elm.wav")
        with open(reference, "rb") as handle:
            before = handle.read()
        for out, expected in (
            (reference, "is one of the input files"),
            (os.path.join(self.folder, "cuts.txt"), "give a file name ending in .json"),
        ):
            with self.subTest(out=os.path.basename(out)):
                status, printed, err = _run(
                    "propose", self.take, "--refs", self.refs, "--out", out, "--force", "--no-cache"
                )
                self.assertEqual(status, 2, printed)
                self.assertIn(expected, err)
        with open(reference, "rb") as handle:
            self.assertEqual(handle.read(), before)
        self.assertFalse(os.path.exists(os.path.join(self.folder, "cuts.txt")))


@needs_audio
class DamagedAudioTest(unittest.TestCase):
    """A FLAC file that is cut short or damaged in the middle gives a message from every command."""

    @classmethod
    def setUpClass(cls):
        import numpy as np
        import soundfile

        cls.folder = tempfile.mkdtemp()
        sr = 22050
        t = np.arange(20 * sr) / sr
        signal = 0.3 * np.sin(2 * np.pi * 220.0 * t) * (1 + 0.5 * np.sin(2 * np.pi * 0.5 * t))
        signal += 0.05 * np.random.RandomState(4).standard_normal(len(t))
        whole = os.path.join(cls.folder, "whole.flac")
        soundfile.write(whole, signal, sr)
        with open(whole, "rb") as handle:
            data = handle.read()
        damaged = bytearray(data)
        middle = len(data) // 2
        damaged[middle : middle + 5000] = bytes((i * 37 + 11) % 256 for i in range(5000))
        cls.files = {"truncated": data[: len(data) // 3], "scrambled": bytes(damaged)}
        for name, content in cls.files.items():
            with open(os.path.join(cls.folder, f"{name}.flac"), "wb") as handle:
                handle.write(content)
            with open(os.path.join(cls.folder, f"{name}.json"), "w") as handle:
                handle.write(f'{{"source": "{name}.flac", "cuts": [{{"title": "A", "start": 0}}]}}')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.folder)

    def test_export_and_repair_give_a_message(self):
        for name in self.files:
            source = os.path.join(self.folder, f"{name}.flac")
            out = os.path.join(self.folder, f"out-{name}")
            repaired = os.path.join(self.folder, f"{name}-repaired.wav")
            for argv in (
                ["export", os.path.join(self.folder, f"{name}.json"), "--out", out],
                ["repair", source, repaired],
            ):
                with self.subTest(file=name, command=argv[0]):
                    status, _, err = _run(*argv)
                    # libsndfile either reports the damage or returns fewer samples than the
                    # header promised; both must end in a message, not a traceback or a short file.
                    self.assertEqual(status, 2, err)
                    self.assertTrue(err.startswith("error: "), err)
                    self.assertIn("the file may be damaged", err)
                    self.assertNotIn("Traceback", err)
            self.assertFalse(os.path.exists(repaired))
            self.assertEqual(os.listdir(out) if os.path.isdir(out) else [], [])
        leftovers = [name for name in os.listdir(self.folder) if name.startswith(".tmp-")]
        self.assertEqual(leftovers, [])


@needs_audio
class ToneCommandsTest(unittest.TestCase):
    """`tone` proposes a curve for a person to check; `eq` applies one."""

    @classmethod
    def setUpClass(cls):
        import numpy as np
        from scipy.signal import fftconvolve

        from splitter import export, tone

        sr = 22050
        cls.folder = tempfile.mkdtemp()
        desk = 0.05 * np.random.RandomState(8).standard_normal(8 * sr)
        boomy = fftconvolve(desk, tone.design_filter([(60.0, 8.0), (400.0, 0.0)], sr), mode="same")
        cls.desk = os.path.join(cls.folder, "desk.wav")
        cls.room = os.path.join(cls.folder, "room.wav")
        export.write_wav(cls.desk, desk, sr)
        export.write_wav(cls.room, boomy, sr)
        cls.curve = os.path.join(cls.folder, "curve.json")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.folder)

    def test_measure_propose_and_apply(self):
        status, printed, err = _run("tone", self.room, "--section", "1-7")
        self.assertEqual(status, 0, err)
        self.assertIn("room.wav: level of each third-octave band", printed)
        self.assertEqual(len(printed.splitlines()), 2 + 25)  # bands up to 8 kHz at 22.05 kHz

        status, printed, err = _run("tone", self.room, "--like", self.desk, "--curve", self.curve)
        self.assertEqual(status, 0, err)
        self.assertIn("room.wav against desk.wav", printed)
        self.assertIn(f"wrote {self.curve}: 25 points. Check and edit it, then run:", printed)
        from splitter import tone

        points = dict(tone.load_curve(self.curve))
        self.assertLess(points[62.5], -3.0)  # the boom is cut, by 0.65 of about 8 dB
        self.assertGreater(points[62.5], -6.5)
        self.assertAlmostEqual(points[1000.0], 0.0, delta=0.5)

        with open(self.curve, encoding="utf-8") as handle:
            proposed = handle.read()
        status, _, err = _run("tone", self.room, "--like", self.desk, "--curve", self.curve)
        self.assertEqual(status, 2)
        self.assertIn("it may hold someone's edits. Use --force", err)
        with open(self.curve, encoding="utf-8") as handle:
            self.assertEqual(handle.read(), proposed)
        status, _, err = _run(
            "tone", self.room, "--like", self.desk, "--curve", self.curve, "--force", "--strength", "1"
        )
        self.assertEqual(status, 0, err)
        self.assertLess(dict(tone.load_curve(self.curve))[62.5], points[62.5] - 1.0)

        out = os.path.join(self.folder, "clean.wav")
        status, printed, err = _run("eq", self.room, out, "--curve", self.curve)
        self.assertEqual(status, 0, err)
        self.assertIn("same length and timing as the input", printed)
        self.assertIn("to keep the input's level", printed)
        self.assertIn("the limiter had nothing to do", printed)
        status, printed, err = _run("eq", self.room, out, "--curve", self.curve, "--gain", "30", "--ceiling", "-3")
        self.assertEqual(status, 0, err)
        self.assertIn("gain +30.0 dB (given), peak -3.0 dBFS", printed)
        self.assertIn("the limiter turned down", printed)

    def test_mistakes_give_a_message_before_any_work(self):
        cases = (
            (["tone", self.room, "--curve", self.curve + "x"], "--curve needs --like"),
            (["tone", self.room, "--like-section", "1-2"], "--like-section needs --like"),
            (["tone", self.room, "--like", self.desk, "--curve", self.desk], "is one of the input files"),
            (["tone", self.room, "--like", self.desk, "--curve", "curve.txt"], "a curve file is JSON"),
            (["tone", self.room, "--like", self.desk, "--strength", "2"], "strength must be from 0 to 1"),
            (["tone", self.room, "--section", "5-2"], "ends before it starts"),
            (["tone", self.room, "--section", "1-1.2"], "it needs at least"),
            (["eq", self.room, self.room, "--curve", self.curve + "x"], "is one of the input files"),
            (["eq", self.room, self.curve + "x", "--curve", self.curve + "x"], "is one of the input files"),
            (["eq", self.room, "out.wav", "--curve", self.curve + "x"], "curve file not found"),
        )
        for argv, message in cases:
            with self.subTest(argv=argv[2:]):
                status, _, err = _run(*argv)
                self.assertEqual(status, 2, err)
                self.assertIn(message, err)
                self.assertNotIn("Traceback", err)
        self.assertFalse(os.path.exists("out.wav"))
        self.assertFalse(os.path.exists("curve.txt"))
        code, err = _usage_error("eq", self.room, "out.wav")
        self.assertEqual(code, 2)
        self.assertIn("--curve", err)


if __name__ == "__main__":
    unittest.main()
