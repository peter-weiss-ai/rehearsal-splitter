"""End-to-end test: the synthetic demo finds what it planted, the examples match it, and so do the images."""
import contextlib
import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

from support import EXAMPLES, MISSING, ROOT, needs_audio

if not MISSING:
    from splitter import demo, export
    from splitter.__main__ import main


@needs_audio
class DemoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.mkdtemp()
        cls.printed = io.StringIO()
        cls.report = demo.run(cls.folder, out=cls.printed)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.folder)

    def test_every_song_is_found_with_boundaries_within_one_second(self):
        self.assertEqual(self.report.spans_found, self.report.songs)
        self.assertLess(max(self.report.boundary_errors), 1.0)

    def test_known_songs_are_named_and_the_unknown_one_is_not(self):
        self.assertEqual(self.report.named_correctly, self.report.with_reference)
        self.assertEqual(self.report.unknown_kept, 1)
        self.assertEqual(self.report.key_check_top, self.report.with_reference)

    def test_sync_recovers_the_planted_offset_and_drift(self):
        self.assertLess(abs(self.report.sync_offset_error_ms), 5.0)
        self.assertLess(abs(self.report.sync_drift_error_ppm), 10.0)

    def test_repair_improves_the_overloaded_passage(self):
        self.assertGreater(self.report.snr_after_db, self.report.snr_before_db)

    def test_export_and_printed_summary(self):
        self.assertEqual(self.report.exported, 5)
        self.assertEqual(len(os.listdir(os.path.join(self.folder, "songs"))), 5)
        self.assertIn("4 of 4 known songs named correctly", self.printed.getvalue())

    def test_example_files_match_the_demo(self):
        with open(os.path.join(EXAMPLES, "songs.example.tsv"), encoding="utf-8") as handle:
            self.assertEqual(handle.read(), demo.chart_text())
        example = os.path.join(self.folder, "cuts.example.json")
        shutil.copyfile(os.path.join(EXAMPLES, "cuts.example.json"), example)
        written = export.export(export.load_cuts(example), os.path.join(self.folder, "final"))
        self.assertEqual([os.path.basename(s.path) for s in written][3], "04 Jam.wav")

    def test_waveform_cover_shows_the_gaps_between_songs(self):
        import xml.etree.ElementTree as ET

        self.assertGreaterEqual(self.report.cover_bars_in_gaps, 2)
        self.assertGreater(self.report.cover_bars_in_songs, 60)
        self.assertLess(self.report.cover_gap_height, 0.1)
        self.assertGreater(self.report.cover_song_height, 0.5)
        root = ET.parse(os.path.join(self.folder, "cover.svg")).getroot()
        bars = [r for r in root.iter("{http://www.w3.org/2000/svg}rect") if r.get("class") == "bar"]
        self.assertEqual(len(bars), 90)
        self.assertIn("6. Cover from the loudness of rehearsal.wav", self.printed.getvalue())

    def test_a_folder_that_holds_files_is_refused_without_force(self):
        from splitter import SplitterError

        cuts = os.path.join(self.folder, "cuts.json")
        with open(cuts, "rb") as handle:
            before = handle.read()
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            self.assertEqual(main(["demo", "--out", self.folder]), 2)
        self.assertIn("is not empty", err.getvalue())
        self.assertIn("--force", err.getvalue())
        with open(cuts, "rb") as handle:
            self.assertEqual(handle.read(), before)
        demo.check_demo_folder(self.folder, force=True)
        demo.check_demo_folder(os.path.join(self.folder, "new-folder"))
        with self.assertRaisesRegex(SplitterError, "is not a folder"):
            demo.check_demo_folder(cuts, force=True)

    def test_seed_must_be_in_range(self):
        from splitter import SplitterError

        for seed in (-1, demo.MAX_SEED + 1, 2.5, True):
            with self.subTest(seed=seed):
                with self.assertRaisesRegex(SplitterError, "seed must be a whole number"):
                    demo.check_seed(seed)
        demo.check_seed(demo.MAX_SEED)

    def test_command_line_runs_on_the_demo_files(self):
        rehearsal = os.path.join(self.folder, "rehearsal.wav")
        refs = os.path.join(self.folder, "refs")
        charts = os.path.join(self.folder, "songs.tsv")
        second = os.path.join(self.folder, "second-recording.wav")
        proposed = os.path.join(self.folder, "proposed.json")
        commands = (
            ["gaps", rehearsal, "--no-cache"],
            ["match", rehearsal, "--refs", refs, "--no-cache"],
            ["timeline", rehearsal, "--refs", refs, "--no-cache"],
            ["keycheck", rehearsal, "--charts", charts, "--section", "1:10-1:50"],
            ["sync", rehearsal, second],
            ["propose", rehearsal, "--refs", refs, "--charts", charts, "--out", proposed, "--no-cache"],
            ["repair", rehearsal, os.path.join(self.folder, "repaired.wav")],
            ["covers", "--out", os.path.join(self.folder, "cli-cover.svg"), "--audio", rehearsal, "--no-log"],
        )
        for argv in commands:
            with self.subTest(command=argv[0]):
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(main(argv), 0)
        # propose refuses to overwrite a cuts file a person may have edited
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(main(commands[5]), 2)
        self.assertIn("--force", err.getvalue())


class DemoImagesTest(unittest.TestCase):
    """docs/images/*.svg are drawn from the demo's numbers in docs/images/demo-numbers.json."""

    def test_images_are_up_to_date(self):
        script = os.path.join(ROOT, "docs", "make_demo_images.py")
        done = subprocess.run(
            [sys.executable, script, "--check"], cwd=ROOT, capture_output=True, text=True, timeout=120
        )
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("up to date: split.svg, sync.svg", done.stdout)


if __name__ == "__main__":
    unittest.main()
