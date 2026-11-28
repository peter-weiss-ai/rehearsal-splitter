"""Tests for splitter.keycheck: chart parsing (pure Python) and key ranking (needs audio packages)."""
import os
import unittest

from support import EXAMPLES, MISSING, needs_audio

from splitter import keycheck
from splitter.keycheck import ChartError

if not MISSING:
    from splitter import demo


class ChordParsingTest(unittest.TestCase):
    def test_common_chords(self):
        self.assertEqual([pc for pc, _ in keycheck.chord_tones("C")], [0, 4, 7])
        self.assertEqual([pc for pc, _ in keycheck.chord_tones("F#m7")], [6, 9, 1, 4])
        self.assertEqual([pc for pc, _ in keycheck.chord_tones("Bbmaj7")], [10, 2, 5, 9])
        self.assertEqual([pc for pc, _ in keycheck.chord_tones("Bdim")], [11, 2, 5])
        self.assertEqual([pc for pc, _ in keycheck.chord_tones("Esus2")], [4, 6, 11])

    def test_extensions_get_half_weight(self):
        weights = dict(keycheck.chord_tones("G7"))
        self.assertEqual(weights[7], 1.0)
        self.assertEqual(weights[5], 0.5)  # the seventh, F

    def test_slash_chord_adds_its_bass(self):
        tones = dict(keycheck.chord_tones("D/F#"))
        self.assertIn(6, tones)
        self.assertEqual(len(keycheck.chord_tones("C/E")), 3)  # E is already in C

    def test_unknown_chord_quality_gives_a_clear_error(self):
        with self.assertRaises(ChartError) as caught:
            keycheck.chord_tones("Cmaj13#11")
        message = str(caught.exception)
        self.assertIn("unknown chord quality 'maj13#11'", message)
        self.assertIn("Cmaj13#11", message)
        self.assertIn("Known qualities", message)

    def test_bad_root_and_bass(self):
        with self.assertRaisesRegex(ChartError, "note name A to G"):
            keycheck.chord_tones("H7")
        with self.assertRaisesRegex(ChartError, "plain note name"):
            keycheck.chord_tones("C/Em")


class ChartFileTest(unittest.TestCase):
    def test_example_chart_file_parses(self):
        charts = keycheck.load_charts(os.path.join(EXAMPLES, "songs.example.tsv"))
        self.assertEqual([c.song for c in charts], ["Song A", "Song B", "Song C", "Song D"])
        self.assertEqual(charts[1].key, "Dm")
        self.assertNotIn("|", charts[0].chords)

    def test_errors_name_the_line(self):
        cases = {
            "Song\t100\tC\n": "expected 4 tab-separated fields",
            "Song\tfast\tC\tC F G\n": "tempo 'fast' is not a number",
            "Song\t-5\tC\tC F G\n": "tempo must be a positive number",
            "Song\t100\tC\t| |\n": "has no chords",
            "\t100\tC\tC\n": "song name is empty",
            "A\t100\tC\tC\nA\t90\tG\tG\n": "listed twice",
            "Song\t100\tC\tC Fx G\n": "unknown chord quality 'x'",
            "# only a comment\n\n": "no songs found",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(ChartError) as caught:
                    keycheck.parse_charts(text, source="charts.tsv")
                self.assertIn(expected, str(caught.exception))
        with self.assertRaisesRegex(ChartError, "line 2"):
            keycheck.parse_charts("# header\nSong\t100\tC\tC Q\n", source="charts.tsv")

    def test_missing_file(self):
        with self.assertRaisesRegex(ChartError, "not found"):
            keycheck.load_charts(os.path.join(EXAMPLES, "no-such-file.tsv"))


@needs_audio
class KeyRankingTest(unittest.TestCase):
    def test_two_keys_are_told_apart(self):
        g_major = demo.Song("In G", "G", 100.0, ("G", "C", "D", "G"), ("Em", "C", "D", "G"), "VC")
        d_minor = demo.Song("In Dm", "Dm", 100.0, ("Dm", "Gm", "A7", "Dm"), ("Bb", "Gm", "A7", "Dm"), "VC")
        charts = keycheck.parse_charts(demo.chart_text((g_major, d_minor)))
        for song in (g_major, d_minor):
            with self.subTest(song=song.name):
                audio = demo.render_song(song, 22050, seed=3)
                ranking = keycheck.rank_charts(keycheck.section_profile(audio, 22050), charts)
                self.assertEqual(ranking[0].song, song.name)
                self.assertGreater(ranking[0].score - ranking[1].score, 0.2)

    def test_too_short_section_is_rejected(self):
        import numpy as np

        with self.assertRaisesRegex(keycheck.SectionTooShortError, "too short"):
            keycheck.section_profile(np.zeros(1000), 22050)

    def test_short_and_silent_sections_of_a_file(self):
        import shutil
        import tempfile

        import numpy as np

        from splitter import export
        from splitter.propose import _key_check

        song = demo.Song("In G", "G", 100.0, ("G", "C", "D", "G"), ("Em", "C", "D", "G"), "VC")
        charts = keycheck.parse_charts(demo.chart_text((song,)))
        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder)
        path = os.path.join(folder, "take.wav")
        export.write_wav(path, demo.render_song(song, 22050, seed=3), 22050)
        for end, length in ((4.5, "1.5"), (6.5, "3.5")):
            with self.subTest(length=length):
                with self.assertRaisesRegex(keycheck.SectionTooShortError, f"{length} s, need at least 4 s"):
                    keycheck.check_file(path, charts, 3.0, end)
        self.assertEqual(keycheck.check_file(path, charts, 3.0, 7.0)[0].song, "In G")
        # `propose` notes why a stretch was not checked instead of stopping.
        self.assertEqual(_key_check(path, charts, 3.0, 4.5), (None, "stretch under 4 s"))
        silent = os.path.join(folder, "silent.wav")
        export.write_wav(silent, np.zeros(10 * 22050), 22050)
        with self.assertRaisesRegex(keycheck.NoNotesError, "the section is silent"):
            keycheck.check_file(silent, charts)
        self.assertEqual(_key_check(silent, charts, 1.0, 9.0), (None, "no notes found"))

    def test_a_short_signal_gives_no_library_warning(self):
        import warnings
        from unittest import mock

        song = demo.Song("In G", "G", 100.0, ("G", "C", "D", "G"), ("Em", "C", "D", "G"), "VC")
        audio = demo.render_song(song, 22050, seed=3)[: int(2.5 * 22050)]
        with mock.patch.object(keycheck, "MIN_SECTION_SECONDS", 2.0):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                profile = keycheck.section_profile(audio, 22050)
        self.assertEqual(profile.shape, (12,))
        self.assertEqual([str(w.message) for w in caught if issubclass(w.category, UserWarning)], [])

if __name__ == "__main__":
    unittest.main()
