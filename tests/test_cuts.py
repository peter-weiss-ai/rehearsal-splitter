"""Tests for cuts-file validation in splitter.export. Pure Python: no audio packages needed."""
import json
import os
import sys
import tempfile
import unittest

from support import EXAMPLES

from splitter import export
from splitter.export import CutsError


def _cuts(**top):
    document = {"source": "take.wav", "cuts": [{"title": "Song", "start": 0, "end": 10}]}
    document.update(top)
    return document


class ParseCutsTest(unittest.TestCase):
    def test_example_file_is_valid(self):
        cutlist = export.load_cuts(os.path.join(EXAMPLES, "cuts.example.json"))
        self.assertEqual([c.title for c in cutlist.cuts], ["Song A", "Song B", "Song C", "Jam", "Song D"])
        self.assertEqual([c.number for c in cutlist.cuts], [1, 2, 3, 4, 5])
        self.assertEqual(cutlist.skipped, 1)
        self.assertIsNone(cutlist.cuts[-1].end)
        self.assertEqual(cutlist.source, os.path.join(EXAMPLES, "rehearsal.wav"))

    def test_defaults_and_overrides(self):
        cutlist = export.parse_cuts(_cuts(fade_out=0.5, repair=False), base_dir="/music")
        self.assertEqual(cutlist.fade_in, export.DEFAULTS["fade_in"])
        self.assertEqual(cutlist.fade_out, 0.5)
        self.assertFalse(cutlist.repair)
        self.assertFalse(cutlist.joined)
        self.assertTrue(export.parse_cuts(_cuts(joined=True)).joined)
        self.assertEqual(cutlist.source, os.path.normpath("/music/take.wav"))

    def test_titles_are_tidied(self):
        cutlist = export.parse_cuts(_cuts(cuts=[{"title": "  Two   spaces ", "start": 1}]))
        self.assertEqual(cutlist.cuts[0].title, "Two spaces")
        self.assertIsNone(cutlist.cuts[0].end)

    def test_errors_say_what_and_where(self):
        cases = [
            ([], "top level must be a JSON object"),
            ({"cuts": [{"title": "A", "start": 0}]}, '"source" must be the path'),
            (_cuts(cuts=[]), '"cuts" must be a non-empty list'),
            (_cuts(strat=1), "unknown key(s) 'strat'"),
            (_cuts(cuts=[{"title": "A", "strat": 0}]), "cut 1: unknown key(s) 'strat'"),
            (_cuts(cuts=[{"title": "", "start": 0}]), '"title" must be non-empty text'),
            (_cuts(cuts=[{"title": "A", "start": -1}]), '"start" must be a number'),
            (_cuts(cuts=[{"title": "A", "start": True}]), '"start" must be a number'),
            (_cuts(cuts=[{"title": "A", "start": float("nan")}]), '"start" must be a number'),
            (
                _cuts(cuts=[{"title": "A", "start": 5, "end": 5}]),
                '"end" must be a number of seconds after start',
            ),
            (_cuts(cuts=[{"title": "A", "start": 0, "skip": "yes"}]), '"skip" must be true or false'),
            (_cuts(fade_in=-1), '"fade_in" must be a number from 0 to 30'),
            (_cuts(peak_db=3), '"peak_db" must be a number from -30 to 0'),
            (_cuts(repair="no"), '"repair" must be true or false'),
            (_cuts(joined=1), '"joined" must be true or false'),
            (
                _cuts(cuts=[{"title": "A", "start": 0, "end": 10}, {"title": "B", "start": 8, "end": 20}]),
                "cut 2 ('B'): starts at 8 s, before the previous cut ends at 10 s",
            ),
            (
                _cuts(cuts=[{"title": "A", "start": 0}, {"title": "B", "start": 8, "end": 20}]),
                "the cut before it has no end",
            ),
            (_cuts(cuts=[{"title": "A", "start": 0, "skip": True}]), "every cut is marked skip"),
            (_cuts(cuts=[{"title": "x" * 201, "start": 0}]), "longer than 200 characters"),
            (_cuts(note=5), '"note" must be text'),
            (_cuts(cuts=[{"title": "A", "start": 0, "note": ["x"]}]), "cut 1 ('A'): \"note\" must be text"),
            (_cuts(cuts=["A"]), "cut 1: each cut must be a JSON object"),
            (_cuts(cuts={"title": "A"}), '"cuts" must be a non-empty list'),
            (_cuts(source=""), '"source" must be the path'),
            (_cuts(max_gain_db=41), '"max_gain_db" must be a number from 0 to 40'),
            (_cuts(target_rms_db="loud"), '"target_rms_db" must be a number from -60 to 0'),
            (_cuts(fade_out=float("inf")), '"fade_out" must be a number from 0 to 30'),
            (_cuts(cuts=[{"title": "A", "start": 0, "end": "10"}]), '"end" must be a number'),
            (_cuts(cuts=[{"start": 0}]), '"title" must be non-empty text'),
        ]
        for document, expected in cases:
            with self.subTest(expected=expected):
                with self.assertRaises(CutsError) as caught:
                    export.parse_cuts(document, name="cuts.json")
                self.assertIn(expected, str(caught.exception))

    def test_times_and_settings_too_large_for_a_float_are_rejected(self):
        huge = 10 ** 400  # what json gives for a literal 1 followed by 400 zeros
        cases = [
            (_cuts(cuts=[{"title": "A", "start": huge}]), '"start" must be at most 604800 seconds'),
            (_cuts(cuts=[{"title": "A", "start": 1e305}]), '"start" must be at most 604800 seconds'),
            (_cuts(cuts=[{"title": "A", "start": 0, "end": huge}]), '"end" must be at most 604800 seconds'),
            (_cuts(cuts=[{"title": "A", "start": 0, "end": 1e305}]), '"end" must be at most 604800 seconds'),
            (_cuts(cuts=[{"title": "A", "start": -huge}]), '"start" must be a number of seconds, 0 or more'),
            (_cuts(fade_in=huge), '"fade_in" must be a number from 0 to 30'),
            (_cuts(max_gain_db=-huge), '"max_gain_db" must be a number from 0 to 40'),
        ]
        for document, expected in cases:
            with self.subTest(expected=expected):
                with self.assertRaises(CutsError) as caught:
                    export.parse_cuts(document, name="cuts.json")
                self.assertIn(expected, str(caught.exception))
        week = export.MAX_TIME_SECONDS
        cutlist = export.parse_cuts(_cuts(cuts=[{"title": "A", "start": week - 1, "end": week}]))
        self.assertEqual((cutlist.cuts[0].start, cutlist.cuts[0].end), (week - 1.0, float(week)))

    def test_skipped_cuts_are_not_numbered_or_checked_for_overlap(self):
        document = _cuts(
            cuts=[
                {"title": "A", "start": 0, "end": 10},
                {"title": "False start", "start": 5, "end": 9, "skip": True},
                {"title": "B", "start": 10, "end": 20},
            ]
        )
        cutlist = export.parse_cuts(document)
        self.assertEqual([(c.number, c.title) for c in cutlist.cuts], [(1, "A"), (2, "B")])
        self.assertEqual(cutlist.skipped, 1)


class LoadCutsTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.folder.name, "cuts.json")

    def tearDown(self):
        self.folder.cleanup()

    def _write(self, text):
        with open(self.path, "w", encoding="utf-8") as handle:
            handle.write(text)

    def test_invalid_json_names_line_and_column(self):
        self._write('{\n  "source": "a.wav",\n  "cuts": [\n    {"title": "A" "start": 0}\n  ]\n}\n')
        with self.assertRaisesRegex(CutsError, r"not valid JSON: .* at line 4 column"):
            export.load_cuts(self.path)

    def test_huge_numbers_in_the_file_give_a_message(self):
        self._write('{"source": "a.wav", "cuts": [{"title": "A", "start": 1' + "0" * 400 + "}]}")
        with self.assertRaisesRegex(CutsError, r"^cuts.json, cut 1 \('A'\): \"start\" must be at most"):
            export.load_cuts(self.path)

    def test_numbers_with_thousands_of_digits_give_a_message(self):
        # Python 3.11+ (and 3.9.14+, 3.10.7+) refuse to convert such a number at all,
        # with a plain ValueError; older versions read it and the range check refuses it.
        self._write('{"source": "a.wav", "cuts": [{"title": "A", "start": 1' + "0" * 5000 + "}]}")
        with self.assertRaises(CutsError) as caught:
            export.load_cuts(self.path)
        if hasattr(sys, "get_int_max_str_digits"):
            self.assertEqual(
                str(caught.exception), "cuts.json is not valid JSON for a cuts file: a number in it has too many digits"
            )
        else:
            self.assertIn('"start" must be at most', str(caught.exception))

    def test_deeply_nested_json_gives_a_message(self):
        self._write("[" * 100000)
        with self.assertRaisesRegex(CutsError, "cuts.json is not valid JSON for a cuts file: it is nested too deeply"):
            export.load_cuts(self.path)

    def test_duplicate_keys_are_rejected(self):
        self._write('{"source": "a.wav", "source": "b.wav", "cuts": [{"title": "A", "start": 0}]}')
        with self.assertRaisesRegex(CutsError, "'source' appears twice"):
            export.load_cuts(self.path)

    def test_missing_file(self):
        with self.assertRaisesRegex(CutsError, "not found"):
            export.load_cuts(os.path.join(self.folder.name, "nope.json"))

    def test_file_that_is_not_utf8_or_not_a_file(self):
        with open(self.path, "wb") as handle:
            handle.write(b'{"source": "caf\xe9.wav"}')  # Latin-1, not UTF-8
        with self.assertRaisesRegex(CutsError, "cannot read cuts file"):
            export.load_cuts(self.path)
        with self.assertRaisesRegex(CutsError, "cannot read cuts file"):
            export.load_cuts(self.folder.name)  # a folder

    def test_duplicate_keys_inside_a_cut_name_the_file(self):
        self._write('{"source": "a.wav", "cuts": [{"title": "A", "start": 0, "start": 1}]}')
        with self.assertRaisesRegex(CutsError, r"^cuts.json: key 'start' appears twice"):
            export.load_cuts(self.path)

    def test_relative_source_is_taken_from_the_cuts_folder(self):
        self._write(json.dumps(_cuts(source="audio/take.wav")))
        cutlist = export.load_cuts(self.path)
        self.assertEqual(cutlist.source, os.path.join(self.folder.name, "audio", "take.wav"))

    def test_written_document_round_trips(self):
        document = export.cuts_document("take.wav", [("A", 0.5, 30.0, "note"), ("B", 31.0, None, "")])
        export.write_json(self.path, document)
        cutlist = export.load_cuts(self.path)
        self.assertEqual([(c.title, c.start, c.end, c.note) for c in cutlist.cuts],
                         [("A", 0.5, 30.0, "note"), ("B", 31.0, None, "")])
        self.assertEqual(os.listdir(self.folder.name), ["cuts.json"])


class FileNameTest(unittest.TestCase):
    def test_safe_filename(self):
        self.assertEqual(export.safe_filename("Night/Day: Live?"), "Night_Day_ Live_")
        self.assertEqual(export.safe_filename("  ..hidden. "), "hidden")
        self.assertEqual(export.safe_filename("tab\there"), "tab_here")
        self.assertEqual(export.safe_filename("..."), "untitled")
        self.assertEqual(export.safe_filename("Café"), "Café")
        self.assertEqual(export.safe_filename("Cafe\u0301"), "Café")  # NFC: one character, as typed

    def test_long_titles_fit_the_file_name_limit_of_every_system(self):
        titles = ("音楽" * 100, "\U0001f941" * 150, "é" * 199 + "x", "a" * 119 + " b", "x" * 200, "ab" + "\u0301" * 150)
        for title in titles:
            with self.subTest(title=title[:8]):
                stem = export.safe_filename(title)
                self.assertLessEqual(len(stem), export.MAX_NAME_CHARACTERS)
                self.assertLessEqual(len(stem.encode("utf-8")), export.MAX_NAME_BYTES)
                self.assertEqual(stem, stem.strip(" ."))
                self.assertTrue(title.startswith(stem), stem)  # whole characters, never part of one
                name = export.output_name(export.Cut(number=105, title=title, start=0.0, end=None))
                self.assertLessEqual(len(name.encode("utf-8")), 255)
        self.assertEqual(export.safe_filename("x" * 200), "x" * export.MAX_NAME_CHARACTERS)
        self.assertEqual(export.safe_filename("音" * 200), "音" * 66)  # 3 bytes each: 198 of 200

    def test_output_name(self):
        cut = export.Cut(number=3, title="Song", start=0.0, end=None)
        self.assertEqual(export.output_name(cut), "03 Song.wav")


if __name__ == "__main__":
    unittest.main()
