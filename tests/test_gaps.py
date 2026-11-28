"""Tests for splitter.gaps: stretches of music, gaps and candidate cut points."""
import unittest

from support import MISSING, needs_audio

if not MISSING:
    import librosa
    import numpy as np

    from splitter import SplitterError, demo, features, gaps

SR = 22050


def _rms(y):
    """Frame loudness on the same grid as splitter.features."""
    samples = y.astype(np.float32)
    return librosa.feature.rms(y=samples, frame_length=2 * features.HOP, hop_length=features.HOP)[0]


def _short_song(name, key_chords, tempo, seed):
    song = demo.Song(name, "C", tempo, key_chords, key_chords[::-1], "VC")
    return demo.render_song(song, SR, seed=seed)


@needs_audio
class GapsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.RandomState(11)
        songs = [
            _short_song("A", ("C", "F", "G", "C"), 120.0, 1),
            _short_song("B", ("Am", "Dm", "E", "Am"), 100.0, 2),
            _short_song("C", ("D", "G", "A", "D"), 140.0, 3),
        ]
        quiet = (2.0, 3.0, 5.0, 2.0)
        pieces, cls.truth, position = [], [], 0
        for index, song in enumerate(songs):
            pieces.append(np.zeros(int(quiet[index] * SR)))
            position += len(pieces[-1])
            cls.truth.append((position / SR, (position + len(song)) / SR))
            pieces.append(song)
            position += len(song)
        pieces.append(np.zeros(int(quiet[-1] * SR)))
        y = np.concatenate(pieces)
        y += 0.002 * rng.standard_normal(len(y))
        cls.rms = _rms(y)
        cls.duration = len(y) / SR

    def test_known_gaps_are_found_within_one_second(self):
        spans = gaps.music_spans(self.rms)
        self.assertEqual(len(spans), 3)
        found = gaps.gaps_between(spans, self.rms)
        self.assertEqual(len(found), 2)
        for gap, (before, after) in zip(found, zip(self.truth, self.truth[1:])):
            self.assertLess(abs(gap.start - before[1]), 1.0)
            self.assertLess(abs(gap.end - after[0]), 1.0)
            self.assertGreater(gap.cut, before[1])
            self.assertLess(gap.cut, after[0])
        for span, (start, end) in zip(spans, self.truth):
            self.assertLess(abs(span.start - start), 1.0)
            self.assertLess(abs(span.end - end), 1.0)

    def test_proposed_cuts_surround_the_music_and_never_overlap(self):
        spans = gaps.music_spans(self.rms)
        cuts = gaps.cut_times(spans, gaps.gaps_between(spans, self.rms), self.duration)
        for (start, end), span in zip(cuts, spans):
            self.assertLessEqual(start, span.start)
            self.assertGreaterEqual(end, span.end)
        for (_, end), (start, _) in zip(cuts, cuts[1:]):
            self.assertLessEqual(end, start)

    def test_continuous_playing_yields_no_cut(self):
        song = demo.Song("Long", "G", 110.0, ("G", "Em", "C", "D"), ("C", "D", "G", "G"), "VCVCVCVC")
        y = demo.render_song(song, SR, seed=4)
        rms = _rms(y + 0.002 * np.random.RandomState(1).standard_normal(len(y)))
        spans = gaps.music_spans(rms)
        self.assertEqual(len(spans), 1)
        self.assertEqual(gaps.gaps_between(spans, rms), [])

    def test_a_short_pause_inside_a_song_is_not_a_gap(self):
        noise = np.random.RandomState(2)
        y = _short_song("A", ("C", "F", "G", "C"), 120.0, 5)
        middle = len(y) // 2
        one_second = y.copy()
        one_second[middle : middle + SR] = 0.0
        rms = _rms(one_second + 0.002 * noise.standard_normal(len(y)))
        self.assertEqual(len(gaps.music_spans(rms)), 1)
        three_seconds = y.copy()
        three_seconds[middle : middle + 3 * SR] = 0.0
        rms = _rms(three_seconds + 0.002 * noise.standard_normal(len(y)))
        self.assertEqual(len(gaps.music_spans(rms, min_gap=4.0)), 1)
        self.assertEqual(len(gaps.music_spans(rms, min_gap=2.0)), 2)

    def test_silence_has_no_music(self):
        self.assertEqual(gaps.music_spans(np.zeros(500)), [])
        self.assertEqual(gaps.music_spans(np.zeros(0)), [])

    def test_quietest_point_rejects_empty_ranges(self):
        with self.assertRaises(SplitterError):
            gaps.quietest_point(self.rms, 10.0, 10.0)
        with self.assertRaises(SplitterError):
            gaps.quietest_point(self.rms, self.duration + 5, self.duration + 9)

    def test_quietest_point_finds_the_dip(self):
        rms = np.ones(200)
        rms[120:126] = 1e-4
        when, depth = gaps.quietest_point(rms, 0.0, 200 / features.FRAME_RATE)
        self.assertAlmostEqual(when * features.FRAME_RATE, 123, delta=3)
        self.assertLess(depth, -40)


if __name__ == "__main__":
    unittest.main()
