"""Tests for splitter.match: finding a known song inside a longer take."""
import unittest

from support import MISSING, needs_audio

if not MISSING:
    import numpy as np

    from splitter import SplitterError, demo, features, match

SR = 22050


def _chroma(y):
    return features.downsample(features.compute_features(y.astype(np.float32)).chroma)


def _songs():
    return (
        demo.Song("Song A", "G", 96.0, ("G", "Em", "C", "D"), ("C", "G", "D", "G"), "VVCVC"),
        demo.Song("Song B", "Dm", 120.0, ("Dm", "Bb", "F", "C"), ("Gm", "Dm", "A7", "Dm"), "VVCVCC"),
        demo.Song("Song C", "A", 84.0, ("A", "F#m", "D", "E"), ("D", "A", "E7", "A"), "VCVC"),
    )


@needs_audio
class MatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.songs = _songs()
        cls.references = [
            match.Reference(song.name, _chroma(demo.render_song(song, SR, seed=100 + i)))
            for i, song in enumerate(cls.songs)
        ]
        cls.takes = {}
        rng = np.random.RandomState(9)
        for scale in (0.9, 1.0, 1.1):
            # 20 s of an unrelated progression, 4 s quiet, then Song B at the given tempo,
            # then 6 s quiet: Song B must be found inside the longer take.
            other = demo.Song("Other", "E", 100.0, ("E", "B", "C#m", "A"), ("A", "B", "E", "E"), "VC")
            lead = demo.render_song(other, SR, seed=7)[: 20 * SR]
            song_b = demo.render_song(cls.songs[1], SR, tempo_scale=scale, seed=200)
            take = np.concatenate((lead, np.zeros(4 * SR), song_b, np.zeros(6 * SR)))
            take += 0.002 * rng.standard_normal(len(take))
            start = (len(lead) + 4 * SR) / SR
            cls.takes[scale] = (_chroma(take), start, start + len(song_b) / SR)

    def test_song_is_located_within_two_seconds_at_three_tempos(self):
        for scale, (chroma, start, end) in self.takes.items():
            with self.subTest(tempo_scale=scale):
                result = match.align(self.references[1].chroma, chroma)
                self.assertLess(abs(result.start - start), 2.0, (result, start))
                self.assertLess(abs(result.end - end), 2.0, (result, end))

    def test_right_reference_ranks_first(self):
        for scale, (chroma, start, end) in self.takes.items():
            with self.subTest(tempo_scale=scale):
                section = match.section(chroma, start, end)
                ranked = match.rank_takes([section], self.references)[0]
                self.assertEqual(ranked[0].song, "Song B")
                self.assertLess(ranked[0].cost, ranked[1].cost)

    def test_single_take_gives_finite_scores(self):
        chroma = self.takes[1.0][0]
        ranked = match.rank_takes([chroma], self.references)
        self.assertEqual(len(ranked), 1)
        self.assertTrue(all(np.isfinite(c.z) and np.isfinite(c.cost) for c in ranked[0]))
        single = match.rank_takes([chroma], self.references[:1])[0]
        self.assertEqual(single[0].z, 0.0)

    def test_standardize_costs_is_finite_in_every_shape(self):
        for shape in ((1, 1), (1, 4), (2, 3), (5, 3)):
            with self.subTest(shape=shape):
                costs = np.random.RandomState(0).uniform(0.0, 0.5, size=shape)
                self.assertTrue(np.all(np.isfinite(match.standardize_costs(costs))))
        self.assertTrue(np.all(match.standardize_costs(np.full((4, 3), 0.2)) == 0.0))

    def test_label_spans_names_known_song_and_leaves_unknown(self):
        chroma, start, end = self.takes[1.0]
        labels = match.label_spans(chroma, [(0.0, 20.0), (start, end)], self.references)
        self.assertEqual(labels[0].title, "Unknown 1")
        self.assertFalse(labels[0].confident)
        self.assertEqual(labels[1].title, "Song B")
        self.assertTrue(labels[1].confident)

    def test_timeline_follows_the_song(self):
        chroma, start, end = self.takes[1.0]
        rms = np.ones(chroma.shape[1] * features.MATCH_DOWNSAMPLE)
        rows = match.timeline(chroma, rms, self.references, window_s=10.0)
        inside = [row.song for row in rows if start + 5 <= row.start <= end - 15]
        self.assertTrue(inside)
        self.assertTrue(all(song == "Song B" for song in inside), inside)

    def test_bad_input_gives_clear_errors(self):
        chroma = self.takes[1.0][0]
        with self.assertRaises(SplitterError):
            match.rank_takes([chroma], [])
        with self.assertRaises(SplitterError):
            match.section(chroma, 50.0, 40.0)
        with self.assertRaises(SplitterError):
            match.section(chroma, 10_000.0, None)
        with self.assertRaises(SplitterError):
            match.align(np.zeros((12, 0)), chroma)

    def test_reference_song_names(self):
        self.assertEqual(match.reference_song("refs/Song B__2.wav"), "Song B")
        self.assertEqual(match.reference_song("Song name.flac"), "Song name")


if __name__ == "__main__":
    unittest.main()
