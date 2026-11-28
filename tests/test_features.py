"""Tests for splitter.features: loading, block-wise chroma and the content-hashed cache."""
import os
import shutil
import tempfile
import unittest
import zipfile
from unittest import mock

from support import MISSING, needs_audio

if not MISSING:
    import numpy as np

    from splitter import demo, export, features
    from splitter.features import AudioError

SR = 22050


@needs_audio
class FeaturesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.mkdtemp()
        song = demo.Song("A", "C", 120.0, ("C", "F", "G", "C"), ("Am", "F", "C", "G"), "VCVC")
        cls.audio = demo.render_song(song, SR, seed=1)
        cls.path = os.path.join(cls.folder, "take.wav")
        export.write_wav(cls.path, cls.audio, SR)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.folder)

    def test_shapes_and_unit_columns(self):
        feats = features.compute_features(self.audio.astype(np.float32))
        frames = 1 + len(self.audio) // features.HOP
        self.assertEqual(feats.chroma.shape, (12, frames))
        self.assertEqual(feats.rms.shape, (frames,))
        norms = np.linalg.norm(feats.chroma, axis=0)
        self.assertTrue(np.allclose(norms[norms > 0], 1.0, atol=1e-3))

    def test_blocks_give_nearly_the_same_chroma_as_one_pass(self):
        y = self.audio.astype(np.float32)
        whole = features.compute_features(y, block_frames=10_000)
        pieces = features.compute_features(y, block_frames=40, pad_frames=20)
        self.assertEqual(whole.chroma.shape, pieces.chroma.shape)
        self.assertGreater(float(np.mean(np.sum(whole.chroma * pieces.chroma, axis=0))), 0.99)

    def test_cache_is_keyed_by_content_not_name(self):
        cache = os.path.join(self.folder, "cache")
        first = features.features(self.path, cache)
        self.assertEqual(len(os.listdir(cache)), 1)
        renamed = os.path.join(self.folder, "renamed.wav")
        shutil.copyfile(self.path, renamed)
        again = features.features(renamed, cache)
        self.assertEqual(len(os.listdir(cache)), 1)  # same content, same entry
        np.testing.assert_array_equal(first.chroma, again.chroma)
        changed = os.path.join(self.folder, "changed.wav")
        export.write_wav(changed, self.audio * 0.5, SR)
        features.features(changed, cache)
        self.assertEqual(len(os.listdir(cache)), 2)  # new content, new entry

    def test_damaged_cache_entry_is_recomputed(self):
        cache = os.path.join(self.folder, "cache-damaged")
        os.makedirs(cache)
        entry = os.path.join(cache, features.content_key(self.path) + ".npz")
        with open(entry, "wb") as handle:
            handle.write(b"not a zip file")
        feats = features.features(self.path, cache)
        fresh = features.features(self.path, None)
        np.testing.assert_array_equal(feats.chroma, fresh.chroma)
        np.testing.assert_array_equal(feats.rms, fresh.rms)
        self.assertTrue(zipfile.is_zipfile(entry))  # the damaged entry was replaced
        again = features.features(self.path, cache)
        np.testing.assert_array_equal(again.chroma, fresh.chroma)

    def test_a_tiny_file_gives_no_library_warning(self):
        import warnings

        tiny = os.path.join(self.folder, "tiny.wav")
        export.write_wav(tiny, self.audio[:100], SR)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            feats = features.features(tiny, None)
        self.assertEqual(feats.chroma.shape[0], 12)
        self.assertEqual([str(w.message) for w in caught if issubclass(w.category, UserWarning)], [])

    def test_load_mono_errors(self):
        with self.assertRaisesRegex(AudioError, "not found"):
            features.load_mono(os.path.join(self.folder, "missing.wav"))
        not_audio = os.path.join(self.folder, "notes.wav")
        with open(not_audio, "w") as handle:
            handle.write("this is text")
        with self.assertRaisesRegex(AudioError, "cannot read audio file .*notes.wav: [A-Za-z][^:]*; if it is not WAV"):
            features.load_mono(not_audio)
        with self.assertRaisesRegex(AudioError, "no audio at or after"):
            features.load_mono(self.path, offset=10_000.0)

    def test_load_mono_section_and_stereo(self):
        stereo = os.path.join(self.folder, "stereo.wav")
        export.write_wav(stereo, np.stack([self.audio, self.audio], axis=1), SR)
        piece = features.load_mono(stereo, offset=1.0, duration=2.0)
        self.assertEqual(piece.ndim, 1)
        self.assertAlmostEqual(len(piece) / SR, 2.0, delta=0.01)

    def test_load_mono_matches_librosa_when_read_in_pieces(self):
        import librosa
        import soundfile

        rng = np.random.RandomState(3)
        stereo = os.path.join(self.folder, "stereo44.wav")
        y = 0.3 * rng.standard_normal((44100 * 3 + 123, 2))
        soundfile.write(stereo, y, 44100, subtype="PCM_24")
        # Offsets that are exact in binary: librosa truncates offset * rate to a
        # sample, load_mono rounds it, so 0.7 s could land one sample apart.
        with mock.patch.object(features, "_READ_FRAMES", 10_000):  # many pieces
            for offset, duration in ((0.0, None), (0.75, 1.25), (2.5, None)):
                with self.subTest(offset=offset, duration=duration):
                    mine = features.load_mono(stereo, offset=offset, duration=duration)
                    theirs, _ = librosa.load(stereo, sr=SR, mono=True, offset=offset, duration=duration)
                    self.assertEqual(mine.shape, theirs.shape)
                    np.testing.assert_allclose(mine, theirs, atol=1e-6)

    def test_frame_rms_matches_librosa(self):
        import librosa

        expected = librosa.feature.rms(y=self.audio.astype(np.float32), frame_length=2 * features.HOP,
                                       hop_length=features.HOP)[0]
        np.testing.assert_allclose(features.frame_rms(self.audio, block_frames=7), expected, atol=1e-7)

    def test_cache_key_changes_with_the_library_version(self):
        import librosa

        before = features.content_key(self.path)
        with mock.patch.object(librosa, "__version__", "0.0.1"):
            self.assertNotEqual(features.content_key(self.path), before)
        self.assertEqual(features.content_key(self.path), before)

    def test_downsample(self):
        chroma = np.abs(np.random.RandomState(0).standard_normal((12, 9)))
        small = features.downsample(chroma)
        self.assertEqual(small.shape, (12, 4))
        self.assertTrue(np.allclose(np.linalg.norm(small, axis=0), 1.0))
        self.assertEqual(features.downsample(chroma[:, :1]).shape, (12, 1))

    def test_format_time(self):
        self.assertEqual(features.format_time(125.4), "2:05")
        self.assertEqual(features.format_time(-3), "0:00")


if __name__ == "__main__":
    unittest.main()
