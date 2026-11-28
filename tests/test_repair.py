"""Tests for splitter.repair: declip and declick on synthetic signals."""
import os
import shutil
import tempfile
import unittest
import wave

from support import MISSING, needs_audio, percussive, snr_db, tone

if not MISSING:
    import numpy as np

    from splitter import SplitterError, export, repair


def _damaged(sr, seconds=3.0, channels=2):
    """A clipped tone with clicks: work for both stages, in every block."""
    rng = np.random.RandomState(4)
    columns = []
    for channel in range(channels):
        y = np.clip(tone(seconds, sr, 220.0 + 110.0 * channel, peak=1.3), -1.0, 1.0) * 0.999
        where = rng.randint(100, len(y) - 100, size=12)
        y[where] += rng.choice((-0.5, 0.5), size=12)
        columns.append(np.clip(y, -1.0, 1.0))
    return np.stack(columns, axis=1) if channels > 1 else columns[0]


@needs_audio
class DeclipTest(unittest.TestCase):
    def test_clipped_tone_improves_by_at_least_10_db(self):
        for sr in (22050, 44100, 48000):
            for frequency in (110.0, 220.0, 440.0):
                with self.subTest(sr=sr, frequency=frequency):
                    clean = tone(0.5, sr, frequency, peak=1.4)
                    clipped = np.clip(clean, -1.0, 1.0)
                    result = repair.repair(clipped, sr)
                    before = snr_db(clean, clipped)
                    after = snr_db(clean, result.audio)
                    self.assertGreater(result.clipped_runs, 0)
                    self.assertGreater(after, before + 10.0, f"{before:.1f} dB -> {after:.1f} dB")

    def test_rebuilt_peaks_never_shrink(self):
        clipped = np.clip(tone(0.2, 22050, 220.0, peak=1.3), -1.0, 1.0)
        fixed, runs = repair.declip(clipped, 22050)
        self.assertGreater(runs, 0)
        was_clipped = np.abs(clipped) >= repair.CLIP_LEVEL
        self.assertTrue(np.all(np.abs(fixed[was_clipped]) >= repair.CLIP_LEVEL - 1e-12))

    def test_clean_signal_changes_negligibly(self):
        clean = tone(1.0, 44100, 330.0, peak=0.8)
        result = repair.repair(clean, 44100)
        self.assertEqual((result.clipped_runs, result.clicks), (0, 0))
        self.assertLess(float(np.abs(result.audio - clean).max()), 1e-6)

    def test_long_clipped_runs_are_left_alone(self):
        clipped = np.clip(tone(0.5, 22050, 20.0, peak=3.0), -1.0, 1.0)  # runs of many ms
        fixed, runs = repair.declip(clipped, 22050, max_run_ms=1.0)
        self.assertEqual(runs, 0)
        np.testing.assert_array_equal(fixed, clipped)


@needs_audio
class DeclickTest(unittest.TestCase):
    def _with_spikes(self, sr, count=20, seed=1):
        rng = np.random.RandomState(seed)
        clean = 0.3 * np.sin(2 * np.pi * 440.0 * np.arange(sr) / sr)
        spiky = clean.copy()
        step = (sr - 200) // count  # spikes well apart, at random places within their slot
        where = 100 + step * np.arange(count) + rng.randint(0, step // 2, size=count)
        spiky[where] += rng.choice((-0.6, 0.6), size=count)
        return clean, spiky

    def test_single_sample_spikes_are_removed(self):
        for sr in (8000, 22050, 44100, 96000):
            with self.subTest(sr=sr):
                clean, spiky = self._with_spikes(sr)
                fixed, clicks = repair.declick(spiky, sr)
                self.assertEqual(clicks, 20)
                self.assertLess(float(np.abs(fixed - clean).max()), 0.05)

    def test_sharp_percussive_onsets_are_not_flagged(self):
        sr = 44100
        t = np.arange(int(0.4 * sr)) / sr
        kick = 0.8 * np.cos(2 * np.pi * 60.0 * t) * np.exp(-t / 0.08)  # starts at full level
        hits = np.zeros(4 * sr)
        for start in range(int(0.1 * sr), len(hits) - len(kick), int(0.5 * sr)):
            hits[start : start + len(kick)] += kick
        hits += 0.5 * percussive(4.0, sr, seed=5)
        fixed, clicks = repair.declick(hits, sr)
        self.assertEqual(clicks, 0)
        np.testing.assert_array_equal(fixed, hits)

    def test_stereo_spike_is_removed_from_its_channel_only(self):
        sr = 22050
        clean, spiky = self._with_spikes(sr, count=5)
        stereo = np.stack([spiky, clean], axis=1)
        result = repair.repair(stereo, sr)
        self.assertEqual(result.audio.shape, stereo.shape)
        self.assertEqual(result.clicks, 5)
        self.assertLess(float(np.abs(result.audio[:, 0] - clean).max()), 0.05)
        np.testing.assert_allclose(result.audio[:, 1], clean, atol=1e-6)


@needs_audio
class BlockTest(unittest.TestCase):
    def test_block_length_does_not_change_the_result(self):
        sr = 22050
        audio = _damaged(sr)
        whole = repair.repair(audio, sr, block_seconds=100.0)
        self.assertGreater(whole.clipped_runs, 0)
        self.assertGreater(whole.clicks, 0)
        for block_seconds in (0.05, 0.37, 1.0):  # 0.05 s is shorter than the padding
            with self.subTest(block_seconds=block_seconds):
                blocks = repair.repair(audio, sr, block_seconds=block_seconds)
                np.testing.assert_array_equal(blocks.audio, whole.audio)
                self.assertEqual((blocks.clipped_runs, blocks.clicks), (whole.clipped_runs, whole.clicks))

    def test_in_place_gives_the_same_samples_without_a_copy(self):
        sr = 22050
        for channels in (1, 2):
            for block_seconds in (0.05, 1.0):
                with self.subTest(channels=channels, block_seconds=block_seconds):
                    audio = _damaged(sr, channels=channels).astype(np.float32)
                    copy = repair.repair(audio, sr, block_seconds=block_seconds)
                    result = repair.repair(audio, sr, block_seconds=block_seconds, in_place=True)
                    self.assertIs(result.audio, audio)
                    np.testing.assert_array_equal(audio, copy.audio)
                    self.assertEqual(result.peak, copy.peak)
        with self.assertRaises(ValueError):
            frozen = np.zeros(10)
            frozen.flags.writeable = False
            repair.repair(frozen, sr, in_place=True)


@needs_audio
class RepairFileTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder)
        self.source = os.path.join(self.folder, "in.wav")
        self.target = os.path.join(self.folder, "out.wav")

    def _read(self, path):
        with wave.open(path, "rb") as handle:
            data = np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2")
            return data.reshape(-1, handle.getnchannels()), handle.getframerate()

    def test_streamed_file_matches_the_in_memory_repair(self):
        sr = 22050
        audio = _damaged(sr) * 0.7  # rebuilt peaks stay below full scale
        export.write_wav(self.source, audio, sr)
        stored, _ = self._read(self.source)
        stored = stored / 32768.0
        result = repair.repair_file(self.source, self.target, block_seconds=0.5)
        expected = repair.repair(stored, sr)
        written, rate = self._read(self.target)
        self.assertEqual(rate, sr)
        self.assertEqual((result.frames, result.channels), (len(stored), 2))
        self.assertEqual(result.scale_db, 0.0)
        self.assertEqual((result.clipped_runs, result.clicks), (expected.clipped_runs, expected.clicks))
        reference = np.frombuffer(export.pcm16_bytes(expected.audio), dtype="<i2").reshape(-1, 2)
        np.testing.assert_array_equal(written, reference)

    def test_a_clean_loud_file_is_not_scaled(self):
        sr = 44100
        export.write_wav(self.source, tone(2.0, sr, 440.0, peak=0.95), sr)
        before, _ = self._read(self.source)
        result = repair.repair_file(self.source, self.target)
        self.assertEqual((result.clipped_runs, result.clicks, result.scale_db), (0, 0, 0.0))
        after, _ = self._read(self.target)
        np.testing.assert_array_equal(after, before)

    def test_rebuilt_peaks_are_scaled_to_fit(self):
        sr = 44100
        export.write_wav(self.source, np.clip(tone(2.0, sr, 220.0, peak=1.5), -1.0, 1.0), sr)
        result = repair.repair_file(self.source, self.target)
        self.assertGreater(result.clipped_runs, 0)
        self.assertGreater(result.peak, 1.0)
        self.assertLess(result.scale_db, 0.0)
        written, _ = self._read(self.target)
        self.assertAlmostEqual(np.abs(written).max() / 32768.0, 10 ** (-1 / 20), places=3)

    def test_a_float_file_above_full_scale_is_scaled_and_described(self):
        import contextlib
        import io

        import soundfile

        from splitter.__main__ import main

        sr = 8000
        # One sample above full scale per half cycle: nothing to rebuild, but too loud for 16 bits.
        soundfile.write(self.source, 1.2 * np.sin(2 * np.pi * 1000.0 * np.arange(2 * sr) / sr), sr, subtype="FLOAT")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main(["repair", self.source, self.target]), 0)
        self.assertIn("0 clipped runs rebuilt, 0 clicks removed; scaled down", out.getvalue())
        self.assertIn("so the peaks fit in 16 bits", out.getvalue())
        written, _ = self._read(self.target)
        self.assertAlmostEqual(np.abs(written).max() / 32768.0, 10 ** (-1 / 20), places=3)

    def test_bad_paths(self):
        export.write_wav(self.source, tone(1.0, 8000, 220.0, peak=0.5), 8000)
        with self.assertRaisesRegex(SplitterError, "is a folder"):
            repair.repair_file(self.source, self.folder)
        with self.assertRaisesRegex(SplitterError, "different file"):
            repair.repair_file(self.source, self.source)
        with self.assertRaisesRegex(SplitterError, "not found"):
            repair.repair_file(os.path.join(self.folder, "missing.wav"), self.target)
        text = os.path.join(self.folder, "notes.wav")
        with open(text, "w") as handle:
            handle.write("not audio")
        with self.assertRaisesRegex(SplitterError, "cannot read .*; if it is not WAV, FLAC, Ogg or AIFF, convert it"):
            repair.repair_file(text, self.target)
        self.assertFalse(os.path.exists(self.target))


@needs_audio
class InputHandlingTest(unittest.TestCase):
    def test_inputs_are_not_modified(self):
        sr = 22050
        clipped = np.clip(tone(0.3, sr, 220.0, peak=1.4), -1.0, 1.0).astype(np.float32)
        clipped[1000] += 0.5
        before = clipped.copy()
        repair.repair(clipped, sr)
        repair.declip(clipped, sr)
        repair.declick(clipped, sr)
        np.testing.assert_array_equal(clipped, before)

    def test_integer_pcm_is_rejected_with_a_clear_message(self):
        with self.assertRaisesRegex(TypeError, "float samples"):
            repair.repair(np.zeros(100, dtype=np.int16), 44100)

    def test_bad_shape_and_rate_are_rejected(self):
        with self.assertRaises(ValueError):
            repair.repair(np.zeros((2, 2, 2)), 44100)
        with self.assertRaises(ValueError):
            repair.declip(np.zeros(10), 0)

    def test_empty_and_tiny_inputs(self):
        self.assertEqual(repair.repair(np.zeros(0), 44100).audio.shape, (0,))
        self.assertEqual(repair.repair(np.zeros(2), 44100).audio.shape, (2,))


if __name__ == "__main__":
    unittest.main()
