"""Tests for splitter.sync: offset and clock drift between two recordings."""
import unittest

from support import MISSING, needs_audio, percussive

if not MISSING:
    import numpy as np

    from splitter import demo, sync

SR = 8000


@needs_audio
class SyncTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first = percussive(200.0, SR, seed=21)

    def test_offset_within_5_ms_and_50_ppm_drift_within_10_ppm(self):
        for offset, drift in ((2.75, 50.0), (0.8, -50.0)):
            with self.subTest(offset=offset, drift=drift):
                second = demo.second_recording(self.first, SR, offset=offset, drift_ppm=drift)
                result = sync.estimate(self.first, SR, second, SR)
                self.assertLess(abs(result.offset - offset) * 1000.0, 5.0)
                self.assertLess(abs(result.drift_ppm - drift), 10.0)
                self.assertEqual(result.confidence, "high")
                self.assertAlmostEqual(result.to_first(10.0), offset + 10.0 * (1 + drift / 1e6), delta=0.005)

    def test_other_sample_rates_work(self):
        first = percussive(90.0, 22050, seed=4)
        second = demo.second_recording(first, 22050, offset=1.5, drift_ppm=50.0)
        result = sync.estimate(first, 22050, second, 22050, window=20.0)
        self.assertLess(abs(result.offset - 1.5) * 1000.0, 5.0)

    def test_weak_windows_are_rejected(self):
        second = demo.second_recording(self.first, SR, offset=2.75, drift_ppm=50.0)
        rng = np.random.RandomState(5)
        # the device recorded something unrelated for 30 s: those windows must not be used
        second[60 * SR : 90 * SR] = 0.3 * percussive(30.0, SR, seed=99) + 0.01 * rng.standard_normal(30 * SR)
        result = sync.estimate(self.first, SR, second, SR)
        rejected = [w for w in result.windows if 60.0 <= w.time <= 90.0]
        self.assertTrue(rejected)
        self.assertEqual([w.status for w in rejected], ["weak"] * len(rejected), rejected)
        self.assertLess(abs(result.offset - 2.75) * 1000.0, 5.0)
        self.assertLess(abs(result.drift_ppm - 50.0), 10.0)

    def test_unrelated_recordings_raise_a_clear_error(self):
        other = percussive(200.0, SR, seed=77)
        with self.assertRaisesRegex(sync.SyncError, "same performance"):
            sync.estimate(self.first, SR, other, SR)

    def test_fit_reports_an_outlier(self):
        times = np.arange(15.0, 300.0, 30.0)
        matches = [(t, 2.0 + 1.00005 * t, 0.9, 0.5, True) for t in times]
        matches[4] = (matches[4][0], matches[4][1] + 0.4, 0.9, 0.5, True)  # one window 400 ms off
        matches.append((315.0, 0.0, 0.1, 0.0, False))  # one weak window
        result = sync.fit(matches)
        self.assertEqual([w.status for w in result.windows].count("outlier"), 1)
        self.assertEqual(result.windows[4].status, "outlier")
        self.assertEqual(result.windows[-1].status, "weak")
        self.assertAlmostEqual(result.offset, 2.0, places=6)
        self.assertAlmostEqual(result.drift_ppm, 50.0, places=3)

    def test_single_window_gives_offset_without_drift(self):
        result = sync.fit([(15.0, 17.5, 0.9, 0.5, True)])
        self.assertEqual(result.rate, 1.0)
        self.assertAlmostEqual(result.offset, 2.5)
        self.assertEqual(result.confidence, "low")

    def test_report_has_no_negative_zero(self):
        result = sync.SyncResult(
            offset=-0.00001, rate=1.0, drift_ppm=-0.01, windows=(), rms_error_ms=0.0,
            max_error_ms=0.0, confidence="low",
        )
        lines = sync.describe(result, "a.wav", "b.wav")
        self.assertEqual(lines[0], "a.wav time = 0.0000 s + 1.00000000 x b.wav time")
        self.assertEqual(lines[1], "offset 0.0 ms, drift +0.0 ppm (+0.00 ms per minute)")

    def test_bad_input(self):
        with self.assertRaises(sync.SyncError):
            sync.estimate(np.zeros(100), SR, np.zeros(100), SR)
        with self.assertRaises(sync.SyncError):
            sync.estimate(self.first, SR, self.first, SR, window=1.0)
        with self.assertRaises(sync.SyncError):
            sync.to_sync_rate(np.zeros((SR, 2)), SR)


if __name__ == "__main__":
    unittest.main()
