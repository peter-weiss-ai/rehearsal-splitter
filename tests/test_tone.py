"""Tests for splitter.tone: band levels, the proposed EQ curve, the curve file, and applying it."""
import json
import os
import shutil
import tempfile
import unittest
import wave

from support import MISSING, needs_audio

from splitter import SplitterError, tone

if not MISSING:
    import numpy as np
    import soundfile

    from splitter import export

SR = 32000


def _flat(level=0.0, centers=tone.BAND_CENTERS):
    return [(hz, level) for hz in centers]


def _gain(curve, hz):
    """Gain of the band whose center is nearest to `hz`."""
    return min(curve, key=lambda point: abs(point[0] - hz))[1]


class MatchCurveTest(unittest.TestCase):
    def test_removes_a_share_of_the_difference(self):
        curve = tone.match_curve(_flat(4.0), _flat(), strength=0.5)
        self.assertEqual(len(curve), len(tone.BAND_CENTERS))
        self.assertAlmostEqual(_gain(curve, 100.0), -2.0)
        self.assertAlmostEqual(_gain(curve, 500.0), -2.0)
        self.assertEqual(tone.match_curve(_flat(4.0), _flat(), strength=0.0), _flat())

    def test_never_cuts_the_voice_range_but_may_boost_it(self):
        curve = tone.match_curve(_flat(4.0), _flat(), strength=1.0)
        for hz, gain in curve:
            if 1000.0 <= hz <= 4000.0:
                self.assertEqual(gain, 0.0, hz)
        self.assertAlmostEqual(_gain(curve, 800.0), -4.0)
        self.assertAlmostEqual(_gain(curve, 5000.0), -4.0)
        self.assertAlmostEqual(_gain(tone.match_curve(_flat(-3.0), _flat(), strength=1.0), 2000.0), 3.0)

    def test_does_half_as_much_at_the_top(self):
        curve = tone.match_curve(_flat(4.0), _flat(), strength=1.0)
        self.assertAlmostEqual(_gain(curve, 8000.0), -4.0)
        self.assertAlmostEqual(_gain(curve, 10000.0), -2.0)
        self.assertAlmostEqual(_gain(curve, 16000.0), -2.0)

    def test_limits_cuts_and_boosts(self):
        self.assertAlmostEqual(_gain(tone.match_curve(_flat(30.0), _flat(), strength=1.0), 100.0), -9.0)
        self.assertAlmostEqual(_gain(tone.match_curve(_flat(-30.0), _flat(), strength=1.0), 100.0), 4.5)
        wide = tone.match_curve(_flat(30.0), _flat(), strength=1.0, max_cut_db=24.0)
        self.assertAlmostEqual(_gain(wide, 100.0), -24.0)

    def test_one_odd_band_is_spread_over_its_neighbors(self):
        own = [(hz, 8.0 if abs(hz - 250.0) < 1.0 else 0.0) for hz in tone.BAND_CENTERS]
        curve = tone.match_curve(own, _flat(), strength=1.0)
        self.assertAlmostEqual(_gain(curve, 250.0), -4.0)
        self.assertAlmostEqual(_gain(curve, 198.0), -2.0)
        self.assertAlmostEqual(_gain(curve, 315.0), -2.0)
        self.assertAlmostEqual(_gain(curve, 125.0), 0.0)

    def test_uses_only_the_bands_both_recordings_have(self):
        curve = tone.match_curve(_flat(2.0), _flat(centers=tone.BAND_CENTERS[:20]))
        self.assertEqual([hz for hz, _ in curve], list(tone.BAND_CENTERS[:20]))
        with self.assertRaisesRegex(SplitterError, "fewer than three bands"):
            tone.match_curve(_flat(), _flat(centers=tone.BAND_CENTERS[:2]))

    def test_bad_settings_are_named(self):
        for kwargs, message in (
            ({"strength": 1.5}, "strength must be from 0 to 1"),
            ({"strength": float("nan")}, "strength must be from 0 to 1"),
            ({"max_cut_db": -1.0}, "largest cut"),
            ({"max_boost_db": 99.0}, "largest boost"),
        ):
            with self.subTest(**kwargs):
                with self.assertRaisesRegex(SplitterError, message):
                    tone.match_curve(_flat(1.0), _flat(), **kwargs)


class CurveFileTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder)
        self.path = os.path.join(self.folder, "curve.json")

    def test_round_trip(self):
        points = tone.match_curve(_flat(3.0), _flat())
        document = tone.curve_document(points, "a note")
        self.assertEqual(list(document), ["note", "points"])
        with open(self.path, "w", encoding="utf-8") as handle:
            json.dump(document, handle)
        loaded = tone.load_curve(self.path)
        self.assertEqual(len(loaded), len(points))
        for (hz, db), (hz_read, db_read) in zip(points, loaded):
            self.assertAlmostEqual(hz, hz_read, delta=0.06)
            self.assertAlmostEqual(db, db_read, delta=0.005)
        self.assertNotIn("note", tone.curve_document(points))

    def test_each_rule_has_a_message(self):
        ok = {"hz": 100.0, "db": -3.0}
        cases = (
            ([], "expected an object"),
            ({"points": [ok, {"hz": 200, "db": 0}], "gain": 1}, "unknown key 'gain'"),
            ({"points": [ok]}, "2 to 200 points"),
            ({"points": "no"}, "2 to 200 points"),
            ({"points": [ok] * 201}, "2 to 200 points"),
            ({"points": [ok, [200, 0]]}, "point 2 must be an object"),
            ({"points": [ok, {"hz": 200}]}, "point 2 must be an object"),
            ({"points": [ok, {"hz": 200, "db": 0, "q": 1}]}, "point 2 must be an object"),
            ({"points": [{"hz": 0, "db": 0}, ok]}, "point 1: 'hz' must be a number from 1 to 100000"),
            ({"points": [ok, {"hz": True, "db": 0}]}, "point 2: 'hz'"),
            ({"points": [ok, {"hz": float("inf"), "db": 0}]}, "point 2: 'hz'"),
            ({"points": [ok, {"hz": 200, "db": 30}]}, "point 2: 'db' must be a number from -24 to 24"),
            ({"points": [ok, {"hz": 200, "db": "3"}]}, "point 2: 'db'"),
            ({"points": [ok, {"hz": 200, "db": float("nan")}]}, "point 2: 'db'"),
            ({"points": [ok, {"hz": 100.0, "db": 0}]}, "point 2: 'hz' must be higher"),
        )
        for data, message in cases:
            with self.subTest(message=message):
                with self.assertRaises(SplitterError) as caught:
                    tone.parse_curve(data, "c.json")
                self.assertIn(message, str(caught.exception))
                self.assertTrue(str(caught.exception).startswith("c.json: "))

    def test_missing_or_broken_file(self):
        with self.assertRaisesRegex(SplitterError, "curve file not found"):
            tone.load_curve(self.path)
        with open(self.path, "w", encoding="utf-8") as handle:
            handle.write("{not json")
        with self.assertRaisesRegex(SplitterError, "not valid JSON"):
            tone.load_curve(self.path)
        with open(self.path, "w", encoding="utf-8") as handle:
            handle.write("[" * 100000)
        with self.assertRaisesRegex(SplitterError, "not valid JSON"):
            tone.load_curve(self.path)


def _noise(seconds, seed=1, channels=1, level=0.05):
    rng = np.random.RandomState(seed)
    shape = (int(seconds * SR), channels) if channels > 1 else int(seconds * SR)
    return level * rng.standard_normal(shape)


def _samples(path):
    with wave.open(path, "rb") as handle:
        return np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2").reshape(
            -1, handle.getnchannels()
        )


# A room's coloring: boomy lows, dull highs.
ROOM = [(40.0, 9.0), (160.0, 6.0), (500.0, 0.0), (2000.0, 0.0), (6300.0, -4.0), (12000.0, -4.0)]


@needs_audio
class ToneFilesTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder)

    def path(self, name):
        return os.path.join(self.folder, name)

    def write(self, name, audio, subtype="PCM_16"):
        soundfile.write(self.path(name), audio, SR, subtype=subtype)
        return self.path(name)

    def test_white_noise_rises_one_db_per_band(self):
        levels = tone.band_levels(self.write("noise.wav", _noise(20.0)))
        self.assertEqual(len(levels), 27)  # the 16 kHz band needs more than 32 kHz
        for hz, level in levels:
            if hz >= 100.0:
                self.assertAlmostEqual(level, 10.0 * np.log10(hz / 1000.0), delta=1.0, msg=hz)

    def test_level_and_channel_count_do_not_change_the_measurement(self):
        mono = _noise(8.0)
        quiet = tone.band_levels(self.write("quiet.wav", 0.1 * mono, "FLOAT"))
        stereo = tone.band_levels(self.write("stereo.wav", np.stack([mono, mono], axis=1), "FLOAT"))
        for (_, a), (_, b), (_, c) in zip(tone.band_levels(self.write("mono.wav", mono, "FLOAT")), quiet, stereo):
            self.assertAlmostEqual(a, b, places=3)
            self.assertAlmostEqual(a, c, places=3)

    def test_a_part_of_the_file_is_measured(self):
        audio = np.concatenate((np.zeros(4 * SR), _noise(6.0)))
        source = self.write("late.wav", audio)
        self.assertEqual(len(tone.band_levels(source, 4.5, 9.5)), 27)
        with self.assertRaisesRegex(SplitterError, "is this part silent"):
            tone.band_levels(source, 0.0, 3.0)
        with self.assertRaisesRegex(SplitterError, r"is 0\.20 s long; it needs at least 0\.51 s"):
            tone.band_levels(source, 5.0, 5.2)
        with self.assertRaisesRegex(SplitterError, "is 0.00 s long"):
            tone.band_levels(source, 60.0, None)

    def test_a_colored_copy_is_brought_back_within_one_db(self):
        desk = _noise(20.0, seed=2)
        from scipy.signal import fftconvolve

        room = fftconvolve(desk, tone.design_filter(ROOM, SR), mode="same")
        desk_path = self.write("desk.wav", desk, "FLOAT")
        room_path = self.write("room.wav", room, "FLOAT")
        wanted = tone.band_levels(desk_path)
        before = tone.band_levels(room_path)
        worst_before = max(abs(a - b) for (_, a), (_, b) in zip(before, wanted))
        self.assertGreater(worst_before, 7.0)
        curve = tone.match_curve(before, wanted, strength=1.0, max_boost_db=9.0)
        tone.clean_file(room_path, self.path("clean.wav"), curve)
        after = tone.band_levels(self.path("clean.wav"))
        for (hz, a), (_, b) in zip(after, wanted):
            if 50.0 <= hz < tone.AIR_HZ:
                self.assertAlmostEqual(a, b, delta=1.0, msg=hz)
            elif hz >= tone.AIR_HZ:  # only half of the 4 dB is given back up here
                self.assertAlmostEqual(a, b - 2.0, delta=1.0, msg=hz)

    def test_same_length_and_no_shift_in_time(self):
        audio = np.zeros((3 * SR, 2))
        audio[SR, 0] = 0.5  # one click in each channel, at different times
        audio[2 * SR + 7, 1] = -0.5
        source = self.write("clicks.wav", audio)
        result = tone.clean_file(source, self.path("out.wav"), ROOM, gain_db=0.0)
        out = _samples(self.path("out.wav"))
        self.assertEqual((result.frames, result.sr, result.channels), (3 * SR, SR, 2))
        self.assertEqual(out.shape, (3 * SR, 2))
        self.assertEqual(int(np.argmax(np.abs(out[:, 0]))), SR)
        self.assertEqual(int(np.argmax(np.abs(out[:, 1]))), 2 * SR + 7)
        # Linear phase: what the filter adds around a click is the same before and after it.
        np.testing.assert_array_equal(out[SR - 500 : SR, 0], out[SR + 500 : SR : -1, 0])

    def test_a_level_curve_changes_nothing(self):
        audio = _noise(2.0, seed=3, channels=2)
        source = self.write("in.wav", audio)
        result = tone.clean_file(source, self.path("out.wav"), [(100.0, 0.0), (5000.0, 0.0)])
        self.assertAlmostEqual(result.gain_db, 0.0, places=3)
        self.assertEqual(result.limited_share, 0.0)
        difference = _samples(self.path("out.wav")).astype(int) - _samples(source)
        self.assertLessEqual(int(np.abs(difference).max()), 1)

    def test_block_length_does_not_change_the_result(self):
        audio = np.clip(_noise(4.0, seed=4, channels=2, level=0.3), -1.0, 1.0)
        source = self.write("in.wav", audio)
        results = []
        for number, seconds in enumerate((30.0, 1.0, 0.37, 0.01)):
            target = self.path(f"out-{number}.wav")
            results.append(tone.clean_file(source, target, ROOM, block_seconds=seconds))
            with open(target, "rb") as handle:
                data = handle.read()
            if number:
                self.assertEqual(data, first, seconds)
            first = data
        self.assertGreater(results[0].limited_share, 0.0)  # the limiter is part of what is compared
        self.assertEqual(len({(r.limited_share, round(r.gain_db, 9)) for r in results}), 1)

    def test_the_default_gain_keeps_the_level(self):
        audio = _noise(4.0, seed=5)
        source = self.write("in.wav", audio, "FLOAT")
        result = tone.clean_file(source, self.path("out.wav"), ROOM)
        out = _samples(self.path("out.wav"))[:, 0] / 32768.0
        self.assertEqual(result.limited_share, 0.0)
        self.assertNotAlmostEqual(result.gain_db, 0.0, places=1)
        self.assertAlmostEqual(
            10 * np.log10(np.mean(out**2) / np.mean(audio**2)), 0.0, delta=0.05
        )

    def test_peaks_stay_under_the_ceiling_and_quiet_parts_are_untouched(self):
        audio = _noise(6.0, seed=6, level=0.02)
        audio[2 * SR : 3 * SR] *= 40.0  # one loud second, far over the ceiling
        source = self.write("in.wav", audio, "FLOAT")
        boost = [(100.0, 3.0), (5000.0, 3.0)]
        result = tone.clean_file(source, self.path("out.wav"), boost, gain_db=0.0, ceiling_db=-6.0)
        out = _samples(self.path("out.wav"))[:, 0] / 32768.0
        ceiling = 10 ** (-6.0 / 20.0)
        self.assertLessEqual(float(np.abs(out).max()), ceiling + 1.0 / 32768.0)
        self.assertAlmostEqual(result.peak_db, -6.0, delta=0.05)
        self.assertGreater(result.max_reduction_db, 6.0)
        self.assertTrue(0.1 < result.limited_share < 0.25, result.limited_share)
        quiet = slice(4 * SR, 6 * SR)  # well after the loud second: only the 3 dB boost
        self.assertAlmostEqual(
            10 * np.log10(np.mean(out[quiet] ** 2) / np.mean(audio[quiet] ** 2)), 3.0, delta=0.05
        )

    def test_silence_stays_silent(self):
        source = self.write("silence.wav", np.zeros(SR))
        result = tone.clean_file(source, self.path("out.wav"), ROOM)
        self.assertEqual((result.gain_db, result.peak_db, result.limited_share), (0.0, None, 0.0))
        self.assertFalse(_samples(self.path("out.wav")).any())

    def test_bad_paths_and_settings(self):
        source = self.write("in.wav", _noise(1.0))
        target = self.path("out.wav")
        text = self.path("notes.wav")
        with open(text, "w", encoding="utf-8") as handle:
            handle.write("not audio")
        cases = (
            ((self.path("missing.wav"), target, ROOM), {}, "audio file not found"),
            ((text, target, ROOM), {}, "cannot read"),
            ((source, self.folder, ROOM), {}, "is a folder"),
            ((source, source, ROOM), {}, "must be a different file"),
            ((source, target, ROOM[:1]), {}, "2 to 200 points"),
            ((source, target, ROOM), {"ceiling_db": 1.0}, "ceiling must be from -60 to 0"),
            ((source, target, ROOM), {"gain_db": float("nan")}, "gain must be from -60 to 60"),
        )
        for args, kwargs, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(SplitterError, message):
                    tone.clean_file(*args, **kwargs)
        self.assertFalse(os.path.exists(target))
        self.assertEqual([n for n in os.listdir(self.folder) if n.startswith(".tmp-")], [])

    def test_the_input_is_not_changed(self):
        source = self.write("in.wav", _noise(1.0))
        with open(source, "rb") as handle:
            before = handle.read()
        tone.band_levels(source)
        tone.clean_file(source, self.path("out.wav"), ROOM)
        with open(source, "rb") as handle:
            self.assertEqual(handle.read(), before)


if __name__ == "__main__":
    unittest.main()
