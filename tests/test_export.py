"""Tests for splitter.export: cutting, fades, leveling and WAV output."""
import contextlib
import io
import json
import os
import tempfile
import unittest
import wave
from unittest import mock

from support import MISSING, needs_audio, tone

if not MISSING:
    import numpy as np

    from splitter import SplitterError, export
    from splitter.export import CutsError

SR = 44100


def _read_wav(path):
    with wave.open(path, "rb") as handle:
        frames = handle.readframes(handle.getnframes())
        data = np.frombuffer(frames, dtype="<i2").astype(np.float64) / 32768.0
        channels = handle.getnchannels()
        return data.reshape(-1, channels), handle.getframerate()


@needs_audio
class ExportTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        root = self.folder.name
        left = tone(12.0, SR, 220.0, peak=0.3)
        right = tone(12.0, SR, 330.0, peak=0.2)
        stereo = np.stack([left, right], axis=1)
        stereo[int(2.0 * SR) : int(2.5 * SR)] *= 5.0  # an overloaded half second
        self.source = os.path.join(root, "take.wav")
        export.write_wav(self.source, np.clip(stereo, -1.0, 1.0), SR)
        self.out = os.path.join(root, "songs")

    def tearDown(self):
        self.folder.cleanup()

    def _cuts(self, cuts, source="take.wav", **settings):
        path = os.path.join(self.folder.name, "cuts.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"source": source, "cuts": cuts, **settings}, handle)
        return export.load_cuts(path)

    def test_files_durations_and_a_cut_under_one_and_a_half_seconds(self):
        cutlist = self._cuts(
            [
                {"title": "First", "start": 0.0, "end": 4.0},
                {"title": "Short one", "start": 4.0, "end": 5.2},
                {"title": "Skipped", "start": 5.2, "end": 6.0, "skip": True},
                {"title": "Last", "start": 6.0, "end": None},
            ]
        )
        written = export.export(cutlist, self.out)
        names = sorted(os.listdir(self.out))
        self.assertEqual(names, ["01 First.wav", "02 Short one.wav", "03 Last.wav"])
        expected = {"01 First.wav": 4.0, "02 Short one.wav": 1.2, "03 Last.wav": 6.0}
        for song in written:
            data, rate = _read_wav(song.path)
            name = os.path.basename(song.path)
            self.assertEqual(rate, SR)
            self.assertEqual(data.shape[1], 2)
            self.assertAlmostEqual(data.shape[0] / SR, expected[name], delta=1.0 / SR)
            self.assertAlmostEqual(song.duration, expected[name], delta=1.0 / SR)
            self.assertLessEqual(float(np.abs(data).max()), 10 ** (-1 / 20) + 1e-4)
            self.assertLess(float(np.abs(data[0]).max()), 1e-3)  # faded in
            self.assertLess(float(np.abs(data[-1]).max()), 1e-3)  # faded out
        self.assertGreater(written[0].clipped_runs, 0)  # the overloaded passage was repaired

    def test_only_and_end_past_the_recording(self):
        cutlist = self._cuts(
            [{"title": "A", "start": 0.0, "end": 3.0}, {"title": "B", "start": 3.0, "end": 30.0}]
        )
        written = export.export(cutlist, self.out, only=[2])
        self.assertEqual(len(written), 1)
        self.assertTrue(written[0].end_clamped)
        self.assertAlmostEqual(written[0].duration, 9.0, delta=1.0 / SR)
        with self.assertRaisesRegex(CutsError, "no cut with track number 7"):
            export.export(cutlist, self.out, only=[7])

    def test_cut_after_the_end_and_missing_source(self):
        with self.assertRaisesRegex(CutsError, "after the recording ends"):
            export.export(self._cuts([{"title": "A", "start": 20.0, "end": 25.0}]), self.out)
        os.unlink(self.source)
        with self.assertRaisesRegex(CutsError, "source recording not found"):
            export.export(self._cuts([{"title": "A", "start": 0.0, "end": 1.0}]), self.out)

    def test_unreadable_or_empty_source(self):
        with open(self.source, "w") as handle:
            handle.write("this is not audio")
        with self.assertRaisesRegex(CutsError, "cannot read source recording .*: [^:]+; if it is not WAV, FLAC, Ogg or AIFF"):
            export.export(self._cuts([{"title": "A", "start": 0.0, "end": 1.0}]), self.out)
        with wave.open(self.source, "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(SR)
        with self.assertRaisesRegex(CutsError, "source recording is empty"):
            export.export(self._cuts([{"title": "A", "start": 0.0, "end": 1.0}]), self.out)

    def test_bad_output_folders_are_refused(self):
        cutlist = self._cuts([{"title": "A", "start": 0.0, "end": 1.0}])
        with self.assertRaisesRegex(SplitterError, "exists and is not a folder"):
            export.export(cutlist, self.source)
        with self.assertRaisesRegex(SplitterError, "cannot create the folder"):
            export.export(cutlist, os.path.join(self.source, "songs"))  # under a file
        with self.assertRaisesRegex(CutsError, "no track numbers"):
            export.export(cutlist, self.out, only=[])
        self.assertFalse(os.path.exists(self.out))

    def test_export_never_overwrites_its_source(self):
        os.makedirs(self.out)
        inside = os.path.join(self.out, "01 A.wav")
        os.replace(self.source, inside)
        cutlist = self._cuts([{"title": "A", "start": 0.0, "end": 1.0}], source="songs/01 A.wav")
        with self.assertRaisesRegex(SplitterError, "would overwrite the source recording"):
            export.export(cutlist, self.out)

    def test_joined_file_holds_every_song_two_seconds_apart(self):
        cuts = [
            {"title": "First", "start": 0.0, "end": 4.0},
            {"title": "Skipped", "start": 4.0, "end": 5.0, "skip": True},
            {"title": "Second", "start": 5.0, "end": 6.5},
            {"title": "Last", "start": 8.0, "end": None},
        ]
        written = export.export(self._cuts(cuts, joined=True), self.out)
        self.assertEqual(sorted(os.listdir(self.out))[0], export.JOINED_NAME)
        joined, rate = _read_wav(os.path.join(self.out, export.JOINED_NAME))
        self.assertEqual((rate, joined.shape[1]), (SR, 2))
        gap = int(export.JOINED_GAP_SECONDS * SR)
        self.assertEqual([song.joined_start for song in written], [0.0, (4 * SR + gap) / SR, (5.5 * SR + 2 * gap) / SR])
        for song in written:
            data, _ = _read_wav(song.path)
            first = int(round(song.joined_start * SR))
            np.testing.assert_array_equal(joined[first : first + data.shape[0]], data)  # the same samples as the song
        self.assertEqual(joined.shape[0], 9.5 * SR + 2 * gap)
        self.assertEqual(float(np.abs(joined[4 * SR : 4 * SR + gap]).max()), 0.0)  # silence between songs

    def test_joined_file_needs_every_song_and_a_whole_export(self):
        cutlist = self._cuts(
            [{"title": "A", "start": 0.0, "end": 3.0}, {"title": "B", "start": 3.0, "end": 6.0}], joined=True
        )
        written = export.export(cutlist, self.out, only=[2])
        self.assertIsNone(written[0].joined_start)
        self.assertNotIn(export.JOINED_NAME, os.listdir(self.out))
        real = export.write_wav

        def fail_on_b(path, *args):
            if path.endswith("02 B.wav"):
                raise OSError("disk full")
            return real(path, *args)

        with mock.patch.object(export, "write_wav", fail_on_b), self.assertRaisesRegex(OSError, "disk full"):
            export.export(cutlist, self.out)
        self.assertEqual(sorted(os.listdir(self.out)), ["01 A.wav", "02 B.wav"], "no half-written joined file")
        self.assertIsNone(export.export(self._cuts([{"title": "A", "start": 0.0, "end": 1.0}]), self.out)[0].joined_start)

    def test_export_command_prints_where_each_song_starts(self):
        from splitter.__main__ import main

        path = os.path.join(self.folder.name, "joined.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"source": "take.wav", "joined": True, "cuts": [
                {"title": "First", "start": 0.0, "end": 4.0}, {"title": "Second", "start": 5.0, "end": 6.5}]}, handle)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main(["export", path, "--out", self.out]), 0)
        self.assertIn("00 All songs.wav: every song above, 2 s apart. Song starts:\n    0:00:00  First\n    0:00:06  Second",
                      out.getvalue())
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main(["export", path, "--out", self.out, "--only", "2"]), 0)
        self.assertIn("00 All songs.wav not written: it needs every song, and --only picks some", out.getvalue())

    def test_output_files_get_normal_permissions(self):
        written = export.export(self._cuts([{"title": "A", "start": 0.0, "end": 1.0}]), self.out)
        mask = os.umask(0)
        os.umask(mask)
        self.assertEqual(os.stat(written[0].path).st_mode & 0o777, 0o666 & ~mask)


@needs_audio
class FadeAndLevelTest(unittest.TestCase):
    def test_fades_shrink_to_fit_a_very_short_clip(self):
        for count in (1, 2, 10, 1000):
            with self.subTest(samples=count):
                y = np.ones(count)
                out = export.fade(y, SR, 0.3, 1.5)
                self.assertEqual(out.shape, y.shape)
                self.assertEqual(out[0], 0.0)
                self.assertEqual(out[-1], 0.0)
                self.assertTrue(np.all((out >= 0) & (out <= 1)))
                np.testing.assert_array_equal(y, np.ones(count))  # input untouched

    def test_fades_on_stereo_and_without_fades(self):
        y = np.ones((SR, 2))
        out = export.fade(y, SR, 0.1, 0.1)
        np.testing.assert_array_equal(out[:, 0], out[:, 1])
        self.assertEqual(out[SR // 2, 0], 1.0)
        np.testing.assert_array_equal(export.fade(y, SR, 0.0, 0.0), y)

    def test_level_reaches_the_target_when_the_peak_allows(self):
        y = tone(3.0, SR, 220.0, peak=0.05)
        out, gain, limited = export.level(y, SR, target_rms_db=-20.0, peak_db=-1.0)
        self.assertFalse(limited)
        self.assertAlmostEqual(export.loudness_db(out, SR), -20.0, places=3)

    def test_level_respects_the_peak_ceiling_and_max_gain(self):
        y = tone(3.0, SR, 220.0, peak=0.05)
        y[1000] = 0.9  # one big peak
        out, gain, limited = export.level(y, SR, target_rms_db=-10.0, peak_db=-1.0)
        self.assertTrue(limited)
        self.assertAlmostEqual(float(np.abs(out).max()), 10 ** (-1 / 20), places=6)
        quiet = tone(3.0, SR, 220.0, peak=1e-3)
        _, gain, _ = export.level(quiet, SR, target_rms_db=-10.0, max_gain_db=12.0)
        self.assertEqual(gain, 12.0)

    def test_16_bit_round_trip_is_exact(self):
        import soundfile

        samples = np.arange(-32768, 32768, 7, dtype=np.int64)
        with tempfile.TemporaryDirectory() as folder:
            first = os.path.join(folder, "first.wav")
            with wave.open(first, "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(SR)
                handle.writeframes(samples.astype("<i2").tobytes())
            audio, _ = soundfile.read(first, dtype="float64")
            second = os.path.join(folder, "second.wav")
            export.write_wav(second, audio, SR)
            with wave.open(second, "rb") as handle:
                again = np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2")
        np.testing.assert_array_equal(again, samples)

    def test_silence_is_left_alone(self):
        out, gain, limited = export.level(np.zeros(SR), SR)
        self.assertEqual((gain, limited), (0.0, False))
        self.assertIsNone(export.loudness_db(np.zeros(SR), SR))


if __name__ == "__main__":
    unittest.main()
