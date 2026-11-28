"""Tests for tools/measure_memory.py and the CI workflow: the recording, the measuring, the token."""
import contextlib
import importlib.util
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

from support import ROOT, needs_audio

from splitter import __main__ as cli


def _tool():
    path = os.path.join(ROOT, "tools", "measure_memory.py")
    spec = importlib.util.spec_from_file_location("measure_memory", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(hasattr(os, "wait4"), "needs os.wait4 (macOS or Linux)")
class RunMeasuredTest(unittest.TestCase):
    def test_status_and_peak_memory_of_one_process(self):
        status, megabytes, _, _ = _tool().run_measured(
            [sys.executable, "-c", "data = b'x' * 60_000_000"], timeout=60
        )
        self.assertEqual(status, 0)
        self.assertGreater(megabytes, 60)
        status, _, _, errors = _tool().run_measured([sys.executable, "-c", "raise SystemExit('no')"], 60)
        self.assertEqual(status, 1)
        self.assertIn("no", errors)

    def test_a_command_that_runs_too_long_is_killed(self):
        status, _, seconds, _ = _tool().run_measured(
            [sys.executable, "-c", "import time; time.sleep(30)"], timeout=0.5
        )
        self.assertEqual(status, -9)
        self.assertLess(seconds, 10)


@unittest.skipUnless(hasattr(os, "wait4"), "needs os.wait4 (macOS or Linux)")
class MissingPackagesTest(unittest.TestCase):
    def test_a_message_instead_of_a_traceback(self):
        tool = _tool()
        self.assertEqual(tool.AUDIO_PACKAGES, cli.AUDIO_PACKAGES)
        err = io.StringIO()
        with mock.patch.object(tool.importlib.util, "find_spec", lambda name: None):
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()) as out:
                status = tool.main(["--minutes", "1"])
        self.assertEqual(status, 3)
        self.assertEqual(out.getvalue(), "")  # stopped before writing anything
        self.assertIn("error: this tool needs numpy, scipy, librosa, soundfile, soxr, numba", err.getvalue())
        self.assertIn("python3 -m pip install -r requirements.txt", err.getvalue())


class WorkflowTest(unittest.TestCase):
    """The CI workflow runs third-party install code, so its token stays read-only."""

    def setUp(self):
        folder = os.path.join(ROOT, ".github", "workflows")
        self.files = sorted(os.path.join(folder, name) for name in os.listdir(folder) if name.endswith(".yml"))

    def test_every_workflow_has_a_read_only_token(self):
        self.assertTrue(self.files)
        for path in self.files:
            with self.subTest(workflow=os.path.basename(path)):
                with open(path, encoding="utf-8") as handle:
                    lines = handle.read().splitlines()
                self.assertIn("permissions:", lines)  # top level: no indentation
                body = []
                for line in lines[lines.index("permissions:") + 1 :]:
                    if line and not line[0].isspace():
                        break
                    if line.strip():
                        body.append(line.strip())
                self.assertEqual(body, ["contents: read"])
                text = "\n".join(lines)
                self.assertNotIn(": write", text)
                self.assertNotIn("write-all", text)
                self.assertNotIn("pull_request_target", text)
                self.assertNotIn("secrets.", text)
                self.assertEqual(text.count("uses: actions/checkout"), text.count("persist-credentials: false"))
                self.assertIn("--only-binary=:all:", text)
                for line in lines:
                    key, _, value = line.strip().partition(": ")
                    if key in ("run", "- run") and value[:1] not in ("|", ">", "'", '"'):
                        # A plain YAML value may not hold ": " or " #": the file would not parse.
                        self.assertNotIn(": ", value, line)
                        self.assertNotIn(" #", value, line)


@needs_audio
class RecordingTest(unittest.TestCase):
    def test_length_format_and_quiet_gaps(self):
        import numpy as np
        import soundfile

        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "long.wav")
            frames = _tool().write_recording(path, 25.0, 8000, 2, gap_every=12.5)
            info = soundfile.info(path)
            audio, _ = soundfile.read(path)
        self.assertEqual((frames, info.frames, info.channels, info.subtype), (200_000, 200_000, 2, "PCM_24"))
        gap = audio[int(9.0 * 8000) : int(12.4 * 8000)]
        music = audio[int(1.0 * 8000) : int(8.0 * 8000)]
        self.assertLess(float(np.abs(gap).max()), 0.01)
        self.assertGreater(float(np.abs(music).max()), 0.3)


if __name__ == "__main__":
    unittest.main()
