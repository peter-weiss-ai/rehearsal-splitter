"""Measure the peak memory of the main commands on a long synthetic recording.

From the repository root, with the audio packages installed:

    python3 tools/measure_memory.py --minutes 10

It writes a synthetic recording of that length (48 kHz, stereo, 24-bit by
default, with quiet gaps and overloaded passages) into a temporary folder,
runs each command in a process of its own and prints that process's peak
resident memory as the operating system reports it, and how long it took.
Works on macOS and Linux (it needs `os.wait4`).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from typing import List, Optional, Sequence, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BLOCK_SECONDS = 10.0
"""Audio generated and written at a time, so the generator itself stays small."""

AUDIO_PACKAGES: Tuple[str, ...] = ("numpy", "scipy", "librosa", "soundfile", "soxr", "numba")
"""What the measured commands need: the same list as `splitter.__main__.AUDIO_PACKAGES`."""


def missing_packages() -> List[str]:
    """Return the audio packages that cannot be imported."""
    missing = []
    for name in AUDIO_PACKAGES:
        try:
            found = importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):
            found = False
        if not found:
            missing.append(name)
    return missing


def write_recording(
    path: str, seconds: float, rate: int, channels: int, seed: int = 0, gap_every: float = 150.0
) -> int:
    """Write a synthetic recording: chords over noise, 4 s of near-silence every
    `gap_every` seconds, and every seventh block overloaded and hard-clipped.

    Returns:
        The number of frames written.
    """
    import numpy as np
    import soundfile

    rng = np.random.RandomState(seed)
    total = int(round(seconds * rate))
    block = int(BLOCK_SECONDS * rate)
    chords = ((220.0, 277.2, 329.6), (196.0, 246.9, 293.7), (174.6, 220.0, 261.6))
    with soundfile.SoundFile(path, "w", samplerate=rate, channels=channels, subtype="PCM_24") as out:
        for index, first in enumerate(range(0, total, block)):
            count = min(block, total - first)
            t = (first + np.arange(count)) / rate
            notes = chords[index % len(chords)]
            mono = sum(np.sin(2 * np.pi * f * t) for f in notes) / len(notes)
            audio = 0.4 * mono[:, None] + 0.02 * rng.standard_normal((count, channels))
            if index % 7 == 3:
                audio *= 4.0
            in_gap = (t % gap_every) > gap_every - 4.0
            audio[in_gap] *= 0.001
            out.write(np.clip(audio, -1.0, 1.0))
    return total


def run_measured(argv: Sequence[str], timeout: float) -> Tuple[int, float, float, str]:
    """Run a command and return (exit status, peak memory in MB, seconds, end of its stderr).

    Peak memory is the child's maximum resident set size from `os.wait4`
    (bytes on macOS, kilobytes on Linux). A command still running after
    `timeout` seconds is killed and reported with status -9.
    """
    started = time.monotonic()
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(list(argv), cwd=ROOT, stdout=subprocess.DEVNULL, stderr=errors)
        while True:
            pid, status, usage = os.wait4(process.pid, os.WNOHANG)
            if pid:
                break
            if time.monotonic() - started > timeout:
                process.kill()
                pid, status, usage = os.wait4(process.pid, 0)
                break
            time.sleep(0.05)
        process.returncode = os.waitstatus_to_exitcode(status)
        errors.seek(0)
        tail = errors.read()[-2000:].decode("utf-8", "replace")
    unit = 1 if sys.platform == "darwin" else 1024
    return process.returncode, usage.ru_maxrss * unit / 1e6, time.monotonic() - started, tail


def _positive(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if not (math.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError(f"must be a positive number, got {text!r}")
    return value


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser."""
    parser = argparse.ArgumentParser(
        description="Peak memory of gaps, propose, repair and export on a long synthetic recording."
    )
    parser.add_argument("--minutes", type=_positive, default=10.0, help="recording length (default 10)")
    parser.add_argument("--rate", type=int, default=48000, help="sample rate in Hz (default 48000)")
    parser.add_argument("--channels", type=int, default=2, help="channels (default 2)")
    parser.add_argument(
        "--cut-minutes", type=_positive, default=5.0, help="length of the exported cut (default 5)"
    )
    parser.add_argument(
        "--timeout", type=_positive, default=1800.0, help="seconds allowed per command (default 1800)"
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Write the recording, run the commands and print the table."""
    args = build_parser().parse_args(argv)
    if not hasattr(os, "wait4"):
        print("error: this tool needs os.wait4 (macOS or Linux)", file=sys.stderr)
        return 2
    if args.rate < 8000 or args.channels < 1:
        print("error: --rate must be at least 8000 and --channels at least 1", file=sys.stderr)
        return 2
    missing = missing_packages()
    if missing:
        print(
            f"error: this tool needs {', '.join(missing)}, which "
            f"{'is' if len(missing) == 1 else 'are'} not installed. Install the audio packages "
            "with: python3 -m pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 3
    cut_seconds = min(args.cut_minutes, args.minutes) * 60.0
    splitter = [sys.executable, "-m", "splitter"]
    with tempfile.TemporaryDirectory() as folder:
        recording = os.path.join(folder, "long.wav")
        frames = write_recording(recording, args.minutes * 60.0, args.rate, args.channels)
        refs = os.path.join(folder, "refs")
        os.mkdir(refs)
        write_recording(os.path.join(refs, "Reference.wav"), 30.0, args.rate, args.channels, seed=1)
        cuts = os.path.join(folder, "cut.json")
        with open(cuts, "w", encoding="utf-8") as handle:
            json.dump({"source": "long.wav", "cuts": [{"title": "Cut", "start": 0, "end": cut_seconds}]}, handle)
        size = os.path.getsize(recording) / 1e6
        print(
            f"recording: {args.minutes:g} min, {args.rate} Hz, {args.channels} channel(s), "
            f"24-bit, {size:.0f} MB on disk, {frames} frames"
        )
        commands: List[Tuple[str, List[str]]] = [
            ("gaps", ["gaps", recording, "--no-cache"]),
            ("propose", ["propose", recording, "--refs", refs, "--out", os.path.join(folder, "p.json"),
                         "--no-cache"]),
            ("repair (whole file)", ["repair", recording, os.path.join(folder, "repaired.wav")]),
            (f"export (one {cut_seconds / 60:g} min cut)", ["export", cuts, "--out", os.path.join(folder, "songs")]),
        ]
        print(f"{'command':<28} {'peak memory':>12} {'time':>9}")
        failed = 0
        for label, command in commands:
            status, megabytes, seconds, errors = run_measured(splitter + command, args.timeout)
            last = (errors.strip().splitlines() or [""])[-1]
            note = "" if status == 0 else f"  (exit status {status}: {last})"
            failed += status != 0
            print(f"{label:<28} {megabytes:9.0f} MB {seconds:7.1f} s{note}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
