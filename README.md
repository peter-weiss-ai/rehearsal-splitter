# Rehearsal splitter

A Python tool that helps cut a long rehearsal or live recording into songs: it proposes which song each stretch is and where the gaps are, and a person confirms the cut times before anything is exported.

[![tests](https://github.com/peter-weiss-ai/rehearsal-splitter/actions/workflows/tests.yml/badge.svg)](https://github.com/peter-weiss-ai/rehearsal-splitter/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.9 to 3.13](https://img.shields.io/badge/python-3.9%20to%203.13-blue.svg)

![The demo's five-minute recording as a loudness strip, the songs it found lined up with the true ones, and the five tracks it becomes: Song A, Song B, Song C, Unknown 1 and Song D, each with its length and a generated cover](docs/images/split.svg)

**[See a recording split into songs →](docs/DEMO.md)**

**Why it matters:** splitting a long recording into songs by hand means scrubbing through an hour of audio, and naming takes automatically invites confident mistakes. This proposes the cuts and the names and says "Unknown" rather than guess.

**Measured:** on a synthetic recording with known answers, it finds 5 of 5 songs, with every start and end within 0.43 s of the true one, names all 4 that have a reference recording, and leaves the fifth, a jam with none, as `Unknown 1`.

## What it does

- Finds the stretches of music in a recording, and the quiet gaps between them, from loudness alone, and proposes the quietest moment of each gap as a cut point.
- Proposes a name for each stretch by aligning its chroma (energy in each of the 12 pitch classes over time) with reference recordings of known songs, allowing the tempo to differ by up to a factor of two. A weak or close match is labelled `Unknown 1`, `Unknown 2`, ... instead of being guessed.
- Cross-checks each name with a key check that needs no reference recording: it correlates how much of each of the 12 pitch classes the section holds with a profile built from each song's simple chord chart.
- Writes the proposal as a cuts file (JSON) for a person to check and edit. `export` then cuts exactly what the file says: it rebuilds clipped peaks, removes clicks, fades, levels, and writes one 16-bit WAV file per song.
- Lines up two recordings of the same performance made by different devices: it estimates the offset (where the second starts on the first one's clock) and the clock drift (how far one device's clock gains on the other's), with a report of how many 30-second windows agreed.
- Finishes a set for a music library: tags MP3 files with a small pure-Python ID3v2.3 writer that keeps the fields it is not asked to change and leaves the audio bytes untouched, and draws a square SVG cover in one of five generative styles, one of them a waveform of the recording's own loudness.

## Quick start

Needs Python 3.9 to 3.13. The analysis uses numpy, scipy, librosa, soundfile and soxr, installed into a virtual environment:

```bash
git clone https://github.com/peter-weiss-ai/rehearsal-splitter.git
cd rehearsal-splitter
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m splitter demo --out demo-output
```

The demo synthesises a five-minute "rehearsal" with known answers (four songs that have a reference recording, one jam that does not, quiet gaps, an overloaded passage, and a second copy recorded by another device that starts late and whose clock runs slow), runs every step on it, and prints what it found next to the truth. The first two steps of its output:

```text
Wrote the synthetic rehearsal and its references to demo-output
  rehearsal.wav 4:59 long, 5 songs (4 with a reference recording)

1. Stretches of music, from loudness (gaps.music_spans)
   found              true               start err   end err
   0:02.97 - 1:00.37  0:03.00 - 1:00.74    -0.03 s   -0.37 s
   1:06.69 - 2:16.53  1:06.74 - 2:16.85    -0.05 s   -0.32 s
   2:21.36 - 3:13.56  2:21.35 - 3:13.95    +0.01 s   -0.38 s
   3:21.92 - 3:49.78  3:21.95 - 3:50.21    -0.02 s   -0.43 s
   3:55.17 - 4:56.10  3:55.21 - 4:56.29    -0.04 s   -0.19 s
   candidate cut points: 63.5 s, 138.8 s, 198.9 s, 232.6 s

2. Proposed names (match.label_spans) and key check (keycheck.rank_charts)
   true     proposed     cost  runner-up      key check: best two charts
   Song A   Song A      0.015  Song D 0.201   Song A +0.95, Song D +0.79
   Song B   Song B      0.015  Song D 0.342   Song B +0.95, Song A +0.38
   Song C   Song C      0.016  Song D 0.349   Song C +0.97, Song D +0.37
   Jam      Unknown 1   0.505  Song A 0.528   Song B -0.21, Song A -0.26
   Song D   Song D      0.017  Song A 0.191   Song D +0.94, Song A +0.83
```

The rest covers sync, repair, export and a cover; [docs/walkthrough.md](docs/walkthrough.md) has the complete output and the output of every command below. The same steps one at a time, the way they are used on a real recording:

```bash
python3 -m splitter propose demo-output/rehearsal.wav --refs demo-output/refs --charts demo-output/songs.tsv --out demo-output/proposed.json
cp examples/cuts.example.json demo-output/
python3 -m splitter export demo-output/cuts.example.json --out demo-output/final
python3 -m splitter sync demo-output/rehearsal.wav demo-output/second-recording.wav
```

`propose` writes a cuts file for a person to check and refuses to overwrite one that exists. [examples/cuts.example.json](examples/cuts.example.json) is the demo's proposal after a person edited it (the jam gets its name, the room noise before the first song is skipped), in the format described in [examples/cuts.schema.md](examples/cuts.schema.md). `export` follows that file exactly, and `sync` estimates the offset and drift between two devices that recorded the same performance, for example a
phone video with poor sound and a recorder with good sound, so the good audio can be lined up under the video. `python3 -m splitter COMMAND --help` describes every command.

The demo's last step draws a cover from the rehearsal's loudness, one bar for every 3.3 seconds: the five blocks of bars are the five songs, the dots between them are the quiet gaps, and the tallest bars, in the second song, are the overloaded passage.

<p><img src="docs/img/cover-example.svg" alt="Waveform cover of the demo rehearsal: five blocks of bars separated by gaps, with the title Rehearsal, the artist The Demo Band and the line Synthetic demo, seed 7" width="360"></p>

**Files it writes.** Each command writes only the files and folders named on its command line (`tag` rewrites the MP3 it is given, and a `covers --png` copy goes next to the SVG), with two per-user exceptions. `gaps`, `match`, `timeline` and `propose` cache features in `~/.cache/rehearsal-splitter` (under `$XDG_CACHE_HOME` when that is set); `--cache DIR` moves the cache and `--no-cache` turns it off. `covers` keeps its rotation in `~/.local/state/rehearsal-splitter/covers-log.json` (under `$XDG_STATE_HOME` when that is set), which records each set's title, artist and date line; `--log FILE` moves it and `--no-log` turns it off. Nothing is sent over the network. (librosa, through numba, may also keep compiled code next to its own installed files.)

## How it works

```mermaid
flowchart LR
    REC["Recording"] --> FEAT["features: mono 22 kHz,<br/>chroma and loudness,<br/>cached by content hash"]
    FEAT --> GAPS["gaps: stretches of music,<br/>candidate cut points"]
    FEAT --> MATCH["match: subsequence DTW<br/>against reference recordings"]
    CHARTS["Chord charts"] --> KEY["keycheck: pitch-class<br/>correlation"]
    REC --> KEY
    GAPS --> PROP["propose: cuts.json"]
    MATCH --> PROP
    KEY --> PROP
    PROP --> PERSON{"A person checks<br/>titles and times"}
    PERSON --> EXPORT["export: repair, fade,<br/>level, write WAV"]
    REC --> SYNC["sync: offset and drift"]
    SECOND["Second recording"] --> SYNC
    REC --> COVER["covers: SVG cover,<br/>waveform from loudness"]
    LOG["Covers log"] <--> COVER
```

The method in plain words:

1. **Features.** The recording is read and resampled piece by piece to mono at 22.05 kHz (with soxr, the resampler librosa uses) and reduced to about five frames per second: a chroma vector (CENS: how much energy each of the 12 pitch classes has, smoothed over two seconds so it follows the harmony, not the timbre or loudness) and the loudness of each frame. The chroma is computed in four-minute blocks with ten seconds of overlap. The result is cached under a hash of the file's bytes, the settings and the library versions.
2. **Gaps.** Loudness is measured relative to the recording's own loud level (its 95th percentile). A gap is a stretch that stays more than 16 dB below that for at least two seconds (both numbers are options); shorter dips are pauses inside a song. If the music never stops, no gap is reported.
3. **Matching.** Each stretch of music is compared with every reference recording by subsequence dynamic time warping over cosine distance: the shorter sequence is fitted inside the longer one, each step moving one or two frames, so tempos may differ by up to 2x. A step that skips a frame counts its distance twice, so the path does not avoid the diagonal when the tempos match. The cost is the mean distance along the best path. A stretch is named only if its best cost is at most 0.12 and beats the runner-up by at least 0.03; otherwise it is `Unknown N` with the candidates listed.
4. **Key check.** A chord chart becomes a 12-number profile of how often each pitch class is a chord tone. The section is read from the recording again, and its average constant-Q chroma, over its louder frames, is correlated with each profile. It needs no recording of the song, so it is an independent second opinion. A stretch shorter than four seconds (a shout, one strum), where the ranking is unreliable, gets no key check, and neither does a silent one.
5. **Export.** Each cut is read at its own sample rate and channel count as 32-bit floats, declipped (a cubic spline through the good samples on either side of each clipped run) and declicked (only where a short jump returns to its previous level) in place, ten seconds at a time, then faded, levelled to a gated RMS target with a peak ceiling, and written as 16-bit WAV through a temporary file and a rename.
6. **Sync.** Both recordings become onset envelopes. Thirty-second windows of the second are found in the first by normalised cross-correlation, first on a log-scale envelope (robust), then refined on a linear-power onset curve with 1 ms resolution. Ambiguous windows are rejected, a robust line is fitted, and windows far from it are reported as outliers.
7. **Covers.** The style is the one given, or the next in the rotation: never the last style in the log, and otherwise the style unused for longest, with the seed breaking ties. The seed (given, or taken from a hash of the words) picks the palette and every shape through Python's `random.Random`, so a cover can be drawn again exactly. For the waveform, the recording is cut into 90 equal slices; each bar's height is the slice's RMS level in decibels, from 40 dB below the loudest slice (a dot) to the loudest (full height). Text is sized from estimated character widths and broken into lines that are as even as possible.

What is automatic and what a person decides:

| Automatic | Decided by a person |
| --- | --- |
| Where the music is and where the gaps are | Where each song really starts and ends (from the proposed times) |
| Which reference each stretch resembles, with costs | The title of each stretch, including every `Unknown N` |
| Key check against the charts | Whether to keep, skip or merge a stretch (false starts, jams) |
| Repair, fades, levelling, file names | Which recordings and charts count as references |
| Offset and drift between two devices, with a confidence word | Whether to trust a sync result marked medium or low |
| Cover style, palette and drawing | The words on the cover, and the style or seed if the rotation's choice is not wanted |

## Design decisions

- **Propose, never cut directly.** Rehearsals are full of false starts, half run-throughs and noodling, and a wrong automatic cut costs more to undo than a person spends checking a list. The trade-off is a few minutes of listening per recording; the cuts file keeps the evidence (costs, runner-up, key check) next to each decision.
- **Chroma and time warping, not audio fingerprints.** A band never plays a song the same way twice, so fingerprinting, which needs the same recording, does not apply; chroma follows the chords whatever the room, the mix or the tempo. The trade-off is that songs with the same chords in the same key look alike, which is why weak or close matches stay `Unknown` and the key check exists.
- **Blocks with overlap, not whole-file arrays.** Reading, chroma and repair work on pieces (about 20-second reads, four-minute chroma blocks with ten seconds of overlap, ten-second repair blocks with half a second on each side), so a one-hour 48 kHz stereo set is analysed in about 1 GB. The repair padding is wider than anything a repair decision looks at, so the result is identical to one pass at any block length (a test checks this); the chroma seams are close to one pass but not identical. The trade-off is more code, and a whole-file `repair` that has to scale rebuilt peaks reads the file twice.
- **Two-stage sync.** On a log scale a noisier second device hides the start of every attack under its noise floor and shifts the onsets later; on a linear scale a steady noise floor only adds a constant, which correlation ignores, but loud hits dominate. So the log envelope finds each window and the linear curve places it. The trade-off is a second, short correlation per window.
- **Conservative repair.** Declip rebuilds only runs of 2 samples up to 9 ms; declick only touches a jump that returns to its earlier level, judged against the rougher of the 5 ms before and after, so the first sample of a snare or cymbal hit is compared with the noise that follows it. The trade-off is that some damage is left in place, and clipped noise (drums) cannot be rebuilt at all, which is why the demo's mixed passage only gains 2.4 dB.
- **Plain Python where it can be.** The cuts file, chart parser, ID3 writer, cover generator and command line import no third-party packages, so `validate`, `tag` and `covers` work, and 105 of the tests run, without numpy installed; the waveform reads PCM WAV files with Python's `wave` module. Every cuts-file error names the file and, where there is one, the cut and the field. Covers are SVG files that name only generic fonts, so nothing is downloaded or bundled, and a PNG is made only by a rasterizer that is already installed. The trade-off is lazy imports inside the functions that process audio, and cover text sized from estimated character widths rather than measured fonts.

## How I know it works

`python3 -m unittest discover -s tests -v` runs 194 tests in about 20 seconds. All audio is synthesised inside the tests with fixed seeds; nothing touches the network. With the audio packages installed, 193 run and 1 is skipped (it checks the message shown when those packages are really missing; another test simulates that case). Without them, the 105 pure-Python tests run and the other 89 are skipped with the reason.

| Area | Tests | What they check |
| --- | --- | --- |
| repair | 18 | A clipped tone with harmonics gains more than 10 dB of signal-to-error ratio at 22.05, 44.1 and 48 kHz and at 110 to 440 Hz; a clean signal changes by less than 1e-6; 20 single-sample spikes are all removed at 8 to 96 kHz; sharp drum-like onsets are not touched; stereo works per channel; inputs are never modified; the result is identical at every block length and when repaired in place; the streamed `repair` command matches the in-memory repair, leaves a clean loud file unscaled and scales rebuilt peaks, or a floating-point file above full scale, to -1 dBFS |
| gaps | 7 | Planted gaps found within 1 s; continuous playing gives no cut; a 1 s pause stays inside the song; proposed cuts never overlap |
| match | 8 | A song is located inside a longer take within 2 s at 0.9, 1.0 and 1.1 times its tempo; the right reference ranks first; a single take gives finite scores; an unrelated progression stays `Unknown` |
| keycheck | 12 | G major and D minor are told apart; an unknown chord quality, a bad tempo or a repeated song gives an error naming the line; a section under 4 s or a silent one gets a message, and `propose` notes it and carries on; a short signal raises no library warning |
| sync | 8 | A known offset is recovered within 5 ms and a drift of +/-50 ppm within 10 ppm; 30 s of unrelated sound is rejected as weak without spoiling the fit; an outlier window is detected; unrelated recordings raise an error |
| id3 | 20 | Round trip through an independent minimal ID3 reader written in the test; retagging leaves the audio bytes identical, keeps the fields it is not given, keeps file permissions and leaves no temporary files; version 2.3 and 2.4 tags (UTF-8, UTF-16, unsynchronised) are read, and frames that cannot be carried over are named; WAV and FLAC files are refused, and a cover file that is not an image is named |
| export and cuts | 32 | Expected files and durations from a stereo 44.1 kHz source, including a 1.2 s cut; fades on clips of 1 to 1000 samples; the peak ceiling; an exact 16-bit round trip; each validation rule and its message, including times too large for a float, numbers with thousands of digits and JSON nested too deeply; file names cut to at most 120 characters and 200 bytes for long titles in any script; unreadable, empty or overwritten sources and bad output folders |
| covers | 40 | Valid XML for titles, artists and dates with `&`, `<`, `>`, quotes, comment and CDATA markers, control characters and lone surrogates; only generic font families and no outside references; the same seed gives the same SVG, also in a new process with another hash seed, and the tiles style matches a digest recorded on Python 3.9 and 3.13; in 400 random covers no style chosen by the rotation follows the same style, any five in a row use all five styles, and a set keeps one log entry; quiet, loud and silent thirds of a WAV file give the expected bar heights; 8, 16, 24 and 32-bit, mono and stereo WAV give the same loudness; truncated, tiny, empty and unreadable files; no socket is opened; PNG through stand-ins for cairosvg and rsvg-convert, including a failure and a timeout, and the message when neither is installed |
| features, cli, demo, tools | 49 | Content-hashed cache that also changes with the library version, a damaged cache entry replaced by a fresh computation, a 100-sample file read without a library warning, block-wise chroma against one pass, the piecewise loader and loudness against librosa, time, range and number parsing, error messages instead of tracebacks (including a folder, an input file, a reference recording or an unwritable folder given as the output, and a truncated or damaged FLAC given to `export` and `repair`), a dropped track total named by `tag`, a 1.5 s stray sound between two songs, the threshold options, eight commands run on the demo files, the demo end to end (including the gaps on its waveform cover) and its refusal to write into a folder that holds files, the demo images in docs/images up to date with the demo's numbers, the memory tool and its message when the audio packages are missing, and the read-only token of the CI workflow |

Results on the synthetic set, reproduced by `python3 -m splitter demo --out demo-output` (full output in [docs/walkthrough.md](docs/walkthrough.md#the-demo)):

| Measure | Result |
| --- | --- |
| Songs found as stretches of music | 5 of 5, every boundary within 0.43 s |
| Songs with a reference named correctly | 4 of 4 |
| Song without a reference left as `Unknown` | 1 of 1 |
| Key check ranks the song's own chart first | 4 of 4 |
| Sync offset error | +0.41 ms |
| Sync drift error (true drift +50 ppm) | -2.67 ppm |
| Overloaded passage, signal-to-error ratio | 15.5 dB before repair, 17.9 dB after |
| Waveform cover, mean bar height from 0 to 1 | 0.00 over the 2 bars inside gaps, 0.63 over the 78 inside songs |

Peak memory on a long recording, from `python3 tools/measure_memory.py --minutes 60 --cut-minutes 20`, which writes a synthetic one-hour 48 kHz stereo 24-bit file into a temporary folder and runs each command in its own process (measured on a laptop with Python 3.9; times depend on the machine):

```text
recording: 60 min, 48000 Hz, 2 channel(s), 24-bit, 1037 MB on disk, 172800000 frames
command                       peak memory      time
gaps                              1009 MB     4.2 s
propose                           1012 MB     3.9 s
repair (whole file)                209 MB    58.0 s
export (one 20 min cut)            659 MB    11.5 s
```

Tested with Python 3.9 (numpy 2.0.2, scipy 1.13.1, librosa 0.11.0, soundfile 0.13.1, soxr 1.1.0) and, for the pure-Python tests, Python 3.13. The workflow runs the suite on Python 3.10 and 3.13 on Ubuntu.

## Limits

- **The synthetic set is easy.** Each reference is played by the same simple synthesiser as the rehearsal, so matching costs are far lower than in a real room, and the numbers above are a check of correctness, not a measure of accuracy on real recordings.
- **Songs in the same key.** Chroma matching and the key check both lean on the notes. Two songs with similar chords in the same key are hard to separate: in the demo the key check scores Song D +0.94 and Song A +0.83 on the Song D section.
- **Tempo changes and segues.** Time warping absorbs tempo differences up to 2x and drift within a song, but two songs played without a gap form one stretch of music. The 20-second `timeline` view can show where one turns into the other, but it is only a hint: on the demo it gives the last window, mostly Song D, to Song C (+1.6 against +1.5; `python3 -m splitter timeline demo-output/rehearsal.wav --refs demo-output/refs`).
- **Noisy rooms.** Gaps use a fixed threshold, by default 16 dB below the recording's loud level. Talking, tuning or a drum warm-up between songs can fill a gap, and a song much quieter than the rest can be missed. The gap thresholds (`--quiet-db`, `--min-gap`) are options of `gaps`, `match` and `propose`, and so are the naming thresholds of `match` and `propose` (`--max-cost`, `--min-margin`), whose defaults were set on the synthetic demo.
- **Sync** needs onsets both devices heard. Repetitive music gives ambiguous windows (5 of 9 in the demo), and the clock model is a straight line, so drift that changes during a recording is not followed. `sync` reports the clock relation only: resampling the second recording, or putting it under a video, is left to other tools such as ffmpeg.
- **Repair** cannot rebuild noise-like material such as cymbals, and leaves runs longer than 9 ms alone. Levelling is gated RMS, not a LUFS meter.
- **Formats.** Analysis and export read whatever libsndfile reads (WAV, FLAC, Ogg, AIFF and, with recent versions, MP3); anything else must be converted first. Output is 16-bit WAV, so a 24-bit recording is rounded to 16 bits; MP3 encoding is not included, though `tag` works on MP3 files made elsewhere. `tag` carries over title, artist, album, track, year, genre and the front cover; other frames, such as comments or lyrics, are dropped and named in its output.
- **Covers.** Text is sized from estimated character widths, close to a wide bold sans-serif, so it can come out smaller than needed, and its look depends on the viewer's sans-serif, serif and monospace fonts. The waveform shows loudness only, one bar per 1/90 of the recording, so a gap is a dot only where it covers a whole bar (3.3 s in the demo); a shorter gap is a dip. Without soundfile it reads only PCM WAV files. PNG export needs cairosvg or rsvg-convert; the tests use stand-ins for both.
- **Memory.** The analysis commands hold the whole recording as mono 22.05 kHz floats (about 320 MB an hour) and peak at about 1 GB for an hour of audio. `export` holds one cut at a time at its own rate as 32-bit floats (the audio alone is 460 MB for 20 minutes of 48 kHz stereo, and the measured peak above is 659 MB); `repair` streams and stays near 200 MB.

## Where to look first

- [splitter/match.py](splitter/match.py): subsequence DTW with step weights that keep the diagonal, the `Unknown` rule and the timeline.
- [splitter/sync.py](splitter/sync.py): two-stage offset and drift estimate with weak-window and outlier rejection.
- [splitter/repair.py](splitter/repair.py): declip and declick at any sample rate, on mono or multi-channel audio, in blocks that give the same result as one pass.
- [splitter/export.py](splitter/export.py): cuts-file validation with precise messages, short-clip fades, levelling and atomic WAV writes.
- [splitter/demo.py](splitter/demo.py): the synthetic rehearsal with ground truth and the end-to-end run.
- [tests/test_id3.py](tests/test_id3.py): the ID3 writer checked against an independent reader.

## Credits

Designed by me, built with Claude Code. The repository contains only synthetic example data.

More projects: [github.com/peter-weiss-ai](https://github.com/peter-weiss-ai).

## License

MIT, see [LICENSE](LICENSE). The dependencies are installed from PyPI under their own licences; none are bundled here.
