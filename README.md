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
- Proposes a name for each stretch by aligning its chroma (energy in each of the 12 pitch classes over time) with reference recordings of known songs, allowing the tempo to differ by up to a factor of two. A weak or close match is labeled `Unknown 1`, `Unknown 2`, ... instead of a guess.
- Cross-checks each name with a key check that needs no reference recording: it correlates how much of each of the 12 pitch classes the section holds with a profile built from each song's simple chord chart.
- Writes the proposal as a cuts file (JSON) for a person to check and edit. `export` then cuts exactly what the file says: it rebuilds clipped peaks, removes clicks, fades, levels, and writes one 16-bit WAV file per song, plus, if asked, one file of every song back to back for listening straight through.
- Lines up two recordings of the same performance made by different devices: it estimates the offset (where the second starts on the first one's clock) and the clock drift (how far one device's clock gains on the other's), with a report of how many 30-second windows agreed.
- Makes a room recording sound more like a better one of the same music: `tone` measures both in third-octave bands and proposes an EQ curve that closes part of the difference, for a person to check; `eq` applies a curve without shifting the audio in time, so the result still fits the video it came from, then restores the level and holds the peaks under a ceiling.
- Finishes a set for a music library: tags MP3 files with a small pure-Python ID3 writer that leaves the audio bytes untouched, and draws a square SVG cover in one of five generative styles, one of them a waveform of the recording's own loudness.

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

The demo synthesizes a five-minute "rehearsal" with known answers (four songs with a reference recording, one jam without, quiet gaps, an overloaded passage, and a second copy from another device that starts late and whose clock runs slow), runs every step on it, and prints what it found next to the truth. The first two steps of its output:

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

`propose` writes a cuts file for a person to check and never overwrites one. [examples/cuts.example.json](examples/cuts.example.json) is the demo's proposal after a person edited it (the jam gets its name, the room noise before the first song is skipped), in the format described in [examples/cuts.schema.md](examples/cuts.schema.md). `export` follows that file exactly. `sync` estimates the offset and drift between two devices that recorded the same performance, for example a phone video with poor sound and a recorder with good sound, so the good audio can be lined up under the video. `python3 -m splitter COMMAND --help` describes every command.

The demo's last step draws a cover from the rehearsal's loudness, one bar for every 3.3 seconds: the five blocks of bars are the five songs, the dots between them are the quiet gaps, and the tallest bars, in the second song, are the overloaded passage.

<p><img src="docs/img/cover-example.svg" alt="Waveform cover of the demo rehearsal: five blocks of bars separated by gaps, with the title Rehearsal, the artist The Demo Band and the line Synthetic demo, seed 7" width="360"></p>

**Files it writes.** Each command writes only the files and folders named on its command line, plus a feature cache in `~/.cache/rehearsal-splitter` (`--cache DIR` moves it, `--no-cache` turns it off) and the cover rotation log in `~/.local/state/rehearsal-splitter/covers-log.json` (`--log FILE` and `--no-log`). Nothing is sent over the network.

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
    REC --> TONE["tone: band levels,<br/>proposed EQ curve"]
    SECOND --> TONE
    TONE --> EAR{"A person checks<br/>the curve by ear"}
    EAR --> EQ["eq: linear-phase EQ,<br/>level, limiter"]
    REC --> COVER["covers: SVG cover,<br/>waveform from loudness"]
    LOG["Covers log"] <--> COVER
```

The method in plain words:

1. **Features.** The recording is resampled piece by piece to mono at 22.05 kHz and reduced to about five frames per second: a chroma vector (CENS: how much energy each of the 12 pitch classes has, smoothed over two seconds so it follows the harmony, not the timbre or loudness) and the loudness of each frame. The result is cached under a hash of the file's bytes, the settings and the library versions.
2. **Gaps.** Loudness is measured relative to the recording's own loud level (its 95th percentile). A gap is a stretch that stays more than 16 dB below that for at least two seconds (both numbers are options); shorter dips are pauses inside a song. If the music never stops, no gap is reported.
3. **Matching.** Each stretch of music is compared with every reference recording by subsequence dynamic time warping over cosine distance: the shorter sequence is fitted inside the longer one, each step moving one or two frames, so tempos may differ by up to 2x. The cost is the mean distance along the best path. A stretch is named only if its best cost is at most 0.12 and beats the runner-up by at least 0.03; otherwise it is `Unknown N` with the candidates listed.
4. **Key check.** A chord chart becomes a 12-number profile of how often each pitch class is a chord tone, and the section's average chroma over its louder frames is correlated with each profile. It needs no recording of the song, so it is an independent second opinion. Sections under four seconds, or silent ones, get no key check.
5. **Export.** Each cut is read at its own sample rate and channel count, declipped (a cubic spline through the good samples on either side of each clipped run) and declicked ten seconds at a time, then faded, leveled to a gated RMS target with a peak ceiling, and written as 16-bit WAV through a temporary file and a rename.
6. **Sync.** Both recordings become onset envelopes. Thirty-second windows of the second are found in the first by normalized cross-correlation, first on a log-scale envelope (robust), then refined on a linear-power onset curve with 1 ms resolution. Ambiguous windows are rejected, a robust line is fitted, and windows far from it are reported as outliers.
7. **Covers.** The style is the one given, or the next in the rotation: never the last style used, otherwise the one unused for longest. A seed picks the palette and every shape, so a cover can be drawn again exactly. For the waveform, the recording is cut into 90 equal slices, and each bar's height is the slice's level in decibels, from 40 dB below the loudest slice (a dot) to the loudest (full height).
8. **Tone.** A recording's power spectrum is averaged over half-overlapping segments of 16,384 samples and summed into third-octave bands from 31 Hz to 16 kHz, each relative to the level around 1 kHz, so loudness drops out. The proposed curve takes away 0.65 of the difference between two recordings, smoothed over neighboring bands, with at most 9 dB of cut and 4.5 dB of boost, no cut from 1 to 4 kHz (the range that carries voices) and half as much from 10 kHz up (mostly hiss in a room recording). `eq` turns a curve into a symmetric FIR filter 0.17 seconds long, which delays every frequency equally, and removes that delay. A limiter then looks 20 ms ahead and turns down only the moments that would pass the ceiling.

What is automatic and what a person decides:

| Automatic | Decided by a person |
| --- | --- |
| Where the music is and where the gaps are | Where each song really starts and ends (from the proposed times) |
| Which reference each stretch resembles, with costs | The title of each stretch, including every `Unknown N` |
| Key check against the charts | Whether to keep, skip or merge a stretch (false starts, jams) |
| Repair, fades, leveling, file names | Which recordings and charts count as references |
| Offset and drift between two devices, with a confidence word | Whether to trust a sync result marked medium or low |
| Band levels of two recordings and a cautious EQ curve between them | Whether the curve sounds right, and any change to it before it is applied |
| Cover style, palette and drawing | The words on the cover, and the style or seed if the rotation's choice is not wanted |

## Design decisions

- **Propose, never cut directly.** Rehearsals are full of false starts, half run-throughs and noodling, and a wrong automatic cut costs more to undo than a person spends checking a list. The trade-off is a few minutes of listening per recording; the cuts file keeps the evidence (costs, runner-up, key check) next to each decision.
- **Chroma and time warping, not audio fingerprints.** A band never plays a song the same way twice, so fingerprinting, which needs the same recording, does not apply; chroma follows the chords whatever the room, the mix or the tempo. The trade-off is that songs with the same chords in the same key look alike, which is why weak or close matches stay `Unknown` and the key check exists.
- **Blocks with overlap, not whole-file arrays.** Reading, chroma and repair work on pieces, so a one-hour 48 kHz stereo set is analyzed in about 1 GB. The repair padding is wider than anything a repair decision looks at, so the result is identical to one pass at any block length (a test checks this); the chroma seams are close to one pass but not identical. The trade-off is more code.
- **Two-stage sync.** On a log scale a noisier second device hides the start of every attack under its noise floor and shifts the onsets later; on a linear scale a steady noise floor only adds a constant, which correlation ignores, but loud hits dominate. So the log envelope finds each window and the linear curve places it. The trade-off is a second, short correlation per window.
- **Conservative repair.** Declip rebuilds only runs of 2 samples up to 9 ms; declick only touches a jump that returns to its earlier level, judged against the rougher of the 5 ms before and after, so the start of a snare or cymbal hit is left alone. The trade-off is that some damage stays, and clipped noise (drums) cannot be rebuilt at all, which is why the demo's mixed passage only gains 2.4 dB.
- **An EQ that cannot move the audio.** A room recording usually belongs to a video, so its sound must stay where it is. An ordinary EQ delays some frequencies more than others; a symmetric filter delays all of them by the same known amount, which is taken off again, and a test checks that a click stays on its sample. The trade-off is a faint, equal ripple before and after sharp sounds, and a slower filter. The proposed curve stops well short of a full match on purpose: the two microphones heard different things, and forcing one onto the other sounds worse than leaving some of the room in.
- **Plain Python where it can be.** The cuts file, chart parser, ID3 writer, cover generator and command line import no third-party packages, so `validate`, `tag` and `covers` work, and 115 of the tests run, without numpy installed. Covers are SVG files that name only generic fonts, so nothing is downloaded or bundled. The trade-off is lazy imports inside the functions that process audio, and cover text sized from estimated character widths rather than measured fonts.

## How I know it works

`python3 -m unittest discover -s tests -v` runs 221 tests in about 20 seconds. All audio is synthesized inside the tests with fixed seeds, and nothing touches the network. With the audio packages installed, 220 run and 1 is skipped (it checks the message shown when they are missing); without them, the 115 pure-Python tests run and the other 106 are skipped with the reason.

| Area | Tests | What they check |
| --- | --- | --- |
| repair | 18 | A clipped tone gains more than 10 dB of signal-to-error ratio at 22.05, 44.1 and 48 kHz; a clean signal changes by less than 1e-6; 20 single-sample spikes are all removed at 8 to 96 kHz; sharp drum-like onsets are not touched; the result is identical at every block length; the streamed `repair` command matches the in-memory repair |
| gaps | 7 | Planted gaps found within 1 s; continuous playing gives no cut; a 1 s pause stays inside the song; proposed cuts never overlap |
| match | 8 | A song is located inside a longer take within 2 s at 0.9, 1.0 and 1.1 times its tempo; the right reference ranks first; a single take gives finite scores; an unrelated progression stays `Unknown` |
| keycheck | 12 | G major and D minor are told apart; chart errors name the line; a section under 4 s or a silent one gets a message, and `propose` carries on |
| sync | 8 | A known offset is recovered within 5 ms and a drift of +/-50 ppm within 10 ppm; 30 s of unrelated sound is rejected as weak without spoiling the fit; an outlier window is detected; unrelated recordings raise an error |
| tone | 24 | White noise measures 1 dB more per band, as it should; level and channel count do not change a measurement; a copy colored by a known filter (up to 9 dB) comes back within 1 dB of the original in every band from 50 Hz to 8 kHz; a click stays on its sample and the output has the input's length; the result is identical at every block length; peaks stay under the ceiling while quiet parts keep their level; each rule of the curve file and its message |
| id3 | 20 | Round trip through an independent minimal ID3 reader written in the test; retagging leaves the audio bytes identical and keeps the fields it is not given; version 2.3 and 2.4 tags are read, and frames that cannot be carried over are named; WAV and FLAC files are refused |
| export and cuts | 35 | Expected files and durations from a stereo 44.1 kHz source; the joined file's samples, gaps and song starts; fades on clips of 1 to 1000 samples; the peak ceiling; an exact 16-bit round trip; each validation rule and its message, including hostile numbers and deeply nested JSON; safe file names for long titles in any script; unreadable or overwritten sources and bad output folders |
| covers | 40 | Valid XML for titles with markup characters, control characters and lone surrogates; only generic fonts and no outside references; the same seed gives the same SVG, also in a new process; in 400 random covers the rotation never repeats a style and any five in a row use all five; quiet, loud and silent thirds of a WAV file give the expected bar heights; no socket is opened; PNG through stand-ins for both rasterizers |
| features, cli, demo, tools | 49 | A content-hashed cache that also changes with the library version and replaces a damaged entry; block-wise chroma and the piecewise loader against one pass; time, range and number parsing; error messages instead of tracebacks; eight commands run on the demo files; the demo end to end; the demo images up to date with the demo's numbers; the memory tool; the read-only token of the CI workflow |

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

Peak memory on a long recording, from `python3 tools/measure_memory.py --minutes 60 --cut-minutes 20`, which writes a synthetic one-hour 48 kHz stereo 24-bit file and runs each command in its own process (on a laptop with Python 3.9):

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

- **The synthetic set is easy.** Each reference is played by the same simple synthesizer as the rehearsal, so matching costs are far lower than in a real room, and the numbers above are a check of correctness, not a measure of accuracy on real recordings.
- **Songs in the same key.** Chroma matching and the key check both lean on the notes. Two songs with similar chords in the same key are hard to separate: in the demo the key check scores Song D +0.94 and Song A +0.83 on the Song D section.
- **Tempo changes and segues.** Time warping absorbs tempo differences up to 2x, but two songs played without a gap form one stretch of music. The 20-second `timeline` view can show where one turns into the other, but only as a hint: on the demo it gives the last window, mostly Song D, to Song C (+1.6 against +1.5).
- **Noisy rooms.** Gaps use a fixed threshold, by default 16 dB below the recording's loud level, so talking, tuning or a drum warm-up between songs can fill a gap, and a much quieter song can be missed. The gap and naming thresholds are options, and their defaults were set on the synthetic demo.
- **Sync** needs onsets both devices heard. Repetitive music gives ambiguous windows (5 of 9 in the demo), and the clock model is a straight line, so drift that changes during a recording is not followed. `sync` reports the clock relation only: resampling the second recording, or putting it under a video, is left to other tools such as ffmpeg.
- **Tone** compares long-term averages, so it corrects a room's overall coloring, not echo, distortion, noise or a bad mix. Both parts measured should hold the same music (`--section` and `--like-section`). The cautions built into the proposed curve are starting points, not measured optima; the curve file is there to be edited. `eq` writes 16-bit WAV and reads the file twice when it sets the gain itself.
- **Repair** cannot rebuild noise-like material such as cymbals, and leaves runs longer than 9 ms alone. Leveling is gated RMS, not a LUFS meter.
- **Formats.** Analysis and export read whatever libsndfile reads (WAV, FLAC, Ogg, AIFF and, with recent versions, MP3). Output is 16-bit WAV; MP3 encoding is not included, though `tag` works on MP3 files made elsewhere. `tag` carries over title, artist, album, track, year, genre and the front cover, and names any other frames it drops.
- **Covers.** Text is sized from estimated character widths, so it can come out smaller than needed, and the waveform shows loudness only, so a gap shorter than one bar (3.3 s in the demo) is a dip, not a dot. PNG export needs cairosvg or rsvg-convert.
- **Memory.** The analysis commands peak at about 1 GB for an hour of audio; `export` holds one cut at a time (659 MB measured for a 20-minute 48 kHz stereo cut), and `repair` streams and stays near 200 MB.

## Where to look first

- [splitter/match.py](splitter/match.py): subsequence DTW with step weights that keep the diagonal, the `Unknown` rule and the timeline.
- [splitter/sync.py](splitter/sync.py): two-stage offset and drift estimate with weak-window and outlier rejection.
- [splitter/repair.py](splitter/repair.py): declip and declick at any sample rate, on mono or multi-channel audio, in blocks that give the same result as one pass.
- [splitter/tone.py](splitter/tone.py): third-octave measurement, the cautious curve, and a linear-phase EQ and look-ahead limiter that give the same result at any block length.
- [splitter/export.py](splitter/export.py): cuts-file validation with precise messages, short-clip fades, leveling and atomic WAV writes.
- [splitter/demo.py](splitter/demo.py): the synthetic rehearsal with ground truth and the end-to-end run.
- [tests/test_id3.py](tests/test_id3.py): the ID3 writer checked against an independent reader.

## Credits

Designed by me, built with Claude Code.

More projects: [github.com/peter-weiss-ai](https://github.com/peter-weiss-ai).

## License

MIT, see [LICENSE](LICENSE). The dependencies are installed from PyPI under their own licenses; none are bundled here.
