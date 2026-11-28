# Walkthrough

Every command here was run from the root of a fresh copy of the repository, after the install steps in the [README](../README.md#quick-start), and every output is copied from that run.

## The demo

```bash
python3 -m splitter demo --out demo-output
```

The demo synthesises a five-minute "rehearsal" with known answers (four songs that have a reference recording, one jam that does not, quiet gaps, an overloaded passage, and a second copy recorded by another device that starts late and whose clock runs slow), runs every step on it, and prints what it found next to the truth. It writes only into a new or empty folder; `--force` lets it replace its own files in a folder it used before. This is its complete output:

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

3. Sync of second-recording.wav (sync.estimate)
   offset   2750.4 ms   true   2750.0 ms   error +0.41 ms
   drift     +47.3 ppm  true    +50.0 ppm  error -2.67 ppm
   4 of 9 windows used, scatter 0.26 ms rms, confidence high
   (the other windows were ambiguous: these songs repeat the same bars)

4. Repair of the overloaded passage 1:26-1:34 (repair.repair)
   784 clipped runs rebuilt, 0 clicks removed
   signal-to-error ratio against the clean signal: 15.5 dB before, 17.9 dB after

5. Export of the proposed cuts.json (export.export)
   01 Song A.wav      59.4 s  gain  +2.1 dB
   02 Song B.wav      71.8 s  gain  -7.0 dB  repaired 784 clipped runs
   03 Song C.wav      54.2 s  gain  +3.1 dB
   04 Unknown 1.wav   29.9 s  gain  +0.8 dB
   05 Song D.wav      62.9 s  gain  +1.5 dB

6. Cover from the loudness of rehearsal.wav (covers.make_cover)
   cover.svg: waveform style, 90 bars, palette rose
   bar height (0 to 1): mean 0.00 over the 2 bars inside gaps, 0.63 over the 78 inside songs

Summary: 5 of 5 songs found as stretches of music, boundaries within 0.43 s; 4 of 4 known songs named correctly; 1 of 1 song without a reference left as Unknown.
```

## The same steps one at a time

This is how the tools are used on a real recording. `propose` writes a cuts file and refuses to overwrite one that already exists, since a person may have edited it:

```text
$ python3 -m splitter propose demo-output/rehearsal.wav --refs demo-output/refs --charts demo-output/songs.tsv --out demo-output/proposed.json
   0:02-1:01   Song A           best Song A (cost 0.015), next Song D (0.201); key check Song A +0.95
   1:06-2:18   Song B           best Song B (cost 0.015), next Song D (0.342); key check Song B +0.95
   2:20-3:15   Song C           best Song C (cost 0.016), next Song D (0.349); key check Song C +0.97
   3:21-3:51   Unknown 1        best Song B (cost 0.505), next Song A (0.528); key check Song B -0.21
   3:54-4:57   Song D           best Song D (cost 0.017), next Song A (0.191); key check Song D +0.94
wrote demo-output/proposed.json: 5 proposed cuts. Check and edit it, then run:
  python3 -m splitter export demo-output/proposed.json --out DIR
```

A person then listens, fixes titles and times, and marks anything not worth keeping with `"skip": true`. [examples/cuts.example.json](../examples/cuts.example.json) is that edited version (the jam gets its name, the room noise before the first song is skipped); the format is described in [examples/cuts.schema.md](../examples/cuts.schema.md). `validate` checks the file without reading any audio, and `export` cuts exactly what it says:

```text
$ cp examples/cuts.example.json demo-output/
$ python3 -m splitter validate demo-output/cuts.example.json
demo-output/cuts.example.json: valid, 5 cuts to export, 1 skipped
  01 Song A.wav                        2.47 s - 61.87 s
  02 Song B.wav                       66.19 s - 138.03 s
  03 Song C.wav                      140.86 s - 195.06 s
  04 Jam.wav                         201.42 s - 231.28 s
  05 Song D.wav                      234.67 s - end of recording
$ python3 -m splitter export demo-output/cuts.example.json --out demo-output/final
  01 Song A.wav                       59.4 s  gain  +2.1 dB
  02 Song B.wav                       71.8 s  gain  -7.0 dB  (repaired 784 clipped runs, 0 clicks; gain held back by the peak ceiling)
  03 Song C.wav                       54.2 s  gain  +3.1 dB
  04 Jam.wav                          29.9 s  gain  +0.8 dB
  05 Song D.wav                       64.6 s  gain  +1.5 dB
```

`sync` estimates how the second device's clock relates to the first. It reports the relation only; resampling the second recording, or putting it under a video, is left to other tools:

```text
$ python3 -m splitter sync demo-output/rehearsal.wav demo-output/second-recording.wav
rehearsal.wav time = 2.7504 s + 1.00004733 x second-recording.wav time
offset 2750.4 ms, drift +47.3 ppm (+2.84 ms per minute)
windows used 4 of 9, scatter 0.26 ms rms, worst 0.41 ms, confidence high
  window around 0:15: weak (score 0.82, margin 0.03)
  window around 0:45: weak (score 0.80, margin 0.06)
  window around 1:45: weak (score 0.82, margin 0.05)
  window around 2:45: weak (score 0.82, margin 0.02)
  window around 4:15: weak (score 0.81, margin 0.03)
```

Other commands: `gaps`, `match`, `timeline`, `keycheck`, `repair` and `tag`. `python3 -m splitter COMMAND --help` describes each one. `gaps`, `match` and `propose` take the gap thresholds `--quiet-db` and `--min-gap`; `match` and `propose` also take the naming thresholds `--max-cost` and `--min-margin`. Features are cached in `~/.cache/rehearsal-splitter` (or `$XDG_CACHE_HOME/rehearsal-splitter` when that variable is set); `--no-cache` turns the cache off.

## Covers

The demo's last step draws a cover from the rehearsal's loudness, one bar for every 3.3 seconds. The five blocks of bars are the five songs, the dots between them are the quiet gaps, and the tallest bars, in the second song, are the overloaded passage. [img/cover-example.svg](img/cover-example.svg) is that file.

`covers` ([splitter/covers.py](../splitter/covers.py)) draws one for any set from a title, an artist and a date line. Without `--style` it takes the next style in the rotation: never the style of the previous cover in its log, and otherwise the style unused for longest. A set already in the log gets the same cover again. The default log is `~/.local/state/rehearsal-splitter/covers-log.json` (or under `$XDG_STATE_HOME`); `--log` keeps this example inside `demo-output`. The band and the dates are invented:

```text
$ python3 -m splitter covers --title "Set one" --artist "The Demo Band" --date "March 2030" --log demo-output/covers-log.json --out demo-output/covers/set-one.svg
wrote demo-output/covers/set-one.svg: tiles style, seed 117216, palette harbor (next in the rotation)
log: demo-output/covers-log.json (1 cover)
$ python3 -m splitter covers --title "Set two" --artist "The Demo Band" --date "June 2030" --log demo-output/covers-log.json --out demo-output/covers/set-two.svg
wrote demo-output/covers/set-two.svg: type style, seed 662315, palette sky (next in the rotation)
log: demo-output/covers-log.json (2 covers)
$ python3 -m splitter covers --title "Set three" --artist "The Demo Band" --date "September 2030" --log demo-output/covers-log.json --out demo-output/covers/set-three.svg
wrote demo-output/covers/set-three.svg: bands style, seed 674606, palette slate (next in the rotation)
log: demo-output/covers-log.json (3 covers)
$ python3 -m splitter covers --title "Set four" --artist "The Demo Band" --date "December 2030" --log demo-output/covers-log.json --out demo-output/covers/set-four.svg
wrote demo-output/covers/set-four.svg: rings style, seed 499476, palette slate (next in the rotation)
log: demo-output/covers-log.json (4 covers)
$ python3 -m splitter covers --title "Set one" --artist "The Demo Band" --date "March 2030" --log demo-output/covers-log.json --out demo-output/covers/set-one.svg --png
wrote demo-output/covers/set-one.svg: tiles style, seed 117216, palette harbor (the logged cover of this set)
log: demo-output/covers-log.json (4 covers)
PNG skipped: no SVG rasterizer found. Install the cairosvg package or rsvg-convert (part of librsvg) and run this again, or export the SVG as PNG from a browser or vector editor.
```

<p>
<img src="img/cover-set-one.svg" alt="Tiles cover: Set one" width="180">
<img src="img/cover-set-two.svg" alt="Type cover: Set two" width="180">
<img src="img/cover-set-three.svg" alt="Bands cover: Set three" width="180">
<img src="img/cover-set-four.svg" alt="Rings cover: Set four" width="180">
</p>

These four files are in [img](img). With `--audio`, the waveform style joins the rotation. `--style` and `--seed` choose by hand, and the same words, style, seed and recording always give the same file:

```text
$ python3 -m splitter covers --audio demo-output/rehearsal.wav --style waveform --seed 7 --date "Synthetic demo, seed 7" --no-log --out demo-output/cover-again.svg
wrote demo-output/cover-again.svg: waveform style from the loudness of rehearsal.wav (90 bars), seed 7, palette rose (chosen by hand)
$ cmp demo-output/cover.svg demo-output/cover-again.svg && echo identical
identical
```

The SVG is the output. `--png` adds a PNG copy when the cairosvg package can be imported or `rsvg-convert` (part of librsvg) is on the PATH; otherwise it says so, as above, and any browser or vector editor can export the SVG as a PNG. `tag --cover` puts a PNG or JPEG cover into an MP3.
