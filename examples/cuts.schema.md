# Cuts file format

A cuts file says which parts of one recording become songs. `python3 -m splitter propose`
writes a first version; a person checks and edits it; `python3 -m splitter export` cuts
exactly what it says. `python3 -m splitter validate FILE` checks a file without reading
any audio.

The file is a JSON object, UTF-8. Unknown keys and repeated keys are errors, so a typo
such as `"strat"` is caught instead of silently ignored.

## Top level

| Key | Type | Required | Default | Meaning |
| --- | --- | --- | --- | --- |
| `source` | string | yes | | The recording. A relative path is taken from the folder of the cuts file; `~` is expanded. |
| `cuts` | list of cut objects | yes | | The songs, in playing order. At least one must not be skipped. |
| `note` | string | no | | Free text for the people reviewing the file. |
| `fade_in` | number, 0 to 30 | no | 0.3 | Seconds of linear fade-in at the start of each song. |
| `fade_out` | number, 0 to 30 | no | 1.5 | Seconds of linear fade-out at the end of each song. |
| `target_rms_db` | number, -60 to 0 | no | -20 | Loudness each song is leveled to: gated RMS in dBFS (0.4 s blocks, ignoring blocks below -70 dBFS and blocks 20 dB below the average). |
| `peak_db` | number, -30 to 0 | no | -1 | Highest peak allowed after leveling, in dBFS. When the target would push a peak past this, the gain is held back. |
| `max_gain_db` | number, 0 to 40 | no | 12 | Most gain leveling may add, so a near-silent cut is not blown up into noise. |
| `repair` | true or false | no | true | Rebuild clipped peaks and remove clicks before leveling. |
| `joined` | true or false | no | false | Also write `00 All songs.wav`: every exported song in playing order, exactly as in its own file, 2 s of silence apart, so the rehearsal can be heard straight through without the talk between songs. `export` prints where each song starts in it. Not written with `--only`, and it appears only when the whole export succeeds. |

## Cut objects

| Key | Type | Required | Meaning |
| --- | --- | --- | --- |
| `title` | string, 1 to 200 characters | yes | Song title. Runs of spaces are collapsed. The file name is `NN Title.wav`, with characters that are not allowed in file names replaced by `_` and the title part cut to 120 characters and 200 bytes of UTF-8. |
| `start` | number, 0 to 604800 | yes | Start in seconds on the source recording. The upper limit (one week) catches typos. |
| `end` | number up to 604800, or `null` | no | End in seconds, after `start`. `null` (or omitting the key) means the end of the recording, and is only allowed on the last exported cut. An end past the end of the recording is cut back to it, and export says so. |
| `skip` | true or false | no | `true` keeps the cut in the file for the record but does not export it. Skipped cuts get no track number and are not checked for overlap. |
| `note` | string | no | Free text: what the matcher proposed, what a person decided. |

## Rules checked

* Exported cuts are in playing order and do not overlap: each starts at or after the end
  of the one before.
* Track numbers count only exported cuts: 1, 2, 3, ...
* Numbers must be finite. JSON `NaN` and `Infinity` are rejected, and so are `true` and
  `false` where a number is expected.
* At export time, every cut must start before the recording ends.

## Example

See [cuts.example.json](cuts.example.json): the demo rehearsal's proposed cuts after a
person renamed `Unknown 1` to `Jam` and marked the room noise before the first song as
skipped.

```json
{
  "source": "rehearsal.wav",
  "cuts": [
    {"title": "Room noise before the first song", "start": 0.0, "end": 2.47, "skip": true},
    {"title": "Song A", "start": 2.47, "end": 61.87},
    {"title": "Song D", "start": 234.67, "end": null}
  ]
}
```
