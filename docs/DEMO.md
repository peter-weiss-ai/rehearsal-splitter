# Demo

How one long recording becomes named tracks: the songs the tool finds, the cuts a person confirms, and a second device's recording lined up with the first. It all comes from the built-in demo, a synthetic five-minute recording with known answers, so no real recordings are involved. [walkthrough.md](walkthrough.md) is the full version, with the complete output of every command.

## 1. One recording in, named songs out

![The demo's five-minute recording as a loudness strip, the songs it found lined up with the true ones, and the five tracks it becomes: Song A, Song B, Song C, Unknown 1 and Song D, each with its length and a generated cover](images/split.svg)

`propose` finds the stretches of music from loudness alone and names each one by comparing it with reference recordings of known songs. The jam has no reference recording, so it stays `Unknown 1` instead of getting a guessed name.

## 2. A person confirms the cuts

A person checks and edits the proposed cuts file, and `export` then cuts exactly what it says. In this excerpt of [examples/cuts.example.json](../examples/cuts.example.json), the jam has been named and the room noise before the first song is skipped:

```json
{
  "source": "rehearsal.wav",
  "cuts": [
    {"title": "Room noise before the first song", "start": 0.0, "end": 2.47, "skip": true, "note": "nothing to keep"},
    {"title": "Song A", "start": 2.47, "end": 61.87},
    {"title": "Jam", "start": 201.42, "end": 231.28, "note": "no reference recording; named by ear"},
    {"title": "Song D", "start": 234.67, "end": null}
  ]
}
```

## 3. Line up a second recording

![Left: the first eight seconds of both recordings, with the same moment marked on each and the measured offset between them. Right: how far the second device's clock falls behind over the recording, the measured line next to the true one](images/sync.svg)

Why line up two recordings: a phone video of a rehearsal usually has poor sound, while a recorder on the same
performance has good sound, so you want the recorder's audio under the phone's video. Two devices never start
recording at the same moment, and their clocks run at slightly different speeds. `sync` measures where the second device's recording starts on the first one's clock, and how far its clock falls behind over the recording. Those two numbers are what a video editor or ffmpeg needs to swap in the good audio and keep it in sync to the
end; `sync` reports them and leaves the audio and video files unchanged.

## Run it yourself

Needs Python 3.9 to 3.13. The demo prints what it found next to the truth, and [make_demo_images.py](make_demo_images.py) draws the images above from those numbers.

```bash
git clone https://github.com/peter-weiss-ai/rehearsal-splitter.git
cd rehearsal-splitter
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m splitter demo --out demo-output
```
