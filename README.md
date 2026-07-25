# Gesture Synth

A two-handed gestural synthesizer: your **right hand's finger pattern** selects
a chord, your **left hand's height** selects the octave, and sound only plays
when both hands are visible to the webcam.

Built with OpenCV + MediaPipe (Tasks API) for hand tracking and `sounddevice`
+ `numpy` for real-time, click-free audio synthesis (ADSR envelope + frequency
glide, no external MIDI synth/VST required).

## Gesture map (right hand)

| Fingers raised                | Chord |
|--------------------------------|-------|
| none                            | silence |
| index                           | Do (C) |
| index + middle                  | Ré (D) |
| index + middle + ring           | Mi (E) |
| index + middle + ring + pinky   | Fa (F) |
| all five                        | Sol (G) |
| index + pinky                   | La (A) |
| thumb + index + pinky           | Si (B) |

Left hand height continuously controls **volume** (raise your hand = louder,
lower it = quieter — see the gauge on the right edge of the video feed). All
chords play at a single fixed octave (`FIXED_OCTAVE` in `.env`).

Changing the right-hand gesture doesn't glide between chords: the sound cuts
briefly (~50 ms) and re-attacks on the new chord, like releasing one piano key
and pressing another.

## Setup

```bash
git clone <this-repo>
cd gesture-synth
python -m venv .venv && source .venv/bin/activate   # optional but recommended
pip install -r requirements.txt
cp .env.example .env
python download_model.py     # fetches hand_landmarker.task from Google (one-time)
python gesture_synth.py
```

Press `q` in the video window to quit.

## Configuration

All tunable parameters live in `.env` (copied from `.env.example`):
camera index/resolution, MediaPipe detection thresholds, gesture debounce
length, and audio ADSR/glide timings. Nothing sensitive lives there — it's a
config file, not a secrets file — but keeping it out of git still lets each
person tune it locally without touching tracked files.

## Why the Tasks API instead of `mp.solutions.hands`

MediaPipe's legacy `solutions` API has been unsupported since 2023, and some
recent `mediapipe` releases have dropped it outright. This project uses the
actively maintained `HandLandmarker` (Tasks API) instead, which requires one
explicit model file — handled by `download_model.py` — but won't break on a
fresh `pip install`.

## Project structure

```
gesture-synth/
├── gesture_synth.py     # main application
├── download_model.py    # one-time model download
├── requirements.txt
├── .env.example
├── .gitignore
└── models/               # hand_landmarker.task lands here (gitignored)
```
