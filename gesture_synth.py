"""
gesture_synth.py
=================

A two-handed gestural synthesizer.

  RIGHT hand -> finger pattern selects the active chord (Do, Re, Mi, Fa, Sol, La, Si)
  LEFT  hand -> vertical position continuously controls VOLUME (higher = louder)
  Sound plays only when BOTH hands are visible. One or zero hands -> silence.

Design choices / why this architecture:
-----------------------------------------
- Hand tracking: the modern MediaPipe Tasks API (`HandLandmarker`), not the
  legacy `mp.solutions.hands` (unsupported since 2023, and dropped outright
  in some recent mediapipe releases).
- Audio engine: `sounddevice` + `numpy`, generating tones directly in a
  real-time audio callback -- no external MIDI synth/VST, no `pyo` install
  headaches. The callback runs on its own high-priority audio thread,
  independent of the OpenCV video loop.
- Timbre: each chord tone is not a bare sine wave (which sounds thin/harsh
  once three are summed) but a small additive stack (fundamental + softened
  2nd/3rd harmonics) with a touch of vibrato, then passed through a gentle
  one-pole low-pass filter to round off harsh digital edges.
- Chord changes are a deliberate CUT, not a glide: switching chords triggers
  a short, fast release (silence for ~50 ms) followed by a fresh attack on
  the new chord. This is a clean articulation (like releasing a piano key
  and pressing another) rather than a portamento slide between notes.
- Volume: the left hand's vertical position is smoothed (both at the
  gesture level and inside the audio callback) and mapped continuously to a
  gain multiplier -- no zones, no quantization, so it feels like a
  theremin-style continuous fader rather than discrete steps.
- Gesture debouncing: the right-hand chord decision requires the same
  reading to persist for N consecutive frames before being accepted, which
  eliminates single-frame jitter from noisy landmark detection.
- All tunable parameters live in .env, loaded via python-dotenv.

Setup:
    pip install -r requirements.txt
    cp .env.example .env
    python download_model.py
    python gesture_synth.py

Press 'q' to quit.
"""

import collections
import os
import threading
import time

import cv2
import numpy as np
import sounddevice as sd
from dotenv import load_dotenv

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# ----------------------------------------------------------------------------
# Configuration (.env)
# ----------------------------------------------------------------------------
load_dotenv()


def env_float(name, default):
    return float(os.getenv(name, default))


def env_int(name, default):
    return int(os.getenv(name, default))


MODEL_PATH = os.getenv("MODEL_PATH", "models/hand_landmarker.task")
CAMERA_INDEX = env_int("CAMERA_INDEX", 0)
FRAME_WIDTH = env_int("FRAME_WIDTH", 1280)
FRAME_HEIGHT = env_int("FRAME_HEIGHT", 720)

MIN_HAND_DETECTION_CONFIDENCE = env_float("MIN_HAND_DETECTION_CONFIDENCE", 0.6)
MIN_HAND_PRESENCE_CONFIDENCE = env_float("MIN_HAND_PRESENCE_CONFIDENCE", 0.6)
MIN_TRACKING_CONFIDENCE = env_float("MIN_TRACKING_CONFIDENCE", 0.6)

DEBOUNCE_FRAMES = env_int("DEBOUNCE_FRAMES", 4)

FIXED_OCTAVE = env_int("FIXED_OCTAVE", 4)

MASTER_GAIN = env_float("MASTER_GAIN", 0.15)
ATTACK_TIME = env_float("ATTACK_TIME", 0.04)
DECAY_TIME = env_float("DECAY_TIME", 0.08)
SUSTAIN_LEVEL = env_float("SUSTAIN_LEVEL", 0.75)
RELEASE_TIME = env_float("RELEASE_TIME", 0.25)
RETRIGGER_RELEASE_TIME = env_float("RETRIGGER_RELEASE_TIME", 0.05)

LOWPASS_CUTOFF_HZ = env_float("LOWPASS_CUTOFF_HZ", 3200.0)
VIBRATO_DEPTH = env_float("VIBRATO_DEPTH", 0.004)
VIBRATO_RATE_HZ = env_float("VIBRATO_RATE_HZ", 5.0)

VOLUME_MIN = env_float("VOLUME_MIN", 0.08)
VOLUME_GESTURE_SMOOTHING = env_float("VOLUME_GESTURE_SMOOTHING", 0.25)
VOLUME_AUDIO_SMOOTH_COEFF = env_float("VOLUME_AUDIO_SMOOTH_COEFF", 0.05)

SAMPLE_RATE = 44100
BLOCK_SIZE = 256
MAX_VOICES = 3

# ----------------------------------------------------------------------------
# Musical mapping
# ----------------------------------------------------------------------------
NOTE_SEMITONES = {
    "Do": 0, "Re": 2, "Mi": 4, "Fa": 5, "Sol": 7, "La": 9, "Si": 11,
}

# Explicit per-chord voicing, root position only (no inversions), matching
# the natural diatonic triads of the C major scale:
#   Do  -> Do  Mi  Sol  (C major)
#   Re  -> Re  Fa  La   (D minor)
#   Mi  -> Mi  Sol Si   (E minor)
#   Fa  -> Fa  La  Do   (F major)
#   Sol -> Sol Si  Re   (G major)
#   La  -> La  Do  Mi   (A minor)
#   Si  -> Si  Re  Fa   (B diminished)
CHORD_INTERVALS_BY_NAME = {
    "Do": [0, 4, 7],   # major triad
    "Re": [0, 3, 7],   # minor triad
    "Mi": [0, 3, 7],   # minor triad
    "Fa": [0, 4, 7],   # major triad
    "Sol": [0, 4, 7],  # major triad
    "La": [0, 3, 7],   # minor triad
    "Si": [0, 3, 6],   # diminished triad
}


def midi_to_freq(midi_note: float) -> float:
    return 440.0 * (2.0 ** ((midi_note - 69) / 12.0))


def chord_frequencies(root_name: str):
    if root_name is None:
        return []
    root_semitone = NOTE_SEMITONES[root_name]
    intervals = CHORD_INTERVALS_BY_NAME[root_name]
    freqs = []
    for interval in intervals:
        midi_note = 12 * (FIXED_OCTAVE + 1) + root_semitone + interval
        freqs.append(midi_to_freq(midi_note))
    return freqs


# ----------------------------------------------------------------------------
# ADSR envelope
# ----------------------------------------------------------------------------
class ADSREnvelope:
    IDLE, ATTACK, DECAY, SUSTAIN, RELEASE = range(5)

    def __init__(self, sample_rate):
        self.sr = sample_rate
        self.stage = ADSREnvelope.IDLE
        self.level = 0.0
        self.attack_rate = 1.0 / (ATTACK_TIME * self.sr)
        self.decay_rate = (1.0 - SUSTAIN_LEVEL) / (DECAY_TIME * self.sr)
        self.normal_release_rate = SUSTAIN_LEVEL / (RELEASE_TIME * self.sr)
        self.quick_release_rate = SUSTAIN_LEVEL / (RETRIGGER_RELEASE_TIME * self.sr)
        self.active_release_rate = self.normal_release_rate

    def note_on(self):
        self.stage = ADSREnvelope.ATTACK

    def note_off(self, quick=False):
        self.active_release_rate = self.quick_release_rate if quick else self.normal_release_rate
        self.stage = ADSREnvelope.RELEASE

    def is_idle(self):
        return self.stage == ADSREnvelope.IDLE

    def process_block(self, n_samples):
        out = np.empty(n_samples, dtype=np.float32)
        for i in range(n_samples):
            if self.stage == ADSREnvelope.ATTACK:
                self.level += self.attack_rate
                if self.level >= 1.0:
                    self.level = 1.0
                    self.stage = ADSREnvelope.DECAY
            elif self.stage == ADSREnvelope.DECAY:
                self.level -= self.decay_rate
                if self.level <= SUSTAIN_LEVEL:
                    self.level = SUSTAIN_LEVEL
                    self.stage = ADSREnvelope.SUSTAIN
            elif self.stage == ADSREnvelope.SUSTAIN:
                self.level = SUSTAIN_LEVEL
            elif self.stage == ADSREnvelope.RELEASE:
                self.level -= self.active_release_rate
                if self.level <= 0.0:
                    self.level = 0.0
                    self.stage = ADSREnvelope.IDLE
            out[i] = self.level
        return out


class OnePoleLowPass:
    def __init__(self, cutoff_hz, sample_rate):
        rc = 1.0 / (2.0 * np.pi * cutoff_hz)
        dt = 1.0 / sample_rate
        self.alpha = dt / (rc + dt)
        self.prev = 0.0

    def process(self, x):
        out = np.empty_like(x)
        prev = self.prev
        alpha = self.alpha
        for i in range(len(x)):
            prev = prev + alpha * (x[i] - prev)
            out[i] = prev
        self.prev = prev
        return out


class SynthEngine:
    def __init__(self, sample_rate=SAMPLE_RATE, max_voices=MAX_VOICES):
        self.sr = sample_rate
        self.max_voices = max_voices
        self.lock = threading.Lock()

        self.current_freqs = [0.0] * max_voices
        self.pending_freqs = None
        self.phases = [0.0] * max_voices
        self.vibrato_phase = 0.0

        self.envelope = ADSREnvelope(sample_rate)
        self.lowpass = OnePoleLowPass(LOWPASS_CUTOFF_HZ, sample_rate)

        self.hand_present = False
        self.last_chord_freqs = None

        self.target_volume = 1.0
        self.current_volume = 1.0

        self.stream = sd.OutputStream(
            samplerate=self.sr,
            blocksize=BLOCK_SIZE,
            channels=1,
            dtype="float32",
            callback=self._audio_callback,
        )

    def start(self):
        self.stream.start()

    def stop(self):
        self.stream.stop()
        self.stream.close()

    def set_volume(self, gain: float):
        with self.lock:
            self.target_volume = max(0.0, min(1.0, gain))

    def update(self, freqs, playing: bool):
        with self.lock:
            if playing and not self.hand_present:
                for i in range(self.max_voices):
                    self.current_freqs[i] = freqs[i] if i < len(freqs) else 0.0
                self.pending_freqs = None
                self.envelope.note_on()
                self.hand_present = True
                self.last_chord_freqs = list(freqs)

            elif playing and self.hand_present:
                if freqs != self.last_chord_freqs:
                    self.pending_freqs = list(freqs)
                    self.envelope.note_off(quick=True)
                    self.last_chord_freqs = list(freqs)

            elif not playing and self.hand_present:
                self.envelope.note_off(quick=False)
                self.hand_present = False
                self.pending_freqs = None
                self.last_chord_freqs = None

    def _audio_callback(self, outdata, frames, time_info, status):
        if status:
            pass

        with self.lock:
            envelope_block = self.envelope.process_block(frames)

            if self.pending_freqs is not None and self.envelope.is_idle():
                for i in range(self.max_voices):
                    self.current_freqs[i] = (
                        self.pending_freqs[i] if i < len(self.pending_freqs) else 0.0
                    )
                self.pending_freqs = None
                self.envelope.note_on()

            freqs_snapshot = list(self.current_freqs)
            target_volume = self.target_volume

        self.current_volume += (target_volume - self.current_volume) * VOLUME_AUDIO_SMOOTH_COEFF

        n = np.arange(frames)
        vibrato_lfo = np.sin(self.vibrato_phase + 2.0 * np.pi * VIBRATO_RATE_HZ * n / self.sr)
        self.vibrato_phase = (
            self.vibrato_phase + 2.0 * np.pi * VIBRATO_RATE_HZ * frames / self.sr
        ) % (2.0 * np.pi)

        mix = np.zeros(frames, dtype=np.float32)
        active_voice_count = 0

        for v in range(self.max_voices):
            freq = freqs_snapshot[v]
            if freq <= 0.0:
                continue
            active_voice_count += 1

            freq_mod = freq * (1.0 + VIBRATO_DEPTH * vibrato_lfo)
            phase_inc = 2.0 * np.pi * freq_mod / self.sr
            cum = np.cumsum(phase_inc)
            inst_phase = self.phases[v] + cum - phase_inc
            self.phases[v] = (self.phases[v] + cum[-1]) % (2.0 * np.pi)

            voice_wave = (
                np.sin(inst_phase)
                + 0.35 * np.sin(2.0 * inst_phase)
            ) / 1.35
            mix += voice_wave

        if active_voice_count > 0:
            mix /= active_voice_count

        mix *= envelope_block * MASTER_GAIN * self.current_volume
        mix = self.lowpass.process(mix)

        outdata[:, 0] = mix

        if self.envelope.is_idle() and self.pending_freqs is None:
            for v in range(self.max_voices):
                if freqs_snapshot[v] <= 0.0:
                    self.current_freqs[v] = 0.0


# ----------------------------------------------------------------------------
# Hand landmark helpers
# ----------------------------------------------------------------------------
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

FINGER_TIP_PIP = {
    "index": (INDEX_TIP, INDEX_PIP),
    "middle": (MIDDLE_TIP, MIDDLE_PIP),
    "ring": (RING_TIP, RING_PIP),
    "pinky": (PINKY_TIP, PINKY_PIP),
}

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def is_finger_raised(landmarks, tip_idx, pip_idx, margin=0.02):
    tip_y = landmarks[tip_idx].y
    pip_y = landmarks[pip_idx].y
    return tip_y < (pip_y - margin)


def is_thumb_raised(landmarks):
    """
    The thumb moves mostly sideways rather than vertically, so we use a
    distance-based heuristic instead of a y-comparison. This compares the
    thumb tip's distance from the far side of the palm (PINKY_MCP) against
    the thumb's own base joint (THUMB_MCP) distance from that same point,
    with a margin scaled to the hand's own size (wrist-to-middle-MCP span).
    A far reference point plus a hand-size-normalized margin is far less
    prone to false positives (thumb folded but still reading as "raised")
    than a fixed-ratio comparison against a nearby joint -- which is what
    was causing Fa (no thumb) to be misread as Sol (thumb included).
    """
    def dist(a, b):
        return ((landmarks[a].x - landmarks[b].x) ** 2 +
                (landmarks[a].y - landmarks[b].y) ** 2) ** 0.5

    palm_size = dist(WRIST, MIDDLE_MCP)
    tip_to_pinky = dist(THUMB_TIP, PINKY_MCP)
    base_to_pinky = dist(THUMB_MCP, PINKY_MCP)
    margin = 0.15 * palm_size
    return tip_to_pinky > base_to_pinky + margin


def get_raised_fingers(landmarks):
    raised = {"thumb": is_thumb_raised(landmarks)}
    for name, (tip_idx, pip_idx) in FINGER_TIP_PIP.items():
        raised[name] = is_finger_raised(landmarks, tip_idx, pip_idx)
    return raised


CHORD_PATTERNS = {
    frozenset(): None,
    frozenset({"index"}): "Do",
    frozenset({"index", "middle"}): "Re",
    frozenset({"index", "middle", "ring"}): "Mi",
    frozenset({"index", "middle", "ring", "pinky"}): "Fa",
    frozenset({"thumb", "index", "middle", "ring", "pinky"}): "Sol",
    frozenset({"index", "pinky"}): "La",
    frozenset({"thumb", "index", "pinky"}): "Si",
}


def classify_chord(raised_fingers: dict):
    raised_set = frozenset(name for name, is_up in raised_fingers.items() if is_up)
    return CHORD_PATTERNS.get(raised_set, None)


def hand_centroid_y(landmarks):
    return sum(lm.y for lm in landmarks) / len(landmarks)


def draw_hand_skeleton(frame, landmarks, color=(0, 220, 0)):
    h, w = frame.shape[:2]
    points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, points[a], points[b], color, 2)
    for x, y in points:
        cv2.circle(frame, (x, y), 4, (0, 140, 255), -1)


class Debouncer:
    def __init__(self, stable_frames=4, initial=None):
        self.stable_frames = stable_frames
        self.accepted = initial
        self.history = collections.deque(maxlen=stable_frames)

    def update(self, reading):
        self.history.append(reading)
        if len(self.history) == self.stable_frames and len(set(self.history)) == 1:
            self.accepted = reading
        return self.accepted


def build_hand_landmarker():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at '{MODEL_PATH}'. Run `python download_model.py` first."
        )
    base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=MIN_HAND_DETECTION_CONFIDENCE,
        min_hand_presence_confidence=MIN_HAND_PRESENCE_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
    )
    return mp_vision.HandLandmarker.create_from_options(options)


def main():
    synth = SynthEngine()
    synth.start()

    chord_debouncer = Debouncer(stable_frames=DEBOUNCE_FRAMES, initial=None)
    smoothed_left_y = 0.5

    landmarker = build_hand_landmarker()

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    prev_time = time.time()
    start_time = time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int((time.time() - start_time) * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            right_landmarks = None
            left_landmarks = None

            if result.hand_landmarks:
                for landmarks, handedness in zip(result.hand_landmarks, result.handedness):
                    label = handedness[0].category_name
                    draw_hand_skeleton(frame, landmarks)
                    if label == "Right":
                        right_landmarks = landmarks
                    else:
                        left_landmarks = landmarks

            both_hands_present = right_landmarks is not None and left_landmarks is not None

            active_chord = None
            raised_fingers = {}
            volume_gain = 0.0

            if both_hands_present:
                raised_fingers = get_raised_fingers(right_landmarks)
                raw_chord = classify_chord(raised_fingers)
                active_chord = chord_debouncer.update(raw_chord)

                raw_left_y = hand_centroid_y(left_landmarks)
                smoothed_left_y += (raw_left_y - smoothed_left_y) * VOLUME_GESTURE_SMOOTHING
                raw_gain = 1.0 - smoothed_left_y
                volume_gain = VOLUME_MIN + (1.0 - VOLUME_MIN) * max(0.0, min(1.0, raw_gain))
            else:
                chord_debouncer.history.clear()

            should_play = both_hands_present and active_chord is not None

            freqs = chord_frequencies(active_chord) if should_play else []
            synth.set_volume(volume_gain)
            synth.update(freqs, should_play)

            h, w = frame.shape[:2]

            if both_hands_present:
                hand_status = "BOTH HANDS DETECTED"
                status_color = (0, 220, 0)
            elif right_landmarks is not None or left_landmarks is not None:
                hand_status = "ONLY ONE HAND -- SILENT"
                status_color = (0, 165, 255)
            else:
                hand_status = "NO HANDS -- SILENT"
                status_color = (0, 0, 255)

            cv2.putText(frame, hand_status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, status_color, 2)

            chord_text = f"Chord: {active_chord if active_chord else '--'}"
            volume_text = f"Volume: {int(volume_gain * 100) if should_play else 0}%"
            cv2.putText(frame, chord_text, (20, 80), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (255, 255, 255), 2)
            cv2.putText(frame, volume_text, (20, 115), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (255, 255, 255), 2)

            if raised_fingers:
                finger_str = " ".join(
                    f"{name}:{'UP' if up else 'dn'}" for name, up in raised_fingers.items()
                )
                cv2.putText(frame, finger_str, (20, 150), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (200, 200, 0), 1)

            gauge_top, gauge_bottom = 40, h - 40
            gauge_x = w - 40
            cv2.rectangle(frame, (gauge_x - 15, gauge_top), (gauge_x + 15, gauge_bottom),
                          (90, 90, 90), 1)
            if should_play:
                fill_y = int(gauge_bottom - volume_gain * (gauge_bottom - gauge_top))
                cv2.rectangle(frame, (gauge_x - 15, fill_y), (gauge_x + 15, gauge_bottom),
                              (0, 200, 255), -1)
            cv2.putText(frame, "Vol", (gauge_x - 18, gauge_top - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            cv2.putText(frame, f"FPS: {fps:.0f}", (20, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

            cv2.imshow("Gestural Synthesizer", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()
        synth.update([], False)
        time.sleep(RELEASE_TIME + 0.05)
        synth.stop()


if __name__ == "__main__":
    main()