"""
gesture_synth.py
=================

A two-handed gestural synthesizer.

  RIGHT hand -> finger pattern selects the active chord (Do, Re, Mi, Fa, Sol, La, Si)
  LEFT  hand -> vertical position selects the octave (Low / Mid / High)
  Sound plays only when BOTH hands are visible. One or zero hands -> silence.

Design choices / why this architecture:
-----------------------------------------
- Hand tracking: the modern MediaPipe Tasks API (`HandLandmarker`), not the
  legacy `mp.solutions.hands`. The legacy Solutions API has been unsupported
  since 2023 and recent mediapipe releases have started dropping it entirely
  (AttributeError: module 'mediapipe' has no attribute 'solutions'), which
  would silently break this project for anyone who clones it later. The
  Tasks API requires one explicit model file (see download_model.py) but is
  the actively maintained, future-proof path.
- Audio engine: `sounddevice` + `numpy`, generating pure tones directly in a
  real-time audio callback. This avoids any dependency on an external MIDI
  synth (LoopBe1/VST) or on `pyo`, which is finicky to install on modern
  Python/OS combos. The callback runs in its own high-priority audio thread,
  independent of the OpenCV video loop, so frame-rate hiccups never cause
  audio dropouts.
- Click-free audio via two mechanisms:
    1. An ADSR amplitude envelope is triggered only on hand-presence
       transitions (silence <-> playing), not on every chord change.
    2. Note frequencies are smoothed with per-block exponential interpolation
       (a "glide"/portamento), so switching chords slides the tone instead of
       jumping it -- the classic source of clicks/pops in naive synths.
- Gesture debouncing: both chord and octave decisions require the same
  reading to persist for N consecutive frames before being accepted, which
  eliminates single-frame jitter from noisy landmark detection.
- All tunable parameters (thresholds, audio timings, camera settings) live in
  .env, loaded via python-dotenv, so the repo can be shared/cloned without
  hardcoded machine-specific values.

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

MASTER_GAIN = env_float("MASTER_GAIN", 0.18)
ATTACK_TIME = env_float("ATTACK_TIME", 0.04)
DECAY_TIME = env_float("DECAY_TIME", 0.08)
SUSTAIN_LEVEL = env_float("SUSTAIN_LEVEL", 0.75)
RELEASE_TIME = env_float("RELEASE_TIME", 0.25)
GLIDE_COEFF = env_float("GLIDE_COEFF", 0.08)

SAMPLE_RATE = 44100
BLOCK_SIZE = 256          # small block => low latency
MAX_VOICES = 3            # a triad: root, third, fifth

# ----------------------------------------------------------------------------
# Musical mapping
# ----------------------------------------------------------------------------
NOTE_SEMITONES = {
    "Do": 0,   # C
    "Re": 2,   # D
    "Mi": 4,   # E
    "Fa": 5,   # F
    "Sol": 7,  # G
    "La": 9,   # A
    "Si": 11,  # B
}

# Each chord is voiced as a major triad (root, major third, perfect fifth)
# built on the solfège root, per the user-specified "(C Chord)", "(D Chord)"
# labeling.
CHORD_INTERVALS = [0, 4, 7]

OCTAVE_BY_LEVEL = {
    "Low": 3,
    "Mid": 4,
    "High": 5,
}


def midi_to_freq(midi_note: float) -> float:
    """Standard MIDI-note-number -> frequency (Hz) conversion (A4 = 440 Hz, midi 69)."""
    return 440.0 * (2.0 ** ((midi_note - 69) / 12.0))


def chord_frequencies(root_name: str, octave_level: str):
    """Return the list of frequencies (root, third, fifth) for a chord name and octave level."""
    if root_name is None:
        return []
    root_semitone = NOTE_SEMITONES[root_name]
    octave = OCTAVE_BY_LEVEL[octave_level]
    freqs = []
    for interval in CHORD_INTERVALS:
        midi_note = 12 * (octave + 1) + root_semitone + interval
        freqs.append(midi_to_freq(midi_note))
    return freqs


# ----------------------------------------------------------------------------
# ADSR envelope (mono, applied to the overall chord amplitude)
# ----------------------------------------------------------------------------
class ADSREnvelope:
    """A simple per-sample ADSR envelope with explicit note_on()/note_off()."""

    IDLE, ATTACK, DECAY, SUSTAIN, RELEASE = range(5)

    def __init__(self, sample_rate):
        self.sr = sample_rate
        self.stage = ADSREnvelope.IDLE
        self.level = 0.0

        self.attack_rate = 1.0 / (ATTACK_TIME * self.sr)
        self.decay_rate = (1.0 - SUSTAIN_LEVEL) / (DECAY_TIME * self.sr)
        self.release_rate = SUSTAIN_LEVEL / (RELEASE_TIME * self.sr)

    def note_on(self):
        # Re-trigger from wherever we currently are (avoids a click if a
        # release was interrupted by a new note-on).
        self.stage = ADSREnvelope.ATTACK

    def note_off(self):
        self.stage = ADSREnvelope.RELEASE

    def is_silent(self):
        return self.stage == ADSREnvelope.IDLE and self.level <= 0.0001

    def process_block(self, n_samples):
        """Return an array of n_samples envelope values, advancing internal state."""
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
                self.level -= self.release_rate
                if self.level <= 0.0:
                    self.level = 0.0
                    self.stage = ADSREnvelope.IDLE
            # IDLE: level stays at 0
            out[i] = self.level
        return out


# ----------------------------------------------------------------------------
# Synth engine: phase-continuous oscillators with frequency glide + shared ADSR
# ----------------------------------------------------------------------------
class SynthEngine:
    def __init__(self, sample_rate=SAMPLE_RATE, max_voices=MAX_VOICES):
        self.sr = sample_rate
        self.max_voices = max_voices
        self.lock = threading.Lock()

        self.target_freqs = [0.0] * max_voices   # 0.0 = voice unused
        self.current_freqs = [0.0] * max_voices
        self.phases = [0.0] * max_voices

        self.envelope = ADSREnvelope(sample_rate)
        self.hand_present = False  # both hands visible & valid chord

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

    def set_chord(self, freqs):
        """Update target frequencies for the active chord (called from the video thread)."""
        with self.lock:
            for i in range(self.max_voices):
                self.target_freqs[i] = freqs[i] if i < len(freqs) else 0.0
                # First time a voice becomes active, snap it directly to
                # avoid gliding up from 0 Hz (which would sound like a chirp).
                if self.current_freqs[i] == 0.0 and self.target_freqs[i] != 0.0:
                    self.current_freqs[i] = self.target_freqs[i]

    def set_playing(self, playing: bool):
        """Turn the overall sound on/off (drives the ADSR)."""
        with self.lock:
            if playing and not self.hand_present:
                self.envelope.note_on()
            elif not playing and self.hand_present:
                self.envelope.note_off()
            self.hand_present = playing

    def _audio_callback(self, outdata, frames, time_info, status):
        if status:
            # Underrun/overrun notifications land here; ignore for a toy synth.
            pass

        with self.lock:
            target_freqs = list(self.target_freqs)
            envelope_block = self.envelope.process_block(frames)

        mix = np.zeros(frames, dtype=np.float32)
        active_voice_count = 0

        for v in range(self.max_voices):
            target = target_freqs[v]
            if target <= 0.0 and self.current_freqs[v] <= 0.0:
                continue  # voice fully inactive, skip entirely

            # Glide current frequency toward target (click-free chord changes).
            current = self.current_freqs[v]
            current += (target - current) * GLIDE_COEFF
            if abs(current - target) < 0.01:
                current = target
            self.current_freqs[v] = current

            if current <= 0.0:
                continue

            active_voice_count += 1
            phase_inc = 2.0 * np.pi * current / self.sr
            phase = self.phases[v]
            n = np.arange(frames)
            wave = np.sin(phase + phase_inc * n)
            self.phases[v] = (phase + phase_inc * frames) % (2.0 * np.pi)
            mix += wave

        if active_voice_count > 0:
            mix /= active_voice_count  # keep triad summed amplitude sane

        mix *= envelope_block * MASTER_GAIN
        outdata[:, 0] = mix

        # Once fully released and no target frequencies remain, zero the
        # current frequencies too, so the next note-on can snap cleanly.
        if self.envelope.is_silent():
            for v in range(self.max_voices):
                if self.target_freqs[v] <= 0.0:
                    self.current_freqs[v] = 0.0


# ----------------------------------------------------------------------------
# Hand landmark helpers (index layout is identical across the legacy Solutions
# API and the new Tasks API: 21 points, same numbering)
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

# Standard 21-point hand skeleton connections, used for manual drawing since
# the Tasks API no longer ships the mp.solutions.drawing_utils helper.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),                                  # palm base
]


def is_finger_raised(landmarks, tip_idx, pip_idx, margin=0.02):
    """
    A non-thumb finger is considered "raised" when its fingertip is clearly
    above (smaller y, in normalized image coords) its PIP knuckle.
    `margin` adds hysteresis-like tolerance against landmark jitter.
    """
    tip_y = landmarks[tip_idx].y
    pip_y = landmarks[pip_idx].y
    return tip_y < (pip_y - margin)


def is_thumb_raised(landmarks):
    """
    The thumb moves mostly sideways rather than vertically, so we use a
    distance-based heuristic instead of a y-comparison: the thumb is
    "extended" when its tip is farther from the palm (index MCP) than its
    IP joint is -- i.e. the thumb is stretched away from the hand rather
    than folded across the palm.
    """
    def dist(a, b):
        return ((landmarks[a].x - landmarks[b].x) ** 2 +
                (landmarks[a].y - landmarks[b].y) ** 2) ** 0.5

    tip_dist = dist(THUMB_TIP, INDEX_MCP)
    ip_dist = dist(THUMB_IP, INDEX_MCP)
    return tip_dist > ip_dist * 1.15  # small margin for stability


def get_raised_fingers(landmarks):
    """Return a dict of finger_name -> bool for all five fingers."""
    raised = {"thumb": is_thumb_raised(landmarks)}
    for name, (tip_idx, pip_idx) in FINGER_TIP_PIP.items():
        raised[name] = is_finger_raised(landmarks, tip_idx, pip_idx)
    return raised


# Exact finger-combination -> solfège chord mapping, as specified.
CHORD_PATTERNS = {
    frozenset(): None,                                          # all down -> silence
    frozenset({"index"}): "Do",
    frozenset({"index", "middle"}): "Re",
    frozenset({"index", "middle", "ring"}): "Mi",
    frozenset({"index", "middle", "ring", "pinky"}): "Fa",
    frozenset({"thumb", "index", "middle", "ring", "pinky"}): "Sol",
    frozenset({"index", "pinky"}): "La",
    frozenset({"thumb", "index", "pinky"}): "Si",
}


def classify_chord(raised_fingers: dict):
    """Map a raised-fingers dict to a chord name, or None if no pattern matches
    (unrecognized in-between gestures are treated as silence)."""
    raised_set = frozenset(name for name, is_up in raised_fingers.items() if is_up)
    return CHORD_PATTERNS.get(raised_set, None)


def classify_octave(y_norm: float):
    """
    Divide the vertical frame (0.0 top .. 1.0 bottom) into three zones.
    Note: smaller y = higher on screen = higher pitch.
    """
    if y_norm < 0.33:
        return "High"
    elif y_norm < 0.66:
        return "Mid"
    else:
        return "Low"


def hand_centroid_y(landmarks):
    """Average y of all 21 landmarks -- a stable proxy for overall hand height."""
    return sum(lm.y for lm in landmarks) / len(landmarks)


def draw_hand_skeleton(frame, landmarks, color=(0, 220, 0)):
    """Manually draw the 21-point hand skeleton (replacement for the removed
    mp.solutions.drawing_utils helper)."""
    h, w = frame.shape[:2]
    points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, points[a], points[b], color, 2)
    for x, y in points:
        cv2.circle(frame, (x, y), 4, (0, 140, 255), -1)


# ----------------------------------------------------------------------------
# Debouncer: requires N identical consecutive readings before accepting a change
# ----------------------------------------------------------------------------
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


# ----------------------------------------------------------------------------
# Main application
# ----------------------------------------------------------------------------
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
    octave_debouncer = Debouncer(stable_frames=DEBOUNCE_FRAMES, initial="Mid")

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

            # Mirror for a natural "selfie view" -- MediaPipe's Left/Right
            # handedness label matches the user's real-world hands once the
            # frame is flipped like a mirror.
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int((time.time() - start_time) * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            right_landmarks = None
            left_landmarks = None

            if result.hand_landmarks:
                for landmarks, handedness in zip(result.hand_landmarks, result.handedness):
                    label = handedness[0].category_name  # "Left" or "Right"
                    draw_hand_skeleton(frame, landmarks)
                    if label == "Right":
                        right_landmarks = landmarks
                    else:
                        left_landmarks = landmarks

            both_hands_present = right_landmarks is not None and left_landmarks is not None

            active_chord = None
            active_octave = octave_debouncer.accepted
            raised_fingers = {}

            if both_hands_present:
                raised_fingers = get_raised_fingers(right_landmarks)
                raw_chord = classify_chord(raised_fingers)
                active_chord = chord_debouncer.update(raw_chord)

                left_y = hand_centroid_y(left_landmarks)
                raw_octave = classify_octave(left_y)
                active_octave = octave_debouncer.update(raw_octave)
            else:
                # Reset debouncers' incoming history so a stale gesture
                # doesn't "carry over" instantly once hands reappear.
                chord_debouncer.history.clear()
                octave_debouncer.history.clear()

            should_play = both_hands_present and active_chord is not None

            if should_play:
                freqs = chord_frequencies(active_chord, active_octave)
                synth.set_chord(freqs)
            synth.set_playing(should_play)

            # ---------------- HUD ----------------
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
            octave_text = f"Pitch: {active_octave if should_play else '--'}"
            cv2.putText(frame, chord_text, (20, 80), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (255, 255, 255), 2)
            cv2.putText(frame, octave_text, (20, 115), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (255, 255, 255), 2)

            if raised_fingers:
                finger_str = " ".join(
                    f"{name}:{'UP' if up else 'dn'}" for name, up in raised_fingers.items()
                )
                cv2.putText(frame, finger_str, (20, 150), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (200, 200, 0), 1)

            # Octave zone guide lines on the right edge of the frame
            for frac, label in [(0.33, "High"), (0.66, "Mid"), (1.0, "Low")]:
                y_px = int(frac * h)
                cv2.line(frame, (w - 60, y_px), (w, y_px), (100, 100, 100), 1)
                cv2.putText(frame, label, (w - 55, y_px - 5), cv2.FONT_HERSHEY_SIMPLEX,
                            0.4, (150, 150, 150), 1)

            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            cv2.putText(frame, f"FPS: {fps:.0f}", (w - 120, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

            cv2.imshow("Gestural Synthesizer", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()
        synth.set_playing(False)
        time.sleep(RELEASE_TIME + 0.05)  # let the release tail finish quietly
        synth.stop()


if __name__ == "__main__":
    main()
