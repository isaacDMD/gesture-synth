"""
download_model.py
==================
Fetches Google's official HandLandmarker task file (float16 variant, a good
balance of speed/accuracy for real-time webcam use) into ./models/.

Run once, before the first launch of gesture_synth.py:
    python download_model.py
"""

import os
import urllib.request

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
OUTPUT_DIR = "models"
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "hand_landmarker.task")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if os.path.exists(OUTPUT_PATH):
        print(f"Model already present at {OUTPUT_PATH}, skipping download.")
        return

    print(f"Downloading HandLandmarker model from:\n  {MODEL_URL}")
    urllib.request.urlretrieve(MODEL_URL, OUTPUT_PATH)
    size_kb = os.path.getsize(OUTPUT_PATH) / 1024
    print(f"Done. Saved to {OUTPUT_PATH} ({size_kb:.0f} KB).")


if __name__ == "__main__":
    main()
