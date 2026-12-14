"""OPTIONAL: add your own webcam samples to datasets/landmarks.csv.

Most useful for the "nothing" class (hand relaxed / moving between signs),
which public datasets don't contain, and for letters the model gets wrong.

  python training/collect_landmarks.py

Click the video window, then:
  a-z    choose the letter you're about to sign
  0      choose the "nothing" class
  SPACE  start / stop recording
  ESC    quit
"""
import csv
import sys
import time
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.hand_landmarks import make_hands, read_hand, draw  # noqa: E402

DATA_PATH = ROOT / "datasets" / "landmarks.csv"
MIN_INTERVAL = 0.05  # seconds between saved samples

DATA_PATH.parent.mkdir(exist_ok=True)
new_file = not DATA_PATH.exists()

counts = Counter()
if not new_file:
    with open(DATA_PATH, newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            counts[row[0]] += 1

session = f"MINE_{int(time.time())}"
out = open(DATA_PATH, "a", newline="")
writer = csv.writer(out)
if new_file:
    writer.writerow(["label", "session"] + [f"f{i}" for i in range(63)])

cap = cv2.VideoCapture(0)
hands = make_hands()
label, recording, last_save = None, False, 0.0

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)  # same mirrored view the app uses
    feats, lm = read_hand(hands, frame)
    if lm is not None:
        draw(frame, lm)

    now = time.time()
    if recording and label and feats is not None and now - last_save >= MIN_INTERVAL:
        writer.writerow([label, session] + [f"{v:.5f}" for v in feats])
        counts[label] += 1
        last_save = now

    status = f"label: {label or '-'} | {'REC' if recording else 'paused'} | samples[{label}]: {counts[label] if label else 0}"
    if feats is None:
        status += " | NO HAND"
    cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 0, 255) if recording else (0, 200, 0), 2)
    cv2.imshow("collect", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:
        break
    elif key == 32:
        recording = not recording
    elif key == ord("0"):
        label, recording = "nothing", False
    elif 97 <= key <= 122:
        label, recording = chr(key).upper(), False

out.close()
cap.release()
cv2.destroyAllWindows()
