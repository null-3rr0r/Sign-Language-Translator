"""Recognition engine for the PySide6 app.

    from src.landmark_engine import LetterEngine
    engine = LetterEngine()
    out = engine.process(frame_bgr)   # frame must already be mirrored: cv2.flip(frame, 1)
    # out = {"box": (x1, y1, x2, y2) | None, "label": "A" | "nothing" | None,
    #        "conf": 0.93, "committed": "A" | None}

"committed" is set only on the frame where a letter is accepted (stable for
`stable_frames` frames at >= `conf_threshold`), so append it to the text.
"""
from pathlib import Path

import joblib

from src.hand_landmarks import make_hands, read_hand
from src.landmark_features import featurize

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = PROJECT_ROOT / "models" / "landmark_mlp.joblib"


class LetterEngine:
    def __init__(self, model_path=DEFAULT_MODEL, conf_threshold=0.80, stable_frames=8):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Landmark model not found: {model_path}\n"
                "Run training/extract_landmarks.py and training/train_landmarks.py first."
            )
        bundle = joblib.load(model_path)  # {"model": MLPClassifier, "classes": [letters]}
        self.model = bundle["model"]
        self.classes = [str(c) for c in bundle["classes"]]
        self.features = bundle.get("features", "coords")
        self.hands = make_hands()
        self.conf_threshold = conf_threshold
        self.stable_frames = stable_frames
        self.reset()

    def reset(self):
        self.candidate = None
        self.streak = 0
        self.released = True      # hand dropped/relaxed since the last committed letter
        self.last_committed = None

    def close(self):
        try:
            self.hands.close()
        except Exception:
            pass

    def process(self, frame_bgr):
        feats, lm = read_hand(self.hands, frame_bgr)
        box, label, conf, committed = None, None, 0.0, None

        if lm is not None:
            h, w = frame_bgr.shape[:2]
            xs = [p.x * w for p in lm.landmark]
            ys = [p.y * h for p in lm.landmark]
            box = (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))
            x = feats.reshape(1, -1)
            if self.features == "coords_dist":
                x = featurize(x)
            probs = self.model.predict_proba(x)[0]
            i = int(probs.argmax())
            label, conf = self.classes[i], float(probs[i])

        if label is None or label == "nothing":
            self.released = True
            self.candidate, self.streak = None, 0
        elif conf >= self.conf_threshold:
            if label == self.candidate:
                self.streak += 1
            else:
                self.candidate, self.streak = label, 1
            if self.streak >= self.stable_frames and (
                self.released or label != self.last_committed
            ):
                committed = label
                self.last_committed = label
                self.released = False
                self.streak = 0
        else:
            self.candidate, self.streak = None, 0

        return {"box": box, "label": label, "conf": conf, "committed": committed}
