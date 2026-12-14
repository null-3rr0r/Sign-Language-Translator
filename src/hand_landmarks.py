"""MediaPipe hand landmarks -> normalized feature vector.

Every script (dataset extraction, training data collection, the app engine)
must use this module so training and live inference see identical features.
"""
import cv2
import numpy as np
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


def make_hands(static=False):
    """static=True for still images (dataset extraction), False for video."""
    return mp_hands.Hands(
        static_image_mode=static,
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.5 if static else 0.6,
        min_tracking_confidence=0.5,
    )


def normalize(pts, handedness):
    """pts: (21, 3) landmarks in PIXEL units -> flat 63-value vector.

    - Left hands are mirrored so one model handles both hands.
    - Wrist moved to the origin.
    - Scaled by wrist -> middle-finger-knuckle distance (hand size / distance).
    Rotation is kept on purpose: orientation matters for some letters.
    """
    pts = pts.copy()
    if handedness == "Left":
        pts[:, 0] *= -1
    pts -= pts[0]
    scale = float(np.linalg.norm(pts[9, :2]))
    if scale < 1e-6:
        scale = 1.0
    pts /= scale
    return pts.flatten()


def read_hand(hands, frame_bgr):
    """Detect one hand in a BGR image. Returns (features or None, landmarks or None)."""
    h, w = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)
    if not result.multi_hand_landmarks:
        return None, None
    lm = result.multi_hand_landmarks[0]
    # MediaPipe gives x,y in [0,1] relative to width/height: convert to pixels so
    # hand shape doesn't depend on the image's aspect ratio. z uses x's scale.
    pts = np.array([[p.x * w, p.y * h, p.z * w] for p in lm.landmark], dtype=np.float32)
    handedness = result.multi_handedness[0].classification[0].label
    return normalize(pts, handedness), lm


def draw(frame, lm):
    mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)
