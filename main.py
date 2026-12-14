import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_minloglevel"] = "2"

import warnings
warnings.filterwarnings("ignore")

import sys
import cv2

from pathlib import Path

from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QHBoxLayout,
    QVBoxLayout,
    QLabel,
    QPushButton,
    QFrame,
    QMessageBox,
)
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap

from src.landmark_engine import LetterEngine

try:
    import pyttsx3
except ImportError:
    pyttsx3 = None


# =============================================================
# PROJECT / RECOGNITION SETTINGS
# =============================================================

PROJECT_DIR = Path(__file__).resolve().parent

# A letter is added to the text only after the same prediction has held for
# STABLE_FRAMES frames with confidence >= CONF_THRESHOLD.
# Raise these if wrong letters slip in; lower them if it feels sluggish.
CONF_THRESHOLD = 0.80
STABLE_FRAMES = 8


# =============================================================
# MAIN APPLICATION
# =============================================================

class SignLanguageTranslator(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("Sign Language Translator")
        self.resize(1400, 850)

        self.camera = None
        self.frame_count = 0

        self.translation_text = ""
        self.current_prediction = "—"
        self.current_confidence = 0.0

        self.last_hand_box = None

        # MediaPipe hand landmarks + trained landmark classifier
        self.engine = LetterEngine(
            conf_threshold=CONF_THRESHOLD,
            stable_frames=STABLE_FRAMES,
        )

        # Text-to-speech
        self.tts_engine = None

        if pyttsx3 is not None:
            try:
                self.tts_engine = pyttsx3.init()
            except Exception:
                pass

        # Camera timer
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)

        self.create_ui()

    # =========================================================
    # UI
    # =========================================================

    def create_ui(self):

        self.setStyleSheet("""
            QMainWindow {
                background-color: #0d1117;
            }

            QWidget {
                color: #e6edf3;
                font-family: Arial;
            }

            #sidebar {
                background-color: #10151c;
                border-right: 1px solid #30363d;
            }

            #title {
                font-size: 28px;
                font-weight: bold;
            }

            #subtitle {
                color: #9da7b3;
                font-size: 15px;
            }

            QPushButton {
                background-color: #161b22;
                border: 1px solid #30363d;
                border-radius: 6px;
                padding: 12px;
                font-size: 15px;
            }

            QPushButton:hover {
                background-color: #21262d;
            }

            #activeButton {
                background-color: #263b55;
                border: 1px solid #3b5878;
            }

            #primaryButton {
                background-color: #3d5f82;
                border: none;
            }

            #camera {
                background-color: #000000;
                border: 1px solid #30363d;
                color: #707780;
                font-size: 18px;
            }

            #panel {
                background-color: #11161d;
                border: 1px solid #30363d;
                border-radius: 6px;
            }

            #result {
                font-size: 54px;
                font-weight: bold;
            }

            #confidence {
                color: #9da7b3;
                font-size: 15px;
            }

            #status {
                background-color: #11161d;
                border: 1px solid #30363d;
                padding: 15px;
                color: #9da7b3;
            }
        """)

        central = QWidget()
        self.setCentralWidget(central)

        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)

        # Sidebar
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(270)

        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(
            20, 30, 20, 20
        )

        logo = QLabel("Sign Language\nTranslator")
        logo.setStyleSheet(
            "font-size: 20px; font-weight: bold;"
        )

        sidebar_layout.addWidget(logo)
        sidebar_layout.addSpacing(40)

        home = QPushButton("⌂    Home")
        translator = QPushButton("▣    Translator")
        settings = QPushButton("⚙    Settings")
        about = QPushButton("ⓘ    About")

        translator.setObjectName("activeButton")

        sidebar_layout.addWidget(home)
        sidebar_layout.addWidget(translator)
        sidebar_layout.addWidget(settings)
        sidebar_layout.addWidget(about)

        sidebar_layout.addStretch()

        main_layout.addWidget(sidebar)

        # Main content
        content = QWidget()

        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(
            40, 35, 35, 25
        )

        title = QLabel("Translator")
        title.setObjectName("title")

        subtitle = QLabel(
            "ASL alphabet recognition using "
            "MediaPipe hand landmarks + trained classifier"
        )
        subtitle.setObjectName("subtitle")

        content_layout.addWidget(title)
        content_layout.addWidget(subtitle)
        content_layout.addSpacing(25)

        source_label = QLabel("Input Source")
        source_label.setStyleSheet("font-size: 16px;")

        content_layout.addWidget(source_label)

        source_layout = QHBoxLayout()

        webcam_button = QPushButton("◉    Webcam")
        screen_button = QPushButton("▣    Screen Capture")
        video_button = QPushButton("▶    Video File")

        webcam_button.setObjectName("activeButton")

        source_layout.addWidget(webcam_button)
        source_layout.addWidget(screen_button)
        source_layout.addWidget(video_button)

        content_layout.addLayout(source_layout)
        content_layout.addSpacing(20)

        # Camera and result panels
        middle = QHBoxLayout()

        self.camera_label = QLabel("Camera Feed")
        self.camera_label.setObjectName("camera")
        self.camera_label.setAlignment(Qt.AlignCenter)
        self.camera_label.setMinimumHeight(420)

        middle.addWidget(self.camera_label, 3)

        result_panel = QFrame()
        result_panel.setObjectName("panel")
        result_panel.setMinimumWidth(320)

        result_layout = QVBoxLayout(result_panel)
        result_layout.setContentsMargins(
            25, 25, 25, 25
        )

        result_layout.addWidget(
            QLabel("Detected Sign")
        )

        self.result = QLabel("—")
        self.result.setObjectName("result")
        self.result.setAlignment(Qt.AlignCenter)

        self.confidence = QLabel("Confidence: —")
        self.confidence.setObjectName("confidence")
        self.confidence.setAlignment(Qt.AlignCenter)

        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setStyleSheet("color: #30363d;")

        result_layout.addSpacing(20)
        result_layout.addWidget(self.result)
        result_layout.addWidget(self.confidence)
        result_layout.addSpacing(20)
        result_layout.addWidget(line)
        result_layout.addSpacing(20)

        result_layout.addWidget(
            QLabel("Translation")
        )

        self.translation = QLabel(
            "Start webcam to begin"
        )

        self.translation.setWordWrap(True)
        self.translation.setStyleSheet(
            "font-size: 22px;"
        )

        result_layout.addWidget(self.translation)
        result_layout.addStretch()

        speech_button = QPushButton(
            "🔊    Play Speech"
        )

        speech_button.clicked.connect(
            self.play_speech
        )

        result_layout.addWidget(speech_button)

        middle.addWidget(result_panel, 1)

        content_layout.addLayout(middle)
        content_layout.addSpacing(20)

        # Controls
        controls = QHBoxLayout()

        start_button = QPushButton("▶    Start")
        start_button.setObjectName("primaryButton")

        stop_button = QPushButton("■    Stop")
        capture_button = QPushButton("▣    Capture Frame")
        clear_button = QPushButton("⌫    Clear Text")
        reset_sign_button = QPushButton("↻    Reset Sign")

        start_button.clicked.connect(
            self.start_camera
        )

        stop_button.clicked.connect(
            self.stop_camera
        )

        capture_button.clicked.connect(
            self.capture_frame
        )

        clear_button.clicked.connect(
            self.clear_text
        )

        reset_sign_button.clicked.connect(
            self.reset_sign
        )

        controls.addWidget(start_button)
        controls.addWidget(stop_button)
        controls.addWidget(capture_button)
        controls.addWidget(clear_button)
        controls.addWidget(reset_sign_button)

        content_layout.addLayout(controls)

        self.status = QLabel(
            "Ready. Start webcam and hold a sign "
            "inside the camera view."
        )

        self.status.setObjectName("status")

        content_layout.addSpacing(20)
        content_layout.addWidget(self.status)

        main_layout.addWidget(content)

    # =========================================================
    # DISPLAY PREDICTION
    # =========================================================

    def process_prediction(
        self,
        label,
        confidence
    ):

        label = label.lower()

        self.current_prediction = label
        self.current_confidence = confidence

        self.result.setText(
            label.upper()
        )

        self.confidence.setText(
            f"Confidence: {confidence * 100:.1f}%"
        )

        if confidence >= CONF_THRESHOLD:
            self.status.setText(
                "Hold the sign steady to add it to the text."
            )
        else:
            self.status.setText(
                "Low confidence. Adjust your hand or lighting."
            )

    # =========================================================
    # ADD SIGN TO TRANSLATION
    # =========================================================

    def commit_sign(self, label):

        label = label.lower()

        if label == "nothing":
            return

        if label == "space":
            self.translation_text += " "

        elif label == "del":
            self.translation_text = (
                self.translation_text[:-1]
            )

        else:
            self.translation_text += label.upper()

        self.translation.setText(
            self.translation_text or " "
        )

    # =========================================================
    # CAMERA
    # =========================================================

    def start_camera(self):

        if self.camera is not None:
            return

        self.camera = cv2.VideoCapture(0)

        if not self.camera.isOpened():

            self.status.setText(
                "Unable to access webcam."
            )

            self.camera.release()
            self.camera = None

            return

        self.frame_count = 0
        self.engine.reset()

        self.timer.start(30)

        self.status.setText(
            "Webcam started. Show one hand clearly."
        )

    def update_frame(self):

        if self.camera is None:
            return

        ret, frame = self.camera.read()

        if not ret:

            self.status.setText(
                "Unable to read camera frame."
            )

            return

        # Mirror ONCE, here. Recognition and display both use the mirrored
        # view, exactly like the training/collection scripts.
        frame = cv2.flip(frame, 1)

        try:
            out = self.engine.process(frame)
        except Exception as error:
            self.status.setText(
                f"Recognition error: {error}"
            )
            return

        box = out["box"]
        self.last_hand_box = box

        if box is None:

            self.current_prediction = "—"
            self.current_confidence = 0.0

            self.result.setText("—")
            self.confidence.setText(
                "Confidence: —"
            )

            self.status.setText(
                "No hand detected. Place one hand in view."
            )

        else:

            x1, y1, x2, y2 = box

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 220, 100),
                2
            )

            cv2.putText(
                frame,
                "Hand detected",
                (x1, max(25, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 220, 100),
                2
            )

            if out["label"] == "nothing":

                self.current_prediction = "—"
                self.current_confidence = 0.0

                self.result.setText("—")
                self.confidence.setText(
                    "Confidence: —"
                )

                self.status.setText(
                    "Hand relaxed."
                )

            else:

                self.process_prediction(
                    out["label"],
                    out["conf"]
                )

        if out["committed"]:
            self.commit_sign(out["committed"])

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        height, width, channels = (
            rgb_frame.shape
        )

        image = QImage(
            rgb_frame.data,
            width,
            height,
            channels * width,
            QImage.Format_RGB888
        )

        pixmap = QPixmap.fromImage(
            image
        ).scaled(
            self.camera_label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )

        self.camera_label.setPixmap(
            pixmap
        )

    # =========================================================
    # STOP CAMERA
    # =========================================================

    def stop_camera(self):

        self.timer.stop()

        if self.camera is not None:

            self.camera.release()
            self.camera = None

        self.camera_label.clear()

        self.camera_label.setText(
            "Camera Feed"
        )

        self.status.setText(
            "Camera stopped."
        )

    # =========================================================
    # CAPTURE FRAME
    # =========================================================

    def capture_frame(self):

        if self.camera is None:

            self.status.setText(
                "Start webcam before capturing a frame."
            )

            return

        ret, frame = self.camera.read()

        if ret:

            path = (
                PROJECT_DIR
                / "captured_frame.jpg"
            )

            cv2.imwrite(
                str(path),
                frame
            )

            self.status.setText(
                f"Captured frame saved: {path}"
            )

    # =========================================================
    # CLEAR TRANSLATION
    # =========================================================

    def clear_text(self):

        self.translation_text = ""

        self.translation.setText(
            "Waiting for input"
        )

        self.engine.reset()

        self.status.setText(
            "Translation cleared."
        )

    # =========================================================
    # RESET SIGN
    # =========================================================

    def reset_sign(self):

        self.current_prediction = "—"
        self.current_confidence = 0.0

        self.result.setText("—")

        self.confidence.setText(
            "Confidence: —"
        )

        self.engine.reset()

        self.status.setText(
            "Prediction display reset."
        )

    # =========================================================
    # TEXT TO SPEECH
    # =========================================================

    def play_speech(self):

        text = self.translation_text.strip()

        if not text:

            self.status.setText(
                "No translated text to speak."
            )

            return

        if self.tts_engine is None:

            self.status.setText(
                "TTS unavailable. Install pyttsx3."
            )

            return

        try:

            self.tts_engine.say(text)
            self.tts_engine.runAndWait()

            self.status.setText(
                "Speech playback completed."
            )

        except Exception as error:

            self.status.setText(
                f"Speech error: {error}"
            )

    # =========================================================
    # CLOSE APPLICATION
    # =========================================================

    def closeEvent(self, event):

        self.timer.stop()

        if self.camera is not None:

            self.camera.release()
            self.camera = None

        self.engine.close()

        if self.tts_engine is not None:

            try:
                self.tts_engine.stop()
            except Exception:
                pass

        event.accept()


# =============================================================
# RUN APPLICATION
# =============================================================

if __name__ == "__main__":

    app = QApplication(sys.argv)

    try:

        window = SignLanguageTranslator()
        window.show()

        sys.exit(app.exec())

    except Exception as error:

        QMessageBox.critical(
            None,
            "Startup Error",
            str(error)
        )

        raise
