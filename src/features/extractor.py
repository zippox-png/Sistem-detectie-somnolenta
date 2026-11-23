from src.features.blink import BlinkDetector
from src.features.calibration import Calibrator
from src.features.ear import compute_ear
from src.features.geometry import to_pixels
from src.features.head_pose import pose_from_mediapipe_matrix
from src.features.mar import compute_mar
from src.features.perclos import Perclos
from src.features.yawn import YawnDetector

DEFAULT_EAR_THRESHOLD = 0.21


class FeatureExtractor:
    """Calculeaza toti indicatorii dintr-un cadru.

    Aceeasi clasa se foloseste pe camera live si pe videoclipurile din dataset:
    primeste landmark-urile normalizate de la FaceDetector (478 x 3, sau None
    daca fata nu e detectata) si timestamp-ul in secunde.

    - ear_threshold=None  -> calibrare automata in primele `calibration_s` secunde
    - ear_threshold=0.2   -> prag fix, fara calibrare
    """

    def __init__(self, width, height, ear_threshold=None, calibration_s=15.0,
                 calibration_closure=0.8, ear_closed=0.10, perclos_window_s=60.0,
                 blink_window_s=60.0, blink_min_frames=2):
        self.width = width
        self.height = height
        self.calibrator = Calibrator(duration_s=calibration_s, closure=calibration_closure,
                                     ear_closed=ear_closed)
        self.calibration = None

        initial = DEFAULT_EAR_THRESHOLD if ear_threshold is None else ear_threshold
        self.blink = BlinkDetector(initial, blink_min_frames, blink_window_s)
        self.perclos = Perclos(window_s=perclos_window_s)
        self.yawn = YawnDetector()

        if ear_threshold is not None:
            self.calibration = {"ear_threshold": float(ear_threshold),
                                "pitch_neutral": 0.0, "yaw_neutral": 0.0}

    @property
    def ear_threshold(self):
        return self.blink.ear_threshold

    @property
    def calibrating(self):
        return self.calibration is None

    def recalibrate(self):
        self.calibrator.reset()
        self.calibration = None

    def update(self, landmarks, timestamp, transform=None):
        features = {
            "timestamp": float(timestamp),
            "face_detected": landmarks is not None,
            "ear": None, "ear_left": None, "ear_right": None,
            "mar": None,
            "pitch": None, "yaw": None, "roll": None,
            "eyes_closed": None,
        }

        if landmarks is not None:
            points = to_pixels(landmarks, self.width, self.height)
            ear, ear_left, ear_right = compute_ear(points)
            features.update(ear=ear, ear_left=ear_left, ear_right=ear_right,
                            mar=compute_mar(points))

            # unghiurile capului vin din matricea MediaPipe (detector.last_transform)
            # fara ea pitch/yaw/roll raman None
            if transform is not None:
                pitch, yaw, roll = pose_from_mediapipe_matrix(transform)
                features.update(pitch=pitch, yaw=yaw, roll=roll)

        finished_yawn = self.yawn.update(features["mar"], timestamp)
        # In timpul unui cascat ochii se ingusteaza / inchid: nu e somn,
        # deci inchiderea ochilor nu se numara (nici la calibrare, clipiri, PERCLOS)
        eyes_suppressed = self.yawn.suppress_eyes(timestamp)
        ear = None if eyes_suppressed else features["ear"]

        if self.calibrating:
            result = self.calibrator.update(ear, timestamp,
                                            features["pitch"], features["yaw"])
            if result is not None:
                self.calibration = result
                self.blink.ear_threshold = result["ear_threshold"]

        finished_blink = self.blink.update(ear, timestamp)
        if ear is not None:
            closed = ear < self.ear_threshold
            features["eyes_closed"] = closed
            self.perclos.update(closed, timestamp)
        elif eyes_suppressed:
            self.perclos.skip(timestamp)

        neutral_pitch = self.calibration["pitch_neutral"] if self.calibration else 0.0
        neutral_yaw = self.calibration["yaw_neutral"] if self.calibration else 0.0

        features.update(
            blink=finished_blink,
            blink_rate=self.blink.blink_rate,
            blink_mean_duration=self.blink.mean_duration,
            closed_duration=self.blink.closed_duration,
            long_closures=len(self.blink.long_closures),
            yawn=finished_yawn,
            yawning=self.yawn.yawning,
            mouth_open=self.yawn.mouth_open,
            yawn_count=self.yawn.count,
            eyes_suppressed=eyes_suppressed,
            perclos=self.perclos.value,
            pitch_rel=None if features["pitch"] is None else features["pitch"] - neutral_pitch,
            yaw_rel=None if features["yaw"] is None else features["yaw"] - neutral_yaw,
            ear_threshold=self.ear_threshold,
            calibrating=self.calibrating,
            calibration_progress=self.calibrator.progress if self.calibrating else 1.0,
        )
        return features
