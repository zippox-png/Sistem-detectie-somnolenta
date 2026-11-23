import time
import cv2

from src.capture.camera import Camera
from src.features.extractor import FeatureExtractor
from src.landmarks.face_detector import FaceDetector
from src.scoring.attention import ATENT, PERICOL, SCAZUTA, AttentionScorer
from src.scoring.rules import RuleEngine
from src.alerts.alerts import AlertManager
from src.alerts.overlay import draw_alert_overlay
from src.alerts.sound import SoundPlayer

FONT = cv2.FONT_HERSHEY_SIMPLEX
BAND_COLORS = {ATENT: (0, 200, 0), SCAZUTA: (0, 165, 255), PERICOL: (0, 0, 255)}
STATE_COLORS = {"VIGILENT": (0, 200, 0), "OBOSIT": (0, 165, 255), "SOMNOLENT": (0, 0, 255)}
WINDOW = "Detectie somnolenta"
WINDOW_SIZE = (960, 720)


def create_window():
    # WINDOW_NORMAL: fereastra se poate redimensiona / maximiza, iar imaginea se scaleaza
    # KEEPRATIO: pastreaza proportiile imaginii (fara deformare)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(WINDOW, *WINDOW_SIZE)


def window_closed():
    """True daca utilizatorul a inchis fereastra din X."""
    try:
        return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def toggle_fullscreen():
    full = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN) == cv2.WINDOW_FULLSCREEN
    if full:
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, *WINDOW_SIZE)  # altfel Windows o lasa foarte mica
    else:
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)


def draw_landmarks(frame, landmarks):
    h, w = frame.shape[:2]
    points = (landmarks[:, :2] * [w, h]).astype(int)
    for x, y in points:
        cv2.circle(frame, (int(x), int(y)), 1, (0, 255, 0), -1)


def fmt(value, spec=".2f"):
    return "-" if value is None else format(value, spec)


def draw_features(frame, f):
    lines = [
        f"EAR: {fmt(f['ear'])}  (prag {f['ear_threshold']:.3f})",
        f"MAR: {fmt(f['mar'])}",
        f"Pitch/Yaw/Roll: {fmt(f['pitch'], '.0f')} / {fmt(f['yaw'], '.0f')} / {fmt(f['roll'], '.0f')}",
        f"Relativ la calibrare: pitch {fmt(f['pitch_rel'], '+.0f')} / yaw {fmt(f['yaw_rel'], '+.0f')}",
        f"PERCLOS: {f['perclos'] * 100:.1f}%",
        f"Clipiri/min: {f['blink_rate']:.1f}  durata: {f['blink_mean_duration'] * 1000:.0f} ms",
        f"Cascaturi (5 min): {f['yawn_count']}",
    ]
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (10, 60 + 22 * i), FONT, 0.55, (0, 0, 0), 1)

    h, w = frame.shape[:2]
    if f["calibrating"]:
        cv2.putText(frame, "Calibrare: priveste inainte", (10, h - 40), FONT, 0.6, (0, 200, 255), 2)
        cv2.rectangle(frame, (10, h - 25), (10 + int((w - 20) * f["calibration_progress"]), h - 10),
                      (0, 200, 255), -1)
    elif f["yawning"]:
        cv2.putText(frame, "CASCAT", (w - 180, 30), FONT, 0.7, (0, 165, 255), 2)
    elif f["eyes_closed"]:
        cv2.putText(frame, "OCHI INCHISI", (w - 180, 30), FONT, 0.7, (0, 0, 255), 2)


def draw_decision(frame, d):
    h, w = frame.shape[:2]
    if d["state"] is not None:
        color = STATE_COLORS[d["state"]]
        cv2.putText(frame, d["state"], (w - 200, h - 50), FONT, 0.9, color, 2)
        if d["reasons"]:
            cv2.putText(frame, ", ".join(d["reasons"]), (w - 330, h - 25), FONT, 0.45, color, 1)
    if d["distracted"]:
        cv2.putText(frame, f"DISTRAS: {d['distraction_reason']}", (10, 240), FONT, 0.6, (0, 0, 255), 2)
    elif d["looking_away"]:
        cv2.putText(frame, f"{d['looking_away']} ({d['looking_away_s']:.1f} s)", (10, 240),
                    FONT, 0.55, (0, 200, 255), 1)


def draw_score(frame, a):
    if a["score"] is None:
        return
    h, w = frame.shape[:2]
    color = BAND_COLORS[a["band"]]
    cv2.putText(frame, f"Atentie: {a['score']:.0f}", (w - 200, h - 90), FONT, 0.8, color, 2)
    # bara 0-100
    x0, y0, bw = w - 200, h - 80, 180
    cv2.rectangle(frame, (x0, y0), (x0 + bw, y0 + 8), (80, 80, 80), -1)
    cv2.rectangle(frame, (x0, y0), (x0 + int(bw * a["score"] / 100), y0 + 8), color, -1)
    # cate puncte pierde scorul din cauza fiecarui indicator
    lost = a["lost_points"]
    text = (f"-PERCLOS {lost['perclos']:.0f}  -clipiri {lost['blink']:.0f}  "
            f"-cascat {lost['yawn']:.0f}  -cap {lost['head']:.0f}")
    cv2.putText(frame, text, (10, h - 60), FONT, 0.45, (0, 0, 0), 1)


def main():
    detector = FaceDetector()
    prev = time.perf_counter()
    extractor = None
    rules = RuleEngine()
    scorer = AttentionScorer()
    alerts = AlertManager()
    sound = SoundPlayer()  # porneste thread-ul pentru sunete
    create_window()

    with Camera(0) as cam:
        while True:
            frame, ts = cam.read()
            if frame is None:
                break
            if extractor is None:
                h, w = frame.shape[:2]
                extractor = FeatureExtractor(w, h)

            landmarks = detector.detect(frame, ts)
            features = extractor.update(landmarks, ts, detector.last_transform)
            decision = rules.update(features)
            attention = scorer.update(features, decision)
            alert = alerts.update(ts, decision)
            if alert is not None:
                sound.play(alert["type"])  # revine imediat, sunetul merge pe alt thread

            # overlay-ul primul, ca textul sa ramana deasupra lui
            draw_alert_overlay(frame, alerts.active, ts)

            if landmarks is not None:
                draw_landmarks(frame, landmarks)
            else:
                cv2.putText(frame, "Fata nedetectata", (w - 220, 60), FONT, 0.7, (0, 0, 255), 2)
            draw_features(frame, features)
            draw_decision(frame, decision)
            draw_score(frame, attention)
            if sound.muted:
                cv2.putText(frame, "SUNET OPRIT (m)", (10, 270), FONT, 0.55, (0, 0, 255), 2)

            now = time.perf_counter()
            fps = 1.0 / (now - prev)
            prev = now
            cv2.putText(frame, f"FPS: {fps:.0f}", (10, 30), FONT, 0.7, (255, 255, 0), 2)

            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            # X apasat: ies din bucla. Altfel imshow ar crea o fereastra noua, fixa
            if key in (ord("q"), ord("Q"), 27) or window_closed():  # 27 = Esc
                break
            if key in (ord("f"), ord("F")):
                toggle_fullscreen()
            if key in (ord("c"), ord("C")):
                extractor.recalibrate()
                rules.reset()
                scorer.reset()
                alerts.reset()
            if key in (ord("m"), ord("M")):
                sound.toggle_mute()

    if extractor is not None and extractor.calibration is not None:
        print("Calibrare:", extractor.calibration)
    sound.stop()
    detector.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
