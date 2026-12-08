import json
import math
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

BASE_DIR = Path(__file__).parent
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
MODEL_PATH = BASE_DIR / "pose_landmarker_lite.task"
CALIBRATION_FILE = BASE_DIR / "calibracao.json"
LOG_DIR = BASE_DIR / "sessoes"

CAMERA_INDEX = 0
MIN_VISIBILITY = 0.5
SMOOTHING = 0.3
CALIBRATION_TIME = 3.0
MIN_SAMPLES = 15
ALERT_DELAY = 10.0
RECOVERY_TIME = 1.5
REPEAT_INTERVAL = 20.0

METRICS = {
    "inclinacao_ombros": ("abs", 5.0, "Ombros", "Nivele os ombros"),
    "inclinacao_cabeca": ("abs", 8.0, "Cabeca (lado)", "Endireite a cabeca"),
    "altura_cabeca": ("queda", 0.15, "Altura cabeca", "Levante a cabeca / endireite as costas"),
}

EAR_L, EAR_R, SHOULDER_L, SHOULDER_R = 7, 8, 11, 12

GREEN, RED, YELLOW = (0, 200, 0), (0, 0, 230), (0, 200, 230)
GRAY, WHITE, ORANGE = (150, 150, 150), (255, 255, 255), (0, 140, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def load_model():
    if not MODEL_PATH.exists():
        print("Baixando modelo de pose...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )
    return vision.PoseLandmarker.create_from_options(options)


def get_points(landmarks, w, h):
    ids = (EAR_L, EAR_R, SHOULDER_L, SHOULDER_R)
    if any(landmarks[i].visibility < MIN_VISIBILITY for i in ids):
        return None
    return [np.array([landmarks[i].x * w, landmarks[i].y * h]) for i in ids]


def angle(p1, p2):
    return math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0]))


def compute_metrics(points):
    ear_l, ear_r, sh_l, sh_r = points
    width = np.linalg.norm(sh_l - sh_r)
    if width < 1:
        return None
    ear_y = (ear_l[1] + ear_r[1]) / 2
    shoulder_y = (sh_l[1] + sh_r[1]) / 2
    return {
        "inclinacao_ombros": angle(sh_r, sh_l),
        "inclinacao_cabeca": angle(ear_r, ear_l),
        "altura_cabeca": float((shoulder_y - ear_y) / width),
    }


def smooth(previous, current):
    if previous is None or current is None:
        return current
    return {k: SMOOTHING * v + (1 - SMOOTHING) * previous[k] for k, v in current.items()}


def classify(metrics, reference):
    result = {}
    for name, (kind, tol, _, _) in METRICS.items():
        if kind == "abs":
            dev = metrics[name] - reference[name]
            result[name] = (dev, abs(dev) <= tol)
        else:
            dev = (metrics[name] - reference[name]) / reference[name]
            result[name] = (dev, dev >= -tol)
    return result


def load_reference():
    try:
        data = json.loads(CALIBRATION_FILE.read_text(encoding="utf-8"))
        return data if set(data) == set(METRICS) else None
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def save_reference(reference):
    CALIBRATION_FILE.write_text(json.dumps(reference, indent=2), encoding="utf-8")


class Calibration:
    def __init__(self):
        self.start = None
        self.samples = []

    def begin(self, now):
        self.start = now
        self.samples = []

    def progress(self, now):
        return min((now - self.start) / CALIBRATION_TIME, 1.0)

    def add(self, metrics, now):
        if metrics is not None:
            self.samples.append(metrics)
        if now - self.start < CALIBRATION_TIME:
            return None
        self.start = None
        if len(self.samples) < MIN_SAMPLES:
            return "falhou"
        return {k: float(np.median([s[k] for s in self.samples])) for k in METRICS}


class Alert:
    def __init__(self):
        self.delay = ALERT_DELAY
        self.state = "suspenso"
        self.bad_since = None
        self.good_since = None
        self.last_sound = None
        self.count = 0

    def elapsed(self, now):
        return now - self.bad_since if self.bad_since is not None else 0.0

    def reset(self, state):
        self.state = state
        self.bad_since = None
        self.good_since = None

    def update(self, bad, now):
        if bad is None:
            self.reset("suspenso")
            return False

        if bad:
            self.good_since = None
            if self.bad_since is None:
                self.bad_since = now
            if self.elapsed(now) < self.delay:
                self.state = "desvio"
                return False
            if self.state != "alerta":
                self.state = "alerta"
                self.count += 1
            elif now - self.last_sound < REPEAT_INTERVAL:
                return False
            self.last_sound = now
            return True

        if self.bad_since is None:
            self.state = "ok"
        else:
            if self.good_since is None:
                self.good_since = now
            if now - self.good_since >= RECOVERY_TIME:
                self.reset("ok")
        return False


def beep():
    def play():
        try:
            import winsound
            winsound.Beep(880, 250)
            winsound.Beep(660, 350)
        except ImportError:
            print("\a", end="", flush=True)
    threading.Thread(target=play, daemon=True).start()


def format_status(status):
    parts = []
    for name, (dev, good) in status.items():
        kind, _, label, _ = METRICS[name]
        value = f"{dev * 100:+.1f}%" if kind == "queda" else f"{dev:+.1f} graus"
        parts.append(f"{label}: {value}{'' if good else ' (AJUSTE)'}")
    return " | ".join(parts)


def format_duration(seconds):
    seconds = int(seconds)
    return f"{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


class SessionLog:
    STATES = {"ok": "Postura OK", "desvio": "Ma postura detectada", "alerta": "ALERTA",
              "suspenso": "Monitoramento suspenso"}

    def __init__(self, delay):
        LOG_DIR.mkdir(exist_ok=True)
        self.start = datetime.now()
        self.path = LOG_DIR / f"sessao_{self.start:%Y-%m-%d_%H-%M-%S}.txt"
        self.file = self.path.open("w", encoding="utf-8")
        self.durations = dict.fromkeys(self.STATES, 0.0)
        self.bad_start = None
        tolerances = ", ".join(
            f"{label} {tol * 100:.0f}%" if kind == "queda" else f"{label} {tol:.0f} graus"
            for kind, tol, label, _ in METRICS.values()
        )
        self.write("REGISTRO DE SESSAO - MONITOR POSTURAL")
        self.write(f"Inicio: {self.start:%d/%m/%Y %H:%M:%S}")
        self.write(f"Tolerancias: {tolerances}")
        self.write(f"Tempo ate o alerta: {delay:.0f}s")
        self.write("-" * 90)

    def write(self, line):
        self.file.write(line + "\n")
        self.file.flush()

    def event(self, msg, status=None):
        line = f"{datetime.now():%H:%M:%S}  {msg}"
        self.write(f"{line:<52}{format_status(status)}" if status else line)

    def change(self, state, status):
        now = datetime.now()
        msg = self.STATES[state]
        if state == "desvio" and self.bad_start is None:
            self.bad_start = now
        elif state == "alerta" and self.bad_start is not None:
            msg += f" ({(now - self.bad_start).seconds}s em ma postura)"
        elif state == "ok" and self.bad_start is not None:
            msg = f"Postura corrigida ({(now - self.bad_start).seconds}s em ma postura)"
        if state in ("ok", "suspenso"):
            self.bad_start = None
        self.event(msg, status)

    def tick(self, state, dt):
        self.durations[state] += dt

    def close(self, alert_count):
        end = datetime.now()
        total = (end - self.start).total_seconds()
        monitored = sum(self.durations[s] for s in ("ok", "desvio", "alerta"))
        self.write("-" * 90)
        self.write(f"Fim: {end:%d/%m/%Y %H:%M:%S}")
        self.write(f"Duracao total: {format_duration(total)}")
        self.write(f"Tempo monitorado: {format_duration(monitored)}")
        self.write("Tempo por estado (% do tempo monitorado):")
        for state in ("ok", "desvio", "alerta"):
            pct = self.durations[state] / monitored * 100 if monitored else 0
            self.write(f"  {self.STATES[state]:<24}{format_duration(self.durations[state])}  ({pct:.1f}%)")
        self.write(f"Tempo suspenso/calibrando: {format_duration(self.durations['suspenso'])}")
        self.write(f"Alertas emitidos: {alert_count}")
        self.file.close()


def text(frame, msg, pos, color=WHITE, scale=0.65):
    cv2.putText(frame, msg, pos, FONT, scale, (0, 0, 0), 4)
    cv2.putText(frame, msg, pos, FONT, scale, color, 2)


def bar(frame, msg, color, progress=1.0):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, h - 50), (w, h), (60, 60, 60), -1)
    cv2.rectangle(frame, (0, h - 50), (int(w * progress), h), color, -1)
    text(frame, msg, (15, h - 17))


def draw_skeleton(frame, points):
    ear_l, ear_r, sh_l, sh_r = [tuple(p.astype(int)) for p in points]
    for a, b in ((ear_l, sh_l), (ear_r, sh_r), (sh_l, sh_r)):
        cv2.line(frame, a, b, (255, 200, 0), 2)
    for p in (ear_l, ear_r, sh_l, sh_r):
        cv2.circle(frame, p, 5, (0, 255, 0), -1)


def draw_status(frame, status):
    for i, (name, (dev, good)) in enumerate(status.items()):
        kind, _, label, _ = METRICS[name]
        value = f"{dev * 100:+.1f}%" if kind == "queda" else f"{dev:+.1f} graus"
        text(frame, f"{label}: {value}  {'OK' if good else 'AJUSTE'}", (10, 30 + 30 * i), GREEN if good else RED)


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise SystemExit("Nao foi possivel abrir a webcam.")

    landmarker = load_model()
    reference = load_reference()
    calibration = Calibration()
    alert = Alert()
    log = SessionLog(alert.delay)
    metrics = None
    sound = True
    message, message_until = "", 0.0
    start = previous = time.perf_counter()
    last_ts = -1

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            now = time.perf_counter()
            state_before = alert.state
            status = None

            last_ts = max(int((now - start) * 1000), last_ts + 1)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            result = landmarker.detect_for_video(image, last_ts)

            raw = None
            if result.pose_landmarks:
                points = get_points(result.pose_landmarks[0], w, h)
                if points is not None:
                    draw_skeleton(frame, points)
                    raw = compute_metrics(points)
            metrics = smooth(metrics, raw)

            if calibration.start is not None:
                alert.update(None, now)
                outcome = calibration.add(raw, now)
                if outcome is None:
                    p = calibration.progress(now)
                    bar(frame, f"Calibrando... mantenha a postura correta ({p:.0%})", YELLOW, p)
                elif outcome == "falhou":
                    message, message_until = "Calibracao falhou, fique visivel e tente de novo", now + 3
                    log.event("Calibracao falhou")
                else:
                    reference = outcome
                    save_reference(reference)
                    message, message_until = "Calibracao concluida!", now + 2
                    log.event("Calibracao concluida - referencia: " + ", ".join(
                        f"{METRICS[k][2]} {v:.2f}" for k, v in reference.items()))
            elif reference is None:
                alert.update(None, now)
                bar(frame, "Sem calibracao - sente-se direito e aperte 'c'", YELLOW)
            elif metrics is None:
                alert.update(None, now)
                bar(frame, "Monitoramento suspenso (usuario nao detectado)", GRAY)
            else:
                status = classify(metrics, reference)
                problems = [METRICS[n][3] for n, (_, good) in status.items() if not good]
                draw_status(frame, status)

                was_alert = alert.state == "alerta"
                if alert.update(bool(problems), now) and sound:
                    beep()
                if was_alert and alert.state == "ok":
                    message, message_until = "Postura corrigida!", now + 2

                msg = " | ".join(problems)
                if alert.state == "alerta":
                    if int(now * 3) % 2 == 0:
                        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), RED, 12)
                    bar(frame, f"ALERTA: {msg}" if problems else "Corrigindo... mantenha a postura", RED)
                elif alert.state == "desvio":
                    elapsed = alert.elapsed(now)
                    bar(frame, f"{msg or 'Corrigindo...'} ({elapsed:.0f}s/{alert.delay:.0f}s)", ORANGE,
                        min(elapsed / alert.delay, 1.0))
                else:
                    bar(frame, "Postura OK", GREEN)

            if alert.state != state_before:
                log.change(alert.state, status)
            log.tick(alert.state, now - previous)
            previous = now

            if now < message_until:
                text(frame, message, (10, h - 70), YELLOW)
            text(frame, f"Alertas: {alert.count}  |  Atraso: {alert.delay:.0f}s  |  Som: {'on' if sound else 'off'}",
                 (10, 125), WHITE, 0.55)
            text(frame, "c: calibrar  +/-: atraso  m: som  q: sair", (10, 150), WHITE, 0.5)

            cv2.imshow("Monitor Postural", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c") and calibration.start is None:
                calibration.begin(now)
                log.event("Calibracao iniciada")
            elif key in (ord("+"), ord("="), ord("-")):
                step = -5 if key == ord("-") else 5
                alert.delay = min(max(alert.delay + step, 5), 60)
                log.event(f"Tempo ate o alerta alterado para {alert.delay:.0f}s")
            elif key == ord("m"):
                sound = not sound
    finally:
        log.close(alert.count)
        landmarker.close()
        cap.release()
        cv2.destroyAllWindows()
        print(f"Sessao salva em {log.path}")


if __name__ == "__main__":
    main()
