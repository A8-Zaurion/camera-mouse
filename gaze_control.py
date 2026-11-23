"""Standalone webcam eye-gaze mouse control (Vision Pro style: look + pinch).

Press C to calibrate (look at 9 dots, press SPACE on each). After calibration
your gaze moves the cursor; pinch thumb+index to click where you look.
This program is independent from hand_control.py.

Keys: SPACE enable/disable control, C calibrate, Q/ESC quit.
Emergency stop: flick the real mouse to the top-left screen corner.
"""
import argparse
import json
import math
import os
import sys
import time

import cv2
import mediapipe as mp
import numpy as np
import pyautogui

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0

SCREEN_W, SCREEN_H = pyautogui.size()
HERE = os.path.dirname(os.path.abspath(__file__))
CALIB_FILE = os.path.join(HERE, "gaze_calib.json")
CALIB_PTS = [(fx, fy) for fy in (0.08, 0.5, 0.92) for fx in (0.08, 0.5, 0.92)]


class OneEuro:
    def __init__(self, mincutoff=1.0, beta=0.007, dcutoff=1.0):
        self.mincutoff = mincutoff
        self.beta = beta
        self.dcutoff = dcutoff
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None

    @staticmethod
    def _alpha(cutoff, freq):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau * freq)

    def __call__(self, x, t):
        if self.t_prev is None:
            self.x_prev, self.t_prev = x, t
            return x
        freq = 1.0 / max(t - self.t_prev, 1e-6)
        dx = (x - self.x_prev) * freq
        a_d = self._alpha(self.dcutoff, freq)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        a = self._alpha(self.mincutoff + self.beta * abs(dx_hat), freq)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat


class Filter2D:
    def __init__(self, mincutoff, beta):
        self.fx = OneEuro(mincutoff=mincutoff, beta=beta)
        self.fy = OneEuro(mincutoff=mincutoff, beta=beta)

    def __call__(self, x, y, t):
        return self.fx(x, t), self.fy(y, t)


def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def clamp_screen(x, y):
    return min(max(x, 1), SCREEN_W - 2), min(max(y, 1), SCREEN_H - 2)


def put_text(img, text, org, color=(255, 255, 255), scale=0.55, thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


class GazeTracker:
    def __init__(self):
        self.mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1, refine_landmarks=True,
            min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.coeffs = None
        self.scale = (1.0, 1.0)
        self.history = []
        self.last_iris = None
        self.filt = Filter2D(mincutoff=0.5, beta=0.004)
        self.cursor = (SCREEN_W / 2, SCREEN_H / 2)
        self._load()

    def _load(self):
        if not os.path.exists(CALIB_FILE):
            return
        try:
            with open(CALIB_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.coeffs = np.array(data["coeffs"])
            ow, oh = data["screen"]
            self.scale = (SCREEN_W / ow, SCREEN_H / oh)
        except (OSError, ValueError, KeyError):
            self.coeffs = None

    def ratios(self, rgb):
        res = self.mesh.process(rgb)
        if not res.multi_face_landmarks:
            self.last_iris = None
            return None
        lm = res.multi_face_landmarks[0].landmark

        def eye(iris, c1, c2, top, bot):
            gx = (lm[iris].x - lm[c1].x) / (lm[c2].x - lm[c1].x + 1e-9)
            gy = (lm[iris].y - lm[top].y) / (lm[bot].y - lm[top].y + 1e-9)
            return gx, gy

        ax, ay = eye(468, 33, 133, 159, 145)
        bx, by = eye(473, 362, 263, 386, 374)
        g = ((ax + bx) / 2, (ay + by) / 2)
        self.history.append(g)
        if len(self.history) > 30:
            self.history.pop(0)
        h, w = rgb.shape[:2]
        self.last_iris = [(int(lm[468].x * w), int(lm[468].y * h)),
                          (int(lm[473].x * w), int(lm[473].y * h))]
        return g

    def to_screen(self, g):
        if self.coeffs is None:
            return None
        gx, gy = g
        f = np.array([1, gx, gy, gx * gx, gx * gy, gy * gy])
        sx = float(self.coeffs[0] @ f) * self.scale[0]
        sy = float(self.coeffs[1] @ f) * self.scale[1]
        return clamp_screen(sx, sy)

    def update_cursor(self, g, t):
        p = self.to_screen(g)
        if p is None:
            return None
        self.cursor = self.filt(p[0], p[1], t)
        return self.cursor

    def fit(self, samples):
        a = np.array([[1, gx, gy, gx * gx, gx * gy, gy * gy] for gx, gy, _, _ in samples])
        bx = np.array([s[2] for s in samples])
        by = np.array([s[3] for s in samples])
        cx, *_ = np.linalg.lstsq(a, bx, rcond=None)
        cy, *_ = np.linalg.lstsq(a, by, rcond=None)
        self.coeffs = np.array([cx, cy])
        self.scale = (1.0, 1.0)
        with open(CALIB_FILE, "w", encoding="utf-8") as f:
            json.dump({"coeffs": self.coeffs.tolist(), "screen": [SCREEN_W, SCREEN_H]}, f)


def main():
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetConsoleOutputCP(65001)
            sys.stdout.reconfigure(encoding="utf-8")
            sys.stderr.reconfigure(encoding="utf-8")
        except (AttributeError, OSError):
            pass

    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--no-control", action="store_true")
    ap.add_argument("--frames", type=int, default=0)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        print("无法打开摄像头。请检查是否被其他程序占用，或试试 --camera 1")
        return
    for _ in range(5):
        cap.read()

    hands = mp.solutions.hands.Hands(
        max_num_hands=1, model_complexity=0,
        min_detection_confidence=0.6, min_tracking_confidence=0.5)
    gaze = GazeTracker()

    enabled = False
    gaze_pinch = False
    calib_idx = -1
    calib_samples = []
    fps = 0.0
    t_prev = time.time()
    n = 0
    read_fails = 0

    print("=== 眼动控制（独立程序）===")
    print("先按 C 校准：盯住9个白点依次按空格（头别动）")
    print("校准后按 空格 开启控制；眼睛看哪光标到哪，拇指+食指捏合=点击")
    print("鼠标甩到屏幕左上角 = 紧急停止；Q 退出")
    if args.no_control:
        print("[演示模式] 不会真的控制鼠标")
    if gaze.coeffs is not None:
        print("已检测到上次校准，可直接按空格使用；重新校准按 C")

    cv2.namedWindow("Gaze Control", cv2.WINDOW_NORMAL)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                read_fails += 1
                if read_fails > 30:
                    print("摄像头读取失败")
                    break
                continue
            read_fails = 0
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            t = time.time()
            fps = 0.9 * fps + 0.1 / max(t - t_prev, 1e-6)
            t_prev = t
            n += 1

            hres = hands.process(rgb)
            g = gaze.ratios(rgb)
            lm = hres.multi_hand_landmarks[0].landmark if hres.multi_hand_landmarks else None
            control = enabled and not args.no_control and calib_idx < 0

            if calib_idx >= 0:
                canvas = np.zeros((SCREEN_H, SCREEN_W, 3), np.uint8)
                fx, fy = CALIB_PTS[calib_idx]
                px, py = int(fx * SCREEN_W), int(fy * SCREEN_H)
                cv2.circle(canvas, (px, py), 18, (255, 255, 255), -1)
                cv2.circle(canvas, (px, py), 4, (0, 0, 255), -1)
                put_text(canvas, f"Point {calib_idx + 1}/9: LOOK at the dot, then press SPACE",
                         (40, 60), (0, 255, 255), 1.0, 2)
                put_text(canvas, "Keep your head still. ESC to cancel.", (40, 110), (200, 200, 200), 0.8)
                if g is None:
                    put_text(canvas, "Face not detected!", (40, 160), (0, 0, 255), 0.9, 2)
                cv2.imshow("Calibration", canvas)
            else:
                p = gaze.update_cursor(g, t) if g is not None else None
                if p is not None and control:
                    pyautogui.moveTo(*p, _pause=False)
                if lm is not None:
                    r = dist(lm[4], lm[8]) / max(dist(lm[0], lm[9]), 1e-6)
                    if not gaze_pinch and r < 0.30:
                        gaze_pinch = True
                        if control:
                            pyautogui.mouseDown(_pause=False)
                    elif gaze_pinch and r > 0.46:
                        gaze_pinch = False
                        if control:
                            pyautogui.mouseUp(_pause=False)

                view = frame.copy()
                if gaze.last_iris:
                    for pt in gaze.last_iris:
                        cv2.circle(view, pt, 3, (0, 255, 255), -1)
                if gaze.coeffs is not None:
                    cx = int(gaze.cursor[0] / SCREEN_W * view.shape[1])
                    cy = int(gaze.cursor[1] / SCREEN_H * view.shape[0])
                    cv2.drawMarker(view, (cx, cy), (0, 255, 0), cv2.MARKER_CROSS, 24, 2)
                if gaze.coeffs is None:
                    state = "press C to calibrate"
                else:
                    state = "PINCH!" if gaze_pinch else "LOOK + pinch to click"
                status = [
                    f"GAZE CONTROL   FPS: {fps:.0f}",
                    f"CONTROL: {'ON' if enabled else 'OFF (press SPACE)'}" + ("  [DEMO]" if args.no_control else ""),
                    f"STATE: {state}",
                ]
                cv2.rectangle(view, (0, 0), (view.shape[1], 78), (0, 0, 0), -1)
                for i, line in enumerate(status):
                    put_text(view, line, (10, 22 + i * 24),
                             (0, 255, 0) if enabled else (0, 200, 255), 0.6)
                put_text(view, "C:calibrate  SPACE:on/off  Q:quit  |  look + pinch = click",
                         (10, view.shape[0] - 12), (255, 255, 255), 0.5)
                cv2.imshow("Gaze Control", view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                if calib_idx >= 0 and key == 27:
                    calib_idx = -1
                    cv2.destroyWindow("Calibration")
                else:
                    break
            elif key == ord(" "):
                if calib_idx >= 0:
                    if g is not None and len(gaze.history) >= 10:
                        mg = np.array(gaze.history[-20:]).mean(axis=0)
                        fx, fy = CALIB_PTS[calib_idx]
                        calib_samples.append((mg[0], mg[1], fx * SCREEN_W, fy * SCREEN_H))
                        gaze.history.clear()
                        calib_idx += 1
                        if calib_idx >= len(CALIB_PTS):
                            gaze.fit(calib_samples)
                            calib_idx = -1
                            cv2.destroyWindow("Calibration")
                            print("眼动校准完成，已保存到 gaze_calib.json")
                    else:
                        print("请正对摄像头，盯住白点约1秒后再按空格")
                else:
                    enabled = not enabled
                    if not enabled:
                        gaze_pinch = False
                        if not args.no_control:
                            pyautogui.mouseUp(_pause=False)
                    print("控制已开启" if enabled else "控制已暂停")
            elif key == ord("c") and calib_idx < 0:
                gaze_pinch = False
                if control:
                    pyautogui.mouseUp(_pause=False)
                calib_idx = 0
                calib_samples = []
                gaze.history.clear()
                cv2.namedWindow("Calibration", cv2.WINDOW_NORMAL)
                cv2.setWindowProperty("Calibration", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                print("校准开始：盯住白点，按空格记录，共9个点")

            if args.frames and n >= args.frames:
                break
    except pyautogui.FailSafeException:
        print("触发紧急停止（鼠标被甩到屏幕角落），已退出控制")
    finally:
        if not args.no_control:
            pyautogui.mouseUp(_pause=False)
        cap.release()
        cv2.destroyAllWindows()
        print("已退出")


if __name__ == "__main__":
    main()