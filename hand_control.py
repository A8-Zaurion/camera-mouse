"""Hand-only webcam mouse control. Uses ONLY index finger + thumb.

Gestures (middle / ring / pinky are completely ignored):
  index up, thumb tucked        -> move cursor
  thumb + index quick pinch     -> left click
  pinch and move                -> left drag
  pinch and hold still ~0.7s    -> right click
  index + thumb open (L shape)  -> scroll up/down

Keys: SPACE enable/disable control, Q/ESC quit.
Emergency stop: flick the real mouse to the top-left screen corner.
"""
import argparse
import math
import os
import sys
import time

import cv2
import mediapipe as mp
import pyautogui

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0

SCREEN_W, SCREEN_H = pyautogui.size()
ZONE_X0, ZONE_X1 = 0.18, 0.82
ZONE_Y0, ZONE_Y1 = 0.22, 0.78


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
    # never touch (0,0): that corner is pyautogui's emergency-stop trigger
    return min(max(x, 1), SCREEN_W - 2), min(max(y, 1), SCREEN_H - 2)


def zone_to_screen(nx, ny):
    nx = min(max(nx, ZONE_X0), ZONE_X1)
    ny = min(max(ny, ZONE_Y0), ZONE_Y1)
    sx = (nx - ZONE_X0) / (ZONE_X1 - ZONE_X0) * SCREEN_W
    sy = (ny - ZONE_Y0) / (ZONE_Y1 - ZONE_Y0) * SCREEN_H
    return clamp_screen(sx, sy)


def put_text(img, text, org, color=(255, 255, 255), scale=0.55, thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


class HandController:
    DRAG_PX = 14
    RIGHT_DWELL = 0.7

    def __init__(self):
        self.filt = Filter2D(mincutoff=1.1, beta=0.025)
        self.cursor = (SCREEN_W / 2, SCREEN_H / 2)
        self.state = "NO HAND"
        self.pinch_ratio = 1.0
        self.pinching = False
        self.pinch_t0 = 0.0
        self.pinch_anchor = None
        self.pinch_cursor0 = None
        self.dragging = False
        self.right_fired = False
        self.dwell = 0.0
        self.last_scroll_y = None

    def _reset_pinch(self):
        self.pinching = False
        self.dragging = False
        self.right_fired = False
        self.dwell = 0.0

    def release(self, control):
        if self.pinching:
            if control and self.dragging:
                pyautogui.mouseUp(_pause=False)
            self._reset_pinch()

    def update(self, lm, t, control):
        d09 = max(dist(lm[0], lm[9]), 1e-6)
        r = dist(lm[4], lm[8]) / d09
        self.pinch_ratio = r
        i_ext = lm[8].y < lm[6].y - 0.02
        thumb_ext = dist(lm[4], lm[17]) > dist(lm[3], lm[17]) * 1.05

        if not self.pinching and r < 0.30:
            self.pinching = True
            self.pinch_t0 = t
            self.pinch_anchor = ((lm[4].x + lm[8].x) / 2, (lm[4].y + lm[8].y) / 2)
            self.pinch_cursor0 = self.cursor
            self.dragging = False
            self.right_fired = False
            self.dwell = 0.0
        elif self.pinching and r > 0.46:
            if control:
                if self.dragging:
                    pyautogui.mouseUp(_pause=False)
                elif not self.right_fired:
                    pyautogui.click(_pause=False)
            self._reset_pinch()

        if self.pinching:
            mid = ((lm[4].x + lm[8].x) / 2, (lm[4].y + lm[8].y) / 2)
            tx = self.pinch_cursor0[0] + (mid[0] - self.pinch_anchor[0]) * SCREEN_W / (ZONE_X1 - ZONE_X0)
            ty = self.pinch_cursor0[1] + (mid[1] - self.pinch_anchor[1]) * SCREEN_H / (ZONE_Y1 - ZONE_Y0)
            tx, ty = clamp_screen(tx, ty)
            moved = math.hypot(tx - self.pinch_cursor0[0], ty - self.pinch_cursor0[1])
            if not self.dragging and not self.right_fired and moved > self.DRAG_PX:
                self.dragging = True
                if control:
                    pyautogui.mouseDown(_pause=False)
            if self.dragging:
                self.cursor = self.filt(tx, ty, t)
                if control:
                    pyautogui.moveTo(*self.cursor, _pause=False)
                self.state = "DRAG"
            else:
                self.cursor = self.pinch_cursor0
                self.dwell = t - self.pinch_t0
                if not self.right_fired and self.dwell >= self.RIGHT_DWELL:
                    self.right_fired = True
                    if control:
                        pyautogui.rightClick(_pause=False)
                    self.state = "RIGHT CLICK"
                else:
                    pct = min(self.dwell / self.RIGHT_DWELL, 1.0) * 100
                    self.state = f"PINCH hold {pct:.0f}% (still=right)"
            self.last_scroll_y = None
            return

        if i_ext and thumb_ext:
            ny = lm[9].y
            if self.last_scroll_y is not None:
                clicks = int(-(ny - self.last_scroll_y) * 900)
                if clicks and control:
                    pyautogui.scroll(max(-20, min(20, clicks)), _pause=False)
            self.last_scroll_y = ny
            self.state = "SCROLL (L shape)"
            return
        self.last_scroll_y = None

        if i_ext:
            self.cursor = self.filt(*zone_to_screen(lm[8].x, lm[8].y), t)
            if control:
                pyautogui.moveTo(*self.cursor, _pause=False)
            self.state = "MOVE"
            return

        self.state = "IDLE (raise index)"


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
        max_num_hands=1, model_complexity=1,
        min_detection_confidence=0.6, min_tracking_confidence=0.5)
    mp_draw = mp.solutions.drawing_utils
    hand = HandController()

    enabled = False
    fps = 0.0
    t_prev = time.time()
    n = 0
    read_fails = 0

    print("=== 手势控制（只用食指+拇指）===")
    print("先按 空格 开启控制；鼠标甩到屏幕左上角 = 紧急停止；Q 退出")
    print("伸食指=移动 | 快捏快松=左键 | 捏住拖动=拖拽 | 捏住不动0.7秒=右键")
    print("食指+拇指张开成L形上下挥=滚动 | 中指/无名指/小指不影响")
    if args.no_control:
        print("[演示模式] 不会真的控制鼠标")

    cv2.namedWindow("Hand Control", cv2.WINDOW_NORMAL)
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
            lm = hres.multi_hand_landmarks[0].landmark if hres.multi_hand_landmarks else None
            control = enabled and not args.no_control
            if lm is not None:
                hand.update(lm, t, control)
            else:
                hand.release(control)
                hand.state = "NO HAND"

            view = frame.copy()
            if hres.multi_hand_landmarks:
                mp_draw.draw_landmarks(view, hres.multi_hand_landmarks[0],
                                       mp.solutions.hands.HAND_CONNECTIONS)
            if lm is not None:
                cx = int(hand.cursor[0] / SCREEN_W * view.shape[1])
                cy = int(hand.cursor[1] / SCREEN_H * view.shape[0])
                cv2.drawMarker(view, (cx, cy), (0, 255, 0), cv2.MARKER_CROSS, 24, 2)

            status = [
                f"HAND CONTROL   FPS: {fps:.0f}",
                f"CONTROL: {'ON' if enabled else 'OFF (press SPACE)'}" + ("  [DEMO]" if args.no_control else ""),
                f"STATE: {hand.state}",
            ]
            cv2.rectangle(view, (0, 0), (view.shape[1], 78), (0, 0, 0), -1)
            for i, line in enumerate(status):
                put_text(view, line, (10, 22 + i * 24),
                         (0, 255, 0) if enabled else (0, 200, 255), 0.6)
            put_text(view, "index=move  pinch=click  hold-still=right  L-shape=scroll  SPACE:on/off  Q:quit",
                     (10, view.shape[0] - 12), (255, 255, 255), 0.45)
            cv2.imshow("Hand Control", view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord(" "):
                enabled = not enabled
                if not enabled:
                    hand.release(control)
                    if not args.no_control:
                        pyautogui.mouseUp(_pause=False)
                print("控制已开启" if enabled else "控制已暂停")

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