"""The window: your picture with the tracking drawn on, the robot beside it, and what to do next."""

from __future__ import annotations

import math

import cv2
import numpy as np

from .control import Controller, Step
from .tracking import BONES, POSE_ARM, Seen

TITLE = "SO-101 webcam teleop"
W, H = 960, 540          # your picture
SIDE = 340               # the robot panel
TOP, BOTTOM = 58, 34     # the message bar and the key reminder
KEYS = "C centre   R fit my reach   SPACE start/pause   M mirror   1-6 reverse   +/- scale   V camera   Q quit"

GREEN, AMBER, RED, BLUE, GREY = (96, 190, 60), (30, 165, 245), (60, 60, 225), (225, 140, 40), (120, 120, 120)
DARK, PAPER, INK = (36, 33, 30), (246, 242, 238), (50, 46, 42)


def text(image, words: str, at: tuple[int, int], size: float = 0.5, colour=(255, 255, 255), weight: int = 1) -> None:
    cv2.putText(image, words, at, cv2.FONT_HERSHEY_SIMPLEX, size, colour, weight, cv2.LINE_AA)


def fitted(words: str, width: int, size: float, weight: int = 1) -> float:
    """The largest size up to `size` at which the words fit the width."""
    w = cv2.getTextSize(words, cv2.FONT_HERSHEY_SIMPLEX, size, weight)[0][0]
    return size if w <= width else size * width / w


def draw_you(picture: np.ndarray, seen: Seen | None, hand: int | None, mode: str, side: str) -> np.ndarray:
    """Your picture as in a mirror, with your arm and hand marked."""
    view = cv2.resize(picture, (W, H))
    at = lambda p: (int(p[0] * W), int(p[1] * H))  # noqa: E731
    if seen is not None:
        if mode != "hand" and seen.pose_image is not None:
            points = [at(seen.pose_image[i]) for i in POSE_ARM[side]]
            sure = [seen.pose_image[i][3] >= 0.5 for i in POSE_ARM[side]]
            for a, b in ((0, 1), (1, 2)):
                if sure[a] and sure[b]:
                    cv2.line(view, points[a], points[b], (255, 160, 0), 6, cv2.LINE_AA)
            for p, ok in zip(points, sure):
                if ok:
                    cv2.circle(view, p, 8, (255, 255, 255), -1, cv2.LINE_AA)
        if hand is not None:
            points = [at(p) for p in seen.hands_image[hand]]
            for a, b in BONES:
                cv2.line(view, points[a], points[b], (80, 220, 80), 2, cv2.LINE_AA)
            for p in points:
                cv2.circle(view, p, 4, (255, 255, 255), -1, cv2.LINE_AA)
    return cv2.flip(view, 1)


def draw_robot(controller: Controller, raw: dict[str, int], target=None) -> np.ndarray:
    """The robot from the side, and from above, drawn from its joint positions."""
    panel = np.full((H, SIDE, 3), PAPER, np.uint8)
    kin = controller.kin
    q = kin.to_rad(raw)
    flat = q.copy()
    flat[0] = 0.0
    scale, x0, table = 600, 78, 360  # pixels per metre, the base's x, the table's y

    def at(out: float, up: float) -> tuple[int, int]:
        return int(x0 + out * scale), int(table - up * scale)

    text(panel, "robot, from the side", (14, 28), 0.5, INK)
    cv2.rectangle(panel, (0, table), (SIDE, table + 14), (122, 162, 200), -1)
    cv2.rectangle(panel, at(-0.05, 0.06), at(0.05, 0.0), (70, 66, 62), -1)
    frames = kin.frames(flat)
    joints = [(-(f[0, 3] - kin.pan_xy[0]), f[2, 3]) for f in frames]
    chain = [at(*p) for p in joints[:4]]
    for a, b in zip(chain, chain[1:]):
        cv2.line(panel, a, b, (40, 165, 245), 18, cv2.LINE_AA)
    wrist, tip = np.array(joints[3]), np.array(joints[-1])
    along = (tip - wrist) / max(float(np.linalg.norm(tip - wrist)), 1e-6)
    across = np.array([-along[1], along[0]])
    grip = controller.calibration.joints["gripper"]
    opened = min(1.0, max(0.0, (raw["gripper"] - grip.low) / (grip.high - grip.low)))
    palm = wrist + along * 0.05
    cv2.line(panel, at(*wrist), at(*palm), (40, 165, 245), 16, cv2.LINE_AA)
    for s in (-1, 1):
        cv2.line(panel, at(*(palm + across * s * 0.012)), at(*(tip + across * s * (0.003 + 0.05 * opened))), INK, 6,
                 cv2.LINE_AA)
    for p in chain:
        cv2.circle(panel, p, 7, INK, -1, cv2.LINE_AA)
    if target is not None:
        x, y = at(math.hypot(target[0] - kin.pan_xy[0], target[1] - kin.pan_xy[1]), target[2])
        cv2.drawMarker(panel, (x, y), RED, cv2.MARKER_TILTED_CROSS, 18, 3, cv2.LINE_AA)
        text(panel, "x  your fingertips", (14, 50), 0.45, RED)

    text(panel, "from above", (14, table + 42), 0.5, INK)
    centre = (SIDE // 2, H - 22)
    tip = kin.tip_and_dir(q)[0]  # forward is -x, the robot's right is +y
    end = (int(centre[0] + (tip[1] - kin.pan_xy[1]) * 330), int(centre[1] + (tip[0] - kin.pan_xy[0]) * 330))
    cv2.line(panel, centre, end, (40, 165, 245), 12, cv2.LINE_AA)
    cv2.circle(panel, centre, 14, (70, 66, 62), -1, cv2.LINE_AA)
    return panel


def compose(you: np.ndarray, robot: np.ndarray, message: str, colour, details: str, note: str = "") -> np.ndarray:
    canvas = np.full((TOP + H + BOTTOM, W + SIDE, 3), DARK, np.uint8)
    canvas[TOP:TOP + H, :W], canvas[TOP:TOP + H, W:] = you, robot
    canvas[:TOP] = colour
    size = fitted(message, W + SIDE - 40, 0.95, 2)
    text(canvas, message, (20, 38), size, (255, 255, 255), 2)
    if note:
        cv2.rectangle(canvas, (0, TOP + H - 34), (W, TOP + H), DARK, -1)
        text(canvas, note, (20, TOP + H - 11), fitted(note, W - 40, 0.6), (255, 255, 255))
    text(canvas, KEYS, (20, TOP + H + 22), 0.47, (205, 205, 205))
    width = cv2.getTextSize(details, cv2.FONT_HERSHEY_SIMPLEX, 0.47, 1)[0][0]
    text(canvas, details, (W + SIDE - width - 14, TOP + H + 22), 0.47, (160, 160, 160))
    return canvas


def message_for(controller: Controller, step: Step | None, now: float, simulated: bool, camera_ok: bool = True):
    """The one thing to do next, and its colour."""
    if not camera_ok:
        return "The camera stopped sending pictures. Robot holding still.", RED
    c = controller
    whole = "hand" if c.mode == "hand" else "shoulder, elbow and hand"
    if c.centre is None:
        need = {"x"} if c.mode == "hand" else {"pan", "pitch"}
        if step is None or step.measured is None or not need <= step.measured.keys():
            return f"Get your {c.side + ' ' if c.mode != 'hand' else ''}{whole} into the picture", AMBER
        return "Hold a comfortable pose, hand in front of you, and press C", BLUE
    if c.sweep_ends is not None:
        return (f"{max(0.0, c.sweep_ends - now):.0f} s: reach far, near, left, right, high, low. Pinch shut, open wide.", BLUE)
    if not c.live:
        if c.range is None:
            return "Press R to fit your reach (10 s), or SPACE to start", BLUE
        return "Paused. SPACE to start following", BLUE
    if step is None or not step.seen:
        return "Can't see you: holding still", RED
    return "Following you" + (" (simulated robot)" if simulated else "") + ". SPACE to pause", GREEN


class Window:
    def __init__(self):
        try:
            cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(TITLE, W + SIDE, TOP + H + BOTTOM)
        except cv2.error as e:
            raise RuntimeError(
                "OpenCV can't open a window here. If this Python also has opencv-python-headless (LeRobot installs it), "
                "install so101-hand-teleop on its own instead: uv tool install ... (see the README).") from e
        self.shown = 0

    def show(self, canvas: np.ndarray) -> str | None:
        """Show a picture; returns the key pressed since the last one, if any."""
        cv2.imshow(TITLE, canvas)
        key = cv2.waitKey(1) & 0xFF
        self.shown += 1
        return None if key == 0xFF else "escape" if key == 27 else chr(key).lower()

    @property
    def closed(self) -> bool:
        """The window's own close button was clicked."""
        if self.shown < 5:
            return False
        try:
            return cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1
        except cv2.error:
            return True

    def close(self) -> None:
        cv2.destroyAllWindows()
        for _ in range(4):  # macOS only takes the window away once its events have been handled
            cv2.waitKey(1)
