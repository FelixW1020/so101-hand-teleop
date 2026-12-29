"""Makes the pictures of the program in the docs, and the test picture. Nobody is in them: the person is drawn, around
the arm and hand points of a recorded cube pick (tests/data/sessions.json.gz). The window is the program's own, and the
robot in it goes where the program's controller sends it for those points.

    uv run python docs/media/make.py            needs ffmpeg for the GIF
"""

from __future__ import annotations

import gzip
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "tests"))

from test_control import seen_from  # noqa: E402

from so101_teleop import view  # noqa: E402
from so101_teleop.app import simulated_arm  # noqa: E402
from so101_teleop.control import Controller  # noqa: E402
from so101_teleop.settings import DEFAULTS, Settings  # noqa: E402
from so101_teleop.tracking import POSE_ARM, VIEW_H, VIEW_W, Seen, Tracker  # noqa: E402

W, H, S = view.W, view.H, 2  # drawn at twice the size, for smooth edges
WALL, FRAME, DESK = (228, 224, 216), (214, 208, 197), (150, 178, 201)  # blue, green, red
SKIN, SKIN_LINE = (150, 184, 224), (92, 124, 168)
SHIRT, HAIR = (140, 118, 62), (62, 88, 128)
FINGERS = [(1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]
SHOULDER, ELBOW, WRIST = POSE_ARM["right"]


# ---- the person ----
def polygon(img, points, colour) -> None:
    cv2.fillPoly(img, [np.round(np.array(points) * S).astype(np.int32)], colour, cv2.LINE_AA)


def disc(img, at, radius, colour) -> None:
    cv2.circle(img, tuple(int(v) for v in np.round(np.array(at) * S)), int(round(radius * S)), colour, -1, cv2.LINE_AA)


def limb(img, points, widths, colour, line=None, edge=2.0) -> None:
    """A tapered tube through the points, with an outline."""
    for grow, c in ([(edge, line)] if line else []) + [(0.0, colour)]:
        for a, b, ra, rb in zip(points, points[1:], widths, widths[1:]):
            d = b - a
            n = np.array([-d[1], d[0]]) / max(float(np.linalg.norm(d)), 1e-6)
            polygon(img, [a + n * (ra + grow), b + n * (rb + grow), b - n * (rb + grow), a - n * (ra + grow)], c)
            disc(img, a, ra + grow, c)
            disc(img, b, rb + grow, c)


def blob(img, points, colour) -> None:
    """A smooth closed shape through the points."""
    p, out = np.array(points, float), []
    for i in range(len(p)):
        a, b, c, d = p[i - 1], p[i], p[(i + 1) % len(p)], p[(i + 2) % len(p)]
        for t in np.linspace(0, 1, 14, endpoint=False):
            out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3))
    polygon(img, out, colour)


def person(seen: Seen, wide: float) -> np.ndarray:
    """The camera's picture (not mirrored). wide: the distance between the shoulders, as a fraction of the picture."""
    img = np.full((H * S, W * S, 3), WALL, np.uint8)
    cv2.rectangle(img, (int(0.05 * W * S), int(0.07 * H * S)), (int(0.16 * W * S), int(0.36 * H * S)), FRAME, -1)
    at = lambda p: np.array([p[0] * W, p[1] * H])  # noqa: E731
    shoulder, elbow = at(seen.pose_image[SHOULDER]), at(seen.pose_image[ELBOW])
    hand = [at(p) for p in seen.hands_image[0]]
    wide, right, down = wide * W, np.array([1.0, 0.0]), np.array([0.0, 1.0])
    middle = shoulder + right * wide / 2
    head = middle - down * wide * 0.54
    # neck, body, hair, and a head with nothing on it
    limb(img, [middle + down * wide * 0.1, head], [wide * 0.14, wide * 0.13], SKIN, SKIN_LINE)
    neck = middle - down * wide * 0.12
    blob(img, [neck - right * wide * 0.17, shoulder - right * wide * 0.10, shoulder + (-0.16 * wide, 0.25 * wide),
               shoulder + (-0.02 * wide, 1.5 * wide), shoulder + (1.02 * wide, 1.5 * wide), shoulder + (1.16 * wide, 0.25 * wide),
               shoulder + (1.10 * wide, 0.0), neck + right * wide * 0.17, middle + down * wide * 0.02], SHIRT)
    c, a, b = head * S, wide * 0.23 * S, wide * 0.30 * S
    cv2.ellipse(img, (int(c[0]), int(c[1] - b * 0.10)), (int(a * 1.12), int(b * 1.06)), 0, 0, 360, HAIR, -1, cv2.LINE_AA)
    cv2.ellipse(img, (int(c[0]), int(c[1] + b * 0.14)), (int(a), int(b * 0.90)), 0, 0, 360, SKIN, -1, cv2.LINE_AA)
    # arm
    wrist = hand[0]
    limb(img, [elbow + (wrist - elbow) * 0.5, wrist], [wide * 0.085, wide * 0.065], SKIN, SKIN_LINE)
    limb(img, [shoulder + down * wide * 0.06, elbow, elbow + (wrist - elbow) * 0.72], [wide * 0.15, wide * 0.125, wide * 0.098], SHIRT)
    # hand: the palm, then the fingers, the farthest first
    size = max(np.linalg.norm(hand[9] - hand[0]), np.linalg.norm(hand[5] - hand[17]) * 1.05, wide * 0.2)
    r = size * 0.115
    palm = cv2.convexHull(np.array([hand[i] for i in (0, 1, 2, 5, 9, 13, 17)], np.float32))[:, 0]
    for grow, colour in ((r + 2.0, SKIN_LINE), (r, SKIN)):
        cv2.polylines(img, [np.round(palm * S).astype(np.int32)], True, colour, int(2 * grow * S), cv2.LINE_AA)
        polygon(img, palm, colour)
    for f in sorted(FINGERS, key=lambda f: -seen.hands_image[0][f[-1]][2]):
        k = r * {1: 1.12, 17: 0.82}.get(f[0], 1.0)
        limb(img, [hand[i] for i in f], [k * 1.05, k * 0.98, k * 0.9, k * 0.78], SKIN, SKIN_LINE, 1.8)
    polygon(img, palm.mean(0) + (palm - palm.mean(0)) * 0.93, SKIN)  # no seams where the fingers join
    cv2.rectangle(img, (0, int(0.965 * H * S)), (W * S, H * S), DESK, -1)
    return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)


WIDE = 0.33  # between the shoulders, in the recording's own framing. The tracker recognises these proportions best


def framed(seen: Seen, zoom: float, centre: tuple[float, float]) -> Seen:
    """The same pose from nearer or farther away. centre: where the picture's (0.62, 0.5) goes."""
    move = lambda p: [centre[0] + (p[0] - 0.62) * zoom, centre[1] + (p[1] - 0.5) * zoom, *p[2:]]  # noqa: E731
    return seen._replace(pose_image=[move(p) for p in seen.pose_image], hands_image=[[move(p) for p in seen.hands_image[0]]])


GOOD = 0.74, (0.52, 0.44)


def calmer(frames: list[Seen], keep: float = 0.45) -> list[Seen]:
    """Steadier points for the drawing. The robot follows the points as they were."""
    out, pose, hand = [], None, None
    for s in frames:
        p, h = np.array(s.pose_image), np.array(s.hands_image[0])
        pose = p if pose is None else pose + (p - pose) * keep
        hand = h if hand is None else hand + (h - hand) * keep
        out.append(s._replace(pose_image=pose.tolist(), hands_image=[hand.tolist()]))
    return out


# ---- the program ----
def new_controller(swept_range=None) -> Controller:
    arm = simulated_arm()
    arm.check()
    return Controller("reach", "right", DEFAULTS, DEFAULTS["ready"], arm.calibration, swept_range=swept_range)


def cube_pick():
    """(seconds, what the camera saw, what the program's window showed) for every picture of the recorded pick."""
    data = json.loads(gzip.decompress((REPO / "tests/data/sessions.json.gz").read_bytes()))
    recorded = next(s for s in data["sessions"] if s["mode"] == "reach")
    frames = [f for f in recorded["frames"] if f["pose_image"] and f["hand_image"]]
    c = new_controller(recorded["range"])
    for f, drawn in zip(frames, calmer([seen_from(f) for f in frames])):
        c.live = f["live"]
        step = c.step(seen_from(f), f["t"], centre=f["centre"])
        shown = framed(drawn, *GOOD)
        words, colour = view.message_for(c, step, f["t"], simulated=False)
        you = view.draw_you(person(shown, WIDE * GOOD[0]), shown, 0, "reach", "right")
        yield f["t"], drawn, view.compose(you, view.draw_robot(c, step.goal, c.target if c.live else None), words, colour, "")


def label(img, number: int, at: tuple[int, int]) -> None:
    cv2.circle(img, at, 21, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(img, at, 18, (150, 70, 30), -1, cv2.LINE_AA)
    (w, h), _ = cv2.getTextSize(str(number), cv2.FONT_HERSHEY_DUPLEX, 0.8, 2)
    cv2.putText(img, str(number), (at[0] - w // 2, at[1] + h // 2), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)


def gif(pictures: list[np.ndarray], path: Path, rate: float, width: int) -> None:
    with tempfile.TemporaryDirectory() as folder:
        for i, p in enumerate(pictures):
            cv2.imwrite(f"{folder}/{i:04d}.png", p)
        look = f"scale={width}:-1:flags=area,split[a][b];[a]palettegen=max_colors=96:stats_mode=full[p];[b][p]paletteuse=dither=none"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(rate), "-i", f"{folder}/%04d.png",
                        "-filter_complex", look, str(path)], check=True)


def main() -> None:
    pick = list(cube_pick())
    nearest = lambda t: min(pick, key=lambda p: abs(p[0] - t))  # noqa: E731

    # the moving picture at the top of the README, at real speed
    gif([nearest(t)[2] for t in np.arange(17.8, 35.6, 1 / 12.5)], HERE / "demo.gif", 12.5, 900)

    # the window with numbers on it
    window = nearest(24.0)[2]
    for number, at in enumerate([(620, 29), (690, 430), (1050, 230), (1256, 345), (1200, 530), (680, 615)], 1):
        label(window, number, at)
    cv2.imwrite(str(HERE / "window.png"), window)

    # how to sit, and two ways it goes wrong: what the tracker finds in each picture, and what the program says to it
    seen = nearest(20.1)[1]
    for name, zoom, centre in [("sit-good", *GOOD), ("sit-too-close", 1.25, (0.60, 0.62)), ("sit-off-side", 0.74, (0.12, 0.44))]:
        picture, c, tracker = person(framed(seen, zoom, centre), WIDE * zoom), new_controller(), Tracker("reach", Settings().models)
        small = cv2.cvtColor(cv2.resize(picture, (VIEW_W, VIEW_H)), cv2.COLOR_BGR2RGB)
        for n in range(5):
            found = tracker.look(small, n / 25)
            step = c.step(found, n / 25)
        tracker.close()
        words, colour = view.message_for(c, step, 1.0, simulated=False)
        print(f"{name}: {words}")
        shown = view.compose(view.draw_you(picture, found, step.hand, "reach", "right"),
                             np.zeros((view.H, view.SIDE, 3), np.uint8), "", colour, "")[:view.TOP + view.H, :view.W]
        view.text(shown, words, (20, 38), view.fitted(words, view.W - 40, 0.95, 2), weight=2)
        cv2.imwrite(str(HERE / f"{name}.png"), cv2.resize(shown, None, fx=2 / 3, fy=2 / 3, interpolation=cv2.INTER_AREA))

    # the picture the tests show to the tracker
    cv2.imwrite(str(REPO / "tests/data/person.jpg"), cv2.resize(person(framed(nearest(18.0)[1], *GOOD), WIDE * GOOD[0]), (640, 360),
                interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == "__main__":
    main()
