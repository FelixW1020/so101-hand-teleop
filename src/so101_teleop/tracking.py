"""Reading your arm and hand from one ordinary camera.

MediaPipe finds your shoulder, elbow, wrist and 21 points on each hand, in 3D, in every picture. This
file turns those points into a few steady measurements (where your fingertips are, which way your hand
points, how far you pinch) for control.py to drive the robot with.

What one camera gets wrong, and what is done about it, is explained in docs/how-it-works.md.
"""

from __future__ import annotations

import hashlib
import math
import os
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np

# name: (address, SHA-256). Fixed versions, checked after the download.
MODELS = {
    "hand": ("hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
             "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"),
    "pose": ("pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
             "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a"),
}

# Steadiness (tuned by replaying recorded sessions): One-Euro filter (min cutoff Hz, beta) for hand
# position sideways and up/down, for depth, and for tilt.
SMOOTH = {"side": (0.8, 1.0), "depth": (0.4, 0.5), "tilt": (0.6, 0.004)}
UNSURE_BACK = -0.4     # hand direction this much toward you: a depth flip, not a real pose
UNSURE_TWIST = 0.8     # hand pointing this straight at (or away from) the camera: twist is ambiguous
ROLL_JUMP = 40         # deg: a forearm twist this far from the last reading is a glitch unless it lasts...
ROLL_CONFIRM = 4       # ...this many frames...
ROLL_SECONDS = 0.2     # ...and this long (so a fast camera doesn't let shorter glitches through)
HFOV_DEG = 68.0        # a typical webcam's field of view; only the hand mode's depth in cm depends on it
MIN_VISIBLE = 0.5      # pose points less sure than this count as not seen
VIEW_W, VIEW_H = 640, 360  # the picture is made this size before tracking

# MediaPipe hand landmark numbers
WRIST, THUMB_TIP, INDEX_MCP, INDEX_TIP, MIDDLE_MCP, PINKY_MCP = 0, 4, 5, 8, 9, 17
PALM = [WRIST, INDEX_MCP, MIDDLE_MCP, 13, PINKY_MCP]
SIZE_PAIRS = [(WRIST, INDEX_MCP), (WRIST, PINKY_MCP), (INDEX_MCP, PINKY_MCP), (WRIST, MIDDLE_MCP)]
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
         (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
# MediaPipe pose landmark numbers (shoulder, elbow, wrist) for each side of the body
POSE_ARM = {"right": (12, 14, 16), "left": (11, 13, 15)}


class AngleGate:
    """Forearm twist from one camera glitches: the palm's facing direction can flip for a frame or
    two (32 jumps of over 40 deg in one 40 s session), and the wrist spun after each one. This
    unwraps the angle so it never jumps at +-180, and ignores a big jump unless it lasts
    ROLL_CONFIRM frames and ROLL_SECONDS (a real, fast twist does)."""

    def __init__(self):
        self.value, self.pending, self.since = None, 0, 0.0

    def __call__(self, x: float, t: float) -> float:
        if self.value is None:
            self.value = x
            return x
        x = self.value + (x - self.value + 180) % 360 - 180
        if abs(x - self.value) <= ROLL_JUMP:
            self.value, self.pending = x, 0
        else:
            if self.pending == 0:
                self.since = t
            self.pending += 1
            if self.pending >= ROLL_CONFIRM and t - self.since >= ROLL_SECONDS:
                self.value, self.pending = x, 0
        return self.value


class OneEuro:
    """Smooths a jittery signal but lets fast moves through with little lag (Casiez et al. 2012)."""

    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.03):
        self.min_cutoff, self.beta, self.x, self.dx, self.t = min_cutoff, beta, None, 0.0, None

    @staticmethod
    def _a(cutoff: float, dt: float) -> float:
        return 1.0 / (1.0 + 1.0 / (2 * math.pi * cutoff * dt))

    def __call__(self, x: float, t: float) -> float:
        if self.x is None:
            self.x, self.t = x, t
            return x
        dt = max(1e-3, t - self.t)
        self.dx += self._a(1.0, dt) * ((x - self.x) / dt - self.dx)
        self.x += self._a(self.min_cutoff + self.beta * abs(self.dx), dt) * (x - self.x)
        self.t = t
        return self.x


def make_filters(mode: str) -> dict:
    """Smoothing per measurement. One camera's depth (toward/away from it) is the noisiest reading,
    about 11 mm frame to frame against 3-4 mm sideways and up/down, so it gets the most smoothing."""
    if mode == "hand":
        filters = {k: OneEuro() for k in ["x", "y", "dist", "pitch", "twist"]}
    else:
        filters = {k: OneEuro(1.0, 0.004) for k in ["pan", "lift", "elbow", "pitch", "roll"]}
        filters["tilt"] = OneEuro(SMOOTH["tilt"][0], SMOOTH["tilt"][1])
        filters["flex"] = OneEuro(SMOOTH["tilt"][0], SMOOTH["tilt"][1])
        for k in ["hx", "hy", "gx", "gy"]:
            filters[k] = OneEuro(*SMOOTH["side"])
        for k in ["hz", "gz"]:
            filters[k] = OneEuro(*SMOOTH["depth"])
    filters["pinch"] = OneEuro(min_cutoff=2.0, beta=0.1)
    return filters


def body(v) -> np.ndarray:
    """MediaPipe world axes (x = picture right, y = down, z = away from camera) -> your own
    body axes when you face the camera: (your right, up, your front)."""
    return np.array([-v[0], -v[1], -v[2]])


def unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-6)


def elevation(v: np.ndarray) -> float:
    return math.degrees(math.atan2(v[1], math.hypot(v[0], v[2])))


def pinch_of(q: np.ndarray) -> float:
    palm = np.linalg.norm(q[MIDDLE_MCP] - q[WRIST])
    gap = np.linalg.norm(q[THUMB_TIP] - q[INDEX_TIP]) / max(palm, 1e-4)
    return min(1.0, max(0.0, (gap - 0.25) / (1.1 - 0.25)))


def measure_hand(hand_image, hand_world, w: int = VIEW_W, h: int = VIEW_H) -> dict[str, float]:
    """Hand mode. Positions are as in the mirrored (selfie) preview: your right = picture right."""
    focal = (w / 2) / math.tan(math.radians(HFOV_DEG / 2))
    p = np.array([[(1 - x) * w, y * h] for x, y, *_ in hand_image])  # pixels, mirrored
    q = np.array(hand_world, float)                                  # metres, hand-centred
    centre = p[PALM].mean(axis=0)
    # Depth: a palm segment of true (sideways) length L metres that spans n pixels is
    # focal * L / n metres away. Summing four segments keeps it steady when the hand tilts.
    world_len = sum(np.linalg.norm(q[a, :2] - q[b, :2]) for a, b in SIZE_PAIRS)
    pix_len = sum(np.linalg.norm(p[a] - p[b]) for a, b in SIZE_PAIRS)
    dist = focal * world_len / max(pix_len, 1.0)
    up = q[MIDDLE_MCP] - q[WRIST]
    pitch = math.degrees(math.atan2(-up[2], math.hypot(up[0], up[1])))
    v = p[MIDDLE_MCP] - p[WRIST]
    twist = math.degrees(math.atan2(v[0], -v[1]))
    return {"x": centre[0] / w, "y": -centre[1] / h, "dist": dist, "pitch": pitch, "twist": twist,
            "pinch": pinch_of(q)}


def measure_arm(pose_world, hand_world, left: bool = False) -> dict[str, float]:
    """Whole-arm mode: your arm's joint angles in degrees, in your own body axes.
    pose_world: shoulder, elbow, wrist (3 x 3, metres). hand_world: 21 hand points or None."""
    sh, el, wr = (body(v) for v in pose_world)
    upper, fore = el - sh, wr - el
    reach = wr - sh
    out = {
        "pan": math.degrees(math.atan2(reach[0], reach[2])),           # + = toward your right
        "lift": elevation(upper),                                       # -90 hanging .. +90 overhead
        "elbow": math.degrees(math.acos(float(np.clip(np.dot(unit(upper), unit(fore)), -1, 1)))),  # 0 straight
    }
    out["hx"], out["hy"], out["hz"] = (float(v) for v in reach)        # wrist from shoulder, metres
    if hand_world is not None:
        q = np.array([body(v) for v in hand_world])
        hand_dir = q[MIDDLE_MCP] - q[WRIST]
        toward_camera = float(unit(hand_dir)[2])
        # One camera can't always tell which way the hand's depth goes. Two failure cases, seen in
        # recordings: the model says the hand points back at you (it never does while reaching),
        # and with the hand pointing at the camera it flips between palm-up and palm-down. In those
        # frames the angle readings are None, and the caller keeps the last good value.
        flipped = toward_camera < UNSURE_BACK
        out["tilt"] = None if flipped else elevation(hand_dir)            # hand pointing up(+)/down(-), deg
        out["pitch"] = None if flipped else elevation(hand_dir) - elevation(fore)  # wrist bend, + = hand up
        # Forearm twist: the palm's facing direction, measured around the forearm axis.
        axis = unit(fore)
        normal = np.cross(q[INDEX_MCP] - q[WRIST], q[PINKY_MCP] - q[WRIST])
        n = unit(normal - np.dot(normal, axis) * axis)
        ref = np.array([0.0, 1.0, 0.0]) - axis[1] * axis                  # "up", square to the forearm
        ref = unit(ref) if np.linalg.norm(ref) > 0.2 else unit(np.array([0.0, 0.0, 1.0]) - axis[2] * axis)
        out["roll"] = (None if flipped or abs(toward_camera) > UNSURE_TWIST else
                       math.degrees(math.atan2(float(np.dot(np.cross(ref, n), axis)), float(np.dot(ref, n)))))
        out["pinch"] = pinch_of(q)
        # Wrist bend: the hand's direction relative to the forearm, measured around the knuckle line
        # (index knuckle -> little-finger knuckle), - = bent toward the palm (down, when picking).
        # Uses no palm normal, so it doesn't flip with the palm-up/palm-down confusion.
        knuckles = unit(q[INDEX_MCP] - q[PINKY_MCP])
        h = unit(hand_dir)
        flex = math.degrees(math.atan2(float(np.dot(np.cross(axis, h), knuckles)), float(np.dot(axis, h))))
        out["flex"] = None if flipped else (-flex if left else flex)
        # Where you'd grip: between thumb tip and index tip, from the wrist. This is the human
        # version of the jaw tips, which is what the robot places. Following the wrist alone
        # missed the ~8 cm your fingertips drop when you tilt your hand down onto something.
        grip = (q[THUMB_TIP] + q[INDEX_TIP]) / 2 - q[WRIST]
        for k, v in zip(("gx", "gy", "gz"), grip):
            out[k] = None if flipped else float(v)
    return out


def add_reach(f: dict[str, float]) -> dict[str, float]:
    """Where your fingertips are, around your shoulder, the way the robot is built around its base:
        swing   degrees your hand is swung to your right, seen from above (the robot's base turn)
        out     metres from your shoulder, seen from above (the gripper's distance from the base)
        height  metres above your shoulder
    Fingertips = wrist + wrist-to-fingertips. Mapping these instead of left/right/forward offsets
    matters: swinging your hand across your body moves it on an arc that also comes in toward you,
    which as a straight offset sent the gripper back into the robot's base."""
    if "hx" not in f:
        return f
    x = f["hx"] + f.get("gx", 0.0)
    y = f["hy"] + f.get("gy", 0.0)
    z = f["hz"] + f.get("gz", 0.0)
    f["swing"] = math.degrees(math.atan2(x, z))
    f["out"] = math.hypot(x, z)
    f["height"] = y
    return f


def steady(raw: dict, last: dict, roll_gate: AngleGate, t: float) -> dict:
    """Fill in angle readings measure_arm couldn't trust this frame with the last good ones."""
    for k in ("tilt", "pitch", "roll", "flex", "gx", "gy", "gz"):
        if k not in raw:
            continue
        if raw[k] is None:
            if k in last:
                raw[k] = last[k]
            else:
                del raw[k]
            continue
        if k == "roll":
            raw[k] = roll_gate(raw[k], t)
        last[k] = raw[k]
    return raw


class Seen(NamedTuple):
    """What the models found in one picture. Points are plain lists of [x, y, z, ...]."""

    pose_image: list | None    # 33 points: x and y as a fraction of the picture, z, how visible (0..1)
    pose_world: list | None    # the same points in metres
    hands_image: list          # one list of 21 points per hand
    hands_world: list
    hands_side: tuple = ()     # "left"/"right"/"" per hand: the subject's own hands (the picture isn't mirrored)


def nearest_hand(seen: Seen, side: str) -> int | None:
    """Your hand: the tracked hand nearest to the wrist the pose model found."""
    x, y = seen.pose_image[POSE_ARM[side][2]][:2]
    best, found = 0.12, None
    for i, hand in enumerate(seen.hands_image):
        distance = math.hypot(hand[0][0] - x, hand[0][1] - y)
        if distance < best:
            best, found = distance, i
    return found


def _hand_for(seen: Seen, side: str) -> int:
    """Which tracked hand is yours. Handedness tells left from right even with both hands in view;
    without it, the first one, as before."""
    for i, s in enumerate(seen.hands_side):
        if s == side:
            return i
    return 0


def measure(seen: Seen, mode: str, side: str) -> tuple[dict | None, int | None]:
    """The raw measurements in one picture (None if you aren't in it), and which hand was used."""
    if mode == "hand":
        if not seen.hands_image:
            return None, None
        hand = _hand_for(seen, side)
        return measure_hand(seen.hands_image[hand], seen.hands_world[hand]), hand
    points = POSE_ARM[side]
    if seen.pose_image is None or min(seen.pose_image[i][3] for i in points) < MIN_VISIBLE:
        return None, None
    hand = nearest_hand(seen, side)
    return measure_arm([seen.pose_world[i] for i in points], None if hand is None else seen.hands_world[hand],
                       left=side == "left"), hand


def model_file(name: str, folder: Path) -> Path:
    """The model's file, downloaded the first time it's needed (14 MB in all)."""
    address, digest = MODELS[name]
    path = folder / address.rsplit("/", 1)[1]

    def good(file: Path) -> bool:
        return file.exists() and hashlib.sha256(file.read_bytes()).hexdigest() == digest

    if good(path):
        return path
    folder.mkdir(parents=True, exist_ok=True)
    print(f"Downloading the {name} tracking model...")
    part = folder / f"{path.stem}.{os.getpid()}.part"  # its own file, in case another copy is downloading too
    try:
        with urllib.request.urlopen("https://storage.googleapis.com/mediapipe-models/" + address, timeout=30) as r:
            with part.open("wb") as f:
                shutil.copyfileobj(r, f)
        if not good(part):
            raise RuntimeError(f"The {name} model didn't download correctly. Try again.")
        try:
            part.replace(path)
        except PermissionError:  # Windows: another copy got there first and is using it
            if not good(path):
                raise
    except OSError as e:
        raise RuntimeError(f"Couldn't download the {name} model ({e}). It is needed once; check the internet "
                           "connection and try again.") from e
    finally:
        part.unlink(missing_ok=True)
    return path


class Tracker:
    """MediaPipe's hand and pose models, run side by side on each picture."""

    def __init__(self, mode: str, model_folder: Path):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._image = lambda rgb: mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self.hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_file("hand", model_folder))),
            running_mode=vision.RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=0.4, min_tracking_confidence=0.4))
        self.pose = None
        if mode != "hand":
            self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_file("pose", model_folder))),
                running_mode=vision.RunningMode.VIDEO, min_pose_detection_confidence=0.6,
                min_tracking_confidence=0.6))
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.last_ms = -1

    def look(self, rgb: np.ndarray, t: float) -> Seen:
        """rgb: VIEW_W x VIEW_H, not mirrored (the models must see the real you). t: seconds."""
        self.last_ms = max(self.last_ms + 1, int(t * 1000))
        image = self._image(rgb)
        pending = self.pool.submit(self.pose.detect_for_video, image, self.last_ms) if self.pose else None
        hands = self.hands.detect_for_video(image, self.last_ms)
        pose = pending.result() if pending else None
        found = pose is not None and bool(pose.pose_landmarks)
        points = lambda landmarks: [[p.x, p.y, p.z] for p in landmarks]  # noqa: E731
        sides = []
        for classifications in hands.handedness or []:
            best = max(classifications, key=lambda c: c.score, default=None)
            sides.append((best.category_name or "").lower() if best else "")
        return Seen([[p.x, p.y, p.z, p.visibility] for p in pose.pose_landmarks[0]] if found else None,
                    points(pose.pose_world_landmarks[0]) if found else None,
                    [points(h) for h in hands.hand_landmarks], [points(h) for h in hands.hand_world_landmarks],
                    tuple(sides))

    def close(self) -> None:
        self.pool.shutdown()
        self.hands.close()
        if self.pose:
            self.pose.close()
