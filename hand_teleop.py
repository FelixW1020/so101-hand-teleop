"""Drive the SO-101 follower with your own arm (or just your hand), seen by the Mac's FaceTime camera.

    source config.sh
    $PY hand_teleop.py --no-arm        # try the tracking first, robot untouched
    $PY hand_teleop.py                 # reach: the gripper goes where your hand goes (inverse kinematics)
    $PY hand_teleop.py --mode arm      # the robot copies your arm's joint angles, one by one
    $PY hand_teleop.py --mode hand     # hand-only control: hand position steers the robot
    $PY hand_teleop.py --side left     # track your left arm instead of your right
    $PY hand_teleop.py --save-ready    # pose the robot by hand (motors off), save it as the ready pose

Keys (click the window first):
    c       centre: hold a comfortable pose and press c. That pose now means "the ready pose".
    r       range (once, after c): for 10 s move as far as is comfortable every way. Your full reach
            then maps onto each joint's full allowed range. Saved per mode in configs/.
    1-6     reverse one joint if it moves the wrong way (1 base, 2 shoulder, 3 elbow, 4 wrist
            flex, 5 wrist roll, 6 gripper). Takes effect at once and is saved in mapping.json.
    m       mirror on/off: should the robot move like your reflection (it faces you) or like your
            own arm (it faces the same way you do)? Flips base turn and wrist roll. Saved.
    space   start / pause following (starts paused). Paused, the robot holds still.
    q, Esc  quit: the robot goes back to rest and the motors are released.

REACH MODE (default). Copies where your hand goes rather than your joint angles, because a
human arm and the SO-101 are built differently (your shoulder swings three ways, the robot's base
only turns; your arm is twice as long). Your hand's 3D offset from the centre pose, measured from
your shoulder, moves the gripper tip the same way from the ready pose: forward is forward, down is
down, scaled to the robot's size. Inverse kinematics on the SO-101 model (robot/so101_new_calib.urdf,
kinematics.py) finds the joint angles. Pointing your hand down tilts the gripper down; forearm
twist turns the wrist; pinch closes the gripper. The gripper stays inside a box measured from the
block_to_bin demos and never goes below the table floor (4.5 cm).
Keys 1-3 reverse the left/right, up/down and forward/back directions; 4 reverses the tilt.

ARM MODE (--mode arm). MediaPipe's pose model estimates your shoulder, elbow and wrist in 3D
(metres) from the colour picture, and its hand model does the same for your hand. The SO-101 is
built like a human arm, so each joint copies its human twin, degree for degree:
    your arm swinging left/right        -> shoulder_pan
    your upper arm raising/lowering     -> shoulder_lift
    your elbow bending                  -> elbow_flex
    your wrist bending up/down          -> wrist_flex
    your forearm twisting               -> wrist_roll
    pinching thumb and index            -> gripper

HAND MODE. Palm position steers: left/right, up/down, nearer/farther (depth from the palm's
apparent size, measured against its 3D size), tilt, twist like a dial, pinch.

Joints, gains and directions are set in mapping.json (flip a sign if a joint moves the wrong way).
Safety: every joint stays within `limit` of the ready pose and inside its calibrated end stops,
goals move at most MAX_SPEED per second, torque is capped, and if you leave the picture the robot
holds still.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

MODELS = {
    "hand": ("hand_landmarker.task", "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"),
    "pose": ("pose_landmarker_lite.task",
             "pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"),
}
MAPPING_FILE = HERE / "mapping.json"
MAPPING = json.loads(MAPPING_FILE.read_text())
READY_FILE = HERE / "configs/hand_ready_pose.json"
RANGE_SECONDS = 10
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
FLIP_KEYS = {str(i + 1): j for i, j in enumerate(JOINTS)}  # keys 1-6 reverse one joint each
ANGLES = {"pan", "twist", "roll", "swing"}            # wrap around at +-180
MIRRORED = {"x", "pan", "twist", "roll"}     # left/right features: the m key flips them
ABSOLUTE = {"pinch", "flex"}                 # used as they are, not as offsets from the centre pose

# Fastest a goal may move, raw units per second (11.4 raw = 1 deg): ~50 deg/s for the arm. The
# first version limited each frame to 14 raw, which at 12 fps was 15 deg/s and left the robot
# 1-2 s behind your hand.
MAX_SPEED = {"shoulder_pan": 570, "shoulder_lift": 570, "elbow_flex": 570, "wrist_flex": 680,
             "wrist_roll": 570, "gripper": 2000}
# Steadiness (tuned by replaying recorded sessions, replay.py): One-Euro (min cutoff Hz, beta) for
# hand position sideways/up-down, depth and tilt; target backlash (metres, robot side; tilt deg);
# goal easing time constant (s).
SMOOTH = {"side": (0.8, 1.0), "depth": (0.4, 0.5), "tilt": (0.6, 0.004)}
TARGET_BACKLASH = 0.006
TILT_BACKLASH = 4.0
GOAL_EASE = 0.12
IK_STEP_DEG = 6.0      # the solver may move each joint at most this far per frame: no jumping to another pose
UNSURE_BACK = -0.4     # hand direction this much toward you: a depth flip, not a real pose
UNSURE_TWIST = 0.8     # hand pointing this straight at (or away from) the camera: twist is ambiguous
ROLL_JUMP = 40         # deg: a forearm-twist reading this far from the last is a glitch unless it lasts
ROLL_CONFIRM = 4       # frames a big change must persist before it counts
TORQUE = 700           # 70% torque while following: enough to hold, gentler if it hits something
LOST_AFTER = 0.3       # seconds without tracking before the robot holds
HFOV_DEG = 68.0        # FaceTime camera field of view, only used to print hand depth in cm
STOP_MARGIN = 60       # stay this far (raw) inside each calibrated end stop
MIN_VISIBLE = 0.5      # pose landmarks less sure than this count as not seen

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
    ROLL_CONFIRM frames (a real, fast twist does)."""

    def __init__(self):
        self.value, self.pending = None, 0

    def __call__(self, x: float) -> float:
        if self.value is None:
            self.value = x
            return x
        x = self.value + (x - self.value + 180) % 360 - 180
        if abs(x - self.value) <= ROLL_JUMP:
            self.value, self.pending = x, 0
        else:
            self.pending += 1
            if self.pending >= ROLL_CONFIRM:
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


class Backlash:
    """Ignores changes smaller than `width` (like gear backlash): a held-still hand gives a perfectly
    still target, and real moves pass through continuously, `width` behind on a reversal."""

    def __init__(self, width):
        self.width, self.v = np.asarray(width, float), None

    def __call__(self, x):
        x = np.asarray(x, float)
        if self.v is None:
            self.v = x.copy()
        else:
            self.v = np.clip(self.v, x - self.width, x + self.width)
        return self.v.copy()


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


def step_goal(goal: dict, want: dict, dt: float) -> dict:
    """Ease the goal toward the wanted pose (time constant GOAL_EASE s), never faster than MAX_SPEED.
    Easing rounds off what jitter is left; a hard speed cap alone passed it straight to the motors."""
    a = 1.0 - math.exp(-dt / GOAL_EASE)
    return {j: goal[j] + int(round(max(-MAX_SPEED[j] * dt, min(MAX_SPEED[j] * dt, a * (want[j] - goal[j])))))
            for j in JOINTS}


def body(v) -> np.ndarray:
    """MediaPipe world axes (x = picture right, y = down, z = away from camera) -> your own
    body axes when you face the camera: (your right, up, your front)."""
    return np.array([-v[0], -v[1], -v[2]])


def unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-6)


def elevation(v: np.ndarray) -> float:
    return math.degrees(math.atan2(v[1], math.hypot(v[0], v[2])))


def hand_tilt(v: np.ndarray) -> float:
    """How far the hand points up, deg: 0 forward, 90 straight up, over 90 bent back past vertical
    (toward you), negative down. Plain elevation can't tell forward from back: with the forearm
    upright and the hand ~70 deg up, bending the wrist back past vertical read as tilting down, so
    the gripper went down. Sideways counts as forward, so a hand pointing sideways doesn't jump."""
    u = unit(v)
    return math.degrees(math.atan2(u[1], u[2] + abs(u[0])))


def pinch_of(q: np.ndarray) -> float:
    palm = np.linalg.norm(q[MIDDLE_MCP] - q[WRIST])
    gap = np.linalg.norm(q[THUMB_TIP] - q[INDEX_TIP]) / max(palm, 1e-4)
    return min(1.0, max(0.0, (gap - 0.25) / (1.1 - 0.25)))


def measure_hand(img_lm, world_lm, w: int, h: int, focal: float) -> dict[str, float]:
    """Hand mode. Positions are as in the mirrored (selfie) preview: your right = picture right."""
    p = np.array([[(1 - l.x) * w, l.y * h] for l in img_lm])    # pixels, mirrored
    q = np.array([[l.x, l.y, l.z] for l in world_lm])           # metres, hand-centred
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
        # Pointing back with the hand low is the glitch; pointing back with the hand high is a wrist
        # bent back (forearm upright), which is real.
        flipped = toward_camera < UNSURE_BACK and unit(hand_dir)[1] < 0.3
        out["tilt"] = None if flipped else hand_tilt(hand_dir)            # hand pointing up(+)/down(-), deg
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


def steady(raw: dict, last: dict, roll_gate: "AngleGate") -> dict:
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
            raw[k] = roll_gate(raw[k])
        elif k == "tilt":
            # The hand model's depth can flip for a frame or two; with tilt now telling forward
            # from back, that reads as a 50-90 deg jump. Same rule as twist: a big jump must last.
            raw[k] = last.setdefault("_tilt_gate", AngleGate())(raw[k])
        last[k] = raw[k]
    return raw


def joint_bounds(mapping: dict, ready: dict[str, int]) -> dict[str, tuple[int, int]]:
    from arm import CALIBRATION
    cal = json.loads(CALIBRATION.read_text()) if CALIBRATION.exists() else {}
    out = {}
    for j in JOINTS:
        lo, hi = (cal[j]["range_min"], cal[j]["range_max"]) if j in cal else (0, 4095)
        lo, hi = max(0, lo + STOP_MARGIN), min(4095, hi - STOP_MARGIN)
        m = mapping.get(j)
        if m is None:
            pass
        elif "limit" in m:
            lo, hi = max(lo, ready[j] - m["limit"]), min(hi, ready[j] + m["limit"])
        else:  # gripper: between its closed and open settings
            lo, hi = max(lo, min(m["closed"], m["open"])), min(hi, max(m["closed"], m["open"]))
        out[j] = (lo, hi)
    return out


def range_file(mode: str) -> Path:
    return HERE / f"configs/range_{mode}.json"


def load_range(mode: str) -> dict[str, tuple[float, float]] | None:
    f = range_file(mode)
    return {k: tuple(v) for k, v in json.loads(f.read_text()).items()} if f.exists() else None


def fit_range(mode: str, samples: list[dict[str, float]]) -> dict[str, tuple[float, float]]:
    """Your comfortable reach each way (5th-95th percentile, so one glitchy frame doesn't count)."""
    rng = {}
    for k in {k for smp in samples for k in smp}:
        v = np.array([s[k] for s in samples if k in s])
        rng[k] = (float(np.percentile(v, 5)), float(np.percentile(v, 95)))
    range_file(mode).write_text(json.dumps(rng, indent=2) + "\n")
    return rng


def targets(mapping: dict, d: dict[str, float], ready: dict[str, int], bounds, rng=None,
            mirror: bool = False, hold: dict[str, int] | None = None) -> dict[str, int]:
    """Joint goals from your offsets from the centre pose (d). Joints whose measurement is missing
    this frame (hand out of view) keep their `hold` value."""
    out = {}
    for j in JOINTS:
        m = mapping.get(j)
        if m is None:
            out[j] = hold[j] if hold else ready[j]
            continue
        lo, hi = bounds[j]
        k = m["from"]
        if k not in d:
            out[j] = hold[j] if hold else ready[j]
            continue
        if k == "pinch":
            p = d["pinch"]
            if rng and "pinch" in rng and rng["pinch"][1] - rng["pinch"][0] >= MIN_SPAN["pinch"]:
                a, b = rng["pinch"]  # your own closed..open pinch (ignored if you didn't pinch fully)
                p = min(1.0, max(0.0, (p - a) / (b - a)))
            val = m["closed"] + (m["open"] - m["closed"]) * p
        else:
            s = -1.0 if (mirror and k in MIRRORED) else 1.0
            x = s * d[k]
            gain = m["gain"]
            if rng and k in rng and k not in ANGLES and rng[k][1] - rng[k][0] > 1e-6:
                # Range-calibrated: one gain for both directions, so your whole sweep spans the
                # joint's whole allowed range. Kept within 0.5x..2x of the set gain, so a short or
                # lopsided sweep can't make a joint twitchy. Twist/roll angles stay 1:1.
                fitted = (hi - lo) / (rng[k][1] - rng[k][0])
                gain = math.copysign(min(2 * abs(gain), max(0.5 * abs(gain), fitted)), gain)
            val = ready[j] + gain * x
        out[j] = int(round(min(hi, max(lo, val))))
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


def band_limits(band: dict | None, z: float) -> tuple[float, float]:
    if not band:
        return 0.13, 0.38
    return (float(np.interp(z, band["z"], band["rmin"])), float(np.interp(z, band["z"], band["rmax"])))


def reach_targets(m: dict, d: dict[str, float], ready: dict[str, int], kin, q: np.ndarray,
                  r0: np.ndarray, r0_elev: float, lo: np.ndarray, hi: np.ndarray, bounds, rng=None, mirror=False,
                  hold: dict[str, int] | None = None, backlash: dict | None = None, band: dict | None = None):
    """Reach mode. Your fingertips' swing, distance out and height (add_reach), as offsets from the
    centre pose, move the gripper from the ready pose: swing turns it around the base, out moves it
    away from the base, height moves it up. The target is kept inside `band` (kinematics.reach_band:
    where the arm reaches without folding against its limits), then inverse kinematics finds the
    joint angles. Returns (joint goals, new joint angles, gripper target in metres)."""
    scale = reach_scale(m, rng, band)
    s_right = m["axes"]["right"] * (-1.0 if mirror else 1.0)
    s_fwd, s_up = m["axes"]["forward"], m["axes"]["up"]
    rel0 = r0[:2] - kin.pan_xy
    theta0 = math.atan2(rel0[1], -rel0[0])            # 0 = straight ahead, + = toward the robot's right
    rad0 = float(np.hypot(*rel0))
    theta = theta0 + math.radians(swing_gain(m, rng) * s_right * d.get("swing", 0.0))
    z_top = (band or {"z": [0.34]})["z"][-1]
    sweep = swept(rng)
    if sweep and "height_abs" in d and "out_abs" in d:
        # Your range sweep (r) mapped onto the robot's whole reach: your lowest hand -> the floor, your
        # highest -> the top of the band; your nearest -> the band's inner edge at that height,
        # your farthest -> its outer edge. Measured from your shoulder, so pressing c again doesn't
        # shift it. (From the c pose, a new c left the old sweep wrong: one session asked for the
        # gripper past the arm's reach 80% of the time and rarely got it near the table.)
        adj = m.get("scale_adjust", 1.0)
        fz = 0.5 + adj * (_frac(d["height_abs"], sweep["height_abs"], s_up) - 0.5)
        z = min(max(m["floor"] + fz * (z_top - m["floor"]), m["floor"]), z_top)
        rmin, rmax = band_limits(band, z)
        fr = 0.5 + adj * (_frac(d["out_abs"], sweep["out_abs"], s_fwd) - 0.5)
        rad = min(max(rmin + fr * m.get("reach_fill", 1.0) * (rmax - rmin), rmin), rmax)
    else:
        z = r0[2] + scale * s_up * d.get("height", 0.0)
        z = min(max(z, m["floor"]), z_top)
        rmin, rmax = band_limits(band, z)
        rad = min(max(rad0 + scale * s_fwd * d.get("out", 0.0), rmin), rmax)
    target = np.array([kin.pan_xy[0] - rad * math.cos(theta), kin.pan_xy[1] + rad * math.sin(theta), z])
    if backlash:
        target = backlash["target"](target)
    tilt = None
    if "tilt" in d:
        # The gripper points the way your hand points: hand as at c -> the ready pose's tilt (37 deg
        # down); hand 50 deg further down -> straight down. Read from the hand model alone. The wrist
        # bend (hand vs forearm) needs the pose model's forearm, whose depth was off by ~60 deg with
        # the forearm upright (it read a straight wrist as bent back 60 deg, so the gripper pointed up).
        # On this arm the robot's own wrist is already bent ~90 deg down at ready (as in every demo
        # pick), so the shoulder and elbow tip the forearm to do it.
        t = float(backlash["tilt"]([d["tilt"]])[0]) if backlash else d["tilt"]
        tilt = math.radians(min(89.0, max(-89.0, r0_elev + m.get("wrist", 1) * t)))
    # How much the wrist's tilt counts against position: tilt_priority cm of position error weigh
    # as much as 10 deg of tilt error. 4 cm (replayed sessions: tilt within ~10 deg of your wrist).
    w_tilt = (m.get("tilt_priority", 2.0) / 100 / math.radians(10)) ** 2
    q = kin.ik(q, target, tilt, lo, hi, tilt_weight=w_tilt, max_step=math.radians(IK_STEP_DEG))
    out = kin.to_raw(q)
    # wrist_roll copies your forearm twist degree for degree (not stretched); gripper uses your pinch fit
    rest = targets(m, d, ready, bounds, {k: v for k, v in (rng or {}).items() if k == "pinch"}, mirror, hold)
    out["wrist_roll"], out["gripper"] = rest["wrist_roll"], rest["gripper"]
    for j in JOINTS:
        out[j] = int(min(bounds[j][1], max(bounds[j][0], out[j])))
    return out, q, target


MIN_SPAN = {"out": 0.08, "height": 0.08, "out_abs": 0.08, "height_abs": 0.08, "swing": 15.0, "pinch": 0.3}  # sweeps smaller than this are ignored
ROBOT_SWING = 73.0  # degrees of base turn the 55 block_to_bin demos used (1st-99th percentile)


def swept(rng) -> dict | None:
    """The out/height sweep from r, if it has both and they're big enough to use."""
    if rng and all(k in rng and rng[k][1] - rng[k][0] >= MIN_SPAN[k] for k in ("out_abs", "height_abs")):
        return rng
    return None


def _frac(v: float, span, sign: float) -> float:
    f = (v - span[0]) / (span[1] - span[0])
    return f if sign > 0 else 1 - f


def swing_gain(m: dict, rng=None) -> float:
    """Robot base degrees per degree you swing: from the range sweep, the demos' base-turn span over
    your swing span (1x..2.5x); without a sweep, m["swing_gain"]."""
    if rng and "swing" in rng and rng["swing"][1] - rng["swing"][0] >= MIN_SPAN["swing"]:
        return float(min(2.5, max(1.0, ROBOT_SWING / (rng["swing"][1] - rng["swing"][0]))))
    return m.get("swing_gain", 1.5)


def reach_scale(m: dict, rng=None, band: dict | None = None) -> float:
    """One scale for distance out and height, so the gripper's path keeps your hand's shape.
    From the range sweep: robot span / your sweep span for each (out: the reach band's width at
    mid height; height: the box's), geometric mean, kept within 0.3x..2x. Without a sweep:
    m["scale"]. Then times m["scale_adjust"], set live with the + and - keys."""
    return m.get("scale_adjust", 1.0) * _fitted_scale(m, rng, band)


def _fitted_scale(m: dict, rng=None, band: dict | None = None) -> float:
    if not rng:
        return m["scale"]
    rmin, rmax = band_limits(band, 0.15)
    robot = {"out": rmax - rmin, "height": m["box"]["max"][2] - m["box"]["min"][2]}
    ratios = [robot[k] / (rng[k][1] - rng[k][0]) for k in robot
              if k in rng and rng[k][1] - rng[k][0] >= MIN_SPAN[k]]
    if not ratios:
        return m["scale"]
    return float(min(2.0, max(0.3, math.exp(sum(math.log(r) for r in ratios) / len(ratios)))))


def offsets(f: dict[str, float], neutral: dict[str, float]) -> dict[str, float]:
    d = {}
    for k, v in f.items():
        if k in ABSOLUTE:
            d[k] = v
        elif k == "dist":
            d["depth"] = v / neutral["dist"] - 1
        elif k in neutral:
            d[k] = (v - neutral[k] + 180) % 360 - 180 if k in ANGLES else v - neutral[k]
        if k in ("out", "height"):
            d[k + "_abs"] = v  # from your shoulder, not from the c pose: a range sweep stays valid after a new c
    return d


def load_band(kin, q_ready, lo, hi, floor) -> dict:
    """kinematics.reach_band for this ready pose and these limits, cached in configs/ (2 s to compute)."""
    import hashlib
    import kinematics
    key = hashlib.sha1(np.round(np.concatenate([q_ready, lo, hi, [floor]]), 5).tobytes()).hexdigest()[:12]
    path = HERE / "configs/reach_band.json"
    try:
        cached = json.loads(path.read_text())
        if cached.get("key") == key:
            return cached
    except (OSError, ValueError):
        pass
    print("Measuring where the arm can reach from the ready pose (once, ~2 s)...")
    band = kinematics.reach_band(kin, q_ready, lo, hi, floor)
    band["key"] = key
    path.write_text(json.dumps(band) + "\n")
    return band


def ensure_model(name: str) -> Path:
    fname, url = MODELS[name]
    path = HERE / "models" / fname
    if not path.exists():
        import urllib.request
        path.parent.mkdir(exist_ok=True)
        print(f"Downloading the {name} model...")
        urllib.request.urlretrieve("https://storage.googleapis.com/mediapipe-models/" + url, path)
    return path


def open_camera(index: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    for _ in range(30):  # the FaceTime camera starts black while it sets its exposure
        cap.read()
    ok, frame = cap.read()
    if not ok:
        sys.exit(f"Camera {index} gave no picture. Check HAND_CAM in config.sh "
                 "and that the terminal may use the camera.")
    return cap


def quiet_native_logs() -> None:
    """MediaPipe's C++ side prints warnings every frame. Send the process's stderr to /dev/null
    but keep Python's own errors on the terminal."""
    keep = os.dup(2)
    null = os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 2)
    sys.stderr = os.fdopen(keep, "w", buffering=1)


def save_ready() -> None:
    from arm import connect, read_pose
    bus = connect(os.environ["FOLLOWER_PORT"])
    try:
        bus.disable_torque(num_retry=3)
        input("Motors are off. Pose the arm by hand where you want 'ready' (gripper clear of the "
              "table, room to move every way), then press Enter...")
        pose = read_pose(bus)
        READY_FILE.write_text(json.dumps(pose, indent=2) + "\n")
        print(f"Saved {READY_FILE}: {pose}")
    finally:
        bus.disconnect(disable_torque=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["reach", "arm", "hand"], default="reach")
    ap.add_argument("--side", choices=["right", "left"], default="right", help="which of your arms (arm mode)")
    ap.add_argument("--no-arm", action="store_true", help="tracking and preview only, robot untouched")
    ap.add_argument("--save-ready", action="store_true", help="save the robot's current pose as ready")
    ap.add_argument("--camera", type=int, default=int(os.environ.get("HAND_CAM", 2)))
    ap.add_argument("--verbose", action="store_true", help="show MediaPipe's own log messages")
    ap.add_argument("--record", action="store_true",
                    help="save a video (you | robot) and a per-frame log to recordings/")
    ap.add_argument("--robot-cam", type=int, default=int(os.environ.get("ROBOT_CAM", 0)),
                    help="camera that sees the robot, for --record (-1 = none)")
    args = ap.parse_args()
    if args.save_ready:
        return save_ready()
    if not args.verbose:
        quiet_native_logs()

    import matplotlib.pyplot as plt
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python import vision

    mode = args.mode
    mapping = MAPPING[mode]
    hand_model = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(ensure_model("hand"))),
        running_mode=vision.RunningMode.VIDEO, num_hands=1 if mode == "hand" else 2,
        min_hand_detection_confidence=0.4, min_tracking_confidence=0.4))
    pose_model = None
    if mode != "hand":
        pose_model = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ensure_model("pose"))),
            running_mode=vision.RunningMode.VIDEO, min_pose_detection_confidence=0.6,
            min_tracking_confidence=0.6))

    ready = {j: int(v) for j, v in json.loads(READY_FILE.read_text()).items()}
    bounds = joint_bounds(mapping, ready)
    kin = q_ik = r0 = r0_elev = ik_lo = ik_hi = band = None
    reach_target = None
    if mode == "reach":
        import kinematics
        from arm import CALIBRATION
        kin = kinematics.load(CALIBRATION)
        q_ready = kin.to_rad(ready)
        q_ik, (r0, r0_dir) = q_ready.copy(), kin.tip_and_dir(q_ready)
        r0_elev = math.degrees(math.asin(float(r0_dir[2])))  # how far the gripper points down in ready
        ik_lo = kin.to_rad({j: bounds[j][0] for j in kinematics.ARM})
        ik_hi = kin.to_rad({j: bounds[j][1] for j in kinematics.ARM})
        band = load_band(kin, q_ready, ik_lo, ik_hi, mapping["floor"])
    cap = open_camera(args.camera)

    bus = None
    if not args.no_arm:
        from arm import connect, park, read_pose
        bus = connect(os.environ["FOLLOWER_PORT"])
        park(bus, hold=True, pose_file=READY_FILE)
        bus.sync_write("Torque_Limit", {j: TORQUE for j in JOINTS}, normalize=False, num_retry=3)
        goal = read_pose(bus)
    else:
        goal = dict(ready)

    for k in [k for k in plt.rcParams if k.startswith("keymap.")]:
        plt.rcParams[k] = []
    fig, ax = plt.subplots(figsize=(9, 5.4))
    fig.canvas.manager.set_window_title(f"SO-101 {mode} control")
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    state = {"live": False, "calibrate": False, "quit": False, "range": False}
    keys = {" ": "live", "c": "calibrate", "r": "range", "m": "mirror", "q": "quit", "escape": "quit"}

    def on_key(e):
        what = keys.get(e.key)
        if what == "live":
            state["live"] = not state["live"]
        elif e.key in ("+", "=", "-", "_") and mode == "reach":
            r = MAPPING["reach"]
            r["scale_adjust"] = round(min(3.0, max(0.3, r.get("scale_adjust", 1.0)
                                                   * (1.15 if e.key in "+=" else 1 / 1.15))), 3)
            MAPPING_FILE.write_text(json.dumps(MAPPING, indent=2) + "\n")
            print(f"Reach: robot moves {reach_scale(r, rng, band):.2f} cm per cm of your hand; saved.")
        elif what == "mirror":
            MAPPING["mirror"] = not MAPPING.get("mirror", False)
            MAPPING_FILE.write_text(json.dumps(MAPPING, indent=2) + "\n")
            print(f"Mirror {'ON (robot moves like your reflection)' if MAPPING['mirror'] else 'OFF (robot moves like your own arm)'}; saved.")
        elif e.key in FLIP_KEYS:
            j = FLIP_KEYS[e.key]
            m = MAPPING[mode].get(j, {})
            if mode == "reach" and e.key in "1234":
                if e.key == "4":
                    MAPPING["reach"]["wrist"] = -MAPPING["reach"].get("wrist", 1)
                    print("Tilt reversed: pointing your hand down now tilts the gripper "
                          + ("down." if MAPPING["reach"]["wrist"] > 0 else "up."))
                else:
                    name = {"1": "right", "2": "up", "3": "forward"}[e.key]
                    MAPPING["reach"]["axes"][name] *= -1
                    print(f"Reach {name}/opposite reversed.")
                MAPPING_FILE.write_text(json.dumps(MAPPING, indent=2) + "\n")
                return
            if "gain" in m:
                m["gain"] = -m["gain"]
            else:  # gripper: swap which pinch means open
                m["closed"], m["open"] = m["open"], m["closed"]
            MAPPING_FILE.write_text(json.dumps(MAPPING, indent=2) + "\n")
            print(f"{j} reversed; saved to mapping.json.")
        elif what:
            state[what] = True

    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("close_event", lambda e: state.update(quit=True))
    # Ctrl+C in the terminal: the window's event loop can swallow KeyboardInterrupt, so set the
    # quit flag directly. The loop then ends normally and the robot parks.
    import signal
    signal.signal(signal.SIGINT, lambda *_: state.update(quit=True))
    shown = None

    filters = make_filters(mode)
    backlash = {"target": Backlash(TARGET_BACKLASH), "tilt": Backlash(TILT_BACKLASH)}
    roll_gate, last_good = AngleGate(), {}
    neutral = None
    rng = load_range(mode)
    range_until, range_samples = None, []
    last_seen = 0.0
    last_sent = None
    t_start = time.perf_counter()
    last_ts = -1
    focal = None
    fps, frames, fps_t = 0.0, 0, time.perf_counter()
    side = POSE_ARM[args.side]
    rec = None
    if args.record:
        from recorder import Recorder
        rec = Recorder(None if args.robot_cam < 0 else args.robot_cam, int(os.environ.get("ROBOT_CAM_ROTATION", -90)),
                       {"mode": mode, "side": args.side, "mapping": MAPPING, "ready": ready, "range": rng,
                        "robot": bus is not None})
        print(f"Recording to {rec.dir.relative_to(HERE)}/")
    pose = None
    print(f"{mode} mode, {'robot untouched' if bus is None else 'robot connected'}. "
          "Click the window, hold a comfortable pose, press c, then space.")
    try:
        while not state["quit"]:
            ok, frame = cap.read()
            if not ok:
                continue
            small = cv2.resize(frame, (640, 360))          # NOT mirrored: models see the real you
            h, w = small.shape[:2]
            focal = focal or (w / 2) / math.tan(math.radians(HFOV_DEG / 2))
            now = time.perf_counter() - t_start
            ts = max(last_ts + 1, int(now * 1000))
            last_ts = ts
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
            hands = hand_model.detect_for_video(image, ts)

            raw, hand_i, pose = None, None, None
            if mode != "hand":
                pose = pose_model.detect_for_video(image, ts)
                if pose.pose_landmarks:
                    lm, wl = pose.pose_landmarks[0], pose.pose_world_landmarks[0]
                    if min(lm[i].visibility for i in side) >= MIN_VISIBLE:
                        # Your hand: the tracked hand nearest the pose model's wrist.
                        wx, wy = lm[side[2]].x, lm[side[2]].y
                        best = 0.12
                        for i, hl in enumerate(hands.hand_landmarks):
                            dd = math.hypot(hl[0].x - wx, hl[0].y - wy)
                            if dd < best:
                                best, hand_i = dd, i
                        raw = measure_arm([[wl[i].x, wl[i].y, wl[i].z] for i in side],
                                          None if hand_i is None else
                                          [[l.x, l.y, l.z] for l in hands.hand_world_landmarks[hand_i]],
                                          left=args.side == "left")
                        pts = [(int(lm[i].x * w), int(lm[i].y * h)) for i in side]
                        cv2.line(small, pts[0], pts[1], (255, 160, 0), 4)
                        cv2.line(small, pts[1], pts[2], (255, 160, 0), 4)
                        for pt in pts:
                            cv2.circle(small, pt, 6, (255, 255, 255), -1)
            elif hands.hand_landmarks:
                hand_i = 0
                raw = measure_hand(hands.hand_landmarks[0], hands.hand_world_landmarks[0], w, h, focal)

            f = None
            if raw is not None:
                raw = steady(raw, last_good, roll_gate)
                f = {k: filters[k](v, now) for k, v in raw.items()}
                if mode == "reach":
                    f = add_reach(f)
                last_seen = now
                if hand_i is not None:
                    pts = [(int(l.x * w), int(l.y * h)) for l in hands.hand_landmarks[hand_i]]
                    for a, b in BONES:
                        cv2.line(small, pts[a], pts[b], (80, 220, 80), 2)
                    for pt in pts:
                        cv2.circle(small, pt, 3, (255, 255, 255), -1)
            if state["calibrate"]:
                state["calibrate"] = False
                need = {"pan", "pitch"} if mode != "hand" else {"x"}
                if f is not None and need <= f.keys():
                    neutral = dict(f)
                    if kin is not None:
                        q_ik = kin.to_rad(goal)  # start the solver from where the robot is now
                    print("Centre set." + (f" Hand {f['dist'] * 100:.0f} cm from the camera." if "dist" in f else ""))
                else:
                    print("Can't see your " + ("arm and hand" if mode != "hand" else "hand") + " clearly; try again.")

            seen = now - last_seen < LOST_AFTER
            mirror = MAPPING.get("mirror", False)
            want, d = None, None
            if f is not None and neutral is not None:
                d = offsets(f, neutral)
                if range_until is not None:
                    range_samples.append(d)
                if mode == "reach":
                    want, q_new, reach_target = reach_targets(mapping, d, ready, kin, q_ik, r0, r0_elev, ik_lo, ik_hi,
                                                              bounds, rng, mirror, hold=goal, backlash=backlash,
                                                              band=band)
                    if state["live"]:
                        q_ik = q_new
                else:
                    want = targets(mapping, d, ready, bounds, rng, mirror, hold=goal)
            if not (want is not None and state["live"] and seen):
                last_sent = None
            if want is not None and state["live"] and seen:
                dt = min(0.2, now - last_sent) if last_sent is not None else 0.05
                goal = step_goal(goal, want, dt)
                last_sent = now
                if bus is not None:
                    try:
                        bus.sync_write("Goal_Position", goal, normalize=False)
                    except Exception:  # noqa: BLE001  a dropped packet; the next frame resends
                        pass

            if state["range"]:
                state["range"] = False
                if neutral is None:
                    print("Press c first (set the centre), then r.")
                else:
                    state["live"], range_until, range_samples = False, now + RANGE_SECONDS, []
                    print("Range: move as far as is comfortable in every direction.")
            if range_until is not None and now >= range_until:
                range_until = None
                if len(range_samples) > 30:
                    rng = fit_range(mode, range_samples)
                    print(f"Range saved to {range_file(mode).relative_to(HERE)}.")
                    if mode == "reach":
                        for k, name, unit, mul in [("swing", "swing left/right", "deg", 1), ("out", "reach out/in", "cm", 100),
                                                   ("height", "up/down", "cm", 100)]:
                            span = rng[k][1] - rng[k][0] if k in rng else 0.0
                            print(f"  {name:17s} you swept {span * mul:3.0f} {unit}"
                                  + ("" if span >= MIN_SPAN[k] else "  (too small, not used: sweep wider)"))
                        print(f"  -> base turns {swing_gain(mapping, rng):.1f} deg per deg you swing; gripper moves "
                              f"{reach_scale(mapping, rng, band):.2f} cm per cm out/in and up/down")
                    p = rng.get("pinch", (0, 0))
                    if p[1] - p[0] < MIN_SPAN["pinch"]:
                        print("  pinch: not fully closed and opened during the sweep, so not used")
                else:
                    print("Too few frames with you in view; range not changed. Press r to retry.")

            view = cv2.flip(small, 1)  # show it like a mirror; text goes on after the flip
            if neutral is None:
                status, colour = "hold a comfortable pose, press c", (0, 200, 255)
            elif range_until is not None:
                status, colour = (f"RANGE {range_until - now:4.1f}s: reach every way, twist, bend, pinch + open",
                                  (255, 120, 0))
            elif not state["live"]:
                status, colour = ("PAUSED - space to start" + ("" if rng else ", r to fit your range")
                                  + ", 1-6 reverse a joint"), (0, 200, 255)
            elif not seen:
                status, colour = "lost you - holding", (0, 0, 255)
            else:
                status, colour = "LIVE" + ("" if bus else " (robot untouched)"), (0, 220, 0)
            frames += 1
            if time.perf_counter() - fps_t >= 1.0:
                fps, frames, fps_t = frames / (time.perf_counter() - fps_t), 0, time.perf_counter()
            status += "   mirror " + ("ON" if mirror else "off") + f"   {fps:.0f} fps"
            lines = [status]
            if f is not None:
                if mode == "reach":
                    if reach_target is not None:
                        lines.append("gripper to: fwd {:+.0f} right {:+.0f} up {:+.0f} cm from ready".format(
                            *((reach_target - r0) * 100 * np.array([-1, 1, 1])))
                            + ("" if "pinch" in f else "  (hand not seen)"))
                    else:
                        lines.append("arm seen" + ("" if "pinch" in f else ", hand not seen"))
                elif mode == "arm":
                    lines.append("  ".join(f"{k} {f[k]:+4.0f}" for k in ["pan", "lift", "elbow", "pitch", "roll"] if k in f)
                                 + (f"  pinch {f['pinch']:.2f}" if "pinch" in f else "  (hand not seen)"))
                else:
                    lines.append(f"dist {f['dist'] * 100:4.0f} cm  pitch {f['pitch']:+4.0f}  "
                                 f"twist {f['twist']:+4.0f}  pinch {f['pinch']:.2f}")
            if want is not None:
                lines.append("robot: " + "  ".join(f"{j.split('_')[-1]} {goal[j] - ready[j]:+d}" for j in JOINTS[:5])
                             + f"  grip {goal['gripper']}")
            for i, text in enumerate(lines):
                y = 24 + 22 * i
                cv2.putText(view, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 4)
                cv2.putText(view, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            colour if i == 0 else (255, 255, 255), 1)
            if rec is not None:
                present = None
                if bus is not None:
                    try:
                        present = read_pose(bus)
                    except Exception:  # noqa: BLE001
                        pass
                rec.write(view, {"t": round(now, 4), "live": state["live"], "seen": seen,
                                 "ranging": range_until is not None, "mirror": mirror,
                                 "f": f, "d": d, "neutral": neutral, "target": reach_target,
                                 "q_ik": q_ik if mode == "reach" else None,
                                 "want": want, "goal": goal, "present": present},
                          pose, hands, hand_i)
            rgb = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
            if shown is None:
                shown = ax.imshow(rgb)
                plt.show(block=False)
            else:
                shown.set_data(rgb)
            fig.canvas.draw_idle()
            fig.canvas.flush_events()
    except KeyboardInterrupt:
        pass
    finally:
        print(f"Stopping ({fps:.0f} fps at the end).")
        if rec is not None:
            rec.close()
        cap.release()
        hand_model.close()  # else MediaPipe prints a harmless TypeError while Python exits
        if pose_model is not None:
            pose_model.close()
        plt.close("all")
        if bus is not None:
            from arm import park
            try:
                bus.sync_write("Torque_Limit", {j: 1000 for j in JOINTS}, normalize=False, num_retry=3)
                print("Returning to rest...")
                park(bus, hold=False)
            finally:
                bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
