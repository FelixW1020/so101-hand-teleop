"""From your movements to motor goals.

    measurements (tracking.py) -> offsets from your centre pose -> goals for the six motors

The Controller at the bottom runs the whole chain, one camera picture at a time. The live program and
the replay tool both use it, so a recorded session replays exactly as it would run.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .arm import JOINTS, STOP_MARGIN, Calibration
from .kinematics import ARM, SO101, reach_band
from .tracking import AngleGate, Seen, add_reach, make_filters, measure, steady

RANGE_SECONDS = 10
ANGLES = {"pan", "twist", "roll", "swing"}   # wrap around at +-180
MIRRORED = {"x", "pan", "twist", "roll"}     # left/right measurements: the mirror setting flips them
ABSOLUTE = {"pinch", "flex"}                 # used as they are, not as offsets from the centre pose

# Fastest a goal may move, raw units per second (11.4 raw = 1 deg): ~50 deg/s for the arm.
MAX_SPEED = {"shoulder_pan": 570, "shoulder_lift": 570, "elbow_flex": 570, "wrist_flex": 680,
             "wrist_roll": 570, "gripper": 2000}
# Steadiness (tuned by replaying recorded sessions): target backlash (metres, robot side; tilt deg)
# and the goal's easing time constant (s).
TARGET_BACKLASH = 0.006
TILT_BACKLASH = 4.0
GOAL_EASE = 0.12
IK_STEP_DEG = 6.0      # the solver may move each joint at most this far per frame: no jumping to another pose
LOST_AFTER = 0.3       # seconds without tracking before the robot holds
# Range sweeps smaller than this are ignored
MIN_SPAN = {"out": 0.08, "height": 0.08, "out_abs": 0.08, "height_abs": 0.08, "swing": 15.0, "pinch": 0.3}
ROBOT_SWING = 73.0     # degrees of base turn that 55 recorded pick-and-place demos used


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


def step_goal(goal: dict, want: dict, dt: float) -> dict:
    """Ease the goal toward the wanted pose (time constant GOAL_EASE s), never faster than MAX_SPEED.
    Easing rounds off what jitter is left; a hard speed cap alone passed it straight to the motors."""
    a = 1.0 - math.exp(-dt / GOAL_EASE)
    return {j: goal[j] + int(round(max(-MAX_SPEED[j] * dt, min(MAX_SPEED[j] * dt, a * (want[j] - goal[j])))))
            for j in JOINTS}


def joint_bounds(mapping: dict, ready: dict[str, int], calibration: Calibration) -> dict[str, tuple[int, int]]:
    """How far each motor may go: inside its end stops, and within `limit` of the ready pose."""
    out = {}
    for j in JOINTS:
        r = calibration.joints[j]
        lo, hi = max(0, r.low + STOP_MARGIN), min(4095, r.high - STOP_MARGIN)
        m = mapping.get(j)
        if m is None:
            pass
        elif "limit" in m:
            lo, hi = max(lo, ready[j] - m["limit"]), min(hi, ready[j] + m["limit"])
        else:  # gripper: between its closed and open settings
            lo, hi = max(lo, min(m["closed"], m["open"])), min(hi, max(m["closed"], m["open"]))
        out[j] = (lo, hi)
    return out


def fit_range(samples: list[dict[str, float]]) -> dict[str, tuple[float, float]]:
    """Your comfortable reach each way (5th-95th percentile, so one glitchy frame doesn't count)."""
    rng = {}
    for k in {k for smp in samples for k in smp}:
        v = np.array([s[k] for s in samples if k in s])
        rng[k] = (float(np.percentile(v, 5)), float(np.percentile(v, 95)))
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


def band_limits(band: dict | None, z: float) -> tuple[float, float]:
    if not band:
        return 0.13, 0.38
    return (float(np.interp(z, band["z"], band["rmin"])), float(np.interp(z, band["z"], band["rmax"])))


def reach_targets(m: dict, d: dict[str, float], ready: dict[str, int], kin, q: np.ndarray,
                  r0: np.ndarray, r0_elev: float, lo: np.ndarray, hi: np.ndarray, bounds, rng=None, mirror=False,
                  hold: dict[str, int] | None = None, backlash: dict | None = None, band: dict | None = None):
    """Reach mode. Your fingertips' swing, distance out and height (add_reach), as offsets from the
    centre pose, move the gripper from the ready pose: swing turns it around the base, out moves it
    away from the base, height moves it up. The target is kept inside `band` (reach_band:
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


def load_band(kin: SO101, q_ready, lo, hi, floor: float, cache: Path | None) -> dict:
    """kinematics.reach_band for this arm, ready pose and limits. Takes ~2 s, so it's kept in a file."""
    key = hashlib.sha1(np.round(np.concatenate([q_ready, lo, hi, [floor]]), 5).tobytes()).hexdigest()[:12]
    if cache is not None:
        try:
            band = json.loads(cache.read_text())
            if band.get("key") == key:
                return band
        except (OSError, ValueError):
            pass
    band = reach_band(kin, q_ready, lo, hi, floor)
    if len(band["z"]) < 3:
        raise ValueError("The arm can't move up and down from its ready pose. Choose another one with "
                         "`so101-teleop set-ready` (gripper clear of the table, every joint with room to move).")
    band["key"] = key
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(band) + "\n")
    return band


class Step(NamedTuple):
    """What came of one camera picture."""

    measured: dict | None      # the smoothed measurements
    offsets: dict | None       # the same, from the centre pose
    hand: int | None           # which tracked hand was used
    seen: bool                 # are you in view (now, or a moment ago)?
    want: dict | None          # where the motors should end up, raw
    goal: dict                 # where to send them this instant (eased, speed-limited), raw
    send: bool                 # following: send `goal` to the arm
    target: np.ndarray | None  # reach mode: the gripper's target, metres


class Controller:
    """Turns what the camera sees into motor goals. Knows nothing about cameras, windows or cables."""

    def __init__(self, mode: str, side: str, mapping: dict, ready_pose: dict[str, float], calibration: Calibration,
                 goal: dict[str, int] | None = None, swept_range: dict | None = None, band_cache: Path | None = None):
        self.mode, self.side, self.calibration = mode, side, calibration
        self.ready = calibration.inside(calibration.raw(ready_pose))
        self.goal = dict(goal or self.ready)
        self.range = {k: tuple(v) for k, v in swept_range.items()} if swept_range else None
        self.use(mapping)
        self.kin = SO101(calibration)
        self.q = self.kin.to_rad(self.ready)
        self.tip_ready, direction = self.kin.tip_and_dir(self.q)
        self.tilt_ready = math.degrees(math.asin(float(direction[2])))  # how far the gripper points down at ready
        self.lo = self.kin.to_rad({j: self.bounds[j][0] for j in ARM})
        self.hi = self.kin.to_rad({j: self.bounds[j][1] for j in ARM})
        self.band = (load_band(self.kin, self.q, self.lo, self.hi, self.mapping["floor"], band_cache)
                     if mode == "reach" else None)
        self.filters = make_filters(mode)
        self.backlash = {"target": Backlash(TARGET_BACKLASH), "tilt": Backlash(TILT_BACKLASH)}
        self.roll_gate, self.last_good = AngleGate(), {}
        self.centre: dict | None = None
        self.live = False
        self.target = None
        self.last_seen = -math.inf
        self.last_sent = None
        self.measured = None
        self.sweep_ends, self.sweep = None, []

    def use(self, mapping: dict) -> None:
        """Take over changed settings (a reversed joint, the mirror, another scale)."""
        self.mirror = mapping.get("mirror", False)
        self.mapping = m = json.loads(json.dumps(mapping[self.mode]))
        grip = self.calibration.joints["gripper"]
        for k in ("closed", "open"):  # % of the gripper's travel -> raw
            m["gripper"][k] = round(grip.low + (grip.high - grip.low) * m["gripper"][k] / 100)
        self.bounds = joint_bounds(m, self.ready, self.calibration)
        self.floor = mapping["reach"]["floor"]

    # ---- what the keys do ----
    def set_centre(self) -> bool:
        """The pose you hold now means "the robot's ready pose". False if you aren't fully in view."""
        need = {"x"} if self.mode == "hand" else {"pan", "pitch"}
        if self.measured is None or not need <= self.measured.keys():
            return False
        self.centre = dict(self.measured)
        self.q = self.kin.to_rad(self.goal)  # start the solver from where the robot is now
        return True

    def start_sweep(self, now: float) -> bool:
        if self.centre is None:
            return False
        self.live, self.sweep_ends, self.sweep = False, now + RANGE_SECONDS, []
        return True

    def finish_sweep(self, now: float) -> dict | None:
        """None while sweeping (or not). Once, when the time is up: the range, or {} if you were hardly in view."""
        if self.sweep_ends is None or now < self.sweep_ends:
            return None
        self.sweep_ends = None
        if len(self.sweep) <= 30:
            return {}
        self.range = fit_range(self.sweep)
        return self.range

    def pause_at(self, present: dict[str, int]) -> None:
        """Stop following and go on from where the arm really is. The gripper keeps its grip."""
        self.live = False
        self.goal = {**present, "gripper": self.goal["gripper"]}

    # ---- one picture ----
    def step(self, seen: Seen, now: float, centre: bool = False) -> Step:
        """centre: take the pose in this very picture as the centre pose (the c key)."""
        raw, hand = measure(seen, self.mode, self.side)
        f = d = want = None
        if self.mode == "reach" and raw is not None and hand is None:
            # Your arm is in view but your hand isn't, and the target is your fingertips. For a moment take the hand to
            # be held as it was; after that you count as gone. (Following the wrist instead made the gripper jump 11 cm,
            # mostly down, and it happened 123 times in 33 sessions.)
            raw = {**self.last_good, **raw} if now - self.last_seen < LOST_AFTER else None
        elif raw is not None:
            self.last_seen = now
        if raw is not None:
            raw = steady(raw, self.last_good, self.roll_gate, now)
            if self.mode == "reach" and "gx" not in raw:  # never yet saw clearly where the fingertips are
                raw = None
        if raw is not None:
            f = {k: self.filters[k](v, now) for k, v in raw.items()}
            if self.mode == "reach":
                f = add_reach(f)
        self.measured = f
        if centre:
            self.set_centre()
        in_view = now - self.last_seen < LOST_AFTER
        if f is not None and self.centre is not None:
            d = offsets(f, self.centre)
            if self.sweep_ends is not None:
                self.sweep.append(d)
            if self.mode == "reach":
                want, q, self.target = reach_targets(
                    self.mapping, d, self.ready, self.kin, self.q, self.tip_ready, self.tilt_ready, self.lo, self.hi,
                    self.bounds, self.range, self.mirror, hold=self.goal, backlash=self.backlash, band=self.band)
                if self.live:
                    self.q = q
            else:
                want = targets(self.mapping, d, self.ready, self.bounds, self.range, self.mirror, hold=self.goal)
        send = want is not None and self.live and in_view
        if send:
            dt = min(0.2, now - self.last_sent) if self.last_sent is not None else 0.05
            goal = step_goal(self.goal, want, dt)
            self.goal = goal if self.mode == "reach" else self._off_the_table(goal)
        self.last_sent = now if send else None
        return Step(f, d, hand, in_view, want, dict(self.goal), send, self.target)

    def _off_the_table(self, goal: dict[str, int]) -> dict[str, int]:
        """The arm and hand modes copy angles and know nothing of heights. Joints that would take the gripper below the
        floor wait; the others go on."""
        if self.kin.clearance(goal) >= self.floor:
            return goal
        waiting = ["shoulder_lift", "elbow_flex", "wrist_flex"]
        out = {**goal, **{j: self.goal[j] for j in waiting}}
        height = self.kin.clearance(out)
        for j in waiting * 2:  # twice: one joint going up can make room for another going down
            new = {**out, j: goal[j]}
            h = self.kin.clearance(new)
            if h >= min(self.floor, height):
                out, height = new, h
        return out
