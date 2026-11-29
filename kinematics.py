"""SO-101 forward and inverse kinematics from the robot's URDF, in plain numpy.

Joint angles follow LeRobot's degree convention: 0 deg = the middle of the joint's calibrated range,
deg = (raw - mid) * 360 / 4095. robot/so101_new_calib.urdf (from TheRobotStudio/SO-ARM100) is
defined in that same convention, which is what LeRobot's own end-effector examples use.
Lengths in metres; the base frame has z pointing up.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
URDF = HERE / "robot/so101_new_calib.urdf"
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


def _rpy(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _tf(xyz, rpy) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = _rpy(*rpy)
    t[:3, 3] = xyz
    return t


def _rot_z(q: float) -> np.ndarray:
    t = np.eye(4)
    c, s = math.cos(q), math.sin(q)
    t[:2, :2] = [[c, -s], [s, c]]
    return t


class SO101:
    def __init__(self, calibration: dict):
        root = ET.parse(URDF).getroot()
        joints = {j.get("name"): j for j in root.findall("joint")}

        def origin(j):
            o = j.find("origin")
            return _tf([float(v) for v in o.get("xyz").split()], [float(v) for v in o.get("rpy").split()])

        self.origins = [origin(joints[n]) for n in ARM]
        self.tip = origin(joints["gripper_frame_joint"])  # between the jaw tips
        for n in ARM:  # every arm joint turns about its own z axis
            assert joints[n].find("axis").get("xyz").split() == ["0", "0", "1"], n
        self.pan_xy = self.origins[0][:2, 3]  # where the base turns, seen from above
        self.mid = {n: (calibration[n]["range_min"] + calibration[n]["range_max"]) / 2 for n in ARM}

    # raw motor units <-> radians in the URDF convention
    def to_rad(self, raw: dict[str, int]) -> np.ndarray:
        return np.array([math.radians((raw[n] - self.mid[n]) * 360 / 4095) for n in ARM])

    def to_raw(self, q: np.ndarray) -> dict[str, int]:
        return {n: int(round(math.degrees(q[i]) * 4095 / 360 + self.mid[n])) for i, n in enumerate(ARM)}

    def frames(self, q: np.ndarray) -> list[np.ndarray]:
        """World transform after each joint (pan, lift, elbow, wrist_flex, wrist_roll), then the tip."""
        t, out = np.eye(4), []
        for o, qi in zip(self.origins, q):
            t = t @ o @ _rot_z(qi)
            out.append(t)
        out.append(t @ self.tip)
        return out

    def tip_and_dir(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Jaw-tip position, and the direction the gripper points (wrist joint -> jaw tip)."""
        f = self.frames(q)
        tip, wrist = f[-1][:3, 3], f[3][:3, 3]
        d = tip - wrist
        return tip, d / np.linalg.norm(d)

    def elevation(self, q: np.ndarray) -> float:
        """How far the gripper points up (+) or down (-) from horizontal, radians."""
        return math.asin(float(np.clip(self.tip_and_dir(q)[1][2], -1, 1)))

    def ik(self, q0: np.ndarray, target: np.ndarray, tilt: float | None,
           lo: np.ndarray, hi: np.ndarray, tilt_weight: float = 1e-4,
           max_step: float | None = None) -> np.ndarray:
        """Inverse kinematics on pan, lift, elbow and wrist_flex (wrist_roll is set directly).

        A bounded optimisation (L-BFGS-B, so joint limits are hard limits) of
            |tip - target|^2                      position first (metres)
          + tilt_weight * (tilt error)^2          gripper tilt (radians); 1e-4: 30 deg off ~ 5 mm off
          + 1e-5 * |q - q0|^2                     stay near the last pose: smooth, no jumping
        starting from the last pose. An unreachable target leaves the tip as close as it can get.
        max_step (radians): each joint stays within this of the last pose, so the arm can't jump to a
        different way of reaching the same point; a far target is reached over several frames."""
        from scipy.optimize import minimize

        x0 = q0[:4].copy()
        roll = q0[4]
        wt = tilt_weight if tilt is not None else 0.0

        def cost(x):
            q = np.append(x, roll)
            p, d = self.tip_and_dir(q)
            c = float(np.sum((p - target) ** 2)) + 1e-5 * float(np.sum((x - x0) ** 2))
            if wt:
                c += wt * (math.asin(float(np.clip(d[2], -1, 1))) - tilt) ** 2
            return c

        lo4, hi4 = np.array(lo[:4], float), np.array(hi[:4], float)
        if max_step is not None:
            lo4 = np.minimum(np.maximum(lo4, x0 - max_step), x0)
            hi4 = np.maximum(np.minimum(hi4, x0 + max_step), x0)
        res = minimize(cost, x0, method="L-BFGS-B", bounds=list(zip(lo4, hi4)),
                       options={"maxiter": 60, "ftol": 1e-12, "gtol": 1e-9, "eps": 1e-6})
        q = q0.copy()
        q[:4] = res.x
        return q


def load(calibration_path: Path) -> SO101:
    return SO101(json.loads(calibration_path.read_text()))


def reach_band(kin: SO101, q_ready: np.ndarray, lo: np.ndarray, hi: np.ndarray, floor: float,
               top: float = 0.34, room_deg: float = 3.0) -> dict:
    """Where the gripper can go *without the arm changing how it's bent*: for each height, the
    closest and farthest distance from the base's turning axis that inverse kinematics reaches by
    moving there gradually from the ready pose (as it does live), with every joint at least
    room_deg inside its limits. Closer in than this, the arm would have to fold against its limits
    or flip over, and that is where it thrashed. Returns {"z": [...], "rmin": [...], "rmax": [...]}."""
    room = math.radians(room_deg)
    lo_in, hi_in = lo + room, hi - room

    def solve(q, r, z):
        target = np.array([kin.pan_xy[0] - r, 0.0, z])
        for _ in range(4):
            q = kin.ik(q, target, None, lo_in, hi_in)
        return q, float(np.linalg.norm(kin.tip_and_dir(q)[0] - target))

    tip0 = kin.tip_and_dir(q_ready)[0]
    r_ready = float(np.hypot(tip0[0] - kin.pan_xy[0], tip0[1] - kin.pan_xy[1]))
    q_ready = q_ready.copy()
    q_ready[0] = 0.0
    zs = list(np.arange(floor, top + 1e-9, 0.02))
    out = {"z": [], "rmin": [], "rmax": []}
    for z in zs:
        q, err = q_ready, 0.0
        for zz in np.linspace(tip0[2], z, 8):          # move to this height at the ready distance
            q, err = solve(q, r_ready, zz)
        if err > 0.005:
            continue
        edges = []
        for step in (-0.01, 0.01):                      # then walk in, and out, a centimetre at a time
            qq, r = q, r_ready
            while 0.02 < r + step < 0.5:
                q2, e = solve(qq, r + step, z)
                if e > 0.004:
                    break
                qq, r = q2, r + step
            edges.append(r)
        out["z"].append(round(float(z), 3))
        out["rmin"].append(round(edges[0], 3))
        out["rmax"].append(round(edges[1], 3))
    return out


def tilt_range(kin: SO101, q_ready: np.ndarray, lo: np.ndarray, hi: np.ndarray, band: dict,
               room_deg: float = 3.0, step_deg: float = 5.0) -> dict:
    """How far down and up the gripper can point at each place in the reach band, on the same arm
    bend (moving there gradually from the ready pose, every joint room_deg inside its limits).
    The arm has one spare movement for tilt once position is fixed, and joint limits cap it: far
    out the gripper can't point steeply down. Asking for more made the solver give up 5-10 cm of
    position for it. Returns {"z": [...], "r": [[...] per z], "down": [[...]], "up": [[...]]} (deg)."""
    room = math.radians(room_deg)
    lo_in, hi_in = lo + room, hi - room
    step = math.radians(step_deg)

    def solve(q, r, z, tilt, w):
        target = np.array([kin.pan_xy[0] - r, 0.0, z])
        for _ in range(3):
            q = kin.ik(q, target, tilt, lo_in, hi_in, tilt_weight=w)
        ok = np.linalg.norm(kin.tip_and_dir(q)[0] - target) < 0.004
        if tilt is not None:
            ok = ok and abs(kin.elevation(q) - tilt) < math.radians(2.5)
        return q, ok

    tip0 = kin.tip_and_dir(q_ready)[0]
    r_ready = float(np.hypot(tip0[0] - kin.pan_xy[0], tip0[1] - kin.pan_xy[1]))
    q0 = q_ready.copy()
    q0[0] = 0.0
    out = {"z": [], "r": [], "down": [], "up": []}
    for z, rmin, rmax in zip(band["z"], band["rmin"], band["rmax"]):
        q = q0
        for zz in np.linspace(tip0[2], z, 8):
            q, _ = solve(q, r_ready, zz, None, 0)
        rs = np.round(np.arange(rmin, rmax + 1e-9, 0.01), 3)
        start = int(np.argmin(np.abs(rs - min(max(r_ready, rmin), rmax))))
        row = {}
        for order in (range(start, len(rs)), range(start, -1, -1)):
            qr = q
            for i in order:
                qr, _ = solve(qr, rs[i], z, None, 0)
                lim = []
                for sgn in (-1, 1):                 # down, then up
                    qq, t = qr, kin.elevation(qr)
                    while abs(t + sgn * step) < math.radians(89.9):
                        q2, ok = solve(qq, rs[i], z, t + sgn * step, 0.05)
                        if not ok:
                            break
                        qq, t = q2, t + sgn * step
                    lim.append(round(math.degrees(t), 1))
                row[float(rs[i])] = lim
        rr = sorted(row)
        out["z"].append(z)
        out["r"].append(rr)
        out["down"].append([row[r][0] for r in rr])
        out["up"].append([row[r][1] for r in rr])
    return out
