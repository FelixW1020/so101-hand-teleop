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
           lo: np.ndarray, hi: np.ndarray, tilt_weight: float = 1.0) -> np.ndarray:
        """Inverse kinematics on pan, lift, elbow and wrist_flex (wrist_roll is set directly).

        A bounded optimisation (L-BFGS-B, so joint limits are hard limits) of
            |tip - target|^2                      position first (metres)
          + 1e-4 * tilt_weight * (tilt error)^2   gripper tilt, a soft wish (30 deg off ~ 5 mm off)
          + 1e-5 * |q - q0|^2                     stay near the last pose: smooth, no jumping
        starting from the last pose. An unreachable target leaves the tip as close as it can get."""
        from scipy.optimize import minimize

        x0 = q0[:4].copy()
        roll = q0[4]
        wt = 1e-4 * tilt_weight if tilt is not None else 0.0

        def cost(x):
            q = np.append(x, roll)
            p, d = self.tip_and_dir(q)
            c = float(np.sum((p - target) ** 2)) + 1e-5 * float(np.sum((x - x0) ** 2))
            if wt:
                c += wt * (math.asin(float(np.clip(d[2], -1, 1))) - tilt) ** 2
            return c

        res = minimize(cost, x0, method="L-BFGS-B", bounds=list(zip(lo[:4], hi[:4])),
                       options={"maxiter": 60, "ftol": 1e-12, "gtol": 1e-9, "eps": 1e-6})
        q = q0.copy()
        q[:4] = res.x
        return q


def load(calibration_path: Path) -> SO101:
    return SO101(json.loads(calibration_path.read_text()))
