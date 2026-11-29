"""Replay a --record session through the current code and mapping, without the robot or camera.

    $PY replay.py                       # the newest recording
    $PY replay.py recordings/<date-time>

Recomputes every measurement from the logged landmarks, then the robot goals (same filters,
speed limit and inverse kinematics as live), and compares them with what happened in the session:
how far the goals trailed your hand, how often the wrist roll jumped, and the lowest gripper target.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import hand_teleop as ht
import kinematics
from arm import CALIBRATION

HERE = Path(__file__).resolve().parent


def main() -> None:
    d = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted((HERE / "recordings").iterdir())[-1]
    meta = json.loads((d / "meta.json").read_text())
    log = [json.loads(l) for l in (d / "log.jsonl").open()]
    m = ht.MAPPING["reach"]
    ready = {j: int(v) for j, v in meta["ready"].items()}
    rng = {k: tuple(v) for k, v in meta["range"].items()} if meta["range"] else None
    bounds = ht.joint_bounds(m, ready)
    kin = kinematics.load(CALIBRATION)
    q_ready = kin.to_rad(ready)
    r0, r0_dir = kin.tip_and_dir(q_ready)
    r0_elev = float(np.degrees(np.arcsin(r0_dir[2])))
    lo = kin.to_rad({j: bounds[j][0] for j in kinematics.ARM})
    hi = kin.to_rad({j: bounds[j][1] for j in kinematics.ARM})
    side = ht.POSE_ARM[meta["side"]]

    filters = {k: ht.OneEuro(1.0, 0.004) for k in ["pan", "lift", "elbow", "pitch", "roll", "tilt"]}
    filters.update({k: ht.OneEuro(1.0, 0.5) for k in ["hx", "hy", "hz", "gx", "gy", "gz"]})
    filters["pinch"] = ht.OneEuro(min_cutoff=2.0, beta=0.1)
    gate, last_good = ht.AngleGate(), {}
    q, goal, last = q_ready.copy(), dict(ready), None
    logged_neutral = neutral = None
    lag_new, lag_old, rolls, zs = [], [], [], []
    for e in log:
        if "pose_world" not in e or e["neutral"] is None:
            last = None
            continue
        pw = e["pose_world"]
        hw = e["hands_world"][e["hand_i"]] if e.get("hand_i") is not None else None
        raw = ht.measure_arm([pw[i] for i in side], hw)
        raw = ht.steady(raw, last_good, gate)
        f = {k: filters[k](v, e["t"]) for k, v in raw.items()}
        if e["neutral"] != logged_neutral:  # c was pressed here: recompute the centre with today's code
            logged_neutral, neutral = e["neutral"], dict(f)
        if not e["live"]:
            last = None
            continue
        off = ht.offsets(f, neutral)
        want, q, target = ht.reach_targets(m, off, ready, kin, q, r0, r0_elev, lo, hi, bounds, rng,
                                           e["mirror"], hold=goal)
        dt = min(0.2, e["t"] - last) if last is not None else 0.05
        goal = {j: goal[j] + int(np.clip(want[j] - goal[j], -ht.MAX_SPEED[j] * dt, ht.MAX_SPEED[j] * dt))
                for j in ht.JOINTS}
        last = e["t"]
        lag_new.append([abs(want[j] - goal[j]) for j in ht.JOINTS])
        lag_old.append([abs(e["want"][j] - e["goal"][j]) for j in ht.JOINTS])
        rolls.append(want["wrist_roll"])
        zs.append(target[2])
    if not zs:
        print(f"{d.name}: no frames where the robot was following (space never pressed?)")
        return
    lag_new, lag_old = np.array(lag_new), np.array(lag_old)
    print(f"{d.name}: {len(zs)} live frames, scale {ht.reach_scale(m, rng):.2f}")
    print("goal trailing your hand, 95th percentile, raw units (11.4 = 1 deg):")
    for i, j in enumerate(ht.JOINTS):
        print(f"  {j:14s} session {np.percentile(lag_old[:, i], 95):5.0f}   now {np.percentile(lag_new[:, i], 95):5.0f}")
    r = np.abs(np.diff(rolls))
    print(f"wrist roll target jumps over 100 raw in one frame: {(r > 100).sum()}")
    print(f"lowest gripper target: {min(zs) * 100:.1f} cm (floor {m['floor'] * 100:.1f})")


if __name__ == "__main__":
    main()
