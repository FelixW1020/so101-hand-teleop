"""Replay a --record session through the current code and mapping, without the robot or camera.

    $PY replay.py                       # the newest recording
    $PY replay.py recordings/<date-time>

Recomputes every measurement from the logged landmarks, then the robot goals (same filters,
easing, speed limit and inverse kinematics as live), and compares the gripper tip's path with the
session as recorded:
    shake   wobble left in the gripper's path after removing its smooth motion (mm)
    delay   how far the gripper trails where your fingertips went (ms)
    error   mean distance from where your fingertips went, scaled to the robot (mm)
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
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    fit = "--fit-range" in sys.argv  # use this session's own movement as the range sweep (as if r were redone)
    d = Path(args[0]) if args else sorted((HERE / "recordings").iterdir())[-1]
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
    band = ht.load_band(kin, q_ready, lo, hi, m["floor"])

    def fit_session_range():
        filters, gate, last_good, neutral, ln, smp = ht.make_filters("reach"), ht.AngleGate(), {}, None, None, []
        for e in log:
            if "pose_world" not in e or e["neutral"] is None:
                continue
            hw = e["hands_world"][e["hand_i"]] if e.get("hand_i") is not None else None
            raw = ht.steady(ht.measure_arm([e["pose_world"][i] for i in side], hw, left=meta["side"] == "left"), last_good, gate)
            f = ht.add_reach({k: filters[k](v, e["t"]) for k, v in raw.items()})
            if e["neutral"] != ln:
                ln, neutral = e["neutral"], dict(f)
            if e["live"]:
                smp.append(ht.offsets(f, neutral))
        out = {}
        for k in {k for s in smp for k in s}:
            v = np.array([s[k] for s in smp if k in s])
            out[k] = (float(np.percentile(v, 5)), float(np.percentile(v, 95)))
        print("range from this session: out", np.round(out["out_abs"], 3), "height", np.round(out["height_abs"], 3))
        return out

    def tip(goal):
        return kin.tip_and_dir(kin.to_rad(goal))[0]

    def run(raw_target: bool = False):
        """Replay; returns per-live-frame (time, gripper tip from the goal sent, target, roll goal).
        raw_target: no smoothing at all (the reference 'where you really were' is built from it)."""
        filters = ht.make_filters("reach")
        backlash = None if raw_target else {"target": ht.Backlash(ht.TARGET_BACKLASH),
                                            "tilt": ht.Backlash(ht.TILT_BACKLASH)}
        gate, last_good = ht.AngleGate(), {}
        q, goal, last = q_ready.copy(), dict(ready), None
        logged_neutral = neutral = None
        out = []
        for e in log:
            if "pose_world" not in e or e["neutral"] is None:
                last = None
                continue
            pw = e["pose_world"]
            hw = e["hands_world"][e["hand_i"]] if e.get("hand_i") is not None else None
            raw = ht.steady(ht.measure_arm([pw[i] for i in side], hw, left=meta["side"] == "left"), last_good, gate)
            f = ht.add_reach(dict(raw) if raw_target else {k: filters[k](v, e["t"]) for k, v in raw.items()})
            if e["neutral"] != logged_neutral:  # c was pressed here: recompute the centre with today's code
                logged_neutral, neutral = e["neutral"], dict(f)
            if not e["live"]:
                last = None
                continue
            off = ht.offsets(f, neutral)
            want, q, target = ht.reach_targets(m, off, ready, kin, q, r0, r0_elev, lo, hi, bounds, rng,
                                               e["mirror"], hold=goal, backlash=backlash, band=band)
            dt = min(0.2, e["t"] - last) if last is not None else 0.05
            goal = ht.step_goal(goal, want, dt)
            last = e["t"]
            asked = (r0_elev + m.get("wrist", 1) * off["tilt"]) if "tilt" in off else None
            out.append((e["t"], tip(goal), target, want["wrist_roll"], goal,
                        asked, float(np.degrees(kin.elevation(kin.to_rad(goal))))))
        return out

    if fit:
        rng = fit_session_range()
    new = run()
    if not new:
        print(f"{d.name}: no frames where the robot was following (space never pressed?)")
        return
    # Reference path: the raw (unsmoothed) target, smoothed afterwards without delay (centred 9-frame
    # average), i.e. where your fingertips really went, minus the frame-to-frame noise.
    ref_raw = np.array([o[2] for o in run(raw_target=True)])
    k = 9
    ref = np.array([np.convolve(ref_raw[:, i], np.ones(k) / k, mode="same") for i in range(3)]).T
    t = np.array([o[0] for o in new])
    old = np.array([tip(e["goal"]) for e in log if e["live"] and e["neutral"] is not None
                    and "pose_world" in e and e["goal"]])

    def shake(path):  # wobble left after removing the smooth motion, mm
        p = np.asarray(path)
        sm = np.array([np.convolve(p[:, i], np.ones(5) / 5, mode="same") for i in range(3)]).T
        return float(np.linalg.norm((p - sm)[4:-4], axis=1).mean() * 1000)

    def lag(path):  # delay (ms) that best lines the gripper up with the reference, and error then
        p = np.asarray(path)[k:-k]
        r = ref[k:-k]
        errs = [np.linalg.norm(p[s:] - r[: len(r) - s], axis=1).mean() for s in range(0, 15)]
        s = int(np.argmin(errs))
        return s * float(np.median(np.diff(t))) * 1000, errs[s] * 1000, errs[0] * 1000

    tips = [o[1] for o in new]
    print(f"{d.name}: {len(new)} live frames, scale {ht.reach_scale(m, rng, band):.2f}, "
          f"swing x{ht.swing_gain(m, rng):.1f}")
    print("gripper tip (from the goals sent)   shake mm   delay ms   error mm (now)")
    for name, path in [("session as recorded", old), ("current code", tips)]:
        if len(path) > 2 * k + 15:
            dl, e_best, e_now = lag(path)
            print(f"  {name:32s} {shake(path):6.1f}   {dl:7.0f}   {e_now:6.1f}")
    arm4 = ht.JOINTS[:4]
    def travel(goals):  # how much the shoulder/elbow/wrist goals move per second, degrees (flailing shows here)
        g = np.array([[x[j] for j in arm4] for x in goals]) / 11.375
        return np.abs(np.diff(g, axis=0)).sum(0) / (t[-1] - t[0])
    old_goals = [e["goal"] for e in log if e["live"] and e["neutral"] is not None and "pose_world" in e and e["goal"]]
    print("joint travel deg/s (pan lift elbow wrist):  session", travel(old_goals).round(0),
          "  now", travel([o[4] for o in new]).round(0))
    tl = [(max(-89, min(89, o[5])), o[6]) for o in new if o[5] is not None]
    if tl:
        tl = np.array(tl)
        print(f"gripper tilt: you asked {tl[:, 0].min():+.0f}..{tl[:, 0].max():+.0f} deg, robot gave "
              f"{tl[:, 1].min():+.0f}..{tl[:, 1].max():+.0f}; mean miss {np.abs(tl[:, 0] - tl[:, 1]).mean():.0f} deg, "
              f"correlation {np.corrcoef(tl[:, 0], tl[:, 1])[0, 1]:.2f}")
    r = np.abs(np.diff([o[3] for o in new]))
    print(f"wrist roll goal jumps over 100 raw in one frame: {(r > 100).sum()}")
    miss = np.array([np.linalg.norm(o[1] - o[2]) for o in new]) * 100
    el = np.array([np.degrees(kin.to_rad(o[4])[2]) for o in new])
    print(f"gripper short of its target: mean {miss.mean():.1f} cm, over 3 cm {np.mean(miss > 3) * 100:.0f}% of frames; "
          f"elbow used {np.percentile(el, 5):.0f}..{np.percentile(el, 95):.0f} deg")
    print(f"lowest gripper target: {min(o[2][2] for o in new) * 100:.1f} cm (floor {m['floor'] * 100:.1f})")


if __name__ == "__main__":
    main()
