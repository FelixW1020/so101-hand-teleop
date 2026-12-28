"""Run a recorded session through the current code and settings, without the robot or a camera.

    so101-teleop replay                        the newest recording in ./so101-recordings
    so101-teleop replay so101-recordings/<date-time>

Every measurement is made again from the logged tracking points, and then the motor goals, with the
same Controller as live. The path of the gripper's tips is compared with the session as recorded:
    shake   wobble left in the gripper's path after removing its smooth motion
    delay   how far the gripper trails where your fingertips went
    error   mean distance from where your fingertips went, scaled to the robot
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .arm import JOINTS, RAW_PER_DEGREE, ArmError, Calibration
from .control import Controller, fit_range, reach_scale, swing_gain
from .settings import Settings
from .tracking import Seen

SMOOTHING = 9  # frames, for the reference path


def load(folder: Path) -> tuple[dict, list[dict]]:
    meta = json.loads((folder / "meta.json").read_text())
    with (folder / "log.jsonl").open() as f:
        return meta, [json.loads(line) for line in f]


def seen_in(entry: dict) -> Seen:
    return Seen(entry.get("pose_img"), entry.get("pose_world"), entry.get("hands_img") or [], entry.get("hands_world") or [])


def play(log: list[dict], controller: Controller, smooth: bool = True) -> list[tuple[dict, object]]:
    """(log entry, Step) for every picture in which the robot was following. smooth=False: what the camera saw,
    with no filtering at all."""
    if not smooth:
        controller.filters = {k: (lambda v, t: v) for k in controller.filters}
        controller.backlash = None
    out, centre = [], None
    for entry in log:
        pressed = entry["neutral"] is not None and entry["neutral"] != centre  # c was pressed in this picture
        controller.mirror, controller.live = entry["mirror"], entry["live"]
        before = controller.centre
        step = controller.step(seen_in(entry), entry["t"], centre=pressed)
        if pressed and controller.centre is not before:
            centre = entry["neutral"]
        if step.send:
            out.append((entry, step))
    return out


def replay(settings: Settings, folder: Path | None, calibration_file: Path | None = None, own_range: bool = False) -> None:
    if folder is None:
        sessions = sorted(Path("so101-recordings").glob("*/meta.json"))
        if not sessions:
            raise ArmError("No recordings here. Make one with `so101-teleop --record`, or name a recording's folder.")
        folder = sessions[-1].parent
    meta, log = load(folder)
    if meta["mode"] != "reach":
        raise ArmError(f"Only sessions in reach mode can be replayed; this one is in {meta['mode']} mode.")
    if calibration_file:
        calibration = Calibration.from_file(calibration_file)
    elif "calibration" in meta:
        calibration = Calibration.from_dict(meta["calibration"])
    else:
        raise ArmError("This recording has no calibration in it. Name the arm's LeRobot calibration file with --calibration.")
    ready = calibration.pose(meta["ready"], digits=6)

    def controller(swept) -> Controller:
        return Controller("reach", meta["side"], settings.all, ready, calibration, swept_range=swept, band_cache=None)

    swept = meta["range"]
    if own_range:
        swept = fit_range([step.offsets for _, step in play(log, controller(swept))])
        print("Reach measured from this session: " + ", ".join(
            f"{k} {np.round(swept[k], 2)}" for k in ("swing", "out_abs", "height_abs") if k in swept))
    now = controller(swept)
    new = play(log, now)
    if len(new) < 2 * SMOOTHING + 20:
        print(f"{folder.name}: the robot followed for only {len(new)} pictures, too few to say anything.")
        return
    kin = now.kin

    def tips(goals) -> np.ndarray:
        return np.array([kin.tip_and_dir(kin.to_rad(g))[0] for g in goals])

    # Where your fingertips really went: the unfiltered target, averaged over 9 pictures centred on
    # each one, which takes out the noise without adding delay.
    unfiltered = np.array([step.target for _, step in play(log, controller(swept), smooth=False)])
    middle = np.ones(SMOOTHING) / SMOOTHING
    reference = np.array([np.convolve(unfiltered[:, i], middle, mode="same") for i in range(3)]).T
    t = np.array([entry["t"] for entry, _ in new])

    def shake(path) -> float:
        smooth = np.array([np.convolve(path[:, i], np.ones(5) / 5, mode="same") for i in range(3)]).T
        return float(np.linalg.norm((path - smooth)[4:-4], axis=1).mean() * 1000)

    def delay_and_error(path) -> tuple[float, float]:
        p, r = path[SMOOTHING:-SMOOTHING], reference[SMOOTHING:-SMOOTHING]
        errors = [np.linalg.norm(p[s:] - r[:len(r) - s], axis=1).mean() for s in range(15)]
        return int(np.argmin(errors)) * float(np.median(np.diff(t))) * 1000, errors[0] * 1000

    def travel(goals) -> str:
        g = np.array([[x[j] for j in JOINTS[:4]] for x in goals]) / RAW_PER_DEGREE
        return " ".join(f"{v:4.0f}" for v in np.abs(np.diff(g, axis=0)).sum(0) / (t[-1] - t[0]))

    print(f"{folder.name}: following for {len(new)} pictures, {len(new) / (t[-1] - t[0]):.0f} per second. "
          f"Scale {reach_scale(now.mapping, now.range, now.band):.2f}, swing x{swing_gain(now.mapping, now.range):.1f}")
    print(f"{'':22s}shake mm  delay ms  error mm   joint travel deg/s (base shoulder elbow wrist)")
    for name, goals in [("as recorded", [e["goal"] for e, _ in new]), ("with today's settings", [s.goal for _, s in new])]:
        path = tips(goals)
        delay, error = delay_and_error(path)
        print(f"{name:22s}{shake(path):8.1f}{delay:10.0f}{error:10.1f}   {travel(goals)}")
    short = np.array([np.linalg.norm(a - s.target) for a, (_, s) in zip(tips([s.goal for _, s in new]), new)]) * 100
    print(f"The gripper was {short.mean():.1f} cm from its target on average, over 3 cm off in {np.mean(short > 3) * 100:.0f}% "
          f"of the pictures. Its lowest target was {min(s.target[2] for _, s in new) * 100:.1f} cm up.")
