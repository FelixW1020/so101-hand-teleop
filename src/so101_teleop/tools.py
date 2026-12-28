"""The small commands around the main one: doctor, set-ready, set-floor, measure, release."""

from __future__ import annotations

import json
import platform
import threading
import time

from . import __version__
from .app import LOW_VOLTS, get_arm, remember
from .arm import FULL_TRAVEL, IDS, JOINTS, RAW_PER_DEGREE, Arm, ArmError, Calibration
from .camera import CameraError, open_camera
from .control import Controller
from .kinematics import SO101
from .ports import NO_POWER, Search, connect, doubtful, find_arms, nothing_found
from .settings import Settings
from .terminal import ask, tell

FLOOR_GAP = 0.013  # metres the gripper stays above where it touched the table


def limp(arm: Arm, why: str) -> None:
    """Motors off, so the arm can be moved by hand."""
    if any(arm.read("Torque_Enable").values()):
        ask(f"The motors are holding. Support the arm with your hand, then press Enter to switch them off, {why}... ")
        arm.release()


def doctor(settings: Settings, port: str | None, camera: int | None) -> bool:
    """Check everything without moving anything. True if all is well."""
    good = True

    def line(ok: bool | None, what: str) -> None:
        nonlocal good
        good = good and ok is not False
        tell(f"  {'ok ' if ok else '-- ' if ok is None else 'BAD'}  {what}")

    tell(f"so101-hand-teleop {__version__} on {platform.system()} {platform.release()} ({platform.machine()}), "
          f"Python {platform.python_version()}\nSettings: {settings.folder}\n\nTracking")
    try:
        from .tracking import Tracker

        tracker = Tracker("reach", settings.models)
        line(True, "MediaPipe and its models")
    except Exception as e:  # noqa: BLE001  whatever it is, the person should see it
        tracker = None
        line(False, f"MediaPipe: {e}")
    index = settings.get("camera") if camera is None else camera
    try:
        eye = open_camera(index)
        import cv2

        picture = eye.newest(timeout=1.0)
        end, count = time.perf_counter() + 2, 0
        in_view = False
        while time.perf_counter() < end:
            newest = eye.newest()
            if newest is None:
                continue
            count += 1
            picture = newest
            if tracker:
                seen = tracker.look(cv2.cvtColor(cv2.resize(picture, (640, 360)), cv2.COLOR_BGR2RGB), time.perf_counter())
                in_view = in_view or seen.pose_image is not None
        eye.close()
        line(True, f"camera {index}: {picture.shape[1]}x{picture.shape[0]}, {count / 2:.0f} pictures tracked per second")
        if tracker:
            line(True if in_view else None, "you are in the picture" if in_view else
                 "nobody in the picture (fine if you aren't sitting in front of it; else try --camera 1, 2, ...)")
    except CameraError as e:
        line(False, str(e))
    if tracker:
        tracker.close()

    tell("\nArm")
    try:
        search = Search([(None, Arm.open(port))], [], []) if port else find_arms()
    except ArmError as e:
        search = Search([], [], [e])
    arms = search.arms
    for e in search.refused:
        line(False, str(e))
    for name in search.silent:
        line(None if arms else False, f"{name}: a servo board, but its six motors don't answer. {NO_POWER}")
    if not (arms or search.silent or search.refused):
        line(None, str(nothing_found(search)) if doubtful() else "no servo board on USB")
    for _, arm in arms:
        tell(f"  {arm.name}")
        try:
            arm.check(settings.calibration)
            line(True, "all six motors answer, and the arm is calibrated")
            for problem in arm.calibration.problems():
                line(False, problem + ". Calibrate again with LeRobot, moving every joint from stop to stop")
            volts = arm.volts()
            line(volts >= LOW_VOLTS, f"{volts:.1f} V" + ("" if volts >= LOW_VOLTS else
                 ": too low. Check the power supply: 5 V for 7.4 V motors, 12 V for 12 V motors"))
            line(True, "motor temperatures " + ", ".join(f"{t}" for t in arm.read("Present_Temperature").values()) + " C")
            if any(arm.read("Torque_Enable").values()):
                line(None, "some motors are switched on and holding (`so101-teleop release` switches them off)")
        except (ArmError, OSError) as e:
            line(False, str(e))
        finally:
            arm.close()
    tell("\nEverything looks fine." if good and arms else
          "\nNo arm connected: you can still try `so101-teleop --sim`." if good else "\nFix the lines marked BAD.")
    return good


def set_ready(settings: Settings, port: str | None) -> None:
    """Pose the arm by hand; that becomes the ready pose."""
    arm = get_arm(settings, port)
    try:
        limp(arm, "so you can pose the arm")
        ask("Pose the arm by hand where it should wait for you: gripper well clear of the table, and room to move\n"
              "every way. Hold it there and press Enter... ")
        raw = arm.read()
        pose = arm.calibration.pose(raw)
        if arm.calibration.inside(raw) != raw:
            tell("(One joint is at its end stop there; the ready pose will stay 5 degrees clear of it.)")
        Controller("reach", "right", settings.all, pose, arm.calibration)  # refuses a pose it can't move from
        settings.set("ready", pose)
        tell("Saved. You can let go of the arm gently.")
    finally:
        arm.close()


def set_floor(settings: Settings, port: str | None) -> None:
    """Touch the table with the gripper; it then never goes lower than just above that."""
    arm = get_arm(settings, port)
    try:
        limp(arm, "so you can move the arm")
        ask("Close the gripper, point it down and rest its tips on the table in front of the base. Hold it there and "
              "press Enter... ")
        kin = SO101(arm.calibration)
        height = float(kin.tip_and_dir(kin.to_rad(arm.read()))[0][2])
        if not -0.10 <= height <= 0.15:
            raise ArmError(f"That puts the table {height * 100:.0f} cm from the bottom of the base, which can't be right. "
                           "Check the calibration (so101-teleop doctor) and try again.")
        settings.set("reach", "floor", round(height + FLOOR_GAP, 3))
        tell(f"Saved: the gripper's tips stay at least {FLOOR_GAP * 100:.1f} cm above the table. You can let go.")
    finally:
        arm.close()


def release(settings: Settings, port: str | None) -> None:
    """Switch the motors off, on whichever arm is holding. Works with motors missing from the chain, too: a loose
    cable is one of the reasons to need this."""
    search = Search([(None, Arm.open(port))], [], []) if port else find_arms(least=1)
    try:
        if not search.arms:
            raise nothing_found(search)
        for e in search.refused:
            tell(str(e))
        held = 0
        for _, arm in search.arms:
            state = arm.torque()
            silent = [j for j, on in state.items() if on is None]
            if silent:
                tell(f"{arm.name}: no answer from {', '.join(silent)}. If it still holds, unplug the arm's power supply.")
            if any(state.values()):
                held += 1
                ask(f"The motors of the arm on {arm.name} are holding. Support it with your hand, then press Enter to switch "
                    "them off... ")
                arm.release([j for j in JOINTS if j not in silent])
                tell("Motors off.")
        if not held:
            tell("The motors are already off.")
    finally:
        search.close()


def watch_ranges(arm: Arm, done, sleep=time.sleep) -> tuple[dict, dict, set]:
    """Lowest and highest position of each joint until done() is true, and the joints whose encoder jumped from
    one end of its turn to the other on the way."""
    last = arm.read()
    low, high, jumped = dict(last), dict(last), set()
    while not done():
        now = arm.read(retries=5)
        for j in JOINTS:
            if abs(now[j] - last[j]) > 2048:
                jumped.add(j)
            low[j], high[j] = min(low[j], now[j]), max(high[j], now[j])
        last = now
        sleep(0.02)
    return low, high, jumped


def measure(settings: Settings, port: str | None) -> None:
    """Measure the joints' ranges on an arm nobody calibrated. Kept in a file; the motors aren't changed."""
    arm, serial = connect(port, settings.changes.get("arm"), settings.changes.get("port"))
    try:
        if len(arm.answering()) < 6:
            raise ArmError("Not all six motors answer. Run `so101-teleop doctor`.")
        if not Calibration.from_motors(arm.bus).uncalibrated():
            tell("This arm already has a calibration in its motors, and that is what this program uses. Nothing to do.")
            return
        limp(arm, "so you can move the arm")
        ask("1. Hold every joint in the middle of its range, with the gripper's jaws level. Press Enter... ")
        middle = arm.read()
        tell("2. Move every joint slowly from one end stop to the other, one after another (the wrist's twist can be\n"
              "   left alone). Open and close the gripper fully too.")
        finished = threading.Event()
        threading.Thread(target=lambda: (ask("   Press Enter when you have done them all... "), finished.set()),
                         daemon=True).start()
        low, high, jumped = watch_ranges(arm, finished.is_set)
        jumped.discard("wrist_roll")
        if jumped:
            raise ArmError(f"The position sensor of {', '.join(sorted(jumped))} wraps round inside the joint's range, which "
                           "only a calibration stored in the motor can fix. Calibrate with LeRobot: "
                           "https://huggingface.co/docs/lerobot/so101#calibrate")
        joints = {j: {"range_min": low[j], "range_max": high[j], "middle": (low[j] + high[j]) / 2} for j in FULL_TRAVEL}
        joints["wrist_roll"] = {"range_min": 0, "range_max": 4095, "middle": middle["wrist_roll"]}
        short = [f"{j} ({(high[j] - low[j]) / RAW_PER_DEGREE:.0f} of about {full} deg)" for j, full in FULL_TRAVEL.items()
                 if (high[j] - low[j]) / RAW_PER_DEGREE < 0.8 * full]
        if short:
            raise ArmError("These joints weren't moved from stop to stop: " + ", ".join(short) + ". Please do it again.")
        settings.folder.mkdir(parents=True, exist_ok=True)
        settings.calibration.write_text(json.dumps({"joints": {j: joints[j] for j in IDS},
                                                    "homing_offsets": arm.read("Homing_Offset")}, indent=2) + "\n")
        remember(settings, arm, serial)
        tell(f"Saved to {settings.calibration}. Now run `so101-teleop`.")
    finally:
        arm.close()
