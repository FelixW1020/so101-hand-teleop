"""The live program: camera -> tracking -> controller -> arm, with the window and its keys."""

from __future__ import annotations

import signal
import sys
import time
from pathlib import Path

import cv2

from . import __version__, view
from .arm import JOINTS, STUCK, Arm, ArmError, Blocked
from .camera import CameraError, next_camera, open_camera
from .control import MIN_SPAN, Controller, reach_scale, swing_gain
from .fake_arm import FakeServos
from .feetech import OVERHEATED, OVERLOADED, Bus
from .kinematics import careful_path
from .ports import connect
from .recorder import Recorder
from .settings import Settings
from .terminal import ask, tell
from .tracking import VIEW_H, VIEW_W, Seen, Tracker

NOTE_SECONDS = 5
SILENT = 1.0        # seconds without an answer from the arm before giving up on it
LOW_VOLTS = 4.5     # the usual supplies are 5 V (7.4 V motors) and 12 V; below this something is wrong with it
HOT, TOO_HOT = 60, 65  # deg C: a word about it; put the arm away. At 70 the motors switch themselves off
BLOCKED = 0.7       # seconds a joint may be far behind its goal before the robot pauses
CHECK_EVERY = 5     # seconds between looks at the motors' temperature and whether they are still on


def simulated_arm() -> Arm:
    return Arm(Bus(FakeServos()), "the simulated arm")


def get_arm(settings: Settings, port: str | None, sim: bool = False) -> Arm:
    """Find the arm, check it, and remember it for next time."""
    if sim:
        arm = simulated_arm()
        arm.check()
        return arm
    arm, serial = connect(port, settings.changes.get("arm"), settings.changes.get("port"))
    try:
        arm.check(settings.calibration)
    except BaseException:
        arm.close()
        raise
    remember(settings, arm, serial)
    return arm


def remember(settings: Settings, arm: Arm, serial: str | None) -> None:
    """By its board's serial number, or by its port if the board has none."""
    port = None if serial else arm.name
    if (serial, port) != (settings.changes.get("arm"), settings.changes.get("port")):
        settings.set("arm", serial)
        settings.set("port", port)
        tell(f"Remembering the arm on {arm.name}. To drive another one, name its port once: --port NAME")


def let_go(arm: Arm) -> None:
    """Switch the motors off once someone is holding the arm."""
    try:
        ask("\nThe motors are still holding the arm. Support it with your hand, then press Enter to switch them off... ")
    except (EOFError, KeyboardInterrupt, OSError):  # or nobody is there any more: holding beats dropping
        tell("\nLeft holding. `so101-teleop release` switches the motors off.")
        return
    arm.release()
    tell("Motors off.")


def go(arm: Arm, controller: Controller, raw: dict[str, int]) -> None:
    """Move slowly to a position, by a way that doesn't dip towards the table."""
    kin, now = controller.kin, arm.read()
    raw = arm.calibration.inside(raw)
    path = careful_path(kin, kin.to_rad(now), kin.to_rad(raw))
    for q in path[:-1]:
        arm.move({**kin.to_raw(q), "gripper": now["gripper"]})
    arm.move(raw)


def put_away(arm: Arm, controller: Controller, settings: Settings) -> None:
    """Back to where the arm rested before, and motors off."""
    if not arm.powered:
        return
    rest = settings.changes.get("rest")
    home = arm.calibration.raw(rest) if rest else arm.home
    try:
        off = [j for j, on in arm.read("Torque_Enable").items() if not on]
        if off:
            tell(f"\nNot moving the arm back: {', '.join(off)} has no power any more, so it could swing.")
            return let_go(arm)
        tell("Taking the arm back to where it rested... (Ctrl+C stops it where it is)")
        arm.full_torque()
        go(arm, controller, home)
        if rest or arm.home_is_safe:
            arm.release()
            tell("Motors off.")
        else:
            let_go(arm)
    except Blocked as e:
        tell(f"\n{e}")
        let_go(arm)
    except KeyboardInterrupt:
        let_go(arm)
    except OSError as e:
        tell(f"\nLost contact with the arm ({e}). If its motors still have power, they are holding their last position. "
             "Support the arm before you unplug its power supply.")


class Interrupts:
    """Ctrl+C, `kill` or a closed terminal must not leave the arm in the air. They stop a slow move, end the session
    while following, and once the arm is being put away only Ctrl+C still counts."""

    def __init__(self):
        self.finish = None         # while following: called instead of interrupting
        self.putting_away = False
        self.before = {}
        for name in ("SIGINT", "SIGTERM", "SIGHUP"):
            if hasattr(signal, name):
                number = getattr(signal, name)
                self.before[number] = signal.signal(number, self._arrived)

    def _arrived(self, number, _frame) -> None:
        if self.finish is not None:
            self.finish()
        elif number == signal.SIGINT or not self.putting_away:
            raise KeyboardInterrupt

    def restore(self) -> None:
        for number, handler in self.before.items():
            signal.signal(number, handler)


class Watch:
    """Notices what the camera can't: a joint that is blocked, overloaded, hot, or no longer powered."""

    def __init__(self, arm: Arm, now: float):
        self.arm, self.behind_since, self.last_check = arm, None, now

    def look(self, goal: dict[str, int], present: dict[str, int], live: bool, now: float) -> tuple[str, str]:
        """What to do ("", "say", "pause" or "stop") and the words for it."""
        behind = [j for j in JOINTS if j != "gripper" and abs(goal[j] - present[j]) > STUCK] if live else []
        if not behind:
            self.behind_since = None
        elif self.behind_since is None:
            self.behind_since = now
        elif now - self.behind_since > BLOCKED:
            self.behind_since = None
            return "pause", f"{', '.join(behind)} can't follow. Clear the way, then SPACE."
        if live:
            strained = [j for j in self.arm.alarmed(OVERLOADED | OVERHEATED) if j != "gripper"]  # a firm grip is fine
            if strained:
                return "pause", f"{', '.join(strained)} is overloaded. Let it rest (SPACE goes on, Q puts it away)."
        if now - self.last_check > CHECK_EVERY:
            self.last_check = now
            off = [j for j, on in self.arm.read("Torque_Enable").items() if not on]
            if off:
                return "stop", f"{', '.join(off)} switched itself off. Support the arm!"
            heat = self.arm.read("Present_Temperature")
            for limit, action, words in [(TOO_HOT, "stop", "Too hot, the arm needs a rest"),
                                         (HOT, "say", "Warm motors, let the arm rest soon")]:
                if max(heat.values()) >= limit:
                    return action, f"{words}: " + ", ".join(f"{j} {t} C" for j, t in heat.items() if t >= limit)
        return "", ""


class Session:
    """What the keys change while the window is open."""

    def __init__(self, controller: Controller, settings: Settings, eye=None):
        self.c, self.settings, self.eye = controller, settings, eye
        self.quit = self.centre = self.sweep = self.switch_camera = False
        self.note, self.note_until = "", 0.0

    def say(self, words: str) -> None:
        tell(words)
        self.note, self.note_until = words, time.perf_counter() + NOTE_SECONDS

    def key(self, key: str) -> None:
        c = self.c
        if key in ("q", "escape"):
            self.quit = True
        elif key == " ":
            if c.centre is None:
                self.say("Press C first, holding a comfortable pose.")
            else:
                c.live = not c.live
        elif key == "c":
            self.centre = True
        elif key == "r":
            self.sweep = True
        elif key == "v":
            self.switch_camera = True
        elif key == "m":
            self._set("mirror", not self.settings.get("mirror"))
            self.say("Mirror on: the robot moves like your reflection." if self.settings.get("mirror") else
                     "Mirror off: the robot moves like your own arm.")
        elif key in "+=-_" and c.mode == "reach":
            factor = 1.15 if key in "+=" else 1 / 1.15
            scale = min(3.0, max(0.3, self.settings.get("reach", "scale_adjust") * factor))
            self._set("reach", "scale_adjust", round(scale, 3))
            self.say(f"The robot moves {reach_scale(c.mapping, c.range, c.band):.2f} cm per cm of your hand.")
        elif key in "123456":
            self._reverse(int(key) - 1)

    def _set(self, *keys_and_value) -> None:
        self.settings.set(*keys_and_value)
        self.c.use(self.settings.all)

    def _reverse(self, i: int) -> None:
        mode, joint = self.c.mode, JOINTS[i]
        if mode == "reach" and i < 3:
            axis, words = [("right", "Left/right"), ("up", "Up/down"), ("forward", "Forward/back")][i]
            self._set("reach", "axes", axis, -self.settings.get("reach", "axes", axis))
            self.say(f"{words} reversed.")
        elif mode == "reach" and i == 3:
            self._set("reach", "wrist", -self.settings.get("reach", "wrist"))
            self.say("Tilt reversed.")
        elif joint == "gripper":
            closed, opened = (self.settings.get(mode, joint, k) for k in ("closed", "open"))
            self.settings.set(mode, joint, "closed", opened)
            self._set(mode, joint, "open", closed)
            self.say("Gripper reversed: pinching now " + ("closes" if opened < closed else "opens") + " it.")
        else:
            self._set(mode, joint, "gain", -self.settings.get(mode, joint, "gain"))
            self.say(f"{joint} reversed.")

    def sweep_result(self, swept: dict) -> None:
        c = self.c
        if not swept:
            return self.say("You were hardly in view. Press R to try again.")
        self.settings.save_range(c.mode, swept)
        if c.mode != "reach":
            return self.say("Your reach is saved. SPACE to start.")
        small = [words for k, words in [("swing", "left/right"), ("out", "far/near"), ("height", "high/low"),
                                        ("pinch", "pinch")]
                 if k not in swept or swept[k][1] - swept[k][0] < MIN_SPAN[k]]
        tell(f"The base turns {swing_gain(c.mapping, c.range):.1f} deg per degree you swing your arm.")
        if small:
            self.say(f"Saved, but you moved too little: {', '.join(small)}. Press R to do it again, wider.")
        else:
            self.say("Your reach is saved. SPACE to start.")


def run(settings: Settings, mode: str = "reach", side: str | None = None, camera: int | None = None,
        port: str | None = None, sim: bool = False, yes: bool = False, record: Path | None = None,
        robot_camera: int | None = None, robot_camera_rotate: int = 0) -> None:
    side = side or settings.get("side")
    arm = get_arm(settings, port, sim)
    eye = tracker = window = recorder = controller = session = None
    interrupts = Interrupts()
    try:
        for problem in arm.calibration.problems():
            tell(f"Warning: {problem}. The robot will be off by that much; calibrate it again with LeRobot when you can.")
        volts = arm.volts()
        tell(f"Arm: {arm.name}, {volts:.1f} V, calibrated.")
        if volts < LOW_VOLTS:
            raise ArmError(f"The motors get only {volts:.1f} V, too little to drive them. Check the arm's power supply: 5 V for "
                           "7.4 V motors, 12 V for 12 V motors.")
        tell("Getting the tracking ready...")
        tracker = Tracker(mode, settings.models)
        index = settings.get("camera") if camera is None else camera
        try:
            eye = open_camera(index)
        except CameraError:
            eye = next_camera(index)  # the configured one failed: try the others before giving up
            if eye is None:
                raise
            tell(f"Camera {index} didn't work; using camera {eye.index} instead.")
            settings.set("camera", eye.index)
        controller = Controller(mode, side, settings.all, settings.get("ready"), arm.calibration,
                                swept_range=settings.load_range(mode),
                                band_cache=settings.folder / "reach_band_sim.json" if sim else settings.band)

        if not sim:
            tell("\nNext the arm lifts itself slowly to its ready pose: gripper about 25 cm in front of the base and "
                 "18 cm up.\nClear the space around it, and keep its power switch within reach.")
            if not yes:
                ask("Press Enter to move it, or Ctrl+C to stop here... ")
        arm.power_on()
        try:
            go(arm, controller, controller.ready)
        except Blocked as e:
            tell(f"\n{e}")
            raise SystemExit(1) from e  # by way of put_away
        controller.goal = arm.read()

        window = view.Window()
        session = Session(controller, settings, eye)
        if record is not None:
            recorder = Recorder(record, {"version": __version__, "mode": mode, "side": side, "mapping": settings.all,
                                         "ready": controller.ready, "range": controller.range, "robot": not sim,
                                         "calibration": arm.calibration.to_dict()}, robot_camera, robot_camera_rotate)
        tell("\nThe window tells you what to do. Click it once so it gets your key presses.")
        interrupts.finish = lambda: setattr(session, "quit", True)
        _loop(arm, controller, session, tracker, window, recorder, settings, sim)
        window.close()
    finally:
        # The arm comes first. Whatever else goes wrong here must not keep it in the air.
        interrupts.putting_away, interrupts.finish = True, None
        try:
            if controller is not None:
                put_away(arm, controller, settings)
        finally:
            for thing in (window, recorder, session.eye if session else eye, tracker):
                try:
                    if thing is not None:
                        thing.close()
                except Exception as e:  # noqa: BLE001
                    tell(f"(While closing: {e})")
            arm.close()
            interrupts.restore()


def _loop(arm, controller, session, tracker, window, recorder, settings, sim):
    start = time.perf_counter()
    present, silent_since = arm.read(), None
    watch = Watch(arm, start)
    rate, frames, rate_from = 0.0, 0, start
    step = seen = picture = None
    while not session.quit and not window.closed:
        newest = session.eye.newest()
        now = time.perf_counter() - start
        if newest is not None:
            picture = newest
            rgb = cv2.cvtColor(cv2.resize(picture, (VIEW_W, VIEW_H)), cv2.COLOR_BGR2RGB)
            seen: Seen = tracker.look(rgb, now)
            centring, session.centre = session.centre, False
            before = controller.centre
            step = controller.step(seen, now, centre=centring)
            if centring:
                session.say("Centre set: this pose is now the robot's ready pose." if controller.centre is not before
                            else "Can't see you clearly enough. Get into view and press C again.")
        # ---- the arm ----
        try:
            if newest is not None and step.send:
                arm.follow(step.goal, present)
            present, silent_since = arm.read(retries=0), None
            action, words = watch.look(controller.goal, present, controller.live, time.perf_counter())
            if action in ("pause", "stop"):
                controller.pause_at(present)
                arm.hold(present, controller.goal["gripper"])
            if action:
                session.say(words)
            if action == "stop":
                return
        except OSError as e:  # one garbled answer is nothing; silence is
            silent_since = silent_since or time.perf_counter()
            if time.perf_counter() - silent_since > SILENT:
                raise ArmError(f"The arm stopped answering ({e}). Check its USB cable and power supply.") from e
        # ---- the sweep ----
        if session.sweep:
            session.sweep = False
            if not controller.start_sweep(now):
                session.say("Press C first, holding a comfortable pose; then R.")
        swept = controller.finish_sweep(now)
        if swept is not None:
            session.sweep_result(swept)
        if session.switch_camera:
            session.switch_camera, controller.live = False, False
            _switch(session, settings)
            newest = None
        # ---- the window ----
        if picture is None:
            continue
        frames += 1
        if time.perf_counter() - rate_from >= 1.0:
            rate, frames, rate_from = frames / (time.perf_counter() - rate_from), 0, time.perf_counter()
        words, colour = view.message_for(controller, step, now, sim, camera_ok=newest is not None or frames < 2)
        canvas = view.compose(
            view.draw_you(picture, seen, step.hand if step else None, controller.mode, controller.side),
            view.draw_robot(controller, present, controller.target if controller.live else None),
            words, colour, f"{rate:.0f} fps", session.note if time.perf_counter() < session.note_until else "")
        if recorder is not None and newest is not None:
            recorder.add(canvas, {"t": round(now, 4), "live": controller.live, "seen": step.seen,
                                  "ranging": controller.sweep_ends is not None, "mirror": controller.mirror,
                                  "f": step.measured, "d": step.offsets, "neutral": controller.centre,
                                  "hand_i": step.hand, "target": step.target, "want": step.want, "goal": step.goal,
                                  "present": present}, seen)
        key = window.show(canvas)
        if key:
            session.key(key)


def _switch(session: Session, settings: Settings) -> None:
    index = session.eye.index
    session.eye.close()
    other = next_camera(index)
    if other is None:
        session.say("No other camera found.")
        session.eye = open_camera(index)
        return
    session.eye = other
    settings.set("camera", other.index)
    session.say(f"Now using camera {other.index}.")


def main_errors(action) -> None:
    """Run it; known problems end with their explanation instead of a stack trace."""
    try:
        action()
    except (ArmError, CameraError, RuntimeError, ValueError, OSError) as e:
        sys.exit(f"\n{e}")
    except KeyboardInterrupt:
        sys.exit("\nStopped.")
    except EOFError:
        sys.exit("\nNo keyboard to confirm with. Run it in a terminal, or add --yes.")
