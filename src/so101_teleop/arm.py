"""The SO-101 follower: its calibration, slow careful moves, and following.

Positions come in two forms:
    raw     motor units, 4096 to a turn. What the motors speak. Differs from arm to arm.
    pose    degrees from the middle of each joint's range (LeRobot's convention), and for the
            gripper 0 = closed, 100 = fully open. Means the same thing on every calibrated SO-101.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from .feetech import Bus, BusError, open_serial

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
IDS = {joint: i + 1 for i, joint in enumerate(JOINTS)}
RAW_PER_DEGREE = 4095 / 360

# How far each joint turns between its end stops (degrees, from the SO-101 model). A calibration
# that covers much less was cut short, and its "middle" is then not the real middle.
FULL_TRAVEL = {"shoulder_pan": 220, "shoulder_lift": 200, "elbow_flex": 193, "wrist_flex": 190, "gripper": 110}

STOP_MARGIN = 60        # raw (~5 deg): never aim closer than this to an end stop
SPEED = 400             # raw per second (~35 deg/s) for the slow moves to and from the ready pose
MIN_TIME = 1.5          # seconds, even for small moves
RATE = 50               # goals per second during those moves
ARRIVE_TOLERANCE = 120  # raw (~10 deg): further off than this after a move means a joint got stuck
STUCK = 300             # raw (~26 deg) behind the goal in the middle of a slow move: something is in the way
# Torque limit while following, out of 1000: gentler if the arm hits something. Only 12 V motors have
# torque to spare. Stretched out, the arm needs 8.8 kg cm at the shoulder just to hold itself, 12.8 with
# 100 g in the gripper. 70% of a 12 V motor is 21; a 7.4 V motor on the usual 5 V supply gives 14 at most.
FOLLOW_TORQUE = 700
WEAK_VOLTS = 9.0        # below this, no limit
GRIP_TORQUE = 500       # the gripper pushes against what it holds all the time; more can burn the motor out


class ArmError(Exception):
    """Something is wrong with the arm. The message says what to do about it."""


class Blocked(ArmError):
    """A joint didn't get where it was sent."""


@dataclass
class JointRange:
    low: int
    high: int
    middle: float


class Calibration:
    """Each joint's range in raw units. LeRobot's calibration stores it in the motors themselves, so
    normally it's read straight from the arm and there is no file to point to."""

    def __init__(self, joints: dict[str, JointRange]):
        self.joints = joints

    @classmethod
    def from_limits(cls, limits: dict[str, tuple[int, int]]) -> Calibration:
        return cls({j: JointRange(lo, hi, (lo + hi) / 2) for j, (lo, hi) in limits.items()})

    @classmethod
    def from_motors(cls, bus: Bus) -> Calibration:
        low = bus.sync_read("Min_Position_Limit", list(IDS.values()))
        high = bus.sync_read("Max_Position_Limit", list(IDS.values()))
        return cls.from_limits({j: (low[i], high[i]) for j, i in IDS.items()})

    @classmethod
    def from_file(cls, path: Path) -> Calibration:
        """A file written by `so101-teleop measure`, or a LeRobot calibration file."""
        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def from_dict(cls, data: dict) -> Calibration:
        data = data.get("joints", data)
        return cls({j: JointRange(data[j]["range_min"], data[j]["range_max"],
                                  data[j].get("middle", (data[j]["range_min"] + data[j]["range_max"]) / 2))
                    for j in JOINTS})

    def to_dict(self) -> dict:
        return {j: {"range_min": r.low, "range_max": r.high, "middle": r.middle} for j, r in self.joints.items()}

    def missing(self) -> bool:
        """True if the motors still have their factory limits: this arm was never calibrated."""
        return all(self.joints[j].high - self.joints[j].low >= 4000 or self.joints[j].high <= self.joints[j].low
                   for j in FULL_TRAVEL)

    def problems(self) -> list[str]:
        out = []
        for j, full in FULL_TRAVEL.items():
            r = self.joints[j]
            span = (r.high - r.low) / RAW_PER_DEGREE
            if span >= 4000 / RAW_PER_DEGREE or span <= 0:
                out.append(f"{j}: not calibrated")
            elif span < 0.8 * full:
                out.append(f"{j}: calibrated over only {span:.0f} deg, but it can turn about {full}")
        return out

    def raw(self, pose: dict[str, float]) -> dict[str, int]:
        out = {}
        for j in JOINTS:
            r = self.joints[j]
            if j == "gripper":
                out[j] = round(r.low + (r.high - r.low) * pose[j] / 100)
            else:
                out[j] = round(r.middle + pose[j] * RAW_PER_DEGREE)
        return out

    def pose(self, raw: dict[str, int], digits: int = 1) -> dict[str, float]:
        out = {}
        for j in JOINTS:
            r = self.joints[j]
            value = (100 * (raw[j] - r.low) / (r.high - r.low) if j == "gripper"
                     else (raw[j] - r.middle) / RAW_PER_DEGREE)
            out[j] = round(value, digits)
        return out

    def inside(self, raw: dict[str, int]) -> dict[str, int]:
        """The same position, kept clear of the end stops. A motor pushing against one strains and
        can trip its overload protection."""
        out = {}
        for j in JOINTS:
            r = self.joints[j]
            low, high = max(0, r.low), min(4095, r.high)
            if r.high - r.low < 4000:  # the wrist roll turns all the way round and has no end stops
                low, high = low + STOP_MARGIN, high - STOP_MARGIN
            out[j] = min(high, max(low, raw[j]))
        return out


class Arm:
    def __init__(self, bus: Bus, name: str = "the arm"):
        self.bus, self.name = bus, name
        self.calibration: Calibration | None = None
        self.home: dict[str, int] | None = None   # where it was when we started
        self.home_is_safe = False                 # can it sit there with the motors off?
        self.torque_before: dict[int, int] = {}
        self.powered = False                      # we switched the motors on

    @classmethod
    def open(cls, port: str) -> Arm:
        try:
            arm = cls(Bus(open_serial(port)), port)
        except OSError as e:
            hint = ""
            if "denied" in str(e).lower() or getattr(e, "errno", None) == 13:
                hint = ("\nOn Linux, allow your user to use serial ports: sudo usermod -aG dialout $USER, then log "
                        "out and in.\nOn Windows, close any other program that is using the arm.")
            elif "busy" in str(e).lower() or "lock" in str(e).lower() or getattr(e, "errno", None) in (11, 16, 35):
                hint = "\nAnother program is using the arm. Close it and try again."
            raise ArmError(f"Couldn't open {port}: {e}{hint}") from e
        return arm

    def close(self) -> None:
        try:
            self.bus.close()
        except OSError:
            pass

    # ---- looking ----
    def answering(self) -> list[str]:
        return [j for j, i in IDS.items() if self.bus.ping(i)]

    def read(self, name: str = "Present_Position", retries: int = 2) -> dict[str, int]:
        values = self.bus.sync_read(name, list(IDS.values()), retries=retries)
        return {j: values[i] for j, i in IDS.items()}

    def volts(self) -> float:
        return min(self.read("Present_Voltage").values()) / 10

    def check(self, calibration_file: Path | None = None) -> None:
        """Make sure this is an SO-101 that can be driven, and load its calibration."""
        answering = self.answering()
        missing = [j for j in JOINTS if j not in answering]
        if len(missing) == len(JOINTS):
            raise ArmError(f"No motor answers on {self.name}. Is the arm's power supply plugged in and switched on? "
                           "USB alone doesn't power the motors.")
        if missing:
            raise ArmError(f"These motors don't answer: {', '.join(missing)}. Check the cable to the first one; each "
                           "motor passes the signal on to the next.")
        if any(self.read("Operating_Mode").values()):
            raise ArmError("The motors are not in position mode. Run LeRobot's calibration once "
                           "(lerobot-calibrate), which sets it.")
        self.calibration = Calibration.from_motors(self.bus)
        if self.calibration.missing():
            saved = calibration_file if calibration_file and calibration_file.exists() else None
            if saved is None or json.loads(saved.read_text()).get("homing_offsets") != self.read("Homing_Offset"):
                raise ArmError("This arm isn't calibrated yet. Either calibrate it with LeRobot "
                               "(https://huggingface.co/docs/lerobot/so101#calibrate), or run "
                               "`so101-teleop measure`, which only takes a minute and changes nothing in the motors.")
            self.calibration = Calibration.from_file(saved)
        now = self.read()
        outside = [j for j in JOINTS if not 0 <= now[j] <= 4095]
        if outside:
            raise ArmError(f"{', '.join(outside)} reports a position outside one turn. Calibrate the arm again with "
                           "LeRobot (lerobot-calibrate).")

    # ---- moving ----
    def _send(self, goal: dict[str, int]) -> None:
        self.bus.sync_write("Goal_Position", {IDS[j]: min(4095, max(0, int(goal[j]))) for j in JOINTS})

    def _limit_torque(self, limits: dict[int, int]) -> None:
        for motor, value in limits.items():
            self.bus.write("Torque_Limit", motor, value)

    def power_on(self) -> None:
        """Hold the arm exactly where it is."""
        self.home = self.read()
        self.home_is_safe = not any(self.read("Torque_Enable").values())  # limp and still: it rests there by itself
        self.torque_before = self.bus.sync_read("Torque_Limit", list(IDS.values()))
        body = FOLLOW_TORQUE if self.volts() > WEAK_VOLTS else 1000
        self._limit_torque({i: min(self.torque_before[i], GRIP_TORQUE if j == "gripper" else body)
                            for j, i in IDS.items()})
        self._send(self.home)  # first tell them to stay, then switch them on, so nothing jumps
        self.powered = True
        for motor in IDS.values():
            self.bus.write("Torque_Enable", motor, 1)

    def follow(self, goal: dict[str, int]) -> None:
        self._send(goal)

    def move(self, target: dict[str, int]) -> None:
        """Go to a position slowly, starting and stopping gently. Raises Blocked if a joint gets stuck."""
        start = self.read()
        target = self.calibration.inside(target)
        duration = max(MIN_TIME, max(abs(target[j] - start[j]) for j in JOINTS) / SPEED)
        steps = int(duration * RATE)
        begin = time.perf_counter()
        for k in range(1, steps + 1):
            s = k / steps
            s = s * s * (3 - 2 * s)
            goal = {j: round(start[j] + (target[j] - start[j]) * s) for j in JOINTS}
            self._send(goal)
            time.sleep(max(0.0, begin + k / RATE - time.perf_counter()))
            if k % 10 == 0:
                self._must_be_near(goal, STUCK)
        for _ in range(4):
            time.sleep(0.5)
            now = self.read()
            if all(abs(now[j] - target[j]) <= ARRIVE_TOLERANCE for j in JOINTS):
                return
        self._must_be_near(target, ARRIVE_TOLERANCE)

    def _must_be_near(self, goal: dict[str, int], tolerance: int) -> None:
        now = self.read()
        # The gripper stopping early is fine: it may be holding something.
        off = {j: now[j] - goal[j] for j in JOINTS if j != "gripper" and abs(now[j] - goal[j]) > tolerance}
        if off:
            self._send(now)  # stop pushing
            raise Blocked("The arm got stuck: " + ", ".join(
                f"{j} is {abs(d) / RAW_PER_DEGREE:.0f} deg short" for j, d in off.items())
                + ". Something may be in its way, or a cable may be caught on a joint.")

    def full_torque(self) -> None:
        """Give the motors back the limits they had before we started."""
        if self.torque_before:
            self._limit_torque(self.torque_before)

    def release(self) -> None:
        """Motors off. The arm drops unless it is resting on something."""
        problem = None
        for motor in IDS.values():
            try:
                self.bus.write("Torque_Enable", motor, 0, retries=5)
            except BusError as e:  # carry on: the others must still be released
                problem = e
        self.powered = False
        if problem:
            raise ArmError(f"A motor didn't confirm that it switched off ({problem}). Unplug the arm's power supply "
                           "if it still holds.")
