"""Finding the arm among the computer's serial ports."""

from __future__ import annotations

import sys
import time

from .arm import Arm, ArmError
from .feetech import BusError

WCH = 0x1A86           # maker of the USB chip on the Feetech and Waveshare servo boards
WIGGLE = 120           # raw units (~10 deg) a joint must move to count as "wiggled"
WIGGLE_SECONDS = 60


def usb_ports() -> list:
    from serial.tools import list_ports

    return sorted((p for p in list_ports.comports() if p.vid is not None), key=lambda p: (p.vid != WCH, p.device))


def find_arms() -> list[tuple[object, Arm]]:
    """Every servo board with six motors that answer. Only boards with the right USB chip are asked, so other
    devices (a 3D printer, an Arduino) are left alone."""
    found = []
    for port in usb_ports():
        if port.vid != WCH:
            continue
        try:
            arm = Arm.open(port.device)
        except ArmError:
            continue
        if len(arm.answering()) == 6:
            found.append((port, arm))
        else:
            arm.close()
    return found


def wiggled(arms: list[Arm], seconds: float = WIGGLE_SECONDS, sleep=time.sleep) -> Arm | None:
    """The arm someone moves by hand first. Only reads positions."""
    start = [arm.read() for arm in arms]
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        for arm, before in zip(arms, start):
            try:
                now = arm.read()
            except BusError:
                continue
            if any(abs(now[j] - before[j]) > WIGGLE for j in now):
                return arm
        sleep(0.03)
    return None


def connect(port: str | None, saved_serial: str | None = None) -> tuple[Arm, str | None]:
    """Open the arm: the port given, else the board used last time, else the only one plugged in, else ask.
    Returns the arm and its board's USB serial number (to remember it by; port names change)."""
    if port:
        serial = next((p.serial_number for p in usb_ports() if p.device == port), None)
        return Arm.open(port), serial
    if saved_serial:
        for p in usb_ports():
            if p.serial_number == saved_serial:
                return Arm.open(p.device), saved_serial
    found = find_arms()
    if not found:
        boards = [p for p in usb_ports() if p.vid == WCH]
        if boards:
            raise ArmError(f"Found a servo board on {boards[0].device}, but its six motors don't answer. Is the arm's "
                           "power supply plugged in and switched on? USB alone doesn't power the motors.")
        others = ", ".join(p.device for p in usb_ports()) or "none"
        raise ArmError("No SO-101 found. Plug in its USB cable and its power supply, and try again.\n"
                       f"If it is on another kind of USB adapter, name the port: --port NAME (USB ports here: {others}).")
    if len(found) == 1:
        return found[0][1], found[0][0].serial_number
    names = ", ".join(p.device for p, _ in found)
    if not sys.stdin.isatty():
        for _, arm in found:
            arm.close()
        raise ArmError(f"More than one arm is plugged in ({names}). Say which one to drive with --port.")
    print(f"\n{len(found)} arms are plugged in ({names}).\n"
          "Move a joint of the one you want to DRIVE by hand now (the follower, the one with the gripper)...")
    chosen = wiggled([arm for _, arm in found])
    for _, arm in found:
        if arm is not chosen:
            arm.close()
    if chosen is None:
        raise ArmError("Neither arm moved. If the one you want is stiff, its motors are still on: switch its power "
                       "off and on, or name its port with --port.")
    print(f"Using {chosen.name}.\n")
    return chosen, next(p.serial_number for p, arm in found if arm is chosen)
