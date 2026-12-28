"""Finding the arm among the computer's serial ports."""

from __future__ import annotations

import sys
import time
from typing import NamedTuple

from .arm import Arm, ArmError
from .feetech import BusError
from .terminal import ask, tell

# The USB chip on the usual servo boards (Waveshare, Feetech): WCH's CH343
WCH, CH343 = 0x1A86, 0x55D3
WIGGLE = 120           # raw units (~10 deg) a joint must move to count as "wiggled"
WIGGLE_SECONDS = 60
NO_POWER = "Is the arm's power supply plugged in and switched on? USB alone doesn't power the motors."


def usb_ports() -> list:
    from serial.tools import list_ports

    return sorted((p for p in list_ports.comports() if p.vid is not None), key=lambda p: p.device)


def boards() -> list:
    return [p for p in usb_ports() if (p.vid, p.pid) == (WCH, CH343)]


def doubtful() -> list:
    """Ports with another chip of the same maker. Some servo boards have it, but so do many Arduinos and 3D printers,
    and those restart when their port is opened. So these are only opened when named with --port."""
    return [p for p in usb_ports() if p.vid == WCH and p.pid != CH343]


class Search(NamedTuple):
    arms: list[tuple[object, Arm]]  # (port, arm), opened
    silent: list[str]               # boards whose motors don't answer
    refused: list[ArmError]         # boards that couldn't be opened, and why

    def close(self, but: Arm | None = None) -> None:
        for _, arm in self.arms:
            if arm is not but:
                arm.close()


def find_arms(least: int = 6) -> Search:
    """Look at every servo board on USB. An arm counts if at least `least` of its motors answer."""
    found = Search([], [], [])
    for port in boards():
        try:
            arm = Arm.open(port.device)
        except ArmError as e:
            found.refused.append(e)
            continue
        if len(arm.answering()) >= least:
            found.arms.append((port, arm))
        else:
            arm.close()
            found.silent.append(port.device)
    return found


def nothing_found(search: Search) -> ArmError:
    """Why there is no arm to drive."""
    if search.refused:
        return search.refused[0]
    if search.silent:
        return ArmError(f"Found a servo board on {', '.join(search.silent)}, but its six motors don't answer. {NO_POWER}")
    if doubtful():
        names = ", ".join(p.device for p in doubtful())
        return ArmError(f"No usual servo board found, but there is something on {names} that could be one. It could also be an "
                        "Arduino or a 3D printer, which would restart, so it was left alone.\n"
                        f"If it is the arm, say so: --port {doubtful()[0].device}")
    others = ", ".join(p.device for p in usb_ports()) or "none"
    return ArmError("No SO-101 found. Plug in its USB cable and its power supply, and try again.\n"
                    f"If it is on another kind of USB adapter, name the port: --port NAME (USB ports here: {others}).")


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


def connect(port: str | None, saved_serial: str | None = None, saved_port: str | None = None) -> tuple[Arm, str | None]:
    """Open the arm: the port given, else the one used last time, else the only one plugged in, else ask.
    Returns the arm and its board's USB serial number (to remember it by; port names change).

    A leader arm looks just like a follower from here. So whenever it isn't certain which one is meant, this asks."""
    here = usb_ports()
    if port:
        return Arm.open(port), next((p.serial_number for p in here if p.device == port), None)
    for p in here:
        if saved_serial and p.serial_number == saved_serial:
            return Arm.open(p.device), saved_serial
        if saved_port and p.device == saved_port:
            return Arm.open(p.device), p.serial_number
    search = find_arms()
    if not search.arms:
        raise nothing_found(search)
    names = ", ".join(p.device for p, _ in search.arms)
    others = search.silent + [str(e).splitlines()[0] for e in search.refused]
    if others:
        search.close()
        raise ArmError(f"More than one servo board is plugged in. The arm on {names} answers, but not this one: "
                       f"{'; '.join(others)}\nIf that is the arm you want to drive, switch on its power supply and close other "
                       f"programs that use it. If it isn't, name the right one: --port {search.arms[0][0].device}")
    if not sys.stdin.isatty() and (len(search.arms) > 1 or saved_serial or saved_port):
        search.close()
        raise ArmError(f"Not sure which arm to drive (plugged in: {names}). Name it with --port.")
    if len(search.arms) == 1:
        found, arm = search.arms[0]
        if saved_serial or saved_port:
            try:
                ask(f"\nThe arm you used last time isn't plugged in, but there is one on {names}.\n"
                    "Press Enter to drive that one, or Ctrl+C to stop here... ")
            except BaseException:
                search.close()
                raise
        return arm, found.serial_number
    tell(f"\n{len(search.arms)} arms are plugged in ({names}).\n"
         "Move a joint of the one you want to DRIVE by hand now (the follower, the one with the gripper)...")
    chosen = wiggled([arm for _, arm in search.arms])
    search.close(but=chosen)
    if chosen is None:
        raise ArmError("Neither arm moved. If the one you want is stiff, its motors are still on: switch its power "
                       "off and on, or name its port with --port.")
    tell(f"Using {chosen.name}.\n")
    return chosen, next(p.serial_number for p, arm in search.arms if arm is chosen)
