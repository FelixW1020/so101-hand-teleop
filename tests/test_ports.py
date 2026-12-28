"""Which arm gets driven when there is more than one thing on USB."""

from types import SimpleNamespace

import pytest

from so101_teleop import ports, tools
from so101_teleop.app import get_arm
from so101_teleop.arm import IDS, Arm, ArmError
from so101_teleop.fake_arm import FakeServos
from so101_teleop.feetech import Bus
from so101_teleop.settings import Settings


@pytest.fixture
def usb(monkeypatch, clock):
    """usb(A=servos, B=None, ...) plugs these in. None: no power. An exception: can't be opened."""
    opened = []

    def plug(pid=ports.CH343, serials=True, **chains):
        monkeypatch.setattr(ports, "usb_ports", lambda: [
            SimpleNamespace(device=name, vid=ports.WCH, pid=pid, serial_number=f"no{name}" if serials else None)
            for name in chains])

        def open_(name):
            opened.append(name)
            if isinstance(chains[name], Exception):
                raise chains[name]
            servos = chains[name] or FakeServos(clock=clock.perf_counter)
            if chains[name] is None:
                servos.memory.clear()
            return Arm(Bus(servos), name)

        monkeypatch.setattr(ports.Arm, "open", staticmethod(open_))
        return opened

    monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: True))
    return plug


@pytest.fixture
def new(clock):
    return lambda: FakeServos(clock=clock.perf_counter)


def test_the_only_arm_is_taken_and_remembered(usb, new, tmp_path, capsys):
    usb(A=new())
    settings = Settings(tmp_path)
    assert get_arm(settings, None).name == "A"
    assert Settings(tmp_path).changes["arm"] == "noA" and "--port" in capsys.readouterr().out
    get_arm(settings, None)
    assert capsys.readouterr().out == ""


def test_a_leader_is_not_taken_because_the_follower_has_no_power(usb, new, tmp_path):
    usb(LEADER=new(), FOLLOWER=None)
    settings = Settings(tmp_path)
    with pytest.raises(ArmError, match="not this one: FOLLOWER"):
        get_arm(settings, None)
    assert not settings.changes
    assert get_arm(settings, "LEADER").name == "LEADER"  # unless you say so


def test_a_leader_is_not_taken_because_the_follower_is_unplugged(usb, new, monkeypatch):
    usb(LEADER=new())
    asked = []
    monkeypatch.setattr(ports, "ask", asked.append)
    ports.connect(None, "noFOLLOWER")
    assert "isn't plugged in" in asked[0]


def test_naming_another_arm_changes_which_is_remembered(usb, new, tmp_path):
    usb(A=new(), B=new())
    settings = Settings(tmp_path)
    get_arm(settings, "A")
    get_arm(settings, "B")
    assert get_arm(settings, None).name == "B"


def test_boards_without_a_serial_number_are_remembered_by_port(usb, new, tmp_path):
    usb(pid=0x7523, serials=False, A=new(), B=new())
    settings = Settings(tmp_path)
    get_arm(settings, "B")
    assert get_arm(settings, None).name == "B"


def test_the_real_reason_is_shown(usb):
    usb(A=ArmError("Couldn't open A: permission denied"))
    with pytest.raises(ArmError, match="permission denied"):
        ports.connect(None)
    usb(A=None)
    with pytest.raises(ArmError, match="power supply"):
        ports.connect(None)


def test_leaves_arduinos_and_printers_alone(usb, new):
    opened = usb(pid=0x7523, PRINTER=new())
    with pytest.raises(ArmError, match="--port PRINTER"):
        ports.connect(None)
    assert not opened


def test_release_works_with_a_dead_motor(usb, new, tmp_path, monkeypatch, capsys):
    broken, leader = new(), new()
    for i in IDS.values():
        broken.poke("Torque_Enable", i, 1)
    dead = broken.memory.pop(4)
    usb(A=leader, B=broken)
    asked = []
    monkeypatch.setattr(tools, "ask", asked.append)
    tools.release(Settings(tmp_path), None)
    assert len(asked) == 1 and "arm on B" in asked[0] and "no answer from wrist_flex" in capsys.readouterr().out
    assert dead and not any(broken.peek("Torque_Enable", i) for i in (1, 2, 3, 5, 6))
