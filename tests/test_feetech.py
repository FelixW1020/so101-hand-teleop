import pytest

from so101_teleop.fake_arm import FakeServos
from so101_teleop.feetech import REGISTERS, Bus, BusError, decode, encode

ALL = [1, 2, 3, 4, 5, 6]


class Wire(FakeServos):
    """The emulated arm, keeping what it was sent."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.sent = []

    def write(self, data):
        self.sent.append(data.hex(" "))
        return super().write(data)


def test_packets_are_the_ones_lerobot_sends():
    # Captured from LeRobot's own driver doing the same things to the same emulated arm
    wire = Wire()
    bus = Bus(wire)
    bus.sync_read("Present_Position", ALL)
    bus.sync_read("Homing_Offset", ALL)
    bus.sync_read("Present_Voltage", ALL)
    bus.sync_write("Goal_Position", {i: 1000 + 300 * (i - 1) for i in ALL})
    bus.sync_write("Torque_Limit", {i: 700 for i in ALL})
    bus.write("Torque_Enable", 3, 1)
    bus.read("Present_Position", 3)
    bus.write("Torque_Enable", 3, 0)
    assert wire.sent == [
        "ff ff fe 0a 82 38 02 01 02 03 04 05 06 26",
        "ff ff fe 0a 82 1f 02 01 02 03 04 05 06 3f",
        "ff ff fe 0a 82 3e 01 01 02 03 04 05 06 21",
        "ff ff fe 16 83 2a 02 01 e8 03 02 14 05 03 40 06 04 6c 07 05 98 08 06 c4 09 fd",
        "ff ff fe 16 83 30 02 01 bc 02 02 bc 02 03 bc 02 04 bc 02 05 bc 02 06 bc 02 ad",
        "ff ff 03 04 03 28 01 cc",
        "ff ff 03 04 02 38 02 bc",
        "ff ff 03 04 03 28 00 cd",
    ]


@pytest.mark.parametrize("name,value", [("Homing_Offset", -1561), ("Homing_Offset", 2014), ("Present_Position", -5),
                                        ("Goal_Position", 4095), ("Torque_Enable", 1)])
def test_numbers_survive_the_trip(name, value):
    assert decode(REGISTERS[name], encode(REGISTERS[name], value)) == value


@pytest.mark.parametrize("name", [n for n, r in REGISTERS.items() if r.address < 40])
def test_never_writes_permanent_memory(name):
    wire = Wire()
    bus = Bus(wire)
    with pytest.raises(PermissionError):
        bus.write(name, 1, 0)
    with pytest.raises(PermissionError):
        bus.sync_write(name, {1: 0})
    assert wire.sent == []


def test_skips_noise_before_an_answer():
    class Noisy(FakeServos):
        def _answer(self, motor, data=b""):
            self.answers += b"\x00\xff\x13"
            super()._answer(motor, data)

    assert Bus(Noisy()).sync_read("Present_Voltage", ALL) == dict.fromkeys(ALL, 121)


def test_garbled_answer_is_asked_for_again():
    class Garbled(FakeServos):
        spoil = 1

        def _answer(self, motor, data=b""):
            super()._answer(motor, data)
            if self.spoil:
                self.spoil -= 1
                self.answers = self.answers[:-1] + bytes([self.answers[-1] ^ 0x40])

    assert Bus(Garbled()).read("Present_Voltage", 2) == 121
    with pytest.raises(BusError):
        Bus(Garbled()).read("Present_Voltage", 2, retries=0)


def test_missing_motor():
    servos = FakeServos()
    del servos.memory[4]
    bus = Bus(servos)
    assert [bus.ping(i) for i in ALL] == [True, True, True, False, True, True]
    with pytest.raises(BusError):
        bus.sync_read("Present_Position", ALL)
