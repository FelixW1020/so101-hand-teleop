"""A small driver for the Feetech STS3215 servos in the SO-101, on top of pyserial.

It speaks just enough of the protocol to drive the arm: ping, read, write, and the "sync" versions
that read or write one register on all six motors in a single packet.

It refuses to write the servos' permanent memory (addresses below 40), which is where the motor
ids and your calibration live. Nothing this program does can change them.
"""

from __future__ import annotations

import os
import time
from typing import NamedTuple

HEADER = b"\xff\xff"
PING, READ, WRITE, SYNC_READ, SYNC_WRITE = 0x01, 0x02, 0x03, 0x82, 0x83
BROADCAST = 0xFE
BAUD = 1_000_000
TIMEOUT = 0.05  # seconds to wait for an answer; USB adapters can sit on one for 16 ms
FIRST_RAM_ADDRESS = 40
OVERHEATED, OVERLOADED = 4, 32  # alarm bits that come with every answer

try:
    import termios

    PORT_ERRORS = (OSError, termios.error)  # pyserial lets the second one through when the cable comes out
except ImportError:  # Windows
    PORT_ERRORS = (OSError,)


class Register(NamedTuple):
    address: int
    size: int
    sign_bit: int | None = None  # negative numbers are "sign bit + magnitude" on these servos


REGISTERS = {
    # permanent memory: read only, as far as this program is concerned
    "Model_Number": Register(3, 2),
    "Min_Position_Limit": Register(9, 2),
    "Max_Position_Limit": Register(11, 2),
    "Homing_Offset": Register(31, 2, 11),
    "Operating_Mode": Register(33, 1),
    # working memory: forgotten when the power goes off
    "Torque_Enable": Register(40, 1),
    "Goal_Position": Register(42, 2, 15),
    "Torque_Limit": Register(48, 2),
    "Present_Position": Register(56, 2, 15),
    "Present_Voltage": Register(62, 1),
    "Present_Temperature": Register(63, 1),
}


class BusError(OSError):
    """A motor didn't answer, or its answer was garbled."""


def checksum(body: bytes) -> int:
    return ~sum(body) & 0xFF


def packet(motor: int, instruction: int, params: bytes = b"") -> bytes:
    body = bytes([motor, len(params) + 2, instruction]) + params
    return HEADER + body + bytes([checksum(body)])


def encode(register: Register, value: int) -> bytes:
    value = int(value)
    if register.sign_bit is not None and value < 0:
        value = -value | (1 << register.sign_bit)
    if not 0 <= value < 1 << (8 * register.size):
        raise ValueError(f"{value} doesn't fit in {register.size} byte(s)")
    return value.to_bytes(register.size, "little")


def decode(register: Register, data: bytes) -> int:
    value = int.from_bytes(data, "little")
    if register.sign_bit is not None and value & (1 << register.sign_bit):
        value = -(value & ((1 << register.sign_bit) - 1))
    return value


def open_serial(port: str):
    import serial

    # exclusive: a second program sending goals to the same arm would make it jump between the two
    options = {"exclusive": True} if os.name == "posix" else {}
    return serial.Serial(port, BAUD, timeout=TIMEOUT, write_timeout=0.2, **options)


class Bus:
    """The chain of motors on one serial port. `connection` is a pyserial port or a FakeServos."""

    def __init__(self, connection):
        self.connection = connection
        self.alarms: dict[int, int] = {}  # motor -> the alarm bits in its last answer

    def close(self) -> None:
        self.connection.close()

    # ---- packets ----
    def _send(self, data: bytes) -> None:
        try:
            self.connection.reset_input_buffer()  # drop late answers to an earlier question
            self.connection.write(data)
        except PORT_ERRORS as e:
            raise BusError(f"the serial port failed: {e}") from e

    def _read(self, count: int) -> bytes:
        try:
            return self.connection.read(count)
        except PORT_ERRORS as e:
            raise BusError(f"the serial port failed: {e}") from e

    def _receive(self) -> tuple[int, bytes]:
        """The next answer: (motor id, its data). Skips stray bytes before the header."""
        deadline = time.perf_counter() + TIMEOUT
        head = b""
        while True:
            head += self._read(4 - len(head))
            if len(head) == 4 and head[:2] == HEADER and head[2] != 0xFF:
                break
            if time.perf_counter() > deadline:
                raise BusError("no answer")
            if len(head) == 4:
                head = head[1:]
        motor, length = head[2], head[3]
        rest = self._read(length)
        if length < 2 or len(rest) < length:
            raise BusError(f"motor {motor}: answer cut short")
        if checksum(head[2:] + rest[:-1]) != rest[-1]:
            raise BusError(f"motor {motor}: garbled answer")
        self.alarms[motor] = rest[0]  # the data is good even if an alarm is on
        return motor, rest[1:-1]

    @staticmethod
    def _retry(action, retries: int):
        for attempt in range(retries + 1):
            try:
                return action()
            except BusError:
                if attempt == retries:
                    raise

    @staticmethod
    def _writable(name: str) -> Register:
        register = REGISTERS[name]
        if register.address < FIRST_RAM_ADDRESS:
            raise PermissionError(f"{name} is in the motors' permanent memory; this program never writes there")
        return register

    # ---- one motor ----
    def ping(self, motor: int, retries: int = 1) -> bool:
        def ask():
            self._send(packet(motor, PING))
            answered, _ = self._receive()
            return answered == motor

        try:
            return self._retry(ask, retries)
        except BusError:
            return False

    def read(self, name: str, motor: int, retries: int = 2) -> int:
        register = REGISTERS[name]

        def ask():
            self._send(packet(motor, READ, bytes([register.address, register.size])))
            answered, data = self._receive()
            if answered != motor or len(data) != register.size:
                raise BusError(f"motor {motor}: unexpected answer")
            return decode(register, data)

        return self._retry(ask, retries)

    def write(self, name: str, motor: int, value: int, retries: int = 2) -> None:
        """Write one register and wait for the motor to confirm it."""
        register = self._writable(name)
        data = packet(motor, WRITE, bytes([register.address]) + encode(register, value))

        def ask():
            self._send(data)
            answered, _ = self._receive()
            if answered != motor:
                raise BusError(f"motor {motor}: unexpected answer")

        self._retry(ask, retries)

    # ---- all motors in one packet ----
    def sync_read(self, name: str, motors: list[int], retries: int = 2) -> dict[int, int]:
        register = REGISTERS[name]

        def ask():
            self._send(packet(BROADCAST, SYNC_READ, bytes([register.address, register.size, *motors])))
            values = {}
            for _ in motors:
                motor, data = self._receive()
                if len(data) != register.size:
                    raise BusError(f"motor {motor}: unexpected answer")
                values[motor] = decode(register, data)
            if set(values) != set(motors):
                raise BusError(f"no answer from motor(s) {sorted(set(motors) - set(values))}")
            return values

        return self._retry(ask, retries)

    def sync_write(self, name: str, values: dict[int, int]) -> None:
        """Write one register on several motors. The motors don't confirm a sync write."""
        register = self._writable(name)
        body = b"".join(bytes([motor]) + encode(register, value) for motor, value in values.items())
        self._send(packet(BROADCAST, SYNC_WRITE, bytes([register.address, register.size]) + body))
