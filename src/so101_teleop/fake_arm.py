"""An SO-101 made of software, for --sim and the tests.

It takes the place of the serial port: it receives the same bytes a real chain of servos would and
answers them, so everything above the cable runs exactly as it does with the real arm.
"""

from __future__ import annotations

import time

from .feetech import (
    BROADCAST,
    FIRST_RAM_ADDRESS,
    HEADER,
    PING,
    PORT_ERRORS,
    READ,
    REGISTERS,
    SYNC_READ,
    SYNC_WRITE,
    WRITE,
    checksum,
    decode,
    encode,
)

# A typical LeRobot calibration (motor units) and a folded pose the arm can sit in with the motors off
LIMITS = {1: (740, 3355), 2: (856, 3238), 3: (958, 3136), 4: (894, 3200), 5: (0, 4095), 6: (1250, 2707)}
FOLDED = {1: 2048, 2: 880, 3: 2990, 4: 1000, 5: 2048, 6: 1300}
TOP_SPEED = 3000  # motor units per second


class FakeServos:
    def __init__(self, limits=None, start=None, clock=time.perf_counter):
        self.limits = dict(LIMITS if limits is None else limits)
        self.clock = clock
        self.last_time = clock()
        self.answers = b""
        self.unplugged = False      # tests: the cable came out
        self.jammed: set[int] = set()  # tests: these motors can't move
        self.alarms: dict[int, int] = {}  # tests: alarm bits a motor reports
        self.memory = {motor: bytearray(256) for motor in self.limits}
        self.position = {}
        for motor, (low, high) in self.limits.items():
            self.position[motor] = float((FOLDED if start is None else start)[motor])
            for name, value in [("Model_Number", 777), ("Min_Position_Limit", low), ("Max_Position_Limit", high),
                                ("Torque_Limit", 500 if motor == 6 else 1000), ("Present_Voltage", 121),
                                ("Present_Temperature", 32), ("Goal_Position", int(self.position[motor]))]:
                self.poke(name, motor, value)

    # ---- what a test (or the --sim picture) can look at directly ----
    def poke(self, name: str, motor: int, value: int) -> None:
        register = REGISTERS[name]
        self.memory[motor][register.address:register.address + register.size] = encode(register, value)

    def peek(self, name: str, motor: int) -> int:
        register = REGISTERS[name]
        return decode(register, bytes(self.memory[motor][register.address:register.address + register.size]))

    def push(self, motor: int, position: float) -> None:
        """Move a joint by hand."""
        self.position[motor] = float(position)

    # ---- the motors ----
    def _move(self) -> None:
        now = self.clock()
        most = TOP_SPEED * max(0.0, now - self.last_time)
        self.last_time = now
        for motor in self.memory:
            low, high = self.limits[motor]
            if self.peek("Torque_Enable", motor) and motor not in self.jammed:
                goal = min(high, max(low, self.peek("Goal_Position", motor)))
                self.position[motor] += min(most, max(-most, goal - self.position[motor]))
            self.poke("Present_Position", motor, round(self.position[motor]))

    def _answer(self, motor: int, data: bytes = b"") -> None:
        body = bytes([motor, len(data) + 2, self.alarms.get(motor, 0)]) + data
        self.answers += HEADER + body + bytes([checksum(body)])

    def _store(self, motor: int, address: int, data: bytes) -> None:
        if address < FIRST_RAM_ADDRESS:
            raise AssertionError(f"wrote permanent memory at address {address}")
        if motor in self.memory:
            self.memory[motor][address:address + len(data)] = data

    # ---- the serial port ----
    def write(self, data: bytes) -> int:
        if self.unplugged:
            raise OSError("device not configured")
        assert data[:2] == HEADER and len(data) == data[3] + 4 and data[-1] == checksum(data[2:-1]), data.hex(" ")
        self._move()
        motor, instruction, params = data[2], data[4], data[5:-1]
        if instruction == SYNC_READ:
            address, size, motors = params[0], params[1], params[2:]
            for m in motors:
                if m in self.memory:
                    self._answer(m, bytes(self.memory[m][address:address + size]))
        elif instruction == SYNC_WRITE:
            address, size, body = params[0], params[1], params[2:]
            for i in range(0, len(body), size + 1):
                self._store(body[i], address, body[i + 1:i + 1 + size])
        elif motor in self.memory and motor != BROADCAST:
            if instruction == PING:
                self._answer(motor)
            elif instruction == READ:
                self._answer(motor, bytes(self.memory[motor][params[0]:params[0] + params[1]]))
            elif instruction == WRITE:
                self._store(motor, params[0], params[1:])
                self._answer(motor)
        return len(data)

    def read(self, count: int) -> bytes:
        if self.unplugged:
            raise OSError("device not configured")
        data, self.answers = self.answers[:count], self.answers[count:]
        return data

    def reset_input_buffer(self) -> None:
        if self.unplugged:  # what pyserial does on Mac and Linux (and termios.error is not an OSError)
            raise PORT_ERRORS[-1]("device not configured")
        self.answers = b""

    def close(self) -> None:
        pass
