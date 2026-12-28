import gzip
import json
import os
from pathlib import Path

import pytest

from so101_teleop import arm as arm_module
from so101_teleop.arm import Arm, Calibration
from so101_teleop.fake_arm import FakeServos
from so101_teleop.feetech import Bus

DATA = Path(__file__).parent / "data"


class FakeTime:
    """A clock that only moves when someone sleeps, so slow moves are tested in no time."""

    def __init__(self):
        self.now = 100.0

    def perf_counter(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock(monkeypatch):
    fake = FakeTime()
    monkeypatch.setattr(arm_module, "time", fake)
    return fake


@pytest.fixture
def servos(clock):
    return FakeServos(clock=clock.perf_counter)


@pytest.fixture
def arm(servos):
    a = Arm(Bus(servos), "test arm")
    a.check()
    return a


@pytest.fixture(scope="session")
def recorded():
    """Slices of real sessions, with the motor goals the original code (tag official-2026-11-29) gave for them."""
    return json.loads(gzip.decompress((DATA / "sessions.json.gz").read_bytes()))


@pytest.fixture(scope="session")
def calibration(recorded):
    return Calibration.from_dict(recorded["calibration"])


@pytest.fixture(scope="session")
def band_for(tmp_path_factory):
    """A place to keep each arm's reach map, which takes seconds to compute. Shared by all tests of a run."""
    folder = tmp_path_factory.getbasetemp()
    folder = (folder.parent if "PYTEST_XDIST_WORKER" in os.environ else folder) / "bands"

    def path(calibration: Calibration) -> Path:
        name = "-".join(str(r.low) for r in calibration.joints.values())
        return folder / f"{name}.json"

    return path
