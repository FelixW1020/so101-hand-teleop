import math

import numpy as np
import pytest

from so101_teleop.kinematics import SO101, _lowest, careful_path
from so101_teleop.settings import DEFAULTS


@pytest.fixture(scope="module")
def kin(calibration):
    return SO101(calibration)


def degrees(*values):
    return np.radians(values)


def test_ready_pose_is_where_the_readme_says(kin, calibration):
    tip, direction = kin.tip_and_dir(kin.to_rad(calibration.raw(DEFAULTS["ready"])))
    assert abs(-tip[0] - 0.25) < 0.01  # forward is -x
    assert abs(tip[2] - 0.18) < 0.01
    assert abs(math.degrees(math.asin(direction[2])) + 37) < 2


def test_raw_and_radians_agree(kin):
    raw = {"shoulder_pan": 1953, "shoulder_lift": 1260, "elbow_flex": 1277, "wrist_flex": 924, "wrist_roll": 2248}
    assert kin.to_raw(kin.to_rad(raw)) == raw


def test_inverse_undoes_forward(kin):
    lo, hi = degrees(-100, -95, -90, -90, -150), degrees(100, 95, 90, 90, 150)
    q = degrees(0, -70, -61, -88, 0)
    for target in [(0.28, 0.0, 0.10), (0.33, 0.05, 0.20), (0.27, -0.10, 0.06)]:
        target = np.array([kin.pan_xy[0] - target[0], target[1], target[2]])
        for _ in range(6):
            q = kin.ik(q, target, None, lo, hi)
        assert np.linalg.norm(kin.tip_and_dir(q)[0] - target) < 0.004
        assert (q >= lo - 1e-9).all() and (q <= hi + 1e-9).all()


def test_lifts_off_the_table_first(kin):
    ready = degrees(0, -70, -61, -88, 0)
    for start in [degrees(0, 60, -40, 20, 0), degrees(40, 75, -75, 0, 30), degrees(0, 20, 40, 30, 0)]:
        path = careful_path(kin, start, ready)
        points = [start, *path]
        low = min(_lowest(kin, a, b) for a, b in zip(points, points[1:]))
        assert low >= min(_lowest(kin, start, start), _lowest(kin, start, ready)) - 0.0101
        assert np.allclose(path[-1], ready)


def test_folded_arm_goes_straight(kin):
    assert len(careful_path(kin, degrees(0, -103, 83, -92, 0), degrees(0, -70, -61, -88, 0))) == 1

