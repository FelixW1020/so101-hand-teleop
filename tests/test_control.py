import numpy as np
import pytest

from so101_teleop.arm import FULL_TRAVEL, JOINTS, Calibration
from so101_teleop.control import MAX_SPEED, RANGE_SECONDS, Controller, step_goal
from so101_teleop.settings import DEFAULTS, merge
from so101_teleop.tracking import POSE_ARM, Seen


def seen_from(frame, side="right") -> Seen:
    """The tracker's output for one recorded picture (the fixture keeps only the points that are used)."""
    if frame["pose_image"] is None:
        pose_image = pose_world = None
    else:
        pose_image, pose_world = [[0, 0, 0, 0]] * 33, [[0, 0, 0]] * 33
        for i, a, b in zip(POSE_ARM[side], frame["pose_image"], frame["pose_world"]):
            pose_image[i], pose_world[i] = a, b
    hand = frame["hand_image"]
    return Seen(pose_image, pose_world, [hand] if hand else [], [frame["hand_world"]] if hand else [])


def make(session, calibration, **kw):
    g = calibration.joints["gripper"]
    jaws = {"closed": 100 * (1300 - g.low) / (g.high - g.low), "open": 100 * (1900 - g.low) / (g.high - g.low)}
    mapping = merge(DEFAULTS, {m: {"gripper": jaws} for m in ("reach", "arm", "hand")})  # the original's jaw positions
    ready = calibration.pose(session["ready"], digits=9)
    return Controller(session["mode"], "right", mapping, ready, calibration, swept_range=session["range"], **kw)


@pytest.mark.parametrize("i", [0, 1, 2], ids=["reach", "arm", "hand"])
def test_same_motor_goals_as_the_original_code(recorded, calibration, band_for, i):
    session = recorded["sessions"][i]
    c = make(session, calibration, band_cache=band_for(calibration))
    c.floor = -np.inf  # new since: the arm and hand modes used to go through the table
    off = []
    for frame in session["frames"]:
        c.live = frame["live"]
        goal = c.step(seen_from(frame), frame["t"], centre=frame["centre"]).goal
        off.append(max(abs(goal[j] - old) for j, old in zip(JOINTS, frame["goal"])))
    # 11 raw = 1 degree. The solver's last digits differ a little between computers.
    assert np.percentile(off, 95) <= 6 and max(off) <= 25, (np.percentile(off, 95), max(off))


def other_arms():
    rng = np.random.default_rng(3)
    for _ in range(4):
        limits = {}
        for j, full in FULL_TRAVEL.items():
            span, middle = full * rng.uniform(0.95, 1.08) * 4095 / 360, 2047 + rng.uniform(-150, 150)
            limits[j] = (int(middle - span / 2), int(middle + span / 2))
        limits["wrist_roll"] = (0, 4095)
        yield Calibration.from_limits(limits)


@pytest.mark.parametrize("mode", ["reach", "arm", "hand"])
@pytest.mark.parametrize("other", list(other_arms()))
def test_goals_are_safe_on_any_arm_whatever_the_camera_says(recorded, band_for, other, mode):
    """Wild tracking on arms with other calibrations: inside the end stops, never faster than the limit, never
    below the floor."""
    rng = np.random.default_rng(0)
    c = Controller(mode, "right", DEFAULTS, DEFAULTS["ready"], other, band_cache=band_for(other))
    frames = recorded["sessions"][0]["frames"][:120]
    last, t, sent = dict(c.goal), 0.0, 0
    for n, frame in enumerate(frames):
        dt = rng.uniform(0.02, 0.15)
        t += dt
        seen = seen_from(frame)
        if n > 5 and rng.random() < 0.5:  # nonsense
            seen = Seen([[*rng.uniform(0, 1, 3), 1.0] for _ in range(33)], rng.normal(0, 0.6, (33, 3)).tolist(),
                        [rng.uniform(0, 1, (21, 3)).tolist()], [rng.normal(0, 0.1, (21, 3)).tolist()])
        c.live = n > 2
        step = c.step(seen, t, centre=n == 1)
        for j in JOINTS:
            r = other.joints[j]
            assert max(0, r.low + 50) <= step.goal[j] <= min(4095, r.high - 50)
            if step.send:
                assert abs(step.goal[j] - last[j]) <= MAX_SPEED[j] * max(dt, 0.05) + 1
        if mode == "reach" and step.want:
            assert step.target[2] >= DEFAULTS["reach"]["floor"] - 1e-9
        if mode != "reach":
            assert c.kin.clearance(step.goal) >= DEFAULTS["reach"]["floor"] - 1e-9
        sent += step.send
        last = dict(step.goal)
    assert sent > 20


def test_holds_when_you_leave(recorded, calibration, band_for):
    c = make(recorded["sessions"][0], calibration, band_cache=band_for(calibration))
    frames = recorded["sessions"][0]["frames"]
    c.step(seen_from(frames[0]), 0.0, centre=True)
    c.live = True
    for n, frame in enumerate(frames[1:20]):
        last = c.step(seen_from(frame), 0.08 * (n + 1))
    assert last.send
    gone = [c.step(Seen(None, None, [], []), 2.0 + 0.1 * n) for n in range(20)]
    assert not any(s.send or s.seen for s in gone)
    assert all(s.goal == last.goal for s in gone)


def test_losing_only_the_hand_is_no_reason_to_move(recorded, calibration, band_for):
    """Your arm stays in view and perfectly still, but the hand isn't found for a while. (The target used to jump from
    the fingertips to the wrist.)"""
    c = make(recorded["sessions"][0], calibration, band_cache=band_for(calibration))
    still = seen_from(next(f for f in recorded["sessions"][0]["frames"] if f["hand_image"]))
    c.step(still, 0.0, centre=True)
    c.live = True
    for n in range(100):
        before = c.step(still, 0.03 * (n + 1))
    lost = [c.step(still._replace(hands_image=[], hands_world=[]), 3.03 + 0.03 * n) for n in range(40)]
    back = [c.step(still, 4.3 + 0.03 * n) for n in range(20)]
    assert before.send and back[-1].send
    assert lost[5].send and not lost[15].send and not lost[-1].seen
    for s in lost + back:
        assert max(abs(s.goal[j] - before.goal[j]) for j in JOINTS) <= 3


def test_lifting_your_arm_does_not_push_the_gripper_into_the_table(arm):
    """Arm mode, asked for a pose with the gripper below the base."""
    c = Controller("arm", "right", DEFAULTS, DEFAULTS["ready"], arm.calibration)
    r = DEFAULTS["ready"]
    want = arm.calibration.raw({**r, "shoulder_pan": 20, "shoulder_lift": r["shoulder_lift"] - 30,
                                "elbow_flex": r["elbow_flex"] - 30})
    assert c.kin.clearance(want) < 0.0
    for _ in range(200):
        c.goal = c._off_the_table(step_goal(c.goal, want, 0.03))
        assert c.kin.clearance(c.goal) >= c.floor
    assert abs(c.goal["shoulder_pan"] - want["shoulder_pan"]) < 10  # what doesn't lower it goes on


def test_does_nothing_before_the_centre_is_set(recorded, calibration, band_for):
    c = make(recorded["sessions"][0], calibration, band_cache=band_for(calibration))
    c.live = True
    steps = [c.step(seen_from(f), f["t"]) for f in recorded["sessions"][0]["frames"][:20]]
    assert not any(s.send for s in steps) and steps[-1].goal == c.ready
    assert not c.start_sweep(0.0)


def test_centre_pose_means_ready_pose(recorded, calibration, band_for):
    session = {**recorded["sessions"][0], "range": None}
    c = make(session, calibration, band_cache=band_for(calibration))
    frame = seen_from(session["frames"][0])
    c.step(frame, 0.0, centre=True)
    want = c.step(frame, 0.05).want
    assert all(abs(want[j] - c.ready[j]) < 30 for j in JOINTS if j != "gripper")


def test_sweep(recorded, calibration, band_for):
    c = make({**recorded["sessions"][0], "range": None}, calibration, band_cache=band_for(calibration))
    frames = recorded["sessions"][0]["frames"]
    c.step(seen_from(frames[0]), 0.0, centre=True)
    c.live = True
    assert c.start_sweep(0.0)
    assert not c.live
    for n, frame in enumerate(frames[1:120]):
        t = 0.08 * (n + 1)
        c.step(seen_from(frame), t)
        assert c.finish_sweep(t) is None or t >= RANGE_SECONDS
    result = c.finish_sweep(RANGE_SECONDS) if c.sweep_ends else c.range
    assert {"swing", "out_abs", "height_abs", "pinch"} <= result.keys()


def test_mirror_and_reverse(recorded, calibration, band_for):
    session = {**recorded["sessions"][0], "range": None}
    frames = [seen_from(f) for f in session["frames"][:60]]

    def turn(changes):
        c = make(session, calibration, band_cache=band_for(calibration))
        c.use(merge(DEFAULTS, changes))
        c.step(frames[0], 0.0, centre=True)
        return np.array([c.step(f, 0.08 * (n + 1)).want["shoulder_pan"] - c.ready["shoulder_pan"]
                         for n, f in enumerate(frames[1:])])

    plain, mirrored = turn({}), turn({"mirror": True})
    reversed_ = turn({"reach": {"axes": {"right": -1}}})
    assert np.abs(plain).max() > 20
    assert np.allclose(plain, -mirrored, atol=6) and np.allclose(mirrored, reversed_, atol=2)
