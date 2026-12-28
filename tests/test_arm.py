import json

import pytest

from so101_teleop import tools
from so101_teleop.app import go
from so101_teleop.arm import FULL_TRAVEL, IDS, JOINTS, Arm, ArmError, Blocked, Calibration
from so101_teleop.control import Controller
from so101_teleop.fake_arm import FakeServos
from so101_teleop.feetech import Bus, BusError
from so101_teleop.settings import DEFAULTS

FACTORY = {i: (0, 4095) for i in range(1, 7)}


def controller(arm):
    return Controller("arm", "right", DEFAULTS, DEFAULTS["ready"], arm.calibration)


def test_calibration_comes_from_the_motors(arm):
    assert arm.calibration.joints["elbow_flex"].low == 958
    assert arm.calibration.joints["elbow_flex"].middle == 2047
    assert not arm.calibration.uncalibrated() and not arm.calibration.problems()


def test_poses_mean_the_same_on_another_arm(calibration, arm):
    pose = DEFAULTS["ready"]
    for c in (calibration, arm.calibration):
        back = c.pose(c.raw(pose))
        assert all(abs(back[j] - pose[j]) < 0.1 for j in JOINTS)


def test_switching_on_moves_nothing(arm, servos, clock):
    before = dict(servos.position)
    arm.power_on()
    clock.sleep(1)
    assert arm.read() == {j: round(before[i]) for j, i in IDS.items()}
    assert arm.home_is_safe
    assert [servos.peek("Torque_Enable", i) for i in range(1, 7)] == [1] * 6
    assert [servos.peek("Torque_Limit", i) for i in range(1, 7)] == [700] * 5 + [500]


def test_never_raises_a_torque_limit(arm, servos):
    servos.poke("Torque_Limit", 2, 300)
    arm.power_on()
    assert servos.peek("Torque_Limit", 2) == 300
    arm.full_torque()
    assert [servos.peek("Torque_Limit", i) for i in range(1, 7)] == [1000, 300, 1000, 1000, 1000, 500]


def test_five_volt_motors_keep_their_full_torque(arm, servos):
    """The usual kit: 7.4 V motors on a 5 V supply. At 70% they could hardly hold the arm up."""
    for i in range(1, 7):
        servos.poke("Present_Voltage", i, 51)
    arm.power_on()
    assert [servos.peek("Torque_Limit", i) for i in range(1, 7)] == [1000] * 5 + [500]


def test_goes_to_ready_and_back(arm, servos):
    start = arm.read()
    c = controller(arm)
    arm.power_on()
    go(arm, c, c.ready)
    assert all(abs(arm.read()[j] - c.ready[j]) <= 2 for j in JOINTS)
    go(arm, c, arm.home)
    assert all(abs(arm.read()[j] - start[j]) <= 60 for j in JOINTS)
    arm.release()
    assert not any(servos.peek("Torque_Enable", i) for i in range(1, 7))


def test_moves_are_slow(arm, servos, clock):
    arm.power_on()
    c = controller(arm)
    seen, sleep = [], clock.sleep

    def watch(seconds):
        sleep(seconds)
        seen.append((clock.now, servos.peek("Goal_Position", 3)))

    clock.sleep = watch
    arm.move(c.ready)
    speeds = [abs(b[1] - a[1]) / (b[0] - a[0]) for a, b in zip(seen, seen[1:]) if b[0] > a[0]]
    assert max(speeds) < 750  # raw per second: 66 deg/s at the fastest moment, 35 on average


def test_stops_pushing_when_blocked(arm, servos):
    arm.power_on()
    c = controller(arm)
    servos.jammed = {3}
    with pytest.raises(Blocked, match="elbow_flex"):
        arm.move(c.ready)
    assert abs(servos.peek("Goal_Position", 3) - servos.position[3]) < 2


def test_goals_stay_off_the_end_stops(arm):
    c = arm.calibration
    wild = c.inside({j: 9999 for j in JOINTS})
    assert all(wild[j] == c.joints[j].high - 60 for j in FULL_TRAVEL)
    assert wild["wrist_roll"] == 4095


@pytest.mark.parametrize("change,words", [
    (lambda s: s.memory.clear(), "power supply"),
    (lambda s: [s.memory.pop(i) for i in (4, 5, 6)], "wrist_flex, wrist_roll, gripper"),
    (lambda s: s.poke("Operating_Mode", 2, 1), "position mode"),
    (lambda s: s.push(3, 5000), "outside one turn"),
])
def test_says_what_is_wrong(servos, change, words):
    change(servos)
    with pytest.raises(ArmError, match=words):
        Arm(Bus(servos)).check()


def test_uncalibrated_arm_is_refused(clock):
    with pytest.raises(ArmError, match="isn't calibrated"):
        Arm(Bus(FakeServos(limits=FACTORY, clock=clock.perf_counter))).check()


def test_short_calibration_is_reported(clock):
    limits = {1: (740, 3355), 2: (1200, 2800), 3: (958, 3136), 4: (894, 3200), 5: (0, 4095), 6: (1250, 2707)}
    arm = Arm(Bus(FakeServos(limits=limits, start=dict.fromkeys(range(1, 7), 2000), clock=clock.perf_counter)))
    arm.check()
    assert [p.split(":")[0] for p in arm.calibration.problems()] == ["shoulder_lift"]


def test_one_replaced_motor_is_refused(clock, tmp_path):
    """Its factory limits would put its middle anywhere: one such elbow was sent 44 degrees off."""
    limits = {1: (740, 3355), 2: (856, 3238), 3: (0, 4095), 4: (894, 3200), 5: (0, 4095), 6: (1250, 2707)}
    arm = Arm(Bus(FakeServos(limits=limits, clock=clock.perf_counter)))
    with pytest.raises(ArmError, match="elbow_flex isn't calibrated"):
        arm.check()


def test_a_hopeless_calibration_is_refused(clock):
    limits = {1: (740, 3355), 2: (1800, 2400), 3: (958, 3136), 4: (894, 3200), 5: (0, 4095), 6: (1250, 1700)}
    arm = Arm(Bus(FakeServos(limits=limits, start=dict.fromkeys(range(1, 7), 2000), clock=clock.perf_counter)))
    with pytest.raises(ArmError, match="shoulder_lift: calibrated over only") as e:
        arm.check()
    assert "gripper" not in str(e.value)


def test_measure_makes_an_uncalibrated_arm_usable(clock, tmp_path):
    servos = FakeServos(limits=FACTORY, start=dict.fromkeys(range(1, 7), 2048), clock=clock.perf_counter)
    arm = Arm(Bus(servos))
    ends = {1: (760, 3340), 2: (900, 3200), 3: (980, 3100), 4: (900, 3190), 6: (1500, 2900)}
    visits = [(i, p) for i, (lo, hi) in ends.items() for p in (2048, lo, 2048, hi, 2048)]

    def done():
        if not visits:
            return True
        servos.push(*visits.pop(0))
        return False

    low, high, jumped = tools.watch_ranges(arm, done, sleep=clock.sleep)
    assert not jumped and (low["elbow_flex"], high["elbow_flex"]) == (980, 3100)
    file = tmp_path / "calibration.json"
    joints = {j: {"range_min": low[j], "range_max": high[j]} for j in FULL_TRAVEL}
    joints["wrist_roll"] = {"range_min": 0, "range_max": 4095, "middle": 2048}
    file.write_text(json.dumps({"joints": joints, "homing_offsets": arm.read("Homing_Offset")}))
    arm.check(file)
    assert arm.calibration.joints["shoulder_lift"].middle == 2050


def test_measure_notices_a_sensor_that_wraps(clock):
    servos = FakeServos(limits=FACTORY, start=dict.fromkeys(range(1, 7), 2048), clock=clock.perf_counter)
    visits = [100, 5, 4080, 3900]
    _, _, jumped = tools.watch_ranges(Arm(Bus(servos)), lambda: not visits or servos.push(2, visits.pop(0)),
                                      sleep=clock.sleep)
    assert jumped == {"shoulder_lift"}


def test_lerobot_calibration_file_can_be_read(tmp_path):
    file = tmp_path / "my_follower.json"
    file.write_text(json.dumps({j: {"id": i, "drive_mode": 0, "homing_offset": 5, "range_min": 900, "range_max": 3000}
                                for j, i in IDS.items()}))
    assert Calibration.from_file(file).joints["gripper"].middle == 1950


def test_release_tries_every_motor(arm, servos):
    arm.power_on()
    del servos.memory[2]
    with pytest.raises(ArmError):
        arm.release()
    assert not any(servos.peek("Torque_Enable", i) for i in (1, 3, 4, 5, 6))


def test_cable_out(arm, servos):
    arm.power_on()
    servos.unplugged = True
    with pytest.raises(OSError):
        arm.follow(arm.home, arm.home)
    assert issubclass(BusError, OSError)


def test_a_blocked_joint_does_not_shoot_off(arm, servos, clock):
    """The goal walks on for as long as you move; what the motor is told stays close to where the joint is."""
    arm.power_on()
    servos.jammed = {3}
    goal = arm.read()
    stuck_at = goal["elbow_flex"]
    for _ in range(100):
        goal["elbow_flex"] -= 20
        arm.follow(goal, arm.read())
        clock.sleep(0.03)
    assert servos.peek("Goal_Position", 3) == stuck_at - 300


def test_the_gripper_keeps_its_weak_grip_until_it_is_off(clock):
    servos = FakeServos(clock=clock.perf_counter)
    servos.poke("Torque_Limit", 6, 1000)
    arm = Arm(Bus(servos))
    arm.check()
    arm.power_on()
    arm.full_torque()
    assert [servos.peek("Torque_Limit", i) for i in range(1, 7)] == [1000] * 5 + [500]
    arm.release()
    assert servos.peek("Torque_Limit", 6) == 1000
