"""The whole program on the emulated arm: real tracking on a picture of a drawn person, a stand-in camera and window."""

import errno
import json
import os
import signal
import subprocess
import sys
import time

import cv2
import numpy as np
import pytest
from conftest import DATA, FakeTime

from so101_teleop import app, cli
from so101_teleop import arm as arm_module
from so101_teleop.arm import Arm
from so101_teleop.fake_arm import FakeServos
from so101_teleop.feetech import Bus
from so101_teleop.settings import DEFAULTS, Settings, merge


@pytest.fixture(scope="session")
def models(tmp_path_factory):
    from pathlib import Path

    from so101_teleop.tracking import MODELS, model_file

    folder = Path(os.environ.get("SO101_TELEOP_MODELS") or tmp_path_factory.mktemp("models"))
    for name in MODELS:
        model_file(name, folder)
    return folder


class StillCamera:
    """A camera that always sees the same (drawn) person."""

    index = 0

    def __init__(self):
        self.picture = cv2.imread(str(DATA / "person.jpg"))
        assert self.picture is not None
        self.closed = False

    def newest(self, timeout=0.5):
        return self.picture

    def close(self):
        self.closed = True


class Stage:
    """Runs the program with keys pressed at given pictures."""

    def __init__(self, monkeypatch, tmp_path, models, keys):
        self.clock = FakeTime()  # for the arm: its slow moves take no time
        monkeypatch.setattr(arm_module, "time", self.clock)
        self.servos, self.camera = FakeServos(clock=self.clock.perf_counter), StillCamera()
        self.pictures, self.keys = [], dict(keys)
        self.settings = Settings(tmp_path / "home")
        monkeypatch.setattr(Settings, "models", models)
        monkeypatch.setattr(Settings, "band", models.parent / "bands" / "test-arm.json")
        monkeypatch.setattr(app, "get_arm", self.arm)
        monkeypatch.setattr(app, "open_camera", lambda index: self.camera)
        monkeypatch.setattr(app.view, "Window", lambda: self)
        monkeypatch.setattr(app, "ask", lambda words: self.asked.append(words) or "")
        self.asked, self.at = [], {}

    def arm(self, *_):
        a = Arm(Bus(self.servos), "test arm")
        a.check()
        return a

    # the window
    closed = False

    def show(self, canvas):
        self.pictures.append(canvas)
        self.clock.sleep(0.05)
        n = len(self.pictures)
        if n in self.at:
            self.at[n]()
        return self.keys.get(n, "q" if n > 200 else None)

    def close(self):
        pass

    def torque(self):
        return [self.servos.peek("Torque_Enable", i) for i in range(1, 7)]


def test_a_whole_session(monkeypatch, tmp_path, models):
    s = Stage(monkeypatch, tmp_path, models, {5: "c", 8: " ", 30: "m", 45: "q"})
    start = dict(s.servos.position)
    held = []
    s.at[40] = lambda: held.append(s.torque())
    app.run(s.settings, record=tmp_path / "rec")
    assert held == [[1] * 6]
    assert s.torque() == [0] * 6                                                  # released...
    assert all(abs(s.servos.position[i] - start[i]) <= 60 for i in start)         # ...where it rested before
    assert [s.servos.peek("Torque_Limit", i) for i in range(1, 7)] == [1000] * 5 + [500]
    assert len(s.asked) == 1 and "Press Enter to move it" in s.asked[0]
    assert s.settings.get("mirror") is True and s.camera.closed

    folder = next((tmp_path / "rec").iterdir())
    log = [json.loads(line) for line in (folder / "log.jsonl").open()]
    assert len(log) == 45 and any(e["live"] for e in log)
    assert log[20]["f"]["pinch"] >= 0 and set(log[20]["present"]) == set(log[20]["goal"])
    video = cv2.VideoCapture(str(folder / "session.mp4"))
    assert abs(video.get(cv2.CAP_PROP_FRAME_COUNT) / 20 - (log[-1]["t"] - log[0]["t"])) < 0.3
    assert s.pictures[-1].shape == (632, 1300, 3)


def test_cable_comes_out(monkeypatch, tmp_path, models, capsys):
    s = Stage(monkeypatch, tmp_path, models, {3: "c", 5: " "})
    s.at[12] = lambda: setattr(s.servos, "unplugged", True)
    with pytest.raises(app.ArmError, match="stopped answering"):
        app.run(s.settings)
    assert "Lost contact" in capsys.readouterr().out


def test_a_crash_still_puts_the_arm_away(monkeypatch, tmp_path, models):
    s = Stage(monkeypatch, tmp_path, models, {3: "c", 5: " "})

    def crash():
        raise ZeroDivisionError

    s.at[10] = crash
    with pytest.raises(ZeroDivisionError):
        app.run(s.settings)
    assert s.torque() == [0] * 6


class Gone:
    """The output of a terminal that has been closed."""

    def write(self, _):
        raise OSError(errno.EIO, "Input/output error")

    flush = isatty = lambda self: self.write("")


def test_a_closed_terminal_still_puts_the_arm_away(monkeypatch, tmp_path, models):
    s = Stage(monkeypatch, tmp_path, models, {3: "c", 5: " "})

    def hang_up():
        monkeypatch.setattr("sys.stdout", Gone())
        signal.raise_signal(signal.SIGTERM)  # what SIGHUP does too, and Windows has this one

    s.at[10] = hang_up
    app.run(s.settings)
    assert s.torque() == [0] * 6 and len(s.pictures) == 10


def test_a_signal_during_the_first_lift_puts_the_arm_away(monkeypatch, tmp_path, models):
    s = Stage(monkeypatch, tmp_path, models, {})
    start, sleep, naps = dict(s.servos.position), s.clock.sleep, []

    def nap(seconds):
        sleep(seconds)
        naps.append(seconds)
        if len(naps) == 60:
            assert s.torque() == [1] * 6
            signal.raise_signal(signal.SIGTERM)

    s.clock.sleep = nap
    with pytest.raises(KeyboardInterrupt):
        app.run(s.settings)
    assert s.torque() == [0] * 6 and not s.pictures
    assert all(abs(s.servos.position[i] - start[i]) <= 60 for i in start)


def test_trouble_while_closing_comes_after_the_arm(monkeypatch, tmp_path, models):
    """A second Ctrl+C, or a full disk, while things are being closed."""
    s = Stage(monkeypatch, tmp_path, models, {3: "q"})
    at_close = []

    def close():
        at_close.append(s.torque())
        raise KeyboardInterrupt

    s.camera.close = close
    with pytest.raises(KeyboardInterrupt):
        app.run(s.settings)
    assert at_close == [[0] * 6]

    s = Stage(monkeypatch, tmp_path, models, {3: "c", 5: " "})

    def full(*_):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(app.Recorder, "add", full)
    monkeypatch.setattr(app.Recorder, "close", full)
    with pytest.raises(OSError, match="No space"):
        app.run(s.settings, record=tmp_path / "rec")
    assert s.torque() == [0] * 6 and s.camera.closed


def test_one_garbled_answer_after_a_pause_is_nothing(monkeypatch, tmp_path, models):
    s = Stage(monkeypatch, tmp_path, models, {3: "c", 5: " ", 20: "q"})
    write, bad = s.servos.write, []

    def pause():
        time.sleep(1.2)
        bad.append(1)

    def lose_one_answer(data):
        write(data)
        if bad and s.servos.answers:
            bad.clear()
            s.servos.answers = b""

    s.servos.write = lose_one_answer
    s.at[10] = pause
    app.run(s.settings)
    assert len(s.pictures) == 20 and not bad


def test_does_not_move_an_arm_that_lost_a_motor(monkeypatch, tmp_path, models, capsys):
    s = Stage(monkeypatch, tmp_path, models, {3: "c", 5: " ", 20: "q"})
    s.at[12] = lambda: s.servos.poke("Torque_Enable", 2, 0)
    goals = []
    s.at[20] = lambda: goals.append([s.servos.peek("Goal_Position", i) for i in range(1, 7)])
    app.run(s.settings)
    assert "Not moving the arm back: shoulder_lift" in capsys.readouterr().out
    assert "Support it with your hand" in s.asked[-1] and s.torque() == [0] * 6
    assert goals == [[s.servos.peek("Goal_Position", i) for i in range(1, 7)]]


def test_notices_trouble_while_following(arm, servos):
    here = arm.read()
    ahead = {**here, "elbow_flex": here["elbow_flex"] - 400, "gripper": here["gripper"] + 900}
    arm.power_on()
    w = app.Watch(arm, 0.0)
    assert w.look({**here, "gripper": here["gripper"] + 900}, here, True, 0.1) == ("", "")  # holding something
    assert w.look(ahead, here, True, 1.0) == ("", "")
    assert w.look(ahead, here, True, 1.5) == ("", "")
    assert w.look(ahead, here, True, 1.8)[0] == "pause"
    assert w.look(here, here, True, 1.9) == ("", "")

    servos.alarms = {6: 32}  # a firm grip
    arm.read()
    assert w.look(here, here, True, 2.0) == ("", "")
    servos.alarms = {2: 32, 4: 1}
    arm.read()
    action, words = w.look(here, here, True, 2.1)
    assert action == "pause" and "shoulder_lift is overloaded" in words
    servos.alarms = {}
    arm.read()

    servos.poke("Present_Temperature", 3, 61)
    assert w.look(here, here, True, 3.0) == ("", "")  # looks every 5 seconds
    assert w.look(here, here, True, 6.0) == ("say", "Warm motors, let the arm rest soon: elbow_flex 61 C")
    servos.poke("Present_Temperature", 3, 66)
    assert w.look(here, here, False, 12.0)[0] == "stop"
    servos.poke("Torque_Enable", 5, 0)
    assert w.look(here, here, False, 18.0) == ("stop", "wrist_roll switched itself off. Support the arm!")


def test_asks_before_letting_go_of_an_arm_that_was_held(monkeypatch, tmp_path, models):
    s = Stage(monkeypatch, tmp_path, models, {3: "q"})
    s.servos.poke("Torque_Enable", 2, 1)
    app.run(s.settings, yes=True)
    assert len(s.asked) == 1 and "Support it with your hand" in s.asked[0]
    assert s.torque() == [0] * 6


def test_nothing_moves_without_a_yes(monkeypatch, tmp_path, models):
    s = Stage(monkeypatch, tmp_path, models, {})
    start = dict(s.servos.position)

    def no(words):
        raise KeyboardInterrupt

    monkeypatch.setattr(app, "ask", no)
    with pytest.raises(KeyboardInterrupt):
        app.run(s.settings)
    assert s.servos.position == start and s.torque() == [0] * 6 and not s.pictures


def test_low_power_is_refused(monkeypatch, tmp_path, models):
    s = Stage(monkeypatch, tmp_path, models, {})
    s.servos.poke("Present_Voltage", 3, 38)
    with pytest.raises(app.ArmError, match="3.8 V"):
        app.run(s.settings)
    assert s.torque() == [0] * 6


def test_keys_are_remembered(tmp_path, arm, band_for):
    settings = Settings(tmp_path)
    c = app.Controller("reach", "right", settings.all, settings.get("ready"), arm.calibration, band_cache=band_for(arm.calibration))
    session = app.Session(c, settings)
    for key in "1246+":
        session.key(key)
    again = Settings(tmp_path).all["reach"]
    assert again["axes"] == {"right": -1, "up": -1, "forward": 1} and again["wrist"] == -1
    assert (again["gripper"]["closed"], again["gripper"]["open"]) == (45, 3) and again["scale_adjust"] == 1.15
    assert c.mapping["gripper"]["closed"] > c.mapping["gripper"]["open"]
    session.key(" ")
    assert not c.live  # no centre yet


def test_settings_keep_only_changes(tmp_path):
    s = Settings(tmp_path)
    s.set("reach", "floor", 0.06)
    assert json.loads(s.file.read_text()) == {"reach": {"floor": 0.06}}
    assert s.get("reach", "tilt_priority") == DEFAULTS["reach"]["tilt_priority"]
    assert merge({"a": {"b": 1, "c": 2}}, {"a": {"b": 3}}) == {"a": {"b": 3, "c": 2}}
    s.file.write_text("{oops")
    with pytest.raises(SystemExit, match="isn't valid JSON"):
        Settings(tmp_path)


def test_replay_of_a_recording(recorded, calibration, tmp_path, capsys):
    from test_control import seen_from

    from so101_teleop.replay import replay

    session = recorded["sessions"][0]
    folder = tmp_path / "20261129-000000"
    folder.mkdir()
    (folder / "meta.json").write_text(json.dumps({"mode": "reach", "side": "right", "ready": session["ready"],
                                                  "range": session["range"], "calibration": calibration.to_dict()}))
    with (folder / "log.jsonl").open("w") as f:
        for frame in session["frames"][:150]:
            seen = seen_from(frame)
            f.write(json.dumps({"t": frame["t"], "live": frame["live"], "mirror": False, "neutral": {"n": 1},
                                "goal": dict(zip(session["ready"], frame["goal"])), "pose_img": seen.pose_image,
                                "pose_world": seen.pose_world, "hands_img": seen.hands_image,
                                "hands_world": seen.hands_world}) + "\n")
    replay(Settings(tmp_path / "home"), folder)
    out = capsys.readouterr().out
    assert "as recorded" in out and "with today's settings" in out


def test_help_and_bad_arguments(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["--help"])
    assert e.value.code == 0 and "set-floor" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["doctor", "something"])


def test_picks_the_arm_that_is_wiggled(clock):
    from so101_teleop.ports import wiggled

    chains = [FakeServos(clock=clock.perf_counter) for _ in range(2)]
    arms = [Arm(Bus(c), f"arm {n}") for n, c in enumerate(chains)]
    calls = []

    def sleep(_):
        calls.append(1)
        chains[0].push(1, 2048 + 20)        # someone bumps the table
        if len(calls) == 5:
            chains[1].push(4, 1300)

    assert wiggled(arms, seconds=5, sleep=sleep) is arms[1]


def test_the_picture_can_be_drawn_for_any_pose(arm, band_for):
    from so101_teleop import view

    c = app.Controller("reach", "right", DEFAULTS, DEFAULTS["ready"], arm.calibration, band_cache=band_for(arm.calibration))
    for raw in [arm.read(), {j: 0 for j in c.ready}, {j: 4095 for j in c.ready}]:
        panel = view.draw_robot(c, raw, np.array([-0.3, 0.0, 0.1]))
        assert panel.shape == (view.H, view.SIDE, 3)


@pytest.mark.skipif(os.name != "posix", reason="needs a pseudo-terminal")
def test_questions_are_seen_in_a_real_terminal():
    """MediaPipe's messages are silenced by sending the C library's stderr nowhere, which is where Python's own input()
    writes its words when it talks to a terminal."""
    import pty

    code = "from so101_teleop import cli, terminal; cli.quiet_native_logs(); terminal.ask('SUPPORT THE ARM ')"
    ours, theirs = pty.openpty()
    child = subprocess.Popen([sys.executable, "-c", code], stdin=theirs, stdout=theirs, stderr=theirs)
    os.close(theirs)
    shown = b""
    try:
        while b"SUPPORT THE ARM" not in shown:
            shown += os.read(ours, 1000)
        os.write(ours, b"\n")
        assert child.wait(20) == 0
    finally:
        child.kill()
        os.close(ours)
