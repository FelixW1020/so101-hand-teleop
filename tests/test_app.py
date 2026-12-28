"""The whole program on the emulated arm: real tracking on a photograph, a stand-in camera and window."""

import json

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
    import os
    from pathlib import Path

    from so101_teleop.tracking import MODELS, model_file

    folder = Path(os.environ.get("SO101_TELEOP_MODELS") or tmp_path_factory.mktemp("models"))
    for name in MODELS:
        model_file(name, folder)
    return folder


class StillCamera:
    """A camera that always sees the same person."""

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
        monkeypatch.setattr("builtins.input", lambda words="": self.asked.append(words) or "")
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


def test_asks_before_letting_go_of_an_arm_that_was_held(monkeypatch, tmp_path, models):
    s = Stage(monkeypatch, tmp_path, models, {3: "q"})
    s.servos.poke("Torque_Enable", 2, 1)
    app.run(s.settings, yes=True)
    assert len(s.asked) == 1 and "Support it with your hand" in s.asked[0]
    assert s.torque() == [0] * 6


def test_nothing_moves_without_a_yes(monkeypatch, tmp_path, models):
    s = Stage(monkeypatch, tmp_path, models, {})
    start = dict(s.servos.position)

    def no(words=""):
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", no)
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
