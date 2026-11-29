"""Session recording: a side-by-side video (you | the robot) and a per-frame log for replaying offline.

    $PY hand_teleop.py --record

writes recordings/<date-time>/
    session.mp4   left: the FaceTime view with the tracking drawn on; right: the overhead camera
    log.jsonl     one line per frame: time, status, raw MediaPipe landmarks (pose world + image,
                  hand world + image), the filtered measurements, the centre pose, the gripper
                  target, the goal sent and the robot's actual joint positions

The log holds the raw landmarks, so a session can be replayed through a changed mapping
(replay.py) without redoing it.
"""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
HEIGHT = 480
FPS = 15  # roughly the control loop's rate; true times are in the log


class RobotCam:
    """Reads the overhead camera in a background thread and keeps only the latest frame."""

    def __init__(self, index: int, rotation: int):
        self.cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.rot = {90: cv2.ROTATE_90_CLOCKWISE, -90: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180}.get(rotation)
        self.frame = None
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while self.running:
            ok, f = self.cap.read()
            if ok:
                self.frame = cv2.rotate(f, self.rot) if self.rot is not None else f
            else:
                time.sleep(0.01)

    def close(self) -> None:
        self.running = False
        self.thread.join(timeout=1)
        self.cap.release()


def _fit(img: np.ndarray) -> np.ndarray:
    return cv2.resize(img, (round(img.shape[1] * HEIGHT / img.shape[0]), HEIGHT))


def _lm(landmarks, vis: bool = False) -> list:
    return [[round(l.x, 5), round(l.y, 5), round(l.z, 5)] + ([round(l.visibility, 3)] if vis else [])
            for l in landmarks]


class Recorder:
    def __init__(self, robot_cam: int | None, rotation: int, meta: dict):
        self.dir = HERE / "recordings" / datetime.now().strftime("%Y%m%d-%H%M%S")
        self.dir.mkdir(parents=True)
        (self.dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        self.log = (self.dir / "log.jsonl").open("w")
        self.cam = RobotCam(robot_cam, rotation) if robot_cam is not None else None
        self.video = None
        self.frames = 0

    def write(self, view: np.ndarray, entry: dict, pose=None, hands=None, hand_i=None) -> None:
        if pose is not None and pose.pose_landmarks:
            entry["pose_img"] = _lm(pose.pose_landmarks[0], vis=True)
            entry["pose_world"] = _lm(pose.pose_world_landmarks[0])
        if hands is not None and hands.hand_landmarks:
            entry["hands_img"] = [_lm(h) for h in hands.hand_landmarks]
            entry["hands_world"] = [_lm(h) for h in hands.hand_world_landmarks]
            entry["hand_i"] = hand_i
        self.log.write(json.dumps(entry, default=_json) + "\n")

        img = _fit(view)
        if self.cam is not None:
            robot = self.cam.frame
            robot = _fit(robot) if robot is not None else np.zeros((HEIGHT, 360, 3), np.uint8)
            img = np.hstack([img, robot])
        img = img[:, : img.shape[1] // 2 * 2]
        if self.video is None:
            self.video = cv2.VideoWriter(str(self.dir / "session.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                         FPS, (img.shape[1], img.shape[0]))
        self.video.write(img)
        self.frames += 1

    def close(self) -> None:
        self.log.close()
        if self.video is not None:
            self.video.release()
        if self.cam is not None:
            self.cam.close()
        print(f"Recorded {self.frames} frames to {self.dir.relative_to(HERE)}/")


def _json(o):
    if isinstance(o, np.ndarray):
        return [round(float(v), 5) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))
