"""Recording a session: a video, and a log to replay it from.

    so101-teleop --record

makes so101-recordings/<date-time>/ in the folder you are in:
    session.mp4   the window as you saw it, plus the robot's camera if you gave one (--robot-camera N)
    log.jsonl     one line per camera picture: time, the raw tracking points, the measurements, the
                  gripper's target, the goal sent, and where the motors really were
    meta.json     the settings and calibration it ran with

The log holds the raw tracking points, so a session can be run again through changed settings or code
(so101-teleop replay) without the robot or the camera.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .camera import Camera
from .terminal import tell
from .tracking import Seen

FPS = 20


def _points(points, digits: int = 5) -> list:
    return [[round(float(v), digits) for v in p] for p in points]


def _plain(o):
    if isinstance(o, np.ndarray):
        return [round(float(v), 5) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))


class Recorder:
    def __init__(self, folder: Path, meta: dict, robot_camera: int | None = None, rotate: int = 0):
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        for n in range(1, 100):  # two runs in the same second don't share a folder
            try:
                self.folder = folder / (stamp if n == 1 else f"{stamp}-{n}")
                self.folder.mkdir(parents=True)
                break
            except FileExistsError:
                continue
        else:
            raise FileExistsError(f"Too many recordings named {stamp} in {folder}")
        (self.folder / "meta.json").write_text(json.dumps(meta, indent=2, default=_plain) + "\n")
        self.log = (self.folder / "log.jsonl").open("w")
        self.camera = Camera(robot_camera, 640, 480) if robot_camera is not None else None
        self.rotate = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(rotate % 360)
        self.robot_view = None
        self.video, self.start, self.written, self.lines = None, None, 0, 0

    def add(self, canvas: np.ndarray, entry: dict, seen: Seen | None) -> None:
        if seen is not None:
            if seen.pose_image is not None:
                entry["pose_img"], entry["pose_world"] = _points(seen.pose_image), _points(seen.pose_world)
            if seen.hands_image:
                entry["hands_img"] = [_points(h) for h in seen.hands_image]
                entry["hands_world"] = [_points(h) for h in seen.hands_world]
        self.log.write(json.dumps(entry, default=_plain) + "\n")
        self.lines += 1
        self._film(canvas, entry["t"])

    def _film(self, canvas: np.ndarray, t: float) -> None:
        picture = canvas
        if self.camera is not None:
            frame = self.camera.newest(timeout=0)
            if frame is not None:
                frame = frame if self.rotate is None else cv2.rotate(frame, self.rotate)
                self.robot_view = cv2.resize(frame, (round(frame.shape[1] * canvas.shape[0] / frame.shape[0]), canvas.shape[0]))
            if self.robot_view is None:
                return
            picture = np.hstack([canvas, self.robot_view])
        picture = picture[: picture.shape[0] // 2 * 2, : picture.shape[1] // 2 * 2]
        if self.video is None:
            self.start = t
            self.video = cv2.VideoWriter(str(self.folder / "session.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS,
                                         (picture.shape[1], picture.shape[0]))
        # Repeat or skip pictures so the video plays at real speed whatever the computer manages
        while self.written <= (t - self.start) * FPS:
            self.video.write(picture)
            self.written += 1

    def close(self) -> None:
        try:
            self.log.close()  # fails if the disk is full
        finally:
            if self.video is not None:
                self.video.release()
            if self.camera is not None:
                self.camera.close()
        tell(f"Recorded {self.lines} pictures to {self.folder}")
