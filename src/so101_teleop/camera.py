"""The webcam, read in the background so the newest picture is always the one used."""

from __future__ import annotations

import sys
import threading
import time

import cv2
import numpy as np

BACKENDS = {"darwin": cv2.CAP_AVFOUNDATION, "win32": cv2.CAP_DSHOW}

NO_PICTURE = {
    "darwin": "Allow the camera for your terminal app in System Settings > Privacy & Security > Camera, then quit and "
              "reopen the terminal.",
    "win32": "Check Settings > Privacy & security > Camera (\"Let desktop apps access your camera\"), and close other "
             "programs that use the camera.",
}


class CameraError(Exception):
    pass


class Camera:
    def __init__(self, index: int, width: int = 1280, height: int = 720, wait: float = 6.0):
        self.index = index
        self.capture = cv2.VideoCapture(index, BACKENDS.get(sys.platform, cv2.CAP_ANY))
        if not self.capture.isOpened() and sys.platform == "win32":
            self.capture = cv2.VideoCapture(index, cv2.CAP_ANY)
        if not self.capture.isOpened():
            self.capture.release()
            raise CameraError(f"Camera {index} can't be opened.")
        if sys.platform.startswith("linux"):  # uncompressed 720p doesn't fit through USB 2 at full rate
            self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.frame, self.count, self.given = None, 0, 0
        self.fresh = threading.Condition()
        self.running = True
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()
        # cameras start black while they set their exposure
        end = time.perf_counter() + wait
        while time.perf_counter() < end:
            frame = self.newest(timeout=0.5)
            if frame is not None and frame.mean() > 4:
                return
        self.close()
        raise CameraError(f"Camera {index} gives " + ("only black pictures." if self.count else "no picture."))

    def _read(self) -> None:
        while self.running:
            ok, frame = self.capture.read()
            if not ok:
                time.sleep(0.02)
                continue
            with self.fresh:
                self.frame, self.count = frame, self.count + 1
                self.fresh.notify_all()

    def newest(self, timeout: float = 0.5) -> np.ndarray | None:
        """The newest picture not handed out before; None if none comes in time."""
        with self.fresh:
            if self.count == self.given:
                self.fresh.wait_for(lambda: self.count > self.given, timeout)
            if self.count == self.given:
                return None
            self.given = self.count
            return self.frame

    def close(self) -> None:
        self.running = False
        self.thread.join(timeout=2)
        self.capture.release()


def open_camera(index: int) -> Camera:
    try:
        return Camera(index)
    except CameraError as e:
        help_ = NO_PICTURE.get(sys.platform, "Check that it's plugged in (ls /dev/video*) and that no other program is using it.")
        raise CameraError(f"{e} {help_}\nIf the computer has several cameras, try another one: --camera 1, --camera 2, ...") from e


def next_camera(current: int, most: int = 6) -> Camera | None:
    """The next camera that gives a picture, going round. None if there is no other."""
    for step in range(1, most):
        index = (current + step) % most
        if index == current:
            break
        try:
            return Camera(index, wait=3.0)
        except CameraError:
            continue
    return None
