"""Drive the SO-101 follower with your hand, seen by the Mac's FaceTime camera.

    source config.sh
    $PY hand_teleop.py --no-arm      # try the tracking first, arm untouched
    $PY hand_teleop.py               # drive the arm
    $PY hand_teleop.py --save-ready  # pose the arm by hand (motors off), save it as the ready pose

In the preview window:
    c       calibrate: hold your open hand, palm to the camera, where it feels comfortable, press c.
            That hand position now means "the ready pose"; moving away from it moves the arm.
    r       range (once, after c): for 10 s move your hand as far as is comfortable every way
            (left, right, up, down, near, far, tilt both ways, twist both ways, pinch shut and wide
            open). Your full reach then maps onto each joint's full allowed range. Saved to
            configs/hand_range.json, so later sessions only need c.
    space   start / pause following (starts paused). Paused, the arm holds still.
    q, Esc  quit: the arm goes back to rest and the motors are released.

What the camera measures (one ordinary colour camera, no depth sensor):
    left/right, up/down   where the palm is in the picture
    nearer/farther        how big the palm looks. MediaPipe also gives the hand's 3D shape in
                          metres, so the size is measured in 3D and tilting the hand doesn't
                          read as moving away.
    tilt, twist           which way the palm faces / how far it is turned like a dial
    pinch                 the thumb-to-index gap opens and closes the gripper

Joints, gains and directions are set in mapping.json (flip a sign if a joint moves the wrong way).
Safety: every joint stays within `limit` of the ready pose and inside its calibrated end stops,
goals move at most MAX_STEP per frame, and if the hand leaves the picture the arm holds still.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("GLOG_minloglevel", "2")  # hide MediaPipe's start-up chatter
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

MODEL = HERE / "models/hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
MAPPING = json.loads((HERE / "mapping.json").read_text())
READY_FILE = HERE / "configs/hand_ready_pose.json"
RANGE_FILE = HERE / "configs/hand_range.json"   # written by the r (range) calibration
RANGE_SECONDS = 10
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
FEATURES = ["x", "y", "depth", "pitch", "twist", "pinch"]

MAX_STEP = 14          # raw units per frame (~30 frames/s -> ~37 deg/s at most)
TORQUE = 700           # 70% torque while following: enough to hold, gentler if it hits something
LOST_AFTER = 0.3       # seconds without a hand before the arm holds
HFOV_DEG = 68.0        # FaceTime camera field of view, only used to print depth in cm
STOP_MARGIN = 60       # stay this far (raw) inside each calibrated end stop

# MediaPipe landmark numbers
WRIST, THUMB_TIP, INDEX_MCP, INDEX_TIP, MIDDLE_MCP, PINKY_MCP = 0, 4, 5, 8, 9, 17
PALM = [WRIST, INDEX_MCP, MIDDLE_MCP, 13, PINKY_MCP]
SIZE_PAIRS = [(WRIST, INDEX_MCP), (WRIST, PINKY_MCP), (INDEX_MCP, PINKY_MCP), (WRIST, MIDDLE_MCP)]
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
         (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


class OneEuro:
    """Smooths a jittery signal but lets fast moves through with little lag (Casiez et al. 2012)."""

    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.03):
        self.min_cutoff, self.beta, self.x, self.dx, self.t = min_cutoff, beta, None, 0.0, None

    @staticmethod
    def _a(cutoff: float, dt: float) -> float:
        return 1.0 / (1.0 + 1.0 / (2 * math.pi * cutoff * dt))

    def __call__(self, x: float, t: float) -> float:
        if self.x is None:
            self.x, self.t = x, t
            return x
        dt = max(1e-3, t - self.t)
        self.dx += self._a(1.0, dt) * ((x - self.x) / dt - self.dx)
        self.x += self._a(self.min_cutoff + self.beta * abs(self.dx), dt) * (x - self.x)
        self.t = t
        return self.x


def measure(img_lm, world_lm, w: int, h: int, focal: float) -> dict[str, float]:
    """Hand measurements from one frame (picture already mirrored, like a selfie)."""
    p = np.array([[l.x * w, l.y * h] for l in img_lm])          # pixels
    q = np.array([[l.x, l.y, l.z] for l in world_lm])           # metres, hand-centred
    centre = p[PALM].mean(axis=0)
    # Depth: a palm segment of true (sideways) length L metres that spans n pixels is
    # focal * L / n metres away. Summing four segments keeps it steady when the hand tilts.
    world_len = sum(np.linalg.norm(q[a, :2] - q[b, :2]) for a, b in SIZE_PAIRS)
    pix_len = sum(np.linalg.norm(p[a] - p[b]) for a, b in SIZE_PAIRS)
    dist = focal * world_len / max(pix_len, 1.0)
    up = q[MIDDLE_MCP] - q[WRIST]
    pitch = math.degrees(math.atan2(-up[2], math.hypot(up[0], up[1])))
    v = p[MIDDLE_MCP] - p[WRIST]
    twist = math.degrees(math.atan2(v[0], -v[1]))
    palm = np.linalg.norm(q[MIDDLE_MCP] - q[WRIST])
    gap = np.linalg.norm(q[THUMB_TIP] - q[INDEX_TIP]) / max(palm, 1e-4)
    pinch = min(1.0, max(0.0, (gap - 0.25) / (1.1 - 0.25)))
    return {"x": centre[0] / w, "y": -centre[1] / h, "dist": dist, "pitch": pitch, "twist": twist,
            "pinch": pinch}


def joint_bounds(ready: dict[str, int]) -> dict[str, tuple[int, int]]:
    from arm import CALIBRATION
    cal = json.loads(CALIBRATION.read_text()) if CALIBRATION.exists() else {}
    out = {}
    for j in JOINTS:
        lo, hi = (cal[j]["range_min"], cal[j]["range_max"]) if j in cal else (0, 4095)
        lo, hi = max(0, lo + STOP_MARGIN), min(4095, hi - STOP_MARGIN)
        m = MAPPING[j]
        if "limit" in m:
            lo, hi = max(lo, ready[j] - m["limit"]), min(hi, ready[j] + m["limit"])
        else:  # gripper: between its closed and open settings
            lo, hi = max(lo, min(m["closed"], m["open"])), min(hi, max(m["closed"], m["open"]))
        out[j] = (lo, hi)
    return out


def load_range() -> dict[str, tuple[float, float]] | None:
    if RANGE_FILE.exists():
        return {k: tuple(v) for k, v in json.loads(RANGE_FILE.read_text()).items()}
    return None


def fit_range(samples: list[dict[str, float]]) -> dict[str, tuple[float, float]]:
    """Your comfortable reach in each direction (5th-95th percentile, so one glitchy frame doesn't count)."""
    rng = {}
    for k in FEATURES:
        v = np.array([s[k] for s in samples])
        rng[k] = (float(np.percentile(v, 5)), float(np.percentile(v, 95)))
    RANGE_FILE.write_text(json.dumps(rng, indent=2) + "\n")
    return rng


def targets(f: dict[str, float], ready: dict[str, int], bounds, rng=None) -> dict[str, int]:
    out = {}
    for j in JOINTS:
        m = MAPPING[j]
        lo, hi = bounds[j]
        if m["from"] == "pinch":
            p = f["pinch"]
            if rng:  # your own closed..open pinch
                a, b = rng["pinch"]
                p = min(1.0, max(0.0, (p - a) / max(b - a, 0.05)))
            val = m["closed"] + (m["open"] - m["closed"]) * p
        elif rng:
            # Range-calibrated: the edge of your reach on each side = the edge of the joint's allowed
            # range on that side. The calibration spot (c) is still the ready pose.
            d, (a, b) = f[m["from"]], rng[m["from"]]
            reach = b if d > 0 else -a
            frac = min(1.0, abs(d) / reach) if reach > 1e-3 else 0.0
            up = (d > 0) == (m["gain"] > 0)
            val = ready[j] + (hi - ready[j]) * frac if up else ready[j] - (ready[j] - lo) * frac
        else:
            val = ready[j] + m["gain"] * f[m["from"]]
        lo, hi = bounds[j]
        out[j] = int(round(min(hi, max(lo, val))))
    return out


def open_camera(index: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    for _ in range(30):  # the FaceTime camera starts black while it sets its exposure
        cap.read()
    ok, frame = cap.read()
    if not ok:
        sys.exit(f"Camera {index} gave no picture. Check HAND_CAM in config.sh "
                 "and that the terminal may use the camera.")
    return cap


def save_ready() -> None:
    from arm import connect, read_pose
    bus = connect(os.environ["FOLLOWER_PORT"])
    try:
        bus.disable_torque(num_retry=3)
        input("Motors are off. Pose the arm by hand where you want 'ready' (gripper clear of the "
              "table, room to move every way), then press Enter...")
        pose = read_pose(bus)
        READY_FILE.write_text(json.dumps(pose, indent=2) + "\n")
        print(f"Saved {READY_FILE}: {pose}")
    finally:
        bus.disconnect(disable_torque=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-arm", action="store_true", help="tracking and preview only")
    ap.add_argument("--save-ready", action="store_true", help="save the arm's current pose as ready")
    ap.add_argument("--camera", type=int, default=int(os.environ.get("HAND_CAM", 2)))
    args = ap.parse_args()
    if args.save_ready:
        return save_ready()

    import matplotlib
    import matplotlib.pyplot as plt
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python import vision

    if not MODEL.exists():
        import urllib.request
        MODEL.parent.mkdir(exist_ok=True)
        print("Downloading the hand model (8 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL)
    landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL)), running_mode=vision.RunningMode.VIDEO,
        num_hands=1, min_hand_detection_confidence=0.6, min_tracking_confidence=0.6))

    ready = {j: int(v) for j, v in json.loads(READY_FILE.read_text()).items()}
    bounds = joint_bounds(ready)
    cap = open_camera(args.camera)

    bus = None
    if not args.no_arm:
        from arm import connect, park, read_pose
        bus = connect(os.environ["FOLLOWER_PORT"])
        park(bus, hold=True, pose_file=READY_FILE)
        bus.sync_write("Torque_Limit", {j: TORQUE for j in JOINTS}, normalize=False, num_retry=3)
        goal = read_pose(bus)
    else:
        goal = dict(ready)

    for k in [k for k in plt.rcParams if k.startswith("keymap.")]:
        plt.rcParams[k] = []
    fig, ax = plt.subplots(figsize=(9, 5.4))
    fig.canvas.manager.set_window_title("SO-101 hand control")
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    state = {"live": False, "calibrate": False, "quit": False, "range": False}

    def on_key(e):
        if e.key == " ":
            state["live"] = not state["live"]
        elif e.key == "r":
            state["range"] = True
        elif e.key == "c":
            state["calibrate"] = True
        elif e.key in ("q", "escape"):
            state["quit"] = True

    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("close_event", lambda e: state.update(quit=True))
    shown = None

    filters = {k: OneEuro() for k in ["x", "y", "dist", "pitch", "twist"]}
    filters["pinch"] = OneEuro(min_cutoff=2.0, beta=0.1)
    neutral = None
    rng = load_range()
    range_until, range_samples = None, []
    last_seen = 0.0
    t_start = time.perf_counter()
    last_ts = -1
    focal = None
    print("Window open. Hold your open hand up, press c to calibrate, then space to start.")
    try:
        while not state["quit"]:
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)
            small = cv2.resize(frame, (640, 360))
            h, w = small.shape[:2]
            focal = focal or (w / 2) / math.tan(math.radians(HFOV_DEG / 2))
            now = time.perf_counter() - t_start
            ts = max(last_ts + 1, int(now * 1000))
            last_ts = ts
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            res = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)

            f = None
            if res.hand_landmarks:
                raw = measure(res.hand_landmarks[0], res.hand_world_landmarks[0], w, h, focal)
                f = {k: filters[k](v, now) for k, v in raw.items()}
                last_seen = now
                pts = [(int(l.x * w), int(l.y * h)) for l in res.hand_landmarks[0]]
                for a, b in BONES:
                    cv2.line(small, pts[a], pts[b], (80, 220, 80), 2)
                for pt in pts:
                    cv2.circle(small, pt, 3, (255, 255, 255), -1)
                if state["calibrate"]:
                    neutral = dict(f)
                    state["calibrate"] = False
                    print(f"Calibrated: hand {f['dist'] * 100:.0f} cm from the camera.")
            elif state["calibrate"]:
                print("No hand in view, can't calibrate.")
                state["calibrate"] = False

            seen = now - last_seen < LOST_AFTER
            want = None
            if f is not None and neutral is not None:
                d = {"x": f["x"] - neutral["x"], "y": f["y"] - neutral["y"],
                     "depth": f["dist"] / neutral["dist"] - 1, "pitch": f["pitch"] - neutral["pitch"],
                     "twist": (f["twist"] - neutral["twist"] + 180) % 360 - 180, "pinch": f["pinch"]}
                if range_until is not None:
                    range_samples.append(d)
                want = targets(d, ready, bounds, rng)
            if want is not None and state["live"] and seen:
                goal = {j: goal[j] + int(max(-MAX_STEP, min(MAX_STEP, want[j] - goal[j]))) for j in JOINTS}
                if bus is not None:
                    try:
                        bus.sync_write("Goal_Position", goal, normalize=False)
                    except Exception:  # noqa: BLE001  a dropped packet; the next frame resends
                        pass

            if state["range"]:
                state["range"] = False
                if neutral is None:
                    print("Press c first (calibrate the centre), then r.")
                else:
                    state["live"], range_until, range_samples = False, now + RANGE_SECONDS, []
                    print("Range calibration: move your hand as far as is comfortable in every direction.")
            if range_until is not None and now >= range_until:
                range_until = None
                if len(range_samples) > 30:
                    rng = fit_range(range_samples)
                    print("Range saved to configs/hand_range.json:")
                    for k, (a, b) in rng.items():
                        print(f"  {k:6s} {a:+.2f} .. {b:+.2f}")
                else:
                    print("Too few frames with a hand in view; range not changed. Press r to retry.")

            if neutral is None:
                status, colour = "press c with your open hand up to calibrate", (0, 200, 255)
            elif range_until is not None:
                status, colour = (f"RANGE {range_until - now:4.1f}s: reach far left/right, up/down, near/far, "
                                  "tilt, twist, pinch + open", (255, 120, 0))
            elif not state["live"]:
                status, colour = ("PAUSED - space to start" + ("" if rng else ", r to fit your range")), (0, 200, 255)
            elif not seen:
                status, colour = "no hand - holding", (0, 0, 255)
            else:
                status, colour = "LIVE" + ("" if bus else " (no arm)"), (0, 220, 0)
            lines = [status]
            if f is not None:
                lines.append(f"dist {f['dist'] * 100:4.0f} cm  pitch {f['pitch']:+4.0f}  "
                             f"twist {f['twist']:+4.0f}  pinch {f['pinch']:.2f}")
            if want is not None:
                lines.append("  ".join(f"{j.split('_')[-1]} {goal[j] - ready[j]:+d}" for j in JOINTS[:5])
                             + f"  grip {goal['gripper']}")
            for i, text in enumerate(lines):
                y = 24 + 22 * i
                cv2.putText(small, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
                cv2.putText(small, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            colour if i == 0 else (255, 255, 255), 1)
            view = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            if shown is None:
                shown = ax.imshow(view)
                plt.show(block=False)
            else:
                shown.set_data(view)
            fig.canvas.draw_idle()
            fig.canvas.flush_events()
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        landmarker.close()  # else MediaPipe prints a harmless TypeError while Python exits
        plt.close("all")
        if bus is not None:
            from arm import park
            try:
                bus.sync_write("Torque_Limit", {j: 1000 for j in JOINTS}, normalize=False, num_retry=3)
                print("Returning to rest...")
                park(bus, hold=False)
            finally:
                bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
