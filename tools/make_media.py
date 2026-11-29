"""Make the showcase media in media/ from --record sessions.

    $PY tools/make_media.py

For each session in SESSIONS:
    <name>_side_by_side.mp4   your view (tracking drawn on) | the overhead camera
    <name>_you.mp4            your view only
    <name>_overhead.mp4       the overhead camera only
    <name>_cartoon.mp4        a cartoon redrawn from the log: your arm and hand (left) and the robot
                              (right, side view of the arm plus a top view of the base turn), in sync
and short GIF highlights for the README.

The recordings were written at the control loop's rate (~12 fps) into a 15 fps file, so they
played ~25% fast; every clip here is re-timed from the logged timestamps to real time.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import kinematics  # noqa: E402
from arm import CALIBRATION  # noqa: E402

OUT = HERE / "media"
# name, recording, highlight (start s, end s) for the GIFs
SESSIONS = [
    ("smooth_run", "20261129-023732", (40.0, 55.0)),
    ("cube_pick", "20261129-022902", (125.0, 145.0)),
    ("latest_pick", "20261129-032124", (20.0, 40.0)),
]
PHONE = Path.home() / "Downloads/IMG_2323.MOV"  # phone video of another successful trial (03:21)
YOU_W = 852  # the session video is [your view 852 px | overhead 360 px], 480 px high

HAND_LINKS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def ffmpeg(args: list[str]) -> None:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True)


def real_fps(log: list[dict]) -> float:
    return (len(log) - 1) / (log[-1]["t"] - log[0]["t"])


def cut_videos(name: str, rec: Path, fps: float, hl: tuple[float, float]) -> None:
    src = str(rec / "session.mp4")
    enc = ["-c:v", "libx264", "-crf", "26", "-preset", "slow", "-pix_fmt", "yuv420p", "-an"]
    # -r before -i re-times the input to the true capture rate
    ffmpeg(["-r", f"{fps:.3f}", "-i", src, *enc, str(OUT / f"{name}_side_by_side.mp4")])
    ffmpeg(["-r", f"{fps:.3f}", "-i", src, "-vf", f"crop={YOU_W}:480:0:0", *enc, str(OUT / f"{name}_you.mp4")])
    ffmpeg(["-r", f"{fps:.3f}", "-i", src, "-vf", f"crop=in_w-{YOU_W}:480:{YOU_W}:0", *enc,
            str(OUT / f"{name}_overhead.mp4")])
    gif(str(OUT / f"{name}_side_by_side.mp4"), hl, OUT / f"{name}_side_by_side.gif", width=640)


def gif(src: str, hl: tuple[float, float], dst: Path, width: int) -> None:
    ffmpeg(["-ss", str(hl[0]), "-t", str(hl[1] - hl[0]), "-i", src, "-vf",
            f"fps=8,scale={width}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer",
            str(dst)])


def cartoon(name: str, rec: Path, fps: float, hl: tuple[float, float]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyBboxPatch

    log = [json.loads(l) for l in (rec / "log.jsonl").open()]
    meta = json.loads((rec / "meta.json").read_text())
    side = {"right": (12, 14, 16), "left": (11, 13, 15)}[meta["side"]]
    kin = kinematics.load(CALIBRATION)
    ready = {j: int(v) for j, v in meta["ready"].items()}
    grip = meta["mapping"].get("gripper", {"closed": 1300, "open": 1900}) if "gripper" in meta["mapping"] else {"closed": 1300, "open": 1900}
    t0 = log[0]["t"]

    plt.xkcd(scale=0.6, length=120, randomness=2)
    plt.rcParams["font.family"] = ["DejaVu Sans"]
    fig = plt.figure(figsize=(10.8, 5.4), dpi=80)
    ax_h = fig.add_axes([0.02, 0.06, 0.42, 0.80])
    ax_r = fig.add_axes([0.50, 0.06, 0.48, 0.80])
    ax_top = fig.add_axes([0.83, 0.58, 0.15, 0.28])
    w, h = fig.canvas.get_width_height()
    path = OUT / f"{name}_cartoon.mp4"
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
                             "-s", f"{w}x{h}", "-r", f"{fps:.3f}", "-i", "-", "-c:v", "libx264", "-crf", "24",
                             "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
    last_q = kin.to_rad(ready)
    last_g = ready["gripper"]
    for e in log:
        for a in (ax_h, ax_r, ax_top):
            a.clear()
            a.set_xticks([])
            a.set_yticks([])
        t = e["t"] - t0
        # ---- you (mirrored, like a selfie, as in the video) ----
        ax_h.set_xlim(0, 1)
        ax_h.set_ylim(0, 1)
        ax_h.set_facecolor("#fdf6e3")
        ax_h.set_title("you", fontsize=15)
        p = e.get("pose_img")
        if p:
            P = lambda i: (1 - p[i][0], 1 - p[i][1])  # noqa: E731
            sh = [P(11), P(12)]
            head = P(0)
            ax_h.add_patch(Circle(head, 0.09, fc="#ffe0bd", ec="k", lw=2, zorder=3))
            ax_h.plot([head[0] - 0.03, head[0] + 0.03], [head[1] + 0.02] * 2, "k.", ms=6, zorder=4)
            body = FancyBboxPatch((min(s[0] for s in sh), -0.2), abs(sh[0][0] - sh[1][0]),
                                  max(s[1] for s in sh) + 0.2, boxstyle="round,pad=0.03",
                                  fc="#3b4a3f", ec="k", lw=2, zorder=1)
            ax_h.add_patch(body)
            s_, el, wr = (P(i) for i in side)
            ax_h.plot([s_[0], el[0], wr[0]], [s_[1], el[1], wr[1]], "-", color="#f2c49b", lw=14,
                      solid_capstyle="round", zorder=2)
            ax_h.plot([s_[0], el[0], wr[0]], [s_[1], el[1], wr[1]], "o", color="k", ms=5, zorder=3)
        hands = e.get("hands_img")
        if hands and e.get("hand_i") is not None:
            H = [(1 - x, 1 - y) for x, y, _ in hands[e["hand_i"]]]
            for a, b in HAND_LINKS:
                ax_h.plot([H[a][0], H[b][0]], [H[a][1], H[b][1]], "-", color="#e8a87c", lw=5,
                          solid_capstyle="round", zorder=4)
            ax_h.plot([H[4][0], H[8][0]], [H[4][1], H[8][1]], ":", color="#d33", lw=2, zorder=5)
        status = "LIVE" if e["live"] else ("RANGE SWEEP" if e.get("ranging") else "paused")
        ax_h.text(0.03, 0.94, f"{t:5.1f} s   {status}", fontsize=12, transform=ax_h.transAxes,
                  color="#2a7" if e["live"] else "#888")
        # ---- robot: side view in the plane of the arm ----
        g = e.get("present") or e.get("goal")
        if g:
            last_q = kin.to_rad(g)
            last_g = g["gripper"]
        q = last_q.copy()
        pan = q[0]
        q[0] = 0.0
        F = kin.frames(q)
        pts = [np.array([kin.pan_xy[0], 0, 0])] + [f[:3, 3] for f in F]
        xs = [-(pt[0] - kin.pan_xy[0]) * 100 for pt in pts]
        zs = [pt[2] * 100 for pt in pts]
        ax_r.set_xlim(-12, 48)
        ax_r.set_ylim(-4, 42)
        ax_r.set_aspect("equal")
        ax_r.set_facecolor("#eef4fb")
        ax_r.set_title("robot (side view)", fontsize=15)
        ax_r.fill_between([-12, 48], -4, 0, color="#c8a27a", zorder=0)
        ax_r.text(30, -3, "table", fontsize=10, color="#5a3e22")
        ax_r.add_patch(FancyBboxPatch((-5, 0), 10, 6, boxstyle="round,pad=0.5", fc="#444", ec="k", zorder=1))
        ax_r.plot(xs[1:6], zs[1:6], "-", color="#f5a623", lw=16, solid_capstyle="round", zorder=2)
        ax_r.plot(xs[1:6], zs[1:6], "o", color="#222", ms=9, zorder=3)
        # jaws, opening with the gripper
        tip = np.array([xs[-1], zs[-1]])
        wrist = np.array([xs[4], zs[4]])
        d = tip - wrist
        d = d / (np.linalg.norm(d) + 1e-9)
        n = np.array([-d[1], d[0]])
        open_ = float(np.clip((last_g - grip["closed"]) / (grip["open"] - grip["closed"]), 0, 1))
        for s in (-1, 1):
            base = wrist + d * 3 + n * s * 1.2
            end = tip + d * 1.0 + n * s * (0.4 + 2.2 * open_)
            ax_r.plot([base[0], end[0]], [base[1], end[1]], "-", color="#333", lw=5, solid_capstyle="round", zorder=4)
        goal_g = (e.get("goal") or {}).get("gripper")
        holding = goal_g is not None and goal_g < grip["closed"] + 100 and last_g > grip["closed"] + 200
        word = "HOLDING (closed on the cube)" if holding else "open" if open_ > 0.6 else "closed" if open_ < 0.25 else "half open"
        ax_r.text(-10, 39, f"gripper: {word}", fontsize=12, color="#c22" if holding else "k")
        tgt = e.get("target")
        if tgt and e["live"]:
            r_t = math.hypot(tgt[0] - kin.pan_xy[0], tgt[1] - kin.pan_xy[1]) * 100
            ax_r.plot(r_t, tgt[2] * 100, "x", color="#d33", ms=14, mew=3, zorder=5)
            ax_r.text(r_t - 2, tgt[2] * 100 + 2, "your fingertips", fontsize=9, color="#d33", ha="right")
        # ---- top view: base turn ----
        ax_top.set_xlim(-1.2, 1.2)
        ax_top.set_ylim(-0.3, 1.2)
        ax_top.set_aspect("equal")
        ax_top.set_title("top view", fontsize=9)
        ax_top.add_patch(Circle((0, 0), 0.22, fc="#444", ec="k"))
        reach = max(0.35, (xs[-1]) / 40)
        ax_top.plot([0, -math.sin(pan) * reach], [0, math.cos(pan) * reach], "-", color="#f5a623", lw=7,
                    solid_capstyle="round")
        fig.canvas.draw()
        proc.stdin.write(np.asarray(fig.canvas.buffer_rgba()).tobytes())
    proc.stdin.close()
    proc.wait()
    plt.close(fig)
    gif(str(path), hl, OUT / f"{name}_cartoon.gif", width=540)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    only = sys.argv[1:]
    for name, rec_name, hl in SESSIONS:
        if only and name not in only:
            continue
        rec = HERE / "recordings" / rec_name
        log = [json.loads(l) for l in (rec / "log.jsonl").open()]
        fps = real_fps(log)
        print(f"{name}: {rec_name}, {len(log)} frames over {log[-1]['t'] - log[0]['t']:.0f} s ({fps:.1f} fps)")
        cut_videos(name, rec, fps, hl)
        cartoon(name, rec, fps, hl)
    if PHONE.exists() and (not only or "phone_trial" in only):
        # portrait phone clip: H.264, 720 px wide, no audio (it may have speech on it)
        ffmpeg(["-i", str(PHONE), "-vf", "scale=720:-2", "-c:v", "libx264", "-crf", "27", "-preset", "slow",
                "-pix_fmt", "yuv420p", "-an", str(OUT / "phone_trial.mp4")])
        gif(str(OUT / "phone_trial.mp4"), (0.0, 12.0), OUT / "phone_trial.gif", width=300)
    for f in sorted(OUT.iterdir()):
        print(f"  {f.name:34s} {f.stat().st_size / 1e6:5.1f} MB")


if __name__ == "__main__":
    main()
