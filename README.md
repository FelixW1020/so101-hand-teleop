# Hand control: drive the SO-101 with your hand and the Mac's camera

No leader arm, no depth sensor: the built-in FaceTime camera watches one hand and the follower copies it.

| Your hand | Arm joint | How it is measured |
|---|---|---|
| left / right | shoulder_pan (base turns) | palm position in the picture |
| up / down | elbow_flex | palm position in the picture |
| nearer / farther from the camera | shoulder_lift (lean in / out) | depth from palm size (below) |
| fingers tip toward / away from the camera | wrist_flex | 3D hand shape |
| turn the hand like a dial | wrist_roll (capped at ±50°, so the gripper cable can't wind up) | angle of the palm in the picture |
| pinch thumb and index | gripper | thumb-to-index gap |

**Depth from one colour camera.** MediaPipe's hand model returns 21 landmarks twice: in pixels,
and as a 3D hand shape in metres. A palm segment of real width *L* that spans *n* pixels is
`focal × L / n` away. Using the metric 3D segment lengths (not a fixed "average palm"), and four
segments summed, keeps the estimate steady when the hand tilts. Only the change from the
calibration distance drives the arm, so the camera's exact focal length doesn't matter.

## Setup

Uses the [LeRobot](https://github.com/huggingface/lerobot) environment the arm is already set up
with (calibrated follower), plus MediaPipe:

```bash
uv pip install --python ~/lerobot/.venv/bin/python --no-deps mediapipe absl-py flatbuffers sounddevice
uv pip install --python ~/lerobot/.venv/bin/python matplotlib
```

`--no-deps` matters: MediaPipe otherwise pulls in a second OpenCV build that overwrites LeRobot's.
Set the follower port and camera index in `config.sh`. The hand model (8 MB) downloads on first run.

## Run

```bash
source config.sh
$PY hand_teleop.py --no-arm   # tracking only, arm untouched
$PY hand_teleop.py            # drive the arm (follower on 12 V)
```

The arm first moves slowly to the ready pose (`configs/hand_ready_pose.json`) and holds. Then, in the window:

- **c**: calibrate. Hold your open hand, palm to the camera, where it's comfortable, and press c. That spot now means "ready pose".
- **r**: fit your range (once, after c). For 10 s, move your hand as far as is comfortable every way: left, right, up, down, near, far, tilt both ways, twist both ways, pinch shut and wide open. Your full reach then maps onto each joint's full allowed range, so small hands, short arms and a cramped desk all get the whole workspace. Saved to `configs/hand_range.json`; later sessions only need **c**.
- **space**: start/pause following (starts paused).
- **q** or **Esc**: quit. The arm parks at rest and the motors are released.

To choose your own ready pose: `$PY hand_teleop.py --save-ready`, pose the arm by hand (motors off), press Enter.

## Tuning

`mapping.json` says which hand measurement drives which joint, with what gain (raw motor
units per unit; ~11.4 raw per degree) and how far from the ready pose it may go. If a joint moves
the wrong way, flip the sign of its gain.

## Safety

- Every goal stays inside the calibrated end stops and within `limit` of the ready pose.
- Goals move at most 14 raw units per frame (about 37°/s).
- While following, torque is capped at 70%.
- If the hand leaves the picture for 0.3 s, the arm holds still. Pausing (space) holds it too.
- Hand measurements go through a One-Euro filter: jitter is smoothed, but fast moves keep up.

`arm.py` (slow, eased moves to a saved pose, with an arrival check) is copied from the
author's SO-101 data-scaling project.
