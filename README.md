# Drive an SO-101 with your own arm, seen by one ordinary camera

No leader arm, no depth sensor. The Mac's built-in FaceTime camera watches you, and the follower copies you.

**Whole-arm mode (default).** MediaPipe's pose model estimates your shoulder, elbow and wrist in
3D (metres) from the colour picture, and its hand model does the same for your hand. The SO-101 is
built like a human arm, so each robot joint copies its human twin, degree for degree:

| You | Robot joint |
|---|---|
| arm swinging left / right | shoulder_pan (base turns) |
| upper arm raising / lowering | shoulder_lift |
| elbow bending | elbow_flex |
| wrist bending up / down | wrist_flex |
| forearm twisting | wrist_roll (capped at ±50°, so the gripper cable can't wind up) |
| pinching thumb and index | gripper |

The angles come from 3D directions, not picture positions. Example: the elbow angle is the angle between the shoulder→elbow and elbow→wrist vectors. So reaching toward the camera reads as correctly as reaching sideways.

**Hand mode (`--mode hand`).** Only your hand steers:

- **Left/right and up/down:** where your palm is in the picture.
- **Nearer/farther:** depth from the palm's apparent size. A palm segment whose true length is *L* metres (from the 3D hand model) and which spans *n* pixels is `focal × L / n` away. Summing four segments keeps the estimate steady when the hand tilts.
- **Tilt, dial-twist and pinch:** read from the 3D hand model.

## Setup

Uses the [LeRobot](https://github.com/huggingface/lerobot) environment the arm is already set up
with (calibrated follower), plus MediaPipe:

```bash
uv pip install --python ~/lerobot/.venv/bin/python --no-deps mediapipe absl-py flatbuffers sounddevice
uv pip install --python ~/lerobot/.venv/bin/python matplotlib
```

`--no-deps` matters: MediaPipe otherwise pulls in a second OpenCV build that overwrites LeRobot's.
Set the follower port and camera index in `config.sh`. The models (hand 8 MB, pose 6 MB) download on first run.

## Run

```bash
source config.sh
$PY hand_teleop.py --no-arm          # tracking only, robot untouched
$PY hand_teleop.py                   # whole-arm control (follower on 12 V)
$PY hand_teleop.py --side left       # use your left arm
$PY hand_teleop.py --mode hand       # hand-only control
```

Sit far enough back that your shoulder, elbow and hand are all in the picture. The robot first moves slowly to the ready pose (`configs/hand_ready_pose.json`) and holds. Then, with the window clicked:

| Key | Does |
|---|---|
| **c** | Centre: hold a comfortable pose and press c. That pose now means "ready pose". |
| **r** | Range (once, after c): for 10 s, move as far as is comfortable every way. Your full reach then maps onto each joint's full allowed range. Saved in `configs/range_<mode>.json`. |
| **1–6** | Reverse one joint if it moves the wrong way: 1 base, 2 shoulder, 3 elbow, 4 wrist flex, 5 wrist roll, 6 gripper. Takes effect at once (the robot eases over) and is saved in `mapping.json`. |
| **m** | Mirror on/off. On, the robot moves like your reflection (it faces you); off, like your own arm (it faces the way you do). Flips base turn and wrist roll. Saved. |
| **space** | Start/pause following (starts paused). Paused, the robot holds still. |
| **q**, **Esc**, Ctrl+C | Quit: the robot parks at rest and the motors are released. |

To choose your own ready pose: `$PY hand_teleop.py --save-ready`, pose the robot by hand (motors off), press Enter.

## Tuning

`mapping.json` says which measurement drives which joint, with what gain and how far from the ready
pose it may go. In whole-arm mode, a gain of 11.4 raw units per degree means one robot degree per
degree of yours. If a joint moves the wrong way, flip the sign of its gain.

## Safety

- Every goal stays inside the calibrated end stops and within `limit` of the ready pose.
- Goals move at most 14 raw units per frame.
- While following, torque is capped at 70%.
- If the camera loses you for 0.3 s, the robot holds still. If only your hand is lost, the wrist and gripper hold while the arm keeps following.
- Measurements go through a One-Euro filter: jitter is smoothed, but fast moves keep up.

`arm.py` (slow, eased moves to a saved pose, with an arrival check) is copied from the
author's SO-101 data-scaling project.
