# Drive an SO-101 with your own arm, seen by one ordinary camera

No leader arm, no depth sensor. The Mac's built-in FaceTime camera watches you, and the follower copies you.

**Reach mode (default): the gripper goes where your hand goes.** Copying joint angles leaves gaps, because your arm and the SO-101 are built differently:

- Your shoulder swings three ways; the robot's base only turns.
- Your arm is about twice as long.
- When you pick something up, your hand comes down onto it at a different angle from the gripper.

So reach mode copies the motion that matters for picking: **where your hand is**.

1. MediaPipe's pose model gives your wrist's 3D position relative to your shoulder, and the hand model adds the offset from your wrist to the point between your thumb and index fingertips. That point is the human version of the gripper's jaw tips. Following the wrist alone missed the 10–14 cm your fingertips drop and reach forward when you tilt your hand onto an object; recordings showed the wrist itself moving under 3 cm.
2. Your offset from the centre pose (forward, sideways, up) moves the gripper tip the same way from the ready pose, scaled to the robot's size.
3. Inverse kinematics on the SO-101 model finds the joint angles: `kinematics.py`, plain numpy, using the same `so101_new_calib.urdf` that LeRobot's end-effector examples use.

The other controls:

- Tilting your hand down tilts the gripper down, relative to how you held it when calibrating.
- Twisting your forearm turns the wrist.
- Pinching closes the gripper.

**The solver** is a bounded optimisation (L-BFGS-B), so joint limits are hard limits. It puts position first, gives tilt a soft preference (30° off costs about as much as 5 mm off), and pulls slightly toward the previous frame's pose, so the motion stays smooth. An unreachable target leaves the gripper as close as it can get; it never thrashes into a strange pose. A frame takes about 4 ms.

**The ready pose** (`configs/hand_ready_pose.json`) was chosen by search:

- the gripper sits mid-workspace, 25 cm forward and 18 cm up, pointing 37° down
- the shoulder and elbow each have 29° of room either way

The earlier pose had the shoulder and wrist 1° from their limits, so the gripper couldn't go down or back from it.

The gripper stays inside a box measured from 55 recorded demos and never goes below a 4.5 cm floor (the demos touched the table at 3.2 cm). In simulation, a reach-lower-pinch-carry motion lands within 3.5 mm of target throughout.

**Arm mode (`--mode arm`).** MediaPipe's pose model estimates your shoulder, elbow and wrist in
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
uv pip install --python ~/lerobot/.venv/bin/python matplotlib scipy
```

`--no-deps` matters: MediaPipe otherwise pulls in a second OpenCV build that overwrites LeRobot's.
Set the follower port and camera index in `config.sh`. The models (hand 8 MB, pose 6 MB) download on first run.

## Run

```bash
source config.sh
$PY hand_teleop.py --no-arm          # tracking only, robot untouched
$PY hand_teleop.py                   # reach mode (follower on 12 V)
$PY hand_teleop.py --mode arm        # copy joint angles instead
$PY hand_teleop.py --side left       # use your left arm
$PY hand_teleop.py --mode hand       # hand-only control
$PY hand_teleop.py --record          # also save video + a per-frame log (see below)
```

Sit far enough back that your shoulder, elbow and hand are all in the picture. The robot first moves slowly to the ready pose (`configs/hand_ready_pose.json`) and holds. Then, with the window clicked:

| Key | Does |
|---|---|
| **c** | Centre: hold a comfortable pose and press c. That pose now means "ready pose". |
| **r** | Range (once, after c): for 10 s, move as far as is comfortable every way. Sets **one** scale for all directions (robot workspace size / your sweep size, geometric mean over the three axes, kept within 0.3–1.2×), so the gripper's path has the same shape as your hand's. A short sweep in one direction can't make that direction twitchy, and axes swept less than 8 cm are ignored. Twist stays 1:1. Saved in `configs/range_<mode>.json`. |
| **1–6** | Reverse a direction if it's wrong. Reach mode: 1 left/right, 2 up/down, 3 forward/back, 4 tilt-following on/off, 5 wrist roll, 6 gripper. Arm and hand modes: 1 base, 2 shoulder, 3 elbow, 4 wrist flex, 5 wrist roll, 6 gripper. Takes effect at once (the robot eases over) and is saved in `mapping.json`. |
| **+ / -** | Reach mode: make the robot move more / less per cm of your hand (×1.15 per press). Saved. |
| **m** | Mirror on/off. On, the robot moves like your reflection (it faces you); off, like your own arm (it faces the way you do). Flips base turn and wrist roll. Saved. |
| **space** | Start/pause following (starts paused). Paused, the robot holds still. |
| **q**, **Esc**, Ctrl+C | Quit: the robot parks at rest and the motors are released. |

To choose your own ready pose: `$PY hand_teleop.py --save-ready`, pose the robot by hand (motors off), press Enter.

## Recording a session

`--record` writes `recordings/<date-time>/` (not committed):

- `session.mp4`: your view with the tracking drawn on, side by side with the overhead camera (`ROBOT_CAM`, default index 0, turned -90°)
- `log.jsonl`: one line per frame with the raw MediaPipe landmarks, the measurements, the gripper target, the goal sent and the robot's actual joint positions

`$PY replay.py` replays the newest recording through the current code and mapping, with no robot or camera. It prints how far the goals trailed your hand, how often the wrist roll jumped, and the lowest gripper target.

## What one camera gets wrong, and how it's handled

- **Depth flips.** The 3D hand model sometimes reports the hand pointing back at you, or flips between palm-up and palm-down while the hand points at the camera. In those frames, tilt, twist and the fingertip offset keep their last good value.
- **Twist glitches.** A twist reading more than 40° from the last one counts only if it lasts 4 frames. One recorded session had 39 one-frame jumps of the wrist target; there are 2 now.

## Tuning

`mapping.json` says which measurement drives which joint, with what gain and how far from the ready
pose it may go. In whole-arm mode, a gain of 11.4 raw units per degree means one robot degree per
degree of yours. If a joint moves the wrong way, flip the sign of its gain.

## Safety

- Every goal stays inside the calibrated end stops and within `limit` of the ready pose.
- Goals move at most about 50° per second (`MAX_SPEED`).
- While following, torque is capped at 70%.
- If the camera loses you for 0.3 s, the robot holds still. If only your hand is lost, the wrist and gripper hold while the arm keeps following.
- Measurements go through a One-Euro filter: jitter is smoothed, but fast moves keep up.

`arm.py` (slow, eased moves to a saved pose, with an arrival check) is copied from the
author's SO-101 data-scaling project.
