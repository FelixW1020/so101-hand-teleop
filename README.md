# Drive an SO-101 with your own arm, seen by one ordinary camera

No leader arm, no depth sensor. The Mac's built-in FaceTime camera watches you, and the follower copies you.

## Showcase

**Official setup for now: commit `8d47ff0`, tag `official-2026-11-29`.** It's the setup of the run that felt most intuitive (session `20261129-023732`), and the cube pick-and-place trials below ran on it. Later experiments were dropped: bend-back tilt, tilt priority 1.5, clamping tilt to what the arm can reach. To get back to this setup: `git checkout official-2026-11-29`.

![Cartoon replay of a cube pick: your arm and hand on the left, the robot on the right](media/latest_pick_cartoon.gif)

*The cartoon above is redrawn from a session's log, not filmed:*
- *Left: your shoulder, elbow, wrist and hand landmarks, as the camera saw them.*
- *Right: the robot in side view, drawn from its measured joint positions, with a top view of the base turn.*
- *The red ✕ is where your fingertips map to. The gripper label reads HOLDING when the gripper is told to close but the cube stops it.*

![Your view and the overhead camera during the same pick](media/latest_pick_side_by_side.gif)

### Trials

All clips are re-timed to real speed. The recordings were written at the loop's ~12 fps into a 15 fps file, so the raw files play about 25% fast.

| Trial | What happens | Videos |
|---|---|---|
| **Latest pick** (`20261129-032124`, 47 s, official setup) | Following starts at 10 s. The gripper closes on the cube at 27 s and holds it until 39 s while you carry it. | [side by side](media/latest_pick_side_by_side.mp4) · [you](media/latest_pick_you.mp4) · [overhead](media/latest_pick_overhead.mp4) · [cartoon](media/latest_pick_cartoon.mp4) |
| **Phone video of another successful trial** (31 s, official setup) | Filmed from the side: the robot copying you, with the tracking window on the laptop. Audio removed. | [phone](media/phone_trial.mp4) |
| **Smooth run** (`20261129-023732`, 120 s) | The session that felt intuitive. The official setup is this session's code and range. | [side by side](media/smooth_run_side_by_side.mp4) · [you](media/smooth_run_you.mp4) · [overhead](media/smooth_run_overhead.mp4) · [cartoon](media/smooth_run_cartoon.mp4) |
| **First cube pick** (`20261129-022902`, 175 s, the setup before) | The first time the gripper picked the cube up. It closes on the cube at about 132 s, lifts it by 136 s and carries it toward the bin from 141 s. Its range was fitted from this session. | [side by side](media/cube_pick_side_by_side.mp4) · [you](media/cube_pick_you.mp4) · [overhead](media/cube_pick_overhead.mp4) · [cartoon](media/cube_pick_cartoon.mp4) |

<p>
<img src="media/cube_pick_side_by_side.gif" width="49%" alt="First cube pick: your view and the overhead camera">
<img src="media/phone_trial.gif" width="24%" alt="Phone video of a trial">
</p>

There's no wrist-camera footage: the wrist camera isn't part of `--record`. `$PY tools/make_media.py` rebuilds everything in `media/` from `recordings/`, which aren't committed. Add a session to `SESSIONS` in the script to include it.

**Reach mode (default): the gripper goes where your hand goes.** Copying joint angles leaves gaps, because your arm and the SO-101 are built differently:

- Your shoulder swings three ways; the robot's base only turns.
- Your arm is about twice as long.
- When you pick something up, your hand comes down onto it at a different angle from the gripper.

So reach mode copies the motion that matters for picking: **where your hand is**.

1. MediaPipe's pose model gives your wrist's 3D position relative to your shoulder, and the hand model adds the offset from your wrist to the point between your thumb and index fingertips. That point is the human version of the gripper's jaw tips. Following the wrist alone missed the 10–14 cm your fingertips drop and reach forward when you tilt your hand onto an object; recordings showed the wrist itself moving under 3 cm.
2. Those fingertips are described the way the robot is built around its base: how far you've **swung** them around your shoulder, how far **out** from your shoulder they are, and their **height**. Relative to the centre pose, your swing turns the base, distance out moves the gripper out from the base, and height moves it up and down. An earlier version copied straight left/right/forward offsets. Your hand swinging across your body moves on an arc that also comes in toward you, so that version drove the gripper back into the base, and the arm folded up and thrashed.
3. The target stays inside the **reach band**: the region the arm reaches from the ready pose without changing how it's bent and with every joint at least 3° from its limit. At table height that's 25–36 cm from the base, which covers the 23–33 cm the demos used. It's measured automatically (`kinematics.reach_band`, cached in `configs/reach_band.json`). Closer in, the arm would have to fold against its limits or flip over.
4. Inverse kinematics on the SO-101 model finds the joint angles: `kinematics.py`, plain numpy, using the same `so101_new_calib.urdf` that LeRobot's end-effector examples use.

The other controls:

- **The gripper points the way your hand points.** With your hand pointing as it did when you pressed **c**, the gripper points as it does in the ready pose (37° down). Point your hand 50° further down, by bending your wrist or lowering your forearm, and the gripper points straight down. Only the hand model is used for this. An earlier version measured the wrist bend (hand against forearm), but the pose model got the depth of an upright forearm wrong by about 60°: it read a straight wrist as bent back, so the gripper pointed up. On this arm, the robot's own wrist is already bent about 90° down at ready, as it is in every demo pick, so the shoulder and elbow tip the forearm to make the tilt. Tilt has priority: 10° of tilt error counts as much as 4 cm of position error (`tilt_priority`). Earlier, tilt was only a soft preference, and reaching out stretched the arm level whatever your wrist did.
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
| **r** | Range (once): for 10 s, move as far as is comfortable every way: swing left and right, reach out and pull in, up and down, pinch shut and open wide. Your lowest hand then puts the gripper on the floor and your highest at the top of its reach; your nearest and farthest span the reach band (farthest = `reach_fill`, 80%, of the way out, since the arm fully straight can't also tilt down). Out and height are measured from your shoulder, so the sweep stays valid when you press c again. Before, they were measured from c, and after a new c one session asked for the gripper past the arm's reach 80% of the time; the elbow sat straight and the gripper rarely got near the table. Swing sets the base turn per degree (the demos' 73° of base turn ÷ your swing, 1–2.5×). Twist stays 1:1. Saved in `configs/range_<mode>.json`. Without a sweep, the older from-c mapping with one scale is used. |
| **1–6** | Reverse a direction if it's wrong. Reach mode: 1 left/right, 2 up/down, 3 forward/back, 4 tilt, 5 wrist roll, 6 gripper. Arm and hand modes: 1 base, 2 shoulder, 3 elbow, 4 wrist flex, 5 wrist roll, 6 gripper. Takes effect at once (the robot eases over) and is saved in `mapping.json`. |
| **+ / -** | Reach mode: make the robot move more / less per cm of your hand (×1.15 per press). Saved. |
| **m** | Mirror on/off. On, the robot moves like your reflection (it faces you); off, like your own arm (it faces the way you do). Flips base turn and wrist roll. Saved. |
| **space** | Start/pause following (starts paused). Paused, the robot holds still. |
| **q**, **Esc**, Ctrl+C | Quit: the robot parks at rest and the motors are released. |

To choose your own ready pose: `$PY hand_teleop.py --save-ready`, pose the robot by hand (motors off), press Enter.

## Recording a session

`--record` writes `recordings/<date-time>/` (not committed):

- `session.mp4`: your view with the tracking drawn on, side by side with the overhead camera (`ROBOT_CAM`, default index 0, turned -90°)
- `log.jsonl`: one line per frame with the raw MediaPipe landmarks, the measurements, the gripper target, the goal sent and the robot's actual joint positions

`$PY replay.py` replays the newest recording through the current code and mapping, with no robot or camera. `--fit-range` uses the session's own movement as the range sweep, as if r had been redone. It prints how far the goals trailed your hand, how often the wrist roll jumped, and the lowest gripper target.

## What one camera gets wrong, and how it's handled

- **Depth flips.** The 3D hand model sometimes reports the hand pointing back at you, or flips between palm-up and palm-down while the hand points at the camera. In those frames, tilt, twist and the fingertip offset keep their last good value.
- **Jitter.** Depth (toward or away from the camera) wobbles about 11 mm frame to frame, against 3–4 mm for the other directions, so it gets the most smoothing (`SMOOTH`). The target ignores changes under 6 mm (a backlash filter: a still hand gives a still robot). Joint goals ease in with a 0.12 s time constant. Between frames the solver may move each joint at most 6°, so it can't jump to a different arm pose. Replaying the session that felt unstable through this code cuts gripper shake from 5.2 to 1.9 mm and joint movement by more than half.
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
