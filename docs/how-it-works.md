# How it works

```mermaid
flowchart LR
    A["Webcam"] --> B["MediaPipe<br/>finds arm and hand"]
    B --> C["Measurements<br/>tracking.py"]
    C --> D["Your reach fitted<br/>to the robot's<br/>control.py"]
    D --> E["Inverse kinematics<br/>kinematics.py"]
    E --> F["Eased, speed-limited<br/>goals<br/>control.py"]
    F --> G["Motors<br/>arm.py, feetech.py"]
```

## Reach mode: the gripper goes where your hand goes

This is the default. Copying joint angles leaves gaps, because your arm and the SO-101 are built differently: your shoulder swings
three ways and the robot's base only turns, your arm is about twice as long, and your hand comes down onto things at another
angle. So it copies what matters for picking something up, which is where your hand is.

![You and the robot, each from the side and from above. Out and height are measured from your shoulder and from the robot's base; your swing becomes the base's turn](media/reach.svg)

*The red dot is your fingertips on the left, and the gripper's tips on the right. The green area is to scale.*

1. **Find your fingertips.** MediaPipe's pose model gives your wrist's 3D position from your shoulder. Its hand model adds the
   offset from your wrist to the point between thumb and index fingertip, the human version of the jaw tips. Following the wrist
   alone missed the 10 to 14 cm your fingertips drop and reach forward when you tilt your hand onto an object; the wrist itself
   moved under 3 cm in recordings.
2. **Describe them the way the robot is built:** how far you've *swung* them around your shoulder, how far *out* from it they
   are, and their *height*. Swing turns the base, out moves the gripper away from it, height moves it up and down. An earlier
   version copied plain left/right and forward/back offsets. But a hand swinging across your body moves on an arc that also comes
   in toward you, so the gripper was driven back into the base, and the arm folded up and thrashed.
3. **Keep the target reachable.** It stays inside the *reach band*: where the arm gets from the ready pose without changing how
   it's bent, with every joint at least 3° from its limit. At table height that's 25 to 36 cm from the axis the base turns on.
   The band is worked out for your arm's calibration the first time and kept in `reach_band.json`.
4. **Solve for the joints** (`kinematics.py`, plain numpy on the SO-101 model). It's a bounded optimisation (L-BFGS-B), so joint
   limits are hard limits. An unreachable target leaves the gripper as close as it can get. Between two pictures a joint may move
   6° at most in the solution, so the arm can't jump to another way of reaching the same point.

**Tilt.** The gripper points the way your hand points. Held as it was when you pressed C, it points as in the ready pose, 37°
down. Tilt is read from the hand model alone. The bend between hand and forearm needs the pose model's forearm, whose depth was
about 60° wrong with the forearm upright. 10° of tilt error weighs as much as 3 cm of position error (`tilt_priority`).

**Your reach (key R).** Your lowest hand puts the gripper on the floor and your highest at the top of the band; your nearest and
farthest hand span the band, up to 80% of the way out (`reach_fill`), since a fully straight arm can't also tilt down. Out and
height are measured from your shoulder, so the sweep stays right when you press C again. Before that, a new centre once made the
program ask for points past the arm's reach 80% of the time.

## The two older modes

`--mode arm` copies your joint angles one by one: swinging your arm turns the base, raising your upper arm lifts the shoulder, and
so on. `--mode hand` needs only your hand in the picture: left/right and up/down steer, and the distance comes from how large your
palm looks. With both hands showing, `--side` picks yours by its handedness. Both know nothing of heights, so joints that would
take the gripper below the floor simply wait.

## What one camera gets wrong

| Problem | What was measured | What handles it |
|---|---|---|
| Depth is noisy | about 11 mm from picture to picture, against 3 to 4 mm sideways and up | depth gets the most smoothing (One-Euro filter); changes under 6 mm are ignored |
| Depth flips | the hand is reported pointing back at you | tilt, twist and the fingertip offset keep their last good value |
| The hand vanishes while the arm stays in view | 123 times in 33 sessions; the target jumped 11 cm, from the fingertips to the wrist | the hand counts as held still for 0.3 s, then the robot holds; the jump is now under 1 cm |
| Twist glitches | 39 one-frame jumps in one session | a jump over 40° must last 4 pictures and 0.2 s to count; 2 jumps left |
| Shaky gripper | 5.2 mm of shake in the worst session | 1.9 mm after all of the above, and goals that ease in over 0.12 s |

## The arm

**Calibration.** LeRobot writes each joint's range into the motors, so this program reads it from there. Angles are counted from
the middle of each range, which makes poses carry over from one arm to another.

**Getting to the ready pose.** All joints move at once if that doesn't take the gripper towards the table. If it would (say the arm
lies stretched out), the joints move one after another in the order that keeps it highest.

**Torque.** On 12 V motors the limit is 70% while following. Motors on a 5 V supply keep their full torque: from the masses in the
robot model, the shoulder needs up to 8.8 kg·cm just to hold the arm up at full reach and 12.8 with 100 g in the gripper, and
70% of a 7.4 V motor at 5 V is only about 9.6.

**When something is in the way.** The goal sent to a joint is never more than 26° ahead of where the joint is, so it doesn't shoot
off when it comes free. A joint that far behind for 0.7 s pauses the robot. In normal driving the joints were less than 17° behind
99.9% of the time. The motors' own overload and heat alarms pause it too, and if a motor has switched itself off, the program
asks you to support the arm instead of moving it.

**What is written to the motors:** goal positions, torque on/off and the torque limit. All three are forgotten when the power goes
off. `feetech.py` refuses to write anywhere else.

## Settings

`~/.so101-teleop/settings.json` holds only what differs from [`defaults.json`](../src/so101_teleop/defaults.json). The keys in the
window change most of it. These are worth knowing for editing by hand:

| Setting | Meaning |
|---|---|
| `ready` | the ready pose: degrees from the middle of each joint; the gripper in % open |
| `rest` | optional, in the same units: where to park at the end, instead of where the arm was at the start |
| `reach.floor` | the lowest the jaw tips go, in metres above the bottom of the base |
| `reach.gripper.open`, `.closed` | how far the gripper opens and closes, in % of its travel. Raise `open` for larger objects |
| `reach.tilt_priority` | cm of position error that weigh as much as 10° of tilt error. Higher: the tilt wins more often |
| `reach.reach_fill` | how much of the reach band your farthest hand uses |
| `reach.wrist_roll.limit` | how far the wrist may twist from the ready pose, in motor units (570 = 50°). Keeps the cable from winding up |
| `arm.*`, `hand.*` | per joint: which measurement drives it, the gain (motor units per unit; 11.4 = degree for degree) and the limit |

`SO101_TELEOP_HOME` keeps the folder somewhere else, for instance one per arm.
