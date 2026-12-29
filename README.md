# Drive an SO-101 with your own arm and one webcam

The camera on your computer watches your arm, and the robot puts its gripper where your fingertips are. Pinch to close the
gripper. No leader arm, no depth camera, no gloves.

![The program's window: on the left a drawn person moves an arm, lowers the hand, pinches and lifts; on the right the robot follows](docs/media/demo.gif)

*The program's own window, replaying the tracked arm and hand of a recorded cube pick at real speed. The person is drawn.*

**New to this? [Your first drive](docs/first-drive.md)** takes you from a drawn robot to picking something up, one step at a time.

You need:

- an **SO-101 follower arm** with its USB cable and power supply, [calibrated with LeRobot](https://huggingface.co/docs/lerobot/so101#calibrate)
- a computer with a **webcam**: Windows, Linux, or a Mac with Apple silicon (a built-in camera is fine)

No arm? `--sim` gives you a drawn one, and only needs the camera.

## Start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), which takes care of Python, then:

```bash
uv tool install https://github.com/FelixW1020/so101-hand-teleop/archive/refs/heads/main.zip

so101-teleop --sim     # try it with a drawn robot first
so101-teleop doctor    # checks the camera, the arm and its calibration; moves nothing
so101-teleop           # drive the arm
```

(With pip: `pip install` the same address into a Python 3.10+ environment of its own. LeRobot's environment has a
different OpenCV that can't open windows.)

The arm is found by itself and remembered. If a leader arm is plugged in too, you're asked to move the one you want to drive.
To change arms later, name the other one's port once: `so101-teleop --port NAME`.

**Before the arm moves:** clamp it down, clear 50 cm around its base, and keep its power switch within reach. It asks first, then
lifts itself slowly to its ready pose. [How to set up the table](docs/first-drive.md#2-set-up-the-table)

## Driving

Sit back far enough that your shoulder, elbow and hand are all in the picture. Click the window once, then follow the bar at
the top:

![C: hold a comfortable pose. R: sweep your reach for ten seconds. SPACE: start following, or pause. Q: finish](docs/media/first-drive.svg)

1. **C** while you hold a comfortable pose, hand in front of you. That pose now means "the robot's ready pose".
2. **R**, then for 10 seconds move as far as is comfortable: far, near, left, right, high, low. Pinch shut and open wide. Your
   reach is now fitted to the robot's. It's remembered, so you do this once.
3. **SPACE** to start following you, and to pause. When it starts, the robot first glides to where your hand is.
4. **Q** to finish. The arm goes back to where it rested and switches its motors off.

How you move it:

![Moving your hand moves the gripper the same way. Pointing your hand down or up tilts it. Twisting your forearm turns it. Pinching closes it](docs/media/moves.svg)

| Key | What it does |
|---|---|
| **1** to **6** | Reverse something that goes the wrong way: 1 left/right, 2 up/down, 3 forward/back, 4 tilt, 5 wrist twist, 6 gripper |
| **M** | Mirror. On: the robot moves like your reflection, for a robot that faces you. Off: like your own arm, for one that faces the way you do |
| **+** **-** | The robot moves more or less for the same movement of yours |
| **V** | Use the next camera |

Everything you change is remembered in `~/.so101-teleop/settings.json`.

To follow your left arm, start it with `--side left`.

## Fitting it to your table

```bash
so101-teleop set-floor    # touch the table with the gripper; it then never goes lower than just above it
so101-teleop set-ready    # pose the arm by hand; it waits for you there from now on
```

Do `set-floor` if your arm stands on a riser, or can't get low enough to pick things up.

## Safety

- Nothing moves until you say so, and it starts paused.
- No joint turns faster than 60° per second (most 50°), and they stay 5° clear of their end stops. The gripper stays above the
  table.
- If the camera loses you for 0.3 s, the robot holds still.
- If a joint is blocked or overloaded, the robot stops following and tells you. If a motor reaches 65 °C, the arm puts itself
  away.
- On 12 V motors the torque is limited to 70%, so it's gentler if it hits something. The gripper is limited to 50% on all arms.
- Your calibration can't be damaged: the program refuses to write to the motors' permanent memory.
- Closing the window, Ctrl+C or a crash all put the arm away first. If the program is killed outright, the motors keep holding
  (closing the terminal does that on Windows); `so101-teleop release` lets go.

It only knows about the table, not about you, your monitor or your coffee. Stay out of its reach, and use the power switch if
anything looks wrong.

## Recording

`so101-teleop --record` saves a video of the window and a log of what was tracked in every picture. The video shows you; it stays
on your computer. `--robot-camera 1` films the robot with
a second camera alongside. `so101-teleop replay` runs a recorded session through your current settings, without the robot, and
reports how steady and how late the gripper was. That's how the smoothing was tuned.

## If something doesn't work

Run `so101-teleop doctor`, then see [troubleshooting](docs/troubleshooting.md). If that doesn't help, open an
[issue](https://github.com/FelixW1020/so101-hand-teleop/issues) with what `doctor` printed.

## What has been tested

- **The control code** (tracking, mapping, smoothing, inverse kinematics) drove my own SO-101 with 12 V motors, from a MacBook,
  for more than 30 recorded sessions. It picks up a cube and carries it toward a bin.
- **This version** makes the same motor goals as that code, to within one step of a motor's 4096 per turn, on all 87,630
  replayed pictures from those sessions and in all three modes. Two things were then changed on purpose: it holds still when
  only your hand is out of view, and the two older modes can't go below the table either.
- **The motor driver is new** and replaces LeRobot's, so that you don't have to install it. Its commands are byte for byte the
  ones LeRobot sends, and it reads my arm correctly. It has moved an emulated arm but **not yet a real one**, which is why this
  is version 0.9.
- **Windows and Linux** are tested automatically with the emulated arm, not yet with a real one. The same goes for arms with
  7.4 V motors.

If you try it on one of those, I'd like to hear how it went.

## More

- [Your first drive](docs/first-drive.md): the table, the window, the first moves and exercises
- [How it works](docs/how-it-works.md): the mapping, what one camera gets wrong, and every setting
- [Notebook](NOTEBOOK.md): what was tried, in order, and what failed
- [Write-up](https://felixwang.cv/#handteleop) on my website

To work on the code:

```bash
git clone https://github.com/FelixW1020/so101-hand-teleop && cd so101-hand-teleop
uv run so101-teleop --sim
uv run pytest -n 4      # everything, on an emulated arm; no hardware needed
```

MIT licence. The robot model comes from [SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (Apache 2.0); see
[THIRD_PARTY.md](THIRD_PARTY.md).
