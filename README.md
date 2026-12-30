# Control your SO-101 with your arm

Your webcam watches your arm, and the robot puts its gripper where your fingertips go. Pinch to close the gripper.
You don't need a leader arm, a depth camera or gloves.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/explainer-dark.webp">
    <img src="docs/media/explainer-light.webp" width="440" alt="Animation: a figure moves its arm and an SO-101 follows. A webcam finds the arm and hand, the gripper goes where the fingertips go, and a pinch picks up a cube and drops it in a bowl.">
  </picture>
</p>

## Try it without a robot

All you need is a webcam. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```bash
uv tool install https://github.com/FelixW1020/so101-hand-teleop/archive/refs/heads/main.zip
so101-teleop --sim
```

Your arm now moves a virtual SO-101 on your screen. It runs on Windows, Linux and Macs with Apple silicon.

## Drive your own arm

You need an SO-101 follower arm that's [calibrated with LeRobot](https://huggingface.co/docs/lerobot/so101#calibrate). Clamp it
down, clear 50 cm around its base, and keep its power switch within reach. Then:

```bash
so101-teleop doctor    # checks the camera and the arm; nothing moves
so101-teleop           # asks first, then lifts the arm slowly to its ready pose
```

**First time? Follow [your first drive](docs/first-drive.md)**, a step-by-step guide from setting up the table to picking
something up.

> [!IMPORTANT]
> **This is version 0.9.** The tracking and control code has driven my own SO-101 for more than 30 sessions. The motor driver is
> new: it has moved an emulated arm, but not a real one yet. Start slowly, high above the table.
> [What has been tested](docs/safety.md#what-has-been-tested)

## Controls

Sit so the camera sees your shoulder, elbow and hand. Click the window once, then:

![C: hold a comfortable pose. R: sweep your reach for ten seconds. SPACE: start following, or pause. Q: finish](docs/media/first-drive.svg)

![Moving your hand moves the gripper the same way. Pointing your hand down or up tilts it. Twisting your forearm turns it. Pinching closes it](docs/media/moves.svg)

| Key | What it does |
|---|---|
| **M** | Mirrors your movements, for a robot that faces you |
| **1** to **6** | Reverses one direction: 1 left/right, 2 up/down, 3 forward/back, 4 tilt, 5 twist, 6 gripper |
| **+** and **-** | Makes the robot move more or less for the same movement of yours |
| **V** | Switches to the next camera |

Your settings and your reach are remembered.

## Staying safe

- **SPACE** pauses the robot, and **Q** puts it away. The power switch stops it at once, but the arm drops.
- The robot holds still if the camera loses you, and stops following if a joint is blocked.
- It only knows about the table, not about you or your things. Stay out of its reach while it's following you.

[All the limits and what happens when something goes wrong](docs/safety.md)

## More commands

| Command | What it does |
|---|---|
| `so101-teleop set-floor` | Learns where your table is, so the gripper stops just above it |
| `so101-teleop set-ready` | Learns a new ready pose: you pose the arm by hand |
| `so101-teleop --side left` | Follows your left arm |
| `so101-teleop --port NAME` | Drives another arm, and remembers it |
| `so101-teleop --record` | Saves a video of the window and a log of the tracking, on your computer only. Add `--robot-camera 1` to film the robot too |
| `so101-teleop replay` | Runs a recording through your current settings, without the robot |
| `so101-teleop release` | Switches the motors off after a crash. Hold the arm first, because it drops |

## Learn more

- [Troubleshooting](docs/troubleshooting.md). Still stuck? Open an [issue](https://github.com/FelixW1020/so101-hand-teleop/issues)
  with what `so101-teleop doctor` printed.
- [How it works](docs/how-it-works.md): the tracking, the inverse kinematics and every setting
- [Notebook](NOTEBOOK.md): what I tried, in order, and what failed
- [Write-up](https://felixwang.cv/#handteleop) on my website

To work on the code:

```bash
git clone https://github.com/FelixW1020/so101-hand-teleop && cd so101-hand-teleop
uv run so101-teleop --sim
uv run pytest -n 4      # needs no hardware
```

MIT licence. The robot model comes from [SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (Apache 2.0); see
[THIRD_PARTY.md](THIRD_PARTY.md).
