# Your first drive

Six steps, from trying it without a robot to putting something in a bowl. Go on to the next one when the last one feels easy.

1. [Try it without the arm](#1-try-it-without-the-arm)
2. [Set up the table](#2-set-up-the-table)
3. [Check the arm](#3-check-the-arm)
4. [Make the first moves](#4-make-the-first-moves)
5. [Practise](#5-practise)
6. [Know what's normal](#6-know-whats-normal)

You need the program installed; the [README](../README.md#try-it-without-a-robot) shows how.

## 1. Try it without the arm

```bash
so101-teleop --sim
```

This gives you a drawn robot that behaves like the real one, so you can learn the controls with nothing at stake. The first start
downloads the tracking models (14 MB). On a Mac, allow the camera when it asks; you may have to quit and reopen the terminal once.

### Sit so the camera sees your whole arm

It needs your **shoulder, elbow and hand** in the picture the whole time, also when you reach. The bar at the top tells you if
something is missing.

| Good | Too close: no shoulder or elbow | Off to the side: no hand |
|---|---|---|
| ![The whole arm is in the picture and marked with blue and green lines. The bar says to hold a comfortable pose and press C](media/sit-good.png) | ![Only the head and hand are in the picture. The bar asks for shoulder, elbow and hand](media/sit-too-close.png) | ![The hand is outside the picture. The bar asks for shoulder, elbow and hand](media/sit-off-side.png) |

It follows your right arm. For your left, start it with `--side left`.

### Find your way around the window

![The program's window with the numbers 1 to 6 on its parts](media/window.png)

1. **What to do next.** Blue: your turn. Green: the robot is following you. Orange: get back into the picture. Red: it can't see
   you, and the robot holds still.
2. **You**, as in a mirror. Blue lines mark your arm, green lines your hand. If they sit on your arm, tracking is fine.
3. **The robot from the side**, where it really is.
4. **The red x** shows, while the robot follows you, where your fingertips are for it. The gripper is on its way there.
5. **The robot from above**, to see it turn left and right.
6. **The keys.** Click the window once, or it won't get them.

### Press four keys

![C: hold a comfortable pose. R: sweep your reach for ten seconds. SPACE: start following, or pause. Q: finish](media/first-drive.svg)

- **C**: hold your hand in front of you, elbow bent, with room to move every way. That pose now stands for the robot's ready pose.
- **R**: you have 10 seconds to show your comfortable reach. Go far and near, left and right, high and low, then pinch shut and
  open wide. It's remembered, so you do this once.
- **SPACE**: the robot follows you. Press it again to pause.
- **Q**: the robot goes back to where it rested and switches its motors off.

**When you press SPACE, the robot first glides to where your hand is**, even if you hold still. After a reach sweep that can be
15 cm. It does the same after a pause, if your hand has moved in between.

### Move the robot

![Moving your hand moves the gripper the same way. Pointing your hand down or up tilts it. Twisting your forearm turns it. Pinching closes it](media/moves.svg)

Try one at a time: up and down, then left and right, then forward and back. Then tilt, twist and pinch. Watch the red x lead and
the gripper follow. If something goes the wrong way, press its number: **1** left/right, **2** up/down, **3** forward/back,
**4** tilt, **5** twist, **6** gripper.

**Go on when** you can bring the gripper where you want it without thinking about which way to move.

## 2. Set up the table

![The table from above: the clamped robot base with a 50 cm circle around it, the camera in front of you, the power switch by your free hand, and you outside the circle](media/table.svg)

1. **Clamp the base to the table.** An arm that isn't clamped can tip over when it reaches out.
2. **Clear 50 cm around the base.** The gripper reaches 44 cm at most. The program knows about the table, but not about your
   monitor, your coffee or you.
3. **Put the arm's power switch by your free hand**, or its plug if it has no switch. Without power the arm drops.
4. **Put the camera in front of you, about at eye height**, with light from the front.
5. **Sit so that your moving arm stays outside the circle** too.

## 3. Check the arm

The arm must be [calibrated with LeRobot](https://huggingface.co/docs/lerobot/so101#calibrate) once. Plug in its USB cable and
power supply, then:

```bash
so101-teleop doctor
```

Nothing moves. You want to see something like this:

```
Tracking
  ok   MediaPipe and its models
  ok   camera 0: 1280x720, 30 pictures tracked per second
  ok   you are in the picture

Arm
  /dev/ttyACM0
  ok   all six motors answer, and the arm is calibrated
  ok   12.1 V
  ok   motor temperatures 32, 32, 32, 32, 32, 32 C

Everything looks fine.
```

On a 5 V supply it shows about 5 V, which is right for 7.4 V motors. If a line says `BAD`, it also says what to do, and
[troubleshooting](troubleshooting.md) has more.

Then show the program where your table is:

```bash
so101-teleop set-floor
```

You rest the tips of the closed gripper on the table by hand, in front of the base, and press Enter. From then on it stops 1.3 cm above that. If the motors are
holding, it first asks you to support the arm, because it drops when they switch off.

## 4. Make the first moves

```bash
so101-teleop
```

It asks before anything moves. When you press Enter, the arm lifts itself slowly to its ready pose, with the gripper about 25 cm in
front of the base and 18 cm up. Then the window opens, paused.

**Which way does your robot face?** If it faces you, press **M**.

![Mirror off: the robot faces the same way as you, and both move to the right. Mirror on: the robot faces you and moves to the same side as your hand, like your reflection](media/mirror.svg)

Then press **C** and **SPACE**. For the first minute, move slowly and only a few centimetres, high above the table, and look at the
robot instead of the window.

**To stop:**

| | What happens |
|---|---|
| **SPACE** | The robot holds still where it is |
| **Hand out of the picture** | The same, after 0.3 seconds, but it follows again as soon as it sees you |
| **Q** | The arm goes back to where it rested, and the motors switch off |
| **Power switch** | The motors let go at once and the arm drops. For when something is wrong |

## 5. Practise

| | Do this | Go on when |
|---|---|---|
| **Hover** | Hold the gripper above a sticky note for five seconds, then above another one | It stays above the note |
| **Pause and go on** | Press SPACE, rest your arm, bring your hand back to about where it was, press SPACE | The arm hardly moves when it starts again |
| **Go down** | Lower the gripper over the note until it stops by itself, then come up again | You go down without drifting sideways |
| **Grip** | Take something light and soft off a box, so you don't have to go down to the table: a sponge, a crumpled sheet of paper | You close on it without pushing it away |
| **Pick up** | Put it on the table, 25 to 35 cm in front of the base. Open wide, come down over it, pinch, lift | It works three times in a row |
| **Put it in a bowl** | Pick it up, go **up** first, then across, then open your fingers | You don't knock the bowl over |

**Press SPACE before you or anyone else reaches into the circle**, for instance to put the object back. Paused, the robot stays where
it is.

What helps:

- **Come from above.** Get over the object first, then go down. Point your hand down so the gripper does too.
- **Line up left and right first, then the distance.** One camera sees sideways and up/down well, and distance less well.
- **Keep pinching while you carry.** Opening your fingers drops it.
- **Objects 3 to 5 cm wide** are the easiest. For larger ones, raise
  [`reach.gripper.open`](how-it-works.md#settings).
- **Too twitchy or too slow?** Press **-** or **+**.
- **Take breaks.** Your arm tires before the robot does. Pause, shake it out, go on.

## 6. Know what's normal

| You notice | Why |
|---|---|
| The robot is about a third of a second behind you | That's the smoothing |
| It's slower than your hand | It turns its joints at 50 to 60° per second at most |
| It doesn't copy small trembling | Movements under 6 mm are ignored |
| It stops while you reach further | It's at the edge of where it can reach |
| It stops above the table | That's the floor you set. If it's too high, do `set-floor` again |
| It ends up a bit nearer or farther than you meant | Distance is what one camera sees worst. Correct it by eye |

These aren't normal: a joint that hums and doesn't move, a motor too hot to touch, a gripper that presses into the table. Press
SPACE, or switch the power off, and look at [troubleshooting](troubleshooting.md).

Next: [how it works](how-it-works.md), and every setting you can change.
