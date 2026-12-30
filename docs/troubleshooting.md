# Troubleshooting

`so101-teleop doctor` checks the camera, the arm, its power and its calibration without moving anything. Start there.

## The arm

**"No SO-101 found"**
Check the USB cable; some only carry power. The program looks for the USB chip on the usual servo boards (CH343). If yours has
another one, name its port once: `so101-teleop --port COM5` on Windows, `--port /dev/ttyUSB0` on Linux,
`--port /dev/cu.usbserial-10` on a Mac. Boards with the older CH340 chip aren't tried by themselves, because many Arduinos and
3D printers have it too, and they restart when their port is opened.

**It drives the wrong arm (the leader)**
Name the right one's port once with `--port`; `so101-teleop doctor` lists them. It's remembered from then on.

**"More than one servo board is plugged in"**
One of them doesn't answer, and it might be the one you mean. Switch on its power supply, or name the other one with `--port`.

**"No motor answers" or "its six motors don't answer"**
USB doesn't power the motors. Plug in the arm's power supply and switch it on. If only some motors are missing, look at the cable
to the first missing one: each motor passes the signal on to the next.

**"This arm isn't calibrated yet"**
[Calibrate it with LeRobot](https://huggingface.co/docs/lerobot/so101#calibrate). LeRobot stores the result in the motors, and
this program reads it from there, so there's nothing to copy over. If you don't have LeRobot, `so101-teleop measure` measures the
joints' ranges in a minute and keeps them in a file on your computer. It can't fix a position sensor that wraps round in the
middle of a joint's range; if yours does, it tells you, and you need LeRobot's calibration.

**"... isn't calibrated (was the motor replaced?)"**
One motor still has its factory settings. Calibrate the arm again with LeRobot.

**"calibrated over only N deg"**
One joint wasn't moved all the way during calibration. Its middle is then wrong, and the robot is off by that much. Calibrate
again and move every joint from stop to stop. Below half its travel, the program won't drive the arm.

**Permission denied (Linux)**
`sudo usermod -aG dialout $USER`, then log out and in again.

**"Another program is using the arm"**
Close LeRobot, a serial monitor, or another copy of this program.

**"The arm got stuck"**
Something was in its way, a cable caught on a joint, or a motor is overloaded. It stops pushing and asks you to support it. Clear
the way. If a motor stays limp afterwards, switch the arm's power off for a minute.

**It pauses with "... can't follow" or "... is overloaded"**
A joint is blocked or has too much to lift. Clear the way, then press SPACE. If it happens in free air, the arm may be stretched
out with something heavy, or its power supply may be too weak.

**"... switched itself off"**
The motor protected itself, usually from heat or from a dip in the power supply. Support the arm, let the program switch the
rest off, and give it a few minutes.

**The motors still hold after a crash**
`so101-teleop release`. Support the arm first: it drops. It works with a motor missing from the chain, too.

**The gripper doesn't reach the table, or presses into it**
`so101-teleop set-floor`.

## The camera

**No picture, or only black**
Another program may be using the camera. On a Mac, allow it for your terminal app in System Settings > Privacy & Security >
Camera, then quit and reopen the terminal. On Windows, turn on "Let desktop apps access your camera" in Settings > Privacy &
security > Camera.

**The wrong camera**
Press **V** in the window for the next one, or start with `--camera 1`. The choice is remembered. A Mac renumbers its cameras
when one is plugged in or out, or when an iPhone comes near.

**"Get your shoulder, elbow and hand into the picture"**
Move back or tilt the screen. The elbow is the one that's usually missing. Light from the front helps, and so does a sleeve that
stands out from the background.

## Driving

**It goes the wrong way.** Press the key for that direction: 1 left/right, 2 up/down, 3 forward/back, 4 tilt, 5 wrist twist,
6 gripper. If left and right *and* the wrist twist are wrong, press **M** instead.

**It hardly moves, or moves too much.** Press **R** and sweep your whole comfortable reach. Then **+** or **-** to taste.

**It lags.** The bottom right corner shows the pictures per second; 25 to 30 is good. Below 12, close other programs, or use more
light (many webcams slow down in the dark). About a third of a second behind you is normal: that's the smoothing.

**It jitters.** Usually the light, or the hand pointing straight at the camera, where one camera can't tell how it's turned.

## Installing

**With pip instead of uv**
`pip install` the address from the README into a Python 3.10+ environment of its own.

**"OpenCV can't open a window here"**
The environment also has `opencv-python-headless`, which LeRobot installs. Install this program on its own with `uv tool install`.

**Linux: `libGL.so.1`, `libEGL.so.1` or `libGLESv2.so.2` not found**
`sudo apt install libgl1 libegl1 libgles2`

**A Mac with an Intel processor**
MediaPipe stopped supporting them. An older version is installed instead, which needs Python 3.12 or older
(`uv tool install --python 3.12 ...`). Nobody has tested this yet.

**Start afresh**
Delete the folder `~/.so101-teleop`.
