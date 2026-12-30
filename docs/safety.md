# Safety, and what has been tested

The program only knows about the table, not about you, your monitor or your coffee. Stay out of the robot's reach, and use the
power switch if anything looks wrong. The arm drops when the power goes off.

## The limits

- Nothing moves until you say so, and it starts paused.
- No joint turns faster than 60° per second (most 50°), and they stay 5° clear of their end stops. The gripper stays above the
  table. If your arm stands on a riser, or can't get low enough to pick things up, run `so101-teleop set-floor`.
- On 12 V motors the torque is limited to 70%, so it's gentler if it hits something. The gripper is limited to 50% on all arms.
- Your calibration can't be damaged: the program refuses to write to the motors' permanent memory.

## When something goes wrong

- If the camera loses you for 0.3 s, the robot holds still.
- If a joint is blocked or overloaded, the robot stops following and tells you. If a motor reaches 65 °C, the arm puts itself
  away.
- Closing the window, Ctrl+C or a crash all put the arm away first. If the program is killed outright, the motors keep holding
  (closing the terminal does that on Windows); `so101-teleop release` lets go.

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

If you try it on one of those, I'd like to hear how it went: open an
[issue](https://github.com/FelixW1020/so101-hand-teleop/issues).
