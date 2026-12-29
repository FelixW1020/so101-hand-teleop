# Notebook

What was tried, in order. The first part is one night of work on my own arm; `git log` has the details.

## November 2026: getting it to feel right

- **Copying the palm's position** from the hand model alone. It works, but one hand in one camera gives few steady signals.
- **Copying the arm's joint angles**, once MediaPipe's pose model gave shoulder, elbow and wrist in 3D. Degree for degree, it looks
  right and picks up nothing: a human arm and an SO-101 don't reach a point with the same angles.
- **Reach mode**: copy where the hand is, and let inverse kinematics find the angles. This stayed.
- **The ready pose was 1° from two joint limits**, so the gripper couldn't go down or back from it. A search over poses found one with
  29° of room at the shoulder and elbow.
- **Follow the fingertips, not the wrist.** When you tilt your hand onto an object, the wrist hardly moves.
- **Left/right and forward/back offsets folded the arm into its own base.** Swing, distance and height fixed it.
- **Tilt from the wrist bend failed.** The pose model gets the depth of an upright forearm wrong by about 60°. Tilt now comes from
  where the hand points.
- **The range sweep was measured from the centre pose**, so it broke at every new centre. It's now measured from the shoulder.
- **Tried and dropped:** bending the wrist back to tilt up, a lower tilt priority (1.5), and clamping the tilt to what the arm can
  reach. The setup that felt best is tagged `official-2026-11-29`, and its behaviour is what the current code reproduces.

Recording every session, and replaying it through changed code, was what made this quick: each change was judged in a minute without
the robot.

## December 2026: making it work for everyone else

- **It only ran on my desk.** It needed LeRobot's Python, my port and camera numbers, poses in my arm's motor units and my own reach.
- **Calibration is read from the motors.** LeRobot stores it there. On my arm it's identical to LeRobot's file, so nobody has to point
  to one.
- **A small motor driver replaced LeRobot**, which takes 1.8 GB on my Mac. It was checked by letting LeRobot's driver and this one
  do the same things to the same emulated arm: every packet that sets or reads something is identical.
- **Old and new code were compared on every recorded picture**: 87,630 of them over 34 sessions and three modes, never more than one
  motor step apart. Slices of that comparison are in the tests.
- **Nearly shipped: refusing arms below 6 V.** Mine runs on 12 V, but the usual kit has 7.4 V motors on a 5 V supply, so that check
  would have turned away most arms. The 70% torque limit had the same flaw: it leaves a 5 V arm barely able to hold itself up. Now it
  only applies to 12 V motors.
- **A review before release found twelve faults**, all in what happens when something goes wrong. The worst: the question "support
  the arm, then press Enter" was never shown, because Python writes it to the stream where MediaPipe's messages are silenced. A
  second Ctrl+C, a full disk or a closed terminal left the arm in the air with its motors on. An arm with one uncalibrated motor
  was driven anyway. A leader arm was driven, and remembered, if the follower had no power. Each now has a test.
- **One of the twelve was in the original code too:** when the camera lost the hand but not the arm, the target jumped from the
  fingertips to the wrist, typically 11 cm and mostly down. The recordings have 123 such moments.
- **The matplotlib window became an OpenCV one**, and the two tracking models run side by side. 12 pictures per second became 30.
- **Hand mode now honours `--side`.** It tracked whichever hand the model returned first, so a left-hander (or anyone with both
  hands up) could be followed by the wrong one. The hand model reports left/right, so both hands are kept and yours is picked.
- **First run is more forgiving:** if the saved camera doesn't work, the others are tried before giving up; two recordings in the
  same second no longer collide; silencing MediaPipe's log can't crash a terminal with no stderr.
- **The docs show drawings instead of videos.** `docs/media/make.py` draws a person around the arm and hand points of a recorded cube
  pick and puts them in the program's real window. The same drawing replaced the photo the tests used, so the tracker has to
  recognise it. The first version was found in only 11 of 17 pictures. With shoulders 8% narrower it's found in all 17.
- **Still to do:** move a real arm with the new driver, and hear from someone with a 5 V arm, Windows or Linux.
