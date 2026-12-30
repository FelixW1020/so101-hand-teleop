# Third-party work

**SO-101 robot model.** `src/so101_teleop/so101_new_calib.urdf` is an unmodified copy of
[`Simulation/SO101/so101_new_calib.urdf`](https://github.com/TheRobotStudio/SO-ARM100/blob/main/Simulation/SO101/so101_new_calib.urdf)
from TheRobotStudio's SO-ARM100 project, licensed under the
[Apache License 2.0](https://github.com/TheRobotStudio/SO-ARM100/blob/main/LICENSE).

**SO-101 parts in the animation.** `docs/media/explainer-dark.webp` and `explainer-light.webp` show the arm's printed parts, drawn from
the STL files of the same project, under the same licence.

**Tracking models.** The hand and pose models are not part of this repository. They are downloaded from Google's
[MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/guide) the first time you run the program.

**One-Euro filter.** The smoothing follows Casiez, Roussel and Vogel, "1 € Filter: A Simple Speed-based Low-pass Filter
for Noisy Input in Interactive Systems", CHI 2012.

The motor driver in `feetech.py` was written for this project. Its packets were compared with those of
[LeRobot](https://github.com/huggingface/lerobot), whose calibration this program reads from the motors.
