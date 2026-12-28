"""The so101-teleop command."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from . import __version__

COMMANDS = {
    "run": "drive the arm (the default)",
    "doctor": "check the camera, the arm and its calibration, without moving anything",
    "set-ready": "choose the ready pose by posing the arm by hand",
    "set-floor": "touch the table with the gripper, so it knows how low it may go",
    "measure": "measure the joints' ranges, for an arm that was never calibrated",
    "release": "switch the motors off after a crash left them holding",
    "replay": "run a recorded session through the current settings and report how it went",
}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="so101-teleop", formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Drive an SO-101 robot arm with your own arm, seen by one ordinary webcam.",
        epilog="commands:\n" + "\n".join(f"  {k:11s}{v}" for k, v in COMMANDS.items())
               + "\n\nNo arm at hand? so101-teleop --sim")
    p.add_argument("command", nargs="?", default="run", choices=list(COMMANDS), metavar="command")
    p.add_argument("session", nargs="?", type=Path, help="replay: the recording's folder (default: the newest)")
    p.add_argument("--sim", action="store_true", help="a drawn robot instead of a real one; needs only the camera")
    p.add_argument("--side", choices=["right", "left"], help="which of your arms to follow (remembered)")
    p.add_argument("--camera", type=int, metavar="N", help="which camera watches you: 0, 1, 2, ... (remembered)")
    p.add_argument("--port", help="the arm's serial port, if it isn't found by itself (remembered)")
    p.add_argument("--mode", choices=["reach", "arm", "hand"], default="reach",
                   help="reach: the gripper goes where your hand goes (default). arm: copy your joint angles. "
                        "hand: steer with the hand alone")
    p.add_argument("--yes", action="store_true", help="don't ask before the first move")
    p.add_argument("--record", nargs="?", type=Path, const=Path("so101-recordings"), metavar="FOLDER",
                   help="save a video and a log of the session")
    p.add_argument("--robot-camera", type=int, metavar="N", help="with --record: also film with this camera")
    p.add_argument("--robot-camera-rotate", type=int, default=0, choices=[0, 90, 180, 270], metavar="DEG",
                   help="turn that camera's picture clockwise")
    p.add_argument("--calibration", type=Path, help="replay: a LeRobot calibration file, for recordings without one")
    p.add_argument("--fit-range", action="store_true", help="replay: use the session's own movement as the reach sweep")
    p.add_argument("--verbose", action="store_true", help="show MediaPipe's own messages")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def quiet_native_logs() -> None:
    """MediaPipe's C++ side prints warnings all the time. Send the process's stderr nowhere, but keep Python's own
    errors on the terminal."""
    try:
        sys.stderr.flush()
        keep = os.dup(2)
        nowhere = os.open(os.devnull, os.O_WRONLY)
        os.dup2(nowhere, 2)
        os.close(nowhere)
        sys.stderr = os.fdopen(keep, "w", buffering=1)
    except OSError:
        pass  # no stderr to silence; the noise is better than a crash


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    if args.session and args.command != "replay":
        parser().error(f"{args.command} takes no further argument")
    if not args.verbose:
        quiet_native_logs()

    from . import app, tools  # after the arguments: importing MediaPipe takes a moment
    from .settings import Settings

    settings = Settings()

    def act() -> None:
        if args.command == "doctor":
            if not tools.doctor(settings, args.port, args.camera):
                sys.exit(1)
        elif args.command == "set-ready":
            tools.set_ready(settings, args.port)
        elif args.command == "set-floor":
            tools.set_floor(settings, args.port)
        elif args.command == "measure":
            tools.measure(settings, args.port)
        elif args.command == "release":
            tools.release(settings, args.port)
        elif args.command == "replay":
            from .replay import replay

            replay(settings, args.session, args.calibration, args.fit_range)
        else:
            for name in ("side", "camera"):
                if getattr(args, name) is not None and getattr(args, name) != settings.get(name):
                    settings.set(name, getattr(args, name))
            app.run(settings, args.mode, args.side, args.camera, args.port, args.sim, args.yes, args.record,
                    args.robot_camera, args.robot_camera_rotate)

    app.main_errors(act)


if __name__ == "__main__":
    main()
