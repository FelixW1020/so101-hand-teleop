# Settings for this machine. Source it: `source config.sh`.
export PY="$HOME/lerobot/.venv/bin/python"          # LeRobot's Python (has the motor drivers)
export FOLLOWER_PORT="/dev/tty.usbmodem5B901516241" # follower arm, 12 V supply
export FOLLOWER_ID="my_follower"                     # its LeRobot calibration name
export HAND_CAM=2                                    # the Mac's FaceTime camera (macOS renumbers cameras when one is plugged in or out)
