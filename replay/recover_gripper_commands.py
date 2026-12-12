#!/home/ym-gpu-3/miniforge3/bin/python
"""Recover jaw toggle commands from recorded operator input."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from common import paths


def main(argv: Sequence[str] | None = None) -> int:
    """Run the module command line interface.

    Args:
        argv: Command arguments; None reads the process command line.

    Returns:
        Process exit status; zero indicates success.
    """
    root = paths.REPO_ROOT
    out = root / "replay/20261118_143128"
    calibration = json.loads((out / "calibration.json").read_text())
    dataset = Path(calibration["source_dataset"])
    metadata = json.loads((dataset / "meta/session_meta.json").read_text())
    with (dataset / "episode_data.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    start_time = float(rows[0]["img_avg_time"])
    controls = metadata["spacemice"]["left"]
    index = controls["gripper_button_index"]
    command = float(controls["gripper_open"])
    opened, closed = (
        calibration["gripper"]["left"]["open"],
        calibration["gripper"]["left"]["closed"],
    )

    def drive(value: np.ndarray | float) -> float:
        """Drive.

        Args:
            value: Value for this operation.

        Returns:
            Computed coordinates or samples in the established frame
            convention.
        """
        ratio = (value - closed["reading"]) / (
            opened["reading"] - closed["reading"]
        )
        return float(
            np.clip(
                closed["drive_rad"]
                + ratio * (opened["drive_rad"] - closed["drive_rad"]),
                0,
                0.905639,
            )
        )

    events = []
    previous = False
    with (dataset / "spacemouse_left.csv").open() as stream:
        for row in csv.DictReader(stream):
            buttons = json.loads(row["buttons"])
            pressed = bool(buttons[index]) if len(buttons) > index else False
            stamp = float(row["timestamp"]) - start_time
            if pressed and not previous and stamp >= 0:
                command = (
                    float(controls["gripper_closed"])
                    if command == float(controls["gripper_open"])
                    else float(controls["gripper_open"])
                )
                events.append(
                    {
                        "time_s": stamp,
                        "hardware_position_command": command,
                        "model_drive_rad": drive(command),
                    }
                )
            previous = pressed
    with np.load(out / "reference.npz") as archive:
        reference = {name: archive[name] for name in archive.files}
    jaw_command = reference["jaw"].copy()
    command = float(controls["gripper_open"])
    for i, stamp in enumerate(reference["time"]):
        for event in events:
            if event["time_s"] <= stamp:
                command = event["hardware_position_command"]
        jaw_command[i, 0] = drive(command)
    reference["jaw_command"] = jaw_command
    np.savez_compressed(out / "reference.npz", **reference)
    result = {
        "source": str(dataset / "spacemouse_left.csv"),
        "source_sha256": hashlib.sha256(
            (dataset / "spacemouse_left.csv").read_bytes()
        ).hexdigest(),
        "initial_hardware_command": float(controls["gripper_open"]),
        "initial_model_drive_rad": drive(float(controls["gripper_open"])),
        "events": events,
        "interpretation": (
            "Button rising edges toggle the metadata-defined "
            "open/closed hardware commands. Hardware readback "
            "14 during closure is not the close command 0."
        ),
        "mapping_scope": (
            "CAD joint drive at hardware command 0 is a short "
            "extrapolation beyond observed readback 14; "
            "physical force calibration is not identified."
        ),
    }
    (out / "gripper_commands.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    calibration["recovered_gripper_commands_file"] = "gripper_commands.json"
    calibration["unidentified"] = [
        value.replace(
            "Original actuator commands", ("Original arm actuator commands")
        )
        for value in calibration["unidentified"]
    ]
    (out / "calibration.json").write_text(
        json.dumps(calibration, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))

    return 0


if __name__ == "__main__":
    sys.exit(main())
