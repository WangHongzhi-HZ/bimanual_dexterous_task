#!/home/ym-gpu-3/miniforge3/bin/python
"""Render recorded RGB and MuJoCo replay comparisons."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import cv2
import mujoco
import numpy as np

from assets import viewer as assets_viewer
from common import paths
from replay import replay_capture


def main(argv: Sequence[str] | None = None) -> int:
    """Run the module command line interface.

    Args:
        argv: Command arguments; None reads the process command line.

    Returns:
        Process exit status; zero indicates success.

    Raises:
        RuntimeError: The required task or environment condition is
            unavailable.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        choices=("measured", "simulated", "contacts", "usb_candidate"),
        default="measured",
    )
    parser.add_argument("--fps", type=int, default=6)
    args = parser.parse_args(argv)
    assets_viewer.configure_renderer("gpu")
    root = paths.REPO_ROOT
    out = root / "replay/20261118_143128"
    calibration = json.loads((out / "calibration.json").read_text())
    data = Path(calibration["source_dataset"])
    reference = np.load(out / "reference.npz")
    trace = (
        reference
        if args.source == "measured"
        else np.load(out / f"{args.source}.npz")
    )
    model = assets_viewer.load_preview(out / "model_calibrated.xml", False)
    state = mujoco.MjData(model)
    replay_capture.initialize(model, state, reference)
    arm_q, _, _, _, _ = replay_capture.indices(model)

    def set_frame(index: int) -> None:
        """Set frame.

        Args:
            index: Index for this operation.
        """
        if args.source == "measured":
            state.qpos[arm_q] = reference["qpos"][index].ravel()
            for si, side in enumerate(("left", "right")):
                for part, sign in replay_capture.PARTS.items():
                    j = mujoco.mj_name2id(
                        model, mujoco.mjtObj.mjOBJ_JOINT, side + "_" + part
                    )
                    state.qpos[model.jnt_qposadr[j]] = (
                        reference["jaw"][index, si] * sign
                    )
        else:
            state.qpos[:] = trace["qpos_all"][index]
            state.qvel[:] = trace["qvel_all"][index]
        mujoco.mj_forward(model, state)

    def real_image(key: int, index: int) -> np.ndarray:
        """Real image.

        Args:
            key: Key for this operation.
            index: Index for this operation.

        Returns:
            Computed coordinates or samples in the established frame
            convention.
        """
        return cv2.imread(
            str(data / f"{key}_rgb" / f"RealSense_{key}_rgb_{index}.jpg")
        )

    video_path = out / f"head_{args.source}_comparison.mp4"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (1280, 400)
    )
    if not writer.isOpened():
        raise RuntimeError("MP4 encoder could not be opened.")
    with mujoco.Renderer(
        model, height=720, width=1280, max_geom=2000
    ) as renderer:
        for sample_time in np.arange(0, reference["time"][-1], 1 / args.fps):
            index = min(
                np.searchsorted(reference["time"], sample_time),
                len(reference["time"]) - 1,
            )
            set_frame(index)
            renderer.update_scene(state, camera="head_d435")
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
            simulation = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
            real = real_image("head", index)
            if index in (0,):
                cv2.imwrite(
                    str(out / f"head_{args.source}_after_overlay.jpg"),
                    cv2.addWeighted(real, 0.5, simulation, 0.5, 0),
                )
            panel = np.zeros((400, 1280, 3), dtype="uint8")
            panel[:360, :640] = cv2.resize(real, (640, 360))
            panel[:360, 640:] = cv2.resize(simulation, (640, 360))
            cv2.putText(
                panel,
                f"REAL  frame {index}  t={sample_time:.2f}s",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )
            cv2.putText(
                panel,
                f"SIM: {args.source} replay",
                (650, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )
            cv2.putText(
                panel,
                (
                    "Robot-state alignment; capture-specific USB poses/"
                    "contact outcome not verified"
                ),
                (10, 387),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
            )
            writer.write(panel)
        writer.release()

    for frame in (0, 400, 550, 850, 1000):
        set_frame(frame)
        panels = []
        for name, key in (
            ("right_d405", "left_wrist"),
            ("left_d405", "right_wrist"),
        ):
            with mujoco.Renderer(
                model, height=480, width=640, max_geom=2000
            ) as renderer:
                renderer.update_scene(state, camera=name)
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
                simulation = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
            panel = np.hstack([real_image(key, frame), simulation])
            cv2.putText(
                panel,
                f"{key} frame {frame}: REAL | SIM",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )
            panels.append(panel)
        cv2.imwrite(
            str(out / f"wrists_{args.source}_after_{frame}.jpg"),
            np.vstack(panels),
        )
    print(f"Exported {video_path}", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
