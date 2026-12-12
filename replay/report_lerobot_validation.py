#!/home/ym-gpu-3/miniforge3/bin/python
"""Report held out LeRobot tracking and camera validation."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from replay import lerobot_replay

OUT = lerobot_replay.OUT


def main(argv: Sequence[str] | None = None) -> int:
    """Run the module command line interface.

    Args:
        argv: Command arguments; None reads the process command line.

    Returns:
        Process exit status; zero indicates success.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = json.loads((OUT / "summary.json").read_text())
    physics = json.loads((OUT / "heldout_physics.json").read_text())
    catalog = json.loads((OUT / "sample_manifest.json").read_text())
    summary["heldout_physics"] = [
        {
            k: r[k]
            for k in (
                "side",
                "episode",
                "frames",
                "simulation_duration_s",
                "eef_tracking_rmse_mm",
                "eef_tracking_p95_mm",
                "numerical_warnings",
                "joint_tracking_is_against_inferred_posture",
                "task_success_verified",
            )
        }
        for r in physics
    ]
    summary["heldout_physics_total_frames"] = sum(r["frames"] for r in physics)
    summary["aggregate_by_arm"] = {}
    for side in ("left", "right"):
        camera = [
            r
            for r in summary["cameras"]
            if r["side"] == side and r["split"] == "heldout"
        ]
        motor = [r for r in physics if r["side"] == side]
        aggregate = {}
        for key, label in (
            ("inherited_camera_error", "camera_before_rmse_px"),
            ("heldout_episode_using_training_camera", "camera_after_rmse_px"),
        ):
            aggregate[label] = float(
                np.sqrt(
                    sum(
                        r[key]["count"] * r[key]["rmse_px"] ** 2 for r in camera
                    )
                    / sum(r[key]["count"] for r in camera)
                )
            )
        aggregate["eef_tracking_rmse_mm"] = float(
            np.sqrt(
                sum(r["frames"] * r["eef_tracking_rmse_mm"] ** 2 for r in motor)
                / sum(r["frames"] for r in motor)
            )
        )
        aggregate["simulation_frames"] = sum(r["frames"] for r in motor)
        aggregate["simulation_duration_s"] = sum(
            r["simulation_duration_s"] for r in motor
        )
        aggregate["total_numerical_warnings"] = sum(
            sum(r["numerical_warnings"]) for r in motor
        )
        summary["aggregate_by_arm"][side] = aggregate
    lerobot_replay.save(OUT / "summary.json", summary)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    x = np.arange(2)
    before = [
        summary["grippers"][s]["heldout"]["before_rmse_px"]
        for s in ("left", "right")
    ]
    after = [
        summary["grippers"][s]["heldout"]["after_rmse_px"]
        for s in ("left", "right")
    ]
    axes[0].bar(
        x - 0.18, before, 0.36, label="Earlier mapping", color="#b47845"
    )
    axes[0].bar(
        x + 0.18, after, 0.36, label="Multi-episode mapping", color="#168985"
    )
    axes[0].set_xticks(x, ["Left arm", "Right arm"])
    axes[0].set_ylabel("Visible gripper bolt RMSE (px)")
    axes[0].set_title("Withheld episodes: independent images")
    axes[0].legend()
    cameras = [f for f in summary["cameras"] if f["split"] == "heldout"]
    x = np.arange(len(cameras))
    axes[1].plot(
        x,
        [f["inherited_camera_error"]["rmse_px"] for f in cameras],
        "o-",
        label="20261118 camera",
        color="#b47845",
    )
    axes[1].plot(
        x,
        [
            f["heldout_episode_using_training_camera"]["rmse_px"]
            for f in cameras
        ],
        "o-",
        label="Same-date training camera",
        color="#168985",
    )
    labels = [
        f"{f['side'][0].upper()} {f['date'][4:6]}/{f['date'][6:]}"
        for f in cameras
    ]
    axes[1].set_xticks(x, labels, rotation=55)
    axes[1].set_ylabel("Table grid RMSE (px)")
    axes[1].set_title("Withheld episodes: head camera")
    axes[1].legend()
    x = np.arange(len(physics))
    axes[2].bar(
        x, [r["eef_tracking_rmse_mm"] for r in physics], color="#168985"
    )
    axes[2].set_xticks(
        x,
        [f"{r['side'][0].upper()} {r['episode']}" for r in physics],
        rotation=55,
    )
    axes[2].set_ylabel("Measured EEF tracking RMSE (mm)")
    axes[2].set_title("Motor tracking against inferred IK")
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle(
        (
            "Both arms: image calibration and free-space "
            "tracking; USB task success unverified"
        )
    )
    fig.savefig(OUT / "validation_comparison.png", dpi=160)
    plt.close(fig)

    # Save held-out real/sim wrist panels and point annotations for each arm.
    lerobot_replay.assets_viewer.configure_renderer("gpu")
    for side in ("left", "right"):
        item = max(
            (
                i
                for i in catalog
                if i["side"] == side and i["split"] == "heldout"
            ),
            key=lambda i: i["date"],
        )
        folder = Path(item["folder"])
        model = lerobot_replay.assets_viewer.load_preview(
            folder / "model.xml", False
        )
        state = lerobot_replay.mujoco.MjData(model)
        with np.load(folder / "simulated.npz") as archive:
            q = archive["qpos_all"]
        mapping = json.loads((OUT / f"gripper_{side}.json").read_text())
        observations = [
            r
            for r in mapping["observations"]
            if r["episode"] == item["episode"]
        ]
        selected = sorted(observations, key=lambda r: r["frame"])
        selected = [selected[0], selected[len(selected) // 2], selected[-1]]
        panels = []
        camera = side + "_d405"
        with lerobot_replay.mujoco.Renderer(
            model, height=480, width=640, max_geom=2000
        ) as renderer:
            for observation in selected:
                frame = observation["frame"]
                state.qpos[:] = q[frame]
                lerobot_replay.mujoco.mj_forward(model, state)
                renderer.update_scene(state, camera=camera)
                renderer.scene.flags[
                    lerobot_replay.mujoco.mjtRndFlag.mjRND_SHADOW
                ] = False
                renderer.scene.flags[
                    lerobot_replay.mujoco.mjtRndFlag.mjRND_REFLECTION
                ] = False
                simulation = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
                real = cv2.imread(str(folder / f"wrist_{frame:06d}.jpg"))
                for point in observation["observed_px"]:
                    cv2.circle(
                        real,
                        tuple(np.rint(point).astype(int)),
                        5,
                        (0, 255, 255),
                        2,
                    )
                panel = np.hstack([real, simulation])
                cv2.putText(
                    panel,
                    (
                        ("REAL ")
                        + format(side, "")
                        + (" ep")
                        + format(item["episode"], "")
                        + (" f")
                        + format(frame, "")
                        + (" readback ")
                        + format(observation["reading"], ".0f")
                    ),
                    (8, 24),
                    0,
                    0.55,
                    (0, 0, 255),
                    2,
                )
                cv2.putText(
                    panel,
                    (
                        "SIM: motor tracking / inferred IK / objects "
                        "uninitialized"
                    ),
                    (648, 24),
                    0,
                    0.45,
                    (0, 0, 255),
                    1,
                )
                panels.append(panel)
        cv2.imwrite(
            str(OUT / f"heldout_{side}_wrist_comparison.jpg"), np.vstack(panels)
        )
    print(
        (
            "Exported validation_comparison.png and both "
            "withheld wrist comparisons."
        ),
        flush=True,
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
