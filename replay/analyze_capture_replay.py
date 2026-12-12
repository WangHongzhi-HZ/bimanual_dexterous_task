#!/home/ym-gpu-3/miniforge3/bin/python
"""Plot measured and simulated capture errors and provenance."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from common import paths

ROOT = paths.REPO_ROOT
OUT = ROOT / "replay/20261118_143128"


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
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    calibration = json.loads((OUT / "calibration.json").read_text())
    fit = json.loads((OUT / "fit_report.json").read_text())
    dataset = Path(calibration["source_dataset"])
    with (dataset / "episode_data.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    target_tcp = np.array(
        [
            [
                [float(row[f"{side}_arm_state_{j}"]) for j in range(3)]
                for side in ("left", "right")
            ]
            for row in rows
        ]
    )
    reference = dict(np.load(OUT / "reference.npz"))
    results = {}
    colors = {
        "baseline": "#b65a25",
        "simulated": "#147d92",
        "contacts": "#7759a8",
    }
    fig, axes = plt.subplots(
        3, 1, figsize=(11, 9), sharex=True, constrained_layout=True
    )
    for name in ("baseline", "simulated", "contacts"):
        report_path = OUT / f"{name}_report.json"
        trace_path = OUT / f"{name}.npz"
        if not report_path.exists() or not trace_path.exists():
            continue
        report = json.loads(report_path.read_text())
        trace = dict(np.load(trace_path))
        if report["frames"] != len(rows):
            raise RuntimeError(
                (format(name, "") + (" does not contain the complete episode."))
            )
        error_q = np.rad2deg(trace["qpos"] - reference["qpos"])
        error_tcp = (
            np.linalg.norm(trace["tcp_base"] - target_tcp, axis=2) * 1000
        )
        active = np.array(
            [r["collection_phase"] == "left_active" for r in rows]
        )
        results[name] = {
            "controller": report["controller"],
            "physics_scope": report["physics_scope"],
            "object_contact_mode": report["object_contact_mode"],
            "frames": report["frames"],
            "joint_rmse_deg_by_arm": report["joint_rmse_deg_by_arm"],
            "recorded_tcp_tracking_rmse_mm_by_arm": np.sqrt(
                np.mean(error_tcp**2, axis=0)
            ).tolist(),
            "active_phase_frames": int(active.sum()),
            "active_phase_joint_rmse_deg_by_arm": np.sqrt(
                np.mean(error_q[active] ** 2, axis=(0, 2))
            ).tolist(),
            "numerical_warnings": report["numerical_warnings"],
            "max_contacts": report["max_contacts"],
            "minimum_contact_distance_m": report["minimum_contact_distance_m"],
        }
        axes[0].plot(
            reference["time"],
            np.sqrt(np.mean(error_q[:, 0] ** 2, axis=1)),
            label=name,
            color=colors[name],
            linewidth=1,
        )
        axes[1].plot(
            reference["time"],
            error_tcp[:, 0],
            label=name,
            color=colors[name],
            linewidth=1,
        )
        axes[2].plot(
            reference["time"],
            trace["jaw"][:, 0],
            label=name,
            color=colors[name],
            linewidth=1,
        )
    axes[2].plot(
        reference["time"],
        reference["jaw"][:, 0],
        "--",
        color="black",
        linewidth=1,
        label="measured-state mapping",
    )
    axes[0].set_ylabel("Moving arm joint RMS error (deg)")
    axes[1].set_ylabel("Recorded TCP tracking error (mm)")
    axes[2].set_ylabel("Gripper drive (rad)")
    axes[2].set_xlabel("Episode time (s)")
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.legend(loc="upper left")
    fig.suptitle(
        ("Measured-state replay: controller tracking, not insertion validation")
    )
    fig.savefig(OUT / "tracking_comparison.png", dpi=170)
    plt.close(fig)
    summary = {
        "source_dataset": str(dataset),
        "source_csv_sha256": hashlib.sha256(
            (dataset / "episode_data.csv").read_bytes()
        ).hexdigest(),
        "duration_s": float(reference["time"][-1]),
        "frames": len(rows),
        "coordinate_consistency": fit["tcp"],
        "gripper_image_validation": fit["gripper"],
        "fixture_layout": fit["fixture"],
        "physical_replay": results,
        "interpretation": {
            "coordinate_residual": (
                "Controller FK/readback consistency; not "
                "independent physical accuracy."
            ),
            "tracking_residual": (
                "A simulated servo following measured positions; "
                "not recovered original hardware commands."
            ),
            "object_contact": (
                "Tracking benchmarks disable USB contacts. The "
                "separate usb_candidate physical trial uses a "
                "CAD-seated pose hypothesis and fails to extract "
                "the USB."
            ),
            "task_success_verified": False,
        },
    }
    for key, filename in (
        ("recovered_gripper_commands", "gripper_commands.json"),
        ("usb_initial_depth_candidate", "usb_initial_pose.json"),
        (
            "usb_contact_initialization",
            "usb_candidate_initialization_failure.json",
        ),
        ("usb_constrained_pose", "usb_initial_pose_constrained.json"),
        ("usb_constrained_physical_trial", "usb_candidate_report.json"),
        ("usb_grip_diagnosis", "usb_grip_diagnosis.json"),
    ):
        if (OUT / filename).exists():
            value = json.loads((OUT / filename).read_text())
            # Detailed contact samples remain in their own diagnostic artifact.
            if key == "usb_grip_diagnosis":
                value = {k: v for k, v in value.items() if k != "samples"}
            summary[key] = value
    if "baseline" in results and "simulated" in results:
        baseline = results["baseline"]["joint_rmse_deg_by_arm"][0]
        after = results["simulated"]["joint_rmse_deg_by_arm"][0]
        summary["moving_arm_tracking_improvement_factor"] = baseline / after
    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))

    return 0


if __name__ == "__main__":
    sys.exit(main())
