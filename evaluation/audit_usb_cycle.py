"""Independently audit physical traces and contact metrics."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.spatial import transform as spatial_transform

from simulation import usb_cycle


def duration(mask: np.ndarray, times: np.ndarray) -> float:
    """Measure the longest continuous qualifying interval.

    Args:
        mask: Mask for this operation.
        times: Times for this operation.

    Returns:
        Computed result with the existing schema and coordinate conventions.
    """
    best = current = 0.0
    for i in range(1, len(times)):
        current = (
            current + times[i] - times[i - 1]
            if mask[i] and mask[i - 1]
            else 0.0
        )
        best = max(best, current)
    return float(best)


def audit(directory: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Independently audit saved task traces against acceptance.

    criteria.

    Args:
        directory: Directory containing the scene, trace, and acceptance
            report.

    Returns:
        Computed result with the existing schema and coordinate conventions.
    """
    report = json.loads((directory / "report.json").read_text())
    physics_model = mujoco.MjModel.from_xml_path(str(directory / "scene.xml"))
    with np.load(directory / "trace.npz") as a:
        trace = {k: a[k] for k in a.files}
    t = trace["time"]
    joint = mujoco.mj_name2id(
        physics_model, mujoco.mjtObj.mjOBJ_JOINT, "usb_0_free"
    )
    q = int(physics_model.jnt_qposadr[joint])
    v = int(physics_model.jnt_dofadr[joint])
    # Recover the payload pose independently from the actual free-joint state.
    position = trace["qpos_all"][:, q : q + 3]
    rotation = spatial_transform.Rotation.from_quat(
        trace["qpos_all"][:, q + 3 : q + 7][:, [1, 2, 3, 0]]
    ).as_matrix()
    speed = np.linalg.norm(trace["qvel_all"][:, v : v + 3], axis=1)
    spin = np.linalg.norm(trace["qvel_all"][:, v + 3 : v + 6], axis=1)
    free = np.max(trace["finger_normals_N"], axis=(1, 2)) < 0.01
    target = np.array(report["trays_world_pose"]["output"])
    row, col = report["source_slot_zero_based"]
    local = np.array([-0.051 + 0.034 * col, 0.05 - 0.05 * row, 0.0213])
    goal = target[:3, :3] @ local + target[:3, 3]
    detector = np.array([0.015, -0.05, 0.0403313171])

    def qualify(
        center: np.ndarray, rot: np.ndarray, support_index: np.ndarray
    ) -> np.ndarray:
        """Qualify.

        Args:
            center: Center for this operation.
            rot: Rot for this operation.
            support_index: Support index for this operation.

        Returns:
            Computed coordinates or samples in the established frame
            convention.
        """
        error = (position - center) @ rot
        angles = spatial_transform.Rotation.from_matrix(
            rot.T @ rotation
        ).magnitude()
        seated = (
            (np.max(np.abs(error[:, :2]), axis=1) < 0.0005)
            & (np.abs(error[:, 2]) < 0.0006)
            & (angles < np.deg2rad(3))
        )
        return (
            seated
            & free
            & (speed < 0.004)
            & (spin < 0.15)
            & (trace["supports_N"][:, support_index] > 0.015)
        )

    det = qualify(detector, np.eye(3), 1)
    output = qualify(goal, target[:3, :3], 2)
    output_hold = duration(output, t)
    detector_hold = duration(det, t)
    green = trace["detector_indicator"] == 1
    # A green lamp may remain latched briefly while the right arm
    # grasps/extracts.
    first_green = int(np.flatnonzero(green)[0]) if green.any() else None
    green_valid = (
        first_green is not None
        and duration(det[: first_green + 1], t[: first_green + 1]) >= 0.78
    )
    source_phase = trace["phase"] == "source_grasp_hold"
    dest_phase = trace["phase"] == "destination_grasp_hold"
    source_base = np.array(report["trays_world_pose"]["source"])[2, 3] + 0.0213
    source_grasp = np.any(
        source_phase
        & (np.min(trace["finger_normals_N"][:, 1, :], axis=1) > 0.02)
        & (position[:, 2] > source_base + 0.035)
    )
    dest_grasp = np.any(
        dest_phase
        & (np.min(trace["finger_normals_N"][:, 0, :], axis=1) > 0.02)
        & (position[:, 2] > detector[2] + 0.035)
    )
    pose_agreement = float(np.abs(trace["usb_pose"][:, :3, 3] - position).max())
    final_local = target[:3, :3].T @ (position[-1] - target[:3, 3])
    closest = min(
        ((r, c) for r in range(3) for c in range(4)),
        key=lambda rc: np.linalg.norm(
            final_local[:2] - [-0.051 + 0.034 * rc[1], 0.05 - 0.05 * rc[0]]
        ),
    )
    check = {
        "source_bilateral_contact_lift": bool(source_grasp),
        "detector_released_supported_dwell_s": detector_hold,
        "green_after_valid_dwell": bool(green_valid),
        "destination_bilateral_contact_lift": bool(dest_grasp),
        "output_released_supported_dwell_s": output_hold,
        "source_slot": [row, col],
        "actual_nearest_output_slot": list(closest),
        "same_slot": closest == (row, col),
        "final_position_error_mm": float(
            np.linalg.norm(position[-1] - goal) * 1000
        ),
        "final_xy_error_mm": float(
            np.linalg.norm(position[-1, :2] - goal[:2]) * 1000
        ),
        "final_z_error_mm": float(abs(position[-1, 2] - goal[2]) * 1000),
        "final_orientation_error_deg": float(
            np.degrees(
                spatial_transform.Rotation.from_matrix(
                    target[:3, :3].T @ rotation[-1]
                ).magnitude()
            )
        ),
        "payload_trace_agreement_m": pose_agreement,
        "first_green_s": float(t[first_green])
        if first_green is not None
        else None,
        "max_unintended_robot_contact_N": float(
            trace["forbidden_force_N"].max()
        ),
        "numerical_warnings": report["numerical_warnings"],
        "trace_sha256": hashlib.sha256(
            (directory / "trace.npz").read_bytes()
        ).hexdigest(),
        "hardware_trial": False,
    }
    check["pass"] = bool(
        source_grasp
        and dest_grasp
        and detector_hold >= 0.8
        and output_hold >= 1.5
        and green_valid
        and closest == (row, col)
        and pose_agreement < 1e-9
        and check["max_unintended_robot_contact_N"] <= 10
        and not any(report["numerical_warnings"])
    )
    usb_cycle.save(directory / "independent_audit.json", check)
    return check, trace


def plot(directory: Path, trace: dict[str, np.ndarray]) -> None:
    """Render diagnostic plots for the saved physical trace.

    Args:
        directory: Directory containing the scene, trace, and acceptance
            report.
        trace: Trace for this operation.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = trace["time"]
    fig, axs = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    for i, label in enumerate(("x", "y", "z")):
        axs[0].plot(t, trace["usb_pose"][:, i, 3] * 1000, label=label)
    axs[0].set_ylabel("USB position (mm)")
    axs[0].legend(ncol=3)
    for si, side in enumerate(("Destination arm", "Source arm")):
        for finger in range(2):
            axs[1].plot(
                t,
                trace["finger_normals_N"][:, si, finger],
                label=f"{side} finger {finger + 1}",
            )
    axs[1].set_ylabel("Normal force (N)")
    axs[1].legend(ncol=2)
    for i, label in enumerate(("Source tray", "Detector", "Output tray")):
        axs[2].plot(t, trace["supports_N"][:, i], label=label)
    axs[2].set_ylim(-0.005, 0.15)
    axs[2].set_ylabel("Floor support (N)")
    axs[2].legend(ncol=3)
    axs[3].step(
        t, trace["detector_indicator"], where="post", label="Lamp state"
    )
    axs[3].set_yticks([0, 1, 2], ["Off", "Green", "Blue"])
    axs[3].set_xlabel("Simulation time (s)")
    for ax in axs:
        ax.grid(alpha=0.25)
    fig.suptitle(
        (
            "Contact-driven USB transfer: source tray → "
            "detector → matching output slot"
        )
    )
    fig.tight_layout()
    fig.savefig(directory / "physical_diagnostics.png", dpi=160)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the module command line interface.

    Args:
        argv: Command arguments; None reads the process command line.

    Returns:
        Process exit status; zero indicates success.
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--directory", type=Path, default=usb_cycle.OUT / "development_0000"
    )
    p.add_argument("--all", action="store_true")
    a = p.parse_args()
    directories = (
        sorted(usb_cycle.OUT.glob("heldout_*/report.json"))
        if a.all
        else [a.directory / "report.json"]
    )
    results = []
    for rp in directories:
        result, trace = audit(rp.parent)
        result["directory"] = str(rp.parent)
        results.append(result)
        if not a.all:
            plot(rp.parent, trace)
    if a.all:
        usb_cycle.save(
            usb_cycle.OUT / "independent_heldout_audit.json",
            {
                "passes": sum(r["pass"] for r in results),
                "trials": len(results),
                "results": results,
                "scope": (
                    "Small held-out geometric test set with exact "
                    "simulator pose observations; not real-world task "
                    "success."
                ),
            },
        )
    print(json.dumps(results, ensure_ascii=False, indent=2))
    raise SystemExit(0 if all(r["pass"] for r in results) else 1)

    return 0


if __name__ == "__main__":
    sys.exit(main())
