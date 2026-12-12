"""Audit virtual lamp pixels against fresh handoff evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import mujoco
import numpy as np
from scipy.spatial import transform as spatial_transform

from evaluation import audit_usb_cycle
from perception import detector_vision
from replay import replay_capture
from simulation import usb_cycle
from simulation import visual_cycle


def audit(directory: Path) -> dict[str, Any]:
    """Independently audit saved task traces against acceptance.

    criteria.

    Args:
        directory: Directory containing the scene, trace, and acceptance
            report.

    Returns:
        Computed result with the existing schema and coordinate conventions.
    """
    report = json.loads((directory / "report.json").read_text())
    profile = json.loads((directory / "vision_profile.json").read_text())
    records = json.loads((directory / "vision_records.json").read_text())
    classifier = detector_vision.LampClassifier(profile)
    gate = detector_vision.VisualHandoffGate(
        profile["off_stable_s"],
        profile["green_stable_s"],
        profile["maximum_frame_age_s"],
        profile["confirmation_timeout_s"],
    )
    first = records[0]
    gate.arm(
        first["gate"]["cycle_id"],
        report["source_slot_zero_based"],
        "usb_0",
        0.0,
    )
    model = mujoco.MjModel.from_xml_path(str(directory / "scene.xml"))
    data = mujoco.MjData(model)
    aq, _, _, jq, _ = replay_capture.indices(model)
    side = usb_cycle.ROLE["source_arm"]
    si = usb_cycle.SIDES.index(side)
    source_site = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_SITE, side + "_cycle_grasp"
    )
    with np.load(directory / "trace.npz") as a:
        trace = {k: a[k] for k in a.files}
    x0, y0, x1, y1 = profile["context_roi_xyxy"]
    image = np.zeros((720, 1280, 3), np.uint8)
    errors = []
    confirmed_times = []
    handoff_ready_indices = set()
    for name, digest in profile.get("reference_sha256", {}).items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
            errors.append(f"calibration reference hash mismatch {name}")
    closed_phases = {
        "source_close",
        "source_lift",
        "source_grasp_hold",
        "detector_approach",
        "detector_insert",
    }
    for record in records:
        filename = directory / record["context_file"]
        if (
            hashlib.sha256(filename.read_bytes()).hexdigest()
            != record["context_sha256"]
        ):
            errors.append(f"camera input hash mismatch {record['index']}")
        patch = cv2.imread(str(filename))
        if patch is None or patch.shape != (y1 - y0, x1 - x0, 3):
            errors.append(f"missing camera pixels {record['index']}")
            continue
        image[y0:y1, x0:x1] = patch
        observation = classifier.classify(image)
        if observation["state"] != record["observation"]["state"]:
            errors.append(f"lamp classification mismatch {record['index']}")
        t = record["time_s"]
        i = int(np.argmin(np.abs(trace["time"] - t)))
        if abs(trace["time"][i] - t) > 1e-6:
            errors.append(f"no matching physical frame {record['index']}")
        data.qpos[:] = trace["qpos_all"][i]
        data.qvel[:] = trace["qvel_all"][i]
        mujoco.mj_forward(model, data)
        mechanics = {
            "cycle_id": gate.cycle_id,
            "monotonic_s": t,
            "seated": observation["visible"]
            and observation["state"] == "green",
            "released": bool(
                record["phase"] not in closed_phases
                and data.qpos[jq[si]] < 0.82
            ),
            "source_arm_clear": bool(
                np.linalg.norm(
                    data.site_xpos[source_site] - [0.015, -0.05, 0.0403313171]
                )
                >= 0.15
            ),
        }
        state = gate.update(observation, record["frame_id"], t, mechanics)
        if state["visual_green_confirmed"]:
            confirmed_times.append(t)
        if state["handoff_ready"]:
            handoff_ready_indices.add(record["index"])
        for key in ("visual_green_confirmed", "handoff_ready"):
            if state[key] != record["gate"][key]:
                errors.append(f"{key} decision mismatch {record['index']}")
    authorized = report["visual_handoff_authorized"]
    permission_valid = False
    if authorized is not None:
        index = authorized["visual_record_index"]
        permission_valid = (
            index in handoff_ready_indices
            and 0 <= authorized["time_s"] - records[index]["time_s"] <= 0.25
        )
    started_destination = bool(np.any(trace["phase"] == "destination_approach"))
    no_oracle_bypass = not started_destination or permission_valid
    physical, _ = audit_usb_cycle.audit(directory)
    if (directory / "support_impulses.npz").exists():
        # Independent vectorized impulse-window check, retaining the original
        # raw instantaneous force trace for diagnosing sampling aliasing.
        with np.load(directory / "support_impulses.npz") as a:
            support = {k: a[k] for k in a.files}
        times = trace["time"]
        joint = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, "usb_0_free"
        )
        q = int(model.jnt_qposadr[joint])
        position = trace["qpos_all"][:, q : q + 3]
        rotation = spatial_transform.Rotation.from_quat(
            trace["qpos_all"][:, q + 3 : q + 7][:, [1, 2, 3, 0]]
        ).as_matrix()
        window = 0.1
        cutoff = times - window
        force = np.column_stack(
            [
                (
                    np.interp(
                        times,
                        support["time"],
                        support["cumulative_impulse_Ns"][:, i],
                    )
                    - np.interp(
                        cutoff,
                        support["time"],
                        support["cumulative_impulse_Ns"][:, i],
                    )
                )
                / window
                for i in range(3)
            ]
        )
        old_position = np.column_stack(
            [np.interp(cutoff, times, position[:, i]) for i in range(3)]
        )
        velocity = np.linalg.norm(position - old_position, axis=1) / window
        old_indices = np.clip(
            np.searchsorted(times, cutoff, side="left"), 0, len(times) - 1
        )
        angular = (
            spatial_transform.Rotation.from_matrix(
                np.transpose(rotation[old_indices], (0, 2, 1)) @ rotation
            ).magnitude()
            / window
        )
        free = np.max(trace["finger_normals_N"], axis=(1, 2)) < 0.01
        target = np.array(report["trays_world_pose"]["output"])
        row, col = report["source_slot_zero_based"]
        output = (
            target[:3, :3] @ [-0.051 + 0.034 * col, 0.05 - 0.05 * row, 0.0213]
            + target[:3, 3]
        )

        def qualify(
            center: np.ndarray, rot: np.ndarray, idx: np.ndarray
        ) -> np.ndarray:
            """Qualify.

            Args:
                center: Center for this operation.
                rot: Rot for this operation.
                idx: Idx for this operation.

            Returns:
                Computed coordinates or samples in the established frame
                convention.
            """
            error = (position - center) @ rot
            angle = spatial_transform.Rotation.from_matrix(
                rot.T @ rotation
            ).magnitude()
            return (
                (times >= times[0] + window - 1e-8)
                & free
                & (np.max(np.abs(error[:, :2]), axis=1) < 0.0005)
                & (np.abs(error[:, 2]) < 0.0006)
                & (angle < np.deg2rad(3))
                & (velocity < 0.004)
                & (angular < 0.15)
                & (force[:, idx] > 0.015)
            )

        det = qualify(np.array([0.015, -0.05, 0.0403313171]), np.eye(3), 1)
        out = qualify(output, target[:3, :3], 2)
        first_green = np.flatnonzero(trace["detector_indicator"] == 1)
        first_green = int(first_green[0]) if len(first_green) else None
        green_valid = (
            first_green is not None
            and audit_usb_cycle.duration(
                det[: first_green + 1], times[: first_green + 1]
            )
            >= 0.8 - 1e-6
        )
        physical.update(
            detector_released_supported_dwell_s=audit_usb_cycle.duration(
                det, times
            ),
            output_released_supported_dwell_s=audit_usb_cycle.duration(
                out, times
            ),
            green_after_valid_dwell=bool(green_valid),
            support_observation=(
                "Every-step contact impulse / 100 ms, finite-window stability"
            ),
        )
        physical["pass"] = bool(
            physical["source_bilateral_contact_lift"]
            and physical["destination_bilateral_contact_lift"]
            and physical["detector_released_supported_dwell_s"] >= 0.8 - 1e-6
            and physical["output_released_supported_dwell_s"] >= 1.5 - 1e-6
            and physical["green_after_valid_dwell"]
            and physical["same_slot"]
            and physical["payload_trace_agreement_m"] < 1e-9
            and physical["max_unintended_robot_contact_N"] <= 10
            and not any(physical["numerical_warnings"])
        )
        usb_cycle.save(
            directory / "independent_physical_window_audit.json", physical
        )
        usb_cycle.save(directory / "independent_audit.json", physical)
    result = {
        "RGB_evidence_frames": len(records),
        "audit_errors": errors,
        "first_visual_green_confirmation_s": min(confirmed_times)
        if confirmed_times
        else None,
        "handoff_authorization_valid": bool(permission_valid),
        "destination_motion_started": started_destination,
        "no_visual_gate_bypass": bool(no_oracle_bypass),
        "physical_cycle_audit_pass": physical["pass"],
        "same_output_slot": physical["same_slot"],
        "final_position_error_mm": physical["final_position_error_mm"],
        "fault_injection": report["visual_fault_injection"],
        "host_cameras_used": False,
        "real_trial": False,
    }
    result["pass"] = bool(
        not errors
        and permission_valid
        and no_oracle_bypass
        and physical["pass"]
    )
    if report["visual_fault_injection"] != "none":
        parked = trace["time"] >= 4.0
        destination_si = usb_cycle.SIDES.index(
            usb_cycle.ROLE["destination_arm"]
        )
        actual = trace["qpos_all"][
            :, aq[7 * destination_si : 7 * destination_si + 7]
        ][parked]
        drift = float(np.degrees(np.abs(actual - actual[0])).max())
        result["destination_parked_joint_drift_deg"] = drift
        result["expected_rejection_verified"] = bool(
            not errors
            and not started_destination
            and authorized is None
            and no_oracle_bypass
            and drift < 0.5
            and "Visual handoff refused" in (report["failure"] or "")
        )
    usb_cycle.save(directory / "independent_visual_audit.json", result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """Run the module command line interface.

    Args:
        argv: Command arguments; None reads the process command line.

    Returns:
        Process exit status; zero indicates success.
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--directory", type=Path, default=visual_cycle.OUT / "development_0000"
    )
    p.add_argument("--all", action="store_true")
    a = p.parse_args()
    directories = (
        sorted(visual_cycle.OUT.glob("heldout_*/report.json"))
        if a.all
        else [a.directory / "report.json"]
    )
    results = []
    for path in directories:
        result = audit(path.parent)
        result["directory"] = str(path.parent)
        results.append(result)
    if a.all:
        usb_cycle.save(
            visual_cycle.OUT / "independent_heldout_summary.json",
            {
                "passes": sum(r["pass"] for r in results),
                "trials": len(results),
                "results": results,
                "scope": (
                    "Virtual-camera lamp feedback only; object/fixture "
                    "planning poses remain exact simulator poses."
                ),
            },
        )
    print(json.dumps(results, ensure_ascii=False, indent=2))
    ok = bool(results) and all(
        r["pass"] or r.get("expected_rejection_verified", False)
        for r in results
    )
    raise SystemExit(0 if ok else 1)

    return 0


if __name__ == "__main__":
    sys.exit(main())
