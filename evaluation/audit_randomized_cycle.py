"""Audit fixed-count batch transfers from saved physics and camera pixels."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import mujoco
import numpy as np
from scipy.spatial import transform

from evaluation import audit_usb_cycle
from perception import detector_vision
from replay import replay_capture
from simulation import randomized_cycle
from simulation import shared_workspace
from simulation import usb_cycle


def _target(tray: np.ndarray, slot: list[int]) -> np.ndarray:
    """Compute the expected physical USB pose at a paired tray slot."""
    row, column = slot
    return tray @ usb_cycle.pose(
        [-0.051 + 0.034 * column, 0.05 - 0.05 * row, 0.0213])


def _audit_workspace(
    report: dict[str, Any],
    trace: dict[str, np.ndarray],
    model: mujoco.MjModel,
) -> dict[str, Any]:
    """Reconstruct shared-zone clearance and reservation order from physics."""
    source = usb_cycle.ROLE["source_arm"]
    destination = usb_cycle.ROLE["destination_arm"]
    source_phases = {
        "source_approach",
        "source_descend",
        "source_close",
        "source_lift",
        "source_grasp_hold",
        "detector_approach",
        "detector_insert",
        "detector_release",
        "source_withdraw",
        "source_clear_shared_space",
        "inspection_dwell",
    }
    destination_phases = {
        "destination_approach",
        "destination_descend",
        "destination_close",
        "detector_extract",
        "destination_grasp_hold",
        "output_approach",
        "output_insert",
        "output_release",
        "destination_withdraw",
        "destination_clear",
        "output_stability",
    }
    required: dict[int, set[str]] = {}
    for index, phase in enumerate(trace["phase"]):
        opposite = (destination if phase in source_phases else
                    source if phase in destination_phases else None)
        if opposite is not None:
            required.setdefault(index, set()).add(opposite)
    errors = []
    owner = None
    payload = None
    acquired = []
    released = []
    previous_time = -1.0
    events = report.get("shared_workspace_events", [])
    if "shared_workspace" in report:
        if report["shared_workspace"] != shared_workspace.specification():
            errors.append("Shared workspace specification changed")
        for event in events:
            now = event["time_s"]
            side = event["owner"]
            if now < previous_time or side not in (source, destination):
                errors.append("Invalid shared workspace event order")
                break
            previous_time = now
            if event["event"] == "shared_workspace_acquired":
                if owner is not None:
                    errors.append("Two arms reserved the shared workspace")
                owner, payload = side, event["usb_id"]
                acquired.append((side, payload))
                start = event["clear_since_s"]
                frames = np.flatnonzero((trace["time"] >= start - 1e-7) &
                                        (trace["time"] <= now + 1e-7))
                if (now - start < shared_workspace.CLEAR_STABLE_S - 1e-7 or
                        not len(frames) or
                        trace["time"][frames[0]] > start + 1e-7 or
                        trace["time"][frames[-1]] < now - 1e-7):
                    errors.append("Missing stable clearance before entry")
                opposite = destination if side == source else source
                for frame in frames:
                    required.setdefault(int(frame), set()).add(opposite)
            elif event["event"] == "shared_workspace_released":
                if (owner, payload) != (side, event["usb_id"]):
                    errors.append("Shared workspace released by wrong owner")
                released.append((side, event["usb_id"]))
                nearest = int(np.argmin(np.abs(trace["time"] - now)))
                if abs(float(trace["time"][nearest]) - now) > 1e-7:
                    errors.append("Missing physical workspace exit frame")
                required.setdefault(nearest, set()).add(side)
                owner, payload = None, None
            else:
                errors.append("Shared workspace violation recorded")
        expected = []
        for transfer in report["transfers"]:
            if transfer["initial_location"] == "source":
                expected.append((source, transfer["usb_id"]))
            expected.append((destination, transfer["usb_id"]))
        if owner is not None or acquired != expected or released != expected:
            errors.append("Shared workspace reservation sequence incomplete")
    monitor = shared_workspace.SharedWorkspace(model)
    data = mujoco.MjData(model)
    minimum = {source: None, destination: None}
    for frame, sides in required.items():
        data.qpos[:] = trace["qpos_all"][frame]
        data.time = float(trace["time"][frame])
        mujoco.mj_forward(model, data)
        for side in sides:
            measurement = monitor.measure(data, side)
            value = measurement["clearance_m"]
            if minimum[side] is None or value < minimum[side]:
                minimum[side] = value
            if not measurement["clear"] and len(errors) < 20:
                errors.append(
                    f"{side} occupied shared workspace at {data.time:.3f} s")
    return {
        "pass": not errors,
        "errors": errors,
        "checked_physical_frames": len(required),
        "reservation_log_present": "shared_workspace" in report,
        "completed_reservations": len(released),
        "minimum_required_arm_clearance_m": minimum,
    }


def audit(directory: Path) -> dict[str, Any]:
    """Recompute inventory, RGB permits, contact holds and all final slots.

    Args:
        directory: Completed or interrupted randomized GaP task directory.

    Returns:
        Independent findings and an overall pass flag.
    """
    report = json.loads((directory / "report.json").read_text())
    profile = json.loads((directory / "vision_profile.json").read_text())
    records = json.loads((directory / "vision_records.json").read_text())
    episode = json.loads((directory / "episode.json").read_text())
    model = mujoco.MjModel.from_xml_path(str(directory / "scene.xml"))
    data = mujoco.MjData(model)
    with np.load(directory / "trace.npz") as archive:
        trace = {key: archive[key] for key in archive.files}
    with np.load(directory / "support_impulses.npz") as archive:
        support = {key: archive[key] for key in archive.files}
    workspace_check = _audit_workspace(report, trace, model)
    errors = []
    if hashlib.sha256(
        (directory /
         "scene.xml").read_bytes()).hexdigest() != (report["scene_sha256"]):
        errors.append("Saved scene hash mismatch")
    baseline = mujoco.MjModel.from_xml_path(str(usb_cycle.OUT / "model.xml"))
    lighting = episode["lighting"]
    tint = np.array(lighting["white_balance_gain"])
    directions = baseline.light_dir + lighting["light_direction_delta"]
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    for field, expected in {
            "light_ambient":
                baseline.light_ambient * lighting["ambient_gain"] * tint,
            "light_diffuse":
                baseline.light_diffuse * lighting["direct_gain"] * tint,
            "light_specular":
                baseline.light_specular * lighting["specular_gain"],
            "light_pos":
                baseline.light_pos + lighting["light_position_delta"],
            "light_dir":
                directions,
    }.items():
        if not np.allclose(getattr(model, field), expected, atol=1e-6):
            errors.append(f"Serialized physical lighting mismatch: {field}")
    if not np.all(model.light_castshadow == lighting["shadows"]):
        errors.append("Serialized shadow settings mismatch")
    count = randomized_cycle.USB_COUNT
    names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, index)
        for index in range(model.nbody)
    ]
    bodies = [
        index for index, name in enumerate(names)
        if name in {f"usb_{usb}" for usb in range(count)}
    ]
    if len(bodies) != count:
        errors.append("Physical model does not contain exactly 12 USB bodies")
    initial = episode["placements"]
    if (len(initial) != count or {item["body"] for item in initial}
            != {f"usb_{index}" for index in range(count)} or
            any(item["slot"] != [index // 4, index % 4]
                for index, item in enumerate(initial)) or
            sum(item["fixture"] == "detector" for item in initial) > 1):
        errors.append(
            "Initial USB identities or paired-slot assignment invalid")
    output = np.array(report["trays_world_pose"]["output"])
    source = np.array(report["trays_world_pose"]["source"])
    positions, rotations, velocities = [], [], []
    for index in range(count):
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT,
                                  f"usb_{index}_free")
        qpos = int(model.jnt_qposadr[joint])
        dof = int(model.jnt_dofadr[joint])
        positions.append(trace["qpos_all"][:, qpos:qpos + 3])
        rotations.append(
            transform.Rotation.from_quat(
                trace["qpos_all"][:,
                                  qpos + 3:qpos + 7][:,
                                                     [1, 2, 3, 0]]).as_matrix())
        velocities.append(trace["qvel_all"][:, dof:dof + 6])
        item = initial[index]
        expected = (usb_cycle.pose([0.015, -0.05, 0.0403313171])
                    if item["fixture"] == "detector" else _target(
                        source if item["fixture"] == "source" else output,
                        item["slot"],
                    ))
        if np.linalg.norm(positions[-1][0] - expected[:3, 3]) > 0.001:
            errors.append(
                f"Initial physical position disagrees for usb_{index}")
        if (not np.isfinite(positions[-1]).all() or
                np.any(positions[-1][:, 2] < -0.01)):
            errors.append(f"USB left the tabletop or became invalid: {index}")
    positions = np.stack(positions, axis=1)
    rotations = np.stack(rotations, axis=1)
    velocities = np.stack(velocities, axis=1)
    active = trace["active_usb_index"]
    agreement = float(
        np.max(
            np.abs(positions[np.arange(len(active)), active] -
                   trace["usb_pose"][:, :3, 3])))
    if agreement > 1e-9:
        errors.append("Recorded active pose differs from physical free joints")
    for entry in report["inventory_history"]:
        placements = entry["placements"]
        counts = {
            location: sum(item["fixture"] == location for item in placements)
            for location in ("source", "output", "detector", "source_arm",
                             "destination_arm")
        }
        if (len(placements) != count or placements != [{
                **old, "fixture": new["fixture"]
        } for old, new in zip(initial, placements)] or
                counts != entry["counts"] or sum(counts.values()) != count or
                counts["detector"] > 1):
            errors.append("Inventory identity or conservation changed")
            break
    classifier = detector_vision.LampClassifier(profile)
    for filename, digest in profile["reference_sha256"].items():
        if hashlib.sha256(Path(filename).read_bytes()).hexdigest() != digest:
            errors.append("Calibration image hash mismatch")
    transfers = report["transfers"]
    cycles = {item["cycle_id"]: item for item in transfers}
    gates = {}
    permitted = set()
    source_arm = usb_cycle.ROLE["source_arm"]
    source_side = usb_cycle.SIDES.index(source_arm)
    _, _, _, jaws, _ = replay_capture.indices(model)
    source_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE,
                                    source_arm + "_cycle_grasp")
    x0, y0, x1, y1 = profile["context_roi_xyxy"]
    width, height = profile["image_wh"]
    image = np.zeros((height, width, 3), np.uint8)
    for record in records:
        filename = directory / record["context_file"]
        if hashlib.sha256(filename.read_bytes()).hexdigest() != (
                record["context_sha256"]):
            errors.append(f"Camera hash mismatch at frame {record['index']}")
        patch = cv2.imread(str(filename))
        if patch is None or patch.shape != (y1 - y0, x1 - x0, 3):
            errors.append(f"Missing camera patch {record['index']}")
            continue
        image[y0:y1, x0:x1] = patch
        observation = classifier.classify(image)
        if observation["state"] != record["observation"]["state"]:
            errors.append(f"RGB classification mismatch {record['index']}")
        cycle_id = record["gate"]["cycle_id"]
        transfer = cycles.get(cycle_id)
        if transfer is None:
            continue
        usb = int(transfer["usb_id"].split("_")[1])
        if cycle_id not in gates:
            resume = (initial[usb]["fixture"] == "detector" and
                      transfer is transfers[0] and
                      transfer["initial_location"] == "detector")
            gate = detector_vision.VisualHandoffGate(
                profile["off_stable_s"],
                profile["green_stable_s"],
                profile["maximum_frame_age_s"],
                profile["confirmation_timeout_s"],
            )
            gate.arm(
                cycle_id,
                transfer["slot"],
                transfer["usb_id"],
                transfer["started_s"],
                initial_detector_resume=resume,
            )
            gates[cycle_id] = gate
            if transfer["initial_detector_resume"] != resume:
                errors.append("Unexpected initial-green resume authorization")
        matching = np.flatnonzero(active == usb)
        frame = int(matching[np.argmin(
            np.abs(trace["time"][matching] - record["time_s"]))])
        if abs(trace["time"][frame] - record["time_s"]) > 1e-6:
            errors.append(f"No physical frame for RGB {record['index']}")
        data.qpos[:] = trace["qpos_all"][frame]
        data.qvel[:] = trace["qvel_all"][frame]
        mujoco.mj_forward(model, data)
        mechanics = {
            "cycle_id":
                cycle_id,
            "monotonic_s":
                record["time_s"],
            "seated":
                observation["visible"] and observation["state"] == "green",
            "released":
                bool(data.qpos[jaws[source_side]] < 0.82),
            "source_arm_clear":
                bool(
                    np.linalg.norm(data.site_xpos[source_site] -
                                   [0.015, -0.05, 0.0403313171]) >= 0.15),
        }
        state = gates[cycle_id].update(observation, record["frame_id"],
                                       record["time_s"], mechanics)
        if state["handoff_ready"]:
            permitted.add(record["index"])
        for key in ("visual_green_confirmed", "handoff_ready"):
            if state[key] != record["gate"][key]:
                errors.append(f"{key} replay mismatch {record['index']}")
    transfer_checks = []
    for transfer in transfers:
        usb = int(transfer["usb_id"].split("_")[1])
        handoff = transfer["handoff"]
        mask = ((active == usb) &
                (trace["time"] >= transfer["started_s"] - 1e-7) &
                (trace["time"] <= transfer["finished_s"] + 1e-7))
        times = trace["time"][mask]
        phases = trace["phase"][mask]
        position = positions[mask, usb]
        rotation = rotations[mask, usb]
        normals = trace["finger_normals_N"][mask]
        support_mask = ((support["active_usb_index"] == usb) &
                        (support["time"] >= transfer["started_s"] - 1e-7) &
                        (support["time"] <= transfer["finished_s"] + 1e-7))
        support_time = support["time"][support_mask]
        means = np.column_stack([
            np.interp(times, support_time,
                      support["support_mean_N"][support_mask, i])
            for i in range(3)
        ])
        linear = np.interp(times, support_time,
                           support["linear_speed_m_s"][support_mask])
        angular = np.interp(times, support_time,
                            support["angular_speed_rad_s"][support_mask])
        free = np.max(normals, axis=(1, 2)) < 0.01

        def hold_time(target: np.ndarray, support_index: int) -> float:
            delta = (position - target[:3, 3]) @ target[:3, :3]
            angle = transform.Rotation.from_matrix(
                target[:3, :3].T @ rotation).magnitude()
            qualified = ((np.max(np.abs(delta[:, :2]), axis=1) < 0.0005) &
                         (np.abs(delta[:, 2]) < 0.0006) &
                         (angle < np.deg2rad(3)) & (linear < 0.004) &
                         (angular < 0.15) & (means[:, support_index] > 0.015) &
                         free)
            return audit_usb_cycle.duration(qualified, times)

        detector_hold = hold_time(usb_cycle.pose([0.015, -0.05, 0.0403313171]),
                                  1)
        output_hold = hold_time(_target(output, transfer["slot"]), 2)
        grasp_ok = True
        arms = [usb_cycle.ROLE["destination_arm"]]
        if transfer["initial_location"] == "source":
            arms.append(source_arm)
        for arm in arms:
            is_source = arm == source_arm
            selected = np.flatnonzero(phases == (
                "source_grasp_hold" if is_source else "destination_grasp_hold"))
            if not len(selected):
                grasp_ok = False
                continue
            last = selected[-1]
            base = (_target(source, transfer["slot"])[2, 3]
                    if is_source else 0.0403313171)
            side = usb_cycle.SIDES.index(arm)
            grasp_ok = grasp_ok and bool(
                np.min(normals[last, side]) >= 0.02 and
                position[last, 2] - base >= 0.035)
        destination = np.flatnonzero(phases == "destination_approach")
        permit = (handoff["visual_record_index"] in permitted and
                  len(destination) > 0 and
                  times[destination[0]] >= handoff["time_s"] - 1e-7 and
                  0 <= handoff["time_s"] -
                  records[handoff["visual_record_index"]]["time_s"] <= 0.25)
        check = {
            "usb_id": transfer["usb_id"],
            "slot": transfer["slot"],
            "initial_location": transfer["initial_location"],
            "visual_permit_valid": bool(permit),
            "physical_grasps_verified": grasp_ok,
            "detector_released_supported_s": detector_hold,
            "output_released_supported_s": output_hold,
        }
        check["pass"] = bool(permit and grasp_ok and
                             detector_hold >= 0.8 - 1e-6 and
                             output_hold >= 1.5 - 1e-6)
        transfer_checks.append(check)
    final_time = support["final_support_time"]
    final_checks = []
    if len(final_time) < 2 or final_time[-1] - final_time[0] < 0.39:
        errors.append("Missing final per-USB physical support probe")
    else:
        impulse = support["final_output_impulse_Ns"]
        forces = (impulse[-1] - impulse[0]) / (final_time[-1] - final_time[0])
        for usb in range(count):
            actual = usb_cycle.pose(positions[-1, usb], rotations[-1, usb])
            target = _target(output, initial[usb]["slot"])
            passed = usb_cycle.UsbCycleEnv.seated(
                actual,
                target,
                float(np.linalg.norm(velocities[-1, usb, :3])),
                float(np.linalg.norm(velocities[-1, usb, 3:])),
                float(forces[usb]),
            )
            final_checks.append({
                "usb_id":
                    f"usb_{usb}",
                "slot":
                    initial[usb]["slot"],
                "position_error_mm":
                    float(np.linalg.norm(actual[:3, 3] - target[:3, 3]) * 1000),
                "support_N":
                    float(forces[usb]),
                "pass":
                    bool(passed),
            })
    expected_ids = {
        item["body"] for item in initial if item["fixture"] != "output"
    }
    completed_ids = {item["usb_id"] for item in transfers}
    if expected_ids != completed_ids or len(transfers) != len(expected_ids):
        errors.append("Pending USBs were skipped or transferred more than once")
    detector_ids = [
        item["body"] for item in initial if item["fixture"] == "detector"
    ]
    if detector_ids and (not transfers or
                         transfers[0]["usb_id"] != detector_ids[0]):
        errors.append("The initial detector occupant was not processed first")
    welded = any(
        int(model.eq_type[index]) == int(mujoco.mjtEq.mjEQ_WELD) and
        (int(model.eq_obj1id[index]) in bodies or
         int(model.eq_obj2id[index]) in bodies) for index in range(model.neq))
    result = {
        "schema":
            "randomized_usb_independent_audit_v1",
        "errors":
            errors,
        "physical_usb_count":
            len(bodies),
        "completed_transfers":
            len(transfers),
        "initial_detector_processed_first":
            not detector_ids or
            (bool(transfers) and transfers[0]["usb_id"] == detector_ids[0]),
        "transfer_checks":
            transfer_checks,
        "final_slot_checks":
            final_checks,
        "shared_workspace_check":
            workspace_check,
        "active_pose_agreement_m":
            agreement,
        "host_cameras_used":
            False,
        "real_trial":
            False,
    }
    result["pass"] = bool(not errors and workspace_check["pass"] and
                          all(item["pass"] for item in transfer_checks) and
                          len(final_checks) == count and
                          all(item["pass"] for item in final_checks) and
                          float(trace["forbidden_force_N"].max()) <= 10 and
                          not any(report["numerical_warnings"]) and
                          not welded and
                          report["payload_pose_writes_after_reset"] == 0 and
                          not report["payload_external_force"] and
                          report["gap_execution"]["success"])
    usb_cycle.save(directory / "independent_batch_audit.json", result)
    return result
