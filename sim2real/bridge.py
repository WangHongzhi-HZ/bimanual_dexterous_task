#!/home/ym-gpu-3/miniforge3/bin/python
"""Export explicit TCP references and read robot state without motion."""

from __future__ import annotations

import argparse
import csv
import ctypes
import dataclasses
import hashlib
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.spatial import transform as spatial_transform

from kinematics import tcp_frames
from sim2real import realman
from sim2real import tool_frames
from simulation import usb_cycle

HARDWARE = tool_frames.HARDWARE


def json_safe(value: object) -> object:
    """The SDK returns ctypes float arrays in the force telemetry.

    dictionary.

    Args:
        value: Value for this operation.

    Returns:
        Computed result with the existing schema and coordinate conventions.
    """
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, ctypes.Array, np.ndarray)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, ctypes._SimpleCData):
        return value.value
    return value


def prepare(
    directory: Path,
    tcp_frame: str = "controller",
    output: Path | None = None,
    config: Path = HARDWARE,
) -> None:
    """Export offline arm references with explicit TCP conventions.

    Args:
        directory: Directory containing the scene, trace, and acceptance
            report.
        tcp_frame: Named controller TCP by default, or recorded/model grasp.
        output: Optional isolated output path; None uses the established
            default.
        config: Readback-backed hardware configuration for controller TCP.

    Raises:
        ValueError: Input values violate the required conventions.
    """
    if tcp_frame not in ("recorded", "grasp", "controller"):
        raise ValueError("TCP frame must be recorded, grasp or controller")
    controller: dict[str, Any] | None = None
    controller_matrices: dict[str, np.ndarray] = {}
    if tcp_frame == "controller":
        controller, controller_matrices = tool_frames.controller_transforms(
            config
        )
    report = json.loads((directory / "report.json").read_text())
    if not report["success"]:
        raise ValueError(
            "Only a successful physical cycle can supply a reference"
        )
    with np.load(directory / "trace.npz") as a:
        trace = {k: a[k] for k in a.files}
    batch = report.get("schema") == "usb_randomized_batch_v1"
    slots = {}
    if batch:
        if "active_usb_index" not in trace:
            raise ValueError("Batch export requires per-frame USB identities")
        slots = {
            item["body"]: item["slot"]
            for item in report["randomized_episode"]["placements"]
        }
    physics_model = mujoco.MjModel.from_xml_path(str(directory / "scene.xml"))
    physics_state = mujoco.MjData(physics_model)
    frames = tcp_frames.definitions(directory / "scene.xml")
    path = output or directory / (
        "cartesian_reference.offline.jsonl"
        if tcp_frame == "recorded"
        else f"cartesian_reference.{tcp_frame}.offline.jsonl"
    )
    path.parent.mkdir(parents=True, exist_ok=True)

    def describe(tcp: np.ndarray) -> dict[str, Any]:
        """Describe.

        Args:
            tcp: Tcp for this operation.

        Returns:
            Computed result with the existing schema and coordinate
            conventions.
        """
        rotation = spatial_transform.Rotation.from_matrix(tcp[:3, :3])
        return {
            "tcp_position_base_m": tcp[:3, 3].tolist(),
            "tcp_quaternion_xyzw": rotation.as_quat().tolist(),
            "tcp_euler_extrinsic_xyz_rad": rotation.as_euler("xyz").tolist(),
        }

    source_closed = destination_closed = False
    with path.open("w") as f:
        for i, t in enumerate(trace["time"]):
            physics_state.qpos[:] = trace["qpos_all"][i]
            mujoco.mj_forward(physics_model, physics_state)
            phase = str(trace["phase"][i])
            if phase == "source_close":
                source_closed = True
            if phase == "detector_release":
                source_closed = False
            if phase == "destination_close":
                destination_closed = True
            if phase == "output_release":
                destination_closed = False
            usb_id = (
                f"usb_{int(trace['active_usb_index'][i])}"
                if batch else report.get("usb_id", "usb_0")
            )
            if batch and usb_id not in slots:
                raise ValueError(f"Unknown active USB identity: {usb_id}")
            row = {
                "time_s": float(t),
                "phase": phase,
                "usb_id": usb_id,
                "source_slot": (
                    slots[usb_id] if batch
                    else report["source_slot_zero_based"]
                ),
                "arms": {},
            }
            for role, side in usb_cycle.ROLE.items():
                base = mujoco.mj_name2id(
                    physics_model, mujoco.mjtObj.mjOBJ_BODY, side + "_base"
                )
                rb = physics_state.xmat[base].reshape(3, 3)
                poses = {}
                for key, suffix in (
                    ("recorded", "recorded_tcp"),
                    ("grasp", "cycle_grasp"),
                ):
                    site = mujoco.mj_name2id(
                        physics_model,
                        mujoco.mjtObj.mjOBJ_SITE,
                        side + "_" + suffix,
                    )
                    if site < 0:
                        raise ValueError(f"Missing {side}_{suffix}")
                    poses[key] = usb_cycle.pose(
                        rb.T
                        @ (
                            physics_state.site_xpos[site]
                            - physics_state.xpos[base]
                        ),
                        rb.T @ physics_state.site_xmat[site].reshape(3, 3),
                    )
                if not np.allclose(
                    poses["recorded"]
                    @ frames[side]["T_recorded_tcp_grasp_tcp"],
                    poses["grasp"],
                    rtol=0,
                    atol=1e-8,
                ):
                    raise ValueError(
                        ("TCP conversion disagrees with independent scene FK")
                    )
                label = (
                    "recorded_100mm" if tcp_frame == "recorded"
                    else "grasp_approximately_211mm"
                )
                if controller is not None:
                    poses["controller"] = (
                        poses["grasp"]
                        @ np.linalg.inv(
                            np.asarray(frames[side]["T_flange_grasp_tcp"])
                        )
                        @ controller_matrices[role]
                    )
                    if controller.get("calibration_sources"):
                        world_model_base = usb_cycle.pose(
                            physics_state.xpos[base], rb
                        )
                        world_real_base = np.asarray(
                            controller["arms"][role]["T_world_real_base"]
                        )
                        poses["controller"] = (
                            np.linalg.inv(world_real_base)
                            @ world_model_base
                            @ poses["controller"]
                        )
                    label = "controller:" + controller["arms"][role][
                        "tool_frame_name"
                    ]
                row["arms"][role] = {
                    "model_arm": side,
                    **describe(poses[tcp_frame]),
                    "tcp_frame": label,
                    "recorded_tcp": describe(poses["recorded"]),
                    "grasp_tcp": describe(poses["grasp"]),
                    "gripper_intent": "close"
                    if (
                        source_closed
                        if role == "source_arm"
                        else destination_closed
                    )
                    else "open",
                }
                if controller is not None:
                    arm = controller["arms"][role]
                    row["arms"][role].update(
                        {
                            "controller_ip": arm["ip"],
                            "expected_tool_frame": arm["tool_frame_name"],
                            "active_tool_frame_readback": (
                                arm["active_tool_frame_name"]
                            ),
                            "expected_tool_was_active_at_readback": (
                                arm["active_tool_matches_expected"]
                            ),
                            "selected_pose_base_frame": (
                                "real_base_from_supplied_calibration"
                                if controller.get("calibration_sources")
                                else "model_arm_base"
                            ),
                        }
                    )
            f.write(json.dumps(row) + "\n")
    package = {
        "kind": "offline_simulation_reference",
        "hardware_commands_sent": 0,
        "reference": str(path),
        "reference_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "scene_sha256": hashlib.sha256(
            (directory / "scene.xml").read_bytes()
        ).hexdigest(),
        "hardware_trial_completed": False,
        "reference_semantics": (
            "Recorded and grasp poses remain in each model arm base; "
            "50 Hz. Selected controller poses use the supplied real-base "
            "calibration when loaded, otherwise the model arm base. "
            "Default selected pose uses the configured controller TCP. "
            "The simulation grasp TCP and original recorded TCP are unchanged."
        ),
        "selected_tcp_frame": tcp_frame,
        "tcp_frame_conversion": tcp_frames.conversion_manifest(
            frames, directory / "scene.xml"
        ),
        "controller_tcp_setting_changed": False,
        "controller_reference": (
            {
                "configuration": str(config.resolve()),
                "configuration_sha256": hashlib.sha256(
                    config.read_bytes()
                ).hexdigest(),
                "tool_alignment": controller["tool_alignment"],
                "tools": {
                    role: {
                        "name": arm["tool_frame_name"],
                        "T_flange_tcp": (arm["T_real_flange_controller_tcp"]),
                    }
                    for role, arm in controller["arms"].items()
                },
                "calibration_sources": controller.get("calibration_sources"),
                "real_base_calibration_loaded": bool(
                    controller.get("calibration_sources")
                ),
                "real_base_alignment_verified": False,
            }
            if controller is not None
            else None
        ),
        "joint_posture": (
            "Simulation IK redundancy is not measured real "
            "joint posture; no joint command export."
        ),
        "requires": [
            (
                "Verify physical source/destination arm role "
                "mapping and network endpoints"
            ),
            (
                "Confirm the supplied base, TCP and task-camera "
                "calibration applies to the current installation"
            ),
            (
                "Register the actual trays, USB and detector; "
                "simulation uses exact poses"
            ),
            (
                "Measure gripping force, jaw aperture and loaded "
                "slip; current friction/inertia are nominal"
            ),
            (
                "Use the task camera's visible OFF-to-GREEN "
                "transition with fresh mechanical evidence and the "
                "shared-space interlock"
            ),
            (
                "Execute through the existing real controller with "
                "real feedback and record an actual trial"
            ),
        ],
        "known_interface_candidate": (
            "/mnt/nas/personal/hongzhi/ICML26-BehaviorVLA/"
            "examples/realman/device/arm_controller/RealMan.py"
        ),
        "known_interface_status": (
            (
                "Read-only dual-arm SDK state query succeeded; "
                "motion and task execution untested"
            )
            if (usb_cycle.OUT / "real_state_snapshot.json").exists()
            else ("Read from local files; not connected or tested on hardware")
        ),
        "real_readonly_snapshot": str(
            usb_cycle.OUT / "real_state_snapshot.json"
        )
        if (usb_cycle.OUT / "real_state_snapshot.json").exists()
        else None,
        "historical_endpoint_config": str(
            usb_cycle.ROOT
            / ("configs/usb_cycle_hardware.capture_20261118.json")
        ),
        "detector_signal": {
            "user_reported_trigger": (
                "Visual judgement: inserted USB lights the "
                "station; empty station is unlit"
            ),
            "event_adapter": "perception.detector_vision",
            "configuration": str(
                usb_cycle.ROOT / "configs/detector_vision.json"
            ),
            "requires_usb_enumeration": False,
            "input_source": (
                "User-provided task dataset RGB; connected host "
                "cameras are excluded"
            ),
            "pressure_sensor_verified": False,
            "simulated_feedback_adapter": ("simulation.visual_cycle"),
            "simulated_feedback_results": str(usb_cycle.OUT / "visual_loop/v2"),
            "scope": (
                "Recorded RGB recognition and MuJoCo "
                "virtual-camera handoff feedback are available; no "
                "host camera or real motion executor is connected."
            ),
        },
    }
    readiness = (
        path.with_suffix(".readiness.json")
        if output
        else directory
        / (
            "sim2real_readiness.json"
            if tcp_frame == "recorded"
            else f"sim2real_readiness.{tcp_frame}.json"
        )
    )
    usb_cycle.save(readiness, package)
    print(json.dumps(package, ensure_ascii=False, indent=2))


def fit_frame(path: Path, output: Path | None) -> None:
    """Rigid registration from measured paired landmarks, with explicit.

    held-out.

    rows.

    Args:
        path: Input or output path for this operation.
        output: Optional isolated output path; None uses the established
            default.

    Raises:
        ValueError: Input values violate the required conventions.
    """
    with path.open() as f:
        rows = list(csv.DictReader(f))
    world = np.array(
        [[float(r["world_" + k + "_m"]) for k in "xyz"] for r in rows]
    )
    base = np.array(
        [[float(r["base_" + k + "_m"]) for k in "xyz"] for r in rows]
    )
    train = np.array([r["split"] == "train" for r in rows])
    heldout = np.array([r["split"] == "heldout" for r in rows])
    if train.sum() < 4 or heldout.sum() < 3 or not np.all(train | heldout):
        raise ValueError(
            (
                "Need >=4 train and >=3 independent heldout points "
                "with explicit split"
            )
        )
    if not np.isfinite(np.r_[world, base]).all():
        raise ValueError("Nonfinite measurement")
    a, b = base[train], world[train]
    ac, bc = a - a.mean(0), b - b.mean(0)
    if np.linalg.matrix_rank(ac, tol=0.001) < 2:
        raise ValueError("Landmarks must span a surface, not a line")
    u, s, vh = np.linalg.svd(ac.T @ bc)
    rotation = vh.T @ np.diag([1.0, 1.0, np.linalg.det(vh.T @ u.T)]) @ u.T
    translation = b.mean(0) - rotation @ a.mean(0)
    error = np.linalg.norm(base @ rotation.T + translation - world, axis=1)
    result = {
        "T_world_base": usb_cycle.pose(translation, rotation).tolist(),
        "train_rmse_mm": float(np.sqrt(np.mean(error[train] ** 2)) * 1000),
        "heldout_rmse_mm": float(np.sqrt(np.mean(error[heldout] ** 2)) * 1000),
        "heldout_max_mm": float(error[heldout].max() * 1000),
        "heldout_rows": np.flatnonzero(heldout).tolist(),
        "point_errors_mm": (error * 1000).tolist(),
        "measurement_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "automatic_install": False,
        "scope": (
            "Measured rigid frame fit only; TCP offset, "
            "compliance, camera registration and contact "
            "parameters must be measured separately."
        ),
    }
    result = json_safe(result)
    usb_cycle.save(output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def read_state(config_path: Path, output: Path | None) -> None:
    """No motion, gripper control, UDP configuration, force zeroing or.

    reset.

    Args:
        config_path: Config path for this operation.
        output: Optional isolated output path; None uses the established
            default.

    Raises:
        ValueError: Input values violate the required conventions.
        RuntimeError: The required task or environment condition is
            unavailable.
    """
    import Robotic_Arm.rm_robot_interface

    config = json.loads(config_path.read_text())
    result = {
        "unix_time_s": time.time(),
        "motion_commands_sent": 0,
        "gripper_commands_sent": 0,
        "controller_settings_changed": False,
        "kind": "read_only_sdk_snapshot",
        "arms": {},
    }
    for role in usb_cycle.ROLE:
        cfg = config["arms"][role]
        if not cfg.get("ip"):
            raise ValueError(f"{role}.ip must be supplied in {config_path}")
    for role in usb_cycle.ROLE:
        cfg = config["arms"][role]
        robot = Robotic_Arm.rm_robot_interface.RoboticArm(
            Robotic_Arm.rm_robot_interface.rm_thread_mode_e.RM_TRIPLE_MODE_E
        )
        handle = robot.rm_create_robot_arm(
            cfg["ip"], int(cfg.get("port", 8080))
        )
        if handle.id < 0:
            raise ConnectionError(f"Cannot connect {role}")
        try:
            code, state = robot.rm_get_current_arm_state()
            if code != 0:
                raise RuntimeError(f"{role} state query failed: {code}")
            grip_code, grip = robot.rm_get_gripper_state()
            feedback = realman.read_gripper_feedback(robot)
            force_code, force = robot.rm_get_force_data()
            result["arms"][role] = {
                "state": state,
                "gripper_return_code": grip_code,
                "gripper": grip,
                "gripper_feedback": dataclasses.asdict(feedback),
                "force_return_code": force_code,
                "force": force,
            }
        finally:
            robot.rm_delete_robot_arm()
    result = json_safe(result)
    usb_cycle.save(output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main(argv: Sequence[str] | None = None) -> int:
    """Run the module command line interface.

    Args:
        argv: Command arguments; None reads the process command line.

    Returns:
        Process exit status; zero indicates success.
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "fit-frame", "read-state"))
    p.add_argument(
        "--directory", type=Path, default=usb_cycle.OUT / "development_0000"
    )
    p.add_argument("--pairs", type=Path)
    p.add_argument("--config", type=Path, default=HARDWARE)
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--tcp-frame",
        choices=("recorded", "grasp", "controller"),
        default="controller",
        help=(
            "Offline export pose: configured controller TCP (default), "
            "recorded 100 mm, or model grasp approximately 211.1 mm. "
            "Simulation TCP is unchanged; export never sends commands."
        ),
    )
    a = p.parse_args()
    if a.command == "prepare":
        prepare(a.directory, a.tcp_frame, a.output, a.config)
    elif a.command == "fit-frame":
        if a.pairs is None:
            p.error("--pairs required")
        fit_frame(a.pairs, a.output or usb_cycle.OUT / "real_frame_fit.json")
    elif a.command == "read-state":
        read_state(
            a.config, a.output or usb_cycle.OUT / "real_state_snapshot.json"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
