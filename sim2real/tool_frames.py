"""Read controller tools and align offline references without actuation."""

from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import json
import zoneinfo
from collections import abc
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import transform

from common import paths
from kinematics import tcp_frames

HARDWARE = paths.CONFIGS_DIR / "usb_cycle_hardware.json"
SNAPSHOT = paths.CALIBRATION_DIR / "real_tools/tool_frames.json"
ROLE_MODELS = {"source_arm": "right", "destination_arm": "left"}


def save_json(path: Path, value: dict[str, Any]) -> None:
    """Atomically save finite JSON without leaving a partial configuration.

    Args:
        path: Destination for the configuration or readback snapshot.
        value: JSON-compatible configuration or controller evidence.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    try:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) +
            "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def pose_matrix(pose: abc.Sequence[float]) -> np.ndarray:
    """Convert a controller pose in meters and XYZ Euler radians to SE(3).

    Args:
        pose: Flange-relative x, y, z, rx, ry, rz from the controller.

    Returns:
        Matrix mapping tool coordinates into flange coordinates.

    Raises:
        ValueError: The pose does not contain six finite numbers.
    """
    values = np.asarray(pose, dtype=float)
    if values.shape != (6,) or not np.isfinite(values).all():
        raise ValueError("A controller tool pose requires six finite values")
    matrix = np.eye(4)
    matrix[:3, :3] = transform.Rotation.from_euler("xyz",
                                                   values[3:]).as_matrix()
    matrix[:3, 3] = values[:3]
    return matrix


def read_tools(config_path: Path, output: Path) -> dict[str, Any]:
    """Query named/current tools and work frames through read-only SDK calls.

    Args:
        config_path: Role-to-IP mapping and expected tool names.
        output: Destination for the controller readback snapshot.

    Returns:
        Successful readbacks for both arms, without changing controller state.

    Raises:
        ValueError: Role, endpoint or expected tool configuration is invalid.
        ConnectionError: A configured controller cannot be reached.
        RuntimeError: A read or connection cleanup fails.
    """
    from Robotic_Arm import rm_robot_interface

    config = json.loads(config_path.read_text())
    for role, model in ROLE_MODELS.items():
        arm = config["arms"][role]
        if (arm.get("model_arm") != model or not arm.get("ip") or
                not arm.get("tool_frame_name") or
                not isinstance(arm.get("port"), int) or
                isinstance(arm["port"], bool) or not 1 <= arm["port"] <= 65535):
            raise ValueError(f"Invalid endpoint or tool configuration: {role}")
    snapshot = {
        "schema":
            "realman_tool_frames_readonly_v1",
        "captured_at":
            datetime.datetime.now(zoneinfo.ZoneInfo("Asia/Shanghai")
                                 ).isoformat(),
        "sdk_source":
            rm_robot_interface.__file__,
        "hardware_control_commands_sent":
            0,
        "tool_frame_switches":
            0,
        "arms": {},
    }
    for role in ROLE_MODELS:
        arm = config["arms"][role]
        robot = rm_robot_interface.RoboticArm(
            rm_robot_interface.rm_thread_mode_e.RM_DUAL_MODE_E)
        handle = robot.rm_create_robot_arm(arm["ip"], arm["port"])
        if handle.id < 0:
            raise ConnectionError(f"Cannot read {role} at {arm['ip']}")
        try:
            available = robot.rm_get_total_tool_frame()
            if available["return_code"] != 0:
                raise RuntimeError(f"{role}: tool list read failed")
            values = {
                "ip": arm["ip"],
                "port": arm["port"],
                "model_arm": arm["model_arm"],
                "requested_tool_frame": arm["tool_frame_name"],
                "available_tools": available,
                "named_tools": {},
            }
            for key, method in (
                ("current_tool", robot.rm_get_current_tool_frame),
                ("current_work_frame", robot.rm_get_current_work_frame),
            ):
                code, frame = method()
                if code != 0:
                    raise RuntimeError(f"{role}: {key} read failed: {code}")
                values[key] = {"return_code": code, "frame": frame}
            names = dict.fromkeys((
                arm["tool_frame_name"],
                values["current_tool"]["frame"]["name"],
            ))
            for name in names:
                code, frame = robot.rm_get_given_tool_frame(name)
                if code != 0:
                    raise RuntimeError(
                        f"{role}: tool {name} read failed: {code}")
                values["named_tools"][name] = frame
            snapshot["arms"][role] = values
        finally:
            code = robot.rm_delete_robot_arm()
            if code != 0:
                raise RuntimeError(f"{role}: disconnect failed: {code}")
    save_json(output, snapshot)
    return snapshot


def controller_transforms(
    config_path: Path,) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Load controller TCP transforms bound to their saved readback evidence.

    Args:
        config_path: Current hardware configuration with snapshot provenance.

    Returns:
        Configuration and flange-to-controller matrices keyed by task role.

    Raises:
        ValueError: Evidence, role binding or a configured transform differs.
    """
    config = json.loads(config_path.read_text())
    if config.get("calibration_sources"):
        from calibration import hardware

        hardware.validate(config)
    evidence = config["tool_alignment"]
    snapshot_path = paths.REPO_ROOT / evidence["snapshot"]
    if hashlib.sha256(snapshot_path.read_bytes()).hexdigest() != (
            evidence["snapshot_sha256"]):
        raise ValueError("Tool readback snapshot hash mismatch; realign tools")
    model_path = paths.REPO_ROOT / evidence["model"]
    if hashlib.sha256(
            model_path.read_bytes()).hexdigest() != (evidence["model_sha256"]):
        raise ValueError("Model TCP source hash mismatch; realign tools")
    snapshot = json.loads(snapshot_path.read_text())
    matrices = {}
    for role, model in ROLE_MODELS.items():
        arm = config["arms"][role]
        observed = snapshot["arms"][role]
        name = arm["tool_frame_name"]
        if (arm["model_arm"] != model or observed["model_arm"] != model or
                arm["ip"] != observed["ip"] or arm["port"] != observed["port"]):
            raise ValueError(f"Tool readback role/endpoint mismatch: {role}")
        actual = observed["named_tools"][name]
        matrix = pose_matrix(actual["pose"])
        configured = np.asarray(arm["T_real_flange_controller_tcp"],
                                dtype=float)
        if (actual["name"] != name or configured.shape != (4, 4) or
                not np.allclose(matrix, configured, rtol=0, atol=1e-12)):
            raise ValueError(f"Controller TCP differs from readback: {role}")
        active = observed["current_tool"]
        if (active["return_code"] != 0 or
                arm["active_tool_frame_name"] != active["frame"]["name"] or
                arm["active_tool_matches_expected"]
                is not (active["frame"]["name"] == name)):
            raise ValueError(f"Active tool differs from readback: {role}")
        active_matrix = pose_matrix(active["frame"]["pose"])
        configured_active = np.asarray(arm["T_real_flange_active_tcp"],
                                       dtype=float)
        if (configured_active.shape != (4, 4) or not np.allclose(
                active_matrix, configured_active, rtol=0, atol=1e-12)):
            raise ValueError(f"Active TCP differs from readback: {role}")
        matrices[role] = matrix
    return config, matrices


def align_tools(config_path: Path, snapshot_path: Path) -> dict[str, Any]:
    """Bind verified tool definitions to the existing model grasp TCP.

    Args:
        config_path: Local hardware configuration to update atomically.
        snapshot_path: Read-only controller snapshot containing named tools.

    Returns:
        Updated configuration, including full tool-to-model transforms.

    Raises:
        ValueError: Snapshot endpoints, tool names or frame reads are invalid.
    """
    config = copy.deepcopy(json.loads(config_path.read_text()))
    snapshot = json.loads(snapshot_path.read_text())
    if snapshot.get("schema") != "realman_tool_frames_readonly_v1":
        raise ValueError("Unsupported tool snapshot schema")
    if (snapshot.get("hardware_control_commands_sent") != 0 or
            snapshot.get("tool_frame_switches") != 0):
        raise ValueError("Expected read-only controller evidence")
    model_path = tcp_frames.PHYSICAL_MODEL
    frames = tcp_frames.definitions(model_path)
    for role, model in ROLE_MODELS.items():
        arm = config["arms"][role]
        observed = snapshot["arms"][role]
        if (arm["model_arm"] != model or observed["model_arm"] != model or
                arm["ip"] != observed["ip"] or
                arm["port"] != observed["port"] or
                observed["current_tool"]["return_code"] != 0 or
                observed["current_work_frame"]["return_code"] != 0):
            raise ValueError(f"Readback does not match configured arm: {role}")
        name = arm["tool_frame_name"]
        named = observed["named_tools"][name]
        if named["name"] != name:
            raise ValueError(f"Named tool readback mismatch: {role}")
        current = observed["current_tool"]["frame"]
        tool = pose_matrix(named["pose"])
        active = pose_matrix(current["pose"])
        grasp = np.asarray(frames[model]["T_flange_grasp_tcp"])
        arm.update({
            "T_real_flange_controller_tcp": tool.tolist(),
            "active_tool_frame_name": current["name"],
            "active_tool_matches_expected": current["name"] == name,
            "T_real_flange_active_tcp": active.tolist(),
            "current_work_frame": observed["current_work_frame"]["frame"],
            "model_tcp_alignment": {
                "T_model_flange_grasp_tcp":
                    grasp.tolist(),
                "T_controller_tcp_model_grasp_tcp":
                    (np.linalg.inv(tool) @ grasp).tolist(),
                "T_active_tcp_model_grasp_tcp":
                    (np.linalg.inv(active) @ grasp).tolist(),
                "flange_position_delta_mm":
                    ((grasp[:3, 3] - tool[:3, 3]) * 1000).tolist(),
            },
        })
    resolved_snapshot = snapshot_path.resolve()
    snapshot_reference = (
        str(resolved_snapshot.relative_to(paths.REPO_ROOT))
        if resolved_snapshot.is_relative_to(paths.REPO_ROOT)
        else str(resolved_snapshot)
    )
    config["tool_alignment"] = {
        "snapshot":
            snapshot_reference,
        "snapshot_sha256":
            hashlib.sha256(snapshot_path.read_bytes()).hexdigest(),
        "model":
            str(model_path.relative_to(paths.REPO_ROOT)),
        "model_sha256":
            hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "transform_convention":
            "T_parent_child maps child into parent",
        "flange_axes_assumption":
            ("Model and controller flange axes are treated as aligned; "
             "this is not independent physical TCP or base metrology."),
        "target_conversion":
            ("T_base_controller = T_base_model_grasp @ "
             "inverse(T_model_flange_grasp) @ T_real_flange_controller"),
        "controller_settings_changed":
            False,
        "physical_grasp_tcp_measured_by_tool_query":
            False,
        "world_to_real_base_measured_by_tool_query":
            False,
    }
    save_json(config_path, config)
    return config


def main(argv: abc.Sequence[str] | None = None) -> int:
    """Read controller tool definitions or apply a saved snapshot offline.

    Args:
        argv: Command arguments, or None to read the process arguments.

    Returns:
        Zero after a successful read or offline alignment.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("read", "align"))
    parser.add_argument("--config", type=Path, default=HARDWARE)
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    args = parser.parse_args(argv)
    if args.action == "read":
        result = read_tools(args.config, args.snapshot)
    else:
        result = align_tools(args.config, args.snapshot)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
