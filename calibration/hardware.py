"""Bind supplied workcell calibration to the current hardware configuration."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import abc
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import numpy as np
from scipy.spatial import transform

from common import paths
from kinematics import tcp_frames
from sim2real import tool_frames

PARAMETERS = (
    paths.INPUTS_DIR /
    "core_assets_candidate001_20261026/source/usb_core_assets/parameters")
WORKCELL = PARAMETERS / "标定配置.json"
MECHANISM = PARAMETERS / "夹爪机构.json"
HEAD = (paths.CALIBRATION_DIR / "head_20261118_143128/camera_calibration.json")
RECORDED = paths.REPLAY_DIR / "20261118_143128/fit_report.json"


def _matrix(value: object, name: str) -> np.ndarray:
    """Require a finite rigid transform in meters."""
    matrix = np.asarray(value, dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all() or
            not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-9, rtol=0) or
            not np.allclose(
                matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-6, rtol=0)
            or not np.isclose(
                np.linalg.det(matrix[:3, :3]), 1, atol=1e-6, rtol=0)):
        raise ValueError(f"Invalid rigid transform: {name}")
    return matrix


def _element_pose(element: ElementTree.Element) -> np.ndarray:
    """Read a static MJCF element with explicit position and quaternion."""
    if any(key in element.attrib
           for key in ("euler", "axisangle", "xyaxes", "zaxis")):
        raise ValueError("Calibration import requires quaternion MJCF poses")
    result = np.eye(4)
    result[:3, 3] = np.fromstring(element.get("pos", "0 0 0"), sep=" ")
    quaternion = np.fromstring(element.get("quat", "1 0 0 0"), sep=" ")
    result[:3, :3] = transform.Rotation.from_quat(quaternion[[1, 2, 3,
                                                              0]]).as_matrix()
    return result


def _source(path: Path) -> dict[str, str]:
    """Record an immutable input path and digest."""
    return {
        "path": str(path.resolve().relative_to(paths.REPO_ROOT)),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def validate(config: dict[str, Any]) -> None:
    """Check imported calibration evidence and rigid transform consistency.

    Args:
        config: Hardware configuration containing supplied calibration.

    Raises:
        ValueError: Evidence changed or a loaded transform is inconsistent.
    """
    evidence = config["calibration_sources"]
    if evidence.get("schema") != "supplied_workcell_calibration_v1":
        raise ValueError("Unsupported supplied calibration schema")
    for source in evidence["files"].values():
        path = paths.REPO_ROOT / source["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]:
            raise ValueError(f"Calibration source changed: {source['path']}")
    workcell = json.loads(
        (paths.REPO_ROOT / evidence["files"]["workcell"]["path"]).read_text())
    recorded = json.loads(
        (paths.REPO_ROOT /
         evidence["files"]["recorded_tcp"]["path"]).read_text())
    frames = tcp_frames.definitions(paths.REPO_ROOT /
                                    evidence["files"]["model"]["path"])
    for role, side in tool_frames.ROLE_MODELS.items():
        arm = config["arms"][role]
        if (arm["model_arm"] != side or arm["ip"]
                != workcell["robot_kinematics"]["historical_IP_by_side"][side]):
            raise ValueError(
                f"Supplied calibration arm mapping differs: {role}")
        expected = {
            "T_world_real_base": workcell["arms"][side]["T_world_base"],
            "T_real_flange_recorded_tcp":
                (recorded["tcp"][side]["T_flange_recorded_tcp"]),
            "T_real_flange_grasp_tcp": frames[side]["T_flange_grasp_tcp"],
        }
        for key, value in expected.items():
            actual = _matrix(arm[key], f"{role}.{key}")
            if not np.allclose(actual, value, atol=1e-10, rtol=0):
                raise ValueError(f"Imported calibration differs: {role}.{key}")
    head = json.loads((paths.REPO_ROOT /
                       evidence["files"]["head_camera"]["path"]).read_text())
    actual = _matrix(config["perception"]["T_world_head_camera"],
                     "T_world_head_camera")
    if not np.allclose(actual, head["T_world_camera_cv"], atol=1e-10, rtol=0):
        raise ValueError("Imported head camera calibration differs")
    if config["perception"]["head_camera_intrinsics"] != head["intrinsics"]:
        raise ValueError("Imported head camera intrinsics differ")
    expected_acceptance = {
        key: workcell[key] for key in ("status", "image_alignment_accepted",
                                      "physical_real2sim_acceptance")
    }
    if evidence["source_acceptance"] != expected_acceptance:
        raise ValueError("Supplied calibration acceptance status was changed")


def apply(config_path: Path) -> dict[str, Any]:
    """Import supplied base, camera, recorded TCP and grasp-chain parameters.

    Args:
        config_path: Local hardware configuration to update atomically.

    Returns:
        Configuration with source-bound transforms and original acceptance.

    Raises:
        ValueError: Files, arm roles or calibrated assembly are inconsistent.
    """
    config = copy.deepcopy(json.loads(config_path.read_text()))
    workcell = json.loads(WORKCELL.read_text())
    head = json.loads(HEAD.read_text())
    recorded = json.loads(RECORDED.read_text())
    mechanism = json.loads(MECHANISM.read_text())
    if (workcell.get("schema") != "usb_real_image_calibration_v1" or
            head.get("schema") != "head_camera_calibration_v1"):
        raise ValueError("Unsupported supplied workcell or camera calibration")
    model_path = tcp_frames.PHYSICAL_MODEL
    root = ElementTree.parse(model_path).getroot()
    frames = tcp_frames.definitions(model_path)
    nominal_mount = np.diag([1.0, -1.0, -1.0, 1.0])
    nominal_mount[1, 3] = mechanism["mount_face_y_m"]
    for role, side in tool_frames.ROLE_MODELS.items():
        arm = config["arms"][role]
        source = workcell["arms"][side]
        if (arm["model_arm"] != side or arm["ip"]
                != workcell["robot_kinematics"]["historical_IP_by_side"][side]):
            raise ValueError(
                f"Supplied calibration arm mapping differs: {role}")
        base = root.find(f"./worldbody/body[@name='{side}_base']")
        grasp = root.find(f".//site[@name='{side}_cycle_grasp']")
        if base is None or grasp is None:
            raise ValueError(f"Missing model base or grasp site: {side}")
        world_base = _matrix(source["T_world_base"], f"{side}.T_world_base")
        if not np.allclose(world_base, _element_pose(base), atol=1e-6, rtol=0):
            raise ValueError(f"Model and supplied world gauges differ: {side}")
        flange_tool = (_matrix(
            source["T_flange_camera_cv"], "T_flange_camera_cv") @ np.linalg.inv(
                _matrix(source["T_tool_camera_cv"], "T_tool_camera_cv")))
        calibrated_grasp = (flange_tool @ _matrix(
            source["T_adapter_gripper_delta"],
            "T_adapter_gripper_delta",
        ) @ nominal_mount @ _element_pose(grasp))
        model_grasp = np.asarray(frames[side]["T_flange_grasp_tcp"])
        if not np.allclose(calibrated_grasp, model_grasp, atol=1e-10, rtol=0):
            raise ValueError(
                f"Supplied grasp assembly differs from model: {side}")
        arm.update({
            "T_world_real_base":
                world_base.tolist(),
            "T_real_flange_recorded_tcp":
                _matrix(
                    recorded["tcp"][side]["T_flange_recorded_tcp"],
                    f"{side}.T_flange_recorded_tcp",
                ).tolist(),
            "T_real_flange_grasp_tcp":
                calibrated_grasp.tolist(),
            "calibration_basis": {
                "source_side": side,
                "base": f"arms.{side}.T_world_base",
                "grasp":
                    ("Supplied flange/tool chain and adapter correction, "
                     "CAD mount face, and the existing task cycle_grasp site."),
                "recorded_tcp": f"tcp.{side}.T_flange_recorded_tcp",
                "new_physical_measurement": False,
            },
        })
    config["perception"].update({
        "T_world_head_camera":
            _matrix(head["T_world_camera_cv"], "T_world_camera_cv").tolist(),
        "head_camera_intrinsics":
            head["intrinsics"],
        "head_camera_frame_convention":
            "OpenCV: X right, Y down, Z forward",
        "head_camera_calibration_dataset":
            head["source_dataset"],
    })
    config["calibration_sources"] = {
        "schema": "supplied_workcell_calibration_v1",
        "files": {
            "workcell": _source(WORKCELL),
            "mechanism": _source(MECHANISM),
            "head_camera": _source(HEAD),
            "recorded_tcp": _source(RECORDED),
            "model": _source(model_path),
        },
        "world_frame": workcell["world_frame"],
        "source_acceptance": {
            key: workcell[key] for key in ("status", "image_alignment_accepted",
                                          "physical_real2sim_acceptance")
        },
        "head_camera_method": head["method"],
        "head_camera_assumptions": head["assumptions"],
        "new_physical_measurements": False,
        "physical_grasp_point_independently_measured": False,
        "grasp_reference_scope":
            ("Existing task grasp site on the supplied calibrated CAD chain; "
             "the supplied file does not contain independent grasp-point "
             "metrology."),
        "hardware_commands_sent": 0,
    }
    validate(config)
    tool_frames.save_json(config_path, config)
    return config


def main(argv: abc.Sequence[str] | None = None) -> int:
    """Import existing calibration without accessing hardware.

    Args:
        argv: Command arguments, or None to read the process arguments.

    Returns:
        Zero after importing and validating the calibration.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=tool_frames.HARDWARE)
    args = parser.parse_args(argv)
    config = apply(args.config)
    print(
        json.dumps(config["calibration_sources"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
