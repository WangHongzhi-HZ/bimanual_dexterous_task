"""Initialize, bind, inspect and execute a measured USB workcell deployment."""

from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import importlib.util
import json
import math
import re
import signal
import sys
from collections import abc
from pathlib import Path
from typing import Any

from common import paths
from common import task_graph
from sim2real import bundle_slide
from sim2real import cad_pointcloud
from sim2real import camera
from sim2real import demo_recorder
from sim2real import gripper_history
from sim2real import live_motion
from sim2real import live_scene
from sim2real import monitor_server
from sim2real import online_backend
from sim2real import realman
from sim2real import registered_motion
from sim2real import scene_calibrated
from sim2real import scene_registration
from sim2real import scene_rgbd
from sim2real import supplied_calibration
from sim2real import tool_frames
from sim2real import usb_plan
from sim2real import usb_supervisor
from sim2real import wrist_grasp
from simulation import gap_cycle
from simulation import skill_policy

PACKAGE = paths.SIMULATION_DIR / "usb_cycle/policy/20261209_plan"
DEPLOYMENT_LOCAL_SOURCES = ("configs/usb_cycle_hardware.json",)
ACCEPTANCES = (
    "calibration",
    "gripper_mapping",
    "backend_trial",
)
DEPLOYMENT_SCHEMA = "usb_real_deployment_v1"
ENTRYPOINT = "sim2real.online_backend.OnlineBackend"


def digest(path: Path) -> str:
    """Hash an exact configuration, program or measurement artifact."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve(value: str | Path) -> Path:
    """Resolve explicit user paths, then project-relative resource paths."""
    path = Path(value).expanduser()
    return (
        path.resolve()
        if path.is_absolute()
        else (paths.REPO_ROOT / path).resolve()
    )


def save_new(path: Path, value: dict[str, Any]) -> None:
    """Write a new artifact without overwriting an existing user file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
            + "\n"
        )


def template(hardware: dict[str, Any]) -> dict[str, Any]:
    """Preserve measurements and add explicitly unaccepted online fields."""
    config = copy.deepcopy(hardware)
    config["hardware_control_authorized"] = False
    config["online_backend"] = {
        "schema": "usb_online_backend_v1",
        "entrypoint": ENTRYPOINT,
        "acceptance": {
            name: {"accepted": False, "evidence": None, "sha256": None}
            for name in ACCEPTANCES
        },
        "motion": {
            "speed_percent": 10,
            "maximum_step_m": 0.01,
            "maximum_step_rad": 0.05,
            "position_tolerance_m": 0.001,
            "rotation_tolerance_rad": 0.02,
            "settle_timeout_s": 10.0,
            "gripper_timeout_s": 12.0,
            "monitor_period_s": 0.02,
            "feedback_timeout_s": 0.5,
            "sdk_timeout_ms": 100,
        },
        "minimum_lift_m": 0.035,
        "fixture_drift_m": 0.001,
        "fixture_drift_rad": 0.01,
        "detector_fixture_drift_m": 0.001,
        "detector_fixture_drift_rad": 0.01,
        "grasp_transform_tolerance_m": 0.005,
        "grasp_transform_tolerance_rad": 0.05,
        "grasp_orientation_mode": "registered_slot",
        "grasp_contact_clearance_m": 0.0,
        "grasp_contact_probe_step_m": 0.0005,
        "grasp_contact_probe_position_tolerance_m": 0.0003,
        "grasp_contact_probe_time_scale": 4.0,
        "allow_registered_pose_fallback": False,
        "wrist_grasp_verification": {
            "schema": wrist_grasp.SCHEMA,
            "enabled": False,
            "minimum_consecutive_matches": 2,
            "micro_lift_m": 0.008,
            "maximum_tcp_drift_m": 0.001,
            "maximum_tcp_drift_rad": 0.01,
        },
        "wrist_fixture_refinement": {
            "enabled": False,
            "minimum_consecutive_matches": 2,
            "allow_head_registration_fallback": False,
        },
        "insertion": {
            "mode": "position",
            "tray_target_depth_m": 0.0095,
            "detector_target_depth_m": 0.0105,
            "clearance_m": 0.006,
        },
        "slide": {
            "radius_m": 0.006,
            "pitch_m": 0.0003,
            "slide_speed_m_s": 0.006,
            "approach_speed_m_s": 0.005,
            "normal_speed_m_s": 0.006,
            "insert_speed_m_s": 0.005,
            "normal_force_N": 3.0,
            "insertion_force_N": 8.0,
            "contact_N": 1.2,
            "entry_force_drop_N": 0.3,
            "admittance_m_s_N": 0.0005,
            "max_lead_m": 0.004,
            "acceleration_m_s2": 0.05,
            "surface_uncertainty_m": 0.008,
            "reload_travel_m": 0.005,
            "pause_drop_m": 0.0002,
            "entry_drop_m": 0.0008,
            "entry_hold_s": 0.15,
            "entry_timeout_s": 1.5,
            "jam_timeout_s": 6.0,
            "progress_m": 0.0001,
            "arrival_m": 0.0005,
            "target_z_tolerance_m": bundle_slide.Settings.target_z_tolerance_m,
            "reaction_sign": 1.0,
            "timeout_s": 180.0,
            "insert_xy_control_mode": 1,
        },
        "detector_dwell_s": 0.8,
        "output_dwell_s": 1.5,
        "verification_timeout_s": 15.0,
        "stability_max_gap_s": 0.5,
        "handoff_timeout_s": 4.0,
        "T_detector_usb_target": None,
        "arms": {
            role: {
                "park_world_tcp": None,
                "transit_world_tcp": [],
                "T_usb_controller_tcp": None,
                "approach_height_offset_m": None,
                "tcp_bounds_world_m": None,
                "joint_limits_deg": None,
                "open_feedback_range": None,
                "grasp_feedback_range": None,
                "gripper_mode": "open_close",
            }
            for role in live_motion.ROLES
        },
        "scene": {
            "kind": "rgbd_foundationpose",
            "maximum_age_s": 2.0,
            "minimum_confidence": 0.9,
            "timeout_s": 1.5,
            "foundationpose_url": "http://127.0.0.1:8123",
            "foundationpose_models_sha256": None,
            "marker_dictionary": "DICT_4X4_50",
            "marker_reprojection_limit_px": 1.0,
            "reference_fixture_tolerance_m": 0.0005,
            "reference_fixture_tolerance_rad": 0.005,
            "empty_reference": None,
            "empty_reference_sha256": None,
            "initial_detector_usb_id": None,
            "minimum_depth_fraction": 0.9,
            "empty_depth_tolerance_m": 0.003,
            "occupied_depth_threshold_m": 0.003,
            "empty_maximum_changed_pixels": 8,
            "occupied_minimum_pixels": 64,
            "pose_prior_translation_m": 0.01,
            "pose_prior_rotation_rad": 0.15,
            "usb_half_extents_m": [0.0061, 0.0195, 0.0023],
            "held_mask_margin_m": 0.004,
            "fixtures": {
                name: {
                    "marker_id": index,
                    "marker_size_m": None,
                    "T_marker_fixture": None,
                    **(
                        {
                            "slots": [
                                {
                                    "slot": [row, column],
                                    "roi_xyxy": None,
                                    "T_fixture_usb_target": None,
                                }
                                for row in range(3)
                                for column in range(4)
                            ]
                        }
                        if name != "detector"
                        else {"roi_xyxy": None}
                    ),
                }
                for index, name in enumerate(live_scene.FIXTURES)
            },
        },
    }
    return config


def code_hashes() -> dict[str, str]:
    """Bind source and launcher bytes required by the online runtime."""
    files = list((paths.REPO_ROOT / "sim2real").glob("*.py"))
    files.extend(
        paths.REPO_ROOT / name
        for name in (
            "sim2real/monitor_ui.html",
            "sim2real/operator.js",
            "common/task_graph.py",
            "common/paths.py",
            "simulation/skill_policy.py",
            "perception/detector_vision.py",
            "start.sh",
            "start_real_inference.sh",
            "requirements/real.txt",
        )
    )
    return {
        str(path.relative_to(paths.REPO_ROOT)): digest(path)
        for path in sorted(files)
    }


def deployment_path(config: Path) -> Path:
    """Place a deployment receipt beside the external running configuration."""
    return config.with_suffix(".deployment.json")


def resource_hashes(
    config: dict[str, Any], *, include_acceptance: bool = True
) -> dict[str, str]:
    """Bind external lamp, empty depth and physical acceptance files."""
    resources = set()
    profile = resolve(config["detector"]["event_config"])
    resources.add(profile)
    data = json.loads(profile.read_text())
    resources.update(resolve(name) for name in data["reference_images"])
    settings = config["online_backend"]
    pointcloud = settings["scene"].get("pointcloud_occupancy")
    if pointcloud is not None:
        resources.add(cad_pointcloud.mesh_path(pointcloud))
    history = settings.get("gripper_history_reuse", {})
    resources.update(
        resolve(name) for name in history.get("sources_sha256", {})
    )
    if settings["scene"]["kind"] == "rgbd_foundationpose":
        resources.add(resolve(settings["scene"]["empty_reference"]))
    if settings["scene"]["kind"] in ("calibrated_rgbd", "registered_rgbd"):
        resources.add(resolve(settings["scene"]["reference_image"]))
        resources.update(
            resolve(name)
            for name in settings["calibration_import"]["sources_sha256"]
        )
    if settings.get("path_planning", {}).get("kind") == "registered_kinematics":
        resources.update(registered_motion.resources())
    wrist = settings.get("wrist_grasp_verification", {})
    if wrist.get("enabled") is True:
        binding = config.get("perception", {}).get("wrist_calibration", {})
        resources.add(resolve(binding["source"]))
    if include_acceptance:
        for item in settings["acceptance"].values():
            if item.get("evidence"):
                resources.add(resolve(item["evidence"]))
    return {str(path): digest(path) for path in sorted(resources)}


def measurement_scope(config: dict[str, Any]) -> str:
    """Bind physical acceptance to measured settings, resources and code."""
    online = copy.deepcopy(config["online_backend"])
    online.pop("acceptance")
    payload = {
        "hardware": {
            key: config.get(key)
            for key in ("arms", "perception", "detector", "calibration_sources")
        },
        "online_backend": online,
        "resources_sha256": resource_hashes(config, include_acceptance=False),
        "code_sha256": code_hashes(),
    }
    return hashlib.sha256(
        json.dumps(
            payload, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def bind(package: Path, config_path: Path, output: Path) -> dict[str, Any]:
    """Bind a frozen policy to the real backend without editing it."""
    manifest = json.loads((package / "manifest.json").read_text())
    if output.is_relative_to(paths.CONFIGS_DIR):
        raise ValueError("Deployment receipts must be outside configs/")
    if manifest.get("schema") != "usb_graph_policy_package_v1":
        raise ValueError("Unsupported frozen policy package")
    if manifest["rehearsal"]["simulation_release_passed"] is not True:
        raise ValueError("Simulation release has not passed")
    for name in ("workflow.json", "skill_policy.json"):
        if digest(package / name) != manifest["files"][name]:
            raise ValueError(f"Frozen {name} integrity failed")
    current = task_graph.source_hashes()
    original = manifest["source_sha256"]
    changed = sorted(
        name
        for name in set(current) | set(original)
        if current.get(name) != original.get(name)
    )
    blocked = [
        name
        for name in changed
        if not name.startswith("sim2real/")
        and name not in DEPLOYMENT_LOCAL_SOURCES
    ]
    if blocked:
        raise ValueError(
            "Simulation inputs changed outside sim2real; rehearse/export "
            "before binding: " + ", ".join(blocked)
        )
    connector = task_graph.TaskConnector()
    try:
        gap_cycle.validate_graph(package / "workflow.json", connector)
    finally:
        connector.close()
    skill_policy.load(package / "skill_policy.json")
    result = {
        "schema": DEPLOYMENT_SCHEMA,
        "backend": ENTRYPOINT,
        "package": str(package),
        "manifest_sha256": digest(package / "manifest.json"),
        "files": manifest["files"],
        "config_sha256": digest(config_path),
        "code_sha256": code_hashes(),
        "input_sha256": current,
        "runtime": gap_cycle.runtime_info(),
        "resources_sha256": resource_hashes(
            json.loads(config_path.read_text())
        ),
        "changed_since_simulation": changed,
        "simulation_revalidated": False,
        "hardware_validated": False,
    }
    save_new(output, result)
    return result


def _positive(settings: dict[str, Any], name: str, upper: float) -> bool:
    """Require finite conservative settings and reject boolean numbers."""
    value = settings.get(name)
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and 0 < value <= upper
    )


def _transform_gaps(value: object, field: str) -> list[str]:
    """Name an invalid measured transform without hiding other missing data."""
    try:
        live_scene.rigid(value)
    except (TypeError, ValueError) as error:
        return [f"{field}: {error}"]
    return []


def _validate_arm(
    config: dict[str, Any], role: str, *, history_reused: bool = False
) -> list[str]:
    """Inspect each arm field independently, including unfilled templates."""
    gaps = []
    arm = (config.get("arms") or {}).get(role) or {}
    prefix = f"arms.{role}"
    if not isinstance(arm.get("ip"), str) or not arm["ip"]:
        gaps.append(f"{prefix}.ip controller endpoint is missing")
    port = arm.get("port")
    if type(port) is not int or not 1 <= port <= 65535:
        gaps.append(f"{prefix}.port is invalid")
    for name in ("T_world_real_base", "T_real_flange_controller_tcp"):
        gaps.extend(_transform_gaps(arm.get(name), f"{prefix}.{name}"))
    if (
        not arm.get("tool_frame_name")
        or arm.get("tool_frame_name") != arm.get("active_tool_frame_name")
        or arm.get("active_tool_matches_expected") is not True
    ):
        gaps.append(
            f"{prefix}.active_tool_frame_name: expected "
            f"{arm.get('tool_frame_name')!r}, snapshot has "
            f"{arm.get('active_tool_frame_name')!r}; read and align tools"
        )
    if (arm.get("gripper_command_provenance") or {}).get(
        "measured_on_this_workcell"
    ) is not True and not history_reused:
        gaps.append(
            f"{prefix}.gripper_command_provenance.measured_on_this_workcell "
            "is not true"
        )
    try:
        live_motion.gripper_command(config, role, opening=True)
    except ValueError as error:
        gaps.append(str(error))
    online = (config["online_backend"].get("arms") or {}).get(role) or {}
    prefix = f"online_backend.arms.{role}"
    offset = online.get("approach_height_offset_m")
    if (
        isinstance(offset, bool)
        or not isinstance(offset, (int, float))
        or not math.isfinite(offset)
    ):
        gaps.append(f"{prefix}.approach_height_offset_m must be finite")
    transit = online.get("transit_world_tcp")
    if not isinstance(transit, list) or not transit:
        gaps.append(f"{prefix}.transit_world_tcp requires measured waypoints")
    else:
        for index, pose in enumerate(transit):
            gaps.extend(
                _transform_gaps(pose, f"{prefix}.transit_world_tcp[{index}]")
            )
    return gaps


def _validate_fixtures(
    scene: dict[str, Any], head: dict[str, Any]
) -> list[str]:
    """Report every missing marker, slot target and image region."""
    gaps = []
    ids = []
    for name in live_scene.FIXTURES:
        fixture = (scene.get("fixtures") or {}).get(name) or {}
        prefix = f"online_backend.scene.fixtures.{name}"
        marker_id = fixture.get("marker_id")
        if type(marker_id) is not int or marker_id < 0:
            gaps.append(f"{prefix}.marker_id requires a nonnegative integer")
        else:
            ids.append(marker_id)
        gaps.extend(
            _transform_gaps(
                fixture.get("T_marker_fixture"), f"{prefix}.T_marker_fixture"
            )
        )
        if not _positive(fixture, "marker_size_m", 0.2):
            gaps.append(f"{prefix}.marker_size_m requires a measured size")
        entries = fixture.get("slots") if name != "detector" else [fixture]
        if not isinstance(entries, list):
            entries = []
        slots = []
        for index, entry in enumerate(entries):
            field = f"{prefix}.slots[{index}]" if name != "detector" else prefix
            if not isinstance(entry, dict):
                gaps.append(f"{field} requires a measured slot object")
                continue
            roi = entry.get("roi_xyxy")
            if (
                not isinstance(roi, list)
                or len(roi) != 4
                or any(type(value) is not int for value in roi)
                or not 0 <= roi[0] < roi[2] <= head.get("width", 0)
                or not 0 <= roi[1] < roi[3] <= head.get("height", 0)
            ):
                gaps.append(f"{field}.roi_xyxy requires measured image bounds")
            if name != "detector":
                try:
                    slots.append(
                        live_scene.SceneSource._slot(entry.get("slot"))
                    )
                except (TypeError, ValueError):
                    gaps.append(
                        f"{field}.slot requires [row 0..2, column 0..3]"
                    )
                gaps.extend(
                    _transform_gaps(
                        entry.get("T_fixture_usb_target"),
                        f"{field}.T_fixture_usb_target",
                    )
                )
        if name != "detector" and (
            len(entries) != 12
            or set(slots)
            != {(row, column) for row in range(3) for column in range(4)}
        ):
            gaps.append(f"{prefix}.slots requires all 12 unique paired slots")
    if len(set(ids)) != 3:
        gaps.append(
            "online_backend.scene.fixtures marker identities must differ"
        )
    return gaps


def _validate_scene(config: dict[str, Any]) -> list[str]:
    """Validate scene prerequisites independently of missing target poses."""
    gaps = []
    settings = config["online_backend"]
    scene = settings.get("scene") or {}
    prefix = "online_backend.scene"
    confidence = scene.get("minimum_confidence")
    if (
        not _positive(scene, "maximum_age_s", 2)
        or not _positive(scene, "timeout_s", 2)
        or scene["timeout_s"] > scene["maximum_age_s"]
        or isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not 0.9 <= confidence <= 1
    ):
        gaps.append(f"{prefix} freshness, timeout or confidence is invalid")
    if scene.get("kind") == "http":
        try:
            live_scene.HttpSceneSource(scene)
        except (KeyError, TypeError, ValueError) as error:
            gaps.append(f"{prefix}: {error}")
    elif scene.get("kind") in ("calibrated_rgbd", "registered_rgbd"):
        head = config.get("perception", {}).get("cameras", {}).get("head") or {}
        if not head.get("align_to_color") or not head.get("enable_depth"):
            gaps.append("perception.cameras.head requires aligned RGB-D")
        head_comp = config.get("perception", {}).get(
            "T_world_head_camera_compensated"
        )
        if head_comp is not None:
            gaps.extend(
                _transform_gaps(
                    head_comp,
                    "perception.T_world_head_camera_compensated",
                )
            )
        for name, lower, upper in (
            ("fixture_feature_minimum_inliers", 12, 1000),
            ("fixture_feature_maximum_shift_px", 0, 5),
            ("fixture_feature_minimum_coverage", 0.15, 1),
            ("minimum_depth_fraction", 0.9, 1),
            ("occupied_minimum_pixels", 64, 100000),
        ):
            value = scene.get(name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not lower <= value <= upper
                or value <= 0
            ):
                gaps.append(f"{prefix}.{name} is invalid")
        for name, upper in (
            (
                "pose_prior_translation_m",
                cad_pointcloud.MAXIMUM_TRANSLATION_M,
            ),
            ("pose_prior_rotation_rad", 0.2),
            ("held_mask_margin_m", 0.005),
            ("empty_depth_tolerance_m", 0.003),
        ):
            if not _positive(scene, name, upper):
                gaps.append(f"{prefix}.{name} is invalid")
        signature = scene.get("foundationpose_models_sha256")
        if (
            not isinstance(signature, str)
            or len(signature) != 64
            or any(
                character not in "0123456789abcdef" for character in signature
            )
        ):
            gaps.append(f"{prefix}.foundationpose_models_sha256 is invalid")
        pixels = scene.get("empty_maximum_changed_pixels")
        if type(pixels) is not int or not 0 <= pixels <= 8:
            gaps.append(f"{prefix}.empty_maximum_changed_pixels is invalid")
        try:
            scene_calibrated.create_source(config)
            if scene["kind"] == "registered_rgbd":
                registered_motion.validate_settings(config)
                registered_motion.RegisteredPlanner(config)
        except (KeyError, TypeError, ValueError, OSError) as error:
            gaps.append(f"{prefix} supplied calibration: {error}")
    elif scene.get("kind") == "rgbd_foundationpose":
        head = config.get("perception", {}).get("cameras", {}).get("head") or {}
        if not head.get("align_to_color") or not head.get("enable_depth"):
            gaps.append("perception.cameras.head requires aligned RGB-D")
        gaps.extend(
            _transform_gaps(
                config.get("perception", {}).get("T_world_head_camera"),
                "perception.T_world_head_camera",
            )
        )
        for key, limit in {
            "marker_reprojection_limit_px": 2,
            "reference_fixture_tolerance_m": 0.001,
            "reference_fixture_tolerance_rad": 0.01,
            "empty_depth_tolerance_m": 0.003,
            "occupied_depth_threshold_m": 0.003,
            "pose_prior_translation_m": 0.01,
            "pose_prior_rotation_rad": 0.2,
            "held_mask_margin_m": 0.005,
        }.items():
            if not _positive(scene, key, limit):
                gaps.append(f"{prefix}.{key} is invalid")
        fraction = scene.get("minimum_depth_fraction")
        if (
            isinstance(fraction, bool)
            or not isinstance(fraction, (int, float))
            or not 0.9 <= fraction <= 1
        ):
            gaps.append(f"{prefix}.minimum_depth_fraction must be in 0.9..1")
        for key, low, high in (
            ("empty_maximum_changed_pixels", 0, 8),
            ("occupied_minimum_pixels", 64, math.inf),
        ):
            value = scene.get(key)
            if type(value) is not int or not low <= value <= high:
                gaps.append(f"{prefix}.{key} is invalid")
        for key in ("foundationpose_models_sha256", "empty_reference_sha256"):
            value = scene.get(key)
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(
                    character not in "0123456789abcdef" for character in value
                )
            ):
                gaps.append(f"{prefix}.{key} requires the actual SHA-256")
        try:
            baseline = resolve(scene["empty_reference"])
            signature = digest(baseline)
            if signature != scene.get("empty_reference_sha256"):
                gaps.append(f"{prefix}.empty_reference_sha256 hash mismatch")
        except (KeyError, TypeError, ValueError, OSError) as error:
            gaps.append(f"{prefix}.empty_reference: {error}")
        gaps.extend(_validate_fixtures(scene, head))
        try:
            scene_rgbd.RgbdSceneSource(config)
        except (
            KeyError,
            TypeError,
            ValueError,
            OSError,
            AttributeError,
            ImportError,
        ) as error:
            gaps.append(f"{prefix} reference or vision initialization: {error}")
    else:
        gaps.append(f"{prefix}.kind is unsupported")
    try:
        json.loads(resolve(config["detector"]["event_config"]).read_text())
    except (KeyError, TypeError, ValueError, OSError) as error:
        gaps.append(f"detector.event_config: {error}")
    for name in ("Robotic_Arm", "pyrealsense2", "cv2"):
        if importlib.util.find_spec(name) is None:
            gaps.append(f"Runtime dependency is missing: {name}")
    return gaps


def validate_hardware(
    config: dict[str, Any], *, commissioning: bool = False
) -> list[str]:
    """Require physical evidence and conservative execution limits."""
    gaps = []
    if config.get("hardware_control_authorized") is not True:
        gaps.append("hardware_control_authorized is not true")
    settings = config.get("online_backend", {})
    if (
        settings.get("schema") != "usb_online_backend_v1"
        or settings.get("entrypoint") != ENTRYPOINT
    ):
        return gaps + ["online_backend configuration is missing or unsupported"]
    supplied = False
    if settings.get("scene", {}).get("kind") in (
        "calibrated_rgbd",
        "registered_rgbd",
    ):
        try:
            supplied_calibration.validate_import(config)
            supplied = True
        except (KeyError, TypeError, ValueError, OSError) as error:
            gaps.append(f"Supplied calibration import is invalid: {error}")
    history_reused = gripper_history.validated(config)
    for name in ACCEPTANCES:
        item = settings.get("acceptance", {}).get(name, {})
        if name == "backend_trial" and commissioning:
            continue
        if name == "calibration" and commissioning and supplied:
            continue
        if name == "gripper_mapping" and history_reused:
            continue
        try:
            if (
                item.get("accepted") is not True
                or digest(resolve(item["evidence"])) != item["sha256"]
            ):
                gaps.append(
                    f"{name} requires accepted, hashed physical evidence"
                )
                continue
            evidence = json.loads(resolve(item["evidence"]).read_text())
            endpoints = {
                role: config["arms"][role]["ip"] for role in live_motion.ROLES
            }
            serials = {
                key: value["serial"]
                for key, value in config["perception"]["cameras"].items()
            }
            if (
                evidence.get("schema") != "usb_physical_acceptance_v1"
                or evidence.get("physical") is not True
                or evidence.get("measurement_scope_sha256")
                != measurement_scope(config)
                or evidence.get("arm_endpoints") != endpoints
                or evidence.get("camera_serials") != serials
                or evidence.get("checks", {}).get(name, {}).get("passed")
                is not True
                or not evidence["checks"][name].get("measurements")
            ):
                gaps.append(
                    f"{name} evidence has wrong scope or no measurements"
                )
        except (OSError, TypeError, KeyError, ValueError):
            gaps.append(f"{name} physical evidence is missing or unreadable")
    if not supplied and (
        config.get("calibration_sources", {})
        .get("source_acceptance", {})
        .get("physical_real2sim_acceptance")
        is not True
    ):
        gaps.append("physical_real2sim_acceptance is not true")
    if not supplied and (
        config.get("calibration_sources", {}).get(
            "physical_grasp_point_independently_measured"
        )
        is not True
    ):
        gaps.append(
            "The physical grasp point has not been independently measured"
        )
    for role in live_motion.ROLES:
        gaps.extend(_validate_arm(config, role, history_reused=history_reused))
    gaps.extend(live_motion.validate_settings(config))
    orientation_mode = settings.get("grasp_orientation_mode")
    if orientation_mode not in ("registered_slot", "measured"):
        gaps.append(
            "online_backend.grasp_orientation_mode must be "
            "'registered_slot' or 'measured'"
        )
    if not isinstance(
        settings.get("allow_registered_pose_fallback"), bool
    ):
        gaps.append(
            "online_backend.allow_registered_pose_fallback must be boolean"
        )
    gaps.extend(wrist_grasp.validate_configuration(config))
    insertion = settings.get("insertion") or {}
    mode = insertion.get("mode")
    if mode not in ("position", "bundle_force_position"):
        gaps.append("online_backend.insertion.mode is unsupported")
    for name, low, high in (
        ("tray_target_depth_m", 0.0075, 0.02),
        ("detector_target_depth_m", 0.0075, 0.02),
        ("clearance_m", 0.002, 0.015),
    ):
        value = insertion.get(name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not low <= value <= high
        ):
            gaps.append(f"online_backend.insertion.{name} is invalid")
    if mode == "bundle_force_position":
        try:
            bundle_slide.Settings.load(settings.get("slide") or {})
        except (TypeError, ValueError) as error:
            gaps.append(f"online_backend.slide: {error}")
        detector_slide = settings.get("detector_slide")
        if detector_slide is not None:
            if not isinstance(detector_slide, dict):
                gaps.append("online_backend.detector_slide must be an object")
            else:
                try:
                    bundle_slide.Settings.load(
                        {**(settings.get("slide") or {}), **detector_slide}
                    )
                except (TypeError, ValueError) as error:
                    gaps.append(f"online_backend.detector_slide: {error}")
    maximum_envelope_clamp = insertion.get(
        "maximum_envelope_clamp_m", 0.05
    )
    if (
        isinstance(maximum_envelope_clamp, bool)
        or not isinstance(maximum_envelope_clamp, (int, float))
        or not math.isfinite(maximum_envelope_clamp)
        or not 0 < maximum_envelope_clamp <= 0.05
    ):
        gaps.append(
            "online_backend.insertion.maximum_envelope_clamp_m "
            "must be in 0..0.05"
        )
    use_anchor = insertion.get("use_output_head_anchor_offset")
    if use_anchor is not None and not isinstance(use_anchor, bool):
        gaps.append(
            "online_backend.insertion.use_output_head_anchor_offset "
            "must be boolean"
        )
    for name, low, high in (
        ("output_insertion_timeout_s", 1.0, 180.0),
        ("output_reobserve_lift_m", 0.02, 0.20),
    ):
        if name in insertion and insertion[name] is not None:
            value = insertion[name]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not low <= value <= high
            ):
                gaps.append(
                    f"online_backend.insertion.{name} "
                    f"must be in {low}..{high}"
                )
    if (
        "output_reobserve_max_retries" in insertion
        and insertion["output_reobserve_max_retries"] is not None
    ):
        max_retries = insertion["output_reobserve_max_retries"]
        if type(max_retries) is not int or not 0 <= max_retries <= 20:
            gaps.append(
                "online_backend.insertion.output_reobserve_max_retries "
                "must be an integer in 0..20"
            )
    detector_tcp_target = insertion.get("detector_tcp_target") or {}
    if detector_tcp_target.get("enabled") is True:
        if detector_tcp_target.get("role") != "source_arm":
            gaps.append(
                "online_backend.insertion.detector_tcp_target.role "
                "must be source_arm"
            )
        gaps.extend(
            _transform_gaps(
                detector_tcp_target.get("T_world_controller_tcp"),
                "online_backend.insertion.detector_tcp_target."
                "T_world_controller_tcp",
            )
        )
    detector_pick_tcp_target = settings.get("detector_pick_tcp_target") or {}
    if detector_pick_tcp_target.get("enabled") is True:
        if detector_pick_tcp_target.get("role") != "destination_arm":
            gaps.append(
                "online_backend.detector_pick_tcp_target.role "
                "must be destination_arm"
            )
        gaps.extend(
            _transform_gaps(
                detector_pick_tcp_target.get("T_world_controller_tcp"),
                "online_backend.detector_pick_tcp_target."
                "T_world_controller_tcp",
            )
        )
        above_offset = detector_pick_tcp_target.get("above_offset_m")
        if above_offset is not None and (
            isinstance(above_offset, bool)
            or not isinstance(above_offset, (int, float))
            or not math.isfinite(above_offset)
            or not 0.035 <= above_offset <= 0.25
        ):
            gaps.append(
                "online_backend.detector_pick_tcp_target.above_offset_m "
                "must be in 0.035..0.25"
            )
        seated_usb_z = detector_pick_tcp_target.get("seated_usb_z_world_m")
        if seated_usb_z is not None and (
            isinstance(seated_usb_z, bool)
            or not isinstance(seated_usb_z, (int, float))
            or not math.isfinite(seated_usb_z)
            or not 0.01 <= seated_usb_z <= 0.15
        ):
            gaps.append(
                "online_backend.detector_pick_tcp_target."
                "seated_usb_z_world_m must be in 0.01..0.15"
            )
    refinement = settings.get("wrist_fixture_refinement") or {}
    if refinement.get("enabled") is True:
        matches = refinement.get("minimum_consecutive_matches")
        if type(matches) is not int or matches not in (1, 2):
            gaps.append(
                "online_backend.wrist_fixture_refinement."
                "minimum_consecutive_matches must be 1 or 2"
            )
        if not isinstance(
            refinement.get("allow_head_registration_fallback"), bool
        ):
            gaps.append(
                "online_backend.wrist_fixture_refinement."
                "allow_head_registration_fallback must be boolean"
            )
        if settings.get("wrist_grasp_verification", {}).get(
            "enabled"
        ) is not True:
            gaps.append(
                "Wrist fixture refinement requires wrist grasp verification "
                "for calibrated camera extrinsics"
            )
    gaps.extend(
        _transform_gaps(
            settings.get("T_detector_usb_target"),
            "online_backend.T_detector_usb_target",
        )
    )
    limits = {
        "minimum_lift_m": 0.2,
        "fixture_drift_m": 0.002,
        "fixture_drift_rad": 0.05,
        "grasp_transform_tolerance_m": 0.005,
        "grasp_transform_tolerance_rad": 0.05,
        "verification_timeout_s": 60,
        "stability_max_gap_s": 0.5,
        "handoff_timeout_s": 4.0,
    }
    for name, upper in limits.items():
        if not _positive(settings, name, upper):
            gaps.append(f"online_backend.{name} is invalid")
    for name, lower in (("detector_dwell_s", 0.8), ("output_dwell_s", 1.5)):
        if not _positive(settings, name, 10) or settings[name] < lower:
            gaps.append(f"online_backend.{name} is below acceptance dwell")
    if (
        _positive(settings, "minimum_lift_m", 0.2)
        and settings["minimum_lift_m"] < 0.035
    ):
        gaps.append("minimum_lift_m is below the 35 mm acceptance bound")
    gaps.extend(_validate_scene(config))
    return gaps


def check(
    package: Path,
    config_path: Path,
    receipt: Path,
    *,
    commissioning: bool = False,
) -> dict[str, Any]:
    """Check the deployment and graph without opening devices."""
    config = json.loads(config_path.read_text())
    gaps = validate_hardware(config, commissioning=commissioning)
    if config_path.is_relative_to(paths.CONFIGS_DIR):
        gaps.append("Use a running configuration outside configs/")
    try:
        tool_frames.controller_transforms(config_path)
    except (OSError, KeyError, TypeError, ValueError) as error:
        gaps.append(f"Controller calibration evidence: {error}")
    binding = None
    try:
        binding = json.loads(receipt.read_text())
        manifest = json.loads((package / "manifest.json").read_text())
        if (
            binding["schema"] != DEPLOYMENT_SCHEMA
            or binding["backend"] != ENTRYPOINT
            or binding["manifest_sha256"] != digest(package / "manifest.json")
            or binding["config_sha256"] != digest(config_path)
            or binding["code_sha256"] != code_hashes()
            or binding["input_sha256"] != task_graph.source_hashes()
            or binding["runtime"] != gap_cycle.runtime_info()
            or binding["resources_sha256"] != resource_hashes(config)
            or binding["files"] != manifest["files"]
        ):
            gaps.append(
                "Deployment binding changed; bind the reviewed deployment again"
            )
        for name in ("workflow.json", "skill_policy.json"):
            if digest(package / name) != binding["files"][name]:
                gaps.append(f"Policy artifact changed: {name}")
        skill_policy.load(package / "skill_policy.json")
        connector = task_graph.TaskConnector()
        try:
            gap_cycle.validate_graph(package / "workflow.json", connector)
        finally:
            connector.close()
    except (OSError, KeyError, TypeError, ValueError) as error:
        gaps.append(f"Deployment receipt or policy is unavailable: {error}")
    return {
        "schema": "usb_online_preflight_v1",
        "backend": ENTRYPOINT,
        "package": str(package),
        "config": str(config_path),
        "deployment": str(receipt),
        "commissioning": commissioning,
        "ready_to_execute": not gaps,
        "gripper_execution": {
            "mode": {
                role: config.get("online_backend", {})
                .get("arms", {})
                .get(role, {})
                .get("gripper_mode")
                for role in live_motion.ROLES
            },
            "policy_close_angle_used": False,
            "acceptance_basis": (
                "operator_confirmed_same_workcell_history"
                if gripper_history.validated(config)
                else "physical_acceptance"
            ),
        },
        "blockers": gaps,
        "calibration_basis": (
            "supplied_source_for_commissioning"
            if commissioning
            and config.get("online_backend", {}).get("scene", {}).get("kind")
            in ("calibrated_rgbd", "registered_rgbd")
            else "physical_acceptance"
        ),
        "notes": (
            [
                "Supplied calibration is reused; physical acceptance flags "
                "are unchanged.",
                "Imported motion settings remain candidates; gripper history "
                "is reused only with operator confirmation and valid sources.",
            ]
            if config.get("online_backend", {}).get("calibration_import")
            else []
        ),
        "changed_since_simulation": None
        if binding is None
        else binding.get("changed_since_simulation"),
        "devices_opened": 0,
        "hardware_commands_sent": 0,
    }


def _previous_output_residual(
    output: Path, package: Path, config_hash: str
) -> dict[str, Any] | None:
    """Read the last verified tray correction, ignoring incomplete attempts."""
    timestamp = re.compile(r"\d{8}T\d{12}Z")
    if (
        output.parent.name != "usb_real_runs"
        or not timestamp.fullmatch(output.name)
    ):
        return None
    inventory = None
    for directory in sorted(output.parent.iterdir(), reverse=True):
        if directory >= output or not timestamp.fullmatch(directory.name):
            continue
        path = directory / "run.json"
        evidence = directory / "evidence.jsonl"
        if directory.is_symlink() or path.is_symlink() or evidence.is_symlink():
            return None
        try:
            summary = json.loads(path.read_text())
            if (
                summary["schema"] != "usb_online_run_v1"
                or summary["config_sha256"] != config_hash
                or summary["package"] != str(package)
            ):
                return None
            completed = sorted(summary["completed_usb_ids"])
            if any(
                item["stage"] == "prepare"
                for item in summary["completed_skills"]
            ):
                if not completed or (
                    inventory is not None and inventory != completed
                ):
                    return None
                inventory = completed
            verified = [
                item["usb_id"]
                for item in summary["completed_skills"]
                if item["stage"] == "verify_output"
            ]
            if not verified:
                continue
            # A later abort may follow a completed, independently verified USB.
            # Never take an offset from the subsequent failed insertion.
            with evidence.open() as stream:
                observation = verification = update = None
                for line in stream:
                    event = json.loads(line)
                    if event["event"] == "observation":
                        observation = event
                        verification = None
                    elif event["event"] in (
                        "seating_verified",
                        "seating_verified_physical_insertion",
                    ):
                        verification = event
                    elif event["event"] == "learned_insertion_residual_reset":
                        update = None
                    elif event["event"] == "learned_insertion_residual_updated":
                        if (
                            not observation
                            or not verification
                            or verification["location"] != "output"
                            or event["fixture"] != "output"
                            or verification.get(
                                "frame_id", observation["frame_id"]
                            ) != observation["frame_id"]
                        ):
                            return None
                        items = observation["inventory"].items()
                        update = {
                            "run": path.parent.name,
                            "id": verification["id"],
                            "inventory": sorted(
                                key for key, value in items if value == "output"
                            ),
                            "fixture_pose": observation["fixtures"]["output"],
                            "local_xy_m": event["residual_local_xy_m"],
                            "count": event["samples"],
                        }
                        verification = None
            if (
                update
                and update["id"] == verified[-1]
                and verified[-1] in completed
                and update["inventory"] == completed
            ):
                return update
            return None
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            return None
    return None


def run(
    package: Path,
    config_path: Path,
    output: Path,
    *,
    commissioning: bool,
    receipt: Path | None = None,
    demo_path: Path | None = None,
    console_port: int | None = None,
) -> dict[str, Any]:
    """Execute a checked deployment and retain evidence on every exit."""
    preflight = check(
        package,
        config_path,
        receipt or deployment_path(config_path),
        commissioning=commissioning,
    )
    if not preflight["ready_to_execute"]:
        raise PermissionError(json.dumps(preflight["blockers"]))
    config = json.loads(config_path.read_text())
    config_hash = digest(config_path)
    mapping_path = config_path.with_suffix(".output-mapping.json")
    mapping = usb_plan.load_mapping(mapping_path)
    if (
        console_port is not None or mapping != usb_plan.SLOTS
    ) and config["online_backend"]["scene"]["kind"] != "registered_rgbd":
        raise ValueError("USB 交互调度要求 registered_rgbd 场景")
    output.mkdir(parents=True, exist_ok=False)
    operator = None
    server = None
    backend = None
    connector = None
    demo = None
    recording = None
    success = False
    failure = None
    interrupted = False
    handlers = {}

    def interrupt(signum: int, frame: object) -> None:
        del frame
        raise KeyboardInterrupt(f"Received signal {signum}")

    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            handlers[signum] = signal.signal(signum, interrupt)
        if console_port is not None:
            operator = usb_supervisor.Supervisor(output)
            server = monitor_server.start_console(
                operator, config_path, console_port
            )
        backend = online_backend.OnlineBackend(
            config,
            skill_policy.load(package / "skill_policy.json"),
            output,
            commissioning=commissioning,
            output_history=_previous_output_residual(
                output, package, config_hash
            ),
        )
        backend.output_mapping = mapping
        backend.plan_path = mapping_path
        backend.operator = operator
        if demo_path is not None:
            demo = demo_recorder.HeadDemo(demo_path)
            demo.start(backend.cameras)
        connector = task_graph.TaskConnector(backend)
        success = (
            task_graph.execute_graph(
                package / "workflow.json", connector, output
            )
            and connector.episode_complete
        )
        failure = connector.failure
    except BaseException as error:
        interrupted = isinstance(error, KeyboardInterrupt)
        failure = f"{type(error).__name__}: {error}"
    finally:
        try:
            if backend is not None:
                backend.close()
        finally:
            for signum, handler in handlers.items():
                signal.signal(signum, handler)
            if demo is not None:
                try:
                    recording = demo.close()
                except Exception as error:
                    recording = {"path": str(demo.path), "error": str(error)}
    summary = {
        "schema": "usb_online_run_v1",
        "success": success,
        "failure": failure,
        "interrupted": interrupted,
        "commissioning": commissioning,
        "hardware_acceptance_updated": False,
        "config_sha256": config_hash,
        "package": str(package),
        "completed_usb_ids": []
        if backend is None
        else sorted(backend.complete),
        "completed_skills": [] if connector is None else connector.completed,
        "cleanup_errors": [] if backend is None else backend.cleanup_errors,
    }
    if recording is not None:
        summary["head_demo"] = recording
    if operator is not None and operator.plan is not None:
        summary["operator_plan"] = operator.plan.pairs()
        summary["output_mapping"] = operator.plan.mapping
    if summary["cleanup_errors"]:
        summary["success"] = False
    try:
        save_new(output / "run.json", summary)
        if server is not None:
            operator.finish(summary)
    finally:
        if operator is not None:
            operator.close()
        if server is not None:
            server.shutdown()
            server.server_close()
    return summary


def main(argv: abc.Sequence[str] | None = None) -> int:
    """Dispatch offline preparation or explicitly requested live operations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=(
            "init",
            "bind",
            "check",
            "run",
            "observe",
            "empty-reference",
            "teach",
            "service-check",
            "evidence-scope",
            "import-calibration",
            "enable-registration",
            "localize",
            "layout-check",
            "depth-check",
        ),
    )
    parser.add_argument("--config", type=Path, default=tool_frames.HARDWARE)
    parser.add_argument("--package", "--output", type=Path, default=PACKAGE)
    parser.add_argument("--deployment", type=Path)
    parser.add_argument("--save-config", type=Path)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--role", choices=live_motion.ROLES)
    parser.add_argument(
        "--usb-id", choices=[f"usb_{index}" for index in range(12)]
    )
    parser.add_argument("--target", choices=("park", "transit"), default="park")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Wait for the operator to confirm USB order in the local UI",
    )
    parser.add_argument("--console-port", type=int, default=8766)
    parser.add_argument(
        "--record-demo",
        action="store_true",
        help="Record cached head camera frames in the project's demos folder",
    )
    parser.add_argument("--demo-dir", type=Path, help="Override demos folder")
    parser.add_argument("--commissioning", action="store_true")
    args = parser.parse_args(argv)
    if args.interactive and args.action != "run":
        parser.error("--interactive is only supported by real-infer")
    if not 1 <= args.console_port <= 65535:
        parser.error("--console-port must be in 1..65535")
    if args.demo_dir is not None and not args.record_demo:
        parser.error("--demo-dir requires --record-demo")
    if args.record_demo and args.action != "run":
        parser.error("--record-demo is only supported by real-infer")
    if args.capture is not None and args.action != "depth-check":
        parser.error("--capture is only supported by depth-check")
    try:
        config_path = resolve(args.config)
        package = resolve(args.package)
        receipt = (
            resolve(args.deployment)
            if args.deployment
            else deployment_path(config_path)
        )
        if args.action == "init":
            if args.save_config is None:
                raise ValueError(
                    "--save-config outside the project configs/ is required"
                )
            destination = resolve(args.save_config)
            if destination.is_relative_to(paths.CONFIGS_DIR):
                raise ValueError("Run configurations must be outside configs/")
            config = template(json.loads(config_path.read_text()))
            save_new(destination, config)
            result = {
                "config": str(destination),
                "hardware_control_authorized": False,
            }
        elif args.action in ("import-calibration", "enable-registration"):
            destination = (
                resolve(args.save_config) if args.save_config else config_path
            )
            if destination.is_relative_to(paths.CONFIGS_DIR):
                raise ValueError(
                    "Import into a running config outside configs/"
                )
            config = json.loads(config_path.read_text())
            config = (
                supplied_calibration.import_configuration(config)
                if args.action == "import-calibration"
                else scene_registration.configure(config)
            )
            if destination == config_path:
                tool_frames.save_json(destination, config)
            else:
                save_new(destination, config)
            result = {
                "config": str(destination),
                "scene_kind": config["online_backend"]["scene"]["kind"],
                "imported_fields": list(
                    config["online_backend"]["calibration_import"]["fields"]
                ),
                "unresolved_references": config["online_backend"][
                    "calibration_import"
                ]["unresolved_references"],
                "hardware_control_authorized": config.get(
                    "hardware_control_authorized"
                ),
                "physical_acceptance_updated": False,
                "devices_opened": 0,
                "hardware_commands_sent": 0,
            }
        elif args.action == "bind":
            result = bind(package, config_path, receipt)
        elif args.action == "service-check":
            config = json.loads(config_path.read_text())
            health, signature = scene_rgbd.service_health(
                config["online_backend"]["scene"]
            )
            result = {
                "foundationpose_models_sha256": signature,
                "health": health,
                "hardware_commands_sent": 0,
                "physical_acceptance_updated": False,
            }
            if args.save is not None:
                save_new(resolve(args.save), result)
        elif args.action == "evidence-scope":
            config = json.loads(config_path.read_text())
            result = {
                "measurement_scope_sha256": measurement_scope(config),
                "physical_acceptance_updated": False,
                "devices_opened": 0,
                "hardware_commands_sent": 0,
            }
            if args.save is not None:
                save_new(resolve(args.save), result)
        elif args.action in (
            "empty-reference",
            "teach",
            "observe",
            "localize",
            "layout-check",
            "depth-check",
        ):
            config = json.loads(config_path.read_text())
            if args.action == "teach":
                if args.role is None:
                    raise ValueError("--role is required")
                arm_config = config["arms"][args.role]
                with realman.RealManArm(
                    arm_config["ip"], arm_config["port"], read_only=True
                ) as arm:
                    frames = arm.frame_transforms()
                    live_motion.verify_frames(frames, arm_config, args.role)
                    state = arm.state()
                    live_motion.verify_frames(
                        arm.frame_transforms(), arm_config, args.role
                    )
                pose = live_scene.rigid(
                    arm_config["T_world_real_base"]
                ) @ live_scene.pose_matrix(state.tcp_pose)
                result = {
                    "role": args.role,
                    "target": args.target,
                    "T_world_controller_tcp": pose.tolist(),
                    "joints_deg": list(state.joints),
                    "gripper_feedback": state.gripper,
                    "captured_at_unix_s": state.timestamp,
                    "controller_frames": frames,
                    "physical_acceptance_updated": False,
                    "motion_commands_sent": 0,
                }
            else:
                source = scene_calibrated.create_source(
                    config, load_reference=args.action != "empty-reference"
                )
                head_config = config["perception"]["cameras"]["head"]
                if args.capture is not None:
                    frames = {
                        "head": cad_pointcloud.load_capture(
                            resolve(args.capture)
                        )
                    }
                else:
                    with camera.CameraManager([head_config]) as cameras:
                        cameras.warmup(frames=15)
                        frames = cameras.snapshot_by_position(timeout_ms=5000)
                if args.output_dir is not None:
                    scene_registration.RegisteredSceneSource.save_capture(
                        frames["head"], resolve(args.output_dir)
                    )
                if args.action == "empty-reference":
                    if args.save is None:
                        raise ValueError("--save NEW_PATH.npz is required")
                    value = source.save_empty_reference(
                        frames["head"], resolve(args.save)
                    )
                    result = {
                        "empty_reference": str(resolve(args.save)),
                        "sha256": value,
                        "physically_accepted": False,
                    }
                elif args.action == "localize":
                    if not isinstance(
                        source, scene_registration.RegisteredSceneSource
                    ):
                        raise ValueError("localize requires registered_rgbd")
                    try:
                        result = source.localize(frames["head"])
                    except ValueError as error:
                        result = {
                            "schema": "usb_live_fixture_registration_v1",
                            "frame_id": frames["head"].frame_id,
                            "success": False,
                            "blockers": [str(error)],
                            "registration": source.registration_evidence,
                            "inventory_verified": False,
                            "physical_acceptance_updated": False,
                            "motion_commands_sent": 0,
                            "gripper_commands_sent": 0,
                        }
                elif args.action == "depth-check":
                    if not isinstance(
                        source, scene_calibrated.CalibratedSceneSource
                    ):
                        raise ValueError(
                            "depth-check requires calibrated or "
                            "registered RGB-D"
                        )
                    result = source.inspect_depth(
                        frames["head"], offline=args.capture is not None
                    )
                else:
                    observation = source.observe(
                        frames, {"active_usb_id": args.usb_id}
                    )
                    result = {
                        "frame_id": observation.frame_id,
                        "inventory": {
                            key: value.location
                            for key, value in observation.objects.items()
                        },
                        "lamp": observation.lamp,
                        "objects": {
                            key: {
                                "T_world_usb": value.world_pose.tolist(),
                                "pose_measured": value.pose_measured,
                            }
                            for key, value in observation.objects.items()
                        },
                        "fixture_pose_source": observation.fixture_pose_source,
                        "fixtures": {
                            name: pose.tolist()
                            for name, pose in observation.fixtures.items()
                        },
                        "registration": getattr(
                            source, "registration_evidence", None
                        ),
                        "motion_commands_sent": 0,
                    }
                    if args.action == "layout-check":
                        states = {}
                        for role in live_motion.ROLES:
                            arm_config = config["arms"][role]
                            with realman.RealManArm(
                                arm_config["ip"],
                                arm_config["port"],
                                read_only=True,
                            ) as arm:
                                live_motion.verify_frames(
                                    arm.frame_transforms(), arm_config, role
                                )
                                states[role] = arm.state()
                        planner = registered_motion.RegisteredPlanner(config)
                        planner.update(
                            observation,
                            active=None,
                            held_role=None,
                            relative=None,
                        )
                        blockers = []
                        try:
                            planner.synchronize(states)
                            planner.check_layout(
                                skill_policy.load(
                                    package / "skill_policy.json"
                                ).approach_height_m
                            )
                        except ValueError as error:
                            blockers.append(str(error))
                        result.update(
                            success=not blockers,
                            layout_reachability_passed=not blockers,
                            blockers=blockers,
                            physical_acceptance_updated=False,
                            gripper_commands_sent=0,
                        )
            if args.save is not None and args.action != "empty-reference":
                save_new(resolve(args.save), result)
        else:
            result = check(
                package, config_path, receipt, commissioning=args.commissioning
            )
            if args.save is not None:
                save_new(resolve(args.save), result)
            if args.action == "run" and args.execute:
                if not result["ready_to_execute"]:
                    print(json.dumps(result, ensure_ascii=False, indent=2))
                    return 1
                stamp = datetime.datetime.now(datetime.timezone.utc).strftime(
                    "%Y%m%dT%H%M%S%fZ"
                )
                output = (
                    resolve(args.output_dir)
                    if args.output_dir
                    else config_path.parent / "usb_real_runs" / stamp
                )
                demo_path = None
                if args.record_demo:
                    directory = (
                        args.demo_dir.expanduser().absolute()
                        if args.demo_dir is not None
                        else paths.REPO_ROOT / "demos"
                    )
                    demo_path = directory / f"head_demo_{stamp}.mp4"
                result = run(
                    package,
                    config_path,
                    output,
                    commissioning=args.commissioning,
                    receipt=receipt,
                    demo_path=demo_path,
                    console_port=(
                        args.console_port if args.interactive else None
                    ),
                )
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        if "ready_to_execute" in result:
            return 0 if result["ready_to_execute"] else 1
        return 0 if result.get("success", True) else 1
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        ImportError,
        RuntimeError,
    ) as error:
        if args.action in (
            "observe",
            "localize",
            "layout-check",
            "depth-check",
        ):
            result = {
                "schema": "usb_readonly_diagnostic_v1",
                "success": False,
                "action": args.action,
                "config": str(resolve(args.config)),
                "blockers": [str(error)],
                "physical_acceptance_updated": False,
                "motion_commands_sent": 0,
                "gripper_commands_sent": 0,
                "tool_switches": 0,
            }
            if args.save is not None:
                destination = resolve(args.save)
                if not destination.exists():
                    save_new(destination, result)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 1
        print(f"Real deployment failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
