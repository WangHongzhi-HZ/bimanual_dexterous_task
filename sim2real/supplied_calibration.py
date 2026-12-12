"""Derive online geometry from supplied calibration without physical claims."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import numpy as np
from scipy.spatial import transform

from calibration import hardware
from common import paths
from sim2real import live_motion
from sim2real import live_scene

SCHEMA = "usb_supplied_online_calibration_v1"
SOURCE_MODEL = hardware.PARAMETERS.parent / "model/training.xml"
ROBOT = (
    paths.INPUTS_DIR
    / "core_assets_candidate001_20261026/robot_R2/RM75-6FB.urdf"
)
REFERENCE = paths.SIMULATION_DIR / (
    "usb_cycle/development_0000/cartesian_reference.offline.jsonl"
)
REFERENCE_IMAGE = (
    paths.CALIBRATION_DIR / "head_20261118_143128/head_rgb_real.jpg"
)
REFERENCE_LAYOUT = paths.REPLAY_DIR / "20261118_143128/calibration.json"


def file_hash(path: Path) -> str:
    """Hash an exact supplied or derived source file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def value_hash(value: object) -> str:
    """Hash finite JSON values independently of indentation."""
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def _pose(element: ElementTree.Element) -> np.ndarray:
    """Read metre positions and MJCF wxyz quaternions without compilation."""
    if any(
        name in element.attrib
        for name in ("euler", "axisangle", "xyaxes", "zaxis")
    ):
        raise ValueError("Supplied geometry requires explicit quaternions")
    result = np.eye(4)
    result[:3, 3] = np.fromstring(element.get("pos", "0 0 0"), sep=" ")
    quaternion = np.fromstring(element.get("quat", "1 0 0 0"), sep=" ")
    result[:3, :3] = transform.Rotation.from_quat(
        quaternion[[1, 2, 3, 0]]
    ).as_matrix()
    return live_scene.rigid(result)


def _fixture_pose(item: dict[str, Any]) -> np.ndarray:
    """Use the supplied fixture position and yaw in its established gauge."""
    result = np.eye(4)
    result[:3, 3] = item["position_m"]
    result[:3, :3] = transform.Rotation.from_euler(
        "z", item["yaw_rad"]
    ).as_matrix()
    return live_scene.rigid(result)


def _floor(
    root: ElementTree.Element, name: str
) -> tuple[np.ndarray, np.ndarray]:
    """Read the actual supplied support, rather than a rehearsal relocation."""
    element = root.find(f".//geom[@name='{name}']")
    if element is None or element.get("type") != "box":
        raise ValueError(f"Supplied support box is unavailable: {name}")
    size = np.fromstring(element.get("size", ""), sep=" ")
    if size.shape != (3,) or not np.all(size > 0):
        raise ValueError(f"Invalid supplied support size: {name}")
    return _pose(element), size


def _detector_opening_center(body: ElementTree.Element) -> np.ndarray:
    """Read the detector aperture centre from the supplied four lid boxes."""
    corners = []
    for element in body.findall("geom"):
        if (
            element.get("type") != "box"
            or not element.get("name", "").startswith("test_cad_lid_")
        ):
            continue
        extent = np.fromstring(element.get("size", ""), sep=" ")
        if extent.shape != (3,) or not np.all(extent > 0):
            raise ValueError("Invalid supplied detector lid geometry")
        pose = _pose(element)
        radius = np.abs(pose[:3, :3]) @ extent
        corners.extend([pose[:3, 3] - radius, pose[:3, 3] + radius])
    if not corners:
        raise ValueError("Supplied detector aperture geometry is missing")

    bounds = np.asarray(corners)
    centre = []
    for axis in (0, 1):
        edges = np.unique(np.round(bounds[:, axis], 12))
        gaps = np.diff(edges)
        if len(gaps) < 3:
            raise ValueError("Supplied detector aperture is incomplete")
        # The outer gaps span the lid sides; the widest inner gap is the
        # rectangular USB aperture.
        index = int(np.argmax(gaps[1:-1])) + 1
        centre.append((edges[index] + edges[index + 1]) / 2)
    return np.asarray(centre)


def _reference_parks(config: dict[str, Any]) -> dict[str, np.ndarray]:
    """Convert simulation clear poses into candidates for controller TCPs."""
    phases = {}
    with REFERENCE.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["phase"] in (
                "source_clear_shared_space",
                "destination_clear",
            ):
                phases[row["phase"]] = row
    result = {}
    for role, phase in zip(
        live_motion.ROLES,
        ("source_clear_shared_space", "destination_clear"),
    ):
        item = phases[phase]["arms"][role]
        arm = config["arms"][role]
        recorded = np.eye(4)
        recorded[:3, 3] = item["tcp_position_base_m"]
        recorded[:3, :3] = transform.Rotation.from_quat(
            item["tcp_quaternion_xyzw"]
        ).as_matrix()
        result[role] = (
            live_scene.rigid(arm["T_world_real_base"])
            @ recorded
            @ np.linalg.inv(live_scene.rigid(arm["T_real_flange_recorded_tcp"]))
            @ live_scene.rigid(arm["T_real_flange_controller_tcp"])
        )
    return result


def import_configuration(config: dict[str, Any]) -> dict[str, Any]:
    """Reuse supplied geometry and fill missing candidates with provenance.

    Calibration flags and hardware authorization retain their input values.
    Simulation clear poses are candidates requiring motion-envelope acceptance.
    Feedback fits are never inverted into actuator command mappings.
    """
    hardware.validate(config)
    result = copy.deepcopy(config)
    settings = result["online_backend"]
    workcell_path = (
        paths.REPO_ROOT
        / config["calibration_sources"]["files"]["workcell"]["path"]
    )
    workcell = json.loads(workcell_path.read_text())
    root = ElementTree.parse(SOURCE_MODEL).getroot()
    geom = root.find(".//geom[@name='usb_0_visual_housing']")
    if geom is None:
        raise ValueError("Supplied USB CAD/body frame relationship is missing")
    body_cad = _pose(geom)
    if not np.allclose(body_cad[:3, 3], 0):
        raise ValueError("USB CAD origin differs from the supplied body origin")
    half = np.array([0.0061, 0.0195, 0.0023])
    sources = {
        str(path.resolve()): file_hash(path)
        for path in (
            workcell_path,
            SOURCE_MODEL,
            ROBOT,
            REFERENCE,
            REFERENCE_IMAGE,
            REFERENCE_LAYOUT,
            hardware.MECHANISM,
            paths.SIMULATION_DIR / "usb_cycle.py",
        )
    }
    fields: dict[str, Any] = {}
    reference_layout = json.loads(REFERENCE_LAYOUT.read_text())

    def record(
        path: str, value: object, basis: str, *, kind: str = "calibration"
    ) -> None:
        fields[path] = {
            "sha256": value_hash(value),
            "basis": basis,
            "kind": kind,
        }

    fixtures = {}
    targets: dict[str, list[np.ndarray]] = {
        name: [] for name in live_scene.FIXTURES
    }
    for name, original in (
        ("source", "source"),
        ("output", "output"),
        ("detector", "tester"),
    ):
        world_fixture = _fixture_pose(workcell["fixtures"][original])
        floor, size = _floor(
            root, "test_floor" if name == "detector" else f"{name}_floor"
        )
        if not np.allclose(
            floor[:2, 3], world_fixture[:2, 3], atol=1e-6, rtol=0
        ):
            raise ValueError(f"{name} CAD floor and calibrated anchor differ")
        floor_top = floor[2, 3] + size[2]
        local_height = floor_top - world_fixture[2, 3] + half[1]
        body = root.find(f".//body[@name='{original}']")
        if body is None:
            raise ValueError(f"Missing supplied fixture geometry: {original}")
        corners = []
        for box in body.iter("geom"):
            if box.get("type") != "box":
                continue
            extent = np.fromstring(box.get("size", ""), sep=" ")
            pose = np.linalg.inv(world_fixture) @ _pose(box)
            # A rotated box's axis-aligned extent is abs(R) @ half-size.
            radius = np.abs(pose[:3, :3]) @ extent
            corners.extend([pose[:3, 3] - radius, pose[:3, 3] + radius])
        bounds = np.asarray(corners)
        fixture: dict[str, Any] = {
            "T_world_fixture": world_fixture.tolist(),
            "T_world_fixture_in_reference_image": (
                live_scene.rigid(reference_layout["fixture_output_transform"])
                @ world_fixture
                if name == "output"
                else world_fixture
            ).tolist(),
            "bounds_fixture_m": [
                bounds.min(axis=0).tolist(),
                bounds.max(axis=0).tolist(),
            ],
        }
        if name == "detector":
            target = body_cad.copy()
            opening_world_xy = _detector_opening_center(body)
            target[:2, 3] = world_fixture[:2, :2].T @ (
                opening_world_xy - world_fixture[:2, 3]
            )
            target[2, 3] = local_height
            settings["T_detector_usb_target"] = target.tolist()
            record(
                "online_backend.T_detector_usb_target",
                target.tolist(),
                (
                    "supplied lid aperture centre, socket floor and USB half "
                    "length; supplied CAD axes"
                ),
            )
            targets[name].append(world_fixture @ target)
        else:
            entries = []
            for row in range(3):
                for column in range(4):
                    target = body_cad.copy()
                    target[:3, 3] = [
                        -0.051 + 0.034 * column,
                        0.05 - 0.05 * row,
                        local_height,
                    ]
                    entries.append(
                        {
                            "slot": [row, column],
                            "T_fixture_usb_target": target.tolist(),
                        }
                    )
                    targets[name].append(world_fixture @ target)
            fixture["slots"] = entries
        fixtures[name] = fixture
        result["perception"][
            "detector_pose" if name == "detector" else f"{name}_tray_pose"
        ] = world_fixture.tolist()
    scene = settings["scene"]
    # Keep service, confidence and freshness settings; remove marker-only data.
    for name in (
        "marker_dictionary",
        "marker_reprojection_limit_px",
        "reference_fixture_tolerance_m",
        "reference_fixture_tolerance_rad",
        "empty_reference",
        "empty_reference_sha256",
    ):
        scene.pop(name, None)
    scene.update(
        kind="calibrated_rgbd",
        fixture_pose_source="supplied_fixed_calibration_with_image_checks",
        reference_image=str(REFERENCE_IMAGE.resolve()),
        reference_image_sha256=file_hash(REFERENCE_IMAGE),
        fixture_feature_minimum_inliers=12,
        fixture_feature_maximum_shift_px=3.0,
        fixture_feature_minimum_coverage=0.15,
        reference_fixture_tolerance_m=settings["fixture_drift_m"],
        reference_fixture_tolerance_rad=settings["fixture_drift_rad"],
        fixtures=fixtures,
        usb_half_extents_m=half.tolist(),
        occupancy_usb_bounds_m=[
            [-float(half[0]), 0.004, -float(half[2])],
            half.tolist(),
        ],
    )
    record(
        "online_backend.scene.fixtures",
        fixtures,
        "supplied fixture anchors, CAD support heights and 3x4 slot geometry",
    )
    record(
        "perception.T_world_head_camera",
        result["perception"]["T_world_head_camera"],
        "existing head calibration",
    )
    for name in (
        "reference_image",
        "reference_image_sha256",
        "usb_half_extents_m",
        "occupancy_usb_bounds_m",
    ):
        record(
            f"online_backend.scene.{name}",
            scene[name],
            "supplied head reference and USB CAD",
        )
    joints = ElementTree.parse(ROBOT).getroot()
    limits = []
    for index in range(1, 8):
        limit = joints.find(f"./joint[@name='joint_{index}']/limit")
        if limit is None:
            raise ValueError(f"Missing supplied joint_{index} limits")
        limits.append(
            np.rad2deg(
                [float(limit.attrib["lower"]), float(limit.attrib["upper"])]
            ).tolist()
        )
    parks = _reference_parks(result)
    body_grasp = np.eye(4)
    body_grasp[:3, :3] = [
        [0, 0, -1],
        [1, 0, 0],
        [0, -1, 0],
    ]
    body_grasp[2, 3] = 0.010
    for role in live_motion.ROLES:
        arm = result["arms"][role]
        online = settings["arms"][role]
        grasp_controller = np.linalg.inv(
            live_scene.rigid(arm["T_real_flange_grasp_tcp"])
        ) @ live_scene.rigid(arm["T_real_flange_controller_tcp"])
        grasp = np.linalg.inv(body_cad) @ body_grasp @ grasp_controller
        candidates = {
            "T_usb_controller_tcp": grasp.tolist(),
            "approach_height_offset_m": float(
                (body_grasp[:3, :3] @ grasp_controller[:3, 3])[2]
            ),
            "joint_limits_deg": limits,
            "park_world_tcp": parks[role].tolist(),
            "transit_world_tcp": [parks[role].tolist()],
        }
        role_targets = (
            targets["detector"]
            + targets["source" if role == "source_arm" else "output"]
        )
        positions = np.array(
            [(target @ grasp)[:3, 3] for target in role_targets]
            + [parks[role][:3, 3]]
        )
        low, high = positions.min(axis=0), positions.max(axis=0)
        high[2] = max(high[2], 0.18 + candidates["approach_height_offset_m"])
        candidates["tcp_bounds_world_m"] = [
            (low - 0.02).tolist(),
            (high + 0.02).tolist(),
        ]
        for name, value in candidates.items():
            if online.get(name) is None or online.get(name) == []:
                online[name] = value
            if name == "T_usb_controller_tcp":
                if not np.allclose(online[name], value, atol=1e-10, rtol=0):
                    raise ValueError(
                        f"{role} grasp differs from the supplied chain; "
                        "review its physical calibration before importing"
                    )
                record(
                    f"online_backend.arms.{role}.{name}",
                    value,
                    "supplied tool chain and policy grasp geometry",
                )
            else:
                record(
                    f"online_backend.arms.{role}.{name}",
                    value,
                    "URDF limits or simulation motion candidate",
                    kind="candidate",
                )
        feedback_path = (
            paths.REPLAY_DIR / f"multi_episode/gripper_{arm['model_arm']}.json"
        )
        feedback = json.loads(feedback_path.read_text())
        sources[str(feedback_path.resolve())] = file_hash(feedback_path)
        online["gripper_readback_calibration"] = {
            key: feedback[key]
            for key in (
                "drive_at_reading_84_rad",
                "slope_rad_per_reading",
                "reading_range",
                "scope",
            )
        }
        low, high = feedback["reading_range"]
        for name, value in (
            ("open_feedback_range", [int(high) - 2, int(high)]),
            ("grasp_feedback_range", [int(low), int(low) + 2]),
        ):
            if online.get(name) is None:
                online[name] = value
                record(
                    f"online_backend.arms.{role}.{name}",
                    value,
                    "historical feedback candidate; no command mapping",
                    kind="candidate",
                )
    settings["calibration_import"] = {
        "schema": SCHEMA,
        "sources_sha256": sources,
        "fields": fields,
        "unresolved_references": {
            name: workcell[name]
            for name in ("gripper_mapping", "fixture_contact_geometry")
        },
        "physical_acceptance_updated": False,
        "motion_candidates_require_acceptance": True,
    }
    validate_import(result)
    return result


def validate_import(config: dict[str, Any]) -> None:
    """Reject changed calibration inputs or edits to source-derived geometry."""
    hardware.validate(config)
    receipt = config["online_backend"]["calibration_import"]
    if receipt.get("schema") != SCHEMA:
        raise ValueError("Unsupported supplied calibration import")
    if not receipt.get("sources_sha256") or not receipt.get("fields"):
        raise ValueError("Supplied calibration import has no bound sources")
    required = {
        "online_backend.scene.fixtures",
        "online_backend.T_detector_usb_target",
        "perception.T_world_head_camera",
        *(
            f"online_backend.arms.{role}.T_usb_controller_tcp"
            for role in live_motion.ROLES
        ),
    }
    if not required <= receipt["fields"].keys():
        raise ValueError(
            "Supplied calibration import is missing geometry bindings"
        )
    for filename, signature in receipt["sources_sha256"].items():
        if file_hash(Path(filename)) != signature:
            raise ValueError(f"Imported calibration source changed: {filename}")
    for field, entry in receipt["fields"].items():
        if entry.get("kind") == "candidate":
            continue
        value = config
        for key in field.split("."):
            value = value[key]
        if value_hash(value) != entry["sha256"]:
            raise ValueError(
                f"Imported field changed; review its basis: {field}"
            )
