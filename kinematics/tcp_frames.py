"""Rigid transforms between the recorded 100 mm TCP and the physical.

grasp TCP.

T_parent_child maps child coordinates into parent coordinates. Capture poses
remain in their original convention; changing TCP never changes joint
angles.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import transform as spatial_transform

from common import paths

ROOT = paths.REPO_ROOT
PHYSICAL_MODEL = ROOT / "simulation/usb_cycle/model.xml"


def fixed_site_pose(root: ET.Element, side: str, suffix: str) -> np.ndarray:
    """Read a rigid site pose relative to link_7, including all fixed.

    mounts.

    Args:
        root: Root for this operation.
        side: Model arm name, left or right.
        suffix: Suffix for this operation.

    Returns:
        Computed coordinates or samples in the established frame convention.

    Raises:
        ValueError: Input values violate the required conventions.
    """
    parents = {child: parent for parent in root.iter() for child in parent}
    site = next(
        (s for s in root.iter("site") if s.get("name") == f"{side}_{suffix}"),
        None,
    )
    if site is None:
        raise ValueError(f"Missing {side}_{suffix}")
    chain = []
    node = site
    while node is not None and node.get("name") != f"{side}_link_7":
        if node.find("joint") is not None or node.find("freejoint") is not None:
            raise ValueError("TCP must be rigid relative to the flange")
        chain.append(node)
        node = parents.get(node)
    if node is None:
        raise ValueError(("TCP is not a descendant of the requested flange"))
    result = np.eye(4)
    for node in reversed(chain):
        if any(
            key in node.attrib
            for key in ("euler", "axisangle", "xyaxes", "zaxis")
        ):
            raise ValueError(
                "TCP mount requires explicit quaternion orientation"
            )
        local = np.eye(4)
        local[:3, 3] = np.fromstring(node.get("pos", "0 0 0"), sep=" ")
        q = np.fromstring(node.get("quat", "1 0 0 0"), sep=" ")
        local[:3, :3] = spatial_transform.Rotation.from_quat(
            q[[1, 2, 3, 0]]
        ).as_matrix()
        result = result @ local
    return result


def recorded_to_grasp(
    t_flange_recorded: np.ndarray, t_flange_grasp: np.ndarray
) -> np.ndarray:
    """Compute the recorded TCP to physical grasp TCP transform.

    Args:
        t_flange_recorded: T flange recorded for this operation.
        t_flange_grasp: T flange grasp for this operation.

    Returns:
        Computed coordinates or samples in the established frame convention.
    """
    return np.linalg.inv(np.asarray(t_flange_recorded)) @ np.asarray(
        t_flange_grasp
    )


def grasp_from_recorded(
    t_base_recorded: np.ndarray, t_recorded_grasp: np.ndarray
) -> np.ndarray:
    """Convert a recorded TCP pose into the physical grasp pose.

    Args:
        t_base_recorded: T base recorded for this operation.
        t_recorded_grasp: T recorded grasp for this operation.

    Returns:
        Computed coordinates or samples in the established frame convention.
    """
    return np.asarray(t_base_recorded) @ np.asarray(t_recorded_grasp)


def recorded_from_grasp(
    t_base_grasp: np.ndarray, t_recorded_grasp: np.ndarray
) -> np.ndarray:
    """Convert a physical grasp pose into the recorded TCP pose.

    Args:
        t_base_grasp: T base grasp for this operation.
        t_recorded_grasp: T recorded grasp for this operation.

    Returns:
        Computed coordinates or samples in the established frame convention.
    """
    return np.asarray(t_base_grasp) @ np.linalg.inv(
        np.asarray(t_recorded_grasp)
    )


def definitions(
    model_path: Path = PHYSICAL_MODEL,
    recorded_overrides: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Read both arm TCP definitions from the physical model.

    Args:
        model_path: MuJoCo XML model used to define the physical geometry.
        recorded_overrides: Recorded overrides for this operation.

    Returns:
        Computed result with the existing schema and coordinate conventions.
    """
    root = ET.parse(model_path).getroot()
    result = {}
    for side in ("left", "right"):
        recorded = (
            np.asarray(recorded_overrides[side])
            if recorded_overrides
            else fixed_site_pose(root, side, "recorded_tcp")
        )
        grasp = fixed_site_pose(root, side, "cycle_grasp")
        result[side] = {
            "T_flange_recorded_tcp": recorded.tolist(),
            "T_flange_grasp_tcp": grasp.tolist(),
            "T_recorded_tcp_grasp_tcp": recorded_to_grasp(
                recorded, grasp
            ).tolist(),
            "recorded_nominal_flange_z_mm": 100.0,
            "grasp_flange_xyz_mm": (grasp[:3, 3] * 1000).tolist(),
            "flange_local_delta_xyz_mm": (
                (grasp[:3, 3] - recorded[:3, 3]) * 1000
            ).tolist(),
            "recorded_definition": (
                "User confirmed collection used the 100 mm virtual TCP."
            ),
            "grasp_definition": (
                "Current cycle_grasp site, approximately 211.1 mm "
                "along model flange Z; CAD definition, not "
                "independent real TCP metrology."
            ),
        }
    return result


def conversion_manifest(
    frames: dict[str, Any], model_path: Path = PHYSICAL_MODEL
) -> dict[str, Any]:
    """Describe TCP conventions and record the source model digest.

    Args:
        frames: Frames for this operation.
        model_path: MuJoCo XML model used to define the physical geometry.

    Returns:
        Computed result with the existing schema and coordinate conventions.
    """
    import hashlib

    return {
        "schema": "recorded100_to_grasp211_v1",
        "transform_convention": "T_parent_child maps child into parent",
        "user_confirmed_capture_tcp_flange_z_mm": 100.0,
        "physical_grasp_tcp_flange_z_mm_approx": 211.1,
        "model_path": str(model_path),
        "model_sha256": hashlib.sha256(
            Path(model_path).read_bytes()
        ).hexdigest(),
        "arms": frames,
        "forward": (
            "T_base_grasp = T_base_recorded @ "
            "inverse(T_flange_recorded) @ T_flange_grasp"
        ),
        "inverse_for_controller_configured_at_100mm": (
            "T_base_recorded_target = T_base_grasp_target @ "
            "inverse(T_recorded_grasp)"
        ),
        "offset_coordinates": (
            "The approximately 111.1 mm difference is along "
            "flange Z. Recorded TCP axes include rotations; do "
            "not add 0.1111 to world Z or recorded local Z."
        ),
        "joint_states": "Measured joint angles remain unchanged.",
        "real_tcp_accuracy_verified": False,
    }
