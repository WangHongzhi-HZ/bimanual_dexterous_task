#!/home/ym-gpu-3/miniforge3/bin/python
"""Constrain candidate USB geometry to the CAD seating model."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import trimesh
from scipy.spatial import transform as spatial_transform

from common import paths


def main(argv: Sequence[str] | None = None) -> int:
    """Run the module command line interface.

    Args:
        argv: Command arguments; None reads the process command line.

    Returns:
        Process exit status; zero indicates success.
    """
    root = paths.REPO_ROOT
    out = root / "replay/20261118_143128"
    raw = json.loads((out / "usb_initial_pose.json").read_text())
    source = Path(
        json.loads((out / "calibration.json").read_text())["source_model"]
    )
    scene = ET.parse(source).getroot()
    visual = next(
        g
        for g in scene.iter("geom")
        if g.get("name") == "visual_detector_usb_guide"
    )
    asset = next(
        m for m in scene.find("asset") if m.get("name") == visual.get("mesh")
    )
    mesh = trimesh.load(source.parent / asset.get("file"), process=True)
    mesh.apply_scale(np.fromstring(asset.get("scale", "1 1 1"), sep=" "))
    section = mesh.section(plane_origin=[0, 0, 0.030], plane_normal=[0, 0, 1])
    loops = []
    for curve in section.discrete:
        lower, upper = curve.min(axis=0), curve.max(axis=0)
        area = np.prod((upper - lower)[:2])
        if area > 1e-6:
            loops.append((area, (lower + upper) / 2))
    local_center = min(loops, key=lambda item: item[0])[1]
    quat = np.fromstring(visual.get("quat", "1 0 0 0"), sep=" ")
    rotation = spatial_transform.Rotation.from_quat(
        quat[[1, 2, 3, 0]]
    ).as_matrix()
    world_center = rotation @ local_center + np.fromstring(
        visual.get("pos"), sep=" "
    )
    floor = next(g for g in scene.iter("geom") if g.get("name") == "test_floor")
    floor_top = (
        np.fromstring(floor.get("pos"), sep=" ")[2]
        + np.fromstring(floor.get("size"), sep=" ")[2]
    )
    position = np.array(
        [
            world_center[0],
            world_center[1],
            floor_top + raw["envelope_dimensions_m"][2] / 2 + 0.0001,
        ]
    )
    yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2
    optical = json.loads(
        (
            root / ("calibration/head_20261118_143128/camera_calibration.json")
        ).read_text()
    )
    forward = np.array(optical["T_world_depth_cv"])[:3, 2]
    shift = position - np.array(raw["position_world_m"])
    depth_shift = float(shift @ forward)
    result = {
        **raw,
        "status": "CAD_seated_hypothesis_not_independent_ground_truth",
        "position_world_m": position.tolist(),
        "quaternion_wxyz": spatial_transform.Rotation.from_euler("z", yaw)
        .as_quat()[[3, 0, 1, 2]]
        .tolist(),
        "yaw_rad": float(yaw),
        "raw_depth_position_world_m": raw["position_world_m"],
        "translation_from_raw_depth_m": shift.tolist(),
        "equivalent_local_depth_correction_m": depth_shift,
        "shift_perpendicular_to_depth_axis_m": float(
            np.linalg.norm(shift - depth_shift * forward)
        ),
        "cad_guide_local_section_center_m": local_center.tolist(),
        "cad_support_floor_top_m": float(floor_top),
        "initial_floor_clearance_m": 0.0001,
        "additional_assumption": (
            "Initial USB is upright, centered and fully seated "
            "in the supplied CAD socket. Object-local "
            "reflective depth bias is allowed; this is not "
            "independently measured."
        ),
        "collision_geometry_changed_for_fit": False,
    }
    (out / "usb_initial_pose_constrained.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))

    return 0


if __name__ == "__main__":
    sys.exit(main())
