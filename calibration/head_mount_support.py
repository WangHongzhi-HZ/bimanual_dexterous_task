#!/home/ym-gpu-3/miniforge3/bin/python
"""Seat the head camera support on the calibrated bench frame."""

from __future__ import annotations

import functools
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np
import trimesh
from scipy.spatial import transform as spatial_transform

from common import paths

ROOT = paths.REPO_ROOT
CANONICAL = ROOT / (
    "inputs/core_assets_candidate001_20261026/source/usb_core_assets/model"
)
OUT = ROOT / "calibration/head_mount_support"


@functools.lru_cache(maxsize=32)
def mesh_data(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load cached mesh vertices and faces for geometric calibration.

    Args:
        path: Input or output path for this operation.

    Returns:
        Computed result with the existing schema and coordinate conventions.
    """
    mesh = trimesh.load(path, process=False)
    return np.asarray(mesh.vertices), np.asarray(mesh.faces)


def pose(element: ET.Element) -> tuple[np.ndarray, np.ndarray]:
    """Pose.

    Args:
        element: Element for this operation.

    Returns:
        Computed coordinates or samples in the established frame convention.
    """
    quat = np.fromstring(element.get("quat", "1 0 0 0"), sep=" ")
    return (
        spatial_transform.Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix(),
        np.fromstring(element.get("pos", "0 0 0"), sep=" "),
    )


def geometry(
    root: ET.Element, geom: ET.Element, model_dir: Path
) -> tuple[
    ET.Element, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Transform a mesh into the scene coordinate frame.

    Args:
        root: Root for this operation.
        geom: Geom for this operation.
        model_dir: Model dir for this operation.

    Returns:
        Computed coordinates or samples in the established frame convention.

    Raises:
        FileNotFoundError: The required task or environment condition is
            unavailable.
    """
    asset = next(
        m for m in root.iter("mesh") if m.get("name") == geom.get("mesh")
    )
    file = Path(asset.get("file"))
    candidates = (
        [file]
        if file.is_absolute()
        else [
            model_dir / file,
            CANONICAL / file,
            CANONICAL / "assets" / file.name,
        ]
    )
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        raise FileNotFoundError(str(file))
    vertices, faces = mesh_data(str(path.resolve()))
    scale = np.fromstring(asset.get("scale", "1 1 1"), sep=" ")
    rotation, position = pose(geom)
    return asset, vertices, faces, scale, rotation, position


def surface_heights(triangles: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Vertical intersections, including narrow extrusion edges around.

    T slots.

    Args:
        triangles: Triangles for this operation.
        xy: Xy for this operation.

    Returns:
        Computed coordinates or samples in the established frame convention.
    """
    a = triangles[:, 1, :2] - triangles[:, 0, :2]
    b = triangles[:, 2, :2] - triangles[:, 0, :2]
    determinant = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    valid = np.abs(determinant) > 1e-15
    result = []
    for point in xy:
        offset = point - triangles[:, 0, :2]
        u = np.zeros(len(triangles))
        v = np.zeros_like(u)
        u[valid] = (
            offset[valid, 0] * b[valid, 1] - offset[valid, 1] * b[valid, 0]
        ) / determinant[valid]
        v[valid] = (
            a[valid, 0] * offset[valid, 1] - a[valid, 1] * offset[valid, 0]
        ) / determinant[valid]
        hit = valid & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
        if np.any(hit):
            z = (
                triangles[hit, 0, 2]
                + u[hit] * (triangles[hit, 1, 2] - triangles[hit, 0, 2])
                + v[hit] * (triangles[hit, 2, 2] - triangles[hit, 0, 2])
            )
            result.append(float(z.max()))
    return result


def repair_support(
    root: ET.Element, model_dir: Path = CANONICAL
) -> dict[str, Any]:
    """Seat the camera support while preserving its visual alignment.

    Args:
        root: Root for this operation.
        model_dir: Model dir for this operation.

    Returns:
        Computed result with the existing schema and coordinate conventions.

    Raises:
        RuntimeError: The required task or environment condition is
            unavailable.
    """
    geoms = {e.get("name"): e for e in root.iter("geom")}
    profile = geoms.get("visual_head_profiles")
    if profile is None:
        return {"status": "no_head_support_in_scene"}
    brackets = geoms["visual_head_angle_brackets"]
    rail = geoms["visual_workbench_robot_rails"]
    asset, vertices, _, scale, rotation, position = geometry(
        root, profile, model_dir
    )
    local = vertices * scale
    before = local @ rotation.T + position
    (
        rail_asset,
        rail_vertices,
        rail_faces,
        rail_scale,
        rail_rotation,
        rail_position,
    ) = geometry(root, rail, model_dir)
    rail_world = (rail_vertices * rail_scale) @ rail_rotation.T + rail_position
    # Sample the post footprint. The rail's central T slot is below its bearing
    # edges, so a single ray through the centre would put the post inside it.
    bottom = before[local[:, 2] < local[:, 2].min() + 1e-7]
    lo, hi = bottom[:, :2].min(axis=0), bottom[:, :2].max(axis=0)
    xy = np.array(
        [
            [x, y]
            for x in np.linspace(lo[0], hi[0], 9)
            for y in np.linspace(lo[1], hi[1], 9)
        ]
    )
    heights = surface_heights(rail_world[rail_faces], xy)
    if not heights:
        raise RuntimeError(
            "Head support footprint does not intersect the bench frame."
        )
    support_z = max(heights)
    axis = rotation[:, 2]
    if axis[2] < 0.95:
        raise RuntimeError(
            "Head post orientation requires a different support design."
        )
    top_local_z = float(local[:, 2].max())
    length = float(np.ptp(local[:, 2]))
    shift = (float(before[:, 2].min()) - support_z) / axis[2]
    factor = 1 + shift / length
    if not 0.8 < factor < 1.3:
        raise RuntimeError(
            (
                "Required head-post length is outside the "
                "supported adjustment range."
            )
        )
    old_scale = scale.copy()
    new_position = position + axis * top_local_z * (1 - factor)
    new_scale = scale.copy()
    new_scale[2] *= factor
    assets = root.find("asset")
    name = "head_profiles_anchored"
    anchored = next(
        (m for m in assets.findall("mesh") if m.get("name") == name), None
    )
    if anchored is None:
        anchored = ET.SubElement(assets, "mesh", dict(asset.attrib))
        anchored.set("name", name)
    anchored.set("scale", " ".join(f"{v:.17g}" for v in new_scale))
    profile.set("mesh", name)
    profile.set("pos", " ".join(f"{v:.17g}" for v in new_position))
    _, bv, _, bs, br, bp = geometry(root, brackets, model_dir)
    bracket_before = (bv * bs) @ br.T + bp
    # Shift only the foot fasteners; the upper adapter/housing stays fixed.
    bracket_shift = (float(bracket_before[:, 2].min()) - support_z) / axis[2]
    brackets.set(
        "pos", " ".join(f"{v:.17g}" for v in bp - axis * bracket_shift)
    )
    after = (vertices * new_scale) @ rotation.T + new_position
    bracket_after = (bv * bs) @ br.T + bp - axis * bracket_shift
    top_ids = local[:, 2] > top_local_z - 1e-7
    top_error = float(
        np.max(np.linalg.norm(after[top_ids] - before[top_ids], axis=1))
    )
    if abs(float(after[:, 2].min()) - support_z) > 1e-9 or top_error > 1e-9:
        raise RuntimeError(
            "Support adjustment failed its endpoint constraints."
        )
    return {
        "status": "anchored_to_bench_frame",
        "support_surface_world_z_m": float(support_z),
        "post_bottom_before_world_z_m": float(before[:, 2].min()),
        "post_bottom_after_world_z_m": float(after[:, 2].min()),
        "post_length_before_m": length,
        "post_length_after_m": length * factor,
        "post_extension_m": length * (factor - 1),
        "bracket_bottom_after_world_z_m": float(bracket_after[:, 2].min()),
        "post_top_max_displacement_m": top_error,
        "post_scale_before": old_scale.tolist(),
        "post_scale_after": new_scale.tolist(),
        "bearing_surface_samples": len(heights),
        "method": (
            "Extend the extrusion along its local length about "
            "its fixed upper end; seat lower angle brackets on "
            "the existing frame bearing surface."
        ),
        "assumption": (
            "Support length is derived from the calibrated "
            "upper attachment and existing frame; the "
            "replacement physical bracket has not been "
            "measured."
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run the module command line interface.

    Args:
        argv: Command arguments; None reads the process command line.

    Returns:
        Process exit status; zero indicates success.
    """
    OUT.mkdir(exist_ok=True)
    reports = []
    for path in sorted(ROOT.rglob("*.xml")):
        relative = path.relative_to(ROOT)
        if not (
            relative.parts[0] == "replay"
            or path.stem.endswith("_head_20261118")
        ):
            continue
        raw = path.read_bytes()
        tree = ET.ElementTree(ET.fromstring(raw))
        root = tree.getroot()
        if not any(
            g.get("name") == "visual_head_profiles" for g in root.iter("geom")
        ):
            continue
        cameras = [dict(c.attrib) for c in root.iter("camera")]
        preserved = {
            g.get("name"): dict(g.attrib)
            for g in root.iter("geom")
            if g.get("name")
            not in ("visual_head_profiles", "visual_head_angle_brackets")
        }
        previous = {
            g.get("name"): dict(g.attrib)
            for g in root.iter("geom")
            if g.get("name", "").startswith("visual_head_")
        }
        report = repair_support(root, path.parent)
        assert cameras == [dict(c.attrib) for c in root.iter("camera")]
        assert all(
            preserved[g.get("name")] == dict(g.attrib)
            for g in root.iter("geom")
            if g.get("name") in preserved
        )
        tree.write(path, encoding="utf-8", xml_declaration=True)
        report.update(
            {
                "model": str(relative),
                "previous_head_geoms": previous,
                "previous_model_sha256": hashlib.sha256(raw).hexdigest(),
                "current_model_sha256": hashlib.sha256(
                    path.read_bytes()
                ).hexdigest(),
                "camera_attributes_unchanged": True,
                "other_geoms_unchanged": True,
            }
        )
        reports.append(report)
        print(
            relative,
            "gap before mm",
            round(
                (
                    report["post_bottom_before_world_z_m"]
                    - report["support_surface_world_z_m"]
                )
                * 1000,
                3,
            ),
            flush=True,
        )
    (OUT / "repair_report.json").write_text(
        json.dumps(reports, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        (
            ("Repaired ")
            + format(len(reports), "")
            + (" derived scenes; original source scenes unchanged.")
        ),
        flush=True,
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
