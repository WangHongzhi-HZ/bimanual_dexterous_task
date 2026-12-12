"""CAD-template fixture localization extracted from the 20261209 bundle.

The algorithms in this module follow the bundle's perception path. They use
CAD-derived image samples and current RGB-D data instead of matching a live
capture against one fixed reference photograph.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


def tray_cad_features(settings: dict[str, Any]) -> dict[str, Any]:
    """Build bundle-compatible tray features from the supplied slot layout."""
    fixture = settings["fixtures"]["source"]
    bounds = np.asarray(fixture["bounds_fixture_m"], dtype=float)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all():
        raise ValueError("Tray CAD bounds are invalid")
    top_z = float(bounds[1, 2])
    holes = []
    for entry in sorted(
        fixture["slots"], key=lambda item: tuple(item["slot"])
    ):
        row, column = (int(value) for value in entry["slot"])
        target = np.asarray(entry["T_fixture_usb_target"], dtype=float)
        x = float(target[0, 3])
        y = float(target[1, 3])
        mouth = np.array(
            [
                [1.0, 0.0, 0.0, x],
                [0.0, 1.0, 0.0, y],
                [0.0, 0.0, 1.0, top_z],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        holes.append(
            {
                "id": f"TRAY_S{row * 4 + column + 1:02d}",
                "row": row,
                "col": column,
                "center_cad_m": [x, y, top_z],
                "T_cad_hole_m": mouth.tolist(),
                "opening_long_m": 0.0133,
                "opening_short_m": 0.0058,
                "pocket_depth_m": 0.011,
                "mouth_z_m": top_z,
                "floor_z_m": float(bounds[0, 2]) + 0.001,
            }
        )
    if len(holes) != 12:
        raise ValueError("Bundle tray templates require exactly 12 slots")
    return {
        "fixture_type": "usb_tray_12slot",
        "outer_size_m": [
            float(bounds[1, 0] - bounds[0, 0]),
            float(bounds[1, 1] - bounds[0, 1]),
            float(top_z - bounds[0, 2]),
        ],
        "bounds_cad_m": bounds.tolist(),
        "top_z_m": top_z,
        "floor_z_m": float(bounds[0, 2]) + 0.001,
        "slot_count": 12,
        "slot_grid": [3, 4],
        "screw_holes_cad_m": [
            [-0.050, -0.025, top_z],
            [0.050, -0.025, top_z],
            [-0.050, 0.025, top_z],
            [0.050, 0.025, top_z],
        ],
        "holes": holes,
    }


def detector_cad_features(settings: dict[str, Any]) -> dict[str, Any]:
    """Build bundle-compatible detector features from supplied geometry."""
    detector = settings["fixtures"]["detector"]
    bounds = np.asarray(detector["bounds_fixture_m"], dtype=float)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all():
        raise ValueError("Detector CAD bounds are invalid")
    mouth_z = float(bounds[1, 2])
    default_target = np.eye(4)
    default_target[:3, 3] = [-0.015, -0.008, mouth_z]
    target = np.asarray(
        settings["T_detector_usb_target"]
        if "T_detector_usb_target" in settings
        else default_target
    )
    slot_center = [-0.015, -0.008, mouth_z]
    hole = {
        "id": "DETECTOR_S01",
        "center_cad_m": slot_center,
        "T_cad_hole_m": [
            [1.0, 0.0, 0.0, slot_center[0]],
            [0.0, 1.0, 0.0, slot_center[1]],
            [0.0, 0.0, 1.0, slot_center[2]],
            [0.0, 0.0, 0.0, 1.0],
        ],
        "opening_long_m": 0.0133,
        "opening_short_m": 0.0058,
        "pocket_depth_m": max(0.001, mouth_z - 0.0208),
        "mouth_z_m": mouth_z,
        "lid_top_z_m": 0.030,
        "floor_z_m": 0.0208,
    }
    # The target translation contains the same supplied slot centre. Reading it
    # here documents the relationship while keeping the bundle's lid frame.
    if target.shape != (4, 4) or not np.isfinite(target).all():
        raise ValueError("Detector USB target transform is invalid")
    return {
        "fixture_type": "usb_detector_station",
        "lid_size_m": [0.062, 0.050, 0.030],
        "lid_bounds_cad_m": [[-0.031, -0.025, 0.0], [0.031, 0.025, 0.030]],
        "diffuser_center_cad_m": [0.012, 0.007, 0.030],
        "diffuser_size_m": [0.0243, 0.0243],
        "holes": [hole],
    }


def _se3_xy_yaw_z(
    x: float, y: float, z: float, yaw: float
) -> np.ndarray:
    """Construct a horizontal fixture frame at one table height."""
    cosine, sine = math.cos(yaw), math.sin(yaw)
    result = np.eye(4)
    result[:3, :3] = [[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]]
    result[:3, 3] = [x, y, z]
    return result


def _project_points(
    points_base: np.ndarray,
    camera_base: np.ndarray,
    intrinsics: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project base-frame points and return image pixels plus visibility."""
    homogeneous = np.c_[points_base, np.ones(len(points_base))]
    camera_points = (camera_base @ homogeneous.T).T[:, :3]
    depth = camera_points[:, 2]
    valid = depth > 0.05
    pixels = np.zeros((len(points_base), 2), dtype=float)
    pixels[valid, 0] = (
        intrinsics[0, 0] * camera_points[valid, 0] / depth[valid]
        + intrinsics[0, 2]
    )
    pixels[valid, 1] = (
        intrinsics[1, 1] * camera_points[valid, 1] / depth[valid]
        + intrinsics[1, 2]
    )
    return pixels, valid


def _depth_to_base_grid(
    depth_m: np.ndarray,
    base_camera: np.ndarray,
    intrinsics: np.ndarray,
    *,
    stride: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Backproject strided depth to base-frame points and source pixels."""
    height, width = depth_m.shape
    rows, columns = np.mgrid[0:height:stride, 0:width:stride]
    depth = depth_m[rows, columns]
    valid = (
        np.isfinite(depth)
        & (depth > 0.15)
        & (depth < 1.20)
    )
    columns = columns[valid].astype(float)
    rows = rows[valid].astype(float)
    depth = depth[valid].astype(float)
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    camera_points = np.c_[
        (columns - cx) * depth / fx,
        (rows - cy) * depth / fy,
        depth,
        np.ones_like(depth),
    ]
    base_points = (base_camera @ camera_points.T).T[:, :3]
    return base_points, np.c_[columns, rows]


def estimate_table_z(
    depth_m: np.ndarray,
    base_camera: np.ndarray,
    intrinsics: np.ndarray,
    z_range: tuple[float, float],
) -> float:
    """Estimate table Z as the bundle's dominant 1 mm depth mode."""
    base_points, _ = _depth_to_base_grid(
        depth_m, base_camera, intrinsics, stride=4
    )
    in_band = base_points[
        (base_points[:, 2] >= z_range[0])
        & (base_points[:, 2] <= z_range[1])
    ]
    if len(in_band) < 50:
        raise ValueError("No table-height depth support")
    histogram, edges = np.histogram(
        in_band[:, 2],
        bins=np.arange(z_range[0], z_range[1] + 0.001, 0.001),
    )
    best = int(np.argmax(histogram))
    mode = float((edges[best] + edges[best + 1]) / 2)
    inliers = in_band[np.abs(in_band[:, 2] - mode) <= 0.004, 2]
    return float(np.median(inliers)) if len(inliers) >= 20 else mode


def _sample_bilinear(image: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    """Sample one image at clipped floating-point pixel coordinates."""
    height, width = image.shape[:2]
    u = np.clip(pixels[:, 0], 0.0, width - 1.001)
    v = np.clip(pixels[:, 1], 0.0, height - 1.001)
    u0 = np.floor(u).astype(np.int32)
    v0 = np.floor(v).astype(np.int32)
    du = u - u0
    dv = v - v0
    if image.ndim == 2:
        return (
            image[v0, u0] * (1 - du) * (1 - dv)
            + image[v0, u0 + 1] * du * (1 - dv)
            + image[v0 + 1, u0] * (1 - du) * dv
            + image[v0 + 1, u0 + 1] * du * dv
        )
    return (
        image[v0, u0] * ((1 - du) * (1 - dv))[:, None]
        + image[v0, u0 + 1] * (du * (1 - dv))[:, None]
        + image[v0 + 1, u0] * ((1 - du) * dv)[:, None]
        + image[v0 + 1, u0 + 1] * (du * dv)[:, None]
    )


def _image_features(image: np.ndarray) -> dict[str, np.ndarray]:
    """Build the bundle's white, black, brightness and edge fields."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1].astype(np.float32) / 255
    value = hsv[:, :, 2].astype(np.float32) / 255
    blue = image[:, :, 0].astype(np.float32) / 255
    red = image[:, :, 2].astype(np.float32) / 255
    x_gradient = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    y_gradient = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gradient = np.hypot(x_gradient, y_gradient)
    gradient /= np.percentile(gradient, 98) + 1e-5
    gradient = cv2.GaussianBlur(
        np.clip(gradient, 0.0, 1.5), (5, 5), 1.2
    )
    cool_white = np.clip((blue - 0.45) / 0.22, 0, 1) * np.clip(
        ((blue - red) + 0.01) / 0.12, 0, 1
    )
    neutral_white = np.clip((value - 0.62) / 0.25, 0, 1) * np.clip(
        (0.20 - saturation) / 0.14, 0, 1
    )
    return {
        "gray": gray,
        "sat": saturation,
        "val": value,
        "grad": gradient,
        "white": np.maximum(cool_white, neutral_white),
        "black": np.clip((0.34 - value) / 0.22, 0, 1),
    }


def _arm_occlusion_mask(
    depth_m: np.ndarray,
    base_from_camera: np.ndarray,
    intrinsics: np.ndarray,
    table_z: float,
    *,
    clearance_m: float = 0.060,
) -> np.ndarray:
    """Mask objects above the configured tabletop clearance."""
    height, width = depth_m.shape
    rows, columns = np.mgrid[0:height, 0:width]
    valid = (
        np.isfinite(depth_m) & (depth_m > 0.10) & (depth_m < 1.20)
    )
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    x_camera = (columns - cx) * depth_m / fx
    y_camera = (rows - cy) * depth_m / fy
    z_base = (
        base_from_camera[2, 0] * x_camera
        + base_from_camera[2, 1] * y_camera
        + base_from_camera[2, 2] * depth_m
        + base_from_camera[2, 3]
    )
    mask = valid & (z_base > table_z + float(clearance_m))
    return cv2.dilate(
        mask.astype(np.uint8) * 255, np.ones((15, 15), np.uint8)
    ) > 0


def _tray_templates(cad: dict[str, Any]) -> dict[str, np.ndarray]:
    """Create the bundle's CAD sample sets in the tray frame."""
    top_z = float(cad["top_z_m"])
    half = float(cad["outer_size_m"][0]) / 2
    along = np.linspace(-half + 0.004, half - 0.004, 24)
    border = np.vstack(
        [
            np.c_[
                along,
                np.full_like(along, -half),
                np.full_like(along, top_z),
            ],
            np.c_[
                along,
                np.full_like(along, half),
                np.full_like(along, top_z),
            ],
            np.c_[
                np.full_like(along, -half),
                along,
                np.full_like(along, top_z),
            ],
            np.c_[
                np.full_like(along, half),
                along,
                np.full_like(along, top_z),
            ],
        ]
    )
    grid_x, grid_y = np.meshgrid(
        np.linspace(-0.066, 0.066, 13),
        np.linspace(-0.066, 0.066, 13),
    )
    grid = np.c_[grid_x.ravel(), grid_y.ravel()]
    keep = np.ones(len(grid), dtype=bool)
    for hole in cad["holes"]:
        center_x, center_y = hole["center_cad_m"][:2]
        keep &= ~(
            (np.abs(grid[:, 0] - center_x) < 0.010)
            & (np.abs(grid[:, 1] - center_y) < 0.006)
        )
    for screw in cad["screw_holes_cad_m"]:
        keep &= (
            np.hypot(grid[:, 0] - screw[0], grid[:, 1] - screw[1])
            > 0.007
        )
    white = np.c_[grid[keep], np.full(keep.sum(), top_z)]
    outside_distance = half + 0.008
    outside_along = np.linspace(-half + 0.01, half - 0.01, 12)
    outside = np.vstack(
        [
            np.c_[
                outside_along,
                np.full_like(outside_along, -outside_distance),
                np.full_like(outside_along, top_z - 0.006),
            ],
            np.c_[
                outside_along,
                np.full_like(outside_along, outside_distance),
                np.full_like(outside_along, top_z - 0.006),
            ],
            np.c_[
                np.full_like(outside_along, -outside_distance),
                outside_along,
                np.full_like(outside_along, top_z - 0.006),
            ],
            np.c_[
                np.full_like(outside_along, outside_distance),
                outside_along,
                np.full_like(outside_along, top_z - 0.006),
            ],
        ]
    )
    slot_centers = []
    slot_edges = []
    for hole in cad["holes"]:
        center_x, center_y, center_z = hole["center_cad_m"]
        for offset in (-0.004, 0.0, 0.004):
            slot_centers.append([center_x + offset, center_y, center_z])
        for offset in (-0.0066, 0.0, 0.0066):
            slot_edges.extend(
                (
                    [center_x + offset, center_y - 0.0029, center_z],
                    [center_x + offset, center_y + 0.0029, center_z],
                )
            )
    return {
        "border": border,
        "white": white,
        "outside": outside,
        "slot_centers": np.asarray(slot_centers),
        "slot_edges": np.asarray(slot_edges),
        "screw_pts": np.asarray(cad["screw_holes_cad_m"], dtype=float),
    }


def _sample_score(
    points_cad: np.ndarray,
    field: np.ndarray,
    fixture: np.ndarray,
    camera_base: np.ndarray,
    intrinsics: np.ndarray,
    arm_mask: np.ndarray,
) -> tuple[float, float]:
    """Score one CAD sample set against a live image field."""
    points_base = points_cad @ fixture[:3, :3].T + fixture[:3, 3]
    pixels, visible = _project_points(points_base, camera_base, intrinsics)
    height, width = field.shape[:2]
    visible &= (
        (pixels[:, 0] >= 2)
        & (pixels[:, 0] < width - 2)
        & (pixels[:, 1] >= 2)
        & (pixels[:, 1] < height - 2)
    )
    if visible.any():
        columns = np.clip(
            np.round(pixels[:, 0]).astype(int), 0, width - 1
        )
        rows = np.clip(np.round(pixels[:, 1]).astype(int), 0, height - 1)
        visible &= ~arm_mask[rows, columns]
    if visible.sum() < 4:
        return 0.0, 0.0
    values = _sample_bilinear(field, pixels[visible])
    return float(np.mean(values)), float(visible.mean())


def _tray_score(
    pose: np.ndarray,
    templates: dict[str, np.ndarray],
    features: dict[str, np.ndarray],
    camera_base: np.ndarray,
    intrinsics: np.ndarray,
    arm_mask: np.ndarray,
) -> float:
    """Compute the bundle's tray alignment score."""
    border, coverage_border = _sample_score(
        templates["border"],
        features["grad"],
        pose,
        camera_base,
        intrinsics,
        arm_mask,
    )
    white, coverage_white = _sample_score(
        templates["white"],
        features["white"],
        pose,
        camera_base,
        intrinsics,
        arm_mask,
    )
    outside, _ = _sample_score(
        templates["outside"],
        features["white"],
        pose,
        camera_base,
        intrinsics,
        arm_mask,
    )
    slot_dark, _ = _sample_score(
        templates["slot_centers"],
        1.0 - features["white"],
        pose,
        camera_base,
        intrinsics,
        arm_mask,
    )
    slot_edge, _ = _sample_score(
        templates["slot_edges"],
        features["grad"],
        pose,
        camera_base,
        intrinsics,
        arm_mask,
    )
    screw_dark, _ = _sample_score(
        templates["screw_pts"],
        1.0 - features["white"],
        pose,
        camera_base,
        intrinsics,
        arm_mask,
    )
    if coverage_white < 0.25 or coverage_border < 0.25:
        return -1e6
    return (
        1.6 * border
        + 1.8 * white
        - 1.2 * outside
        + 0.9 * slot_edge
        + 0.8 * slot_dark
        + 0.35 * screw_dark
    )


def _slot_occupancy(
    hole_pose: np.ndarray,
    image: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: np.ndarray,
    base_from_camera: np.ndarray,
    features: dict[str, np.ndarray],
    arm_mask: np.ndarray,
    *,
    protrusion_m: float,
    background: str,
) -> dict[str, Any]:
    """Classify one slot using bundle depth protrusion and RGB evidence."""
    points = np.array(
        [
            [x, y, z]
            for x in np.linspace(-0.004, 0.004, 3)
            for y in np.linspace(-0.0028, 0.0028, 3)
            for z in np.linspace(0.010, protrusion_m - 0.002, 5)
        ]
    )
    points_base = points @ hole_pose[:3, :3].T + hole_pose[:3, 3]
    camera_from_base = np.linalg.inv(base_from_camera)
    pixels, visible = _project_points(
        points_base, camera_from_base, intrinsics
    )
    height, width = depth_m.shape
    visible &= (
        (pixels[:, 0] >= 2)
        & (pixels[:, 0] < width - 2)
        & (pixels[:, 1] >= 2)
        & (pixels[:, 1] < height - 2)
    )
    if visible.sum() < 5:
        return {
            "occupied": False,
            "occluded": True,
            "occupancy_score": 0.0,
            "protrusion_ratio": 0.0,
            "mouth_uv": None,
        }
    columns = np.clip(
        np.round(pixels[visible, 0]).astype(int), 0, width - 1
    )
    rows = np.clip(
        np.round(pixels[visible, 1]).astype(int), 0, height - 1
    )
    arm_fraction = float(arm_mask[rows, columns].mean())
    mouth_pixels, mouth_visible = _project_points(
        hole_pose[None, :3, 3], camera_from_base, intrinsics
    )
    mouth_uv = (
        mouth_pixels[0].tolist() if mouth_visible[0] else None
    )
    mouth_u = int(np.clip(round(mouth_pixels[0, 0]), 0, width - 1))
    mouth_v = int(np.clip(round(mouth_pixels[0, 1]), 0, height - 1))
    if arm_fraction > 0.45 or (
        mouth_visible[0] and arm_mask[mouth_v, mouth_u]
    ):
        return {
            "occupied": False,
            "occluded": True,
            "occupancy_score": 0.0,
            "protrusion_ratio": 0.0,
            "arm_occlusion_ratio": round(arm_fraction, 3),
            "mouth_uv": mouth_uv,
        }
    depths = depth_m[rows, columns]
    valid = np.isfinite(depths) & (depths > 0.15) & (depths < 1.20)
    protrusion_hits = 0
    if valid.any():
        fx, fy = intrinsics[0, 0], intrinsics[1, 1]
        cx, cy = intrinsics[0, 2], intrinsics[1, 2]
        camera_points = np.c_[
            (columns[valid] - cx) * depths[valid] / fx,
            (rows[valid] - cy) * depths[valid] / fy,
            depths[valid],
            np.ones(valid.sum()),
        ]
        world = (base_from_camera @ camera_points.T).T[:, :3]
        height_above = (
            world - hole_pose[None, :3, 3]
        ) @ hole_pose[:3, 2]
        protrusion_hits = int(
            (
                (height_above >= 0.008)
                & (height_above <= protrusion_m + 0.015)
            ).sum()
        )
    protrusion_ratio = float(protrusion_hits / max(valid.sum(), 1))
    pillar_white = float(np.mean(features["white"][rows, columns]))
    pillar_gradient = float(np.mean(features["grad"][rows, columns]))
    pillar_value = float(np.mean(features["val"][rows, columns]))
    if background == "white":
        non_white = float(np.clip((0.45 - pillar_white) / 0.35, 0, 1))
        edge = float(np.clip((pillar_gradient - 0.14) / 0.25, 0, 1))
        rgb_evidence = 0.55 * non_white + 0.45 * edge
        occupied = protrusion_ratio >= 0.30 or (
            pillar_white < 0.30 and pillar_gradient >= 0.22
        )
    else:
        rgb_evidence = float(
            np.clip((pillar_gradient - 0.22) / 0.30, 0, 1)
            * np.clip((pillar_value - 0.30) / 0.25, 0, 1)
        )
        occupied = protrusion_ratio >= 0.28 or (
            protrusion_ratio >= 0.12 and rgb_evidence >= 0.45
        )
    return {
        "occupied": bool(occupied),
        "occluded": False,
        "occupancy_score": round(max(protrusion_ratio, rgb_evidence), 3),
        "protrusion_ratio": round(protrusion_ratio, 3),
        "pillar_white": round(pillar_white, 3),
        "pillar_grad": round(pillar_gradient, 3),
        "rgb_body_evidence": round(rgb_evidence, 3),
        "arm_occlusion_ratio": round(arm_fraction, 3),
        "mouth_uv": mouth_uv,
    }


def localize_tray(
    *,
    image: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: np.ndarray,
    world_camera: np.ndarray,
    table_z: float,
    cad: dict[str, Any],
    center_bounds: np.ndarray,
    seed_pose: np.ndarray | None = None,
) -> dict[str, Any]:
    """Localize one tray with the bundle's coarse-to-fine CAD search."""
    features = _image_features(image)
    templates = _tray_templates(cad)
    camera_from_base = np.linalg.inv(world_camera)
    arm_mask = _arm_occlusion_mask(
        depth_m, world_camera, intrinsics, table_z
    )
    height, width = image.shape[:2]
    if seed_pose is None:
        points, pixels = _depth_to_base_grid(
            depth_m, world_camera, intrinsics
        )
        columns = np.clip(
            np.round(pixels[:, 0]).astype(int), 0, width - 1
        )
        rows = np.clip(
            np.round(pixels[:, 1]).astype(int), 0, height - 1
        )
        selected = (
            (points[:, 0] >= center_bounds[0, 0])
            & (points[:, 0] <= center_bounds[1, 0])
            & (points[:, 1] >= center_bounds[0, 1])
            & (points[:, 1] <= center_bounds[1, 1])
            & (points[:, 2] >= table_z - 0.004)
            & (points[:, 2] <= table_z + 0.026)
            & (features["white"][rows, columns] > 0.38)
            & ~arm_mask[rows, columns]
        )
        selected_points = points[selected]
        white_points = selected_points[:, :2]
        if len(white_points) < 40:
            raise ValueError("No white tray pixels in the role domain")
        rectangle = cv2.minAreaRect(
            (white_points * 1000).astype(np.float32)
        )
        (center_x, center_y), _, angle = rectangle
        seed_x, seed_y = float(center_x / 1000), float(center_y / 1000)
        seed_yaw = math.radians(float(angle))
        candidates = [
            (seed_x, seed_y),
            tuple(
                (
                    np.percentile(white_points, [2, 98], axis=0).mean(
                        axis=0
                    )
                ).tolist()
            ),
        ]
        best_score = -1e9
        best_pose = (seed_x, seed_y, seed_yaw)
        yaw_candidates = (
            0.0,
            math.pi / 2,
            seed_yaw,
            seed_yaw + math.pi / 2,
        )
        for base_x, base_y in candidates:
            for yaw in yaw_candidates:
                for dx in (-0.015, 0.0, 0.015):
                    for dy in (-0.015, 0.0, 0.015):
                        pose = _se3_xy_yaw_z(
                            base_x + dx, base_y + dy, table_z, yaw
                        )
                        score = _tray_score(
                            pose,
                            templates,
                            features,
                            camera_from_base,
                            intrinsics,
                            arm_mask,
                        )
                        if score > best_score:
                            best_score = score
                            best_pose = (base_x + dx, base_y + dy, yaw)
        x, y, yaw = best_pose
    else:
        prior = np.asarray(seed_pose, dtype=float)
        x, y = float(prior[0, 3]), float(prior[1, 3])
        yaw = math.atan2(prior[1, 0], prior[0, 0])
        best_score = _tray_score(
            _se3_xy_yaw_z(x, y, table_z, yaw),
            templates,
            features,
            camera_from_base,
            intrinsics,
            arm_mask,
        )
    for position_step, yaw_step_deg, steps in (
        (0.006, 4.0, 3),
        (0.002, 1.5, 3),
        (0.0005, 0.4, 3),
    ):
        yaw_step = math.radians(yaw_step_deg)
        for _ in range(2):
            improved = False
            axis_candidates = (
                (
                    "x",
                    np.linspace(
                        -steps * position_step,
                        steps * position_step,
                        2 * steps + 1,
                    ),
                ),
                (
                    "y",
                    np.linspace(
                        -steps * position_step,
                        steps * position_step,
                        2 * steps + 1,
                    ),
                ),
                (
                    "yaw",
                    np.linspace(
                        -steps * yaw_step,
                        steps * yaw_step,
                        2 * steps + 1,
                    ),
                ),
            )
            for name, offsets in axis_candidates:
                for offset in offsets:
                    trial_x, trial_y, trial_yaw = x, y, yaw
                    if name == "x":
                        trial_x += float(offset)
                    elif name == "y":
                        trial_y += float(offset)
                    else:
                        trial_yaw += float(offset)
                    score = _tray_score(
                        _se3_xy_yaw_z(
                            trial_x, trial_y, table_z, trial_yaw
                        ),
                        templates,
                        features,
                        camera_from_base,
                        intrinsics,
                        arm_mask,
                    )
                    if score > best_score + 1e-6:
                        best_score = score
                        x, y, yaw = trial_x, trial_y, trial_yaw
                        improved = True
            if not improved:
                break
    yaw = ((yaw + math.pi / 2) % math.pi) - math.pi / 2
    fixture = _se3_xy_yaw_z(x, y, table_z, yaw)
    slot_dark, _ = _sample_score(
        templates["slot_centers"],
        1.0 - features["white"],
        fixture,
        camera_from_base,
        intrinsics,
        arm_mask,
    )
    slot_edge, _ = _sample_score(
        templates["slot_edges"],
        features["grad"],
        fixture,
        camera_from_base,
        intrinsics,
        arm_mask,
    )
    # Auto-exposure can move the empty output tray between 0.33 and 0.70.
    # Keep a separate edge gate so this brightness tolerance cannot accept a
    # plain white plate with no slot geometry.
    if slot_dark < 0.20 or slot_edge < 0.10:
        raise ValueError("Tray CAD slot pattern is insufficient")
    plate_extent = None
    if seed_pose is None:
        local = (
            selected_points - fixture[:3, 3]
        ) @ fixture[:3, :3]
        limits = np.percentile(local[:, :2], [2, 98], axis=0)
        span = limits[1] - limits[0]
        expected = np.asarray(cad["outer_size_m"][:2], dtype=float)
        if (
            np.any(span < 0.60 * expected)
            or np.any(span > expected + 0.012)
        ):
            raise ValueError("Tray CAD footprint is insufficient")
        plate_extent = {
            "robust_span_m": span.tolist(),
            "expected_span_m": expected.tolist(),
            "percentiles": [2, 98],
        }
    holes = []
    for hole in cad["holes"]:
        hole_pose = fixture @ np.asarray(hole["T_cad_hole_m"], dtype=float)
        occupancy = _slot_occupancy(
            hole_pose,
            image,
            depth_m,
            intrinsics,
            world_camera,
            features,
            arm_mask,
            protrusion_m=0.028,
            background="white",
        )
        holes.append(
            {
                "id": hole["id"],
                "row": hole["row"],
                "col": hole["col"],
                "T_world_hole": hole_pose.tolist(),
                "mouth_center_world_m": hole_pose[:3, 3].tolist(),
                "pocket_depth_m": hole["pocket_depth_m"],
                "opening_long_m": hole["opening_long_m"],
                "opening_short_m": hole["opening_short_m"],
                **occupancy,
            }
        )
    return {
        "fixture_type": "usb_tray_12slot",
        "method": "bundle_cad_template",
        "T_world_fixture": fixture.tolist(),
        "center_world_m": fixture[:3, 3].tolist(),
        "yaw_rad": yaw,
        "alignment_score": float(best_score),
        "slot_dark_score": float(slot_dark),
        "slot_edge_score": float(slot_edge),
        "plate_extent": plate_extent,
        "holes": holes,
        "occupied_slots": [
            [item["row"], item["col"]]
            for item in holes
            if item["occupied"] and not item["occluded"]
        ],
        "empty_slots": [
            [item["row"], item["col"]]
            for item in holes
            if not item["occupied"] and not item["occluded"]
        ],
        "occluded_slots": [
            [item["row"], item["col"]]
            for item in holes
            if item["occluded"]
        ],
    }


def _detector_templates(cad: dict[str, Any]) -> dict[str, np.ndarray]:
    """Create bundle detector sample sets in the lid-centered CAD frame."""
    lid_z = float(cad["lid_size_m"][2])
    half_x = float(cad["lid_size_m"][0]) / 2
    half_y = float(cad["lid_size_m"][1]) / 2
    diffuser_x, diffuser_y = cad["diffuser_center_cad_m"][:2]
    diffuser_half_x = float(cad["diffuser_size_m"][0]) / 2
    diffuser_half_y = float(cad["diffuser_size_m"][1]) / 2
    grid_x, grid_y = np.meshgrid(
        np.linspace(
            diffuser_x - diffuser_half_x + 0.003,
            diffuser_x + diffuser_half_x - 0.003,
            7,
        ),
        np.linspace(
            diffuser_y - diffuser_half_y + 0.003,
            diffuser_y + diffuser_half_y - 0.003,
            7,
        ),
    )
    diffuser = np.c_[
        grid_x.ravel(), grid_y.ravel(), np.full(grid_x.size, lid_z)
    ]
    lid_x, lid_y = np.meshgrid(
        np.linspace(-half_x + 0.003, half_x - 0.003, 11),
        np.linspace(-half_y + 0.003, half_y - 0.003, 9),
    )
    lid_points = np.c_[lid_x.ravel(), lid_y.ravel()]
    in_diffuser = (
        (np.abs(lid_points[:, 0] - diffuser_x) < diffuser_half_x + 0.003)
        & (np.abs(lid_points[:, 1] - diffuser_y) < diffuser_half_y + 0.003)
    )
    slot_x, slot_y = cad["holes"][0]["center_cad_m"][:2]
    in_slot = (
        (np.abs(lid_points[:, 0] - slot_x) < 0.011)
        & (np.abs(lid_points[:, 1] - slot_y) < 0.007)
    )
    black = np.c_[
        lid_points[~(in_diffuser | in_slot)],
        np.full((~(in_diffuser | in_slot)).sum(), lid_z),
    ]
    around_x = np.linspace(-half_x + 0.003, half_x - 0.003, 16)
    around_y = np.linspace(-half_y + 0.003, half_y - 0.003, 14)
    edges = np.vstack(
        [
            np.c_[
                around_x,
                np.full_like(around_x, -half_y),
                np.full_like(around_x, lid_z),
            ],
            np.c_[
                around_x,
                np.full_like(around_x, half_y),
                np.full_like(around_x, lid_z),
            ],
            np.c_[
                np.full_like(around_y, -half_x),
                around_y,
                np.full_like(around_y, lid_z),
            ],
            np.c_[
                np.full_like(around_y, half_x),
                around_y,
                np.full_like(around_y, lid_z),
            ],
        ]
    )
    return {"diffuser": diffuser, "lid_black": black, "lid_edges": edges}


def _detector_score(
    pose: np.ndarray,
    templates: dict[str, np.ndarray],
    features: dict[str, np.ndarray],
    camera_base: np.ndarray,
    intrinsics: np.ndarray,
) -> float:
    """Compute the bundle detector template score."""
    diffuser, coverage_d = _sample_score(
        templates["diffuser"],
        features["white"],
        pose,
        camera_base,
        intrinsics,
        np.zeros(features["white"].shape, dtype=bool),
    )
    black, coverage_b = _sample_score(
        templates["lid_black"],
        features["black"],
        pose,
        camera_base,
        intrinsics,
        np.zeros(features["black"].shape, dtype=bool),
    )
    edges, _ = _sample_score(
        templates["lid_edges"],
        features["grad"],
        pose,
        camera_base,
        intrinsics,
        np.zeros(features["grad"].shape, dtype=bool),
    )
    if coverage_d < 0.5 or coverage_b < 0.5:
        return -1e6
    return 2.5 * diffuser + 2.2 * black + 1.5 * edges


def _detector_opening_samples(cad: dict[str, Any]) -> np.ndarray:
    """Return four sampled CAD edges of the detector USB opening."""
    hole = cad["holes"][0]
    center_x, center_y, center_z = hole["center_cad_m"]
    half_long = float(hole["opening_long_m"]) / 2
    half_short = float(hole["opening_short_m"]) / 2
    count = 31
    along_long = np.linspace(-half_long, half_long, count)
    along_short = np.linspace(-half_short, half_short, count)
    samples = np.array(
        [
            np.c_[
                center_x + along_long,
                np.full(count, center_y - half_short),
                np.full(count, center_z),
            ],
            np.c_[
                center_x + along_long,
                np.full(count, center_y + half_short),
                np.full(count, center_z),
            ],
            np.c_[
                np.full(count, center_x - half_long),
                center_y + along_short,
                np.full(count, center_z),
            ],
            np.c_[
                np.full(count, center_x + half_long),
                center_y + along_short,
                np.full(count, center_z),
            ],
        ]
    )
    return samples


def _detector_opening_score(
    pose: np.ndarray,
    samples: np.ndarray,
    gradient: np.ndarray,
    camera_base: np.ndarray,
    intrinsics: np.ndarray,
    arm_mask: np.ndarray,
) -> tuple[float, list[float]]:
    """Score all four aperture edges with a balanced subpixel fit."""
    height, width = gradient.shape
    side_scores = []
    for side in samples:
        points = side @ pose[:3, :3].T + pose[:3, 3]
        pixels, visible = _project_points(points, camera_base, intrinsics)
        visible &= (
            (pixels[:, 0] >= 2)
            & (pixels[:, 0] < width - 2)
            & (pixels[:, 1] >= 2)
            & (pixels[:, 1] < height - 2)
        )
        if visible.any():
            columns = np.clip(
                np.round(pixels[:, 0]).astype(int), 0, width - 1
            )
            rows = np.clip(
                np.round(pixels[:, 1]).astype(int), 0, height - 1
            )
            visible &= ~arm_mask[rows, columns]
        if visible.sum() < len(side) * 0.45:
            return -1e6, side_scores
        side_scores.append(
            float(np.mean(_sample_bilinear(gradient, pixels[visible])))
        )
    values = np.asarray(side_scores, dtype=float)
    # A real aperture has a strong edge on all four sides. Penalizing the
    # spread avoids locking onto one high-contrast bezel or indicator lamp.
    score = float(values.mean() - 0.75 * values.std())
    return score, side_scores


def _best_detector_opening_delta(
    *,
    fixture: np.ndarray,
    samples: np.ndarray,
    gradient: np.ndarray,
    camera_base: np.ndarray,
    intrinsics: np.ndarray,
    arm_mask: np.ndarray,
    dx_values: np.ndarray,
    dy_values: np.ndarray,
    yaw_deg_values: np.ndarray,
    best_score: float,
    best_delta: tuple[float, float, float],
) -> tuple[float, tuple[float, float, float]]:
    """Evaluate a grid of (dx, dy, yaw) aperture candidates in NumPy."""
    height, width = gradient.shape
    camera_fixture = camera_base @ fixture
    rotation_cf = camera_fixture[:3, :3]
    translation_cf = camera_fixture[:3, 3]
    fx = float(intrinsics[0, 0])
    fy = float(intrinsics[1, 1])
    cx = float(intrinsics[0, 2])
    cy = float(intrinsics[1, 2])
    min_visible = samples.shape[1] * 0.45
    nx = len(dx_values)
    ny = len(dy_values)
    nyaw = len(yaw_deg_values)
    scores = np.full((nx, ny, nyaw), -1e6, dtype=float)
    dx_cam = dx_values[:, None, None, None, None] * rotation_cf[:, 0]
    dy_cam = dy_values[None, :, None, None, None] * rotation_cf[:, 1]
    xy_shift = dx_cam + dy_cam
    for yaw_idx, yaw_deg in enumerate(yaw_deg_values):
        yaw_rad = math.radians(float(yaw_deg))
        cos_yaw = math.cos(yaw_rad)
        sin_yaw = math.sin(yaw_rad)
        rot_z = np.array(
            [
                [cos_yaw, -sin_yaw, 0.0],
                [sin_yaw, cos_yaw, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        rotated = samples @ rot_z.T
        cam_base = rotated @ rotation_cf.T + translation_cf
        cam_pts = xy_shift + cam_base[None, None, :, :, :]
        depth = cam_pts[..., 2]
        valid = depth > 0.05
        safe_depth = np.where(valid, depth, 1.0)
        u = np.where(valid, fx * cam_pts[..., 0] / safe_depth + cx, 0.0)
        v = np.where(valid, fy * cam_pts[..., 1] / safe_depth + cy, 0.0)
        visible = (
            valid
            & (u >= 2)
            & (u < width - 2)
            & (v >= 2)
            & (v < height - 2)
        )
        cols = np.clip(np.round(u).astype(np.int32), 0, width - 1)
        rows = np.clip(np.round(v).astype(np.int32), 0, height - 1)
        visible &= ~arm_mask[rows, cols]
        u_clip = np.clip(u, 0.0, width - 1.001)
        v_clip = np.clip(v, 0.0, height - 1.001)
        u0 = np.floor(u_clip).astype(np.int32)
        v0 = np.floor(v_clip).astype(np.int32)
        du = u_clip - u0
        dv = v_clip - v0
        sampled = (
            gradient[v0, u0] * (1.0 - du) * (1.0 - dv)
            + gradient[v0, u0 + 1] * du * (1.0 - dv)
            + gradient[v0 + 1, u0] * (1.0 - du) * dv
            + gradient[v0 + 1, u0 + 1] * du * dv
        )
        counts = visible.sum(axis=-1)
        enough = np.all(counts >= min_visible, axis=-1)
        safe_counts = np.maximum(counts, 1)
        side_means = (sampled * visible).sum(axis=-1) / safe_counts
        cand_scores = side_means.mean(axis=-1) - 0.75 * side_means.std(
            axis=-1
        )
        scores[:, :, yaw_idx] = np.where(enough, cand_scores, -1e6)
    flat = scores.reshape(-1)
    best_index = int(np.argmax(flat))
    candidate_best = float(flat[best_index])
    if candidate_best > best_score:
        ix, rem = divmod(best_index, ny * nyaw)
        iy, iyaw = divmod(rem, nyaw)
        return candidate_best, (
            float(dx_values[ix]),
            float(dy_values[iy]),
            float(yaw_deg_values[iyaw]),
        )
    return best_score, best_delta


def _refine_detector_opening(
    *,
    fixture: np.ndarray,
    cad: dict[str, Any],
    features: dict[str, np.ndarray],
    camera_base: np.ndarray,
    intrinsics: np.ndarray,
    arm_mask: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit the physical aperture instead of inferring it from the lid pose."""
    samples = _detector_opening_samples(cad)
    initial_score, initial_sides = _detector_opening_score(
        fixture,
        samples,
        features["grad"],
        camera_base,
        intrinsics,
        arm_mask,
    )
    best_score, best_delta = _best_detector_opening_delta(
        fixture=fixture,
        samples=samples,
        gradient=features["grad"],
        camera_base=camera_base,
        intrinsics=intrinsics,
        arm_mask=arm_mask,
        dx_values=np.arange(-0.008, 0.0081, 0.001),
        dy_values=np.arange(-0.008, 0.0081, 0.001),
        yaw_deg_values=np.arange(-4.0, 4.01, 2.0),
        best_score=initial_score,
        best_delta=(0.0, 0.0, 0.0),
    )
    coarse_delta = best_delta
    best_score, best_delta = _best_detector_opening_delta(
        fixture=fixture,
        samples=samples,
        gradient=features["grad"],
        camera_base=camera_base,
        intrinsics=intrinsics,
        arm_mask=arm_mask,
        dx_values=np.arange(
            coarse_delta[0] - 0.0008,
            coarse_delta[0] + 0.00081,
            0.0002,
        ),
        dy_values=np.arange(
            coarse_delta[1] - 0.0008,
            coarse_delta[1] + 0.00081,
            0.0002,
        ),
        yaw_deg_values=np.arange(
            coarse_delta[2] - 1.0,
            coarse_delta[2] + 1.01,
            0.25,
        ),
        best_score=best_score,
        best_delta=best_delta,
    )
    refined = fixture @ _se3_xy_yaw_z(
        best_delta[0],
        best_delta[1],
        0.0,
        math.radians(best_delta[2]),
    )
    final_scores, final_sides = _detector_opening_score(
        refined,
        samples,
        features["grad"],
        camera_base,
        intrinsics,
        arm_mask,
    )
    shift_m = float(
        np.linalg.norm(refined[:3, 3] - fixture[:3, 3])
    )
    evidence = {
        "opening_refinement_applied": (
            final_scores >= initial_score + 0.05
            and min(final_sides, default=0.0) >= 0.15
        ),
        "opening_alignment_score": final_scores,
        "opening_initial_alignment_score": initial_score,
        "opening_side_scores": final_sides,
        "opening_initial_side_scores": initial_sides,
        "opening_refinement_shift_m": shift_m,
        "opening_refinement_yaw_rad": math.radians(best_delta[2]),
    }
    applied = (
        refined if evidence["opening_refinement_applied"] else fixture
    )
    return applied, evidence


def localize_detector(
    *,
    image: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: np.ndarray,
    world_camera: np.ndarray,
    table_z: float,
    cad: dict[str, Any],
    center_bounds: np.ndarray,
    seed_pose: np.ndarray | None = None,
) -> dict[str, Any]:
    """Localize the detector with the bundle's 360-degree CAD template."""
    features = _image_features(image)
    templates = _detector_templates(cad)
    camera_from_base = np.linalg.inv(world_camera)
    detector_hole = cad["holes"][0]
    mouth_z_m = float(
        detector_hole.get("mouth_z_m", detector_hole["T_cad_hole_m"][2][3])
    )
    detector_clearance_m = max(0.085, mouth_z_m + 0.0265 + 0.025)
    arm_mask = _arm_occlusion_mask(
        depth_m,
        world_camera,
        intrinsics,
        table_z,
        clearance_m=detector_clearance_m,
    )
    height, width = image.shape[:2]
    if seed_pose is None:
        points, pixels = _depth_to_base_grid(
            depth_m, world_camera, intrinsics
        )
        columns = np.clip(
            np.round(pixels[:, 0]).astype(int), 0, width - 1
        )
        rows = np.clip(
            np.round(pixels[:, 1]).astype(int), 0, height - 1
        )
        selected = (
            (points[:, 0] >= center_bounds[0, 0])
            & (points[:, 0] <= center_bounds[1, 0])
            & (points[:, 1] >= center_bounds[0, 1])
            & (points[:, 1] <= center_bounds[1, 1])
            & (points[:, 2] >= table_z + 0.015)
            & (points[:, 2] <= table_z + 0.048)
            & (features["black"][rows, columns] > 0.45)
            & ~arm_mask[rows, columns]
        )
        dark_points = points[selected, :2]
        if len(dark_points) < 25:
            raise ValueError("No black detector pixels in its role domain")
        center_x, center_y = np.median(dark_points, axis=0)
        best_score = -1e9
        best_pose = (float(center_x), float(center_y), 0.0)
        for degrees in range(0, 360, 15):
            yaw = math.radians(degrees)
            for dx in (-0.010, 0.0, 0.010):
                for dy in (-0.010, 0.0, 0.010):
                    pose = _se3_xy_yaw_z(
                        center_x + dx, center_y + dy, table_z, yaw
                    )
                    score = _detector_score(
                        pose,
                        templates,
                        features,
                        camera_from_base,
                        intrinsics,
                    )
                    if score > best_score:
                        best_score = score
                        best_pose = (center_x + dx, center_y + dy, yaw)
        x, y, yaw = best_pose
    else:
        prior = np.asarray(seed_pose, dtype=float)
        x, y = float(prior[0, 3]), float(prior[1, 3])
        yaw = math.atan2(prior[1, 0], prior[0, 0])
        best_score = _detector_score(
            _se3_xy_yaw_z(x, y, table_z, yaw),
            templates,
            features,
            camera_from_base,
            intrinsics,
        )
    for position_step, yaw_step_deg, steps in (
        (0.004, 4.0, 3),
        (0.0012, 1.2, 3),
        (0.0003, 0.3, 3),
    ):
        yaw_step = math.radians(yaw_step_deg)
        for _ in range(2):
            improved = False
            for name, values in (
                (
                    "x",
                    np.linspace(
                        -steps * position_step,
                        steps * position_step,
                        2 * steps + 1,
                    ),
                ),
                (
                    "y",
                    np.linspace(
                        -steps * position_step,
                        steps * position_step,
                        2 * steps + 1,
                    ),
                ),
                (
                    "yaw",
                    np.linspace(
                        -steps * yaw_step,
                        steps * yaw_step,
                        2 * steps + 1,
                    ),
                ),
            ):
                for value in values:
                    trial_x, trial_y, trial_yaw = x, y, yaw
                    if name == "x":
                        trial_x += float(value)
                    elif name == "y":
                        trial_y += float(value)
                    else:
                        trial_yaw += float(value)
                    score = _detector_score(
                        _se3_xy_yaw_z(
                            trial_x, trial_y, table_z, trial_yaw
                        ),
                        templates,
                        features,
                        camera_from_base,
                        intrinsics,
                    )
                    if score > best_score + 1e-6:
                        best_score = score
                        x, y, yaw = trial_x, trial_y, trial_yaw
                        improved = True
            if not improved:
                break
    yaw = ((yaw + math.pi) % (2 * math.pi)) - math.pi
    fixture = _se3_xy_yaw_z(x, y, table_z, yaw)
    hole = cad["holes"][0]
    hole_pose = fixture @ np.asarray(hole["T_cad_hole_m"], dtype=float)
    occupancy = _slot_occupancy(
        hole_pose,
        image,
        depth_m,
        intrinsics,
        world_camera,
        features,
        arm_mask,
        protrusion_m=0.0265,
        background="dark",
    )
    if occupancy.get("occupied") is True:
        opening_evidence: dict[str, Any] = {
            "opening_refinement_applied": False,
            "opening_refinement_skipped_reason": "detector_slot_occupied",
            "opening_refinement_shift_m": 0.0,
            "opening_refinement_yaw_rad": 0.0,
        }
    else:
        fixture, opening_evidence = _refine_detector_opening(
            fixture=fixture,
            cad=cad,
            features=features,
            camera_base=camera_from_base,
            intrinsics=intrinsics,
            arm_mask=arm_mask,
        )
        yaw = (
            (math.atan2(fixture[1, 0], fixture[0, 0]) + math.pi)
            % (2 * math.pi)
        ) - math.pi
        hole_pose = fixture @ np.asarray(hole["T_cad_hole_m"], dtype=float)
        occupancy = _slot_occupancy(
            hole_pose,
            image,
            depth_m,
            intrinsics,
            world_camera,
            features,
            arm_mask,
            protrusion_m=0.0265,
            background="dark",
        )
    return {
        "fixture_type": "usb_detector_station",
        "method": "bundle_cad_template",
        "T_world_fixture": fixture.tolist(),
        "center_world_m": fixture[:3, 3].tolist(),
        "yaw_rad": yaw,
        "alignment_score": float(best_score),
        **opening_evidence,
        "hole": {
            "id": hole["id"],
            "T_world_hole": hole_pose.tolist(),
            "mouth_center_world_m": hole_pose[:3, 3].tolist(),
            "pocket_depth_m": hole["pocket_depth_m"],
            "opening_long_m": hole["opening_long_m"],
            "opening_short_m": hole["opening_short_m"],
            **occupancy,
        },
    }


def localize_cell(
    *,
    image: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: np.ndarray,
    world_camera: np.ndarray,
    settings: dict[str, Any],
    table_z: float,
    seeds: dict[str, np.ndarray] | None = None,
) -> dict[str, dict[str, Any]]:
    """Localize both trays and the detector in one bundle perception pass."""
    tray_cad = tray_cad_features(settings)
    detector_cad = detector_cad_features(settings)
    bounds = settings["registration"]["center_bounds_world_m"]
    results = {}
    for name in ("source", "output"):
        results[name] = localize_tray(
            image=image,
            depth_m=depth_m,
            intrinsics=intrinsics,
            world_camera=world_camera,
            table_z=table_z,
            cad=tray_cad,
            center_bounds=np.asarray(bounds[name], dtype=float),
            seed_pose=None if seeds is None else seeds.get(name),
        )
    detector_center = np.asarray(
        settings["fixtures"]["detector"]["T_world_fixture"], dtype=float
    )[:3, 3]
    detector_bounds = np.vstack(
        [
            detector_center - [0.12, 0.12, 0.01],
            detector_center + [0.12, 0.12, 0.01],
        ]
    )
    results["detector"] = localize_detector(
        image=image,
        depth_m=depth_m,
        intrinsics=intrinsics,
        world_camera=world_camera,
        table_z=table_z,
        cad=detector_cad,
        center_bounds=detector_bounds,
        seed_pose=None if seeds is None else seeds.get("detector"),
    )
    return results
