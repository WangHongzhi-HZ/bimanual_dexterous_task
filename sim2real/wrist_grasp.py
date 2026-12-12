"""Verify a held USB with the picking arm's calibrated wrist RGB-D camera."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from common import paths
from sim2real import cad_pointcloud
from sim2real import camera
from sim2real import live_scene
from sim2real import scene_calibrated

SCHEMA = "usb_wrist_grasp_verification_v1"
CALIBRATION_SCHEMA = "usb_wrist_calibration_binding_v1"
ROLE_TO_SLA_SIDE = {"source_arm": "left", "destination_arm": "right"}
SUPPORTED_DISTORTION_MODELS = {
    "brown_conrady",
    "inverse_brown_conrady",
    "modified_brown_conrady",
}
XY_REFINEMENT_MINIMUM_MODEL_COVERAGE = 0.15


def _resolve(value: str | Path) -> Path:
    """Resolve a calibration path independently of the shell directory."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else paths.REPO_ROOT / path


def _binding(config: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return accepted wrist settings and their source calibration binding."""
    settings = config.get("online_backend", {}).get("wrist_grasp_verification")
    if not isinstance(settings, dict):
        raise ValueError("Wrist grasp verification configuration is missing")
    if settings.get("enabled") is not True:
        return settings, {}
    binding = config.get("perception", {}).get("wrist_calibration")
    if not isinstance(binding, dict):
        raise ValueError("Wrist grasp verification configuration is missing")
    if (
        settings.get("schema") != SCHEMA
        or binding.get("schema") != CALIBRATION_SCHEMA
    ):
        raise ValueError("Wrist grasp verification schema is unsupported")
    return settings, binding


def _matcher_settings(config: dict[str, Any]) -> dict[str, Any]:
    """Apply wrist-specific occlusion tolerance to the shared CAD matcher."""
    scene = config.get("online_backend", {}).get("scene", {})
    result = dict(scene.get("pointcloud_occupancy") or {})
    wrist = config.get("online_backend", {}).get(
        "wrist_grasp_verification", {}
    )
    if "minimum_inlier_fraction" in wrist:
        result["minimum_inlier_fraction"] = wrist[
            "minimum_inlier_fraction"
        ]
    return result


def undistort_rgbd(frame: camera.Frame) -> camera.Frame:
    """Convert calibrated inverse-distorted RGB-D to a pinhole capture."""
    if (
        frame.depth is None
        or frame.depth_scale_m is None
        or frame.color_intrinsics is None
        or not frame.depth_aligned_to_color
    ):
        raise ValueError("Wrist undistortion requires aligned RGB-D")
    metadata = frame.color_distortion or {}
    model = str(metadata.get("model", "")).removeprefix("distortion.")
    coefficients = np.asarray(
        metadata.get("coeffs", [0.0] * 5), dtype=float
    )
    if (
        coefficients.shape != (5,)
        or not np.isfinite(coefficients).all()
        or (np.any(np.abs(coefficients) > 1e-12)
            and model not in SUPPORTED_DISTORTION_MODELS)
    ):
        raise ValueError(
            f"Unsupported wrist camera distortion: {model}"
        )
    if not np.any(np.abs(coefficients) > 1e-12):
        return frame
    fx, fy, cx, cy = frame.color_intrinsics
    matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    shape = frame.color.shape[:2]
    map_x, map_y = cv2.initUndistortRectifyMap(
        matrix,
        coefficients,
        None,
        matrix,
        (shape[1], shape[0]),
        cv2.CV_32FC1,
    )
    color = cv2.remap(
        frame.color,
        map_x,
        map_y,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )
    depth = cv2.remap(
        frame.depth,
        map_x,
        map_y,
        cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
    )
    return camera.Frame(
        color=color,
        depth=depth,
        timestamp=frame.timestamp,
        color_intrinsics=frame.color_intrinsics,
        depth_scale_m=frame.depth_scale_m,
        color_distortion={"model": "distortion.none", "coeffs": [0.0] * 5},
        frame_id=frame.frame_id,
        depth_aligned_to_color=True,
    )


def validate_configuration(config: dict[str, Any]) -> list[str]:
    """Validate wrist cameras, hand-eye evidence, and bounded verification."""
    try:
        settings, binding = _binding(config)
    except (TypeError, ValueError) as error:
        return [str(error)]
    if settings.get("enabled") is not True:
        return []
    gaps = []
    source = _resolve(binding.get("source", ""))
    try:
        if hashlib.sha256(source.read_bytes()).hexdigest() != binding.get(
            "sha256"
        ):
            gaps.append("Wrist calibration source hash differs")
            calibration = {}
        else:
            calibration = json.loads(source.read_text())
    except (OSError, TypeError, ValueError):
        gaps.append("Wrist calibration source is missing or unreadable")
        calibration = {}
    minimum_points = settings.get("minimum_consecutive_matches")
    if type(minimum_points) is not int or minimum_points not in (1, 2):
        gaps.append(
            "wrist_grasp_verification.minimum_consecutive_matches "
            "must be 1 or 2"
        )
    inlier_fraction = settings.get("minimum_inlier_fraction", 0.8)
    if (
        isinstance(inlier_fraction, bool)
        or not isinstance(inlier_fraction, (int, float))
        or not math.isfinite(inlier_fraction)
        or not 0.6 <= inlier_fraction <= 1
    ):
        gaps.append(
            "wrist_grasp_verification.minimum_inlier_fraction "
            "must be in 0.6..1"
        )
    for name, low, high in (
        ("micro_lift_m", 0.003, 0.02),
        ("maximum_tcp_drift_m", 0.0001, 0.003),
        ("maximum_tcp_drift_rad", 0.0001, 0.02),
    ):
        value = settings.get(name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not low <= value <= high
        ):
            gaps.append(f"wrist_grasp_verification.{name} is invalid")
    mapping = config.get("perception", {}).get("camera_role_mapping", {})
    cameras = config.get("perception", {}).get("cameras", {})
    sides = binding.get("sides", {})
    for role, sla_side in ROLE_TO_SLA_SIDE.items():
        position = mapping.get(role)
        camera_config = cameras.get(position) if position else None
        if (
            not isinstance(camera_config, dict)
            or camera_config.get("align_to_color") is not True
            or camera_config.get("enable_depth") is not True
        ):
            gaps.append(f"perception.cameras.{position} requires aligned RGB-D")
        bound = sides.get(role, {})
        if bound.get("sla_side") != sla_side:
            gaps.append(
                f"perception.wrist_calibration.sides.{role}.sla_side "
                f"must be {sla_side}"
            )
        try:
            embedded = live_scene.rigid(bound.get("T_flange_camera_rgb"))
            source_transform = live_scene.rigid(
                calibration.get("sides", {})
                .get(sla_side, {})
                .get("T_flange_camera_rgb")
            )
            if not np.allclose(embedded, source_transform, atol=1e-12, rtol=0):
                gaps.append(
                    f"perception.wrist_calibration.sides.{role} differs "
                    "from its hashed source"
                )
        except (TypeError, ValueError) as error:
            gaps.append(f"perception.wrist_calibration.sides.{role}: {error}")
        bound_camera = bound.get("camera_position")
        if bound_camera != position:
            gaps.append(
                f"perception.wrist_calibration.sides.{role} camera differs "
                f"from camera_role_mapping.{role}"
            )
    try:
        cad_pointcloud.validate_settings(
            _matcher_settings(config), wrist_occlusion=True
        )
    except (TypeError, ValueError) as error:
        gaps.append(f"Wrist USB CAD matcher: {error}")
    return gaps


class WristGraspVerifier:
    """Match a predicted held USB to source/destination wrist RGB-D."""

    def __init__(self, config: dict[str, Any]) -> None:
        """Load immutable wrist extrinsics and USB occupancy geometry."""
        self.settings, binding = _binding(config)
        gaps = validate_configuration(config)
        if gaps:
            raise ValueError("; ".join(gaps))
        self.config = config
        self.enabled = self.settings.get("enabled") is True
        self.cameras = config["perception"]["camera_role_mapping"]
        self.bounds = np.asarray(
            config["online_backend"]["scene"]["usb_half_extents_m"],
            dtype=float,
        )
        if self.bounds.shape != (3,) or not np.isfinite(self.bounds).all():
            raise ValueError("USB half extents are invalid")
        self.full_bounds = np.array([-self.bounds, self.bounds])
        self.matcher_settings = _matcher_settings(config)
        self.matcher = cad_pointcloud.UsbOccupancyMatcher(
            self.matcher_settings, wrist_occlusion=True
        )
        self.transforms = {
            role: live_scene.rigid(item["T_flange_camera_rgb"])
            for role, item in binding["sides"].items()
        }

    def verify(
        self,
        frame: camera.Frame,
        role: str,
        T_world_tcp: np.ndarray,
        T_tcp_usb: np.ndarray,
        *,
        refine_xy: bool = False,
    ) -> dict[str, Any]:
        """Match one wrist frame against the predicted grasped USB volume."""
        if not self.enabled:
            return {"enabled": False}
        if (
            frame.depth is None
            or frame.depth_scale_m is None
            or frame.color_intrinsics is None
            or not frame.depth_aligned_to_color
        ):
            raise ValueError("Wrist verification requires aligned RGB-D")
        frame = undistort_rgbd(frame)
        T_world_tcp = live_scene.rigid(T_world_tcp)
        T_tcp_usb = live_scene.rigid(T_tcp_usb)
        T_world_usb = T_world_tcp @ T_tcp_usb
        flange_tcp = live_scene.rigid(
            self.config["arms"][role]["T_real_flange_controller_tcp"]
        )
        T_world_camera = (
            T_world_tcp @ np.linalg.inv(flange_tcp) @ (self.transforms[role])
        )
        T_camera_usb = np.linalg.inv(T_world_camera) @ T_world_usb
        depth = frame.depth.astype(float) * frame.depth_scale_m
        if depth.shape != frame.color.shape[:2]:
            raise ValueError("Wrist depth is not aligned to color")
        roi, pixels = self._project_box(T_camera_usb, self.full_bounds, frame)
        x0, y0, x1, y1 = roi
        fx, fy, cx, cy = frame.color_intrinsics
        ys, xs = np.indices((y1 - y0, x1 - x0))
        xy = np.stack([(xs + x0 - cx) / fx, (ys + y0 - cy) / fy], axis=-1)
        local_directions = np.dstack([xy, np.ones(xy.shape[:2])])
        world_directions = local_directions @ T_world_camera[:3, :3].T
        usb_directions = world_directions @ T_world_usb[:3, :3]
        camera_origin = (
            np.linalg.inv(T_world_usb) @ np.r_[T_world_camera[:3, 3], 1]
        )
        entry, exit_ = scene_calibrated.ray_box_intervals(
            camera_origin[:3], usb_directions, self.full_bounds
        )
        selected = np.isfinite(entry) & (entry > 0) & (exit_ >= entry)
        values = depth[y0:y1, x0:x1]
        valid = selected & np.isfinite(values) & (values > 0)
        selected_count = int(np.count_nonzero(selected))
        if selected_count < self.matcher_settings["minimum_points"]:
            raise ValueError("Predicted wrist USB region has too few pixels")
        tolerance = float(
            self.matcher_settings["maximum_translation_m"]
            + self.matcher_settings["maximum_correspondence_m"]
        )
        foreground = (
            valid
            & (values >= entry - tolerance)
            & (values <= exit_ + tolerance)
        )
        observed = (
            camera_origin[:3]
            + usb_directions[foreground] * values[foreground, None]
        )
        matched = self.matcher.match(
            observed,
            camera_origin[:3],
            self.full_bounds,
            selected_count,
            minimum_model_coverage=(
                XY_REFINEMENT_MINIMUM_MODEL_COVERAGE if refine_xy else None
            ),
        )
        evidence = {
            "enabled": True,
            "frame_id": frame.frame_id,
            "captured_at_unix_s": frame.timestamp,
            "camera_position": self.cameras[role],
            "roi_xyxy": list(roi),
            "projected_pixels": pixels,
            "selected_pixels": selected_count,
            "valid_depth_fraction": float(
                np.count_nonzero(valid) / selected_count
            ),
            "foreground_pixels": int(np.count_nonzero(foreground)),
            "T_world_wrist_camera": T_world_camera.tolist(),
            "T_world_predicted_usb": T_world_usb.tolist(),
            **matched.evidence,
        }
        if refine_xy:
            evidence["xy_refinement"] = True
        return evidence

    @staticmethod
    def _project_box(
        T_camera_usb: np.ndarray,
        bounds: np.ndarray,
        frame: camera.Frame,
    ) -> tuple[tuple[int, int, int, int], int]:
        """Project the full USB CAD bounds to one bounded image ROI."""
        local = np.array(
            [
                [x, y, z]
                for x in (bounds[0, 0], bounds[1, 0])
                for y in (bounds[0, 1], bounds[1, 1])
                for z in (bounds[0, 2], bounds[1, 2])
            ],
            dtype=float,
        )
        camera_points = local @ T_camera_usb[:3, :3].T + T_camera_usb[:3, 3]
        if np.any(camera_points[:, 2] <= 0):
            raise ValueError("Predicted USB is behind the wrist camera")
        fx, fy, cx, cy = frame.color_intrinsics
        points = np.stack(
            [
                fx * camera_points[:, 0] / camera_points[:, 2] + cx,
                fy * camera_points[:, 1] / camera_points[:, 2] + cy,
            ],
            axis=-1,
        )
        low = np.floor(points.min(axis=0)).astype(int) - 2
        high = np.ceil(points.max(axis=0)).astype(int) + 2
        height, width = frame.color.shape[:2]
        roi = (
            max(0, int(low[0])),
            max(0, int(low[1])),
            min(width, int(high[0])),
            min(height, int(high[1])),
        )
        if roi[0] >= roi[2] or roi[1] >= roi[3]:
            raise ValueError("Predicted USB leaves the wrist image")
        return roi, (roi[2] - roi[0]) * (roi[3] - roi[1])
