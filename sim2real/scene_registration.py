"""Localize current fixtures with the 20261209 CAD-template algorithms."""

from __future__ import annotations

import copy
import itertools
import json
import math
import time
from collections import abc
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from sim2real import bundle_perception
from sim2real import camera
from sim2real import live_scene
from sim2real import scene_calibrated
from sim2real import supplied_calibration
from sim2real import wrist_grasp

TRAYS = ("source", "output")
BUNDLE_OCCUPANCY_MINIMUM_SCORE = 0.80
OUTPUT_DEPTH_PAIR_MAX_GAP_S = 0.15
P50_GRID_STEP_M = 0.05
P50_GRID_OFFSET_M = 0.025
P50_TABLE_TOP_Z_OFFSET_M = 0.0002
P50_MIN_INLIERS = 12
P50_MAX_RMSE_PX = 1.5
P50_MAX_TRANSLATION_M = 0.015
P50_MAX_ROTATION_DEG = 2.5


def configure(config: dict[str, Any]) -> dict[str, Any]:
    """Enable measured fixture poses without changing physical acceptance."""
    supplied_calibration.validate_import(config)
    result = copy.deepcopy(config)
    scene = result["online_backend"]["scene"]
    scene["kind"] = "registered_rgbd"
    scene["fixture_pose_source"] = "bundle_cad_template_rgbd"
    scene["registration"] = {
        "minimum_alignment_score": 1.0,
        "minimum_detector_alignment_score": 1.5,
        "minimum_visible_slots": 8,
        "maximum_tilt_rad": 0.1,
        "maximum_yaw_change_rad": float(np.deg2rad(80)),
        "detector_maximum_yaw_change_rad": float(np.deg2rad(30)),
        "maximum_height_change_m": 0.01,
        "maximum_translation_m": 0.25,
        "minimum_fixture_clearance_m": 0.01,
        "wrist_maximum_shift_m": 0.03,
        "wrist_maximum_yaw_change_rad": float(np.deg2rad(3)),
        "wrist_minimum_alignment_score": 0.85,
        "center_bounds_world_m": {},
    }
    centers = {
        name: live_scene.rigid(scene["fixtures"][name]["T_world_fixture"])[
            :3, 3
        ]
        for name in live_scene.FIXTURES
    }
    for name in TRAYS:
        center = centers[name]
        low = center - [0.25, 0.25, 0.01]
        high = center + [0.25, 0.25, 0.01]
        if center[0] < centers["detector"][0]:
            high[0] = centers["detector"][0] - 0.075
        else:
            low[0] = centers["detector"][0] + 0.075
        scene["registration"]["center_bounds_world_m"][name] = [
            low.tolist(),
            high.tolist(),
        ]
    online = result["online_backend"]
    online["path_planning"] = {
        "kind": "registered_kinematics",
        "collision_margin_m": 0.001,
        "maximum_joint_step_rad": 0.01,
        "maximum_joint_tracking_error_rad": 0.035,
        "fk_position_tolerance_m": 0.005,
        "fk_rotation_tolerance_rad": 0.05,
        "approach_clearance_m": 0.06,
        "transit_clearance_m": 0.06,
    }
    return result


def validate_settings(settings: dict[str, Any]) -> None:
    """Require finite template thresholds and separated tray domains."""
    limits = {
        "minimum_alignment_score": (-100, 100),
        "minimum_detector_alignment_score": (-100, 100),
        "minimum_visible_slots": (8, 12),
        "maximum_tilt_rad": (0.001, 0.2),
        "maximum_yaw_change_rad": (0.001, float(np.pi)),
        "detector_maximum_yaw_change_rad": (0.001, float(np.pi)),
        "maximum_height_change_m": (0.0001, 0.02),
        "maximum_translation_m": (0.001, 1.0),
        "minimum_fixture_clearance_m": (0.005, 0.05),
        "wrist_maximum_shift_m": (0.001, 0.03),
        "wrist_maximum_yaw_change_rad": (0.001, float(np.deg2rad(10))),
        "wrist_minimum_alignment_score": (-100, 100),
    }
    for name, (low, high) in limits.items():
        value = settings.get(name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not low <= value <= high
        ):
            raise ValueError(f"scene.registration.{name} is invalid")
    allow_shared = settings.get("allow_shared_tray_domain", False)
    if not isinstance(allow_shared, bool):
        raise ValueError(
            "scene.registration.allow_shared_tray_domain is invalid"
        )
    enable_p50 = settings.get("enable_head_p50_self_calibration", False)
    if not isinstance(enable_p50, bool):
        raise ValueError(
            "scene.registration.enable_head_p50_self_calibration is invalid"
        )
    bounds = settings.get("center_bounds_world_m", {})
    boxes = {}
    for name in TRAYS:
        box = np.asarray(bounds.get(name), dtype=float)
        if (
            box.shape != (2, 3)
            or not np.isfinite(box).all()
            or not np.all(box[1] > box[0])
        ):
            raise ValueError(f"{name} requires finite registration bounds")
        boxes[name] = box
    if not allow_shared and np.all(
        np.minimum(boxes["source"][1], boxes["output"][1])
        > np.maximum(boxes["source"][0], boxes["output"][0])
    ):
        raise ValueError("Tray identity domains overlap")


def _periodic_difference(first: float, second: float, period: float) -> float:
    """Return the smallest signed angular difference under one period."""
    return (first - second + period / 2) % period - period / 2


def _xy_yaw(pose: np.ndarray, period: float) -> tuple[float, float]:
    """Return the planar yaw represented by a horizontal fixture frame."""
    del period
    return (
        float(math.atan2(pose[1, 0], pose[0, 0])),
        float(math.atan2(pose[1, 1], pose[0, 1])),
    )


def refine_head_camera_p50(
    image: np.ndarray,
    intrinsics: np.ndarray,
    prior_world_camera: np.ndarray,
    table_top_z_m: float,
    depth_m: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Refine head camera extrinsics against the tabletop P50 hole lattice.

    Uses a bounded coplanar PnP fit with iterative outlier rejection and a
    supplied prior. Returns the prior unchanged whenever holes are absent or
    do not satisfy strict reprojection, span, and motion guards.
    """
    prior = live_scene.rigid(prior_world_camera)
    if image.ndim < 2 or min(image.shape[:2]) < 64:
        return prior, {"applied": False, "reason": "image_too_small"}
    gray = (
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if image.ndim == 3
        else image.astype(np.float32)
    )
    height, width = gray.shape
    background = cv2.GaussianBlur(gray, (0, 0), 9.0)
    darkness = background - gray
    peaks = cv2.GaussianBlur(darkness, (7, 7), 1.6)
    xs = np.arange(-12, 13, dtype=float) * P50_GRID_STEP_M + P50_GRID_OFFSET_M
    ys = np.arange(-8, 14, dtype=float) * P50_GRID_STEP_M + P50_GRID_OFFSET_M
    grid = np.array(
        [[x, y, float(table_top_z_m)] for x in xs for y in ys],
        dtype=np.float64,
    )
    intrinsics_f64 = np.asarray(intrinsics, dtype=np.float64)
    distortion = np.zeros(5, dtype=np.float64)
    current = prior.copy()
    margin = 14
    obj_arr = np.empty((0, 3), dtype=np.float64)
    img_arr = np.empty((0, 2), dtype=np.float64)
    inlier_idx = np.empty(0, dtype=int)
    refined_errs = np.empty(0, dtype=np.float64)

    for search_radius, trim_px in ((18, 4.0), (8, 2.5), (5, 2.0)):
        camera_from_world = np.linalg.inv(current)
        pts_cam = (
            grid @ camera_from_world[:3, :3].T + camera_from_world[:3, 3]
        )
        valid = pts_cam[:, 2] > 0.15
        if not np.any(valid):
            return prior, {"applied": False, "reason": "no_visible_grid"}
        uv_h = pts_cam[valid] @ intrinsics_f64.T
        uv = uv_h[:, :2] / uv_h[:, 2:3]
        cand_world = grid[valid]
        pad = search_radius + margin
        in_image = (
            (uv[:, 0] >= pad)
            & (uv[:, 0] < width - pad)
            & (uv[:, 1] >= pad)
            & (uv[:, 1] < height - pad)
        )
        obj_pts: list[np.ndarray] = []
        img_pts: list[list[float]] = []
        for world_pt, (u0, v0) in zip(cand_world[in_image], uv[in_image]):
            iu = int(round(float(u0)))
            iv = int(round(float(v0)))
            patch = peaks[
                iv - search_radius : iv + search_radius + 1,
                iu - search_radius : iu + search_radius + 1,
            ]
            py, px = np.unravel_index(int(np.argmax(patch)), patch.shape)
            cu = iu - search_radius + int(px)
            cv_row = iv - search_radius + int(py)
            peak = float(darkness[cv_row, cu])
            if peak < 35.0:
                continue
            if not (
                margin <= cu < width - margin
                and margin <= cv_row < height - margin
            ):
                continue
            ring = gray[cv_row - 12 : cv_row + 13, cu - 12 : cu + 13]
            if float(np.percentile(ring, 75)) < 85.0:
                continue
            sub = darkness[cv_row - 6 : cv_row + 7, cu - 6 : cu + 7]
            mask = sub >= 0.45 * peak
            area = int(mask.sum())
            if not (8 <= area <= 95):
                continue
            if (
                mask[0, :].any()
                or mask[-1, :].any()
                or mask[:, 0].any()
                or mask[:, -1].any()
            ):
                continue
            yy, xx = np.nonzero(mask)
            weights = sub[mask]
            weight_sum = float(np.sum(weights))
            if weight_sum <= 0.0:
                continue
            su = float(cu - 6 + np.sum(xx * weights) / weight_sum)
            sv = float(cv_row - 6 + np.sum(yy * weights) / weight_sum)
            cov = np.cov(np.vstack([xx, yy]), aweights=weights)
            eigvals = np.linalg.eigvalsh(cov)
            if eigvals[0] <= 0.1 or eigvals[1] / eigvals[0] > 4.0:
                continue
            if depth_m is not None and depth_m.shape == gray.shape:
                d_patch = depth_m[cv_row - 8 : cv_row + 9, cu - 8 : cu + 9]
                d_valid = d_patch[d_patch > 0.1]
                if len(d_valid) >= 20:
                    expected_z = float(
                        (camera_from_world @ np.append(world_pt, 1.0))[2]
                    )
                    if abs(float(np.median(d_valid)) - expected_z) > 0.025:
                        continue
            obj_pts.append(world_pt)
            img_pts.append([su, sv])
        if len(obj_pts) < P50_MIN_INLIERS:
            return prior, {
                "applied": False,
                "reason": "insufficient_holes",
                "candidates": len(obj_pts),
            }
        obj_arr = np.asarray(obj_pts, dtype=np.float64)
        img_arr = np.asarray(img_pts, dtype=np.float64)
        rvec, _ = cv2.Rodrigues(camera_from_world[:3, :3])
        tvec = camera_from_world[:3, 3:4].copy()
        inlier_idx = np.arange(len(obj_arr))
        all_errs = np.zeros(len(obj_arr), dtype=np.float64)
        for _ in range(4):
            rvec, tvec = cv2.solvePnPRefineLM(
                obj_arr[inlier_idx],
                img_arr[inlier_idx],
                intrinsics_f64,
                distortion,
                rvec,
                tvec,
            )
            proj, _ = cv2.projectPoints(
                obj_arr, rvec, tvec, intrinsics_f64, distortion
            )
            all_errs = np.linalg.norm(proj.reshape(-1, 2) - img_arr, axis=1)
            threshold = max(trim_px, 2.5 * float(np.median(all_errs)))
            next_idx = np.flatnonzero(all_errs <= threshold)
            if len(next_idx) < P50_MIN_INLIERS:
                break
            inlier_idx = next_idx
        refined_errs = all_errs[inlier_idx]
        rot_cw, _ = cv2.Rodrigues(rvec)
        next_cw = np.eye(4, dtype=np.float64)
        next_cw[:3, :3] = rot_cw
        next_cw[:3, 3] = tvec.ravel()
        current = np.linalg.inv(next_cw)

    prior_cw = np.linalg.inv(prior)
    prior_rvec, _ = cv2.Rodrigues(prior_cw[:3, :3])
    prior_proj, _ = cv2.projectPoints(
        obj_arr[inlier_idx],
        prior_rvec,
        prior_cw[:3, 3:4],
        intrinsics_f64,
        distortion,
    )
    prior_errs = np.linalg.norm(
        prior_proj.reshape(-1, 2) - img_arr[inlier_idx], axis=1
    )
    prior_rmse = float(np.sqrt(np.mean(prior_errs**2)))
    refined_rmse = float(np.sqrt(np.mean(refined_errs**2)))
    refined_median = float(np.median(refined_errs))
    span_x = float(np.ptp(obj_arr[inlier_idx, 0]))
    span_y = float(np.ptp(obj_arr[inlier_idx, 1]))
    translation_delta = current[:3, 3] - prior[:3, 3]
    translation_norm = float(np.linalg.norm(translation_delta))
    delta_rot = prior[:3, :3].T @ current[:3, :3]
    rotation_deg = math.degrees(
        math.acos(
            float(np.clip((np.trace(delta_rot) - 1.0) / 2.0, -1.0, 1.0))
        )
    )
    valid_fit = (
        len(inlier_idx) >= P50_MIN_INLIERS
        and refined_rmse < P50_MAX_RMSE_PX
        and refined_median < 1.2
        and span_x >= 0.20
        and span_y >= 0.15
        and translation_norm < P50_MAX_TRANSLATION_M
        and rotation_deg < P50_MAX_ROTATION_DEG
    )
    needs_update = refined_rmse < prior_rmse - 0.15
    applied = bool(valid_fit and needs_update)
    reason = (
        "updated"
        if applied
        else ("prior_already_accurate" if valid_fit else "guard_rejected")
    )
    evidence = {
        "applied": applied,
        "reason": reason,
        "inliers": int(len(inlier_idx)),
        "candidates": int(len(obj_arr)),
        "prior_rmse_px": prior_rmse,
        "refined_rmse_px": refined_rmse,
        "refined_median_px": refined_median,
        "span_xy_m": [span_x, span_y],
        "translation_delta_m": translation_delta.tolist(),
        "rotation_delta_deg": rotation_deg,
    }
    return (current if applied else prior), evidence


class RegisteredSceneSource(scene_calibrated.CalibratedSceneSource):
    """Measure every fixture per frame with bundle CAD templates."""

    def __init__(self, config: dict[str, Any]) -> None:
        """Load supplied calibration without opening cameras or controllers."""
        super().__init__(config)
        compensated = config["perception"].get(
            "T_world_head_camera_compensated"
        )
        if compensated is not None:
            fields = config["online_backend"]["calibration_import"]["fields"]
            binding = fields.get("perception.T_world_head_camera_compensated")
            if not binding or binding.get("kind") != "calibration":
                raise ValueError("Missing compensated head camera binding")
            self.world_camera = live_scene.rigid(compensated)
        self.registration = self.settings["registration"]
        validate_settings(self.registration)
        self._tray_cad = bundle_perception.tray_cad_features(self.settings)
        self._detector_cad = bundle_perception.detector_cad_features(
            self.settings
        )
        self._registered: dict[str, np.ndarray] = {}
        self._previous_tray_poses: dict[str, np.ndarray] = {}
        self.registration_evidence: dict[str, Any] = {}
        self.output_depth_evidence: list[dict[str, Any]] = []
        self._previous_head: camera.Frame | None = None
        self._head_p50_checked = False
        self.head_p50_evidence: dict[str, Any] = {}
        self._arm_anchors: dict[str, np.ndarray] = {}
        arms = config.get("arms", {})
        for fixture_name, role in (
            ("source", "source_arm"),
            ("output", "destination_arm"),
        ):
            if role in arms and "T_world_real_base" in arms[role]:
                self._arm_anchors[fixture_name] = live_scene.rigid(
                    arms[role]["T_world_real_base"]
                )[:2, 3]
        self._wrist_transforms: dict[str, np.ndarray] = {}
        binding = config.get("perception", {}).get("wrist_calibration", {})
        for role, item in binding.get("sides", {}).items():
            if role in ("source_arm", "destination_arm"):
                self._wrist_transforms[role] = live_scene.rigid(
                    item["T_flange_camera_rgb"]
                )

    def observe(
        self,
        frames: abc.Mapping[str, camera.Frame],
        context: dict[str, Any],
        *,
        previous_head: camera.Frame | None = None,
    ) -> live_scene.Observation:
        """Use a second capture only for missing output background rays."""
        self.output_depth_evidence.clear()
        current = frames["head"]
        if (
            previous_head is not None
            and previous_head.frame_id
            and current.frame_id
            and previous_head.frame_id != current.frame_id
            and 0
            < current.timestamp - previous_head.timestamp
            <= OUTPUT_DEPTH_PAIR_MAX_GAP_S
            and previous_head.depth_aligned_to_color
            and previous_head.depth is not None
            and current.depth is not None
            and previous_head.depth.shape == current.depth.shape
            and previous_head.depth_scale_m == current.depth_scale_m
            and previous_head.color_intrinsics == current.color_intrinsics
            and previous_head.color_distortion == current.color_distortion
        ):
            self._previous_head = previous_head
        try:
            return super().observe(frames, context)
        finally:
            self._previous_head = None

    def _validate_pose(self, name: str, pose: np.ndarray) -> None:
        """Bound a bundle hypothesis by calibration, role and fit tolerance."""
        spec = self.registration
        pose = live_scene.rigid(pose)
        prior = self.reference_fixtures[name]
        delta = np.linalg.inv(prior) @ pose
        tilt = math.acos(float(np.clip(pose[2, 2], -1.0, 1.0)))
        yaw, _ = _xy_yaw(pose, math.pi)
        previous_yaw, _ = _xy_yaw(prior, math.pi)
        period = math.pi if name in TRAYS else 2 * math.pi
        yaw_limit = (
            spec["maximum_yaw_change_rad"]
            if name in TRAYS
            else spec["detector_maximum_yaw_change_rad"]
        )
        yaw_error = abs(_periodic_difference(yaw, previous_yaw, period))
        if name in TRAYS:
            bounds = np.asarray(spec["center_bounds_world_m"][name])
            outside_domain = (
                np.any(pose[:3, 3] < bounds[0])
                or np.any(pose[:3, 3] > bounds[1])
            )
        else:
            outside_domain = False
        if (
            outside_domain
            or np.linalg.norm(delta[:3, 3])
            > spec["maximum_translation_m"]
            or abs(delta[2, 3]) > spec["maximum_height_change_m"]
            or tilt > spec["maximum_tilt_rad"]
            or yaw_error > yaw_limit
        ):
            raise ValueError(f"{name}: pose leaves its registration bounds")

    def _check_service(self) -> None:
        """Use the local CAD fit; the online bundle needs no pose service."""
        self._service_checked = True

    def _accept_result(self, name: str, result: dict[str, Any]) -> np.ndarray:
        """Check bundle score and visibility before accepting a pose."""
        minimum = (
            self.registration["minimum_alignment_score"]
            if name in TRAYS
            else self.registration["minimum_detector_alignment_score"]
        )
        score = float(result.get("alignment_score", -math.inf))
        if not math.isfinite(score) or score < minimum:
            raise ValueError(f"{name}: CAD-template alignment is insufficient")
        pose = live_scene.rigid(result["T_world_fixture"])
        self._validate_pose(name, pose)
        evidence = {
            **result,
            "T_world_fixture": pose.tolist(),
            "fixture_pose_source": "bundle_cad_template_rgbd",
            "alignment_score": score,
        }
        if name in TRAYS:
            visible = len(result["occupied_slots"]) + len(
                result["empty_slots"]
            )
            if visible < self.registration["minimum_visible_slots"]:
                raise ValueError(f"{name}: too few visible CAD slots")
            evidence["visible_slots"] = visible
        return pose

    def _validate_layout(self, fixtures: dict[str, np.ndarray]) -> None:
        """Reject overlapping fixture envelopes or ambiguous tray assignment."""
        polygons = {}
        for name, pose in fixtures.items():
            bounds = np.asarray(
                self.settings["fixtures"][name]["bounds_fixture_m"]
            )
            corners = np.array(
                list(itertools.product(*zip(bounds[0], bounds[1])))
            )
            world = corners @ pose[:3, :3].T + pose[:3, 3]
            polygons[name] = cv2.convexHull(
                world[:, :2].astype(np.float32)
            ).reshape(-1, 2)
        for first, second in itertools.combinations(fixtures, 2):
            gaps = []
            for polygon in (polygons[first], polygons[second]):
                edges = np.roll(polygon, -1, axis=0) - polygon
                for edge in edges:
                    normal = np.array([-edge[1], edge[0]])
                    normal /= np.linalg.norm(normal)
                    left = polygons[first] @ normal
                    right = polygons[second] @ normal
                    gaps.append(
                        max(
                            right.min() - left.max(),
                            left.min() - right.max(),
                        )
                    )
            if max(gaps) < self.registration["minimum_fixture_clearance_m"]:
                raise ValueError(
                    f"{first}/{second}: fixture clearance too small"
                )

    def localize(self, frame: camera.Frame) -> dict[str, Any]:
        """Measure fixture and slot poses from one fresh head RGB-D frame."""
        if (
            frame.depth is None
            or frame.depth_scale_m is None
            or not frame.depth_aligned_to_color
        ):
            raise ValueError("Fixture localization requires aligned head depth")
        if (
            not 0 <= time.time() - frame.timestamp <= self.maximum_age_s
            or frame.timestamp <= self._last_timestamp
            or not frame.frame_id
            or frame.frame_id == self._last_frame
        ):
            raise ValueError("Fixture localization capture is stale or future")
        intrinsics, distortion = self._intrinsics(frame)
        depth = frame.depth.astype(float) * frame.depth_scale_m
        self._prepare_capture(frame, depth, intrinsics, distortion)
        if time.time() - frame.timestamp > self.maximum_age_s:
            raise ValueError(
                "Fixture localization exceeded capture freshness"
            )
        self._last_frame = frame.frame_id
        self._last_timestamp = frame.timestamp
        return {
            "schema": "usb_live_fixture_registration_v1",
            "frame_id": frame.frame_id,
            "captured_at_unix_s": frame.timestamp,
            "fixture_pose_source": self.settings["fixture_pose_source"],
            "T_world_head_camera": self.world_camera.tolist(),
            "fixtures": {
                name: pose.tolist() for name, pose in self._registered.items()
            },
            "slots": {
                name: [
                    {
                        "slot": entry["slot"],
                        "T_world_usb_target": (
                            self._registered[name]
                            @ live_scene.rigid(
                                entry["T_fixture_usb_target"]
                            )
                        ).tolist(),
                        "roi_xyxy": entry["roi_xyxy"],
                    }
                    for entry in self.settings["fixtures"][name]["slots"]
                ]
                for name in TRAYS
            },
            "registration": self.registration_evidence,
            "head_camera_p50": self.head_p50_evidence,
            "inventory_verified": False,
            "physical_acceptance_updated": False,
            "motion_commands_sent": 0,
            "gripper_commands_sent": 0,
            "tool_switches": 0,
        }

    @staticmethod
    def save_capture(frame: camera.Frame, directory: Path) -> None:
        """Save raw read-only evidence to a new directory."""
        if frame.depth is None:
            raise ValueError("Capture evidence requires head depth")
        directory.mkdir(parents=True, exist_ok=False)
        if not cv2.imwrite(str(directory / "head_color.png"), frame.color):
            raise OSError("Cannot save head camera evidence")
        metadata = {
            "timestamp": frame.timestamp,
            "color_intrinsics": frame.color_intrinsics,
            "depth_scale_m": frame.depth_scale_m,
            "color_distortion": frame.color_distortion,
            "frame_id": frame.frame_id,
            "depth_aligned_to_color": frame.depth_aligned_to_color,
        }
        np.savez_compressed(
            directory / "head_rgbd.npz",
            color_bgr=frame.color,
            depth=frame.depth,
            metadata=np.array(json.dumps(metadata)),
        )

    def _prepare_capture(
        self,
        frame: camera.Frame,
        depth: np.ndarray,
        intrinsics: np.ndarray,
        distortion: np.ndarray,
    ) -> None:
        """Localize all fixtures before rebuilding complete slot volumes."""
        self._registered.clear()
        self._check_capture(frame, depth, intrinsics, distortion)
        table_z = float(self.reference_fixtures["source"][2, 3])
        if (
            not self._head_p50_checked
            and self.registration.get(
                "enable_head_p50_self_calibration", False
            )
            is True
        ):
            refined_camera, p50_evidence = refine_head_camera_p50(
                frame.color,
                intrinsics,
                self.world_camera,
                table_z + P50_TABLE_TOP_Z_OFFSET_M,
                depth_m=depth,
            )
            self.head_p50_evidence = p50_evidence
            self._head_p50_checked = True
            if p50_evidence.get("applied") is True:
                self.world_camera = refined_camera
        if self.registration.get("allow_shared_tray_domain") is True:
            results = bundle_perception.localize_trays(
                image=frame.color,
                depth_m=depth,
                intrinsics=intrinsics,
                world_camera=self.world_camera,
                table_z=table_z,
                cad=self._tray_cad,
                center_bounds={
                    name: np.asarray(
                        self.registration["center_bounds_world_m"][name],
                        dtype=float,
                    )
                    for name in TRAYS
                },
                arm_anchors=self._arm_anchors or None,
                previous_fixtures=self._previous_tray_poses or None,
            )
        else:
            results = {
                name: bundle_perception.localize_tray(
                    image=frame.color,
                    depth_m=depth,
                    intrinsics=intrinsics,
                    world_camera=self.world_camera,
                    table_z=table_z,
                    cad=self._tray_cad,
                    center_bounds=np.asarray(
                        self.registration["center_bounds_world_m"][name]
                    ),
                    refine_source=name == "source",
                )
                for name in TRAYS
            }
        detector_center = self.reference_fixtures["detector"][:3, 3]
        results["detector"] = bundle_perception.localize_detector(
            image=frame.color,
            depth_m=depth,
            intrinsics=intrinsics,
            world_camera=self.world_camera,
            table_z=table_z,
            cad=self._detector_cad,
            center_bounds=np.vstack(
                (
                    detector_center - [0.12, 0.12, 0.01],
                    detector_center + [0.12, 0.12, 0.01],
                )
            ),
            seed_pose=self.reference_fixtures["detector"],
        )
        self.registration_evidence = {}
        registered = {}
        for name in live_scene.FIXTURES:
            registered[name] = self._accept_result(name, results[name])
            self.registration_evidence[name] = {
                **results[name],
                "T_world_fixture": registered[name].tolist(),
                "fixture_pose_source": "bundle_cad_template_rgbd",
            }
        self._registered = registered
        self._validate_layout(registered)
        self._previous_tray_poses = {
            name: registered[name].copy() for name in TRAYS
        }
        self._project_regions(depth.shape, intrinsics, distortion, registered)

    def _fixtures(
        self,
        image: np.ndarray,
        intrinsics: np.ndarray,
        distortion: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Return only poses fitted to the current RGB-D capture."""
        del image, intrinsics, distortion
        if set(self._registered) != set(live_scene.FIXTURES):
            raise ValueError("Current fixture registration is incomplete")
        return {name: pose.copy() for name, pose in self._registered.items()}

    def _validate_fixture_reference(self, name: str, pose: np.ndarray) -> None:
        """Require occupancy geometry to use the current bundle pose."""
        if name not in self._registered:
            raise ValueError(f"{name}: bundle fixture pose is unavailable")
        distance, angle = live_scene.errors(pose, self._registered[name])
        if distance > 1e-9 or angle > 1e-9:
            raise ValueError(f"{name}: occupancy uses a stale fixture pose")

    def _bundle_slot(self, roi: list[int]) -> tuple[str, Any] | None:
        """Return the bundle slot associated with one projected CAD volume."""
        target = list(roi)
        for fixture in TRAYS:
            spec = self.settings["fixtures"][fixture]
            holes = {
                (int(hole["row"]), int(hole["col"])): hole
                for hole in self.registration_evidence[fixture]["holes"]
            }
            for entry in spec["slots"]:
                if entry["roi_xyxy"] == target:
                    return fixture, holes[tuple(entry["slot"])]
        detector = self.settings["fixtures"]["detector"]
        if detector["roi_xyxy"] == target:
            entry = self.registration_evidence["detector"]
            hole = entry.get("hole") if isinstance(entry, dict) else None
            return "detector", hole if isinstance(hole, dict) else entry
        return None

    def _authorize_bundle_occupancy(
        self,
        roi: list[int],
        error: ValueError,
        depth: np.ndarray,
        foreground: np.ndarray,
    ) -> tuple[bool, np.ndarray] | None:
        """Accept a bundle-confirmed slot when the old CAD depth gate rejects.

        The bundle classifier checks the current RGB-D image inside the CAD
        slot volume and reports whether an object protrudes from the mouth.
        The projected-volume check remains authoritative for empty and
        occluded slots. A confirmed occupied slot may have too few front-face
        depth pixels because of oblique viewing, so its partial depth evidence
        is retained instead of being mistaken for an empty slot.
        """
        matched = self._bundle_slot(roi)
        if matched is None:
            return None
        _, slot = matched
        if (
            slot.get("occupied") is not True
            or slot.get("occluded") is not False
        ):
            return None
        evidence = self.occupancy_evidence[tuple(roi)]
        selected = int(evidence["selected_pixels"])
        foreground_count = int(evidence["foreground_pixels"])
        minimum = int(self.settings["occupied_minimum_pixels"])
        score = float(slot["occupancy_score"])
        if selected < minimum:
            return None
        if (
            foreground_count < minimum
            and score < BUNDLE_OCCUPANCY_MINIMUM_SCORE
        ):
            return None
        evidence.update(
            occupied=True,
            method="bundle_cad_slot_with_cad_volume_depth",
            bundle_occupancy_authorized=True,
            depth_gate_rejection=str(error),
            bundle_occupancy_score=score,
            bundle_protrusion_ratio=float(slot["protrusion_ratio"]),
            bundle_rgb_body_evidence=float(
                slot.get("rgb_body_evidence", 0.0)
            ),
        )
        evidence["depth_front_occlusion_authorized_by_bundle_cad"] = (
            "occluded" in str(error).lower()
        )
        evidence["partial_depth_authorized_by_bundle_cad"] = (
            foreground_count < minimum
        )
        mask = np.zeros(depth.shape, dtype=bool)
        x0, y0, x1, y1 = roi
        mask[y0:y1, x0:x1] = foreground
        return True, mask

    def allow_registered_pose_fallback(self, roi: list[int]) -> bool:
        """Allow a slot pose only after bundle CAD occupancy approval."""
        evidence = self.occupancy_evidence.get(tuple(roi), {})
        matched = self._bundle_slot(roi)
        if matched is None:
            return False
        _, slot = matched
        return (
            self.config["online_backend"].get(
                "allow_registered_pose_fallback"
            )
            is True
            and evidence.get("occupied") is True
            and slot.get("occupied") is True
            and slot.get("occluded") is False
            and float(slot.get("occupancy_score", 0.0))
            >= BUNDLE_OCCUPANCY_MINIMUM_SCORE
        )

    def _confirm_output_background(
        self,
        roi: list[int],
        selected: np.ndarray,
        valid: np.ndarray,
        exit_depth: np.ndarray,
    ) -> bool:
        """Count distinct background rays across two adjacent head captures."""
        evidence = self.occupancy_evidence[tuple(roi)]
        previous = self._previous_head
        if previous is None or "cad_match_rejected" not in evidence:
            return False
        matched = self._bundle_slot(roi)
        if matched is None or matched[0] != "output":
            return False
        _, hole = matched
        x0, y0, x1, y1 = roi
        prior = previous.depth[y0:y1, x0:x1] * previous.depth_scale_m
        prior_valid = selected & np.isfinite(prior) & (prior > 0)
        behind = prior_valid & (
            prior > exit_depth + self.settings["empty_depth_tolerance_m"]
        )
        coverage = float((valid | behind).sum() / selected.sum())
        minimum = max(
            self.settings["occupied_minimum_pixels"], selected.sum() / 2
        )
        confirmed = bool(
            hole.get("occupied") is False
            and hole.get("occluded") is False
            and hole.get("arm_occlusion_ratio") == 0
            and hole.get("protrusion_ratio") == 0
            and hole.get("rgb_body_evidence") == 0
            and evidence["foreground_pixels"] == 0
            and evidence["occluded_pixels"] == 0
            and valid.sum() >= minimum
            and behind.sum() >= minimum
            and np.array_equal(prior_valid, behind)
            and coverage >= self.settings["minimum_depth_fraction"]
        )
        self.output_depth_evidence.append(
            {
                "slot": [int(hole["row"]), int(hole["col"])],
                "previous_frame_id": previous.frame_id,
                "current_fraction": evidence["valid_depth_fraction"],
                "combined_fraction": coverage,
                "foreground_pixels": evidence["foreground_pixels"],
                "occluded_pixels": evidence["occluded_pixels"],
                "previous_non_background_pixels": int(
                    (prior_valid & ~behind).sum()
                ),
                "bundle_score": hole.get("occupancy_score"),
                "cad_match_rejected": evidence["cad_match_rejected"],
                "confirmed_empty": confirmed,
            }
        )
        if confirmed:
            evidence.update(
                occupied=False,
                method="paired_output_background",
                combined_depth_fraction=coverage,
            )
        return confirmed

    def _occupancy(
        self, depth: np.ndarray, roi: list[int]
    ) -> tuple[bool, np.ndarray]:
        """Use bundle slot evidence to resolve oblique CAD-depth rejection."""
        try:
            occupied, mask = super()._occupancy(depth, roi)
        except ValueError as error:
            pose, bounds = self._volumes[tuple(roi)]
            x0, y0, x1, y1 = roi
            directions = self._world_rays[y0:y1, x0:x1] @ pose[:3, :3]
            origin = (
                self.world_camera[:3, 3] - pose[:3, 3]
            ) @ pose[:3, :3]
            entry, exit_ = scene_calibrated.ray_box_intervals(
                origin, directions, bounds
            )
            selected = np.isfinite(entry) & (entry > 0) & (exit_ >= entry)
            values = depth[y0:y1, x0:x1]
            valid = selected & np.isfinite(values) & (values > 0)
            tolerance = self.settings["empty_depth_tolerance_m"]
            foreground = (
                valid
                & (values >= entry - tolerance)
                & (values <= exit_ + tolerance)
            )
            authorized = self._authorize_bundle_occupancy(
                roi, error, depth, foreground
            )
            if authorized is not None:
                return authorized
            if self._confirm_output_background(roi, selected, valid, exit_):
                return False, np.zeros(depth.shape, dtype=bool)
            raise
        if occupied:
            return occupied, mask
        x0, y0, x1, y1 = roi
        authorized = self._authorize_bundle_occupancy(
            roi,
            ValueError("Projected USB volume has no front depth"),
            depth,
            mask[y0:y1, x0:x1],
        )
        if authorized is not None:
            return authorized
        return occupied, mask

    def refine_wrist(
        self,
        role: str,
        fixture: str,
        frame: camera.Frame,
        world_tcp: np.ndarray,
    ) -> dict[str, Any]:
        """Refine one fixture with the calibrated D405 close-up RGB-D frame."""
        if fixture not in live_scene.FIXTURES:
            raise ValueError(f"Unknown fixture: {fixture}")
        if role not in self._wrist_transforms:
            raise ValueError(f"{role}: calibrated wrist camera is unavailable")
        if fixture not in self._registered:
            raise ValueError(f"{fixture}: head CAD-template seed is missing")
        if (
            frame.depth is None
            or frame.depth_scale_m is None
            or frame.color_intrinsics is None
            or not frame.depth_aligned_to_color
        ):
            raise ValueError("Wrist refinement requires aligned RGB-D")
        frame = wrist_grasp.undistort_rgbd(frame)
        intrinsics, distortion = self._intrinsics(frame)
        depth = frame.depth.astype(float) * frame.depth_scale_m
        if depth.shape != frame.color.shape[:2]:
            raise ValueError("Wrist depth is not aligned to color")
        world_tcp = live_scene.rigid(world_tcp)
        flange_tcp = live_scene.rigid(
            self.config["arms"][role]["T_real_flange_controller_tcp"]
        )
        world_camera = (
            world_tcp
            @ np.linalg.inv(flange_tcp)
            @ self._wrist_transforms[role]
        )
        seed = self._registered[fixture]
        if fixture == "detector":
            result = bundle_perception.localize_detector(
                image=frame.color,
                depth_m=depth,
                intrinsics=intrinsics,
                world_camera=world_camera,
                table_z=float(seed[2, 3]),
                cad=self._detector_cad,
                center_bounds=np.vstack((seed[:3, 3], seed[:3, 3])),
                seed_pose=seed,
            )
            if result.get("opening_refinement_applied") is not True:
                raise ValueError(
                    "Wrist detector aperture refinement is insufficient"
                )
        else:
            result = bundle_perception.localize_tray(
                image=frame.color,
                depth_m=depth,
                intrinsics=intrinsics,
                world_camera=world_camera,
                table_z=float(seed[2, 3]),
                cad=self._tray_cad,
                center_bounds=np.vstack((seed[:3, 3], seed[:3, 3])),
                seed_pose=seed,
                search_seed_xy=fixture == "source",
            )
        score = float(result.get("alignment_score", -math.inf))
        if score < self.registration["wrist_minimum_alignment_score"]:
            raise ValueError("Wrist CAD-template alignment is insufficient")
        pose = live_scene.rigid(result["T_world_fixture"])
        shift = float(np.linalg.norm(pose[:3, 3] - seed[:3, 3]))
        yaw_seed, _ = _xy_yaw(seed, math.pi)
        yaw_pose, _ = _xy_yaw(pose, math.pi)
        period = math.pi if fixture in TRAYS else 2 * math.pi
        yaw_change = abs(_periodic_difference(yaw_pose, yaw_seed, period))
        if (
            shift > self.registration["wrist_maximum_shift_m"]
            or yaw_change
            > self.registration["wrist_maximum_yaw_change_rad"]
        ):
            raise ValueError("Wrist refinement moved beyond its local bound")
        evidence = {
            **result,
            "role": role,
            "fixture": fixture,
            "frame_id": frame.frame_id,
            "captured_at_unix_s": frame.timestamp,
            "T_world_wrist_camera": world_camera.tolist(),
            "seed_T_world_fixture": seed.tolist(),
            "T_world_fixture": pose.tolist(),
            "shift_m": shift,
            "yaw_change_rad": yaw_change,
            "method": "bundle_cad_template_wrist_rgbd",
        }
        if role == "source_arm" and fixture == "source":
            evidence["source_pad"] = wrist_grasp.source_pad_measurement(
                depth,
                frame.color_intrinsics,
                world_camera,
                world_tcp,
                float(seed[2, 3]),
            )
        return evidence
