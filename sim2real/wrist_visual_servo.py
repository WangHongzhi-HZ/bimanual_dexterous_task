"""Same-frame wrist visual servoing for pickup and insertion XY alignment."""

from __future__ import annotations

import dataclasses
from typing import Any

import cv2
import numpy as np

from sim2real import camera
from sim2real import live_scene
from sim2real import wrist_grasp

DEFAULT_USB_HALF_EXTENTS_M = (0.0061, 0.0195, 0.0023)
DEFAULT_MAX_OPENING_SEARCH_M = 0.015
DEFAULT_MAX_OPENING_SHIFT_M = 0.012
DEFAULT_MAX_CORRECTION_M = 0.010
DEFAULT_SURFACE_Z_TOLERANCE_M = 0.015
MAX_PLANE_SLOPE = 0.27
MIN_USB_SCANLINES = 3
MAX_USB_SCANLINE_MAD_M = 0.0025
DEFAULT_PICKUP_MAX_SEARCH_M = 0.016
DEFAULT_PICKUP_MAX_CORRECTION_M = 0.010
PICKUP_JAW_MIN_POINTS = 60
PICKUP_JAW_MAX_X_DIFF_M = 0.003
PICKUP_JAW_MIN_GAP_M = 0.008
PICKUP_JAW_MAX_GAP_M = 0.024
PICKUP_USB_MIN_POINTS = 40
PICKUP_USB_MIN_TRIMMED_POINTS = 35
PICKUP_USB_Y_TRIM_M = 0.0045
PICKUP_USB_MAX_GRAY = 175


@dataclasses.dataclass(frozen=True)
class VisualServoEstimate:
    """Relative USB-to-opening alignment estimate from one wrist frame."""

    delta_xy_world_m: np.ndarray
    usb_world_m: np.ndarray
    opening_world_m: np.ndarray
    usb_scanlines: int
    opening_uv: tuple[float, float]
    opening_bbox_wh: tuple[int, int]
    surface_z_world_m: float
    frame_id: str

    def to_evidence(self) -> dict[str, Any]:
        """Serialize estimate fields for structured run logs."""
        return {
            "frame_id": self.frame_id,
            "delta_xy_world_m": self.delta_xy_world_m.tolist(),
            "usb_world_m": self.usb_world_m.tolist(),
            "opening_world_m": self.opening_world_m.tolist(),
            "usb_scanlines": self.usb_scanlines,
            "opening_uv": [self.opening_uv[0], self.opening_uv[1]],
            "opening_bbox_wh": [
                self.opening_bbox_wh[0],
                self.opening_bbox_wh[1],
            ],
            "surface_z_world_m": self.surface_z_world_m,
        }


@dataclasses.dataclass(frozen=True)
class PickupVisualServoEstimate:
    """Relative open-jaw-to-standing-USB estimate from one wrist frame."""

    delta_xy_world_m: np.ndarray
    delta_xy_tcp_m: np.ndarray
    jaw_center_tcp_xy_m: np.ndarray
    usb_center_tcp_xy_m: np.ndarray
    jaw_gap_m: float
    usb_points: int
    usb_span_tcp_xy_m: tuple[float, float]
    frame_id: str

    def to_evidence(self) -> dict[str, Any]:
        """Serialize pickup estimate fields for structured run logs."""
        return {
            "frame_id": self.frame_id,
            "delta_xy_world_m": self.delta_xy_world_m.tolist(),
            "delta_xy_tcp_m": self.delta_xy_tcp_m.tolist(),
            "jaw_center_tcp_xy_m": self.jaw_center_tcp_xy_m.tolist(),
            "usb_center_tcp_xy_m": self.usb_center_tcp_xy_m.tolist(),
            "jaw_gap_m": self.jaw_gap_m,
            "usb_points": self.usb_points,
            "usb_span_tcp_xy_m": [
                self.usb_span_tcp_xy_m[0],
                self.usb_span_tcp_xy_m[1],
            ],
        }


def _project_world(
    point_world_m: np.ndarray,
    intrinsics: tuple[float, float, float, float],
    world_camera: np.ndarray,
) -> tuple[float, float, float]:
    """Project one 3D world point into the undistorted wrist camera."""
    camera_world = np.linalg.inv(world_camera)
    point_cam = camera_world[:3, :3] @ point_world_m + camera_world[:3, 3]
    z_m = float(point_cam[2])
    if not np.isfinite(z_m) or z_m <= 1e-4:
        raise ValueError("Projected point lies behind the wrist camera")
    fx, fy, cx, cy = intrinsics
    u = float(fx * point_cam[0] / z_m + cx)
    v = float(fy * point_cam[1] / z_m + cy)
    return u, v, z_m


def _fit_plane_robust(points_world: np.ndarray) -> np.ndarray:
    """Fit z = a*x + b*y + c via Huber iteratively reweighted least squares."""
    design = np.column_stack(
        [points_world[:, 0], points_world[:, 1], np.ones(len(points_world))]
    )
    heights = points_world[:, 2]
    weights = np.ones(len(points_world), dtype=float)
    coef = np.zeros(3, dtype=float)
    for _ in range(6):
        weighted_x = design * weights[:, None]
        coef, *_ = np.linalg.lstsq(weighted_x, heights * weights, rcond=None)
        residuals = np.abs(heights - design @ coef)
        scale = max(1e-4, 1.4826 * float(np.median(residuals)))
        weights = np.minimum(1.0, (1.5 * scale) / np.maximum(residuals, 1e-9))
    if not np.isfinite(coef).all():
        raise ValueError("Fitted fixture surface plane is non-finite")
    if float(np.hypot(coef[0], coef[1])) > MAX_PLANE_SLOPE:
        raise ValueError("Fitted fixture surface plane tilt exceeds limit")
    return coef


def _ray_plane_world(
    u: float,
    v: float,
    intrinsics: tuple[float, float, float, float],
    world_camera: np.ndarray,
    plane_coef: np.ndarray,
) -> np.ndarray:
    """Intersect a camera ray with a world-frame plane z = ax + by + c."""
    fx, fy, cx, cy = intrinsics
    ray_cam = np.array([(u - cx) / fx, (v - cy) / fy, 1.0], dtype=float)
    ray_world = world_camera[:3, :3] @ ray_cam
    origin_world = world_camera[:3, 3]
    a, b, c = plane_coef
    denom = float(ray_world[2] - a * ray_world[0] - b * ray_world[1])
    if abs(denom) < 1e-6:
        raise ValueError("Camera ray is parallel to the fixture surface plane")
    scale = float(
        (a * origin_world[0] + b * origin_world[1] + c - origin_world[2])
        / denom
    )
    if not np.isfinite(scale) or scale <= 0.05 or scale >= 0.60:
        raise ValueError("Ray-plane intersection lies outside valid depth")
    return origin_world + scale * ray_world


def _detect_held_usb_center_world(
    gray: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: tuple[float, float, float, float],
    world_camera: np.ndarray,
    world_tcp: np.ndarray,
    tcp_usb: np.ndarray,
    usb_half_extents_m: tuple[float, float, float],
) -> tuple[np.ndarray, int]:
    """Locate the held USB centerline in world coordinates from RGB-D."""
    half_width_m, half_length_m, half_thickness_m = usb_half_extents_m
    fx, fy, cx, cy = intrinsics
    usb_z_tcp = float(tcp_usb[2, 3])
    z_lo = max(0.006, usb_z_tcp - 0.004)
    z_hi = usb_z_tcp + half_length_m - 0.0025
    if z_hi <= z_lo + 0.002:
        raise ValueError("Held USB vertical sampling band is invalid")

    x_front = float(tcp_usb[0, 3]) - half_width_m
    y_nominal = float(tcp_usb[1, 3])
    p_lo_world = (world_tcp @ np.array([x_front, y_nominal, z_lo, 1.0]))[:3]
    p_hi_world = (world_tcp @ np.array([x_front, y_nominal, z_hi, 1.0]))[:3]
    u_lo, v_lo, zc_lo = _project_world(p_lo_world, intrinsics, world_camera)
    u_hi, v_hi, zc_hi = _project_world(p_hi_world, intrinsics, world_camera)

    v_top = int(round(min(v_lo, v_hi)))
    v_bot = int(round(max(v_lo, v_hi)))
    u_pred = int(round(0.5 * (u_lo + u_hi)))
    zc_pred = 0.5 * (zc_lo + zc_hi)
    expected_width_px = fx * (2.0 * half_thickness_m) / zc_pred

    height, width = gray.shape
    u0 = max(0, u_pred - 28)
    u1 = min(width, u_pred + 29)
    if u1 - u0 < 12:
        raise ValueError("Predicted held USB lies outside image bounds")
    pred_local = u_pred - u0
    cols = np.arange(u1 - u0)

    centers_world: list[np.ndarray] = []
    for v in range(max(2, v_top), min(height - 2, v_bot + 1)):
        row_depth = depth_m[v, u0:u1]
        row_gray = gray[v, u0:u1].astype(float)
        foreground = (row_depth > zc_pred - 0.025) & (
            row_depth < zc_pred + 0.025
        )
        candidate = (
            foreground
            & (row_gray >= 55.0)
            & (row_gray <= 155.0)
            & (np.abs(cols - pred_local) <= 18)
        )
        indices = np.where(candidate)[0]
        if indices.size < 6:
            continue
        splits = np.where(np.diff(indices) > 2)[0] + 1
        runs = np.split(indices, splits)
        best_run = max(runs, key=len)
        if len(best_run) < 6:
            continue

        quarter = max(1, len(best_run) // 4)
        core_slice = (
            best_run[quarter:-quarter]
            if len(best_run) > 2 * quarter
            else best_run
        )
        core_gray = float(np.median(row_gray[core_slice]))
        center_idx = int(round(0.5 * (best_run[0] + best_run[-1])))
        left = center_idx
        while (
            left > 0
            and abs(row_gray[left - 1] - core_gray) < 22.0
            and (foreground[left - 1] or foreground[left])
        ):
            left -= 1
        right = center_idx
        while (
            right < len(row_gray) - 1
            and abs(row_gray[right + 1] - core_gray) < 22.0
            and (foreground[right + 1] or foreground[right])
        ):
            right += 1

        span_px = right - left + 1
        if not (
            expected_width_px * 0.60 <= span_px <= expected_width_px * 1.45
        ):
            continue
        inner_depth = row_depth[left + 2 : right - 1]
        inner_depth = inner_depth[
            (inner_depth > zc_pred - 0.025) & (inner_depth < zc_pred + 0.025)
        ]
        if inner_depth.size < 3:
            continue

        u_mid = u0 + 0.5 * (left + right)
        z_meas = float(np.median(inner_depth))
        point_cam = np.array(
            [
                (u_mid - cx) * z_meas / fx,
                (v - cy) * z_meas / fy,
                z_meas,
            ],
            dtype=float,
        )
        point_front_world = (
            world_camera[:3, :3] @ point_cam + world_camera[:3, 3]
        )
        point_center_world = (
            point_front_world + world_tcp[:3, 0] * half_width_m
        )
        centers_world.append(point_center_world)

    if len(centers_world) < MIN_USB_SCANLINES:
        raise ValueError("Held USB front face has too few valid scanlines")
    points = np.asarray(centers_world, dtype=float)
    median_point = np.median(points, axis=0)
    mad_xy = float(
        np.median(np.linalg.norm(points[:, :2] - median_point[:2], axis=1))
    )
    if not np.isfinite(mad_xy) or mad_xy > MAX_USB_SCANLINE_MAD_M:
        raise ValueError("Held USB scanline dispersion is too large")
    return median_point, len(centers_world)


def _held_usb_exclusion_mask(
    shape: tuple[int, int],
    intrinsics: tuple[float, float, float, float],
    world_camera: np.ndarray,
    world_tcp: np.ndarray,
    tcp_usb: np.ndarray,
    usb_half_extents_m: tuple[float, float, float],
) -> np.ndarray:
    """Build a dilated pixel mask covering the held USB silhouette."""
    height, width = shape
    mask = np.zeros((height, width), dtype=bool)
    half_w, half_l, half_t = usb_half_extents_m
    pad_w = half_w + 0.0025
    pad_l = half_l + 0.0015
    pad_t = half_t + 0.0025
    world_usb = world_tcp @ tcp_usb
    corners_uv: list[list[float]] = []
    for sx in (-pad_w, pad_w):
        for sy in (-pad_l, pad_l):
            for sz in (-pad_t, pad_t):
                pt_world = (world_usb @ np.array([sx, sy, sz, 1.0]))[:3]
                try:
                    u, v, _ = _project_world(
                        pt_world, intrinsics, world_camera
                    )
                except ValueError:
                    continue
                corners_uv.append([u, v])
    if len(corners_uv) < 4:
        return mask
    pts = np.round(np.asarray(corners_uv, dtype=np.float32)).astype(np.int32)
    hull = cv2.convexHull(pts)
    poly = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(poly, hull, 255)
    dilated = cv2.dilate(poly, np.ones((5, 5), dtype=np.uint8))
    return dilated > 0


def _find_detector_opening_uv(
    patch_gray: np.ndarray,
    patch_depth: np.ndarray,
    x0: int,
    y0: int,
    u_pred: float,
    v_pred: float,
    z_pred: float,
    exp_w: float,
    exp_h: float,
    exclude_patch: np.ndarray | None = None,
) -> tuple[float, float, int, int]:
    """Locate the dark detector receptacle bounded by its metallic bezel."""
    dark = (patch_gray < 50.0).astype(np.uint8)
    dark[(patch_depth > 0.0) & (patch_depth < z_pred - 0.015)] = 0
    if exclude_patch is not None:
        dark[exclude_patch] = 0
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(dark)
    best: tuple[float, float, int, int] | None = None
    best_dist = float("inf")
    for label in range(1, num_labels):
        w = int(stats[label, cv2.CC_STAT_WIDTH])
        h = int(stats[label, cv2.CC_STAT_HEIGHT])
        if not (
            exp_w * 0.45 <= w <= exp_w * 2.3
            and exp_h * 0.45 <= h <= exp_h * 2.5
        ):
            continue
        bx0 = int(stats[label, cv2.CC_STAT_LEFT])
        by0 = int(stats[label, cv2.CC_STAT_TOP])
        bx1 = bx0 + w
        by1 = by0 + h
        if exclude_patch is not None:
            ex0 = max(0, bx0 - 2)
            ex1 = min(patch_gray.shape[1], bx1 + 2)
            ey0 = max(0, by0 - 2)
            ey1 = min(patch_gray.shape[0], by1 + 2)
            if np.any(exclude_patch[ey0:ey1, ex0:ex1]):
                continue
        rim_left = patch_gray[by0:by1, max(0, bx0 - 4) : bx0]
        rim_right = patch_gray[
            by0:by1, bx1 : min(patch_gray.shape[1], bx1 + 4)
        ]
        if rim_left.size == 0 or rim_right.size == 0:
            continue
        if (
            float(np.percentile(rim_left, 75)) < 65.0
            or float(np.percentile(rim_right, 75)) < 65.0
        ):
            continue
        cx_k = float(centroids[label][0]) + x0
        cy_k = float(centroids[label][1]) + y0
        dist = float(np.hypot(cx_k - u_pred, cy_k - v_pred))
        if dist < best_dist:
            best_dist = dist
            best = (cx_k, cy_k, w, h)
    if best is None:
        raise ValueError("Detector USB receptacle not detected in wrist ROI")
    return best


def _find_output_opening_uv(
    patch_gray: np.ndarray,
    patch_depth: np.ndarray,
    x0: int,
    y0: int,
    u_pred: float,
    v_pred: float,
    z_pred: float,
    exp_w: float,
    exp_h: float,
    exclude_patch: np.ndarray | None = None,
) -> tuple[float, float, int, int]:
    """Locate an empty dark slot on the bright white output tray."""
    row_bg = np.percentile(patch_gray, 85, axis=1, keepdims=True)
    if float(np.median(row_bg)) < 115.0:
        raise ValueError("Output tray surface is too dark in wrist ROI")
    diff = row_bg - patch_gray
    dark = (diff > 18.0).astype(np.uint8)
    dark[(patch_depth > 0.0) & (patch_depth < z_pred - 0.012)] = 0
    if exclude_patch is not None:
        dark[exclude_patch] = 0
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dark)
    best: tuple[float, float, int, int] | None = None
    best_dist = float("inf")
    for label in range(1, num_labels):
        w = int(stats[label, cv2.CC_STAT_WIDTH])
        h = int(stats[label, cv2.CC_STAT_HEIGHT])
        if not (
            exp_w * 0.45 <= w <= exp_w * 2.3
            and exp_h * 0.45 <= h <= exp_h * 2.5
        ):
            continue
        bx0 = int(stats[label, cv2.CC_STAT_LEFT])
        by0 = int(stats[label, cv2.CC_STAT_TOP])
        bx1 = bx0 + w
        by1 = by0 + h
        if exclude_patch is not None:
            ex0 = max(0, bx0 - 2)
            ex1 = min(patch_gray.shape[1], bx1 + 2)
            ey0 = max(0, by0 - 2)
            ey1 = min(patch_gray.shape[0], by1 + 2)
            if np.any(exclude_patch[ey0:ey1, ex0:ex1]):
                continue
        rim_left = diff[by0:by1, max(0, bx0 - 4) : bx0]
        rim_right = diff[by0:by1, bx1 : min(patch_gray.shape[1], bx1 + 4)]
        rim_left_gray = patch_gray[by0:by1, max(0, bx0 - 4) : bx0]
        rim_right_gray = patch_gray[
            by0:by1, bx1 : min(patch_gray.shape[1], bx1 + 4)
        ]
        if rim_left.size == 0 or rim_right.size == 0:
            continue
        mask = labels == label
        slot_gray = float(np.median(patch_gray[mask]))
        left_gray = float(np.median(rim_left_gray))
        right_gray = float(np.median(rim_right_gray))
        if (
            left_gray < 115.0
            or right_gray < 115.0
            or left_gray - slot_gray < 12.0
            or right_gray - slot_gray < 12.0
            or float(np.median(rim_left)) > 18.0
            or float(np.median(rim_right)) > 18.0
        ):
            continue
        slot_depth = patch_depth[mask]
        valid_slot = slot_depth[slot_depth > 0.0]
        if (
            valid_slot.size >= 10
            and float(np.mean(valid_slot < z_pred - 0.008)) > 0.15
        ):
            continue
        ys_k, xs_k = np.nonzero(mask)
        weights = np.maximum(diff[mask] - 14.0, 1.0) ** 2
        total_w = float(np.sum(weights))
        if total_w <= 0.0:
            continue
        cx_k = float(np.sum(xs_k * weights) / total_w) + x0
        cy_k = float(np.sum(ys_k * weights) / total_w) + y0
        dist = float(np.hypot(cx_k - u_pred, cy_k - v_pred))
        if dist < best_dist:
            best_dist = dist
            best = (cx_k, cy_k, w, h)
    if best is None:
        raise ValueError("Empty output slot not detected in wrist ROI")
    return best


def _detect_opening_world(
    gray: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: tuple[float, float, float, float],
    world_camera: np.ndarray,
    predicted_opening_world_m: np.ndarray,
    fixture: str,
    max_search_m: float,
    max_shift_m: float,
    surface_z_tolerance_m: float,
    exclude_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, tuple[float, float], tuple[int, int], float]:
    """Locate the target opening mouth in 3D world coordinates."""
    fx, fy, cx, cy = intrinsics
    height, width = gray.shape
    u_pred, v_pred, z_pred = _project_world(
        predicted_opening_world_m, intrinsics, world_camera
    )
    if not (0.08 <= z_pred <= 0.45):
        raise ValueError("Predicted opening depth is outside wrist range")
    if not (8.0 <= u_pred <= width - 8.0 and 8.0 <= v_pred <= height - 8.0):
        raise ValueError("Predicted opening leaves the wrist image")

    exp_w = fx * (0.0055 if fixture == "detector" else 0.0050) / z_pred
    exp_h = fy * (0.0095 if fixture == "detector" else 0.0085) / z_pred
    rad_u = max(10, int(round(fx * max_search_m / z_pred)))
    rad_v = max(10, int(round(fy * max_search_m / z_pred)))
    u_pi = int(round(u_pred))
    v_pi = int(round(v_pred))
    x0 = max(2, u_pi - rad_u)
    x1 = min(width - 2, u_pi + rad_u + 1)
    y0 = max(2, v_pi - rad_v)
    y1 = min(height - 2, v_pi + rad_v + 1)
    if x1 - x0 < 12 or y1 - y0 < 12:
        raise ValueError("Opening search ROI is too small")

    patch_gray = gray[y0:y1, x0:x1].astype(float)
    patch_depth = depth_m[y0:y1, x0:x1]
    exclude_patch = (
        exclude_mask[y0:y1, x0:x1] if exclude_mask is not None else None
    )
    if fixture == "detector":
        u_open, v_open, bw, bh = _find_detector_opening_uv(
            patch_gray,
            patch_depth,
            x0,
            y0,
            u_pred,
            v_pred,
            z_pred,
            exp_w,
            exp_h,
            exclude_patch=exclude_patch,
        )
    elif fixture == "output":
        u_open, v_open, bw, bh = _find_output_opening_uv(
            patch_gray,
            patch_depth,
            x0,
            y0,
            u_pred,
            v_pred,
            z_pred,
            exp_w,
            exp_h,
            exclude_patch=exclude_patch,
        )
    else:
        raise ValueError(f"Unsupported visual servo fixture: {fixture}")

    r_in_u = int(bw * 0.8 + 4)
    r_in_v = int(bh * 0.8 + 4)
    r_out_u = r_in_u + 14
    r_out_v = r_in_v + 14
    ry0 = max(0, int(round(v_open)) - r_out_v)
    ry1 = min(height, int(round(v_open)) + r_out_v + 1)
    rx0 = max(0, int(round(u_open)) - r_out_u)
    rx1 = min(width, int(round(u_open)) + r_out_u + 1)
    ys, xs = np.indices((ry1 - ry0, rx1 - rx0))
    xs = xs + rx0
    ys = ys + ry0
    ring_depth = depth_m[ry0:ry1, rx0:rx1]
    ring = (
        ((np.abs(xs - u_open) > r_in_u) | (np.abs(ys - v_open) > r_in_v))
        & (ring_depth > z_pred - 0.035)
        & (ring_depth < z_pred + 0.035)
    )
    if exclude_mask is not None:
        ring &= ~exclude_mask[ry0:ry1, rx0:rx1]
    if fixture == "output":
        ring &= gray[ry0:ry1, rx0:rx1] > 130
    if int(np.count_nonzero(ring)) < 35:
        raise ValueError("Outer ring around opening has too few depth pixels")

    us_r = xs[ring].astype(float)
    vs_r = ys[ring].astype(float)
    ds_r = ring_depth[ring]
    points_cam = np.column_stack(
        [
            (us_r - cx) * ds_r / fx,
            (vs_r - cy) * ds_r / fy,
            ds_r,
        ]
    )
    points_world = points_cam @ world_camera[:3, :3].T + world_camera[:3, 3]
    z_med = float(np.median(points_world[:, 2]))
    if (
        not np.isfinite(z_med)
        or abs(z_med - float(predicted_opening_world_m[2]))
        > surface_z_tolerance_m
    ):
        raise ValueError("Fitted fixture surface Z disagrees with scene model")
    inliers = points_world[np.abs(points_world[:, 2] - z_med) < 0.008]
    if len(inliers) < 30:
        raise ValueError("Fixture surface plane fit has too few inliers")

    plane = _fit_plane_robust(inliers)
    opening_world = _ray_plane_world(
        u_open, v_open, intrinsics, world_camera, plane
    )
    shift_m = float(
        np.linalg.norm(opening_world[:2] - predicted_opening_world_m[:2])
    )
    if not np.isfinite(shift_m) or shift_m > max_shift_m:
        raise ValueError(
            f"Detected opening shift {shift_m:.4f} m exceeds "
            f"{max_shift_m:.4f} m"
        )
    return opening_world, (u_open, v_open), (bw, bh), z_med


def estimate_insertion_xy_error(
    frame: camera.Frame,
    T_world_tcp: np.ndarray,
    T_world_camera: np.ndarray,
    T_tcp_usb: np.ndarray,
    predicted_opening_world_m: np.ndarray,
    fixture: str,
    *,
    usb_half_extents_m: tuple[float, float, float] = (
        DEFAULT_USB_HALF_EXTENTS_M
    ),
    max_opening_search_m: float = DEFAULT_MAX_OPENING_SEARCH_M,
    max_opening_shift_m: float = DEFAULT_MAX_OPENING_SHIFT_M,
    max_correction_m: float = DEFAULT_MAX_CORRECTION_M,
    surface_z_tolerance_m: float = DEFAULT_SURFACE_Z_TOLERANCE_M,
    exclude_held_usb: bool = False,
) -> VisualServoEstimate:
    """Estimate world-XY TCP offset aligning the held USB to an opening.

    Both the held USB centerline and the target opening mouth are measured in
    the same undistorted wrist RGB-D frame, so common hand-eye translation
    errors cancel out before the force-position insertion search starts.

    Args:
        frame: Aligned RGB-D frame from the active arm's wrist camera.
        T_world_tcp: Current 4x4 world-to-TCP transform during capture.
        T_world_camera: Current 4x4 world-to-wrist-RGB-camera transform.
        T_tcp_usb: 4x4 TCP-to-USB transform of the held USB.
        predicted_opening_world_m: Expected 3D opening mouth center in world.
        fixture: Target fixture name, either ``"detector"`` or ``"output"``.
        usb_half_extents_m: USB half extents (width, length, thickness) in m.
        max_opening_search_m: Half-width of the opening search window in m.
        max_opening_shift_m: Maximum allowed opening offset from prediction.
        max_correction_m: Maximum allowed XY TCP compensation magnitude.
        surface_z_tolerance_m: Allowed surface-Z discrepancy from prediction.
        exclude_held_usb: Mask the projected held USB out of opening detection
            so close-range insertion search never mistakes the USB for a hole.

    Returns:
        A VisualServoEstimate containing ``delta_xy_world_m`` to add to the
        capture TCP XY so the held USB aligns directly above the opening.

    Raises:
        ValueError: If RGB-D data is missing, either feature cannot be detected
            reliably, or the estimated correction exceeds safety bounds.
    """
    if (
        frame.depth is None
        or frame.depth_scale_m is None
        or frame.color_intrinsics is None
        or not frame.depth_aligned_to_color
    ):
        raise ValueError("Wrist visual servo requires aligned RGB-D")
    undistorted = wrist_grasp.undistort_rgbd(frame)
    depth_m = undistorted.depth.astype(float) * float(
        undistorted.depth_scale_m
    )
    if depth_m.shape != undistorted.color.shape[:2]:
        raise ValueError("Wrist depth is not aligned to color")
    gray = (
        cv2.cvtColor(undistorted.color, cv2.COLOR_BGR2GRAY)
        if undistorted.color.ndim == 3
        else undistorted.color
    )
    world_tcp = live_scene.rigid(T_world_tcp)
    world_camera = live_scene.rigid(T_world_camera)
    tcp_usb = live_scene.rigid(T_tcp_usb)
    predicted_open = np.asarray(predicted_opening_world_m, dtype=float)
    if predicted_open.shape != (3,) or not np.isfinite(predicted_open).all():
        raise ValueError(
            "Predicted opening position must be a finite 3-vector"
        )

    usb_world, usb_scanlines = _detect_held_usb_center_world(
        gray,
        depth_m,
        undistorted.color_intrinsics,
        world_camera,
        world_tcp,
        tcp_usb,
        usb_half_extents_m,
    )
    exclude_mask = (
        _held_usb_exclusion_mask(
            gray.shape,
            undistorted.color_intrinsics,
            world_camera,
            world_tcp,
            tcp_usb,
            usb_half_extents_m,
        )
        if exclude_held_usb
        else None
    )
    opening_world, opening_uv, opening_wh, surface_z = _detect_opening_world(
        gray,
        depth_m,
        undistorted.color_intrinsics,
        world_camera,
        predicted_open,
        fixture,
        max_opening_search_m,
        max_opening_shift_m,
        surface_z_tolerance_m,
        exclude_mask=exclude_mask,
    )
    delta_xy = opening_world[:2] - usb_world[:2]
    correction_m = float(np.linalg.norm(delta_xy))
    if not np.isfinite(correction_m) or correction_m > max_correction_m:
        raise ValueError(
            f"Visual servo XY correction {correction_m:.4f} m exceeds "
            f"{max_correction_m:.4f} m"
        )
    return VisualServoEstimate(
        delta_xy_world_m=delta_xy,
        usb_world_m=usb_world,
        opening_world_m=opening_world,
        usb_scanlines=usb_scanlines,
        opening_uv=opening_uv,
        opening_bbox_wh=opening_wh,
        surface_z_world_m=surface_z,
        frame_id=str(undistorted.frame_id),
    )


def _detect_open_jaw_center_tcp(
    pts_tcp: np.ndarray,
    grays: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Measure open gripper jaw gap center in TCP XY from dark rubber pads."""
    pad = (
        (np.abs(pts_tcp[:, 2] - 0.005) < 0.008)
        & (pts_tcp[:, 0] > -0.022)
        & (pts_tcp[:, 0] < 0.005)
        & (np.abs(pts_tcp[:, 1]) < 0.025)
        & (grays < 65)
    )
    if int(np.count_nonzero(pad)) < 2 * PICKUP_JAW_MIN_POINTS:
        raise ValueError("Open gripper pads have too few valid depth pixels")
    pad_x = pts_tcp[pad, 0]
    pad_y = pts_tcp[pad, 1]
    hist, edges = np.histogram(pad_y, bins=np.linspace(-0.020, 0.022, 43))
    centers = 0.5 * (edges[:-1] + edges[1:])
    mid_bins = [
        idx for idx, val in enumerate(centers) if -0.005 <= val <= 0.008
    ]
    if not mid_bins:
        raise ValueError("Cannot locate open gripper inter-jaw gap")
    gap_y = float(centers[min(mid_bins, key=lambda idx: int(hist[idx]))])
    left_mask = pad_y < gap_y
    right_mask = pad_y > gap_y
    if (
        int(np.count_nonzero(left_mask)) < PICKUP_JAW_MIN_POINTS
        or int(np.count_nonzero(right_mask)) < PICKUP_JAW_MIN_POINTS
    ):
        raise ValueError("Both open gripper pads must be clearly visible")
    left_x = float(np.median(pad_x[left_mask]))
    right_x = float(np.median(pad_x[right_mask]))
    if abs(left_x - right_x) > PICKUP_JAW_MAX_X_DIFF_M:
        raise ValueError("Open gripper pad front faces disagree in depth")
    left_inner_y = float(np.percentile(pad_y[left_mask], 95))
    right_inner_y = float(np.percentile(pad_y[right_mask], 5))
    gap_m = right_inner_y - left_inner_y
    if not (PICKUP_JAW_MIN_GAP_M <= gap_m <= PICKUP_JAW_MAX_GAP_M):
        raise ValueError(
            f"Measured open jaw gap {gap_m:.4f} m is outside expected range"
        )
    jaw_cx = 0.5 * (left_x + right_x) + wrist_grasp.SOURCE_PAD_HALF_WIDTH_M
    jaw_cy = 0.5 * (left_inner_y + right_inner_y)
    return np.array([jaw_cx, jaw_cy], dtype=float), float(gap_m)


def _detect_standing_usb_center_tcp(
    shape: tuple[int, int],
    rows: np.ndarray,
    cols: np.ndarray,
    pts_tcp: np.ndarray,
    pts_world: np.ndarray,
    grays: np.ndarray,
    search_center_tcp_xy: np.ndarray,
    fixture_surface_z_world_m: float,
    max_usb_search_m: float,
) -> tuple[np.ndarray, int, tuple[float, float]]:
    """Locate the target standing USB in TCP XY above the fixture surface."""
    search_cx = float(search_center_tcp_xy[0])
    search_cy = float(search_center_tcp_xy[1])
    usb_sel = (
        (pts_world[:, 2] >= fixture_surface_z_world_m + 0.011)
        & (pts_world[:, 2] <= fixture_surface_z_world_m + 0.042)
        & (np.abs(pts_tcp[:, 0] - search_cx) < max_usb_search_m)
        & (np.abs(pts_tcp[:, 1] - search_cy) < max_usb_search_m)
        & (grays <= PICKUP_USB_MAX_GRAY)
    )
    if int(np.count_nonzero(usb_sel)) < PICKUP_USB_MIN_POINTS:
        raise ValueError("Standing USB has too few depth pixels in wrist ROI")
    mask_img = np.zeros(shape, dtype=np.uint8)
    mask_img[rows[usb_sel], cols[usb_sel]] = 255
    closed = cv2.morphologyEx(
        mask_img, cv2.MORPH_CLOSE, np.ones((9, 9), dtype=np.uint8)
    )
    num_labels, labels, _, _ = cv2.connectedComponentsWithStats(
        closed, connectivity=8
    )
    best: tuple[float, int, float, float, float, float, int] | None = None
    for label in range(1, num_labels):
        comp = usb_sel & (labels[rows, cols] == label)
        raw_count = int(np.count_nonzero(comp))
        if raw_count < PICKUP_USB_MIN_POINTS:
            continue
        ux = pts_tcp[comp, 0]
        uy = pts_tcp[comp, 1]
        y_med = float(np.median(uy))
        in_y = np.abs(uy - y_med) <= PICKUP_USB_Y_TRIM_M
        trimmed_count = int(np.count_nonzero(in_y))
        if trimmed_count < PICKUP_USB_MIN_TRIMMED_POINTS:
            continue
        ux_trim = ux[in_y]
        uy_trim = uy[in_y]
        x10, x90 = np.percentile(ux_trim, [10, 90])
        y10, y90 = np.percentile(uy_trim, [10, 90])
        span_x = float(x90 - x10)
        span_y = float(y90 - y10)
        if not (0.0035 <= span_x <= 0.0155 and 0.0018 <= span_y <= 0.0075):
            continue
        cx_u = float(0.5 * (x10 + x90))
        cy_u = float(0.5 * (y10 + y90))
        dist = float(np.hypot(cx_u - search_cx, cy_u - search_cy))
        candidate = (
            dist,
            -trimmed_count,
            cx_u,
            cy_u,
            span_x,
            span_y,
            trimmed_count,
        )
        if best is None or candidate < best:
            best = candidate
    if best is None:
        raise ValueError("Standing USB cluster not detected in wrist ROI")
    _, _, usb_cx, usb_cy, span_x, span_y, trimmed_count = best
    return (
        np.array([usb_cx, usb_cy], dtype=float),
        trimmed_count,
        (span_x, span_y),
    )


def estimate_pickup_xy_error(
    frame: camera.Frame,
    T_world_tcp: np.ndarray,
    T_world_camera: np.ndarray,
    predicted_usb_world_m: np.ndarray,
    fixture_surface_z_world_m: float,
    *,
    max_usb_search_m: float = DEFAULT_PICKUP_MAX_SEARCH_M,
    max_correction_m: float = DEFAULT_PICKUP_MAX_CORRECTION_M,
) -> PickupVisualServoEstimate:
    """Estimate world-XY TCP offset centering open jaws on a standing USB.

    Both the open gripper rubber pads and the target standing USB are measured
    in the same undistorted wrist RGB-D frame, canceling common hand-eye
    translation bias on both source tray and detector pickups.

    Args:
        frame: Aligned RGB-D frame from the active arm's wrist camera.
        T_world_tcp: Current 4x4 world-to-TCP transform during capture.
        T_world_camera: Current 4x4 world-to-wrist-RGB-camera transform.
        predicted_usb_world_m: Expected 3D standing USB center in world frame.
        fixture_surface_z_world_m: Expected fixture top surface world Z in m.
        max_usb_search_m: Half-width of the single-USB TCP XY search window.
        max_correction_m: Maximum allowed XY TCP compensation magnitude.

    Returns:
        A PickupVisualServoEstimate whose ``delta_xy_world_m`` aligns the open
        gripper jaws directly above the standing USB.

    Raises:
        ValueError: If RGB-D data is missing, either the open jaws or standing
            USB cannot be measured reliably, or the correction exceeds bounds.
    """
    if (
        frame.depth is None
        or frame.depth_scale_m is None
        or frame.color_intrinsics is None
        or not frame.depth_aligned_to_color
    ):
        raise ValueError("Pickup visual servo requires aligned RGB-D")
    undistorted = wrist_grasp.undistort_rgbd(frame)
    depth_m = undistorted.depth.astype(float) * float(
        undistorted.depth_scale_m
    )
    if depth_m.shape != undistorted.color.shape[:2]:
        raise ValueError("Wrist depth is not aligned to color")
    gray = (
        cv2.cvtColor(undistorted.color, cv2.COLOR_BGR2GRAY)
        if undistorted.color.ndim == 3
        else undistorted.color
    )
    world_tcp = live_scene.rigid(T_world_tcp)
    world_camera = live_scene.rigid(T_world_camera)
    tcp_camera = np.linalg.inv(world_tcp) @ world_camera
    if world_tcp[2, 2] > -0.95 or tcp_camera[0, 3] > -0.05:
        raise ValueError("Wrist geometry is unsupported for pickup servo")
    pred_world = np.asarray(predicted_usb_world_m, dtype=float)
    if pred_world.shape != (3,) or not np.isfinite(pred_world).all():
        raise ValueError("Predicted USB position must be a finite 3-vector")
    surface_z = float(fixture_surface_z_world_m)
    if not np.isfinite(surface_z):
        raise ValueError("Fixture surface Z must be finite")

    fx, fy, cx, cy = undistorted.color_intrinsics
    valid = (depth_m > 0.07) & (depth_m < 0.45)
    rows, cols = np.nonzero(valid)
    if rows.size < 2 * PICKUP_JAW_MIN_POINTS + PICKUP_USB_MIN_POINTS:
        raise ValueError("Wrist depth frame has too few valid pixels")
    ds = depth_m[rows, cols]
    pts_cam = np.column_stack(
        ((cols - cx) * ds / fx, (rows - cy) * ds / fy, ds)
    )
    pts_tcp = pts_cam @ tcp_camera[:3, :3].T + tcp_camera[:3, 3]
    pts_world = pts_cam @ world_camera[:3, :3].T + world_camera[:3, 3]
    grays = gray[rows, cols]

    jaw_center_tcp_xy, jaw_gap_m = _detect_open_jaw_center_tcp(pts_tcp, grays)
    pred_tcp = (np.linalg.inv(world_tcp) @ np.append(pred_world, 1.0))[:3]
    search_center = pred_tcp[:2] + jaw_center_tcp_xy
    usb_center_tcp_xy, usb_points, usb_span = _detect_standing_usb_center_tcp(
        gray.shape,
        rows,
        cols,
        pts_tcp,
        pts_world,
        grays,
        search_center,
        surface_z,
        max_usb_search_m,
    )
    delta_tcp_xy = usb_center_tcp_xy - jaw_center_tcp_xy
    delta_world_xy = (
        world_tcp[:3, :3]
        @ np.array([delta_tcp_xy[0], delta_tcp_xy[1], 0.0], dtype=float)
    )[:2]
    correction_m = float(np.linalg.norm(delta_world_xy))
    if not np.isfinite(correction_m) or correction_m > max_correction_m:
        raise ValueError(
            f"Pickup visual servo XY correction {correction_m:.4f} m exceeds "
            f"{max_correction_m:.4f} m"
        )
    return PickupVisualServoEstimate(
        delta_xy_world_m=delta_world_xy,
        delta_xy_tcp_m=delta_tcp_xy,
        jaw_center_tcp_xy_m=jaw_center_tcp_xy,
        usb_center_tcp_xy_m=usb_center_tcp_xy,
        jaw_gap_m=jaw_gap_m,
        usb_points=usb_points,
        usb_span_tcp_xy_m=usb_span,
        frame_id=str(undistorted.frame_id),
    )
