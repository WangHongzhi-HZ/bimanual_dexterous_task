#!/home/ym-gpu-3/miniforge3/bin/python
"""Register raw captures using images and measured robot states."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import types
from collections.abc import Callable
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import cv2
import mujoco
import numpy as np
from scipy import optimize
from scipy.spatial import transform as spatial_transform

from assets import viewer as assets_viewer
from calibration import head_camera
from common import paths
from kinematics import tcp_frames
from perception import detector_vision
from replay import fit_capture_replay
from replay import replay_dataset_layout

ROOT = paths.REPO_ROOT

OUT = ROOT / "calibration/raw_captures"
PROFILES = ROOT / "configs/raw_capture_profiles.json"
REFERENCE = ROOT / "calibration/head_20261118_143128"
MODEL = ROOT / "replay/20261118_143128/model_calibrated.xml"
SIDES = ("left", "right")


def capture_directory(name: str) -> Path:
    """Resolve a capture directory without changing the raw data index.

    Args:
        name: Name for this operation.

    Returns:
        Resolved path of the prepared artifact.

    Raises:
        FileNotFoundError: The required task or environment condition is
            unavailable.
    """
    for path in (ROOT / name, ROOT / "realData" / name):
        if (path / "meta/session_meta.json").is_file():
            return path
    raise FileNotFoundError(
        f"Original capture {name} not found in workspace or realData/"
    )


def save(path: Path, value: object) -> None:
    """Write a JSON result while preserving the existing output schema.

    Args:
        path: Input or output path for this operation.
        value: Value for this operation.
    """
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def digest(path: Path) -> str:
    """Compute the SHA-256 digest of a source file.

    Args:
        path: Input or output path for this operation.

    Returns:
        Formatted value in the existing external representation.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def image(
    data: Path, camera: str, frame: int, modality: str = "rgb"
) -> np.ndarray:
    """Image.

    Args:
        data: Data for this operation.
        camera: Camera for this operation.
        frame: Frame for this operation.
        modality: Modality for this operation.

    Returns:
        Computed coordinates or samples in the established frame convention.

    Raises:
        ValueError: Input values violate the required conventions.
    """
    suffix = "jpg" if modality == "rgb" else "png"
    path = data / (
        format(camera, "")
        + ("_")
        + format(modality, "")
        + ("/RealSense_")
        + format(camera, "")
        + ("_")
        + format(modality, "")
        + ("_")
        + format(frame, "")
        + (".")
        + format(suffix, "")
    )
    value = cv2.imread(
        str(path),
        cv2.IMREAD_COLOR if modality == "rgb" else cv2.IMREAD_UNCHANGED,
    )
    if value is None:
        raise ValueError(f"Unreadable original image: {path}")
    return value


def intrinsic_matrix(intrinsic: dict[str, Any]) -> np.ndarray:
    """Build the camera intrinsic matrix from calibration metadata.

    Args:
        intrinsic: Camera intrinsic parameters from the capture metadata.

    Returns:
        Computed coordinates or samples in the established frame convention.
    """
    return np.array(
        [
            [intrinsic["fx"], 0, intrinsic["cx"]],
            [0, intrinsic["fy"], intrinsic["cy"]],
            [0, 0, 1.0],
        ]
    )


def stats(values: np.ndarray) -> dict[str, float]:
    """Summarize numerical residuals in the existing report format.

    Args:
        values: Values for this operation.

    Returns:
        Computed result with the existing schema and coordinate conventions.
    """
    values = np.asarray(values)
    if not len(values):
        return {"count": 0}
    return {
        "count": len(values),
        "rmse": float(np.sqrt(np.mean(values**2))),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


def projector(
    pose: np.ndarray, intrinsic: dict[str, Any]
) -> Callable[[np.ndarray], np.ndarray]:
    """Create a pixel projection function for a calibrated camera.

    Args:
        pose: Pose for this operation.
        intrinsic: Camera intrinsic parameters from the capture metadata.

    Returns:
        Computed result with the existing schema and coordinate conventions.
    """
    matrix = intrinsic_matrix(intrinsic)

    def project(points: np.ndarray) -> np.ndarray:
        """Project three dimensional points into image pixel.

        coordinates.

        Args:
            points: Three dimensional points in the source coordinate frame.

        Returns:
            Computed coordinates or samples in the established frame
            convention.
        """
        local = (np.asarray(points) - pose[:3, 3]) @ pose[:3, :3]
        pixel = local @ matrix.T
        return pixel[:, :2] / pixel[:, 2:]

    return project


def fit_camera(
    data: Path, metadata: dict[str, Any], out: Path
) -> tuple[dict[str, Any], Callable[[np.ndarray], np.ndarray]]:
    """Fit the capture camera pose against annotated image features.

    Args:
        data: Data for this operation.
        metadata: Metadata for this operation.
        out: Out for this operation.

    Returns:
        Computed result with the existing schema and coordinate conventions.

    Raises:
        ValueError: Input values violate the required conventions.
    """
    labels = json.loads((REFERENCE / "grid_correspondences.json").read_text())
    world = np.array(labels["object_points_world_m"])
    prior = np.array(labels["image_points_px"])
    features = head_camera.detect_features(image(data, "head", 0))
    lattice = np.rint((world[:, :2] - 0.025) / 0.05).astype(int)
    train = (lattice[:, 0] + 2 * lattice[:, 1]) % 3 != 0
    distance = np.linalg.norm(prior[:, None] - features[None], axis=2)
    nearest = distance.argmin(axis=1)
    # Half the minimum observed hole spacing exceeds 20 px. This is a local
    # registration check, not a global solution to a periodic table's origin.
    initial = train & (distance.min(axis=1) < 20)
    cv2.setRNGSeed(20261208)
    h, mask = cv2.findHomography(
        prior[initial],
        features[nearest[initial]],
        cv2.RANSAC,
        2.0,
        maxIters=10000,
    )
    if h is None or mask.sum() < 20:
        raise ValueError(
            (
                "Grid correspondence prior does not match this "
                "camera installation."
            )
        )
    predicted = cv2.perspectiveTransform(prior[None], h)[0]
    distance = np.linalg.norm(predicted[:, None] - features[None], axis=2)
    nearest = distance.argmin(axis=1)
    # Selection uses training homography only. Holdout points never fit H or
    # PnP.
    valid = distance.min(axis=1) < 3.0
    unique = np.bincount(nearest[valid], minlength=len(features))
    valid &= unique[nearest] == 1
    pixels = features[nearest]
    fitting = valid & train
    intrinsic = metadata["camera_intrinsics"]["RealSense_head"]["color"]
    ok, r, t = cv2.solvePnP(
        world[fitting], pixels[fitting], intrinsic_matrix(intrinsic), None
    )
    if not ok:
        raise ValueError("Camera PnP failed.")
    r, t = cv2.solvePnPRefineLM(
        world[fitting], pixels[fitting], intrinsic_matrix(intrinsic), None, r, t
    )
    rot = cv2.Rodrigues(r)[0]
    pose = fit_capture_replay.transform(rot.T, (-rot.T @ t).ravel())
    projection = projector(pose, intrinsic)
    errors = np.linalg.norm(projection(world) - pixels, axis=1)
    heldout = stats(errors[valid & ~train])
    if heldout["count"] < 15 or heldout["p95"] > 3:
        raise ValueError(f"Head camera rejected by withheld holes: {heldout}")
    old = json.loads((REFERENCE / "camera_calibration.json").read_text())
    delta = np.linalg.inv(np.array(old["T_world_camera_cv"])) @ pose
    result = {
        "T_world_camera_cv": pose.tolist(),
        "intrinsics": metadata["camera_intrinsics"]["RealSense_head"],
        "training_holes_error_px": stats(errors[fitting]),
        "withheld_holes_error_px": heldout,
        "unmatched_or_occluded_holes": int((~valid).sum()),
        "change_from_20261118": {
            "translation_mm": float(np.linalg.norm(delta[:3, 3]) * 1000),
            "rotation_deg": float(
                np.degrees(
                    spatial_transform.Rotation.from_matrix(
                        delta[:3, :3]
                    ).magnitude()
                )
            ),
        },
        "T_rgb_depth_cv_inherited": old["T_rgb_depth_cv_inherited"],
        "T_world_depth_cv": (
            pose @ np.array(old["T_rgb_depth_cv_inherited"])
        ).tolist(),
        "world_origin": (
            "Inherited P50 table lattice labels, locally "
            "matched within 20 pixels; no new independent "
            "survey of table/robot-base origin."
        ),
        "depth_assumptions": (
            "Head scale 0.001 m/unit is checked against table "
            "geometry. RGB/depth rigid transform is inherited; "
            "factory extrinsics and serials absent."
        ),
        "withheld_scope": (
            "Spatially withheld image holes conditional on the "
            "existing lattice identities, not independent "
            "metric ground truth."
        ),
    }
    temporal = []
    # Frozen pose, independent later RGB frames; no re-fitting.
    for frame in (100, 300, 600, 900):
        later = head_camera.detect_features(image(data, "head", frame))
        prediction = projection(world[valid])
        d = np.linalg.norm(prediction[:, None] - later[None], axis=2)
        matched = d.min(axis=1)
        visible = matched < 6
        temporal.append(
            {
                "frame": frame,
                "visible_matches": int(visible.sum()),
                "unmatched_or_occluded": int((~visible).sum()),
                "error_px": stats(matched[visible]),
                "selection": (
                    "Nearest feature within 6 px of frozen prediction; "
                    "unmatched/occluded points counted separately."
                ),
            }
        )
    result["later_frames_without_refitting"] = temporal
    save(out / "camera_calibration.json", result)
    save(
        out / "grid_observations.json",
        {
            "world_m": world[valid].tolist(),
            "pixels": pixels[valid].tolist(),
            "training": train[valid].tolist(),
            "prior": str(REFERENCE / "grid_correspondences.json"),
        },
    )
    overlay = image(data, "head", 0)
    for pixel, prediction, training in zip(
        pixels[valid], projection(world[valid]), train[valid]
    ):
        cv2.circle(
            overlay,
            tuple(np.rint(pixel).astype(int)),
            5,
            (0, 220, 0) if training else (255, 160, 0),
            1,
        )
        cv2.drawMarker(
            overlay,
            tuple(np.rint(prediction).astype(int)),
            (0, 0, 255),
            cv2.MARKER_CROSS,
            5,
            1,
        )
    cv2.imwrite(str(out / "grid_validation.jpg"), overlay)
    return result, projection


def refine_screw(
    data: Path, frame: int, seed: Sequence[float]
) -> tuple[np.ndarray, bool]:
    """Refine one screw center in a recorded image.

    Args:
        data: Data for this operation.
        frame: Frame for this operation.
        seed: Seed for this operation.

    Returns:
        Computed coordinates or samples in the established frame convention.
    """
    im = image(data, "head", frame)
    x, y = np.rint(seed).astype(int)
    crop = cv2.cvtColor(
        im[y - 18 : y + 19, x - 18 : x + 19], cv2.COLOR_BGR2GRAY
    )
    circles = cv2.HoughCircles(
        cv2.GaussianBlur(crop, (5, 5), 1),
        cv2.HOUGH_GRADIENT,
        1,
        5,
        param1=60,
        param2=10,
        minRadius=5,
        maxRadius=13,
    )
    if circles is not None:
        points = circles[0, :, :2] + [x - 18, y - 18]
        d = np.linalg.norm(points - seed, axis=1)
        # Specular screw heads are ellipses in this oblique view. A Hough
        # circle drifting farther than annotation uncertainty is not a refine.
        if d.min() < 2:
            return points[d.argmin()].astype(float), True
    return np.array(seed, dtype=float), False


def fit_trays(
    data: Path,
    profile: dict[str, Any],
    local: np.ndarray,
    project: Callable[[np.ndarray], np.ndarray],
    scene: ET.Element,
    out: Path,
) -> dict[str, Any]:
    """Register tray poses against the selected capture annotations.

    Args:
        data: Data for this operation.
        profile: Capture specific annotations and calibration settings.
        local: Local for this operation.
        project: Project for this operation.
        scene: Scene for this operation.
        out: Out for this operation.

    Returns:
        Computed result with the existing schema and coordinate conventions.

    Raises:
        ValueError: Input values violate the required conventions.
    """
    reports = {}
    overlay = image(data, "head", 0)
    for name, annotation in profile["trays"].items():
        observations = {}
        for i, seed in enumerate(annotation["screws_px"]):
            if seed is not None:
                px, automatic = refine_screw(data, annotation["frame"], seed)
                observations[i] = {
                    "pixel": px.tolist(),
                    "automatic_refinement": automatic,
                    "frame": annotation["frame"],
                }
        for extra in annotation.get("additional_screws", []):
            px, automatic = refine_screw(data, extra["frame"], extra["pixel"])
            observations[extra["index"]] = {
                "pixel": px.tolist(),
                "automatic_refinement": automatic,
                "frame": extra["frame"],
            }
        if len(observations) < 3:
            raise ValueError(f"Need three visible screws for {name}.")
        ids = sorted(observations)
        # Use three; reserve the fourth if present. Selection order frozen in
        # code.
        train = ids[:3]
        target = np.array([observations[i]["pixel"] for i in train])
        geom = next(
            g
            for g in scene.iter("geom")
            if g.get("name") == f"visual_{name}_tray"
        )
        old = replay_dataset_layout.element_pose(geom)

        def pose(p: object) -> np.ndarray:
            """Pose.

            Args:
                p: P for this operation.

            Returns:
                Computed coordinates or samples in the established frame
                convention.
            """
            return fit_capture_replay.transform(
                spatial_transform.Rotation.from_euler("z", p[2]).as_matrix(),
                [p[0], p[1], old[2, 3]],
            )

        def predict(p: np.ndarray, chosen: object) -> np.ndarray:
            """Predict.

            Args:
                p: P for this operation.
                chosen: Chosen for this operation.

            Returns:
                Computed coordinates or samples in the established frame
                convention.
            """
            tray = pose(p)
            points = local[chosen].copy()
            points[:, 2] -= old[2, 3]
            return project(points @ tray[:3, :3].T + tray[:3, 3])

        initial = [old[0, 3], old[1, 3], 0.0]
        fit = optimize.least_squares(
            lambda p: (predict(p, train) - target).ravel(),
            initial,
            bounds=([-0.4, -0.2, -0.3], [0.4, 0.3, 0.3]),
        )
        new = pose(fit.x)
        delta = new @ np.linalg.inv(old)
        for node in scene.iter():
            n = node.get("name", "")
            if (node.tag == "body" and n == name) or (
                node.tag == "geom" and n.startswith("visual_" + name)
            ):
                replay_dataset_layout.write_pose(
                    node, delta @ replay_dataset_layout.element_pose(node)
                )
        errors = np.linalg.norm(
            predict(fit.x, ids)
            - np.array([observations[i]["pixel"] for i in ids]),
            axis=1,
        )
        check = []
        for i in ids[3:]:
            check.append(
                {
                    "index": i,
                    **observations[i],
                    "error_px": float(
                        np.linalg.norm(
                            predict(fit.x, [i])[0] - observations[i]["pixel"]
                        )
                    ),
                }
            )
        if "independent_screw" in annotation:
            extra = annotation["independent_screw"]
            i = extra["index"]
            px, automatic = refine_screw(data, extra["frame"], extra["pixel"])
            check.append(
                {
                    "index": i,
                    "frame": extra["frame"],
                    "pixel": px.tolist(),
                    "automatic_refinement": automatic,
                    "error_px": float(
                        np.linalg.norm(predict(fit.x, [i])[0] - px)
                    ),
                }
            )
        if errors.max() > 4 or any(v["error_px"] > 4 for v in check):
            raise ValueError(
                f"Tray {name} reprojection rejected: {errors}, {check}"
            )
        reports[name] = {
            "T_world_tray": new.tolist(),
            "position_world_m": new[:3, 3].tolist(),
            "yaw_rad": float(fit.x[2]),
            "training_screw_ids": train,
            "observations": observations,
            "all_visible_error_px": stats(errors),
            "heldout_screws": check,
            "height_source": (
                "Fixed CAD screw/table height; planar XY/yaw only."
            ),
            "position_change_from_input_mm": (
                1000 * (new[:3, 3] - old[:3, 3])
            ).tolist(),
        }
        for i, p in zip(ids, predict(fit.x, ids)):
            cv2.drawMarker(
                overlay,
                tuple(np.rint(p).astype(int)),
                (0, 220, 0),
                cv2.MARKER_CROSS,
                12,
                2,
            )
            cv2.putText(
                overlay,
                f"{name}:{i}",
                tuple(np.rint(p + [7, -7]).astype(int)),
                0,
                0.4,
                (0, 220, 0),
                1,
            )
    cv2.imwrite(str(out / "tray_validation.jpg"), overlay)
    save(out / "tray_poses.json", reports)
    return reports


def depth_check(
    data: Path, camera: str, project: Callable[[np.ndarray], np.ndarray]
) -> dict[str, Any]:
    """Native depth points: never index them at RGB landmark.

    coordinates.

    Args:
        data: Data for this operation.
        camera: Camera for this operation.
        project: Project for this operation.

    Returns:
        Computed result with the existing schema and coordinate conventions.
    """
    depth = image(data, "head", 0, "depth").astype(float)
    v, u = np.mgrid[0 : depth.shape[0] : 5, 0 : depth.shape[1] : 5]
    raw = depth[v, u]
    intr = camera["intrinsics"]["depth"]
    native = (
        np.stack(
            [
                (u - intr["cx"]) / intr["fx"],
                (v - intr["cy"]) / intr["fy"],
                np.ones_like(u),
            ],
            axis=-1,
        )
        * raw[..., None]
    )
    pose = np.array(camera["T_world_depth_cv"])
    # Project table-support samples to RGB and use a manually conservative
    # background region above the task objects. No task-object depths fit scale.
    point = native * 0.001 @ pose[:3, :3].T + pose[:3, 3]
    pixel = project(point.reshape(-1, 3)).reshape(*raw.shape, 2)
    mask = (
        (raw > 0)
        & (pixel[..., 0] > 380)
        & (pixel[..., 0] < 1040)
        & (pixel[..., 1] > 65)
        & (pixel[..., 1] < 230)
    )
    chosen = native[mask]
    candidates = {}
    for scale in [0.0001, 0.001, 0.01]:
        xyz = chosen * scale @ pose[:3, :3].T + pose[:3, 3]
        candidates[str(scale)] = stats(np.abs(xyz[:, 2] - 0.0000313171) * 1000)
    return {
        "head_scale_assumed_m_per_unit": 0.001,
        "native_depth_shape": list(depth.shape),
        "scale_candidate_table_height_error_mm": candidates,
        "method": (
            "Unproject native depth with depth K, inherited "
            "depth/RGB transform, select upper tabletop RGB "
            "region; compare height against fixed table."
        ),
        "scope": (
            "Scale plausibility and surface consistency only; "
            "not independent USB depth truth."
        ),
        "wrist_depth": (
            "Not fused: metadata omits their depth scales and "
            "factory extrinsics. Do not apply head scale to "
            "D405 PNGs."
        ),
    }


def measured_data(
    data: Path,
    metadata: dict[str, Any],
    rows: list[dict[str, Any]],
    model: mujoco.MjModel,
) -> dict[str, np.ndarray]:
    """Build replay arrays from measured robot state rows.

    Args:
        data: Data for this operation.
        metadata: Metadata for this operation.
        rows: Rows for this operation.
        model: Compiled MuJoCo scene used for geometry and dynamics.

    Returns:
        Computed result with the existing schema and coordinate conventions.

    Raises:
        ValueError: Input values violate the required conventions.
    """
    stamps = np.array([float(r["img_RealSense_head_time"]) for r in rows])
    times = stamps - stamps[0]
    if not np.all(np.diff(times) >= 0):
        raise ValueError("Head timestamps go backwards.")
    q = np.deg2rad(
        np.array(
            [
                [
                    [float(r[f"{s}_arm_qpos_{j}"]) for j in range(7)]
                    for s in SIDES
                ]
                for r in rows
            ]
        )
    )
    g = np.array([[float(r[f"{s}_arm_gripper"]) for s in SIDES] for r in rows])
    state = mujoco.MjData(model)
    flange = np.empty((len(q), 2, 4, 4))
    recorded = np.empty_like(flange)
    world_tcp = np.empty_like(flange)
    for i, row in enumerate(rows):
        fit_capture_replay.set_robot(model, state, q[i], [0, 0])
        for si, side in enumerate(SIDES):
            base = fit_capture_replay.body_transform(
                model, state, side + "_base"
            )
            flange[i, si] = np.linalg.inv(
                base
            ) @ fit_capture_replay.body_transform(
                model, state, side + "_link_7"
            )
            recorded[i, si] = fit_capture_replay.transform(
                spatial_transform.Rotation.from_quat(
                    [
                        float(row[f"{side}_arm_quat_{k}"])
                        for k in ("x", "y", "z", "w")
                    ]
                ).as_matrix(),
                [float(row[f"{side}_arm_state_{j}"]) for j in range(3)],
            )
            world_tcp[i, si] = base @ recorded[i, si]
    return {
        "time": times,
        "qpos": q,
        "gripper_reading": g,
        "flange": flange,
        "recorded_tcp": recorded,
        "tcp_world": world_tcp,
    }


def align_high_frequency(
    data: Path, rows: list[dict[str, Any]], reference: dict[str, Any]
) -> dict[str, Any]:
    """Interpolate measured joint states to actual head-frame.

    timestamps.

    Args:
        data: Data for this operation.
        rows: Rows for this operation.
        reference: Measured or reconstructed arrays indexed by their schema
            keys.

    Returns:
        Computed result with the existing schema and coordinate conventions.

    Raises:
        ValueError: Input values violate the required conventions.
    """
    head = np.array([float(r["img_RealSense_head_time"]) for r in rows])
    aligned = reference["qpos"].copy()
    report = {}
    for si, side in enumerate(SIDES):
        path = data / f"highfreq_{side}.csv"
        rows_hf = list(csv.DictReader(path.open()))
        stamps = np.array([float(r["timestamp"]) for r in rows_hf])
        q = np.deg2rad(
            np.array(
                [[float(r[f"qpos_{j}"]) for j in range(7)] for r in rows_hf]
            )
        )
        if not np.all(np.diff(stamps) > 0):
            raise ValueError(
                f"Nonmonotonic high-frequency state timestamps: {side}"
            )
        upper = np.clip(np.searchsorted(stamps, head), 1, len(stamps) - 1)
        gap = stamps[upper] - stamps[upper - 1]
        covered = (head >= stamps[0]) & (head <= stamps[-1]) & (gap <= 0.04)
        for j in range(7):
            aligned[covered, si, j] = np.interp(
                head[covered], stamps, np.unwrap(q[:, j])
            )
        seq = np.array([int(r["seq"]) for r in rows_hf])
        report[side] = {
            "samples": len(stamps),
            "interpolated_frames": int(covered.sum()),
            "uncovered_or_large_gap_frames": np.flatnonzero(~covered).tolist(),
            "max_state_gap_ms": float(np.diff(stamps).max() * 1000),
            "sequence_gaps": int(np.maximum(np.diff(seq) - 1, 0).sum()),
            "invalid_state_rows": sum(int(r["err_code"]) != 0 for r in rows_hf),
            "head_bracketing_gap_ms": stats(gap[covered] * 1000),
            "scope": (
                "Linear interpolation of unwrapped measured joints "
                "at head timestamps; no extrapolation. Outside "
                "coverage retain recorded paired state, explicitly "
                "flagged."
            ),
        }
    reference["qpos_head_aligned"] = aligned
    return report


def tcp_report(
    reference: dict[str, Any], inherited: dict[str, Any]
) -> dict[str, Any]:
    """Report the recorded TCP geometry against inherited definitions.

    Args:
        reference: Measured or reconstructed arrays indexed by their schema
            keys.
        inherited: Inherited for this operation.

    Returns:
        Computed result with the existing schema and coordinate conventions.
    """
    report = {}
    n = len(reference["time"])
    train = np.arange(n) < int(n * 0.7)
    for si, side in enumerate(SIDES):
        offset = (
            np.linalg.inv(reference["flange"][:, si])
            @ reference["recorded_tcp"][:, si]
        )
        fit = fit_capture_replay.transform(
            spatial_transform.Rotation.from_matrix(offset[train, :3, :3])
            .mean()
            .as_matrix(),
            np.median(offset[train, :3, 3], axis=0),
        )
        measured = reference["recorded_tcp"][:, si]

        def errors(tcp: np.ndarray) -> dict[str, Any]:
            """Errors.

            Args:
                tcp: Tcp for this operation.

            Returns:
                Computed result with the existing schema and coordinate
                conventions.
            """
            predicted = reference["flange"][:, si] @ tcp
            e = (
                np.linalg.norm(predicted[:, :3, 3] - measured[:, :3, 3], axis=1)
                * 1000
            )
            a = np.degrees(
                spatial_transform.Rotation.from_matrix(
                    np.transpose(predicted[:, :3, :3], (0, 2, 1))
                    @ measured[:, :3, :3]
                ).magnitude()
            )
            return {
                "position_mm": stats(e[~train]),
                "orientation_deg": stats(a[~train]),
            }

        report[side] = {
            "T_flange_recorded_tcp": fit.tolist(),
            "training_frames": [0, int(train.sum()) - 1],
            "temporal_holdout_frames": [int(train.sum()), n - 1],
            "within_capture_holdout": errors(fit),
            "existing_20261118_transform_holdout": errors(
                np.array(inherited[side])
            ),
            "joint_range_deg": np.ptp(
                np.rad2deg(reference["qpos"][:, si]), axis=0
            ).tolist(),
            "tcp_range_mm": (
                1000 * np.ptp(measured[:, :3, 3], axis=0)
            ).tolist(),
            "excitation_note": (
                "Stationary arm: weakly constrained outside this pose."
                if np.ptp(reference["qpos"][:, si], axis=0).max() < 0.01
                else (
                    "Active measured joint trajectory; still limited "
                    "orientation excitation."
                )
            ),
            "scope": (
                "SDK readback versus model FK consistency; neither "
                "is independent optical/measured robot accuracy."
            ),
        }
    return report


def add_grasp_tcp(
    reference: dict[str, Any], tcp: dict[str, Any]
) -> dict[str, Any]:
    """Add physical grasp TCP arrays without changing joint states.

    Args:
        reference: Measured or reconstructed arrays indexed by their schema
            keys.
        tcp: Tcp for this operation.

    Returns:
        TCP conversion manifest with source model provenance.
    """
    frames = tcp_frames.definitions(
        recorded_overrides={s: tcp[s]["T_flange_recorded_tcp"] for s in SIDES}
    )
    conversions = np.array(
        [frames[s]["T_recorded_tcp_grasp_tcp"] for s in SIDES]
    )
    flange_grasp = np.array([frames[s]["T_flange_grasp_tcp"] for s in SIDES])
    reference["recorded_tcp_world"] = reference["tcp_world"].copy()
    reference["grasp_tcp"] = reference["recorded_tcp"] @ conversions
    reference["grasp_tcp_world"] = reference["tcp_world"] @ conversions
    reference["T_recorded_tcp_grasp_tcp"] = conversions
    reference["T_flange_grasp_tcp"] = flange_grasp
    # Derive the base pose from the original paired pose, keeping the SDK
    # orientation convention intact. Compare against measured-joint FK.
    base_world = reference["tcp_world"] @ np.linalg.inv(
        reference["recorded_tcp"]
    )
    fk_grasp = base_world @ reference["flange"] @ flange_grasp
    for si, side in enumerate(SIDES):
        errors = (
            np.linalg.norm(
                reference["grasp_tcp_world"][:, si, :3, 3]
                - fk_grasp[:, si, :3, 3],
                axis=1,
            )
            * 1000
        )
        frames[side]["converted_grasp_vs_measured_joint_fk_mm"] = stats(errors)
    return tcp_frames.conversion_manifest(frames)


def gripper_fit(
    data: Path,
    metadata: dict[str, Any],
    reference: dict[str, Any],
    model: mujoco.MjModel,
) -> dict[str, Any]:
    """Refit each jaw from original wrist RGB at open/loaded-close.

    keyframes.

    Args:
        data: Data for this operation.
        metadata: Metadata for this operation.
        reference: Measured or reconstructed arrays indexed by their schema
            keys.
        model: Compiled MuJoCo scene used for geometry and dynamics.

    Returns:
        Computed result with the existing schema and coordinate conventions.
    """
    from scipy import optimize

    from replay import fit_capture_replay

    result = {}
    jaw = np.empty_like(reference["gripper_reading"])
    state = mujoco.MjData(model)
    for si, side in enumerate(SIDES):
        wrist = "right_wrist" if side == "left" else "left_wrist"
        intrinsic = metadata["camera_intrinsics"]["RealSense_" + wrist]["color"]
        g = reference["gripper_reading"][:, si]
        frames = [("open", 0)]
        closed = np.flatnonzero(g < 40)
        if len(closed):
            frames.append(("loaded_closed", int(closed[len(closed) // 2])))
        fits = {}
        for phase, frame in frames:
            seed = (
                [[287.5, 293.5], [415.5, 294.5], [232.5, 347.5], [477, 350]]
                if side == "left"
                else [
                    [286.5, 301.5],
                    [411.5, 304.5],
                    [233, 354.5],
                    [477.5, 355.5],
                ]
            )
            if phase != "open":
                seed = [
                    [309.5, 292.5],
                    [398.5, 293.5],
                    [250.5, 347.5],
                    [459.5, 350.5],
                ]
            path = data / f"{wrist}_rgb/RealSense_{wrist}_rgb_{frame}.jpg"
            observed, auto = fit_capture_replay.measured_pins(path, seed)

            def predict(u: object) -> np.ndarray:
                """Predict.

                Args:
                    u: U for this operation.

                Returns:
                    Computed coordinates or samples in the established frame
                    convention.
                """
                jaws = np.zeros(2)
                jaws[si] = u
                fit_capture_replay.set_robot(
                    model, state, reference["qpos"][frame], jaws
                )
                return fit_capture_replay.gripper_pins(
                    model, state, side, intrinsic
                )

            fit = optimize.minimize_scalar(
                lambda u: np.mean((predict(u) - observed) ** 2),
                bounds=(0.7, 0.905639),
                method="bounded",
            )
            err = np.linalg.norm(predict(fit.x) - observed, axis=1)
            fits[phase] = {
                "frame": frame,
                "reading": float(g[frame]),
                "drive_rad": float(fit.x),
                "pivot_error_px": stats(err),
                "observed_pins": observed.tolist(),
                "automatically_detected": auto,
                "scope": (
                    "Seed-guided pivot fitting; fallback seeds "
                    "retained explicitly, not independent visual "
                    "ground truth."
                ),
            }
        opened = fits["open"]
        closed = fits.get("loaded_closed")
        if closed:
            ratio = np.clip(
                (g - closed["reading"])
                / (opened["reading"] - closed["reading"]),
                0,
                1,
            )
            jaw[:, si] = closed["drive_rad"] + ratio * (
                opened["drive_rad"] - closed["drive_rad"]
            )
        else:
            jaw[:, si] = opened["drive_rad"]
        result[side] = fits
    reference["jaw"] = jaw
    return result


def recover_commands(
    data: Path, metadata: dict[str, Any], origin: np.ndarray
) -> dict[str, Any]:
    """Recover toggle commands on the measured capture timeline.

    Args:
        data: Data for this operation.
        metadata: Metadata for this operation.
        origin: Origin for this operation.

    Returns:
        Computed result with the existing schema and coordinate conventions.
    """
    output = {}
    for side, controls in metadata.get("spacemice", {}).items():
        path = data / f"spacemouse_{side}.csv"
        previous = False
        command = float(controls["gripper_open"])
        events = []
        for row in csv.DictReader(path.open()):
            buttons = json.loads(row["buttons"])
            index = controls["gripper_button_index"]
            pressed = len(buttons) > index and bool(buttons[index])
            if pressed and not previous:
                command = float(
                    controls["gripper_closed"]
                    if command == float(controls["gripper_open"])
                    else controls["gripper_open"]
                )
                events.append(
                    {
                        "time_s": float(row["timestamp"]) - origin,
                        "hardware_position_command": command,
                    }
                )
            previous = pressed
        output[side] = {
            "events": events,
            "source_sha256": digest(path),
            "scope": (
                "Recorded button toggle command; arm actuator "
                "commands/torques unavailable."
            ),
        }
    return output


def task_keyframes(
    reference: dict[str, Any], profile: dict[str, Any], trays: dict[str, Any]
) -> dict[str, Any]:
    """Select task events for the registered capture layout.

    Args:
        reference: Measured or reconstructed arrays indexed by their schema
            keys.
        profile: Capture specific annotations and calibration settings.
        trays: Trays for this operation.

    Returns:
        Computed result with the existing schema and coordinate conventions.
    """
    si = SIDES.index(profile["active_model_arm"])
    closed = reference["gripper_reading"][:, si] < 40
    boundaries = np.flatnonzero(np.diff(closed.astype(int))) + 1
    records = []
    fixture = (
        "source"
        if profile["workspace_role"] == "source_to_detector"
        else "output"
    )
    tray = np.array(trays[fixture]["T_world_tray"])
    slots = [(r, c) for r in range(3) for c in range(4)]
    centers = np.array(
        [replay_dataset_layout.slot_pose(tray, s)[:3, 3] for s in slots]
    )
    for frame in boundaries:
        point = reference["grasp_tcp_world"][frame, si, :3, 3]
        distances = np.linalg.norm(centers[:, :2] - point[:2], axis=1)
        order = np.argsort(distances)
        at_tray = (
            bool(closed[frame])
            if fixture == "source"
            else not bool(closed[frame])
        )
        records.append(
            {
                "frame": int(frame),
                "time_s": float(reference["time"][frame]),
                "readback_transition": "loaded_closed"
                if closed[frame]
                else "opened",
                "recorded_tcp_world_m": reference["recorded_tcp_world"][
                    frame, si, :3, 3
                ].tolist(),
                "grasp_tcp_world_m": point.tolist(),
                "fixture_at_event": fixture if at_tray else "detector",
                "slot_association_used": at_tray,
                "nearest_tray": fixture if at_tray else None,
                "nearest_slot_xy": list(slots[order[0]]) if at_tray else None,
                "nearest_xy_distance_mm": float(distances[order[0]] * 1000)
                if at_tray
                else None,
                "second_nearest_xy_distance_mm": float(
                    distances[order[1]] * 1000
                )
                if at_tray
                else None,
            }
        )
    slot_event = [r for r in records if r["slot_association_used"]]
    return {
        "transitions": records,
        "annotated_active_slot": profile["active_slot"],
        "nearest_xy_slot_agrees": bool(
            slot_event
            and slot_event[0]["nearest_slot_xy"] == profile["active_slot"]
        ),
        "tcp_frame": (
            "grasp_tcp, converted from recorded 100 mm TCP "
            "using the full rigid transform"
        ),
        "scope": (
            "Converted grasp-TCP XY supports row/column "
            "association. TCP is not the USB centre; distance "
            "is not independent physical placement accuracy."
        ),
    }


class CaptureLampClassifier(detector_vision.LampClassifier):
    """Apply recording specific lamp color calibration."""

    def classify(self, image: np.ndarray | None) -> dict[str, Any]:
        """Classify lamp pixels, retaining unknown for insufficient.

        evidence.

        Args:
            image: Image for this operation.

        Returns:
            Computed result with the existing schema and coordinate
            conventions.
        """
        result = super().classify(image)
        if not result["visible"]:
            return result
        x0, y0, x1, y1 = self.roi
        hue, saturation, value = cv2.split(
            cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        )
        usable = (saturation > 80) & (value > 100)
        glo, ghi = self.config["green_hue_range"]
        blo, bhi = self.config["blue_hue_range"]
        green = int(((hue >= glo) & (hue < ghi) & usable).sum())
        blue = int(((hue >= blo) & (hue < bhi) & usable).sum())
        state = (
            "blue"
            if blue > 150 and blue > 1.5 * green
            else "green"
            if green > 120 and green > 1.3 * blue
            else "off"
        )
        return {
            **result,
            "state": state,
            "green_pixels": green,
            "blue_pixels": blue,
            "reason": "per_capture_recorded_lamp_colour",
        }


def lamp_trace(
    data: Path, out: Path, rows: list[dict[str, Any]], profile: dict[str, Any]
) -> tuple[np.ndarray, dict[str, Any]]:
    """Classify the recorded detector lamp over the capture timeline.

    Args:
        data: Data for this operation.
        out: Out for this operation.
        rows: Rows for this operation.
        profile: Capture specific annotations and calibration settings.

    Returns:
        Computed result with the existing schema and coordinate conventions.

    Raises:
        ValueError: Input values violate the required conventions.
    """
    config = json.loads((ROOT / "configs/detector_vision.json").read_text())
    # Keep these dates' fixture references separate; no date's reference is
    # silently added to the global classifier or successful sim-loop baseline.
    refs = []
    for frame in (0, len(rows) - 1):
        path = out / f"lamp_reference_{frame}.jpg"
        cv2.imwrite(str(path), image(data, "head", frame))
        refs.append(str(path))
    config["reference_images"] = refs
    config["green_hue_range"] = profile["lamp_green_hue_range"]
    config["blue_hue_range"] = profile["lamp_blue_hue_range"]
    config["calibration_frames"] = profile["lamp_calibration_frames"]
    config["colour_scope"] = (
        "User identifies inserted/pass lamp as green. "
        "These recordings render its saturated halo cyan "
        "(OpenCV hue about 89–93); original global OpenCV "
        "hue=90 cutoff mislabels it blue. Only this "
        "capture profile changes."
    )
    save(out / "detector_vision.json", config)
    classifier = CaptureLampClassifier(config)
    records = []
    last = None
    changes = []
    origin = float(rows[0]["img_RealSense_head_time"])
    last_stamp = None
    for row in rows:
        frame = int(row["frame_id"])
        stamp = float(row["img_RealSense_head_time"])
        obs = classifier.classify(image(data, "head", frame))
        record = {
            "frame": frame,
            "time_s": stamp - origin,
            "fresh_timestamp": stamp != last_stamp,
            **obs,
        }
        records.append(record)
        last_stamp = stamp
        if obs["state"] != last:
            changes.append(
                {k: record[k] for k in ("frame", "time_s", "state", "visible")}
            )
            last = obs["state"]
    save(out / "lamp_observations.json", records)
    validation = [
        {
            "frame": frame,
            "expected": expected,
            "observed": records[frame]["state"],
            "passed": records[frame]["state"] == expected,
        }
        for expected, frames in profile["lamp_validation_frames"].items()
        for frame in frames
    ]
    if not all(r["passed"] for r in validation):
        raise ValueError(f"Recorded lamp validation failed: {validation}")
    return np.array(
        [{"green": 1, "blue": 2}.get(r["state"], 0) for r in records]
    ), {
        "changes": changes,
        "counts": {
            s: sum(r["state"] == s for r in records)
            for s in ("green", "blue", "off", "unknown")
        },
        "duplicate_head_timestamps": sum(
            not r["fresh_timestamp"] for r in records
        ),
        "manually_checked_holdout_frames": validation,
        "colour_calibration": config["colour_scope"],
        "scope": (
            "Per-frame image classification only. Unknown is "
            "recorded, never handoff permission; initial green "
            "in extraction does not establish a new insertion."
        ),
    }


def prepare(
    profile: dict[str, Any], definitions: dict[str, Any]
) -> dict[str, Any]:
    """Prepare one independently registered raw capture.

    Args:
        profile: Capture specific annotations and calibration settings.
        definitions: Definitions for this operation.

    Returns:
        Computed result with the existing schema and coordinate conventions.

    Raises:
        ValueError: Input values violate the required conventions.
    """
    data = capture_directory(profile["name"])
    out = OUT / profile["name"]
    out.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((data / "meta/session_meta.json").read_text())
    rows = list(csv.DictReader((data / "episode_data.csv").open()))
    camera, project = fit_camera(data, metadata, out)
    tree = ET.parse(MODEL)
    scene = tree.getroot()
    before = ET.fromstring(ET.tostring(scene))
    for cam in scene.iter("camera"):
        name = cam.get("name")
        if name in ("head_d435", "head_depth"):
            key = (
                "T_world_camera_cv"
                if name == "head_d435"
                else "T_world_depth_cv"
            )
            intrinsic = camera["intrinsics"][
                "color" if name == "head_d435" else "depth"
            ]
            attrs = head_camera.camera_attributes(
                np.array(camera[key]), intrinsic, cam
            )
            cam.attrib.clear()
            cam.set("name", name)
            cam.attrib.update(attrs)
    support = head_camera.sync_head_visuals(
        before, scene, np.array(camera["T_world_camera_cv"])
    )
    trays = fit_trays(
        data,
        profile,
        np.array(definitions["screw_local_m"]),
        project,
        scene,
        out,
    )
    # Distinct static initial occupancy: hidden USBs remain labelled
    # assumptions.
    poses = []
    placements = []
    for fixture, slots in profile["initial_slots"].items():
        for slot in slots:
            poses.append(
                replay_dataset_layout.slot_pose(
                    np.array(trays[fixture]["T_world_tray"]), slot
                )
            )
            placements.append(
                {
                    "fixture": fixture,
                    "slot": slot,
                    "initial_pose_source": (
                        "RGB slot annotation + CAD seated height"
                    ),
                }
            )
    if profile["workspace_role"] == "detector_to_output":
        poses.insert(
            0,
            fit_capture_replay.transform(
                np.eye(3), [0.015, -0.05, 0.0403313171]
            ),
        )
        placements.insert(
            0,
            {
                "fixture": "detector",
                "slot": None,
                "initial_pose_source": (
                    "Inherited socket-centred CAD seating hypothesis"
                ),
            },
        )
    if len(poses) != 12:
        raise ValueError(
            "Expected 12 USBs; check explicitly annotated occupancy."
        )
    for i, pose in enumerate(poses):
        replay_dataset_layout.write_pose(
            next(b for b in scene.iter("body") if b.get("name") == f"usb_{i}"),
            pose,
        )
    tree.write(out / "model.xml", encoding="utf-8", xml_declaration=True)
    model = assets_viewer.load_preview(out / "model.xml", False)
    reference = measured_data(data, metadata, rows, model)
    highfreq_alignment = align_high_frequency(data, rows, reference)
    inherited = json.loads(
        (ROOT / "replay/20261118_143128/calibration.json").read_text()
    )
    tcp = tcp_report(reference, inherited["tcp"])
    tcp_conversion = add_grasp_tcp(reference, tcp)
    save(out / "tcp_frame_conversion.json", tcp_conversion)
    gripper = gripper_fit(data, metadata, reference, model)
    indicator, lamp = lamp_trace(data, out, rows, profile)
    reference["detector_indicator"] = indicator
    # The fitted TCP sites use this date's readback relation.
    for side in SIDES:
        site = next(
            s
            for s in scene.iter("site")
            if s.get("name") == side + "_recorded_tcp"
        )
        replay_dataset_layout.write_pose(
            site, np.array(tcp[side]["T_flange_recorded_tcp"])
        )
        flange = next(
            b for b in scene.iter("body") if b.get("name") == side + "_link_7"
        )
        grasp_site = ET.SubElement(
            flange,
            "site",
            name=side + "_physical_grasp_tcp",
            size=".002",
            group="4",
            rgba="1 0 0 1",
        )
        replay_dataset_layout.write_pose(
            grasp_site,
            np.array(tcp_conversion["arms"][side]["T_flange_grasp_tcp"]),
        )
    tree.write(out / "model.xml", encoding="utf-8", xml_declaration=True)
    np.savez_compressed(out / "reference.npz", **reference)
    frames = np.array([int(r["frame_id"]) for r in rows])
    media = {}
    for cam in ("head", "left_wrist", "right_wrist"):
        for modality in ("rgb", "depth"):
            suffix = "jpg" if modality == "rgb" else "png"
            present = {
                int(p.stem.rsplit("_", 1)[1])
                for p in (data / f"{cam}_{modality}").glob("*." + suffix)
            }
            media[f"{cam}_{modality}"] = {
                "count": len(present),
                "missing_frame_ids": sorted(set(frames) - present),
            }
    sync = {}
    head = np.array([float(r["img_RealSense_head_time"]) for r in rows])
    for side in SIDES:
        age = (
            head - np.array([float(r[f"{side}_arm_timestamp"]) for r in rows])
        ) * 1000
        sync[side] = {
            "head_minus_state_signed_ms": {
                "min": float(age.min()),
                "median": float(np.median(age)),
                "max": float(age.max()),
            },
            "absolute_difference_ms": stats(np.abs(age)),
            "scope": (
                "Timestamps of recorded paired states; "
                "asynchronous readbacks, no invented exact "
                "synchronization."
            ),
        }
    for si, side in enumerate(SIDES):
        s = sync[side]
        positions = reference["grasp_tcp_world"][:, si, :3, 3]
        time = np.array([float(r[f"{side}_arm_timestamp"]) for r in rows])
        dt = np.diff(time)
        speed = np.linalg.norm(np.diff(positions, axis=0), axis=1) / np.maximum(
            dt, 1e-6
        )
        valid = dt > 1e-5
        s["tcp_speed_p95_m_s"] = float(np.percentile(speed[valid], 95))
        s["tcp_speed_frame"] = (
            "grasp_tcp_world after recorded100-to-grasp211 conversion"
        )
        s["p95_speed_times_p95_time_difference_mm"] = float(
            np.percentile(speed[valid], 95) * s["absolute_difference_ms"]["p95"]
        )
    commands = recover_commands(data, metadata, float(head[0]))
    save(out / "gripper_commands.json", commands)
    report = {
        "capture": profile["name"],
        "task": metadata["task_name"],
        "active_model_arm": profile["active_model_arm"],
        "source_dataset": str(data),
        "workspace_role": profile["workspace_role"],
        "frames": len(rows),
        "duration_s": float(reference["time"][-1]),
        "original_sources": {
            str(p.relative_to(data)): digest(p)
            for p in [
                data / "episode_data.csv",
                data / "meta/session_meta.json",
                data / "meta/integrity_report.json",
                data / "highfreq_left.csv",
                data / "highfreq_right.csv",
            ]
        },
        "profile_sha256": digest(PROFILES),
        "source_model": str(MODEL),
        "source_model_sha256": digest(MODEL),
        "camera": camera,
        "trays": trays,
        "tcp": tcp,
        "gripper": gripper,
        "synchronization": sync,
        "tcp_frame_conversion": tcp_conversion,
        "depth": depth_check(data, camera, project),
        "media": media,
        "lamp": lamp,
        "head_support": support,
        "highfreq_head_alignment": highfreq_alignment,
        "task_keyframes": task_keyframes(reference, profile, trays),
        "initial_usb_placements": placements,
        "occluded_occupancy": profile["occluded_occupancy"],
        "active_slot": profile["active_slot"],
        "slot_evidence": profile["slot_evidence"],
        "replay_scope": (
            "High-frequency measured joints interpolated at "
            "head timestamps; raw paired joint/readback states "
            "retained for TCP audit. RGB-fitted trays and "
            "static initial USBs. No simulated contact "
            "execution or inferred USB transport is claimed."
        ),
        "robot_motion_commands_sent": 0,
        "physical_task_success_verified": False,
        "unidentified": [
            ("Independent robot-base/world registration and real TCP accuracy"),
            (
                "Original arm actuator commands, torque and "
                "dynamic identification"
            ),
            "Full USB 6D trajectory and friction/contact parameters",
            (
                "Per-device factory RGB/depth transforms, depth "
                "units, serial numbers"
            ),
        ],
    }
    save(out / "report.json", report)
    print(
        json.dumps(
            {
                "capture": profile["name"],
                "frames": len(rows),
                "camera_heldout_px": camera["withheld_holes_error_px"],
                "tray_positions_m": {
                    k: v["position_world_m"] for k, v in trays.items()
                },
                "lamp": lamp["counts"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return report


def write_summary(reports: Sequence[dict[str, Any]]) -> None:
    """Write the combined capture acceptance summary.

    Args:
        reports: Reports for this operation.
    """
    save(OUT / "summary.json", reports)
    lines = [
        "# 原始采集数据接入与校准",
        "",
        (
            "原始目录保持只读；派生模型、图像观测、"
            "状态和报告分别保存。仅使用录制图像及 MuJoCo "
            "虚拟相机。"
        ),
        "",
        (
            "| 采集 | 阶段（工作区） | 帧数 | 头部相机留出孔 "
            "RMSE/px | 来源盘 XY/m | 目标盘 XY/m |"
        ),
        "|---|---|---:|---:|---|---|",
    ]
    for r in reports:

        def xy(tray_name: str) -> str:
            """Format the registered tray XY position in meters."""
            return ", ".join(
                f"{position:.5f}"
                for position in r["trays"][tray_name]["position_world_m"][:2]
            )

        lines.append(
            (
                ("| ")
                + format(r["capture"], "")
                + (" | ")
                + format(
                    "左臂 → 检测台"
                    if r["workspace_role"] == "source_to_detector"
                    else "检测台 → 右臂",
                    "",
                )
                + (" | ")
                + format(r["frames"], "")
                + (" | ")
                + format(r["camera"]["withheld_holes_error_px"]["rmse"], ".3f")
                + (" | ")
                + format(xy("source"), "")
                + (" | ")
                + format(xy("output"), "")
                + (" |")
            )
        )
    if len(reports) == 2:
        first, second = reports
        lines += [
            "",
            (
                ("来源盘 Y 相差 ")
                + format(
                    (
                        second["trays"]["source"]["position_world_m"][1]
                        - first["trays"]["source"]["position_world_m"][1]
                    )
                    * 1000,
                    ".1f",
                )
                + (" mm，目标盘 Y 相差 ")
                + format(
                    (
                        second["trays"]["output"]["position_world_m"][1]
                        - first["trays"]["output"]["position_world_m"][1]
                    )
                    * 1000,
                    ".1f",
                )
                + (" mm。")
            ),
            "",
            (
                "将采集的 100 mm TCP 位姿转换为约 211.1 mm 抓取 "
                "TCP 后，结合图像核对槽位关联。两段跨日期，USB "
                "身份无法据此跨录制确认；TCP "
                "距离不代表真实放置误差。"
            ),
        ]
    lines += [
        "",
        "## TCP 定义修正",
        "",
        (
            "用户确认原始采集配置使用 100 mm 虚拟 TCP；"
            "物理抓取使用模型约 211.1 mm 的 cycle_grasp。"
            "原始末端位姿与关节角保留，新增 grasp_tcp / "
            "grasp_tcp_world 和完整变换矩阵。"
        ),
        "",
        (
            "`T_base_grasp = T_base_recorded × "
            "inverse(T_flange_recorded) × T_flange_grasp`"
        ),
        "",
        (
            "差值约 111.1 mm 是法兰局部坐标中的位移，"
            "不能直接加到世界 Z 或采集 TCP 的局部 Z。"
            "转换包含位置和朝向，100 mm TCP/FK "
            "的小残差不代表真实抓取点已独立标定。"
        ),
        "",
        (
            "每段保留当前的 100 mm 采集 TCP、约 211.1 mm 抓取 "
            "TCP 和转换矩阵。物理任务目录保留运行所用校准快照与轨迹。"
        ),
    ]
    lines += [
        "",
        (
            "两次布局不同；不得将两条轨迹直接连接为同一场景内的"
            "物理任务。行列沿用料盘局部坐标：行 0..2 从远到近，"
            "列 0..3 从左到右。"
        ),
        "",
        "```bash",
        "./start.sh raw-prepare",
        "./start.sh raw-view --capture 20261109_143442 --camera head",
        "./start.sh raw-view --capture 20261116_214943 --camera head",
        "./start.sh raw-video",
        "```",
        "",
        (
            "回放用高频实测关节状态对齐头部 RGB 时间戳，"
            "超出覆盖时不外推，退回原始配对状态并标注。"
            "夹爪由腕相机可见枢轴拟合并映射实测读数。USB "
            "保持各段初始静态布局，未伪造运动或接触。"
        ),
        "",
        "## 验证边界",
        "",
        (
            "- 相机：以已有 50 mm 孔阵列坐标作为局部匹配先验，"
            "空间留出孔不参与拟合；世界原点继承已有配置，"
            "仍需独立测量验证。"
        ),
        (
            "- 料盘：图像螺钉种子经局部圆检测精化，三点拟合 XY/"
            "yaw，有第四点时留出核验。遮挡点不补造。"
        ),
        (
            "- TCP：前 70% 帧拟合 flange→TCP，后 30% 留出；"
            "也直接验证 11 月 18 日旧变换。误差仅说明 SDK/FK "
            "一致性，不能当作真机定位精度。"
        ),
        (
            "- 深度：头部原生深度使用独立内参和继承的 RGB/"
            "depth 刚体关系检查尺度；腕部尺度/外参缺失，"
            "暂不融合。"
        ),
        (
            "- 灯态：每次采集独立保留外观参考与逐帧判断。"
            "取出段初始绿灯不等于新一轮插入许可；unknown "
            "不用于交接。"
        ),
        (
            "- 原始按钮恢复的是夹爪开合命令；loaded-close "
            "读数不是夹爪目标命令。未获取手臂原始执行器指令。"
        ),
        "",
        (
            "现有视觉物理闭环与 v2 留出验证未修改。"
            "新数据补足双臂实测运动学和分段图像场景注册；USB "
            "全视觉位姿与真机验证尚未完成。"
        ),
        "",
    ]
    physical_summary = ROOT / ("simulation/usb_cycle/raw_layouts/summary.json")
    if physical_summary.exists():
        trials = json.loads(physical_summary.read_text())
        lines += [
            "## 图像注册布局的完整接触任务",
            "",
            (
                "单独在每套料盘布局中重新执行完整任务；"
                "控制动作继承现有已验证控制器，"
                "不追踪该段录制关节曲线。11 月 16 "
                "日原始录制从检测台已有 USB 开始，"
                "整次任务试验明确将活动 USB 在重置时放回来源槽位。"
            ),
            "",
            (
                "| 布局来源 | 控制器完成 | 独立视觉审计 | "
                "独立接触审计 | 最终仿真位置误差/mm |"
            ),
            "|---|---|---|---|---:|",
        ]
        for t in trials:
            lines.append(
                (
                    ("| ")
                    + format(t["capture"], "")
                    + (" | ")
                    + format(t.get("controller_success", t["success"]), "")
                    + (" | ")
                    + format(t["independent_visual_audit"]["pass"], "")
                    + (" | ")
                    + format(t["independent_physical_audit"]["pass"], "")
                    + (" | ")
                    + format(
                        t["independent_physical_audit"][
                            "final_position_error_mm"
                        ],
                        ".4f",
                    )
                    + (" |")
                )
            )
        lines += [
            "",
            (
                "上述位置误差仅指仿真落座误差；"
                "不是实拍位姿估计精度或真机精度。"
                "抓取规划仍依赖已注册料盘位置与仿真 USB 位姿。"
                "两套布局属于数据条件试验，"
                "不能替代未参与调试的数据或真机验收。"
            ),
            "",
            "```bash",
            "./start.sh raw-cycle --capture 20261109_143442",
            "./start.sh raw-cycle --capture 20261116_214943",
            "./start.sh raw-cycle-run",
            "./start.sh raw-cycle-audit",
            "```",
            "",
            (
                "视频和独立审计见 `simulation/usb_cycle/"
                "raw_layouts/`；原始关节回放见本报告前述 "
                "`raw-view`。"
            ),
            "",
        ]
    (OUT / "接入报告.md").write_text("\n".join(lines))


def render(profile: dict[str, Any], renderer_name: str) -> Path:
    """Export the measured joint replay and recorded RGB comparison.

    Args:
        profile: Capture specific annotations and calibration settings.
        renderer_name: Renderer name for this operation.

    Returns:
        Computed result with the existing schema and coordinate conventions.

    Raises:
        ValueError: Input values violate the required conventions.
    """
    out = OUT / profile["name"]
    data = capture_directory(profile["name"])
    assets_viewer.configure_renderer(renderer_name)
    model = assets_viewer.load_preview(out / "model.xml", False)
    state = mujoco.MjData(model)
    from perception import detector_indicator

    indicator = detector_indicator.DetectorIndicator(model)
    with np.load(out / "reference.npz") as a:
        reference = {k: a[k] for k in a.files}
    path = out / "measured_comparison.mp4"
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (1280, 400)
    )
    if not writer.isOpened():
        raise ValueError("Video encoder failed.")
    panels = []
    try:
        with mujoco.Renderer(
            model, height=720, width=1280, max_geom=2000
        ) as renderer:
            for i in range(0, len(reference["time"]), 3):
                fit_capture_replay.set_robot(
                    model,
                    state,
                    reference["qpos_head_aligned"][i],
                    reference["jaw"][i],
                )
                indicator.set(reference["detector_indicator"][i])
                renderer.update_scene(state, camera="head_d435")
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
                sim = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
                panel = np.zeros((400, 1280, 3), np.uint8)
                panel[:360, :640] = cv2.resize(
                    image(data, "head", i), (640, 360)
                )
                panel[:360, 640:] = cv2.resize(sim, (640, 360))
                cv2.putText(
                    panel,
                    (
                        ("REAL ")
                        + format(profile["name"], "")
                        + (" f")
                        + format(i, "")
                        + (" t=")
                        + format(reference["time"][i], ".2f")
                        + ("s")
                    ),
                    (8, 25),
                    0,
                    0.55,
                    (0, 255, 255),
                    2,
                )
                cv2.putText(
                    panel,
                    "SIM measured joints / image-fitted trays",
                    (648, 25),
                    0,
                    0.55,
                    (0, 255, 255),
                    2,
                )
                cv2.putText(
                    panel,
                    (
                        "Kinematic reference only. USBs show STATIC "
                        "INITIAL occupancy; contact/USB trajectory "
                        "unverified."
                    ),
                    (8, 385),
                    0,
                    0.5,
                    (255, 255, 255),
                    1,
                )
                writer.write(panel)
                if i in (0, 300, 600, 900):
                    panels.append(panel.copy())
    finally:
        writer.release()
    cv2.imwrite(str(out / "measured_montage.jpg"), np.vstack(panels))
    return path


def main(argv: Sequence[str] | None = None) -> int:
    """Run the module command line interface.

    Args:
        argv: Command arguments; None reads the process command line.

    Returns:
        Process exit status; zero indicates success.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=("prepare", "view", "video"),
        nargs="?",
        default="prepare",
    )
    parser.add_argument(
        "--capture",
        choices=("20261109_143442", "20261116_214943", "both"),
        default="both",
    )
    parser.add_argument(
        "--camera",
        choices=("free", "head", "left-wrist", "right-wrist"),
        default="head",
    )
    parser.add_argument(
        "--renderer", choices=("gpu", "auto", "software"), default="gpu"
    )
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument(
        "--loop", action=argparse.BooleanOptionalAction, default=True
    )
    args = parser.parse_args(argv)
    if args.speed <= 0:
        parser.error("--speed must be positive.")
    if args.action == "view" and args.capture == "both":
        parser.error("view requires --capture.")
    definitions = json.loads(PROFILES.read_text())
    profiles = [
        p
        for p in definitions["captures"]
        if args.capture in ("both", p["name"])
    ]
    if args.action == "prepare":
        for profile in profiles:
            prepare(profile, definitions)
        reports = [
            json.loads((OUT / p["name"] / "report.json").read_text())
            for p in definitions["captures"]
            if (OUT / p["name"] / "report.json").exists()
        ]
        write_summary(reports)
    elif args.action == "view":
        from replay import replay_capture

        out = OUT / profiles[0]["name"]
        context = replay_capture.ReplayPaths(out, out / "model.xml")
        with np.load(out / "reference.npz") as a:
            reference = {k: a[k] for k in a.files}
        reference["qpos"] = reference["qpos_head_aligned"]
        replay_capture.view(
            types.SimpleNamespace(
                source="measured",
                renderer=args.renderer,
                camera=args.camera,
                speed=args.speed,
                loop=args.loop,
            ),
            reference,
            context=context,
        )
    else:
        from urllib import parse as url_parse

        videos = [render(profile, args.renderer) for profile in profiles]
        text = (
            "# 原始采集实拍与实测关节回放\n\n两段布局独立；USB "
            "为静态初始布局，未进行物理转运。\n\n"
        )
        for path in videos:
            text += (
                ("[")
                + format(path.parent.name, "")
                + (
                    "，从头查看](vscode://gordon-vidal.video-preview-en"
                    "hanced/open?frame=1&file="
                )
                + format(url_parse.quote(str(path), safe=""), "")
                + (")\n\n")
            )
        (OUT / "视频检查入口.md").write_text(text)
        print("\n".join(str(p) for p in videos), flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
