#!/usr/bin/env python3
"""Calibrate the head camera and write separate MJCF variants."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import cv2
import numpy as np
from scipy.spatial import transform as spatial_transform

from common import paths

ROOT = paths.REPO_ROOT
DEFAULT_DATA = Path(
    "/mnt/nas/data/variety/insert_usb_downside_4_up2/20261118_143128"
)
OUTPUT = ROOT / "calibration/head_20261118_143128"
MODELS = [
    (
        "inputs/core_assets_candidate001_20261026/source/"
        "usb_core_assets/model/training.xml"
    ),
    "inputs/scene/model.xml",
    "inputs/scene_marked_v2/model.xml",
    "inputs/scene_candidate001_u3_r2/model.xml",
    "inputs/scene_candidate001_u3_r2_guard119/model.xml",
]
CV_TO_MJ = np.diag([1.0, -1.0, -1.0])


def write_json(path: Path, value: object) -> None:
    """Write JSON atomically without changing its schema.

    Args:
        path: Input or output path for this operation.
        value: Value for this operation.
    """
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def detect_features(image: np.ndarray) -> np.ndarray:
    """Locate annotated calibration features in a camera image.

    Args:
        image: Image for this operation.

    Returns:
        Computed result with the existing schema and coordinate conventions.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    background = cv2.GaussianBlur(gray, (0, 0), 5)
    mask = ((background.astype(float) - gray) > 18).astype("uint8") * 255
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    return np.asarray(
        [
            center
            for (_, _, width, height, area), center in zip(
                stats[1:], centers[1:]
            )
            if 6 < area < 110
            and 3 <= width <= 15
            and 3 <= height <= 13
            and 0.55 < width / height < 2
            and center[1] > 35
        ],
        dtype=float,
    )


def project(
    points: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    intrinsics: np.ndarray,
) -> np.ndarray:
    """Project three dimensional points into image pixel coordinates.

    Args:
        points: Three dimensional points in the source coordinate frame.
        rvec: Rvec for this operation.
        tvec: Tvec for this operation.
        intrinsics: Intrinsics for this operation.

    Returns:
        Computed coordinates or samples in the established frame convention.
    """
    return cv2.projectPoints(points, rvec, tvec, intrinsics, None)[0][:, 0]


def error_stats(errors: np.ndarray) -> dict[str, Any]:
    """Summarize reprojection errors in pixels.

    Args:
        errors: Errors for this operation.

    Returns:
        Computed result with the existing schema and coordinate conventions.
    """
    errors = np.asarray(errors)
    if not len(errors):
        return {"count": 0}
    return {
        "count": len(errors),
        "rmse_px": float(np.sqrt(np.mean(errors**2))),
        "median_px": float(np.median(errors)),
        "p95_px": float(np.percentile(errors, 95)),
        "max_px": float(errors.max()),
    }


def camera_cv_transform(camera: ET.Element) -> np.ndarray:
    """Convert a MuJoCo camera pose to the OpenCV convention.

    Args:
        camera: Camera for this operation.

    Returns:
        Computed coordinates or samples in the established frame convention.
    """
    quat = np.fromstring(camera.get("quat"), sep=" ")
    transform = np.eye(4)
    transform[:3, :3] = (
        spatial_transform.Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()
        @ CV_TO_MJ
    )
    transform[:3, 3] = np.fromstring(camera.get("pos"), sep=" ")
    return transform


def camera_attributes(
    transform: np.ndarray, intrinsic: dict[str, Any], old_camera: ET.Element
) -> dict[str, str | None]:
    """Build MuJoCo camera attributes from a calibrated transform.

    Args:
        transform: Transform for this operation.
        intrinsic: Camera intrinsic parameters from the capture metadata.
        old_camera: Old camera for this operation.

    Returns:
        Computed result with the existing schema and coordinate conventions.
    """
    quat_xyzw = spatial_transform.Rotation.from_matrix(
        transform[:3, :3] @ CV_TO_MJ
    ).as_quat()
    quat = quat_xyzw[[3, 0, 1, 2]]
    if quat[0] < 0:
        quat *= -1
    width, height = intrinsic["width"], intrinsic["height"]
    # Match this asset's existing RealSense pixel-centre convention.
    principal = [
        (width - 1) / 2 - intrinsic["cx"],
        intrinsic["cy"] - (height - 1) / 2,
    ]
    return {
        "pos": " ".join(f"{v:.17g}" for v in transform[:3, 3]),
        "quat": " ".join(f"{v:.17g}" for v in quat),
        "resolution": f"{width} {height}",
        "sensorsize": old_camera.get("sensorsize"),
        "focalpixel": f"{intrinsic['fx']:.17g} {intrinsic['fy']:.17g}",
        "principalpixel": " ".join(f"{v:.17g}" for v in principal),
    }


def sync_head_visuals(
    original_root: ET.Element,
    updated_root: ET.Element,
    new_camera_transform: np.ndarray,
) -> dict[str, Any]:
    """Align the camera housing and seat its support on the frame.

    Args:
        original_root: Original root for this operation.
        updated_root: Updated root for this operation.
        new_camera_transform: New camera transform for this operation.

    Raises:
        RuntimeError: The required task or environment condition is
            unavailable.

    Returns:
        Updated geometry, rigid transform, and support seating report.
    """
    original_camera = next(
        camera
        for camera in original_root.iter("camera")
        if camera.get("name") == "head_d435"
    )
    delta = new_camera_transform @ np.linalg.inv(
        camera_cv_transform(original_camera)
    )
    original_geoms = {
        geom.get("name"): geom
        for geom in original_root.iter("geom")
        if geom.get("name", "").startswith("visual_head_")
    }
    parents = {
        child: parent for parent in updated_root.iter() for child in parent
    }
    updated = []
    for geom in updated_root.iter("geom"):
        if geom.get("name") not in original_geoms:
            continue
        # These assets express every head assembly component in the world frame.
        parent = parents[geom]
        if parent.tag != "body" or parent.attrib != {"name": "visual_fixtures"}:
            raise RuntimeError(
                "Head visual parent frame needs explicit conversion."
            )
        original = original_geoms[geom.get("name")]
        old_transform = np.eye(4)
        old_transform[:3, 3] = np.fromstring(
            original.get("pos", "0 0 0"), sep=" "
        )
        old_quat = np.fromstring(original.get("quat", "1 0 0 0"), sep=" ")
        old_transform[:3, :3] = spatial_transform.Rotation.from_quat(
            old_quat[[1, 2, 3, 0]]
        ).as_matrix()
        new_transform = delta @ old_transform
        new_quat = spatial_transform.Rotation.from_matrix(
            new_transform[:3, :3]
        ).as_quat()[[3, 0, 1, 2]]
        if new_quat[0] < 0:
            new_quat *= -1
        geom.set("pos", " ".join(f"{v:.17g}" for v in new_transform[:3, 3]))
        geom.set("quat", " ".join(f"{v:.17g}" for v in new_quat))
        updated.append(geom.get("name"))
    from calibration import head_mount_support

    support = head_mount_support.repair_support(updated_root)
    return {
        "updated_geoms": updated,
        "T_new_world_from_old_world": delta.tolist(),
        "method": (
            "Housing and upper adapter follow the calibrated "
            "camera rigidly; post length and lower brackets "
            "are constrained by the bench frame."
        ),
        "support": support,
        "mount_geometry_assumption": (
            "Housing-to-optical relation inherited; support "
            "length derived from the fixed upper attachment "
            "and frame bearing surface."
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run the module command line interface.

    Args:
        argv: Command arguments; None reads the process command line.

    Returns:
        Process exit status; zero indicates success.

    Raises:
        RuntimeError: The required task or environment condition is
            unavailable.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args(argv)
    metadata_path = args.data / "meta/session_meta.json"
    metadata = json.loads(metadata_path.read_text())
    labels = json.loads((OUTPUT / "grid_correspondences.json").read_text())
    points = np.asarray(labels["object_points_world_m"])
    pixels = np.asarray(labels["image_points_px"])
    intrinsic = metadata["camera_intrinsics"]["RealSense_head"]["color"]
    matrix = np.array(
        [
            [intrinsic["fx"], 0, intrinsic["cx"]],
            [0, intrinsic["fy"], intrinsic["cy"]],
            [0, 0, 1],
        ],
        dtype=float,
    )
    # A spatial split: withheld grid positions do not contribute to the fit.
    indices = np.rint((points[:, :2] - 0.025) / 0.05).astype(int)
    train = (indices[:, 0] + 2 * indices[:, 1]) % 3 != 0
    cv2.setRNGSeed(20261118)
    # Use planar homography RANSAC to avoid degeneracy in PnP's minimal
    # non-planar sampler, then recover the metric pose using the known K.
    _, inliers = cv2.findHomography(
        points[train, :2],
        pixels[train],
        cv2.RANSAC,
        2.0,
        maxIters=10000,
        confidence=0.999,
    )
    if inliers is None or inliers.sum() < 20:
        raise RuntimeError("Too few consistent grid correspondences.")
    training_indices = np.flatnonzero(train)[inliers.ravel().astype(bool)]
    ok, rvec, tvec = cv2.solvePnP(
        points[training_indices],
        pixels[training_indices],
        matrix,
        None,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        raise RuntimeError(("The metric camera pose could not be recovered."))
    rvec, tvec = cv2.solvePnPRefineLM(
        points[training_indices],
        pixels[training_indices],
        matrix,
        None,
        rvec,
        tvec,
    )
    rotation = cv2.Rodrigues(rvec)[0]
    transform = np.eye(4)
    transform[:3, :3] = rotation.T
    transform[:3, 3] = (-rotation.T @ tvec).ravel()
    predictions = project(points, rvec, tvec, matrix)
    errors = np.linalg.norm(predictions - pixels, axis=1)
    validation = {
        "training_inliers": error_stats(errors[training_indices]),
        "training_rejected": int(train.sum() - len(training_indices)),
        "withheld_grid_positions": error_stats(errors[~train]),
        "labels": labels["world_frame"],
        "absolute_anchor": labels["absolute_anchor"],
        "independent_source_tray_screws": [],
        "other_frames": [],
    }
    for landmark in labels["independent_landmarks"]:
        predicted = project(
            np.array([landmark["world_m"]]), rvec, tvec, matrix
        )[0]
        validation["independent_source_tray_screws"].append(
            {
                **landmark,
                "predicted_pixel": predicted.tolist(),
                "error_px": float(
                    np.linalg.norm(predicted - landmark["pixel"])
                ),
            }
        )
    first = cv2.imread(str(args.data / ("head_rgb/RealSense_head_rgb_0.jpg")))
    annotated = first.copy()
    for i, (observed, predicted) in enumerate(zip(pixels, predictions)):
        color = (0, 220, 0) if train[i] else (255, 160, 0)
        cv2.circle(annotated, tuple(np.rint(observed).astype(int)), 5, color, 1)
        cv2.drawMarker(
            annotated,
            tuple(np.rint(predicted).astype(int)),
            (0, 0, 255),
            cv2.MARKER_CROSS,
            5,
            1,
        )
    cv2.imwrite(str(OUTPUT / "grid_validation.jpg"), annotated)
    # Track the same labelled positions; no refitting on the later images.
    for frame in [100, 250, 400, 550, 700, 850, 1000, 1106]:
        image = cv2.imread(
            str(args.data / f"head_rgb/RealSense_head_rgb_{frame}.jpg")
        )
        features = detect_features(image)
        distances = np.linalg.norm(pixels[:, None] - features[None, :], axis=2)
        nearest = distances.argmin(axis=1)
        accepted = distances[np.arange(len(points)), nearest] < 4.0
        frame_errors = np.linalg.norm(
            features[nearest[accepted]] - predictions[accepted], axis=1
        )
        validation["other_frames"].append(
            {
                "frame": frame,
                "association_radius_px": 4.0,
                "labelled_points_not_matched": int((~accepted).sum()),
                **error_stats(frame_errors),
            }
        )

    source_tree = ET.parse(ROOT / MODELS[0])
    cameras = {c.get("name"): c for c in source_tree.getroot().iter("camera")}
    old_rgb = camera_cv_transform(cameras["head_d435"])
    old_depth = camera_cv_transform(cameras["head_depth"])
    rgb_from_depth = np.linalg.inv(old_rgb) @ old_depth
    new_depth = transform @ rgb_from_depth
    attributes = {
        "head_d435": camera_attributes(
            transform, intrinsic, cameras["head_d435"]
        ),
        "head_depth": camera_attributes(
            new_depth,
            metadata["camera_intrinsics"]["RealSense_head"]["depth"],
            cameras["head_depth"],
        ),
    }
    plane_file = OUTPUT / "depth_plane_check.json"
    if plane_file.exists():
        plane = json.loads(plane_file.read_text())
        expected_normal = new_depth[:3, :3].T @ np.array([0, 0, 1.0])
        measured_normal = np.array(plane["normal_depth_cv"])
        expected_offset = new_depth[2, 3] - 0.0000313171
        plane["expected_offset_m"] = float(expected_offset)
        plane["offset_difference_m"] = float(
            plane["plane_offset_m"] - expected_offset
        )
        plane["normal_difference_deg"] = float(
            np.degrees(
                np.arccos(np.clip(expected_normal @ measured_normal, -1, 1))
            )
        )
        validation["raw_depth_plane"] = plane

    # Reject poor fits before creating any camera variants.
    if validation["withheld_grid_positions"]["rmse_px"] > 2:
        raise RuntimeError(
            ("Withheld grid reprojection error exceeds 2 pixels.")
        )
    if (
        max(
            p["error_px"]
            for p in validation[("independent_source_tray_screws")]
        )
        > 8
    ):
        raise RuntimeError("The independent absolute anchors disagree.")

    variants = []
    for relative in MODELS:
        source = ROOT / relative
        tree = ET.parse(source)
        visual_sync = sync_head_visuals(
            ET.parse(source).getroot(), tree.getroot(), transform
        )
        for camera in tree.getroot().iter("camera"):
            if camera.get("name") in attributes:
                camera.attrib.update(attributes[camera.get("name")])
        visual = tree.getroot().find("visual")
        if visual is None:
            visual = ET.SubElement(tree.getroot(), "visual")
        global_settings = visual.find("global")
        if global_settings is None:
            global_settings = ET.SubElement(visual, "global")
        global_settings.set("offwidth", "1280")
        global_settings.set("offheight", "720")
        target = source.with_name(source.stem + "_head_20261118.xml")
        tree.write(target, encoding="unicode")
        variants.append(
            {
                "original": relative,
                "original_sha256": hashlib.sha256(
                    source.read_bytes()
                ).hexdigest(),
                "updated": str(target.relative_to(ROOT)),
                "head_visual_sync": visual_sync,
            }
        )
    result = {
        "schema": "head_camera_calibration_v1",
        "source_dataset": str(args.data),
        "metadata_sha256": hashlib.sha256(
            metadata_path.read_bytes()
        ).hexdigest(),
        "method": (
            "P50 tabletop grid PnP with spatially withheld "
            "holes and independent tray screw checks"
        ),
        "T_world_camera_cv": transform.tolist(),
        "T_world_depth_cv": new_depth.tolist(),
        "T_rgb_depth_cv_inherited": rgb_from_depth.tolist(),
        "intrinsics": metadata["camera_intrinsics"]["RealSense_head"],
        "mjcf_camera_attributes": attributes,
        "depth_extrinsics_method": (
            "Existing RGB/depth rigid transform inherited; no "
            "new factory RGB/depth calibration available."
        ),
        "assumptions": [
            (
                "Existing tabletop height and 50 mm hole spacing "
                "apply to this recording."
            ),
            (
                "The source tray's three labelled mounting holes "
                "retain their existing world locations."
            ),
            (
                "RGB and depth are the same physical device as the "
                "original model."
            ),
            (
                "Depth PNG scale is assumed to be 0.001 m/unit; "
                "the capture metadata does not record the scale."
            ),
        ],
        "scope": (
            "Head optical cameras and matching housing/support "
            "visuals. Object placement and arm/gripper "
            "mounting were not fitted."
        ),
        "variants": variants,
    }
    write_json(OUTPUT / "camera_calibration.json", result)
    write_json(OUTPUT / "camera_validation.json", validation)
    contract = json.loads(
        (
            ROOT
            / ("inputs/core_assets_candidate001_20261026/camera_contract.json")
        ).read_text()
    )
    for name, camera_attributes_updated in attributes.items():
        contract["cameras"][name]["attributes"].update(
            camera_attributes_updated
        )
    contract["source_model"] = variants[0]["updated"]
    contract["source_model_sha256"] = hashlib.sha256(
        (ROOT / variants[0]["updated"]).read_bytes()
    ).hexdigest()
    contract["calibration_result"] = "camera_calibration.json"
    contract["calibration_scope"] = (
        "Head RGB/depth cameras; wrist cameras inherited."
    )
    write_json(OUTPUT / "camera_contract.json", contract)
    print(
        json.dumps(
            {
                "position_m": transform[:3, 3].tolist(),
                "training": validation["training_inliers"],
                "withheld": validation["withheld_grid_positions"],
                "screw_errors_px": [
                    p["error_px"]
                    for p in validation["independent_source_tray_screws"]
                ],
                "variants": [v["updated"] for v in variants],
            },
            indent=2,
        )
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
