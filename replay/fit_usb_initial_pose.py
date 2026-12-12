#!/home/ym-gpu-3/miniforge3/bin/python
"""Fit a candidate USB starting pose from native depth images."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import cv2
import numpy as np
from scipy import optimize
from scipy.spatial import transform as spatial_transform

from common import paths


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
    root = paths.REPO_ROOT
    out = root / "replay/20261118_143128"
    data = Path(
        json.loads((out / "calibration.json").read_text())["source_dataset"]
    )
    camera = json.loads(
        (
            root / ("calibration/head_20261118_143128/camera_calibration.json")
        ).read_text()
    )
    pose = np.array(camera["T_world_depth_cv"])
    intrinsic = camera["intrinsics"]["depth"]

    def median_depth(frames: dict[str, Any]) -> np.ndarray:
        """Median depth.

        Args:
            frames: Frames for this operation.

        Returns:
            Computed coordinates or samples in the established frame
            convention.
        """
        values = np.stack(
            [
                cv2.imread(
                    str(data / f"head_depth/RealSense_head_depth_{frame}.png"),
                    cv2.IMREAD_UNCHANGED,
                ).astype(float)
                * 0.001
                for frame in frames
            ]
        )
        values[values == 0] = np.nan
        with np.errstate(all="ignore"):
            return np.nanmedian(values, axis=0)

    before_frames = [0, 30, 60, 90, 120]
    after_frames = [850, 950, 1000, 1050]
    before, after = median_depth(before_frames), median_depth(after_frames)
    v, u = np.mgrid[0:720, 0:1280]
    local = np.stack(
        [
            (u - intrinsic["cx"]) / intrinsic["fx"] * before,
            (v - intrinsic["cy"]) / intrinsic["fy"] * before,
            before,
        ],
        axis=-1,
    )
    world = local @ pose[:3, :3].T + pose[:3, 3]
    mask = (
        np.isfinite(before)
        & np.isfinite(after)
        & ((after - before) > 0.003)
        & (world[:, :, 0] > -0.005)
        & (world[:, :, 0] < 0.04)
        & (world[:, :, 1] > -0.07)
        & (world[:, :, 1] < -0.025)
        & (world[:, :, 2] > 0.025)
        & (world[:, :, 2] < 0.08)
    )
    points = world[mask]
    if len(points) < 40:
        raise RuntimeError("Insufficient changing USB surface points.")
    # The full inherited model's collision envelope is 12.2 x 4.6 x 39 mm.
    half = np.array([0.0061, 0.0023, 0.0195])
    top = float(np.percentile(points[:, 2], 99))

    def residual(params: np.ndarray) -> np.ndarray:
        """Residual.

        Args:
            params: Params for this operation.

        Returns:
            Computed coordinates or samples in the established frame
            convention.
        """
        rotation = spatial_transform.Rotation.from_euler(
            "z", params[3]
        ).as_matrix()
        local_points = (points - params[:3]) @ rotation
        distance = np.abs(local_points) - half
        signed_distance = np.linalg.norm(
            np.maximum(distance, 0), axis=1
        ) + np.minimum(np.max(distance, axis=1), 0)
        # Axis direction follows the existing upright socket assembly, rather
        # than fitting an unconstrained tilt to noisy reflective depth surfaces.
        return np.r_[
            signed_distance,
            (params[2] + half[2] - top) * np.sqrt(len(points) / 4),
        ]

    initial = [0.0155, -0.0475, top - half[2], 0]
    fit = optimize.least_squares(
        residual,
        initial,
        bounds=([0, -0.065, 0.025, -0.3], [0.035, -0.025, 0.05, 0.3]),
        loss="soft_l1",
        f_scale=0.001,
    )
    fitted = fit.x
    rotation = spatial_transform.Rotation.from_euler("z", fitted[3])
    np.save(out / "usb_initial_foreground_points.npy", points)
    cv2.imwrite(
        str(out / "usb_initial_depth_difference.png"),
        mask.astype("uint8") * 255,
    )
    result = {
        "status": "candidate_initialization_not_contact_calibrated",
        "position_world_m": fitted[:3].tolist(),
        "quaternion_wxyz": rotation.as_quat()[[3, 0, 1, 2]].tolist(),
        "yaw_rad": float(fitted[3]),
        "envelope_dimensions_m": (2 * half).tolist(),
        "before_frames": before_frames,
        "after_frames": after_frames,
        "foreground_points": len(points),
        "surface_residual_rms_mm": float(
            np.sqrt(np.mean(residual(fitted)[: len(points)] ** 2)) * 1000
        ),
        "observed_top_world_z_m": top,
        "depth_unit_m_assumed": 0.001,
        "assumptions": [
            (
                "The changing component above the detector is the "
                "manipulated USB."
            ),
            "USB envelope matches the existing 39 mm model.",
            (
                "USB is upright in the existing socket; hidden "
                "pose/geometry is not observed."
            ),
            "Factory RGB/depth relative pose is inherited.",
        ],
        "limitations": (
            "Partial reflective depth; mm-level surface "
            "residual is larger than socket clearance. "
            "Candidate must be tested against the actual "
            "contact geometry."
        ),
    }
    (out / "usb_initial_pose.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    tree = ET.parse(out / "model_calibrated.xml")
    body = next(
        b for b in tree.getroot().iter("body") if b.get("name") == "usb_0"
    )
    if body.find("inertial") is None:
        raise RuntimeError(
            "USB inertia must be explicit before changing collisions."
        )
    for geom in body.findall("geom"):
        geom.set("contype", "0")
        geom.set("conaffinity", "0")
    # Use the envelope already supplied in the package's guard119 scene.
    guard = ET.parse(
        root / "inputs/scene_candidate001_u3_r2_guard119/model.xml"
    )
    envelope = next(
        g
        for g in guard.getroot().iter("geom")
        if g.get("name") == "usb_guard119_envelope"
    )
    attributes = dict(envelope.attrib)
    attributes["name"] = "usb_0_guard119_envelope"
    ET.SubElement(body, "geom", **attributes)
    tree.write(out / "model_usb_candidate.xml", encoding="unicode")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    return 0


if __name__ == "__main__":
    sys.exit(main())
