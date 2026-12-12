#!/home/ym-gpu-3/miniforge3/bin/python
"""Calibrate and replay the sampled dual arm LeRobot episodes."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import cv2
import mujoco
import numpy as np
import pyarrow.parquet as pq
from scipy import optimize
from scipy.spatial import transform as spatial_transform

from assets import viewer as assets_viewer
from calibration import head_camera
from common import paths
from replay import fit_capture_replay
from replay import replay_capture

ROOT = paths.REPO_ROOT

OUT = ROOT / "replay/multi_episode"
ORIGINAL = ROOT / "replay/20261118_143128"
MODEL = ORIGINAL / "model_calibrated.xml"
RAW = Path(("/mnt/nas/data/variety/insert_usb_downside_4_up2/20261118_143128"))


def save(path: Path, value: object) -> None:
    """Write a JSON result while preserving the existing output schema.

    Args:
        path: Input or output path for this operation.
        value: Value for this operation.
    """
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def dataset(side: str) -> Path:
    """Resolve the configured LeRobot dataset for one arm.

    Args:
        side: Model arm name, left or right.

    Returns:
        Resolved path of the prepared artifact.
    """
    return Path("/mnt/nas/datasets/lerobot") / f"variety_rgb_{side}_eef"


def parquet(side: str, episode: int) -> Path:
    """Resolve an episode state table in the selected dataset.

    Args:
        side: Model arm name, left or right.
        episode: Episode for this operation.

    Returns:
        Resolved path of the prepared artifact.
    """
    return (
        dataset(side)
        / f"data/chunk-{episode // 1000:03d}/episode_{episode:06d}.parquet"
    )


def sample_catalog() -> list[dict[str, Any]]:
    """Select the existing calibration and held out episode catalog.

    Returns:
        Computed result with the existing schema and coordinate conventions.
    """
    result = []
    audits = {}
    for side in ("left", "right"):
        source = dataset(side) / "meta" / f"realman_{side}_conversion.json"
        conversion = json.loads(source.read_text())
        info = json.loads((dataset(side) / "meta/info.json").read_text())
        groups = collections.defaultdict(list)
        for i, path in enumerate(conversion["source_episodes"]):
            groups[Path(path).name[:8]].append(i)
        audits[side] = {
            "root": str(dataset(side)),
            "episodes": info["total_episodes"],
            "frames": info["total_frames"],
            "dates": sorted(groups),
            "conversion_sha256": hashlib.sha256(
                source.read_bytes()
            ).hexdigest(),
            "columns": conversion["columns"],
            "image_sources": conversion["image_sources"],
            "action_semantics": conversion["alignment"],
            "original_joint_angles_available": False,
            "contains_20261118_143128": any(
                "20261118_143128" in p for p in conversion["source_episodes"]
            ),
        }
        for date, episodes in sorted(groups.items()):
            # Entire episodes, rather than interleaved frames, are withheld.
            for split, episode in zip(
                ("train", "heldout"), (episodes[0], episodes[-1])
            ):
                if len(episodes) < 2:
                    continue
                result.append(
                    {
                        "side": side,
                        "date": date,
                        "episode": episode,
                        "split": split,
                        "source_episode": conversion["source_episodes"][
                            episode
                        ],
                    }
                )
    save(OUT / "dataset_audit.json", audits)
    return result


def load_sample(item: dict[str, Any]) -> dict[str, Any]:
    """Load one episode and retain its recorded state provenance.

    Args:
        item: Episode catalog entry with recorded data and output locations.

    Returns:
        Computed result with the existing schema and coordinate conventions.

    Raises:
        RuntimeError: The required task or environment condition is
            unavailable.
    """
    folder = OUT / f"{item['side']}_{item['episode']:06d}"
    folder.mkdir(exist_ok=True)
    item["folder"] = str(folder)
    path = parquet(item["side"], item["episode"])
    table = pq.read_table(
        path, columns=["state", "actions", "timestamp", "frame_index"]
    )
    state = np.asarray(table["state"].to_pylist(), dtype=float)
    actions = np.asarray(table["actions"].to_pylist(), dtype=float)
    timestamp = table["timestamp"].to_numpy().astype(float)
    frame = table["frame_index"].to_numpy()
    error = np.max(np.abs(actions[:-1] - state[1:]), axis=0)
    if np.max(error) > 1e-7:
        raise RuntimeError(f"Unexpected action alignment in {path}: {error}")
    if not np.isfinite(state).all() or np.any(np.diff(timestamp) <= 0):
        raise RuntimeError(f"Invalid state or timestamps in {path}")
    # Sample stable loaded states as well as both open endpoints.
    closed = np.flatnonzero(state[:, -1] < 40)
    frames = {
        0,
        len(state) - 1,
        len(state) // 4,
        len(state) // 2,
        3 * len(state) // 4,
    }
    if len(closed):
        frames.update(
            int(closed[int(x * (len(closed) - 1))]) for x in (0.2, 0.5, 0.8)
        )
    frames = sorted(frames)
    item.update(
        {
            "parquet": str(path),
            "parquet_size": path.stat().st_size,
            "frames": len(state),
            "duration_s": float(timestamp[-1]),
            "state_sha256": hashlib.sha256(state.tobytes()).hexdigest(),
            "state_range": np.ptp(state, axis=0).tolist(),
            "next_state_action_max_error": error.tolist(),
            "image_frames": frames,
        }
    )
    np.savez_compressed(
        folder / "eef_states.npz", state=state, time=timestamp, frame=frame
    )
    need_wrist = {
        i for i in frames if not (folder / f"wrist_{i:06d}.jpg").exists()
    }
    need_head = not (folder / "head_000000.jpg").exists()
    if need_wrist or need_head:
        print(
            (
                ("Extracting images: ")
                + format(item["side"], "")
                + (" ")
                + format(item["date"], "")
                + (" ep")
                + format(item["episode"], "")
                + (" (")
                + format(item["split"], "")
                + (")")
            ),
            flush=True,
        )
        columns = (["image"] if need_head else []) + (
            ["wrist_image"] if need_wrist else []
        )
        offset = 0
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=64, columns=columns
        ):
            for i in sorted(need_wrist):
                if offset <= i < offset + len(batch):
                    value = batch.column(
                        batch.schema.get_field_index("wrist_image")
                    )[i - offset].as_py()
                    image = cv2.imdecode(
                        np.frombuffer(value["bytes"], np.uint8), 1
                    )
                    if image is None:
                        raise RuntimeError(
                            f"Invalid embedded wrist image: {path} frame {i}"
                        )
                    cv2.imwrite(str(folder / f"wrist_{i:06d}.jpg"), image)
            if need_head and offset == 0:
                value = batch.column(batch.schema.get_field_index("image"))[
                    0
                ].as_py()
                image = cv2.imdecode(np.frombuffer(value["bytes"], np.uint8), 1)
                cv2.imwrite(str(folder / "head_000000.jpg"), image)
            offset += len(batch)
            if not need_wrist or offset > max(need_wrist):
                break
    return item


def camera_fit(
    item: dict[str, Any], intrinsic: dict[str, Any], labels: dict[str, Any]
) -> dict[str, Any]:
    """Match well separated known P50 holes, retaining an absolute grid.

    anchor.

    Args:
        item: Episode catalog entry with recorded data and output locations.
        intrinsic: Camera intrinsic parameters from the capture metadata.
        labels: Labels for this operation.

    Returns:
        Computed result with the existing schema and coordinate conventions.

    Raises:
        RuntimeError: The required task or environment condition is
            unavailable.
    """
    image = cv2.imread(str(Path(item["folder"]) / "head_000000.jpg"))
    # Blue-lit recordings have little luminance contrast; use the brightest
    # channel.
    feature = head_camera.detect_features(
        cv2.cvtColor(np.max(image, axis=2), cv2.COLOR_GRAY2BGR)
    )
    points = np.array(labels["object_points_world_m"], float)
    initial = np.array(labels["image_points_px"], float)
    distance = np.linalg.norm(initial[:, None] - feature[None], axis=2)
    closest = distance.argmin(axis=1)
    good = distance[np.arange(len(points)), closest] < 12
    ids = np.flatnonzero(good)
    # Never assign one detected hole to two grid locations.
    _, unique = np.unique(closest[ids], return_index=True)
    ids = ids[unique]
    pixels = feature[closest[ids]]
    points = points[ids]
    grid = np.rint((points[:, :2] - 0.025) / 0.05).astype(int)
    train = (grid[:, 0] + 2 * grid[:, 1]) % 3 != 0
    if train.sum() < 20 or (~train).sum() < 8:
        raise RuntimeError(f"Insufficient grid observations in {item}")
    matrix = np.array(
        [
            [intrinsic["fx"], 0, intrinsic["cx"]],
            [0, intrinsic["fy"], intrinsic["cy"]],
            [0, 0, 1.0],
        ]
    )
    _, inliers = cv2.findHomography(
        points[train, :2],
        pixels[train],
        cv2.RANSAC,
        2.5,
        maxIters=10000,
        confidence=0.999,
    )
    if inliers is None or inliers.sum() < 20:
        raise RuntimeError(f"PnP rejected camera group {item['date']}")
    fit_ids = np.flatnonzero(train)[inliers.ravel().astype(bool)]
    ok, rv, tv = cv2.solvePnP(
        points[fit_ids],
        pixels[fit_ids],
        matrix,
        None,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        raise RuntimeError(f"Camera recovery failed in {item['date']}")
    rv, tv = cv2.solvePnPRefineLM(
        points[fit_ids], pixels[fit_ids], matrix, None, rv, tv
    )
    projected = head_camera.project(points, rv, tv, matrix)
    error = np.linalg.norm(projected - pixels, axis=1)
    rotation = cv2.Rodrigues(rv)[0]
    transform = np.eye(4)
    transform[:3, :3] = rotation.T
    transform[:3, 3] = (-rotation.T @ tv).ravel()
    # Save observations so that held-out EPISODES can be evaluated without
    # fitting.
    return {
        "side": item["side"],
        "episode": item["episode"],
        "date": item["date"],
        "split": item["split"],
        "T_world_camera_cv": transform.tolist(),
        "training": head_camera.error_stats(error[fit_ids]),
        "withheld_grid": head_camera.error_stats(error[~train]),
        "world_points_m": points.tolist(),
        "image_points_px": pixels.tolist(),
        "intrinsics": intrinsic,
        "intrinsics_assumption": (
            "Inherited 20261118 factory intrinsics; new export "
            "contains no camera calibration."
        ),
        "association": (
            "Unique nearest dark grid holes within 12 px of "
            "anchored 20261118 labels; P50 grid assumed "
            "stationary."
        ),
    }


def camera_errors(transform: np.ndarray, fit: dict[str, Any]) -> dict[str, Any]:
    """Measure camera reprojection residuals for a fitted transform.

    Args:
        transform: Transform for this operation.
        fit: Fit for this operation.

    Returns:
        Computed result with the existing schema and coordinate conventions.
    """
    transform = np.asarray(transform)
    rotation = transform[:3, :3].T
    rv = cv2.Rodrigues(rotation)[0]
    tv = -rotation @ transform[:3, 3]
    k = fit["intrinsics"]
    matrix = np.array(
        [[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1.0]]
    )
    predicted = head_camera.project(
        np.asarray(fit["world_points_m"]), rv, tv, matrix
    )
    return head_camera.error_stats(
        np.linalg.norm(predicted - fit["image_points_px"], axis=1)
    )


def detect_pins(
    image: np.ndarray, expected: np.ndarray
) -> list[tuple[int, np.ndarray]]:
    """Detect gripper calibration pins near their predicted pixels.

    Args:
        image: Image for this operation.
        expected: Expected for this operation.

    Returns:
        Computed coordinates or samples in the established frame convention.
    """
    gray = np.max(image, axis=2).astype(np.uint8)
    circles = cv2.HoughCircles(
        cv2.GaussianBlur(gray, (5, 5), 1),
        cv2.HOUGH_GRADIENT,
        1,
        20,
        param1=80,
        param2=14,
        minRadius=8,
        maxRadius=20,
    )
    if circles is None:
        return []
    observed = circles[0, :, :2]
    result = []
    used = set()
    for i, prediction in enumerate(expected):
        distance = np.linalg.norm(observed - prediction, axis=1)
        j = int(distance.argmin())
        if distance[j] < 11 and j not in used:
            result.append((i, observed[j]))
            used.add(j)
    return result


def fit_grippers(
    catalog: list[dict[str, Any]],
    model: mujoco.MjModel,
    state: mujoco.MjData,
    metadata: dict[str, Any],
    calibration: dict[str, Any],
) -> dict[str, Any]:
    """Fit jaw motion against the annotated episode pin observations.

    Args:
        catalog: Catalog for this operation.
        model: Compiled MuJoCo scene used for geometry and dynamics.
        state: Mutable MuJoCo state associated with the model.
        metadata: Metadata for this operation.
        calibration: Calibration for this operation.

    Returns:
        Computed result with the existing schema and coordinate conventions.

    Raises:
        RuntimeError: The required task or environment condition is
            unavailable.
    """
    readings = collections.defaultdict(list)
    slope = (
        calibration["gripper"]["left"]["closed"]["drive_rad"]
        - calibration["gripper"]["left"]["open"]["drive_rad"]
    ) / (14 - 84)
    for side in ("left", "right"):
        si = ("left", "right").index(side)
        wrist_key = "right_wrist" if side == "left" else "left_wrist"
        intrinsic = metadata["camera_intrinsics"]["RealSense_" + wrist_key][
            "color"
        ]

        def predicted(drive: object) -> np.ndarray:
            """Predicted.

            Args:
                drive: Drive for this operation.

            Returns:
                Computed coordinates or samples in the established frame
                convention.
            """
            jaws = np.zeros(2)
            jaws[si] = drive
            fit_capture_replay.set_robot(model, state, np.zeros((2, 7)), jaws)
            return fit_capture_replay.gripper_pins(
                model, state, side, intrinsic
            )

        # Cache a dense 1-D projection curve; no repeated whole-scene FK in
        # fitting.
        drives = np.linspace(0.74, 0.905639, 500)
        curves = np.array([predicted(u) for u in drives])

        def curve(drive: object) -> np.ndarray:
            """Curve.

            Args:
                drive: Drive for this operation.

            Returns:
                Computed coordinates or samples in the established frame
                convention.
            """
            return np.array(
                [
                    np.interp(drive, drives, curves[:, i, j])
                    for i in range(4)
                    for j in range(2)
                ]
            ).reshape(4, 2)

        opened = calibration["gripper"][side]["open"]["drive_rad"]
        for item in catalog:
            if item["side"] != side:
                continue
            folder = Path(item["folder"])
            with np.load(folder / "eef_states.npz") as archive:
                eef = archive["state"]
            for frame in item["image_frames"]:
                reading = float(eef[frame, -1])
                prior = opened + slope * (reading - 84)
                image = cv2.imread(str(folder / f"wrist_{frame:06d}.jpg"))
                pins = detect_pins(image, curve(prior))
                if len(pins) < 3:
                    continue
                ids = np.array([p[0] for p in pins])
                observed = np.array([p[1] for p in pins])
                result = optimize.least_squares(
                    lambda u: (curve(u[0])[ids] - observed).ravel(),
                    [prior],
                    bounds=([0.74], [0.905639]),
                    loss="soft_l1",
                    f_scale=2,
                )
                readings[side].append(
                    {
                        "episode": item["episode"],
                        "date": item["date"],
                        "split": item["split"],
                        "frame": frame,
                        "reading": reading,
                        "detected_pin_ids": ids.tolist(),
                        "observed_px": observed.tolist(),
                        "individual_drive_rad": float(result.x[0]),
                        "individual_rmse_px": float(
                            np.sqrt(
                                np.mean(
                                    np.sum(
                                        (curve(result.x[0])[ids] - observed)
                                        ** 2,
                                        axis=1,
                                    )
                                )
                            )
                        ),
                    }
                )
        train = [r for r in readings[side] if r["split"] == "train"]
        if len(train) < 8 or np.ptp([r["reading"] for r in train]) < 40:
            raise RuntimeError(
                f"Insufficient independent open/closed images for {side}"
            )

        def residual(params: np.ndarray) -> np.ndarray:
            """Residual.

            Args:
                params: Params for this operation.

            Returns:
                Computed coordinates or samples in the established frame
                convention.
            """
            return np.concatenate(
                [
                    (
                        curve(params[0] + params[1] * (r["reading"] - 84))[
                            r["detected_pin_ids"]
                        ]
                        - r["observed_px"]
                    ).ravel()
                    for r in train
                ]
            )

        result = optimize.least_squares(
            residual,
            [opened, slope],
            loss="soft_l1",
            f_scale=2,
            bounds=([0.76, -0.0018], [0.83, -0.0005]),
        )
        for r in readings[side]:
            ids = r["detected_pin_ids"]
            after = curve(result.x[0] + result.x[1] * (r["reading"] - 84))
            # Earlier stationary-side mapping was constant; retain as true
            # baseline.
            baseline = (
                opened
                if side == "right"
                else opened + slope * (r["reading"] - 84)
            )
            before = curve(baseline)
            r["before_rmse_px"] = float(
                np.sqrt(
                    np.mean(
                        np.sum((before[ids] - r["observed_px"]) ** 2, axis=1)
                    )
                )
            )
            r["after_rmse_px"] = float(
                np.sqrt(
                    np.mean(
                        np.sum((after[ids] - r["observed_px"]) ** 2, axis=1)
                    )
                )
            )
        mapping = {
            "drive_at_reading_84_rad": float(result.x[0]),
            "slope_rad_per_reading": float(result.x[1]),
            "reading_range": [
                min(r["reading"] for r in train),
                max(r["reading"] for r in train),
            ],
            "assumptions": (
                "Existing wrist extrinsics/intrinsics and visible "
                "CAD bolt-face Z=9.7 mm inherited; automatic Hough "
                "observations only."
            ),
            "scope": (
                "Geometric readback mapping, not commanded force "
                "or identified friction."
            ),
        }
        for split in ("train", "heldout"):
            group = [r for r in readings[side] if r["split"] == split]
            mapping[split] = {
                "images": len(group),
                "episodes": len({r["episode"] for r in group}),
                "before_rmse_px": float(
                    np.sqrt(np.mean([r["before_rmse_px"] ** 2 for r in group]))
                ),
                "after_rmse_px": float(
                    np.sqrt(np.mean([r["after_rmse_px"] ** 2 for r in group]))
                ),
                "closed_images": sum(r["reading"] < 40 for r in group),
            }
        mapping["observations"] = readings[side]
        save(OUT / f"gripper_{side}.json", mapping)
        print(
            side,
            "gripper",
            {k: v for k, v in mapping.items() if k != "observations"},
            flush=True,
        )
    return {
        s: json.loads((OUT / f"gripper_{s}.json").read_text()) for s in readings
    }


def prepare() -> None:
    """Prepare the sampled LeRobot camera and gripper calibrations."""
    OUT.mkdir(exist_ok=True)
    catalog = [load_sample(item) for item in sample_catalog()]
    save(OUT / "sample_manifest.json", catalog)
    metadata = json.loads((RAW / "meta/session_meta.json").read_text())
    calibration = json.loads((ORIGINAL / "calibration.json").read_text())
    labels = json.loads(
        (
            ROOT
            / ("calibration/head_20261118_143128/grid_correspondences.json")
        ).read_text()
    )
    camera_fits = [
        camera_fit(
            item,
            metadata["camera_intrinsics"]["RealSense_head"]["color"],
            labels,
        )
        for item in catalog
    ]
    oldtree = ET.parse(MODEL)
    oldcamera = next(
        c
        for c in oldtree.getroot().iter("camera")
        if c.get("name") == "head_d435"
    )
    oldpose = head_camera.camera_cv_transform(oldcamera)
    for fit in camera_fits:
        fit["inherited_camera_error"] = camera_errors(oldpose, fit)
    for side in ("left", "right"):
        for date in sorted({i["date"] for i in catalog if i["side"] == side}):
            train = next(
                f
                for f in camera_fits
                if f["side"] == side
                and f["date"] == date
                and f["split"] == "train"
            )
            test = next(
                f
                for f in camera_fits
                if f["side"] == side
                and f["date"] == date
                and f["split"] == "heldout"
            )
            test["heldout_episode_using_training_camera"] = camera_errors(
                train["T_world_camera_cv"], test
            )
            target = OUT / f"model_{side}_{date}.xml"
            tree = ET.parse(MODEL)
            newpose = np.array(train["T_world_camera_cv"])
            head_camera.sync_head_visuals(
                oldtree.getroot(), tree.getroot(), newpose
            )
            for camera in tree.getroot().iter("camera"):
                if camera.get("name") == "head_d435":
                    camera.attrib.update(
                        head_camera.camera_attributes(
                            newpose, train["intrinsics"], oldcamera
                        )
                    )
                elif camera.get("name") == "head_depth":
                    # Preserve inherited rigid RGB/depth relation; depth
                    # itself unvalidated.
                    moved = (
                        newpose
                        @ np.linalg.inv(oldpose)
                        @ head_camera.camera_cv_transform(camera)
                    )
                    q = spatial_transform.Rotation.from_matrix(
                        moved[:3, :3] @ head_camera.CV_TO_MJ
                    ).as_quat()[[3, 0, 1, 2]]
                    camera.set("pos", " ".join(map(str, moved[:3, 3])))
                    camera.set("quat", " ".join(map(str, q)))
            tree.write(target, encoding="utf-8", xml_declaration=True)
            print(
                side,
                date,
                "head heldout",
                test["heldout_episode_using_training_camera"],
                flush=True,
            )
    save(OUT / "camera_validation.json", camera_fits)
    model = assets_viewer.load_preview(MODEL, False)
    mappings = fit_grippers(
        catalog, model, mujoco.MjData(model), metadata, calibration
    )
    save(
        OUT / "summary.json",
        {
            "sampled_episodes": len(catalog),
            "sampled_frames": sum(x["frames"] for x in catalog),
            "grippers": {
                s: {k: v for k, v in m.items() if k != "observations"}
                for s, m in mappings.items()
            },
            "cameras": [
                {
                    k: f[k]
                    for k in (
                        "side",
                        "date",
                        "episode",
                        "split",
                        "withheld_grid",
                        "inherited_camera_error",
                        *(
                            ["heldout_episode_using_training_camera"]
                            if f["split"] == "heldout"
                            else []
                        ),
                    )
                }
                for f in camera_fits
            ],
            "task_success_verified": False,
            "limitations": [
                (
                    "EEF-only export does not determine the real 7-DOF "
                    "arm posture."
                ),
                (
                    "Camera fits inherit factory intrinsics and a "
                    "stationary, anchored P50 tabletop."
                ),
                (
                    "Later camera mounts are stored separately; "
                    "original 20261118 calibration is unchanged."
                ),
                (
                    "Gripper readback/image calibration does not "
                    "identify actuator force, friction or USB rigidity."
                ),
                (
                    "No independent USB 6D trajectories or insertion/"
                    "extraction success metric is available."
                ),
            ],
        },
    )


def solve_ik(item: dict[str, Any]) -> None:
    """Continuous damped least-squares IK; the redundant posture is a.

    hypothesis.

    Args:
        item: Episode catalog entry with recorded data and output locations.

    Raises:
        RuntimeError: The required task or environment condition is
            unavailable.
    """
    folder = Path(item["folder"])
    source_model = OUT / f"model_{item['side']}_{item['date']}.xml"
    model = assets_viewer.load_preview(source_model, False)
    data = mujoco.MjData(model)
    with np.load(folder / "eef_states.npz") as archive:
        eef, times = archive["state"], archive["time"]
    with np.load(ORIGINAL / "reference.npz") as archive:
        seed = archive["qpos"][0].copy()
        seed_jaw = archive["jaw"][0].copy()
    fit_capture_replay.set_robot(model, data, seed, seed_jaw)
    side = item["side"]
    si = ("left", "right").index(side)
    joint = np.array(
        [
            mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_joint_{i + 1}"
            )
            for i in range(7)
        ]
    )
    qp = model.jnt_qposadr[joint]
    dof = model.jnt_dofadr[joint]
    site = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_SITE, side + "_recorded_tcp"
    )
    base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, side + "_base")
    rotation = data.xmat[base].reshape(3, 3).copy()
    origin = data.xpos[base].copy()
    world_positions = eef[:, :3] @ rotation.T + origin
    # Verified against the original raw CSV quaternions; singular Euler values
    # are converted to rotation matrices before solving or interpolating.
    world_rotations = (
        rotation
        @ spatial_transform.Rotation.from_euler("xyz", eef[:, 3:6]).as_matrix()
    )
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros_like(jacp)
    q = np.repeat(seed[None], len(eef), axis=0)
    errors = []
    limits = model.jnt_range[joint]
    for frame, (position, target_rotation) in enumerate(
        zip(world_positions, world_rotations)
    ):
        for iteration in range(150 if frame == 0 else 40):
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            ep = position - data.site_xpos[site]
            er = spatial_transform.Rotation.from_matrix(
                target_rotation @ data.site_xmat[site].reshape(3, 3).T
            ).as_rotvec()
            if np.linalg.norm(ep) < 2e-6 and np.linalg.norm(er) < 2e-5:
                break
            mujoco.mj_jacSite(model, data, jacp, jacr, site)
            jac = np.vstack([jacp[:, dof], 0.15 * jacr[:, dof]])
            error = np.r_[ep, 0.15 * er]
            delta = jac.T @ np.linalg.solve(
                jac @ jac.T + 1e-7 * np.eye(6), error
            )
            norm = np.max(np.abs(delta))
            if norm > 0.1:
                delta *= 0.1 / norm
            data.qpos[qp] = np.clip(
                data.qpos[qp] + delta, limits[:, 0] + 1e-5, limits[:, 1] - 1e-5
            )
        mujoco.mj_kinematics(model, data)
        ep = position - data.site_xpos[site]
        er = spatial_transform.Rotation.from_matrix(
            target_rotation @ data.site_xmat[site].reshape(3, 3).T
        ).as_rotvec()
        errors.append(
            [np.linalg.norm(ep) * 1000, np.degrees(np.linalg.norm(er))]
        )
        q[frame, si] = data.qpos[qp]
    errors = np.array(errors)
    if errors[:, 0].max() > 0.1 or errors[:, 1].max() > 0.05:
        raise RuntimeError(
            (
                ("IK failed for ")
                + format(side, "")
                + (" ep")
                + format(item["episode"], "")
                + (": max ")
                + format(errors.max(axis=0), "")
            )
        )
    mapping = json.loads((OUT / f"gripper_{side}.json").read_text())
    jaws = np.repeat(seed_jaw[None], len(eef), axis=0)
    jaws[:, si] = np.clip(
        mapping["drive_at_reading_84_rad"]
        + mapping["slope_rad_per_reading"] * (eef[:, -1] - 84),
        0.74,
        0.905639,
    )
    np.savez_compressed(
        folder / "reference.npz",
        time=times,
        qpos=q,
        qvel=np.gradient(q, times, axis=0),
        jaw=jaws,
        jaw_velocity=np.gradient(jaws, times, axis=0),
        eef_state=eef,
    )
    save(
        folder / "ik_report.json",
        {
            "side": side,
            "episode": item["episode"],
            "frames": len(eef),
            "tcp_position_rmse_mm": float(np.sqrt(np.mean(errors[:, 0] ** 2))),
            "tcp_position_max_mm": float(errors[:, 0].max()),
            "tcp_orientation_max_deg": float(errors[:, 1].max()),
            "max_joint_step_deg": float(
                np.degrees(np.abs(np.diff(q[:, si], axis=0))).max()
            ),
            "max_joint_velocity_rad_s": float(
                np.abs(np.gradient(q[:, si], times, axis=0)).max()
            ),
            "state_sha256": item["state_sha256"],
            "qpos_origin": (
                "Continuous IK from measured EEF; real redundant "
                "joint posture is unavailable."
            ),
            "orientation_convention": (
                "extrinsic xyz radians, verified against 20261118 "
                "raw quaternions; later export inherits this "
                "convention."
            ),
            "task_success_verified": False,
        },
    )
    (folder / "model.xml").write_bytes(source_model.read_bytes())
    print(
        side,
        item["episode"],
        "IK max errors mm/deg",
        errors.max(axis=0),
        flush=True,
    )


def compute_episode(item: dict[str, Any]) -> dict[str, Any]:
    """Run motor driven replay for one prepared LeRobot episode.

    Args:
        item: Episode catalog entry with recorded data and output locations.

    Returns:
        Computed result with the existing schema and coordinate conventions.
    """
    folder = Path(item["folder"])
    # An explicit recompute must use the current calibration, not an old IK
    # cache.
    solve_ik(item)
    context = replay_capture.ReplayPaths(folder, folder / "model.xml")
    with np.load(folder / "reference.npz") as archive:
        reference = {k: archive[k] for k in archive.files}
    import types

    physics = types.SimpleNamespace(
        physics_scope="tracking",
        object_contacts="frozen",
        controller="velocity-feedforward",
        duration=None,
    )
    replay_capture.compute(physics, reference, context=context)
    with np.load(folder / "simulated.npz") as archive:
        actual = archive["tcp_base"][:, ("left", "right").index(item["side"])]
    error = (
        np.linalg.norm(actual - reference["eef_state"][:, :3], axis=1) * 1000
    )
    report = json.loads((folder / "simulated_report.json").read_text())
    report.update(
        {
            "eef_tracking_rmse_mm": float(np.sqrt(np.mean(error**2))),
            "eef_tracking_p95_mm": float(np.percentile(error, 95)),
            "reference_origin": (
                "LeRobot measured EEF -> inferred redundant IK -> "
                "joint reference."
            ),
            "joint_tracking_is_against_inferred_posture": True,
            "state_sha256": item["state_sha256"],
            "side": item["side"],
            "episode": item["episode"],
            "gripper_commands": None,
        }
    )
    save(folder / "simulated_report.json", report)
    print(
        item["side"],
        item["episode"],
        "EEF tracking RMSE mm",
        report["eef_tracking_rmse_mm"],
        flush=True,
    )
    return report


def main(argv: Sequence[str] | None = None) -> int:
    """Run the module command line interface.

    Args:
        argv: Command arguments; None reads the process command line.

    Returns:
        Process exit status; zero indicates success.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--side", choices=("left", "right"), default="left")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--ik", action="store_true")
    parser.add_argument("--compute", action="store_true")
    parser.add_argument(
        "--validate-heldout",
        action="store_true",
        help=(
            "Run continuous IK and complete motor-driven "
            "replay for all withheld episodes"
        ),
    )
    parser.add_argument("--view", action="store_true")
    parser.add_argument(
        "--camera",
        choices=("free", "head", "left-wrist", "right-wrist"),
        default="free",
    )
    parser.add_argument(
        "--renderer", choices=("auto", "gpu", "software"), default="gpu"
    )
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--speed", type=float, default=1.0)
    args = parser.parse_args(argv)
    if args.prepare:
        prepare()
    if args.validate_heldout:
        catalog = json.loads((OUT / "sample_manifest.json").read_text())
        reports = []
        for item in catalog:
            if item["split"] == "heldout":
                reports.append(compute_episode(item))
                save(OUT / "heldout_physics.json", reports)
        return 0
    if not any((args.ik, args.compute, args.view)):
        return 0
    if args.speed <= 0:
        parser.error("--speed must be positive")
    catalog = json.loads((OUT / "sample_manifest.json").read_text())
    found = [
        x
        for x in catalog
        if x["side"] == args.side and x["episode"] == args.episode
    ]
    if not found:
        parser.error(
            ("Episode not in sampled manifest; select a prepared episode.")
        )
    item = found[0]
    folder = Path(item["folder"])
    if args.compute:
        compute_episode(item)
    elif args.ik or not (folder / "reference.npz").exists():
        solve_ik(item)
    context = replay_capture.ReplayPaths(folder, folder / "model.xml")
    with np.load(folder / "reference.npz") as archive:
        reference = {k: archive[k] for k in archive.files}
    if args.view:
        args.source = (
            "simulated" if (folder / "simulated.npz").exists() else "measured"
        )
        print(
            (
                ("LeRobot ")
                + format(args.side, "")
                + (" episode ")
                + format(args.episode, "")
                + (
                    ": inferred redundant IK; USB contacts disabled "
                    "and task outcome unverified."
                )
            ),
            flush=True,
        )
        replay_capture.view(args, reference, context=context)

    return 0


if __name__ == "__main__":
    sys.exit(main())
