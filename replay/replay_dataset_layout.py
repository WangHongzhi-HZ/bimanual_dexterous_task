#!/home/ym-gpu-3/miniforge3/bin/python
"""Register episode layouts and reconstruct appearance replay."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable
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
OUT = ROOT / "replay/dataset_layout"
MULTI = ROOT / "replay/multi_episode"


def save(path: Path, value: object) -> None:
    """Write a JSON result while preserving the existing output schema.

    Args:
        path: Input or output path for this operation.
        value: Value for this operation.
    """
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def archive(path: Path) -> dict[str, np.ndarray]:
    """Load all arrays from a NumPy archive before closing the file.

    Args:
        path: Input or output path for this operation.

    Returns:
        Computed result with the existing schema and coordinate conventions.
    """
    with np.load(path) as a:
        return {k: a[k] for k in a.files}


def element_pose(element: ET.Element) -> np.ndarray:
    """Read a homogeneous transform from a MuJoCo XML element.

    Args:
        element: XML element containing a rigid pose.

    Returns:
        Computed coordinates or samples in the established frame convention.
    """
    q = np.fromstring(element.get("quat", "1 0 0 0"), sep=" ")
    return fit_capture_replay.transform(
        spatial_transform.Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix(),
        np.fromstring(element.get("pos", "0 0 0"), sep=" "),
    )


def write_pose(element: ET.Element, pose: np.ndarray) -> None:
    """Store a homogeneous transform as XML position and quaternion.

    Args:
        element: Element for this operation.
        pose: Pose for this operation.
    """
    element.set("pos", " ".join(f"{v:.17g}" for v in pose[:3, 3]))
    q = spatial_transform.Rotation.from_matrix(pose[:3, :3]).as_quat()[
        [3, 0, 1, 2]
    ]
    element.set("quat", " ".join(f"{v:.17g}" for v in q))


def camera(root: ET.Element) -> Callable[[np.ndarray], np.ndarray]:
    """Create the registered scene camera projection function.

    Args:
        root: Root for this operation.

    Returns:
        Computed result with the existing schema and coordinate conventions.
    """
    c = next(c for c in root.iter("camera") if c.get("name") == "head_d435")
    pose = head_camera.camera_cv_transform(c)
    focal = np.fromstring(c.get("focalpixel"), sep=" ")
    principal = np.fromstring(c.get("principalpixel"), sep=" ")
    width, height = np.fromstring(c.get("resolution"), sep=" ")
    k = np.array(
        [
            [focal[0], 0, (width - 1) / 2 - principal[0]],
            [0, focal[1], principal[1] + (height - 1) / 2],
            [0, 0, 1.0],
        ]
    )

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
        pixels = local @ k.T
        return pixels[:, :2] / pixels[:, 2:]

    return project


def extract_images(
    item: dict[str, Any], out: Path, reference: dict[str, Any]
) -> None:
    """Extract the selected episode images for layout registration.

    Args:
        item: Episode catalog entry with recorded data and output locations.
        out: Out for this operation.
        reference: Measured or reconstructed arrays indexed by their schema
            keys.
    """
    n = len(reference["time"])
    closed = np.flatnonzero(reference["eef_state"][:, -1] < 40)
    frames = set(range(0, n, 5)) | {n - 1, int(closed[0]), int(closed[-1])}
    rgb = out / "rgb"
    rgb.mkdir(exist_ok=True)
    missing = {
        i
        for i in frames
        if not (rgb / f"head_{i:06d}.jpg").exists()
        or (i % 15 == 0 and not (rgb / f"wrist_{i:06d}.jpg").exists())
    }
    if not missing:
        return
    side = item["side"]
    episode = item["episode"]
    source = (
        Path("/mnt/nas/datasets/lerobot")
        / f"variety_rgb_{side}_eef"
        / (
            ("data/chunk-")
            + format(episode // 1000, "03d")
            + ("/episode_")
            + format(episode, "06d")
            + (".parquet")
        )
    )
    print("Extracting", side, episode, "RGB samples", len(missing), flush=True)
    offset = 0
    for batch in pq.ParquetFile(source).iter_batches(
        batch_size=64, columns=["image", "wrist_image"]
    ):
        for i in sorted(missing):
            if not offset <= i < offset + len(batch):
                continue
            for col, prefix in (("image", "head"), ("wrist_image", "wrist")):
                if (
                    prefix == "wrist"
                    and i % 15
                    and i not in (closed[0], closed[-1])
                ):
                    continue
                row = batch.column(batch.schema.get_field_index(col))[
                    i - offset
                ].as_py()
                image = cv2.imdecode(np.frombuffer(row["bytes"], np.uint8), 1)
                cv2.imwrite(str(rgb / f"{prefix}_{i:06d}.jpg"), image)
        offset += len(batch)


def refine_screws(image: np.ndarray, annotations: dict[str, Any]) -> np.ndarray:
    """Refine annotated screw centers against the recorded pixels.

    Args:
        image: Image for this operation.
        annotations: Annotations for this operation.

    Returns:
        Computed coordinates or samples in the established frame convention.
    """
    gray = np.max(image, axis=2).astype(np.uint8)
    circles = cv2.HoughCircles(
        cv2.GaussianBlur(gray, (5, 5), 1),
        cv2.HOUGH_GRADIENT,
        1,
        12,
        param1=60,
        param2=12,
        minRadius=5,
        maxRadius=13,
    )
    circles = np.empty((0, 2)) if circles is None else circles[0, :, :2]
    observed = []
    for annotation in annotations:
        if annotation is None:
            observed.append(None)
            continue
        d = np.linalg.norm(circles - annotation, axis=1)
        point = (
            circles[d.argmin()]
            if len(d) and d.min() < 3
            else np.array(annotation)
        )
        observed.append(point.tolist())
    return observed


def fit_tray(
    root: ET.Element,
    name: str,
    observed: np.ndarray,
    local_screws: np.ndarray,
    project: Callable[[np.ndarray], np.ndarray],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit a tray pose to its observed screw pixel coordinates.

    Args:
        root: Root for this operation.
        name: Name for this operation.
        observed: Observed for this operation.
        local_screws: Local screws for this operation.
        project: Project for this operation.

    Returns:
        Computed result with the existing schema and coordinate conventions.

    Raises:
        RuntimeError: The required task or environment condition is
            unavailable.
    """
    ids = [i for i, p in enumerate(observed) if p is not None]
    train = ids[:3]
    pixels = np.array([observed[i] for i in ids])
    points = np.array(local_screws)
    original = next(
        g for g in root.iter("geom") if g.get("name") == f"visual_{name}_tray"
    )
    old = element_pose(original)

    def pose(params: np.ndarray) -> np.ndarray:
        """Pose.

        Args:
            params: Params for this operation.

        Returns:
            Computed coordinates or samples in the established frame
            convention.
        """
        return fit_capture_replay.transform(
            spatial_transform.Rotation.from_euler("z", params[2]).as_matrix(),
            [params[0], params[1], old[2, 3]],
        )

    def predictions(params: np.ndarray, chosen: np.ndarray) -> np.ndarray:
        """Predictions.

        Args:
            params: Params for this operation.
            chosen: Chosen for this operation.

        Returns:
            Computed coordinates or samples in the established frame
            convention.
        """
        p = pose(params)
        return project(
            points[chosen] @ p[:3, :3].T + p[:3, 3] - [0, 0, old[2, 3]]
        )

    # Screw coordinates already include the original table datum.
    target = np.array([observed[i] for i in train])
    initial = [
        old[0, 3],
        old[1, 3],
        spatial_transform.Rotation.from_matrix(old[:3, :3]).as_euler("xyz")[2],
    ]
    fit = optimize.least_squares(
        lambda p: (predictions(p, train) - target).ravel(),
        initial,
        bounds=([-0.4, -0.2, -0.3], [0.4, 0.3, 0.3]),
        xtol=1e-12,
        ftol=1e-12,
        gtol=1e-12,
    )
    new = pose(fit.x)
    delta = new @ np.linalg.inv(old)
    body = next(b for b in root.iter("body") if b.get("name") == name)
    write_pose(body, delta @ element_pose(body))
    for geom in root.iter("geom"):
        if geom.get("name", "").startswith("visual_" + name):
            write_pose(geom, delta @ element_pose(geom))
    before = predictions(initial, ids)
    after = predictions(fit.x, ids)
    report = {
        "position_world_m": new[:3, 3].tolist(),
        "yaw_rad": float(fit.x[2]),
        "observed_screws_px": observed,
        "training_screw_ids": train,
        "before_rmse_px": float(
            np.sqrt(np.mean(np.sum((before - pixels) ** 2, axis=1)))
        ),
        "after_rmse_px": float(
            np.sqrt(np.mean(np.sum((after - pixels) ** 2, axis=1)))
        ),
        "max_error_px": float(np.linalg.norm(after - pixels, axis=1).max()),
        "heldout_screw_error_px": float(np.linalg.norm(after[-1] - pixels[-1]))
        if len(ids) > 3
        else None,
        "T_world_tray": new.tolist(),
        "T_new_world_old_world": delta.tolist(),
    }
    if report["after_rmse_px"] > 5:
        raise RuntimeError(f"{name} tray fit rejected: {report}")
    return new, report


def slot_pose(tray: np.ndarray, slot: Sequence[int]) -> np.ndarray:
    """Compute a tray slot pose from its row and column indices.

    Args:
        tray: Tray for this operation.
        slot: Tray row and column indices.

    Returns:
        Computed coordinates or samples in the established frame convention.
    """
    row, col = slot
    # Existing CAD slot floor: 1.831317 mm above the workbench world datum.
    local = np.array([-0.051 + 0.034 * col, 0.05 - 0.05 * row, 0.0214])
    return tray @ fit_capture_replay.transform(np.eye(3), local)


def seated_usb(
    project: Callable[[np.ndarray], np.ndarray], top_pixel: np.ndarray
) -> tuple[np.ndarray, dict[str, Any]]:
    """Reconstruct the seated USB position from its observed top pixel.

    Args:
        project: Project for this operation.
        top_pixel: Top pixel for this operation.

    Returns:
        Computed coordinates or samples in the established frame convention.
    """
    # The socket fixes XY/yaw. Infer seated height from the visible top in RGB.
    xy = np.array([0.015, -0.05])
    fit = optimize.least_squares(
        lambda z: project([[xy[0], xy[1], z[0] + 0.0195]])[0] - top_pixel,
        [0.0404],
        bounds=([0.034], [0.046]),
    )
    return fit_capture_replay.transform(np.eye(3), [xy[0], xy[1], fit.x[0]]), {
        "position_world_m": [float(xy[0]), float(xy[1]), float(fit.x[0])],
        "top_annotation_px": top_pixel,
        "top_reprojection_error_px": float(np.linalg.norm(fit.fun)),
        "scope": (
            "Upright socket-centred RGB height estimate; "
            "hidden seating is inferred, not a depth/force "
            "measurement."
        ),
    }


def smooth(value: np.ndarray | float) -> np.ndarray | float:
    """Interpolate the existing motion profile without changing timing.

    Args:
        value: Value for this operation.

    Returns:
        Computed result with the existing schema and coordinate conventions.
    """
    x = np.clip(value, 0, 1)
    return x * x * (3 - 2 * x)


def update_indicator(out: Path) -> np.ndarray:
    """Recover the clipped white core's green/blue halo from recorded.

    images.

    Args:
        out: Out for this operation.

    Raises:
        RuntimeError: The required task or environment condition is
            unavailable.

    Returns:
        Encoded detector lamp state for each recorded frame.
    """
    trace = archive(out / "dataset_layout.npz")
    frames = []
    raw = []
    measurements = []
    for path in sorted((out / "rgb").glob("head_*.jpg")):
        frame = int(path.stem.split("_")[-1])
        image = cv2.imread(str(path))
        hsv = cv2.cvtColor(image[535:590, 650:710], cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        green = int(((h >= 35) & (h < 90) & (s > 80) & (v > 100)).sum())
        blue = int(((h >= 90) & (h < 130) & (s > 80) & (v > 100)).sum())
        value = (
            2
            if blue > 150 and blue > 1.5 * green
            else 1
            if green > 120 and green > 1.3 * blue
            else 0
        )
        frames.append(frame)
        raw.append(value)
        measurements.append(
            {
                "frame": frame,
                "green_halo_pixels": green,
                "blue_halo_pixels": blue,
                "raw_state": value,
            }
        )
    if not frames or frames[0] != 0:
        raise RuntimeError(
            ("Recorded head images are required to synchronize the indicator.")
        )
    stable = np.array(raw, dtype=np.uint8)
    # Reject a single sampled colour glitch; backdate a confirmed change to its
    # first observation instead of adding a synthetic detector delay.
    i = 0
    while i < len(raw):
        j = i + 1
        while j < len(raw) and raw[j] == raw[i]:
            j += 1
        if j - i < 2 and i:
            stable[i:j] = stable[i - 1]
        i = j
    slots = (
        np.searchsorted(frames, np.arange(len(trace["time"])), side="right") - 1
    )
    states = stable[slots]
    changes = np.r_[0, np.flatnonzero(np.diff(states.astype(int))) + 1]
    names = {0: "off", 1: "green", 2: "blue"}
    events = [
        {
            "frame": int(f),
            "time_s": float(trace["time"][f]),
            "state": names[int(states[f])],
        }
        for f in changes
    ]
    trace["detector_indicator"] = states
    trace["detector_green"] = states == 1
    np.savez_compressed(out / "dataset_layout.npz", **trace)
    report = {
        "state_codes": {"off": 0, "green": 1, "blue": 2},
        "events": events,
        "rgb_roi_xyxy": [650, 535, 710, 590],
        "source": (
            "Recorded head RGB status-panel halo; colour is "
            "clipped in the white central core."
        ),
        "sampling_time_uncertainty_s": 5 / 30,
        "initial_state": (
            "Preserve the recorded initial lamp state, "
            "including an earlier result that may remain "
            "latched."
        ),
        "scope": (
            "Recorded visual detector state, not an "
            "independent simulated electrical/contact success "
            "signal."
        ),
        "measurements": measurements,
    }
    save(out / "detector_indicator.json", report)
    layout = json.loads((out / "layout_report.json").read_text())
    layout["detector_indicator"] = {
        k: v for k, v in report.items() if k != "measurements"
    }
    save(out / "layout_report.json", layout)
    print(out.name, "detector indicator", events, flush=True)
    return states


def object_trajectory(
    reference: dict[str, Any],
    root: ET.Element,
    item: dict[str, Any],
    initial: np.ndarray,
    final: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Reconstruct the annotated USB trajectory between task keyframes.

    Args:
        reference: Measured or reconstructed arrays indexed by their schema
            keys.
        root: Root for this operation.
        item: Episode catalog entry with recorded data and output locations.
        initial: Initial for this operation.
        final: Final for this operation.

    Returns:
        Computed result with the existing schema and coordinate conventions.

    Raises:
        RuntimeError: The required task or environment condition is
            unavailable.
    """
    side = item["side"]
    eef = reference["eef_state"]
    times = reference["time"]
    base = next(b for b in root.iter("body") if b.get("name") == side + "_base")
    base_pose = element_pose(base)
    tcp = np.repeat(np.eye(4)[None], len(times), axis=0)
    tcp[:, :3, :3] = (
        base_pose[:3, :3]
        @ spatial_transform.Rotation.from_euler("xyz", eef[:, 3:6]).as_matrix()
    )
    tcp[:, :3, 3] = eef[:, :3] @ base_pose[:3, :3].T + base_pose[:3, 3]
    closed = np.flatnonzero(eef[:, -1] < 40)
    attach, release = int(closed[0]), int(closed[-1] + 1)
    if release >= len(times):
        raise RuntimeError("No release phase in this episode.")
    relative = np.linalg.inv(tcp[attach]) @ initial
    carried = tcp @ relative
    delta = final[:3, 3] - carried[release, :3, 3]
    error = float(np.linalg.norm(delta))
    if error > 0.025:
        raise RuntimeError(
            (
                ("Object endpoint mismatch ")
                + format(error * 1000, ".1f")
                + (" mm is too large to bridge as occluded terminal motion.")
            )
        )
    distance = np.linalg.norm(carried[:, :3, 3] - final[:3, 3], axis=1)
    near = np.flatnonzero(
        (np.arange(len(times)) > attach + 0.55 * (release - attach))
        & (np.arange(len(times)) < release)
        & (distance < 0.035)
    )
    blend_start = int(near[0]) if len(near) else max(attach, release - 60)
    poses = np.repeat(initial[None], len(times), axis=0)
    poses[attach : release + 1] = carried[attach : release + 1]
    for i in range(blend_start, release + 1):
        weight = smooth(
            (times[i] - times[blend_start])
            / (times[release] - times[blend_start])
        )
        poses[i, :3, 3] += weight * delta
        poses[i, :3, :3] = spatial_transform.Slerp(
            [0, 1],
            spatial_transform.Rotation.from_matrix(
                np.array([carried[i, :3, :3], final[:3, :3]])
            ),
        )([weight]).as_matrix()[0]
    poses[release:] = final
    return poses, {
        "attach_frame": attach,
        "attach_time_s": float(times[attach]),
        "release_frame": release,
        "release_time_s": float(times[release]),
        "T_recorded_tcp_usb_at_pick": relative.tolist(),
        "terminal_correction_start_frame": blend_start,
        "terminal_position_correction_m": delta.tolist(),
        "terminal_position_correction_mm": error * 1000,
        "source": (
            "Measured EEF and gripper readback, "
            "image-registered initial/final slot poses."
        ),
        "occlusion_reconstruction": (
            "Rigid relative grip during transport; "
            "endpoint-constrained smooth correction during the "
            "occluded terminal approach."
        ),
        "not_an_independent_object_trajectory": True,
        "physics_contact_success_verified": False,
    }


def prepare(item: dict[str, Any], annotations: dict[str, Any]) -> None:
    """Prepare image registered tray and USB replay for an episode.

    Args:
        item: Episode catalog entry with recorded data and output locations.
        annotations: Annotations for this operation.

    Raises:
        RuntimeError: The required task or environment condition is
            unavailable.
    """
    name = f"{item['side']}_{item['episode']:06d}"
    source = MULTI / name
    out = OUT / name
    out.mkdir(exist_ok=True)
    reference = archive(source / "reference.npz")
    robot = archive(source / "simulated.npz")
    extract_images(item, out, reference)
    tree = ET.parse(source / "model.xml")
    root = tree.getroot()
    project = camera(root)
    first = cv2.imread(str(out / "rgb/head_000000.jpg"))
    trays = {}
    reports = {}
    for fixture in ("source", "output"):
        observed = refine_screws(first, item[fixture + "_screws_px"])
        trays[fixture], reports[fixture] = fit_tray(
            root, fixture, observed, annotations["tray_screw_local_m"], project
        )
    active_source = item["active_initial_fixture"]
    active_destination = item["active_final_fixture"]
    seated, seat_report = seated_usb(
        project,
        item.get(
            "active_initial_usb_top_px", item.get("active_final_usb_top_px")
        ),
    )
    initial = (
        seated
        if active_source == "tester"
        else slot_pose(trays[active_source], item["active_initial_slot"])
    )
    final = (
        seated
        if active_destination == "tester"
        else slot_pose(trays[active_destination], item["active_final_slot"])
    )
    active, trajectory_report = object_trajectory(
        reference, root, item, initial, final
    )
    poses = [initial]
    placements = [
        {
            "body": "usb_0",
            "fixture": active_source,
            "slot": item.get("active_initial_slot"),
            "active": True,
        }
    ]
    for fixture in ("source", "output"):
        for slot in item[fixture + "_occupied_slots"]:
            if fixture == active_source and slot == item.get(
                "active_initial_slot"
            ):
                continue
            poses.append(slot_pose(trays[fixture], slot))
            placements.append(
                {
                    "body": f"usb_{len(poses) - 1}",
                    "fixture": fixture,
                    "slot": slot,
                    "active": False,
                    "visibility": "occluded_inferred"
                    if any(
                        o["fixture"] == fixture and o["slot"] == slot
                        for o in item["occluded_initial_slots"]
                    )
                    else "visible_in_head_or_nearby_frames",
                }
            )
    if len(poses) != 12:
        raise RuntimeError(f"Unexpected USB count {len(poses)}")
    for placement, pose in zip(placements, poses):
        placement["position_world_m"] = pose[:3, 3].tolist()
        placement["quaternion_wxyz"] = (
            spatial_transform.Rotation.from_matrix(pose[:3, :3])
            .as_quat()[[3, 0, 1, 2]]
            .tolist()
        )
    for i, pose in enumerate(poses):
        body = next(
            b
            for b in root.iter("body")
            if b.get("name") == (("usb_") + format(i, ""))
        )
        write_pose(body, pose)
    tree.write(out / "model.xml", encoding="utf-8", xml_declaration=True)
    model = assets_viewer.load_preview(out / "model.xml", False)
    q = robot["qpos_all"].copy()
    if q.shape[1] != model.nq:
        raise RuntimeError(
            "Robot replay does not match the derived layout model."
        )
    usb_dofs = []
    for i, pose in enumerate(poses):
        joint = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, f"usb_{i}_free"
        )
        address = model.jnt_qposadr[joint]
        usb_dofs.extend(
            range(model.jnt_dofadr[joint], model.jnt_dofadr[joint] + 6)
        )
        object_pose = (
            active if i == 0 else np.repeat(pose[None], len(q), axis=0)
        )
        q[:, address : address + 3] = object_pose[:, :3, 3]
        quat = spatial_transform.Rotation.from_matrix(
            object_pose[:, :3, :3]
        ).as_quat()[:, [3, 0, 1, 2]]
        for frame in range(1, len(quat)):
            if quat[frame - 1] @ quat[frame] < 0:
                quat[frame] *= -1
        q[:, address + 3 : address + 7] = quat
    velocity = robot["qvel_all"].copy()
    for frame in range(len(q) - 1):
        difference = np.zeros(model.nv)
        mujoco.mj_differentiatePos(
            model,
            difference,
            robot["time"][frame + 1] - robot["time"][frame],
            q[frame],
            q[frame + 1],
        )
        velocity[frame, usb_dofs] = difference[usb_dofs]
    velocity[-1, usb_dofs] = velocity[-2, usb_dofs]
    np.savez_compressed(
        out / "dataset_layout.npz",
        time=robot["time"],
        qpos_all=q,
        qvel_all=velocity,
        active_usb_world=active,
        robot_state_source=str(source / "simulated.npz"),
    )
    np.savez_compressed(out / "reference.npz", **reference)
    overlay = first.copy()
    for fixture, report in reports.items():
        tray = trays[fixture]
        pts = np.array(annotations["tray_screw_local_m"])
        pts[:, 2] -= tray[2, 3]
        projected = project(pts @ tray[:3, :3].T + tray[:3, 3])
        for i, p in enumerate(projected):
            cv2.drawMarker(
                overlay,
                tuple(np.rint(p).astype(int)),
                (0, 255, 0),
                cv2.MARKER_CROSS,
                14,
                2,
            )
            observed = report["observed_screws_px"][i]
            if observed is not None:
                cv2.circle(
                    overlay,
                    tuple(np.rint(observed).astype(int)),
                    7,
                    (0, 255, 255),
                    1,
                )
    for placement, pose in zip(placements, poses):
        point = project([pose[:3, 3] + [0, 0, 0.0195]])[0]
        x, y = np.rint(point).astype(int)
        cv2.circle(overlay, (x, y), 6, (255, 220, 0), 2)
        cv2.putText(
            overlay,
            placement["body"],
            (x + 7, y - 5),
            0,
            0.38,
            (255, 220, 0),
            1,
        )
    cv2.imwrite(str(out / "initial_layout_annotations.jpg"), overlay)
    report = {
        "side": item["side"],
        "episode": item["episode"],
        "frames": len(q),
        "duration_s": float(reference["time"][-1]),
        "source_robot_trace": str(source / "simulated.npz"),
        "model_sha256": hashlib.sha256(
            (out / "model.xml").read_bytes()
        ).hexdigest(),
        "annotation_sha256": hashlib.sha256(
            (OUT / "annotations.json").read_bytes()
        ).hexdigest(),
        "tray_fits": reports,
        "usb_placements": placements,
        "seated_usb": seat_report,
        "active_initial_pose": initial.tolist(),
        "active_final_pose": final.tolist(),
        "active_object_reconstruction": trajectory_report,
        "uncertain_occupancy": item["occluded_initial_slots"],
        "replay_kind": (
            "Dataset-conditioned pose replay; robot trace is "
            "previously computed motor tracking, USB motion is "
            "inferred kinematically."
        ),
        "object_contact_dynamics_simulated": False,
        "task_success_verified_by_physics": False,
        "head_support": (
            "Inherited fixed support, post and angle brackets "
            "anchored to the frame."
        ),
    }
    save(out / "layout_report.json", report)
    update_indicator(out)
    print(
        name,
        json.dumps(
            {
                "trays": {
                    k: {
                        "position": r["position_world_m"],
                        "rmse_px": r["after_rmse_px"],
                    }
                    for k, r in reports.items()
                },
                "object_endpoint_correction_mm": trajectory_report[
                    "terminal_position_correction_mm"
                ],
            }
        ),
        flush=True,
    )


def render(item: dict[str, Any]) -> None:
    """Export the episode camera comparison video.

    Args:
        item: Episode catalog entry with recorded data and output locations.

    Raises:
        RuntimeError: The required task or environment condition is
            unavailable.
    """
    side = item["side"]
    out = OUT / f"{side}_{item['episode']:06d}"
    assets_viewer.configure_renderer("gpu")
    model = assets_viewer.load_preview(out / "model.xml", False)
    state = mujoco.MjData(model)
    trace = archive(out / "dataset_layout.npz")
    writer = cv2.VideoWriter(
        str(out / "head_dataset_layout.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        6,
        (1280, 400),
    )
    if not writer.isOpened():
        raise RuntimeError("Cannot open MP4 encoder.")
    report = json.loads((out / "layout_report.json").read_text())
    from perception import detector_indicator

    indicator = (
        detector_indicator.DetectorIndicator(model)
        if "detector_indicator" in trace
        else None
    )
    wanted = {
        0,
        report["active_object_reconstruction"]["attach_frame"],
        report["active_object_reconstruction"]["release_frame"],
        len(trace["time"]) - 1,
    }
    wanted.update([600, 750, 900])
    panels = []
    with mujoco.Renderer(
        model, height=720, width=1280, max_geom=2000
    ) as renderer:
        for frame in range(0, len(trace["time"]), 5):
            state.qpos[:] = trace["qpos_all"][frame]
            state.time = trace["time"][frame]
            if indicator is not None:
                indicator.set(trace["detector_indicator"][frame])
            mujoco.mj_forward(model, state)
            renderer.update_scene(state, camera="head_d435")
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
            simulation = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
            real = cv2.imread(str(out / "rgb" / f"head_{frame:06d}.jpg"))
            panel = np.zeros((400, 1280, 3), np.uint8)
            panel[:360, :640] = cv2.resize(real, (640, 360))
            panel[:360, 640:] = cv2.resize(simulation, (640, 360))
            cv2.putText(
                panel,
                (
                    ("REAL ")
                    + format(side, "")
                    + (" ep")
                    + format(item["episode"], "")
                    + (" frame ")
                    + format(frame, "")
                ),
                (8, 24),
                0,
                0.55,
                (0, 255, 255),
                2,
            )
            cv2.putText(
                panel,
                ("SIM: dataset layout / inferred USB pose replay"),
                (648, 24),
                0,
                0.5,
                (0, 180, 255),
                2,
            )
            cv2.putText(
                panel,
                (
                    "Trays from image landmarks. Occluded USB motion "
                    "inferred from EEF + endpoints; contact dynamics "
                    "unverified."
                ),
                (8, 386),
                0,
                0.48,
                (255, 255, 255),
                1,
            )
            writer.write(panel)
            if frame in wanted or frame == 0:
                cv2.imwrite(
                    str(out / f"head_comparison_{frame:06d}.jpg"), panel
                )
                if frame in (0, 600, 900, len(trace["time"]) - 1):
                    panels.append(panel)
    writer.release()
    if panels:
        cv2.imwrite(str(out / "layout_montage.jpg"), np.vstack(panels))
    print("Exported", out / "head_dataset_layout.mp4", flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the module command line interface.

    Args:
        argv: Command arguments; None reads the process command line.

    Returns:
        Process exit status; zero indicates success.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--view", action="store_true")
    parser.add_argument(
        "--update-indicator",
        action="store_true",
        help=(
            "Synchronize detection panel colours from already "
            "extracted RGB frames"
        ),
    )
    parser.add_argument(
        "--side", choices=("left", "right", "both"), default="both"
    )
    parser.add_argument(
        "--camera",
        choices=("free", "head", "left-wrist", "right-wrist"),
        default="free",
    )
    parser.add_argument(
        "--renderer", choices=("auto", "gpu", "software"), default="gpu"
    )
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--loop", action="store_true")
    args = parser.parse_args(argv)
    if args.speed <= 0:
        parser.error("--speed must be positive.")
    if args.view and args.side == "both":
        parser.error("--view requires --side left or --side right.")
    annotations = json.loads((OUT / "annotations.json").read_text())
    selected = [
        i for i in annotations["episodes"] if args.side in ("both", i["side"])
    ]
    for item in selected:
        if args.prepare:
            prepare(item, annotations)
        elif args.update_indicator:
            update_indicator(OUT / f"{item['side']}_{item['episode']:06d}")
        if args.render:
            render(item)
        if args.view:
            out = OUT / f"{item['side']}_{item['episode']:06d}"
            context = replay_capture.ReplayPaths(out, out / "model.xml")
            args.source = "dataset_layout"
            print(
                (
                    "POSE REPLAY: trays registered to episode images; "
                    "USB transport/occlusions reconstructed, not "
                    "contact-physics validation."
                ),
                flush=True,
            )
            replay_capture.view(
                args, archive(out / "reference.npz"), context=context
            )

    return 0


if __name__ == "__main__":
    sys.exit(main())
