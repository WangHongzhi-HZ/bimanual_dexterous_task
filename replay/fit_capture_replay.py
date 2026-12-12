#!/home/ym-gpu-3/miniforge3/bin/python
"""Calibrate measured state replay against recorded camera data."""

from __future__ import annotations

import csv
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
from scipy import optimize
from scipy.spatial import transform as spatial_transform

from assets import viewer as assets_viewer
from common import paths

ROOT = paths.REPO_ROOT

DATA = Path(("/mnt/nas/data/variety/insert_usb_downside_4_up2/20261118_143128"))
OUT = ROOT / "replay/20261118_143128"
MODEL = ROOT / (
    "inputs/core_assets_candidate001_20261026/source/"
    "usb_core_assets/model/training_head_20261118.xml"
)
SIGNS = {
    "a_inner": 1,
    "b_inner": 1,
    "a_outer": 1,
    "b_outer": 1,
    "a_carrier": -1,
    "b_carrier": -1,
}


def save_json(path: Path, value: object) -> None:
    """Write the JSON report with readable indentation.

    Args:
        path: Input or output path for this operation.
        value: Value for this operation.
    """
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def transform(
    rotation: np.ndarray | None, translation: Sequence[float]
) -> np.ndarray:
    """Transform.

    Args:
        rotation: Rotation matrix; None uses the identity orientation.
        translation: Translation for this operation.

    Returns:
        Computed coordinates or samples in the established frame convention.
    """
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = translation
    return result


def set_robot(
    model: mujoco.MjModel, state: mujoco.MjData, q: np.ndarray, jaws: np.ndarray
) -> None:
    """Set robot.

    Args:
        model: Compiled MuJoCo scene used for geometry and dynamics.
        state: Mutable MuJoCo state associated with the model.
        q: Measured arm joint positions in radians.
        jaws: Model jaw drive angles in radians.
    """
    for si, side in enumerate(("left", "right")):
        for ji in range(7):
            joint = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_joint_{ji + 1}"
            )
            state.qpos[model.jnt_qposadr[joint]] = q[si, ji]
        for part, sign in SIGNS.items():
            joint = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_JOINT, side + "_" + part
            )
            state.qpos[model.jnt_qposadr[joint]] = jaws[si] * sign
    mujoco.mj_kinematics(model, state)
    mujoco.mj_camlight(model, state)


def body_transform(
    model: mujoco.MjModel, state: mujoco.MjData, name: str
) -> np.ndarray:
    """Read a body pose from the current MuJoCo state.

    Args:
        model: Compiled MuJoCo scene used for geometry and dynamics.
        state: Mutable MuJoCo state associated with the model.
        name: Name for this operation.

    Returns:
        Computed coordinates or samples in the established frame convention.
    """
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    return transform(state.xmat[body].reshape(3, 3), state.xpos[body])


def project_camera(
    model: mujoco.MjModel,
    state: mujoco.MjData,
    camera: str,
    points: np.ndarray,
    intrinsic: dict[str, Any],
) -> np.ndarray:
    """Project world points through the current camera pose.

    Args:
        model: Compiled MuJoCo scene used for geometry and dynamics.
        state: Mutable MuJoCo state associated with the model.
        camera: Camera for this operation.
        points: Three dimensional points in the source coordinate frame.
        intrinsic: Camera intrinsic parameters from the capture metadata.

    Returns:
        Computed coordinates or samples in the established frame convention.
    """
    index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
    rotation = state.cam_xmat[index].reshape(3, 3) @ np.diag([1, -1, -1])
    local = (points - state.cam_xpos[index]) @ rotation
    matrix = np.array(
        [
            [intrinsic["fx"], 0, intrinsic["cx"]],
            [0, intrinsic["fy"], intrinsic["cy"]],
            [0, 0, 1],
        ]
    )
    pixel = local @ matrix.T
    return pixel[:, :2] / pixel[:, 2:]


def gripper_pins(
    model: mujoco.MjModel,
    state: mujoco.MjData,
    side: str,
    intrinsic: dict[str, Any],
) -> np.ndarray:
    """Project the gripper calibration pin locations into the image.

    Args:
        model: Compiled MuJoCo scene used for geometry and dynamics.
        state: Mutable MuJoCo state associated with the model.
        side: Model arm name, left or right.
        intrinsic: Camera intrinsic parameters from the capture metadata.

    Returns:
        Computed coordinates or samples in the established frame convention.
    """
    points = []
    for part in ("a_carrier", "b_carrier", "a_outer", "b_outer"):
        pose = body_transform(model, state, side + "_" + part)
        # Existing CAD landmark definition identifies the visible bolt-head
        # face,
        # 9.7 mm off the pin axis mid-plane, rather than the hidden axis centre.
        local = (
            np.array(
                [-0.0403587 if part[0] == "a" else 0.0403587, 0.0373655, 0.0097]
            )
            if "outer" in part
            else np.array([0, 0, 0.0097])
        )
        points.append(pose[:3, 3] + pose[:3, :3] @ local)
    pixels = project_camera(
        model, state, side + "_d405", np.array(points), intrinsic
    )
    return np.vstack(
        [
            pixels[:2][np.argsort(pixels[:2, 0])],
            pixels[2:][np.argsort(pixels[2:, 0])],
        ]
    )


def measured_pins(
    path: Path, guesses: np.ndarray
) -> tuple[np.ndarray, list[bool]]:
    """Refine gripper pin guesses against measured image features.

    Args:
        path: Input or output path for this operation.
        guesses: Guesses for this operation.

    Returns:
        Computed coordinates or samples in the established frame convention.
    """
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    circles = cv2.HoughCircles(
        cv2.GaussianBlur(image, (5, 5), 1),
        cv2.HOUGH_GRADIENT,
        1,
        20,
        param1=80,
        param2=16,
        minRadius=8,
        maxRadius=20,
    )
    detected = np.empty((0, 2)) if circles is None else circles[0, :, :2]
    selected, automatic = [], []
    for guess in guesses:
        distance = np.linalg.norm(detected - guess, axis=1)
        if len(distance) and distance.min() < 12:
            selected.append(detected[distance.argmin()])
            automatic.append(True)
        else:
            # Explicit image annotations retained when a bolt is partly
            # occluded.
            selected.append(guess)
            automatic.append(False)
    return np.asarray(selected), automatic


def main(argv: Sequence[str] | None = None) -> int:
    """Run the module command line interface.

    Args:
        argv: Command arguments; None reads the process command line.

    Returns:
        Process exit status; zero indicates success.
    """
    OUT.mkdir(parents=True, exist_ok=True)
    with (DATA / "episode_data.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    metadata = json.loads((DATA / "meta/session_meta.json").read_text())
    times = np.array([float(row["img_avg_time"]) for row in rows])
    times -= times[0]
    q = np.deg2rad(
        np.array(
            [
                [
                    [float(row[f"{side}_arm_qpos_{j}"]) for j in range(7)]
                    for side in ("left", "right")
                ]
                for row in rows
            ]
        )
    )
    readings = np.array(
        [
            [float(row[f"{side}_arm_gripper"]) for side in ("left", "right")]
            for row in rows
        ]
    )
    model = assets_viewer.load_preview(MODEL, False)
    state = mujoco.MjData(model)
    train = np.arange(len(rows)) % 5 != 0
    report = {
        "frames": len(rows),
        "duration_s": float(times[-1]),
        "tcp": {},
        "gripper": {},
        "fixture": {},
    }
    tcp_transforms = {}
    for si, side in enumerate(("left", "right")):
        offsets, flange_poses, measured_poses = [], [], []
        for i, row in enumerate(rows):
            set_robot(model, state, q[i], [0, 0])
            base = body_transform(model, state, side + "_base")
            flange = np.linalg.inv(base) @ body_transform(
                model, state, side + "_link_7"
            )
            recorded = transform(
                spatial_transform.Rotation.from_quat(
                    [
                        float(row[f"{side}_arm_quat_{k}"])
                        for k in ("x", "y", "z", "w")
                    ]
                ).as_matrix(),
                [float(row[f"{side}_arm_state_{j}"]) for j in range(3)],
            )
            offsets.append(np.linalg.inv(flange) @ recorded)
            flange_poses.append(flange)
            measured_poses.append(recorded)
        offsets = np.array(offsets)
        fitted = transform(
            spatial_transform.Rotation.from_matrix(offsets[train, :3, :3])
            .mean()
            .as_matrix(),
            np.median(offsets[train, :3, 3], axis=0),
        )
        tcp_transforms[side] = fitted.tolist()
        predicted = np.array(flange_poses) @ fitted
        measured = np.array(measured_poses)
        position_error = np.linalg.norm(
            predicted[:, :3, 3] - measured[:, :3, 3], axis=1
        )
        rotation_error = spatial_transform.Rotation.from_matrix(
            np.transpose(predicted[:, :3, :3], (0, 2, 1)) @ measured[:, :3, :3]
        ).magnitude()
        report["tcp"][side] = {
            "T_flange_recorded_tcp": fitted.tolist(),
            "heldout_frames": int((~train).sum()),
            "heldout_position_rmse_mm": float(
                np.sqrt(np.mean(position_error[~train] ** 2)) * 1000
            ),
            "heldout_orientation_rmse_deg": float(
                np.degrees(np.sqrt(np.mean(rotation_error[~train] ** 2)))
            ),
            "interpretation": (
                "Controller readback/FK coordinate consistency "
                "only; not independent measured physical accuracy."
            ),
            "excitation_note": (
                "Right arm is nearly stationary; its transform is "
                "weakly constrained outside this pose."
            )
            if side == "right"
            else "Single episode, limited orientation excitation.",
        }

    # Fit the CAD four-bar drive coordinate from visible moving pivot centres.
    open_guesses = {
        "left": [[287.5, 293.5], [415.5, 294.5], [232.5, 347.5], [477, 350]],
        "right": [[286.5, 301.5], [411.5, 304.5], [233, 354.5], [477.5, 355.5]],
    }
    closed_guesses = [
        [309.5, 292.5],
        [398.5, 293.5],
        [250.5, 347.5],
        [459.5, 350.5],
    ]
    mapping = {}
    annotations = []
    for si, side in enumerate(("left", "right")):
        camera_key = "right_wrist" if side == "left" else "left_wrist"
        intrinsic = metadata["camera_intrinsics"]["RealSense_" + camera_key][
            "color"
        ]
        fits = {}
        for phase, frame in (
            [("open", 0), ("closed", 550)] if side == "left" else [("open", 0)]
        ):
            guess = open_guesses[side] if phase == "open" else closed_guesses
            image_path = DATA / (
                format(camera_key, "")
                + ("_rgb/RealSense_")
                + format(camera_key, "")
                + ("_rgb_")
                + format(frame, "")
                + (".jpg")
            )
            observed, automatic = measured_pins(image_path, guess)

            def projected(u: object, index: int = frame) -> np.ndarray:
                """Projected.

                Args:
                    u: U for this operation.
                    index: Index for this operation.

                Returns:
                    Computed coordinates or samples in the established frame
                    convention.
                """
                jaws = np.zeros(2)
                jaws[si] = u
                set_robot(model, state, q[index], jaws)
                return gripper_pins(model, state, side, intrinsic)

            fit = optimize.minimize_scalar(
                lambda u: float(np.mean((projected(u) - observed) ** 2)),
                bounds=(0, 0.905639),
                method="bounded",
            )
            fits[phase] = {
                "frame": frame,
                "reading": float(readings[frame, si]),
                "drive_rad": float(fit.x),
                "pivot_rmse_px": float(
                    np.sqrt(
                        np.mean(
                            np.sum((projected(fit.x) - observed) ** 2, axis=1)
                        )
                    )
                ),
                "default_pose_rmse_px": float(
                    np.sqrt(
                        np.mean(np.sum((projected(0) - observed) ** 2, axis=1))
                    )
                ),
            }
            annotations.append(
                {
                    "side": side,
                    "phase": phase,
                    "frame": frame,
                    "pixels": observed.tolist(),
                    "automatic": automatic,
                }
            )
        mapping[side] = fits
        report["gripper"][side] = {"fit": fits, "heldout": []}
        for frame in (
            [100, 250, 700, 850, 1000]
            if side == "left"
            else [100, 400, 850, 1106]
        ):
            closed = readings[frame, si] < 40
            guess = closed_guesses if closed else open_guesses[side]
            observed, auto = measured_pins(
                DATA
                / f"{camera_key}_rgb/RealSense_{camera_key}_rgb_{frame}.jpg",
                guess,
            )
            phase = "closed" if closed else "open"
            u = fits.get(phase, fits["open"])["drive_rad"]
            jaws = np.zeros(2)
            jaws[si] = u
            set_robot(model, state, q[frame], jaws)
            predicted = gripper_pins(model, state, side, intrinsic)
            err = np.linalg.norm(predicted - observed, axis=1)
            report["gripper"][side]["heldout"].append(
                {
                    "frame": frame,
                    "drive_rad": u,
                    "automatic_pins": sum(auto),
                    "pivot_rmse_px": float(np.sqrt(np.mean(err**2))),
                }
            )

    jaw = np.zeros_like(readings)
    for si, side in enumerate(("left", "right")):
        opened = mapping[side]["open"]
        # There is no closure observation for the stationary right arm.
        closed = mapping[side].get("closed")
        if closed is None:
            jaw[:, si] = opened["drive_rad"]
        else:
            ratio = (readings[:, si] - closed["reading"]) / (
                opened["reading"] - closed["reading"]
            )
            jaw[:, si] = np.clip(
                closed["drive_rad"]
                + ratio * (opened["drive_rad"] - closed["drive_rad"]),
                0,
                0.905639,
            )

    # Independently locate the displaced output tray; camera stays fixed.
    camera = json.loads(
        (
            ROOT / ("calibration/head_20261118_143128/camera_calibration.json")
        ).read_text()
    )
    pose = np.array(camera["T_world_camera_cv"])
    k = camera["intrinsics"]["color"]
    matrix = np.array([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1]])
    local_screws = np.array(
        [
            [-0.05, 0.025, 0.0120313171],
            [0.05, 0.025, 0.0120313171],
            [-0.05, -0.025, 0.0120313171],
        ]
    )
    fixture_observed = np.array(
        [[893.5, 353.5], [1057.5, 352.5], [906.5, 426.5]]
    )

    def fixture_pixels(params: np.ndarray) -> np.ndarray:
        """Fixture pixels.

        Args:
            params: Params for this operation.

        Returns:
            Computed coordinates or samples in the established frame
            convention.
        """
        rotation = spatial_transform.Rotation.from_euler(
            "z", params[2]
        ).as_matrix()
        world = local_screws @ rotation.T + [params[0], params[1], 0]
        local = (world - pose[:3, 3]) @ pose[:3, :3]
        pix = local @ matrix.T
        return pix[:, :2] / pix[:, 2:]

    fixture_fit = optimize.least_squares(
        lambda params: (fixture_pixels(params) - fixture_observed).ravel(),
        [0.175, 0.05, 0],
        bounds=([0.12, 0, -0.15], [0.23, 0.1, 0.15]),
    )
    xyz = fixture_fit.x
    displacement = transform(
        spatial_transform.Rotation.from_euler("z", xyz[2]).as_matrix(),
        [xyz[0], xyz[1], 0],
    ) @ np.linalg.inv(transform(np.eye(3), [0.175, -0.05, 0]))
    report["fixture"]["output"] = {
        "old_center_m": [0.175, -0.05, 0],
        "new_center_m": [xyz[0], xyz[1], 0],
        "yaw_rad": float(xyz[2]),
        "T_new_world_old_world": displacement.tolist(),
        "annotated_screw_pixels": fixture_observed.tolist(),
        "before_rmse_px": float(
            np.sqrt(
                np.mean(
                    np.sum(
                        (fixture_pixels([0.175, -0.05, 0]) - fixture_observed)
                        ** 2,
                        axis=1,
                    )
                )
            )
        ),
        "after_rmse_px": float(
            np.sqrt(
                np.mean(
                    np.sum(
                        (fixture_pixels(xyz) - fixture_observed) ** 2, axis=1
                    )
                )
            )
        ),
        "scope": (
            "Three annotated mounting screws; tabletop height "
            "fixed. Needs a separate capture to validate "
            "layout independently."
        ),
    }
    np.savez_compressed(
        OUT / "reference.npz",
        time=times,
        qpos=q,
        qvel=np.gradient(q, times, axis=0),
        jaw=jaw,
        jaw_velocity=np.gradient(jaw, times, axis=0),
        gripper_reading=readings,
    )
    save_json(
        OUT / "calibration.json",
        {
            "source_dataset": str(DATA),
            "source_model": str(MODEL),
            "source_model_sha256": hashlib.sha256(
                MODEL.read_bytes()
            ).hexdigest(),
            "tcp": tcp_transforms,
            "gripper": mapping,
            "fixture_output_transform": displacement.tolist(),
            "data_semantics": (
                "Measured joint states used as replay references, "
                "not recovered original actuator commands."
            ),
            "unidentified": [
                ("Original actuator commands/torques and controller dynamics"),
                "USB object initial 6D states and object trajectories",
                "Contact/friction parameters and insertion success",
            ],
        },
    )
    save_json(OUT / "fit_report.json", report)
    save_json(OUT / "gripper_landmarks.json", annotations)
    tree = ET.parse(MODEL)
    scene = tree.getroot()
    output_body = next(
        b for b in scene.iter("body") if b.get("name") == "output"
    )
    output_body.set("pos", " ".join(map(str, displacement[:3, 3])))
    output_quat = spatial_transform.Rotation.from_matrix(
        displacement[:3, :3]
    ).as_quat()[[3, 0, 1, 2]]
    output_body.set("quat", " ".join(map(str, output_quat)))
    for geom in scene.iter("geom"):
        if geom.get("name", "").startswith("visual_output"):
            old_position = np.fromstring(geom.get("pos", "0 0 0"), sep=" ")
            geom.set(
                "pos",
                " ".join(
                    map(
                        str,
                        displacement[:3, :3] @ old_position
                        + displacement[:3, 3],
                    )
                ),
            )
            old_quat = np.fromstring(geom.get("quat", "1 0 0 0"), sep=" ")
            new_rotation = (
                displacement[:3, :3]
                @ spatial_transform.Rotation.from_quat(
                    old_quat[[1, 2, 3, 0]]
                ).as_matrix()
            )
            geom.set(
                "quat",
                " ".join(
                    map(
                        str,
                        spatial_transform.Rotation.from_matrix(
                            new_rotation
                        ).as_quat()[[3, 0, 1, 2]],
                    )
                ),
            )
    for side, pose in tcp_transforms.items():
        flange_body = next(
            b for b in scene.iter("body") if b.get("name") == side + "_link_7"
        )
        pose = np.array(pose)
        quat = spatial_transform.Rotation.from_matrix(pose[:3, :3]).as_quat()[
            [3, 0, 1, 2]
        ]
        ET.SubElement(
            flange_body,
            "site",
            name=side + "_recorded_tcp",
            pos=" ".join(map(str, pose[:3, 3])),
            quat=" ".join(map(str, quat)),
            size=".003",
            rgba="0 1 0 0",
        )
    for asset in scene.find("asset"):
        if asset.get("file"):
            asset.set("file", str((MODEL.parent / asset.get("file")).resolve()))
    tree.write(OUT / "model_calibrated.xml", encoding="unicode")
    from replay import recover_gripper_commands

    recover_gripper_commands.main()
    print(
        json.dumps(
            {
                "tcp": report["tcp"],
                "gripper": report["gripper"],
                "fixture": report["fixture"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
