#!/home/ym-gpu-3/.local/share/usb-tray-viewer/venv/bin/python
"""Compute or view measured and simulated MuJoCo capture states."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from assets import viewer as assets_viewer
from common import paths

ROOT = paths.REPO_ROOT
OUT = ROOT / "replay/20261118_143128"
MODEL = OUT / "model_calibrated.xml"
PARTS = {
    "a_inner": 1,
    "b_inner": 1,
    "a_outer": 1,
    "b_outer": 1,
    "a_carrier": -1,
    "b_carrier": -1,
}


@dataclasses.dataclass(frozen=True)
class ReplayPaths:
    """Immutable model and output locations for an independent replay."""

    output_dir: Path = OUT
    model_path: Path = MODEL


DEFAULT_PATHS = ReplayPaths()


def indices(model: mujoco.MjModel) -> tuple[np.ndarray, ...]:
    """Resolve arm, actuator, and jaw indices in the compiled model.

    Args:
        model: Compiled MuJoCo scene used for geometry and dynamics.

    Returns:
        Computed result with the existing schema and coordinate conventions.
    """
    arm_q, arm_dof, arm_act, jaw_q, jaw_act = [], [], [], [], []
    for side in ("left", "right"):
        for i in range(7):
            name = f"{side}_joint_{i + 1}"
            joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            arm_q.append(model.jnt_qposadr[joint])
            arm_dof.append(model.jnt_dofadr[joint])
            arm_act.append(
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            )
        jaw_q.append(
            model.jnt_qposadr[
                mujoco.mj_name2id(
                    model, mujoco.mjtObj.mjOBJ_JOINT, side + "_a_inner"
                )
            ]
        )
        jaw_act.extend(
            [
                mujoco.mj_name2id(
                    model, mujoco.mjtObj.mjOBJ_ACTUATOR, side + "_" + suffix
                )
                for suffix in ("jaw_a", "jaw_b")
            ]
        )
    return (
        np.array(arm_q),
        np.array(arm_dof),
        np.array(arm_act),
        np.array(jaw_q),
        np.array(jaw_act),
    )


def initialize(
    model: mujoco.MjModel, state: mujoco.MjData, reference: dict[str, Any]
) -> None:
    """Initialize the replay state from the first measured reference.

    Args:
        model: Compiled MuJoCo scene used for geometry and dynamics.
        state: Mutable MuJoCo state associated with the model.
        reference: Measured or reconstructed arrays indexed by their schema
            keys.
    """
    arm_q, arm_dof, arm_act, _, jaw_act = indices(model)
    state.qpos[arm_q] = reference["qpos"][0].ravel()
    state.ctrl[arm_act] = reference["qpos"][0].ravel()
    for si, side in enumerate(("left", "right")):
        for part, sign in PARTS.items():
            joint = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_JOINT, side + "_" + part
            )
            state.qpos[model.jnt_qposadr[joint]] = (
                reference["jaw"][0, si] * sign
            )
    state.ctrl[jaw_act] = np.repeat(reference["jaw"][0], 2)
    mujoco.mj_forward(model, state)


def load_physics_model(
    scope: str, tracked: bool = False, context: ReplayPaths = DEFAULT_PATHS
) -> mujoco.MjModel:
    """Load a model for the requested collision and tracking scope.

    Args:
        scope: Scope for this operation.
        tracked: Tracked for this operation.
        context: Immutable model and output locations for this replay.

    Returns:
        Computed result with the existing schema and coordinate conventions.
    """
    source_model = (
        context.output_dir / "model_usb_candidate.xml"
        if tracked
        else context.model_path
    )
    if scope == "tracking":
        model = assets_viewer.load_preview(source_model, False)
        # This benchmark isolates actuator tracking from unknown object/contact
        # states; it preserves articulated inertias and four-bar constraints.
        model.geom_contype[:] = 0
        model.geom_conaffinity[:] = 0
        if hasattr(model, "body_contype"):
            model.body_contype[:] = 0
            model.body_conaffinity[:] = 0
        return model
    digest = hashlib.sha256(source_model.read_bytes()).hexdigest()
    cache = (
        Path.home()
        / ".cache/usb-tray-viewer"
        / (("replay_") + format(digest[:16], "") + (".mjb"))
    )
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        print(f"Loading compiled contact model: {cache}", flush=True)
        return mujoco.MjModel.from_binary_path(str(cache))
    print(
        ("Compiling complete collision model; this can take about a minute."),
        flush=True,
    )
    model = mujoco.MjModel.from_xml_path(str(source_model))
    mujoco.mj_saveModel(model, str(cache), None)
    return model


def tcp_positions(model: mujoco.MjModel, state: mujoco.MjData) -> np.ndarray:
    """Tcp positions.

    Args:
        model: Compiled MuJoCo scene used for geometry and dynamics.
        state: Mutable MuJoCo state associated with the model.

    Returns:
        Computed coordinates or samples in the established frame convention.
    """
    points = []
    for side in ("left", "right"):
        site = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, side + "_recorded_tcp"
        )
        body = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, side + "_base"
        )
        points.append(
            state.xmat[body].reshape(3, 3).T
            @ (state.site_xpos[site] - state.xpos[body])
        )
    return np.array(points)


def compute(
    args: argparse.Namespace,
    reference: dict[str, Any],
    context: ReplayPaths = DEFAULT_PATHS,
) -> None:
    """Execute the physical replay and save its trace and report.

    Args:
        args: Parsed command options with the existing CLI semantics.
        reference: Measured or reconstructed arrays indexed by their schema
            keys.
        context: Immutable model and output locations for this replay.

    Raises:
        RuntimeError: The required task or environment condition is
            unavailable.
    """
    model = load_physics_model(
        args.physics_scope, args.object_contacts == "tracked", context=context
    )
    neutralized_objects = []
    if args.object_contacts in ("frozen", "tracked"):
        for body in range(model.nbody):
            name = (
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body) or ""
            )
            if name.startswith("usb_"):
                if args.object_contacts == "tracked" and name == "usb_0":
                    continue
                neutralized_objects.append(name)
                model.body_gravcomp[body] = 1
                model.geom_contype[model.geom_bodyid == body] = 0
                model.geom_conaffinity[model.geom_bodyid == body] = 0
                if hasattr(model, "body_contype"):
                    model.body_contype[body] = 0
                    model.body_conaffinity[body] = 0
        print(
            (
                ("Robot tracking test: ")
                + format(len(neutralized_objects), "")
                + (
                    " uninitialized USB props have contact disabled "
                    "and gravity compensated."
                )
            ),
            flush=True,
        )
    state = mujoco.MjData(model)
    initialize(model, state, reference)
    tracked_body = None
    candidate_pose = None
    gripper_commands = None
    if args.object_contacts == "tracked":
        candidate_pose = json.loads(args.usb_pose.read_text())
        if (context.output_dir / "gripper_commands.json").exists():
            gripper_commands = json.loads(
                (context.output_dir / "gripper_commands.json").read_text()
            )
        joint = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, "usb_0_free"
        )
        start = model.jnt_qposadr[joint]
        state.qpos[start : start + 3] = candidate_pose["position_world_m"]
        state.qpos[start + 3 : start + 7] = candidate_pose["quaternion_wxyz"]
        tracked_body = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "usb_0"
        )
        # Check geometry before building a potentially huge constraint system.
        mujoco.mj_kinematics(model, state)
        mujoco.mj_comPos(model, state)
        mujoco.mj_collision(model, state)
        if state.ncon > 2000:
            body1 = model.geom_bodyid[state.contact.geom1[: state.ncon]]
            body2 = model.geom_bodyid[state.contact.geom2[: state.ncon]]
            involved = (body1 == tracked_body) | (body2 == tracked_body)
            partners = np.where(body1 == tracked_body, body2, body1)[involved]
            partner_ids, partner_counts = np.unique(
                partners, return_counts=True
            )
            failure = {
                "status": "initialization_rejected",
                "contacts": int(state.ncon),
                "minimum_contact_distance_m": float(
                    state.contact.dist[: state.ncon].min()
                ),
                "initial_pose": candidate_pose,
                "collision_profile": (
                    "Existing package guard119 USB envelope; inherited "
                    "detector collision geometry."
                ),
                "model_sha256": hashlib.sha256(
                    (
                        context.output_dir / "model_usb_candidate.xml"
                    ).read_bytes()
                ).hexdigest(),
                "partner_body_contacts": {
                    mujoco.mj_id2name(
                        model, mujoco.mjtObj.mjOBJ_BODY, int(body)
                    ): int(count)
                    for body, count in zip(partner_ids, partner_counts)
                },
                "reason": (
                    "Excessive contacts at depth-fitted USB pose; "
                    "resolve collision geometry/initialization before "
                    "stepping."
                ),
            }
            (
                context.output_dir
                / ("usb_candidate_initialization_failure.json")
            ).write_text(
                json.dumps(failure, ensure_ascii=False, indent=2) + "\n"
            )
            raise RuntimeError(failure["reason"])
        mujoco.mj_forward(model, state)
    arm_q, arm_dof, arm_act, jaw_q, jaw_act = indices(model)
    position_gain = model.actuator_gainprm[arm_act, 0]
    velocity_gain = -model.actuator_biasprm[arm_act, 2]
    damping = model.dof_damping[arm_dof]
    sample_time, q_all, v_all, actual_q, actual_jaw, tcp = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    contacts, saturation, min_distance = [], [], []
    usb_positions, usb_gripper_contacts = [], []
    begin = time.perf_counter()
    next_progress = 0
    end_time = min(float(reference["time"][-1]), args.duration or float("inf"))
    for frame, target_time in enumerate(reference["time"]):
        if target_time > end_time:
            break
        while state.time + 1e-12 < target_time:
            right = min(
                np.searchsorted(reference["time"], state.time, side="right"),
                len(reference["time"]) - 1,
            )
            left = max(0, right - 1)
            duration = reference["time"][right] - reference["time"][left]
            alpha = (
                0
                if duration <= 0
                else np.clip(
                    (state.time - reference["time"][left]) / duration, 0, 1
                )
            )
            q_target = (
                (1 - alpha) * reference["qpos"][left]
                + alpha * reference["qpos"][right]
            ).ravel()
            desired_velocity = (
                (1 - alpha) * reference["qvel"][left]
                + alpha * reference["qvel"][right]
            ).ravel()
            command = q_target.copy()
            if args.controller == "velocity-feedforward":
                command += (
                    (velocity_gain + damping) * desired_velocity / position_gain
                )
            state.ctrl[arm_act] = np.clip(
                command,
                model.actuator_ctrlrange[arm_act, 0],
                model.actuator_ctrlrange[arm_act, 1],
            )
            jaw_target = (1 - alpha) * reference["jaw"][
                left
            ] + alpha * reference["jaw"][right]
            if gripper_commands is not None:
                jaw_target[0] = gripper_commands["initial_model_drive_rad"]
                for event in gripper_commands["events"]:
                    if event["time_s"] <= state.time:
                        jaw_target[0] = event["model_drive_rad"]
            state.ctrl[jaw_act] = np.repeat(jaw_target, 2)
            # Only the initial state was assigned. Subsequent motion comes from
            # actuator controls, equality constraints, contacts and mj_step.
            previous_time = state.time
            mujoco.mj_step(model, state)
            if state.time <= previous_time:
                raise RuntimeError(
                    ("MuJoCo reset the simulation after an unstable step.")
                )
            if not np.isfinite(state.qpos).all():
                raise RuntimeError("Non-finite physical state.")
        mujoco.mj_forward(model, state)
        sample_time.append(state.time)
        q_all.append(state.qpos.copy())
        v_all.append(state.qvel.copy())
        actual_q.append(state.qpos[arm_q].reshape(2, 7).copy())
        actual_jaw.append(state.qpos[jaw_q].copy())
        tcp.append(tcp_positions(model, state))
        contacts.append(int(state.ncon))
        if tracked_body is not None:
            usb_positions.append(state.xpos[tracked_body].copy())
            count_gripper = 0
            for contact in state.contact[: state.ncon]:
                bodies = model.geom_bodyid[[contact.geom1, contact.geom2]]
                if tracked_body in bodies:
                    partner = (
                        bodies[1] if bodies[0] == tracked_body else bodies[0]
                    )
                    partner_name = (
                        mujoco.mj_id2name(
                            model, mujoco.mjtObj.mjOBJ_BODY, int(partner)
                        )
                        or ""
                    )
                    if "carrier" in partner_name or partner_name.endswith(
                        "_cad"
                    ):
                        count_gripper += 1
            usb_gripper_contacts.append(count_gripper)
        min_distance.append(
            float(state.contact.dist[: state.ncon].min()) if state.ncon else 0.0
        )
        limited = np.abs(state.actuator_force[arm_act]) >= (
            np.maximum(
                np.abs(model.actuator_forcerange[arm_act, 0]),
                np.abs(model.actuator_forcerange[arm_act, 1]),
            )
            - 0.01
        )
        saturation.append(limited)
        if target_time >= next_progress:
            print(
                (
                    format(args.controller, "")
                    + (": ")
                    + format(target_time, ".1f")
                    + ("/")
                    + format(end_time, ".1f")
                    + ("s simulation, wall ")
                    + format(time.perf_counter() - begin, ".1f")
                    + ("s, contacts=")
                    + format(state.ncon, "")
                ),
                flush=True,
            )
            next_progress += 5
    actual_q = np.array(actual_q)
    actual_jaw = np.array(actual_jaw)
    count = len(actual_q)
    joint_error = np.rad2deg(actual_q - reference["qpos"][:count])
    result_name = (
        "simulated" if args.controller == "velocity-feedforward" else "baseline"
    )
    if args.physics_scope == "contacts":
        result_name = (
            "contacts"
            if args.controller == "velocity-feedforward"
            else "contacts_baseline"
        )
    if args.object_contacts == "tracked":
        result_name = "usb_candidate"
    elif args.object_contacts == "inherited":
        result_name = "inherited_objects"
    np.savez_compressed(
        context.output_dir / f"{result_name}.npz",
        time=np.array(sample_time),
        qpos_all=np.array(q_all),
        qvel_all=np.array(v_all),
        qpos=actual_q,
        jaw=actual_jaw,
        tcp_base=np.array(tcp),
        contacts=np.array(contacts),
        min_contact_distance=np.array(min_distance),
        usb_position_world=np.array(usb_positions),
        usb_gripper_contacts=np.array(usb_gripper_contacts),
    )
    report = {
        "controller": args.controller,
        "frames": count,
        "simulation_duration_s": float(state.time),
        "wall_seconds": time.perf_counter() - begin,
        "model_sha256": hashlib.sha256(
            (
                context.output_dir / "model_usb_candidate.xml"
                if tracked_body is not None
                else context.model_path
            ).read_bytes()
        ).hexdigest(),
        "physics_timestep_s": float(model.opt.timestep),
        "physics_scope": args.physics_scope,
        "geoms": int(model.ngeom),
        "joint_rmse_deg_by_arm": np.sqrt(
            np.mean(joint_error**2, axis=(0, 2))
        ).tolist(),
        "joint_rmse_deg_by_joint": np.sqrt(
            np.mean(joint_error**2, axis=0)
        ).tolist(),
        "joint_p95_abs_error_deg": np.percentile(
            np.abs(joint_error), 95, axis=0
        ).tolist(),
        "gripper_drive_rmse_rad": np.sqrt(
            np.mean((actual_jaw - reference["jaw"][:count]) ** 2, axis=0)
        ).tolist(),
        "actuator_force_limit_fraction": np.mean(saturation, axis=0)
        .reshape(2, 7)
        .tolist(),
        "max_contacts": int(max(contacts)),
        "minimum_contact_distance_m": float(min(min_distance)),
        "numerical_warnings": state.warning.number.tolist(),
        "qpos_assigned_during_physics": False,
        "scope": (
            "Free-space motor tracking benchmark."
            if args.physics_scope == "tracking"
            else (
                "Full inherited collision geometry with a "
                "hypothesized USB pose."
            )
            if tracked_body is not None
            else (
                "Full inherited collision geometry; USB props are "
                "uninitialized."
            )
        ),
        "input_semantics": (
            (
                "Measured arm states are tracking references; "
                "original arm actuator commands are unavailable. "
            )
            + (
                ("Recovered gripper toggle commands drive the active jaw.")
                if gripper_commands
                else "Jaw targets follow mapped measured readbacks."
            )
        ),
        "object_initialization": (
            candidate_pose.get("status", "USB_0 pose hypothesis")
            + "; other props neutralized."
            if tracked_body is not None
            else (
                "Inherited XML defaults; capture-specific USB "
                "poses have not been reconstructed."
            )
        ),
        "object_contact_mode": args.object_contacts,
        "neutralized_usb_props": neutralized_objects,
        "task_success_verified": False,
        "usb_initial_candidate": candidate_pose,
        "usb_pose_forced_during_replay": False,
        "gripper_commands": gripper_commands,
    }
    if usb_positions:
        positions = np.array(usb_positions)
        report["usb_candidate_outcome"] = {
            "initial_position_world_m": positions[0].tolist(),
            "final_position_world_m": positions[-1].tolist(),
            "maximum_center_height_m": float(positions[:, 2].max()),
            "max_gripper_contact_count": int(max(usb_gripper_contacts)),
            "scope": (
                "Physical trial from a partial-depth candidate; "
                "not an independently validated object trajectory."
            ),
        }
    (context.output_dir / f"{result_name}_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def view(
    args: argparse.Namespace,
    reference: dict[str, Any],
    context: ReplayPaths = DEFAULT_PATHS,
) -> None:
    """Display the selected measured or simulated replay.

    Args:
        args: Parsed command options with the existing CLI semantics.
        reference: Measured or reconstructed arrays indexed by their schema
            keys.
        context: Immutable model and output locations for this replay.
    """
    assets_viewer.configure_renderer(args.renderer)
    import mujoco.viewer

    model = assets_viewer.load_preview(context.model_path, False)
    state = mujoco.MjData(model)
    initialize(model, state, reference)
    arm_q, _, _, _, _ = indices(model)
    if args.source == "measured":
        trace = reference
    else:
        path = context.output_dir / f"{args.source}.npz"
        if not path.exists():
            raise SystemExit(
                f"Run the physical replay first: {path} does not exist."
            )
        with np.load(path) as archive:
            trace = {name: archive[name] for name in archive.files}
    indicator = None
    indicator_states = trace.get(
        "detector_indicator", trace.get("detector_green")
    )
    if indicator_states is not None:
        from perception import detector_indicator

        indicator = detector_indicator.DetectorIndicator(model)
        indicator.set(indicator_states[0])
    paused = False
    restart = False

    def key_callback(key: int) -> None:
        """Key callback.

        Args:
            key: Key for this operation.
        """
        nonlocal paused, restart
        if key == 32:
            paused = not paused
        elif key in (ord("R"), ord("r")):
            restart = True

    camera_name = {
        "head": "head_d435",
        "left-wrist": "right_d405",
        "right-wrist": "left_d405",
    }
    with mujoco.viewer.launch_passive(
        model, state, key_callback=key_callback
    ) as viewer:
        with viewer.lock():
            viewer.opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
            viewer.cam.lookat[:] = [0, 0.1, 0.35]
            viewer.cam.distance = 2.3
            viewer.cam.azimuth = -110
            viewer.cam.elevation = -25
            if args.camera != "free":
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                viewer.cam.fixedcamid = mujoco.mj_name2id(
                    model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name[args.camera]
                )
            if viewer.user_scn is not None:
                viewer.user_scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
                viewer.user_scn.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = (
                    False
                )
        play_time, previous, resized = 0.0, time.monotonic(), False
        ready = time.monotonic()
        print(
            (
                ("READY: ")
                + format(args.source, "")
                + (" replay, ")
                + format(trace["time"][-1], ".2f")
                + ("s; SPACE pause, R restart. USB task success is unverified.")
            ),
            flush=True,
        )
        while viewer.is_running():
            now = time.monotonic()
            if restart:
                play_time = 0
                restart = False
            if not paused:
                play_time += (now - previous) * args.speed
            previous = now
            if play_time > trace["time"][-1]:
                if args.loop:
                    play_time = 0
                else:
                    play_time = float(trace["time"][-1])
                    paused = True
            index = min(
                np.searchsorted(trace["time"], play_time),
                len(trace["time"]) - 1,
            )
            if args.source == "measured":
                state.qpos[arm_q] = reference["qpos"][index].ravel()
                for si, side in enumerate(("left", "right")):
                    for part, sign in PARTS.items():
                        j = mujoco.mj_name2id(
                            model, mujoco.mjtObj.mjOBJ_JOINT, side + "_" + part
                        )
                        state.qpos[model.jnt_qposadr[j]] = (
                            reference["jaw"][index, si] * sign
                        )
                state.time = play_time
            else:
                state.qpos[:] = trace["qpos_all"][index]
                state.qvel[:] = trace["qvel_all"][index]
                state.time = trace["time"][index]
            if indicator is not None:
                with viewer.lock():
                    indicator.set(indicator_states[index])
            mujoco.mj_forward(model, state)
            viewer.sync()
            if not resized and now - ready > 0.5:
                assets_viewer.resize_own_window(1280, 800)
                resized = True
            time.sleep(1 / 60)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the module command line interface.

    Args:
        argv: Command arguments; None reads the process command line.

    Returns:
        Process exit status; zero indicates success.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compute",
        action="store_true",
        help="离线执行动力学重放，生成仿真状态和误差报告",
    )
    parser.add_argument(
        "--physics-scope",
        choices=("tracking", "contacts"),
        default="tracking",
        help=("tracking评估无外部接触的控制跟踪；contacts使用完整接触几何"),
    )
    parser.add_argument(
        "--controller",
        choices=("position", "velocity-feedforward"),
        default="velocity-feedforward",
    )
    parser.add_argument(
        "--duration", type=float, help="物理计算的仿真时长，默认完整片段"
    )
    parser.add_argument(
        "--object-contacts",
        choices=("frozen", "inherited", "tracked"),
        default="frozen",
        help=("控制验证默认关闭未初始化USB接触；inherited使用XML原始USB状态"),
    )
    parser.add_argument(
        "--usb-pose",
        type=Path,
        default=OUT / "usb_initial_pose.json",
        help="tracked模式使用的USB初始位姿JSON",
    )
    parser.add_argument(
        "--source",
        choices=(
            "measured",
            "simulated",
            "baseline",
            "contacts",
            "contacts_baseline",
            "usb_candidate",
            "inherited_objects",
        ),
        default="simulated",
    )
    parser.add_argument(
        "--camera",
        choices=("free", "head", "left-wrist", "right-wrist"),
        default="free",
    )
    parser.add_argument(
        "--renderer",
        choices=("auto", "gpu", "software"),
        default="gpu",
        help="默认 NVIDIA GPU；可显式选择 auto 或 software",
    )
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--loop", action="store_true")
    args = parser.parse_args(argv)
    if args.speed <= 0:
        parser.error("--speed must be positive")
    if (
        args.compute
        and args.object_contacts == "tracked"
        and args.physics_scope != "contacts"
    ):
        parser.error("tracked USB requires --physics-scope contacts")
    with np.load(OUT / "reference.npz") as archive:
        reference = {name: archive[name] for name in archive.files}
    if args.compute:
        compute(args, reference)
    else:
        view(args, reference)

    return 0


if __name__ == "__main__":
    sys.exit(main())
