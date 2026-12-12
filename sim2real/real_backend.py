"""Reference-replay real TaskBackend with live pose, lamp, and force checks.

The backend converts a recorded successful simulation cycle from the model's
100 mm recorded TCP to the configured controller TCP, then replays the same
stage-ordered poses on the measured RealMan arms. Live camera frames gate the
handoff, measured gripper and force values bound every motion, and output pose
verification is refused unless a live object-pose source is configured.

This module performs no I/O when imported. ``check`` validates the reference
and configuration offline; ``run --execute`` is the only path that opens
devices or sends commands and is refused unless the hardware configuration
explicitly authorizes control.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib
import json
import math
import time
from collections import abc
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.spatial import transform

from common import paths
from common import task_graph
from perception import detector_vision
from sim2real import camera as real_camera
from sim2real import realman
from sim2real import tool_frames
from simulation import usb_cycle

STAGE_PHASES = {
    "prepare": ("reset", "settle", "park_destination"),
    "observe": (),
    "wait_source_permission": (),
    "pick_source": (
        "source_approach",
        "source_descend",
        "source_close",
        "source_lift",
        "source_grasp_hold",
    ),
    "place_detector": (
        "detector_approach",
        "detector_insert",
        "detector_release",
    ),
    "check_handoff": (
        "source_withdraw",
        "source_clear_shared_space",
        "inspection_dwell",
    ),
    "wait_handoff": (),
    "authorize_handoff": (),
    "pick_detector": (
        "destination_approach",
        "destination_descend",
        "destination_close",
        "detector_extract",
        "destination_grasp_hold",
    ),
    "place_output": (
        "output_approach",
        "output_insert",
        "output_release",
        "destination_withdraw",
        "destination_clear",
    ),
    "verify_output": ("output_stability",),
}
ROLES = ("source_arm", "destination_arm")
CLASSIFIER_HEAD_SIZE = (720, 1280)


@dataclasses.dataclass(frozen=True)
class Target:
    """One reference row converted to controller TCP poses."""

    time_s: float
    phase: str
    poses: dict[str, tuple[float, ...]]
    gripper: dict[str, str]


@dataclasses.dataclass(frozen=True)
class Reference:
    """A validated replay reference and its source evidence."""

    targets: tuple[Target, ...]
    by_stage: dict[str, tuple[Target, ...]]
    source_slot: tuple[int, int]
    usb_id: str
    sha256: str
    report: dict[str, Any]


def _pose_matrix(values: abc.Sequence[float]) -> np.ndarray:
    """Build an SE(3) matrix from translation and quaternion xyzw."""
    matrix = np.eye(4)
    matrix[:3, :3] = transform.Rotation.from_quat(values[3:7]).as_matrix()
    matrix[:3, 3] = np.asarray(values[:3], dtype=float)
    return matrix


def _matrix_pose(matrix: np.ndarray) -> tuple[float, ...]:
    """Convert an SE(3) matrix to controller metres and XYZ Euler radians."""
    rotation = transform.Rotation.from_matrix(matrix[:3, :3])
    return tuple(
        float(value) for value in (*matrix[:3, 3], *rotation.as_euler("xyz"))
    )


def _rotation_distance(
    first: abc.Sequence[float], second: abc.Sequence[float]
) -> float:
    """Return the geodesic angle between two XYZ Euler orientations."""
    a = transform.Rotation.from_euler("xyz", first[3:6])
    b = transform.Rotation.from_euler("xyz", second[3:6])
    return float((a.inv() * b).magnitude())


def _pose_close(
    measured: abc.Sequence[float],
    target: abc.Sequence[float],
    position_tolerance_m: float,
    rotation_tolerance_rad: float,
) -> bool:
    """Whether a measured pose is within translational and angular tolerance."""
    return bool(
        np.linalg.norm(
            np.asarray(measured[:3], dtype=float)
            - np.asarray(target[:3], dtype=float)
        )
        <= position_tolerance_m
        and _rotation_distance(measured, target) <= rotation_tolerance_rad
    )


def _scene_base_transforms(scene_path: Path) -> dict[str, np.ndarray]:
    """Read static model arm-base poses for calibrated coordinate changes."""
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    result = {}
    for role, side in usb_cycle.ROLE.items():
        body = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_base"
        )
        if body < 0:
            raise ValueError(f"Scene has no {side}_base body")
        result[role] = usb_cycle.pose(
            data.xpos[body], data.xmat[body].reshape(3, 3)
        )
    return result


def _resolve(path: Path) -> Path:
    """Resolve a project-relative path against the repository root."""
    return path if path.is_absolute() else paths.REPO_ROOT / path


def load_reference(
    config: dict[str, Any],
    reference_path: Path,
    scene_path: Path,
    report_path: Path,
) -> Reference:
    """Load a recorded cycle and convert every pose to controller TCP.

    Args:
        config: Hardware configuration with arm transforms.
        reference_path: JSONL rows with recorded TCP poses in model arm bases.
        scene_path: Scene XML supplying the static model arm-base poses.
        report_path: Successful cycle report that identifies the source slot.

    Returns:
        Converted targets grouped by task stage.

    Raises:
        ValueError: The report, phase order, or transform conversion is invalid.
    """
    report = json.loads(report_path.read_text())
    if report.get("success") is not True:
        raise ValueError("The replay reference must be a successful cycle")
    if report.get("source_slot_zero_based") is None:
        raise ValueError("The reference report needs a source slot")
    source_slot = tuple(
        int(value) for value in report["source_slot_zero_based"]
    )
    if len(source_slot) != 2:
        raise ValueError("The reference source slot must have two indices")
    bases = _scene_base_transforms(scene_path)
    rows = [
        json.loads(line)
        for line in reference_path.read_text().splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError("The replay reference is empty")
    targets = []
    for row in rows:
        poses = {}
        for role in ROLES:
            arm = config["arms"][role]
            recorded = _pose_matrix(_pose_values(row, role))
            world_model_recorded = bases[role] @ recorded
            real_recorded = (
                np.linalg.inv(np.asarray(arm["T_world_real_base"], dtype=float))
                @ world_model_recorded
            )
            real_controller = (
                real_recorded
                @ np.linalg.inv(
                    np.asarray(arm["T_real_flange_recorded_tcp"], dtype=float)
                )
                @ np.asarray(arm["T_real_flange_controller_tcp"], dtype=float)
            )
            pose = _matrix_pose(real_controller)
            if not all(math.isfinite(value) for value in pose):
                raise ValueError(f"Non-finite converted pose for {role}")
            poses[role] = pose
        targets.append(
            Target(
                time_s=float(row["time_s"]),
                phase=str(row["phase"]),
                poses=poses,
                gripper={
                    role: str(row["arms"][role]["gripper_intent"])
                    for role in ROLES
                },
            )
        )
    required = {phase for phases in STAGE_PHASES.values() for phase in phases}
    observed = {target.phase for target in targets}
    missing = required - observed
    if missing:
        raise ValueError(
            "Reference is missing phases: " + ", ".join(sorted(missing))
        )
    if [target.time_s for target in targets] != sorted(
        target.time_s for target in targets
    ):
        raise ValueError("Reference times must be non-decreasing")
    by_stage = {}
    for stage, phases in STAGE_PHASES.items():
        allowed = set(phases)
        by_stage[stage] = tuple(
            target for target in targets if target.phase in allowed
        )
    return Reference(
        targets=tuple(targets),
        by_stage=by_stage,
        source_slot=(source_slot[0], source_slot[1]),
        usb_id=str(report.get("usb_id", "usb_0")),
        sha256=hashlib.sha256(reference_path.read_bytes()).hexdigest(),
        report=report,
    )


def _pose_values(row: dict[str, Any], role: str) -> tuple[float, ...]:
    """Read position and quaternion from one recorded reference row."""
    arm = row["arms"][role]
    position = tuple(float(value) for value in arm["tcp_position_base_m"])
    quaternion = tuple(float(value) for value in arm["tcp_quaternion_xyzw"])
    if len(position) != 3 or len(quaternion) != 4:
        raise ValueError(f"Malformed reference pose for {role}")
    return (*position, *quaternion)


class RealManBackend:
    """Replay a recorded cycle on measured RealMan arms.

    Construction opens devices only when ``execute`` is true. The backend is a
    ``common.task_graph.TaskBackend`` and must be driven from the thread that
    constructed it, as required by ``TaskConnector``.
    """

    def __init__(
        self,
        config_path: Path,
        reference_path: Path,
        scene_path: Path,
        report_path: Path,
        output_dir: Path,
        *,
        execute: bool = False,
        allow_unverified_output: bool = False,
        arm_factory: abc.Callable[..., Any] = realman.RealManArm,
        camera_factory: abc.Callable[..., Any] = real_camera.CameraManager,
        clock: abc.Callable[[], float] = time.monotonic,
        sleep: abc.Callable[[float], None] = time.sleep,
    ) -> None:
        """Load and validate the reference, and open hardware only to execute.

        Args:
            config_path: Hardware configuration.
            reference_path: Recorded cycle JSONL.
            scene_path: Scene XML for model base poses.
            report_path: Successful cycle report.
            output_dir: Destination for evidence and the graph trace.
            execute: Open arms and cameras and permit motion.
            allow_unverified_output: Permit a completed replay without object
                pose verification. Defaults to false.
            arm_factory: Injected arm constructor, mainly for tests.
            camera_factory: Injected camera manager, mainly for tests.
            clock: Monotonic clock, mainly for tests.
            sleep: Sleep function, mainly for tests.

        Raises:
            PermissionError: Execution is requested without authorization.
            ValueError: The reference or configuration is invalid.
            ConnectionError: A device cannot be opened.
        """
        self.config = json.loads(config_path.read_text())
        self.config_path = config_path
        self.reference_path = reference_path
        self.scene_path = scene_path
        self.report_path = report_path
        self.output_dir = output_dir
        self.execute = bool(execute)
        self.allow_unverified_output = bool(allow_unverified_output)
        self._clock = clock
        self._sleep = sleep
        self._arm_factory = arm_factory
        self._camera_factory = camera_factory
        self.reference = load_reference(
            self.config, reference_path, scene_path, report_path
        )
        backend = self.config.get("real_backend", {})
        self._position_tolerance_m = float(
            backend.get("position_tolerance_m", 0.005)
        )
        self._rotation_tolerance_rad = float(
            backend.get("rotation_tolerance_rad", 0.05)
        )
        self._control_hz = float(backend.get("control_hz", 20.0))
        self._settle_timeout_s = float(backend.get("settle_timeout_s", 5.0))
        self._speed = int(backend.get("speed_percent", 10))
        self._handoff_timeout_s = float(backend.get("handoff_timeout_s", 4.0))
        self._release_min = int(backend.get("release_gripper_min", 70))
        self._clear_stable_s = float(backend.get("clear_stable_s", 0.5))
        if (
            min(
                self._position_tolerance_m,
                self._rotation_tolerance_rad,
                self._control_hz,
                self._settle_timeout_s,
                self._handoff_timeout_s,
            )
            <= 0
        ):
            raise ValueError("Backend tolerances and rates must be positive")
        if self.reference.source_slot != tuple(
            int(value) for value in backend.get("source_slot", [])
        ):
            raise ValueError("Reference source slot differs from configuration")
        if backend.get("initial_detector") != "empty":
            raise ValueError("The reference backend supports an empty detector")
        self._arms: dict[str, Any] = {}
        self._cameras: Any | None = None
        self._classifier: detector_vision.LampClassifier | None = None
        self._gate: detector_vision.VisualHandoffGate | None = None
        self._start = self._clock()
        self._last_gripper: dict[str, str] = {}
        self._last_targets: dict[str, tuple[float, ...]] = {}
        self._check_handoff_replayed = False
        self._handoff_start: float | None = None
        self._detector_seated = False
        self._authorized = False
        self._clear_pose: tuple[float, ...] | None = None
        self._evidence: list[dict[str, Any]] = []
        self._single_complete = False
        if self.execute:
            if self.config.get("hardware_control_authorized") is not True:
                raise PermissionError("hardware_control_authorized is not true")
            if not backend.get("allow_unverified_gripper", False) and any(
                self.config["arms"][role]
                .get("gripper_command_provenance", {})
                .get("measured_on_this_workcell")
                is not True
                for role in ROLES
            ):
                raise PermissionError(
                    "Gripper commands are not verified on this workcell"
                )
            if (
                not backend.get("allow_unaccepted_calibration", False)
                and self.config.get("calibration_sources", {})
                .get("source_acceptance", {})
                .get("physical_real2sim_acceptance")
                is not True
            ):
                raise PermissionError(
                    "Physical real-to-sim calibration is not accepted"
                )
            self._open_hardware()

    def _open_hardware(self) -> None:
        """Open configured cameras and arms, failing closed on any error."""
        try:
            self._cameras = self._camera_factory(
                real_camera.configured_cameras(self.config)
            )
            for role in ROLES:
                arm = self.config["arms"][role]
                instance = self._arm_factory(
                    arm["ip"], int(arm.get("port", 8080))
                )
                name, _ = instance.active_tool_frame()
                if name != arm["tool_frame_name"]:
                    instance.close()
                    raise ConnectionError(
                        f"{role} active tool {name!r} is not "
                        f"{arm['tool_frame_name']!r}"
                    )
                self._arms[role] = instance
        except Exception:
            self.close()
            raise

    def perform(self, stage: str) -> task_graph.SkillResult:
        """Execute one graph skill with live feedback.

        Args:
            stage: One of ``common.task_graph.STAGES``.

        Returns:
            Fresh skill evidence, including explicit handoff routes.
        """
        if not self.execute:
            raise PermissionError("The backend was created without execution")
        if stage not in STAGE_PHASES:
            raise ValueError(f"Unsupported stage {stage!r}")
        route = "continue"
        if stage == "prepare":
            self._replay(stage)
            self._reset_cycle()
        elif stage == "observe":
            if self._single_complete:
                return self._result(stage, "complete")
            frames = self._capture(stage)
            observation = self._classify(frames)
            self._start_gate()
            self._update_gate(observation)
            self._record(
                stage,
                {
                    "lamp": observation.get("state"),
                    "visible": observation.get("visible"),
                },
            )
            route = "left_to_detector"
        elif stage == "wait_source_permission":
            self._wait_destination_clear()
        elif stage == "pick_source":
            self._replay(stage)
        elif stage == "place_detector":
            self._start_gate()
            self._replay(stage)
            self._detector_seated = True
        elif stage == "check_handoff":
            route = self._check_handoff(stage)
        elif stage == "wait_handoff":
            self._sleep(0.2)
            frames = self._capture(stage)
            self._update_gate(self._classify(frames))
        elif stage == "authorize_handoff":
            self._authorized = True
            self._capture(stage)
        elif stage == "pick_detector":
            if not self._authorized:
                raise usb_cycle.TaskFailure(
                    "Destination arm started without handoff authorization"
                )
            self._replay(stage)
        elif stage == "place_output":
            self._replay(stage)
        elif stage == "verify_output":
            self._replay(stage)
            frames = self._capture(stage)
            if not self.allow_unverified_output:
                raise usb_cycle.TaskFailure(
                    "Output object pose verification is not configured; "
                    "the replay completed but the released USB was not "
                    "localized."
                )
            self._record(
                stage,
                {
                    "object_pose_verified": False,
                    "head_frame_age_s": self._clock()
                    - frames["head"].timestamp,
                },
            )
            self._single_complete = True
        return self._result(stage, route)

    def _reset_cycle(self) -> None:
        """Discard handoff state at the start of a new cycle."""
        self._gate = None
        self._check_handoff_replayed = False
        self._handoff_start = None
        self._detector_seated = False
        self._authorized = False

    def _replay(self, stage: str) -> None:
        """Replay the stage's reference targets with measured feedback."""
        targets = self.reference.by_stage[stage]
        if not targets:
            return
        interval = 1.0 / self._control_hz
        next_time = targets[0].time_s - interval
        last_phase = None
        for target in targets:
            if target.time_s + 1e-9 < next_time:
                continue
            next_time = target.time_s + interval
            self._command(target)
            self._wait_targets(target)
            if stage == "place_detector" and target.phase != last_phase:
                frames = self._capture(f"{stage}_{target.phase}")
                self._update_gate(self._classify(frames))
            last_phase = target.phase
            if stage == "check_handoff" and target.phase == (
                "source_clear_shared_space"
            ):
                self._clear_pose = target.poses["source_arm"]

    def _command(self, target: Target) -> None:
        """Send one target pose and change the gripper when intent changes."""
        for role, arm in self._arms.items():
            code = arm.move_pose(
                target.poses[role],
                speed=self._speed,
                block=False,
            )
            if code != 0:
                raise usb_cycle.TaskFailure(
                    f"{role} pose command rejected (code={code})"
                )
            intent = target.gripper[role]
            if self._last_gripper.get(role) == intent:
                continue
            command = self.config["arms"][role][
                "gripper_close_command"
                if intent == "close"
                else "gripper_open_command"
            ]
            code = arm.set_gripper(int(command), block=True, timeout=12.0)
            if code != 0:
                raise usb_cycle.TaskFailure(
                    f"{role} gripper command rejected (code={code})"
                )
            self._last_gripper[role] = intent

    def _wait_targets(self, target: Target) -> None:
        """Wait for both arms to reach the target within tolerance."""
        deadline = self._clock() + self._settle_timeout_s
        while True:
            errors = {}
            for role, arm in self._arms.items():
                state = arm.state()
                if _pose_close(
                    state.tcp_pose,
                    target.poses[role],
                    self._position_tolerance_m,
                    self._rotation_tolerance_rad,
                ):
                    continue
                errors[role] = {
                    "position_m": float(
                        np.linalg.norm(
                            np.asarray(state.tcp_pose[:3], dtype=float)
                            - np.asarray(target.poses[role][:3], dtype=float)
                        )
                    ),
                    "rotation_rad": _rotation_distance(
                        state.tcp_pose, target.poses[role]
                    ),
                }
            if not errors:
                return
            if self._clock() >= deadline:
                raise usb_cycle.TaskFailure(
                    "Reference target was not reached: "
                    + json.dumps(errors, ensure_ascii=False)
                )
            self._sleep(0.02)

    def _wait_destination_clear(self) -> None:
        """Require the destination arm at its parked reference pose."""
        targets = self.reference.by_stage["prepare"]
        parked = targets[-1].poses["destination_arm"]
        deadline = self._clock() + self._settle_timeout_s
        while True:
            state = self._arms["destination_arm"].state()
            if _pose_close(
                state.tcp_pose,
                parked,
                self._position_tolerance_m,
                self._rotation_tolerance_rad,
            ):
                return
            if self._clock() >= deadline:
                raise usb_cycle.TaskFailure(
                    "Destination arm has not cleared the shared workspace"
                )
            self._sleep(0.02)

    def _start_gate(self) -> None:
        """Arm the handoff gate once per cycle before insertion motion."""
        if self._gate is not None:
            return
        config = self._detector_config()
        self._gate = detector_vision.VisualHandoffGate(
            config["off_stable_s"],
            config["green_stable_s"],
            config["maximum_frame_age_s"],
            config["confirmation_timeout_s"],
        )
        self._gate.arm(
            self._cycle_id(),
            self.reference.source_slot,
            self.reference.usb_id,
            self._clock(),
        )

    def _update_gate(
        self, observation: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Feed one fresh lamp observation to the cycle gate."""
        if self._gate is None:
            self._start_gate()
        if self._gate is None:
            return None
        return self._gate.update(
            observation, time.monotonic_ns(), self._clock()
        )

    def _check_handoff(self, stage: str) -> str:
        """Gate handoff on fresh lamp evidence and replay-derived mechanics."""
        if not self._check_handoff_replayed:
            self._replay(stage)
            self._check_handoff_replayed = True
            self._handoff_start = self._clock()
        if self._gate is None:
            self._start_gate()
        if self._gate is None:
            raise RuntimeError("Handoff gate is not initialized")
        frames = self._capture(stage)
        observation = self._classify(frames)
        now = self._clock()
        status = self._gate.update(
            observation,
            time.monotonic_ns(),
            now,
            self._mechanical_evidence(now, observation),
        )
        self._record(stage, status)
        if status["handoff_ready"]:
            return "ready"
        if now - (self._handoff_start or now) >= self._handoff_timeout_s:
            return "timeout"
        return "wait"

    def _mechanical_evidence(
        self, now: float, observation: dict[str, Any]
    ) -> dict[str, Any]:
        """Describe replayed mechanical evidence for the handoff gate."""
        state = self._arms["source_arm"].state()
        released = state.gripper >= self._release_min
        clear = self._clear_pose is not None and _pose_close(
            state.tcp_pose,
            self._clear_pose,
            self._position_tolerance_m,
            self._rotation_tolerance_rad,
        )
        return {
            "cycle_id": self._cycle_id(),
            "monotonic_s": now,
            "seated": bool(self._detector_seated),
            "released": bool(released),
            "source_arm_clear": bool(clear),
            "lamp_state": observation.get("state"),
            "independent_pose_evidence": False,
        }

    def _capture(self, stage: str) -> dict[str, real_camera.Frame]:
        """Capture fresh frames and optionally save head RGB evidence."""
        if self._cameras is None:
            raise RuntimeError("Cameras are not open")
        frames = self._cameras.snapshot_by_position(timeout_ms=5000)
        if "head" not in frames:
            raise RuntimeError("The head camera produced no frame")
        self._save_head(frames["head"], stage)
        return frames

    def _save_head(self, frame: real_camera.Frame, stage: str) -> None:
        """Save one head RGB image for the run evidence."""
        import cv2  # noqa: PLC0415 - analysis-only dependency

        directory = self.output_dir / "evidence"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{stage}_{time.time_ns()}.jpg"
        if not cv2.imwrite(str(path), frame.color):
            raise RuntimeError(f"Cannot write {path}")

    def _classify(
        self, frames: abc.Mapping[str, real_camera.Frame]
    ) -> dict[str, Any]:
        """Classify the head lamp using the configured detector model."""
        if self._classifier is None:
            self._classifier = detector_vision.LampClassifier(
                self._detector_config()
            )
        image = frames["head"].color
        if tuple(image.shape[:2]) != CLASSIFIER_HEAD_SIZE:
            raise usb_cycle.TaskFailure(
                "Detector expects a 1280x720 head frame, got "
                f"{image.shape[1]}x{image.shape[0]}"
            )
        return self._classifier.classify(image)

    def _detector_config(self) -> dict[str, Any]:
        """Load the detector configuration from the hardware config."""
        value = self.config.get("detector", {}).get("event_config")
        if not isinstance(value, str):
            raise ValueError("detector.event_config is required")
        return json.loads(_resolve(Path(value)).read_text())

    def _cycle_id(self) -> str:
        """Stable cycle identity for the handoff gate."""
        row, column = self.reference.source_slot
        return f"real_reference_{row}_{column}"

    def _record(self, stage: str, value: dict[str, Any]) -> None:
        """Append one stage evidence record."""
        self._evidence.append(
            {"stage": stage, "time_s": self._clock() - self._start, **value}
        )

    def _result(self, stage: str, route: str) -> task_graph.SkillResult:
        """Build the graph-visible result."""
        row, column = self.reference.source_slot
        return {
            "stage": stage,
            "time_s": self._clock() - self._start,
            "source_row": row,
            "source_column": column,
            "handoff_authorized": self._authorized,
            "route": route,
            "usb_id": self.reference.usb_id,
        }

    @property
    def evidence(self) -> list[dict[str, Any]]:
        """Stage evidence recorded during this run."""
        return list(self._evidence)

    def close(self) -> None:
        """Close every opened device, stopping arms before releasing handles."""
        for arm in self._arms.values():
            try:
                arm.close()
            except Exception:
                pass
        self._arms.clear()
        if self._cameras is not None:
            try:
                self._cameras.close()
            except Exception:
                pass
            self._cameras = None

    def __enter__(self) -> RealManBackend:
        """Return this backend as a context manager."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Close every opened device on context exit."""
        self.close()


def _config_paths(
    config: dict[str, Any], overrides: abc.Mapping[str, Path | None]
) -> tuple[Path, Path, Path]:
    """Resolve reference, scene, and report paths from config and overrides."""
    backend = config.get("real_backend", {})
    result = []
    for key, default in (
        ("reference", "reference"),
        ("scene", "scene"),
        ("report", "report"),
    ):
        value = overrides.get(key)
        if value is None:
            configured = backend.get(default)
            if not isinstance(configured, str):
                raise ValueError(f"real_backend.{default} is required")
            value = _resolve(Path(configured))
        if not value.is_file():
            raise ValueError(f"Missing {key} file: {value}")
        result.append(value)
    return result[0], result[1], result[2]


def validate(
    config_path: Path,
    *,
    reference: Path | None = None,
    scene: Path | None = None,
    report: Path | None = None,
    allow_unverified_output: bool | None = None,
) -> dict[str, Any]:
    """Validate the real backend offline without opening any device."""
    config = json.loads(config_path.read_text())
    gaps = []
    backend = config.get("real_backend")
    if not isinstance(backend, abc.Mapping):
        gaps.append("real_backend configuration is missing")
        backend = {}
    entrypoint = backend.get("entrypoint")
    if not isinstance(entrypoint, str) or "." not in entrypoint:
        gaps.append("real backend entrypoint is missing")
    else:
        module_name, _, attribute = entrypoint.rpartition(".")
        try:
            module = importlib.import_module(module_name)
        except (ImportError, OSError):
            gaps.append("real backend entrypoint cannot be imported")
        else:
            if not callable(getattr(module, attribute, None)):
                gaps.append("real backend entrypoint is not callable")
    reference_path, scene_path, report_path = _config_paths(
        config,
        {"reference": reference, "scene": scene, "report": report},
    )
    reference_data = load_reference(
        config, reference_path, scene_path, report_path
    )
    for role in ROLES:
        arm = config["arms"][role]
        for name in ("gripper_open_command", "gripper_close_command"):
            value = arm.get(name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 1 <= value <= 1000
            ):
                gaps.append(f"{role}.{name} is invalid")
        if arm.get("active_tool_matches_expected") is not True:
            gaps.append(f"{role} expected tool is not active")
        if (
            not backend.get("allow_unverified_gripper", False)
            and arm.get("gripper_command_provenance", {}).get(
                "measured_on_this_workcell"
            )
            is not True
        ):
            gaps.append(
                f"{role} command verification is incomplete on this workcell"
            )
    cameras = real_camera.configured_cameras(config)
    if config.get("hardware_control_authorized") is not True:
        gaps.append("hardware control is not authorized")
    acceptance = config.get("calibration_sources", {}).get(
        "source_acceptance", {}
    )
    if acceptance.get("physical_real2sim_acceptance") is not True:
        gaps.append("physical real-to-sim calibration is not accepted")
    if backend.get("validated") is not True:
        gaps.append("the real backend has no physical trial")
    allow = bool(
        backend.get("allow_unverified_output", False)
        if allow_unverified_output is None
        else allow_unverified_output
    )
    if not allow:
        gaps.append("output object pose verification is not configured")
    return {
        "schema": "real_backend_check_v1",
        "config": str(config_path.resolve()),
        "reference": str(reference_path),
        "reference_sha256": reference_data.sha256,
        "source_slot": list(reference_data.source_slot),
        "usb_id": reference_data.usb_id,
        "reference_rows": len(reference_data.targets),
        "stage_rows": {
            stage: len(targets)
            for stage, targets in reference_data.by_stage.items()
        },
        "cameras": [entry["position"] for entry in cameras],
        "gripper_commands": {
            role: {
                "open": config["arms"][role]["gripper_open_command"],
                "close": config["arms"][role]["gripper_close_command"],
            }
            for role in ROLES
        },
        "hardware_control_authorized": bool(
            config.get("hardware_control_authorized")
        ),
        "ready_for_dry_run": not [
            gap
            for gap in gaps
            if any(
                token in gap
                for token in ("entrypoint", "reference", "gripper", "camera")
            )
        ],
        "ready_to_execute": not gaps,
        "gaps": gaps,
        "devices_opened": 0,
        "hardware_commands_sent": 0,
    }


def run_graph(
    config_path: Path,
    *,
    reference: Path | None = None,
    scene: Path | None = None,
    report: Path | None = None,
    output_dir: Path,
    workflow: Path,
    allow_unverified_output: bool = False,
) -> dict[str, Any]:
    """Execute the frozen task graph on the real backend.

    Args:
        config_path: Hardware configuration.
        reference: Optional reference override.
        scene: Optional scene override.
        report: Optional report override.
        output_dir: Trace and evidence destination.
        workflow: Frozen GaP workflow.
        allow_unverified_output: Permit completion without object-pose check.

    Returns:
        Execution summary.
    """
    config = json.loads(config_path.read_text())
    reference_path, scene_path, report_path = _config_paths(
        config, {"reference": reference, "scene": scene, "report": report}
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    backend = RealManBackend(
        config_path,
        reference_path,
        scene_path,
        report_path,
        output_dir,
        execute=True,
        allow_unverified_output=allow_unverified_output,
    )
    connector = None
    try:
        connector = task_graph.TaskConnector(backend)
        success = task_graph.execute_graph(workflow, connector, output_dir)
        error = None
    except Exception as exc:
        success = False
        error = f"{type(exc).__name__}: {exc}"
    finally:
        backend.close()
    summary = {
        "schema": "real_backend_run_v1",
        "workflow": str(workflow.resolve()),
        "reference": str(reference_path),
        "reference_sha256": backend.reference.sha256,
        "output_dir": str(output_dir.resolve()),
        "success": success,
        "failure": error,
        "completed_skills": [] if connector is None else connector.completed,
        "evidence": backend.evidence,
        "hardware_control_authorized": True,
    }
    (output_dir / "real_run.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
        + "\n"
    )
    return summary


def main(argv: abc.Sequence[str] | None = None) -> int:
    """Validate or execute the reference-replay real backend."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "run"))
    parser.add_argument("--config", type=Path, default=tool_frames.HARDWARE)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--scene", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=paths.SIMULATION_DIR / "usb_cycle/real_backend_check.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=paths.SIMULATION_DIR / "usb_cycle/real_run",
    )
    parser.add_argument(
        "--workflow",
        type=Path,
        default=paths.SIMULATION_DIR / "usb_cycle/policy/current/workflow.json",
    )
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--allow-unverified-output", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.action == "check" or not args.execute:
            result = validate(
                args.config,
                reference=args.reference,
                scene=args.scene,
                report=args.report,
                allow_unverified_output=args.allow_unverified_output,
            )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(
                    result, ensure_ascii=False, indent=2, allow_nan=False
                )
                + "\n"
            )
            print(
                json.dumps(
                    result, ensure_ascii=False, indent=2, allow_nan=False
                )
            )
            return 0 if result["ready_for_dry_run"] else 1
        result = run_graph(
            args.config,
            reference=args.reference,
            scene=args.scene,
            report=args.report,
            output_dir=args.output_dir,
            workflow=args.workflow,
            allow_unverified_output=args.allow_unverified_output,
        )
    except (OSError, ValueError, PermissionError, ConnectionError) as error:
        parser.exit(1, f"Real backend failed: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
