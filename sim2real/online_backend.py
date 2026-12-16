"""Execute paired-slot USB skills using observed objects and measured TCPs."""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
import os
import re
import threading
import time
from collections import abc
from pathlib import Path
from typing import Any

import numpy as np

from common import task_graph
from perception import detector_vision
from sim2real import ONLINE_ATTEMPTS
from sim2real import ONLINE_RETRIES
from sim2real import bundle_slide
from sim2real import camera
from sim2real import live_motion
from sim2real import live_scene
from sim2real import realman
from sim2real import registered_motion
from sim2real import scene_calibrated
from sim2real import scene_registration
from sim2real import usb_plan
from sim2real import usb_supervisor
from sim2real import wrist_grasp
from sim2real import wrist_visual_servo
from simulation import skill_policy

SCENE_OBSERVATION_ATTEMPTS = ONLINE_ATTEMPTS
SOURCE_RECENT_FRAMES = 6
SOURCE_CONFIRMATION_FRAMES = 3
SOURCE_RECOVERY_SPREAD_M = 0.003
SOURCE_REFRESH_MAX_ATTEMPTS = 2 * SCENE_OBSERVATION_ATTEMPTS
LAMP_MAX_AGE_S = 0.25
SOURCE_PICKUP_MAX_AGE_S = 10.0
HELD_PLACEMENT_REGISTRATION_MAX_AGE_S = 300.0
GRASP_THICKNESS_OFFSETS_M = (0.0, -0.001, 0.001, -0.002, 0.002)
WRIST_STABLE_POSITION_M = 0.0002
WRIST_STABLE_ROTATION_RAD = 0.001
WRIST_STABLE_WINDOW_S = 0.1
WRIST_SETTLE_SAMPLE_S = 0.02
WRIST_VERIFICATION_ATTEMPTS = ONLINE_ATTEMPTS
WRIST_XY_MINIMUM_INLIER_FRACTION = 0.8
WRIST_XY_MAXIMUM_RMSE_M = 0.0015
WRIST_XY_MAXIMUM_ROTATION_RAD = 0.12
WRIST_XY_MAXIMUM_WORLD_SHIFT_M = 0.008
WRIST_XY_MAXIMUM_PLACEMENT_SHIFT_M = 0.025
WRIST_XY_MAXIMUM_SAMPLE_SPREAD_M = 0.003
WRIST_PLACEMENT_REFINEMENT_START_M = 0.10
WRIST_PLACEMENT_REFINEMENT_STEP_M = 0.03
WRIST_PLACEMENT_MAX_CHECKPOINTS = 32
WRIST_VISUAL_SERVO_CLEARANCE_M = 0.040
WRIST_VISUAL_SERVO_MAX_CORRECTION_M = 0.010
WRIST_VISUAL_SERVO_MAX_SAMPLE_SPREAD_M = 0.0015
WRIST_VISUAL_SERVO_ATTEMPTS = 4
WRIST_PICKUP_VISUAL_SERVO_SOURCE_MAX_CORRECTION_M = 0.008
WRIST_PICKUP_VISUAL_SERVO_MIN_SHIFT_M = 0.0005
INSERTION_VISUAL_GUIDE_PHASES = frozenset(
    ("search", "probe", "hover_lift", "hover_move", "hover_probe")
)
INSERTION_VISUAL_GUIDE_POLL_S = 0.04
INSERTION_VISUAL_GUIDE_MAX_SPREAD_M = 0.0018
INSERTION_VISUAL_GUIDE_MAX_HINT_AGE_S = 0.35
INSERTION_VISUAL_GUIDE_MAX_FRAME_AGE_S = 0.30
INSERTION_VISUAL_GUIDE_MAX_MOVE_M = 0.0025
PLACEMENT_ENVELOPE_CLAMP_M = 0.05
MOVABLE_TRAY_FIXTURES = frozenset(("source", "output"))
TRAY_FIXTURE_REANCHOR_STABILITY_M = 0.002
TRAY_FIXTURE_REANCHOR_STABILITY_RAD = math.radians(3.0)
SOURCE_PICKUP_MAX_BELOW_SLOT_Z_M = 0.001
OUTPUT_HEAD_ANCHOR_MAX_OFFSET_M = 0.015
LEARNED_INSERTION_RESIDUAL_MAX_M = 0.005
LEARNED_INSERTION_RESIDUAL_FIXTURE_MOVE_M = 0.010
LEARNED_INSERTION_RESIDUAL_FIXTURE_ROT_RAD = math.radians(5.0)
LEARNED_INSERTION_RESIDUAL_ROLES = {
    "output": "destination_arm",
    "detector": "source_arm",
}
CAMERA_STREAM_PUBLISH_INTERVAL_S = 0.1
OUTPUT_INSERTION_TIMEOUT_S = 25.0
OUTPUT_REOBSERVE_LIFT_M = 0.10
OUTPUT_REOBSERVE_MAX_RETRIES = 5
OUTPUT_REOBSERVE_BOUNDS_MARGIN_M = 0.002


def _evidence_scalar(value: object) -> bool | int | float:
    """Convert NumPy measurements to JSON scalars without coercing objects."""
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    raise TypeError(f"Unsupported evidence value: {type(value).__name__}")


class _SeatingTimeout(RuntimeError):
    """A fresh observation window may confirm the same placement."""


class _SceneUnavailable(RuntimeError):
    """Scene registration exhausted its local observation window."""


class _PermitUnavailable(RuntimeError):
    """Fresh lamp observations are required before the next action."""


class _RecoveredEmptyPick(RuntimeError):
    """The known empty jaw has opened and retreated after pickup failure."""


class _InsertionVisualGuide:
    """Non-blocking wrist vision thread that hints hole XY during search."""

    def __init__(
        self,
        *,
        camera_obj: Any,
        role: str,
        location: str,
        fixture: str,
        tcp_camera: np.ndarray,
        tcp_usb: np.ndarray,
        predicted_opening_world_m: np.ndarray,
        usb_half_extents_m: tuple[float, float, float],
        max_correction_m: float,
        max_spread_m: float = INSERTION_VISUAL_GUIDE_MAX_SPREAD_M,
        record_cb: abc.Callable[..., None] | None = None,
    ) -> None:
        self._camera = camera_obj
        self._role = role
        self._location = location
        self._fixture = fixture
        self._tcp_camera = tcp_camera.copy()
        self._tcp_usb = tcp_usb.copy()
        self._predicted_opening = predicted_opening_world_m.copy()
        self._usb_half_extents = usb_half_extents_m
        self._max_correction_m = float(max_correction_m)
        self._max_spread_m = float(max_spread_m)
        self._record_cb = record_cb
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._latest_pose: tuple[np.ndarray, str, float] | None = None
        self._pending_hint: tuple[np.ndarray, float, dict[str, Any]] | None = (
            None
        )
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Launch the background daemon thread."""
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run,
            name=f"insertion-visual-guide-{self._role}",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop the background thread cleanly."""
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)

    def poll(
        self, world_tcp: np.ndarray, phase: str, now: float
    ) -> np.ndarray | None:
        """Update latest robot pose and pop any ready hint without blocking."""
        ready: tuple[np.ndarray, float, dict[str, Any]] | None = None
        with self._lock:
            self._latest_pose = (world_tcp.copy(), str(phase), float(now))
            if self._pending_hint is not None:
                ready = self._pending_hint
                self._pending_hint = None
        if ready is None or phase not in INSERTION_VISUAL_GUIDE_PHASES:
            return None
        hole_xy, created_at, meta = ready
        if (
            time.monotonic() - created_at
            > INSERTION_VISUAL_GUIDE_MAX_HINT_AGE_S
        ):
            return None
        delta_xy = hole_xy - world_tcp[:2, 3]
        if self._record_cb is not None:
            self._record_cb(
                "insertion_search_visual_hint",
                role=self._role,
                location=self._location,
                fixture=self._fixture,
                phase=phase,
                delta_xy_world_m=delta_xy.tolist(),
                **meta,
            )
        return delta_xy

    def _run(self) -> None:
        """Observe wrist frames in the background during active search."""
        last_seq = -1
        samples: list[
            tuple[wrist_visual_servo.VisualServoEstimate, np.ndarray]
        ] = []
        while not self._stop.is_set():
            self._stop.wait(INSERTION_VISUAL_GUIDE_POLL_S)
            if self._stop.is_set():
                break
            with self._lock:
                snapshot = self._latest_pose
            if snapshot is None:
                samples.clear()
                continue
            world_tcp, phase, _ = snapshot
            if phase not in INSERTION_VISUAL_GUIDE_PHASES:
                samples.clear()
                continue
            try:
                frame, seq = self._camera.latest()
            except Exception:
                continue
            if frame is None or seq == last_seq:
                continue
            last_seq = seq
            frame_ts = getattr(frame, "timestamp", None)
            if (
                isinstance(frame_ts, (int, float))
                and frame_ts > 0.0
                and abs(time.time() - float(frame_ts))
                > INSERTION_VISUAL_GUIDE_MAX_FRAME_AGE_S
            ):
                samples.clear()
                continue
            try:
                estimate = wrist_visual_servo.estimate_insertion_xy_error(
                    frame,
                    world_tcp,
                    world_tcp @ self._tcp_camera,
                    self._tcp_usb,
                    self._predicted_opening,
                    self._fixture,
                    usb_half_extents_m=self._usb_half_extents,
                    max_correction_m=self._max_correction_m,
                    exclude_held_usb=True,
                )
            except (OSError, RuntimeError, ValueError):
                samples.clear()
                continue
            with self._lock:
                after_snapshot = self._latest_pose
            if after_snapshot is None:
                samples.clear()
                continue
            after_tcp, after_phase, _ = after_snapshot
            if after_phase not in INSERTION_VISUAL_GUIDE_PHASES:
                samples.clear()
                continue
            move_m = float(
                np.linalg.norm(after_tcp[:2, 3] - world_tcp[:2, 3])
            )
            if move_m > INSERTION_VISUAL_GUIDE_MAX_MOVE_M:
                samples.clear()
                continue
            hole_xy = world_tcp[:2, 3] + estimate.delta_xy_world_m
            samples.append((estimate, hole_xy))
            if len(samples) < 2:
                continue
            spread = float(np.linalg.norm(samples[-1][1] - samples[-2][1]))
            if spread > self._max_spread_m:
                samples = samples[-1:]
                continue
            pair = samples[-2:]
            median_hole = 0.5 * (pair[0][1] + pair[1][1])
            meta = {
                "frame_ids": [pair[0][0].frame_id, pair[1][0].frame_id],
                "sample_spread_m": spread,
                "observed_hole_tcp_xy_world_m": median_hole.tolist(),
                "surface_z_world_m": float(
                    0.5
                    * (
                        pair[0][0].surface_z_world_m
                        + pair[1][0].surface_z_world_m
                    )
                ),
            }
            with self._lock:
                self._pending_hint = (median_hole, time.monotonic(), meta)
            samples.clear()


@dataclasses.dataclass
class _SeatingMotion:
    """Track registered slots and independent USB fits separately."""

    slot: tuple[float, np.ndarray] | None = None
    fit: tuple[float, np.ndarray] | None = None

    def update(
        self,
        stamp: float,
        target: np.ndarray,
        usb: live_scene.Usb,
        max_gap_s: float,
        *,
        relative_to_slot: bool = False,
    ) -> bool:
        """Compare like poses, retaining fits across occupancy frames."""
        # An occupancy-only pose is the slot center, not a USB measurement.
        # Differencing it against a fit turns static fit bias into velocity.
        if relative_to_slot:
            slot = np.eye(4)
            fit_pose = np.linalg.inv(target) @ usb.world_pose
        else:
            slot = target if usb.pose_measured else usb.world_pose
            fit_pose = usb.world_pose
        if self.slot is not None:
            elapsed = stamp - self.slot[0]
            if not 0 < elapsed <= max_gap_s:
                return False
            if not self._stable(self.slot[1], slot, elapsed):
                return False
        if usb.pose_measured:
            if self.fit is not None:
                elapsed = stamp - self.fit[0]
                if elapsed <= max_gap_s and not self._stable(
                    self.fit[1], fit_pose, elapsed
                ):
                    return False
            self.fit = (stamp, fit_pose)
        self.slot = (stamp, slot)
        return True

    @staticmethod
    def _stable(first: np.ndarray, second: np.ndarray, elapsed: float) -> bool:
        """Apply the existing translational and rotational speed limits."""
        distance, rotation = live_scene.symmetric_usb_errors(first, second)
        return distance <= 0.004 * elapsed and rotation <= 0.15 * elapsed


class OnlineBackend:
    """A serial, observed-state TaskBackend for all twelve paired USB slots."""

    def __init__(
        self,
        config: dict[str, Any],
        policy: skill_policy.SkillPolicy,
        output: Path,
        *,
        commissioning: bool = False,
        output_history: dict[str, Any] | None = None,
        source: live_scene.ObservationSource | None = None,
        arm_factory: abc.Callable[..., Any] = realman.RealManArm,
        camera_factory: abc.Callable[..., Any] = camera.CameraManager,
    ) -> None:
        """Connect authorized devices after offline preflight."""
        if config.get("hardware_control_authorized") is not True:
            raise PermissionError("Hardware control is not authorized")
        for role in live_motion.ROLES:
            live_motion.gripper_command(config, role, opening=True)
        self.config = config
        self.commissioning = commissioning
        self.settings = config["online_backend"]
        if (
            self.settings["scene"]["kind"] == "registered_rgbd"
            and self.settings.get("path_planning", {}).get("kind")
            != "registered_kinematics"
        ):
            raise ValueError("Live tray registration requires checked paths")
        self.policy = policy
        self.output = output
        self.source = source or scene_calibrated.create_source(config)
        wrist_settings = self.settings.get("wrist_grasp_verification", {})
        self.wrist = (
            wrist_grasp.WristGraspVerifier(config)
            if wrist_settings.get("enabled") is True
            else None
        )
        self.arms: dict[str, Any] = {}
        self.cameras: Any | None = None
        self.motion: live_motion.MotionController | None = None
        self.observation: live_scene.Observation | None = None
        self.selected: live_scene.Usb | None = None
        self.relative: np.ndarray | None = None
        self.authorized = False
        self.complete: set[str] = set()
        self.output_mapping = usb_plan.SLOTS
        self.plan: usb_plan.Plan | None = None
        self.plan_path: Path | None = None
        self.operator: usb_supervisor.Supervisor | None = None
        self._checkpoint_failures: dict[tuple[str, str, str], int] = {}
        self.expected: dict[str, str] = {}
        self.gate: detector_vision.VisualHandoffGate | None = None
        self.handoff_started: float | None = None
        self.initial_resume = False
        self.verified_seating: tuple[str, str] | None = None
        self._verified_seating_basis: str | None = None
        self._last_placement_target_usb: np.ndarray | None = None
        self._last_insertion_evidence: dict[str, Any] | None = None
        self._last_release_evidence: dict[str, Any] | None = None
        self.events: list[dict[str, Any]] = []
        self.cleanup_errors: list[str] = []
        self.started = time.monotonic()
        self._fixtures: dict[str, np.ndarray] | None = None
        self._source_refresh_pending = False
        self._pickup_motion_pending: set[str] = set()
        self.source_pickup_pose: dict[str, Any] | None = None
        self._learned_insertion_residual: dict[str, dict[str, Any]] = {}
        self._output_history = output_history
        self._last_applied_residual_local: dict[str, np.ndarray] = {}
        self._recorded_head_p50 = False
        self._camera_publish_last = 0.0
        self.planner = (
            registered_motion.RegisteredPlanner(config)
            if self.settings.get("path_planning", {}).get("kind")
            == "registered_kinematics"
            else None
        )
        try:
            for role in live_motion.ROLES:
                arm = config["arms"][role]
                instance = arm_factory(
                    arm["ip"],
                    arm["port"],
                    timeout_ms=int(self.settings["motion"]["sdk_timeout_ms"]),
                )
                self.arms[role] = instance
                live_motion.verify_frames(
                    instance.frame_transforms(), arm, role
                )
            self.motion = live_motion.MotionController(self.arms, config)
            self.cameras = camera_factory(camera.configured_cameras(config))
            set_observer = getattr(self.cameras, "set_snapshot_observer", None)
            if callable(set_observer):
                set_observer(self._publish_camera_frames)
            self.cameras.warmup(frames=15)
        except BaseException:
            self.close()
            raise

    def _record(self, event: str, **values: object) -> None:
        """Flush evidence immediately so a failed run retains its last stage."""
        item = {
            "event": event,
            "elapsed_s": time.monotonic() - self.started,
            **values,
        }
        line = json.dumps(item, allow_nan=False, default=_evidence_scalar)
        with (self.output / "evidence.jsonl").open("a") as stream:
            stream.write(line + "\n")
        self.events.append(item)

    def _publish_camera_frames(self, frames: dict[str, camera.Frame]) -> None:
        """Publish three-camera frames for the read-only monitor."""
        now = time.monotonic()
        if now - self._camera_publish_last < CAMERA_STREAM_PUBLISH_INTERVAL_S:
            return
        self._camera_publish_last = now
        try:
            import cv2  # noqa: PLC0415 - analysis-only dependency

            directory = self.output / "live_cameras"
            directory.mkdir(parents=True, exist_ok=True)
            connected = getattr(self.cameras, "cameras", {})
            role_by_position = {
                "head": "head",
                "left_wrist": "source_arm",
                "right_wrist": "destination_arm",
            }
            camera_state: dict[str, Any] = {}
            for name, frame in frames.items():
                instance = connected.get(name)
                position = getattr(instance, "position", name)
                image_name = f"{position}.color.jpg"
                image_path = directory / image_name
                temporary = directory / f".{position}.color.jpg.tmp"
                encoded_ok, encoded = cv2.imencode(
                    ".jpg",
                    frame.color,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 88],
                )
                if not encoded_ok:
                    raise RuntimeError(f"Cannot encode {position} camera frame")
                temporary.write_bytes(encoded.tobytes())
                os.replace(temporary, image_path)
                role = role_by_position.get(str(position))
                world_camera = self._camera_world_pose(str(position), role)
                camera_state[str(position)] = {
                    "name": name,
                    "role": role,
                    "color": image_name,
                    "frame_id": frame.frame_id,
                    "captured_at_unix_s": frame.timestamp,
                    "color_intrinsics": (
                        None
                        if frame.color_intrinsics is None
                        else dict(
                            zip(
                                ("fx", "fy", "cx", "cy"),
                                frame.color_intrinsics,
                            )
                        )
                    ),
                    "T_world_camera": (
                        None if world_camera is None else world_camera.tolist()
                    ),
                }
            state = {
                "schema": "usb_live_camera_state_v1",
                "captured_at_unix_s": time.time(),
                "cameras": camera_state,
            }
            temporary_state = directory / ".camera_state.json.tmp"
            temporary_state.write_text(
                json.dumps(state, allow_nan=False),
                encoding="utf-8",
            )
            os.replace(temporary_state, directory / "camera_state.json")
        except Exception as error:
            self._record("camera_stream_evidence_failed", error=str(error))

    def _camera_world_pose(
        self, position: str, role: str | None
    ) -> np.ndarray | None:
        """Estimate a live camera pose for target overlays when calibrated."""
        if position == "head":
            source = getattr(self, "source", None)
            value = getattr(source, "world_camera", None)
            if value is None:
                value = self.config.get("perception", {}).get(
                    "T_world_head_camera"
                )
            return None if value is None else live_scene.rigid(value)
        if (
            role not in live_motion.ROLES
            or self.motion is None
            or self.wrist is None
        ):
            return None
        try:
            world_tcp = self.motion.world_tcp(role)
            flange_tcp = live_scene.rigid(
                self.config["arms"][role]["T_real_flange_controller_tcp"]
            )
            return (
                world_tcp
                @ np.linalg.inv(flange_tcp)
                @ self.wrist.transforms[role]
            )
        except (KeyError, ValueError, RuntimeError):
            return None

    def _motion(self) -> live_motion.MotionController:
        """Require an initialized movement monitor."""
        if self.motion is None:
            raise RuntimeError("Movement monitor is unavailable")
        self.motion.check()
        return self.motion

    def _read_head(self, timeout_ms: int) -> camera.Frame | None:
        """Request one new head capture without waiting for both wrists."""
        connected = getattr(self.cameras, "cameras", None)
        if isinstance(connected, abc.Mapping):
            for device in connected.values():
                if getattr(device, "position", None) == "head":
                    return device.read(timeout_ms=timeout_ms)
        return None

    def _capture_scene(self, context: dict[str, Any]) -> live_scene.Observation:
        """Register a fresh scene, pairing head frames for output depth."""
        mapping = getattr(self, "output_mapping", usb_plan.SLOTS)
        if mapping != usb_plan.SLOTS:
            context = {**context, "output_mapping": mapping}
        timeout_ms = int(self.settings["scene"]["timeout_s"] * 1000)
        frames = self.cameras.snapshot_by_position(
            retries=1, timeout_ms=timeout_ms
        )
        if not isinstance(
            self.source, scene_registration.RegisteredSceneSource
        ):
            return self.source.observe(frames, context)
        previous = frames["head"]
        current = self._read_head(min(timeout_ms, 150))
        if getattr(self, "operator", None) is not None:
            self._plan_frame = previous if current is None else current
        if current is None:
            return self.source.observe(frames, context)
        frames["head"] = current
        try:
            return self.source.observe(frames, context, previous_head=previous)
        finally:
            if self.source.output_depth_evidence:
                self._record(
                    "output_depth_pair",
                    frame_id=current.frame_id,
                    slots=self.source.output_depth_evidence.copy(),
                )

    def _observe(
        self,
        *,
        fit_active: bool = True,
        review_output: bool = False,
        recheck_output: bool = False,
    ) -> live_scene.Observation:
        """Obtain inventory and reject fixture drift or identity changes."""
        motion = self._motion()
        context: dict[str, Any] = {
            "active_usb_id": None
            if self.selected is None
            else self.selected.identity,
            "expected_locations": self.expected,
            "fit_active_pose": fit_active,
        }
        if self.relative is not None and self.selected is not None:
            role = self.expected[self.selected.identity]
            if role in live_motion.ROLES:
                context["held"] = {
                    "id": self.selected.identity,
                    "role": role,
                    "T_world_usb_prediction": (
                        motion.world_tcp(role) @ self.relative
                    ).tolist(),
                }
        observation = None
        last_error = None
        pending_motion = set(getattr(self, "_pickup_motion_pending", set()))
        contact_motion = {}
        source_change = None
        output_change = None
        tray_reanchor_candidate: live_scene.Observation | None = None
        inventory_conflict: live_scene.Observation | None = None
        inventory_match: live_scene.Observation | None = None
        for attempt in range(SCENE_OBSERVATION_ATTEMPTS):
            try:
                observation = self._capture_scene(context)
            except (camera.FrameUnavailable, OSError, ValueError) as error:
                last_error = error
                motion.check()
                if attempt + 1 < SCENE_OBSERVATION_ATTEMPTS:
                    self._record(
                        "scene_observation_retry",
                        attempt=attempt + 1,
                        error=str(error),
                    )
                    if not isinstance(error, camera.FrameUnavailable):
                        self.cameras.warmup(frames=2)
                continue
            if not getattr(self, "_recorded_head_p50", False):
                head_p50 = getattr(self.source, "head_p50_evidence", None)
                if isinstance(head_p50, dict) and head_p50:
                    self._recorded_head_p50 = True
                    self._record("head_camera_p50_calibration", **head_p50)
            motion.check()
            if self._fixtures is not None:
                drift = {}
                contact_motion = {}
                for name, pose in self._fixtures.items():
                    distance, angle = live_scene.errors(
                        pose, observation.fixtures[name]
                    )
                    if self._fixture_drift_exceeded(name, distance, angle):
                        change = {
                            "distance_m": distance,
                            "angle_rad": angle,
                        }
                        if name in pending_motion:
                            contact_motion[name] = change
                        else:
                            drift[name] = change
                source_change = None
                output_change = None
                if (
                    review_output
                    and drift
                    and set(drift).issubset(MOVABLE_TRAY_FIXTURES)
                    and self._can_review_output(observation)
                ):
                    source_change = drift.pop("source", None)
                    output_change = drift.pop("output", None)
                if drift and self._can_reanchor_trays(observation, drift):
                    if tray_reanchor_candidate is None:
                        tray_reanchor_candidate = observation
                        last_error = RuntimeError(
                            f"Registered fixture moved: {drift}"
                        )
                        for name, change in drift.items():
                            self._record(
                                f"{name}_registration_reanchor_candidate",
                                frame_id=observation.frame_id,
                                **change,
                            )
                        observation = None
                        if attempt + 1 < SCENE_OBSERVATION_ATTEMPTS:
                            self.cameras.warmup(frames=2)
                        continue
                    distinct_frame = bool(
                        tray_reanchor_candidate.frame_id
                        and observation.frame_id
                        and observation.frame_id
                        != tray_reanchor_candidate.frame_id
                    )
                    stabilities = {
                        name: live_scene.errors(
                            tray_reanchor_candidate.fixtures[name],
                            observation.fixtures[name],
                        )
                        for name in drift
                    }
                    settled = distinct_frame and all(
                        stability_m
                        <= TRAY_FIXTURE_REANCHOR_STABILITY_M
                        and stability_rad
                        <= TRAY_FIXTURE_REANCHOR_STABILITY_RAD
                        for stability_m, stability_rad in stabilities.values()
                    )
                    if settled:
                        self._fixtures = dict(self._fixtures)
                        for name, change in drift.items():
                            prior_pose = self._fixtures[name]
                            stability_m, stability_rad = stabilities[name]
                            self._fixtures[name] = (
                                observation.fixtures[name].copy()
                            )
                            if name == "source":
                                self.source_pickup_pose = None
                            self._record(
                                f"{name}_registration_reanchored",
                                frame_ids=[
                                    tray_reanchor_candidate.frame_id,
                                    observation.frame_id,
                                ],
                                distance_from_previous_m=change["distance_m"],
                                angle_from_previous_rad=change["angle_rad"],
                                stability_m=stability_m,
                                stability_rad=stability_rad,
                                **{
                                    f"T_world_{name}": prior_pose.tolist(),
                                    f"rebound_T_world_{name}": (
                                        observation.fixtures[name].tolist()
                                    ),
                                },
                            )
                        drift = {}
                        last_error = None
                    elif distinct_frame:
                        tray_reanchor_candidate = observation
                elif drift:
                    tray_reanchor_candidate = None
                if drift:
                    last_error = RuntimeError(
                        f"Registered fixture moved: {drift}"
                    )
                    if attempt + 1 < SCENE_OBSERVATION_ATTEMPTS:
                        self._record(
                            "scene_observation_retry",
                            attempt=attempt + 1,
                            error=str(last_error),
                        )
                        self.cameras.warmup(frames=2)
                    observation = None
                    continue
            if recheck_output:
                changed = {
                    identity: observation.objects[identity].location
                    for identity, location in self.expected.items()
                    if observation.objects[identity].location != location
                }
                if changed or inventory_conflict is not None:
                    if (
                        self.relative is not None
                        or not all(
                            self._parked(role) for role in live_motion.ROLES
                        )
                        or any(
                            identity not in self.complete
                            or self.expected[identity] != "output"
                            or location != "source"
                            for identity, location in changed.items()
                        )
                    ):
                        raise RuntimeError("Unexpected pickup inventory change")
                    if changed:
                        inventory_conflict = observation
                        inventory_match = None
                        tray_reanchor_candidate = None
                        last_error = RuntimeError(
                            f"Completed USB left its expected output: {changed}"
                        )
                    elif (
                        not observation.frame_id
                        or observation.frame_id == inventory_conflict.frame_id
                        or observation.captured_at
                        <= inventory_conflict.captured_at
                    ):
                        inventory_match = None
                    elif (
                        inventory_match is not None
                        and observation.frame_id != inventory_match.frame_id
                        and 0
                        < observation.captured_at - inventory_match.captured_at
                        <= self.settings["scene"]["maximum_age_s"]
                    ):
                        self._record(
                            "output_inventory_reconfirmed",
                            frame_ids=[
                                inventory_match.frame_id, observation.frame_id
                            ],
                        )
                        break
                    else:
                        inventory_match = observation
                    self._record(
                        "output_inventory_recheck",
                        frame_id=observation.frame_id,
                        attempt=attempt + 1,
                        changed=changed,
                    )
                    observation = None
                    continue
            break
        if observation is None:
            raise _SceneUnavailable(
                "Scene observation failed after "
                f"{SCENE_OBSERVATION_ATTEMPTS} attempts: {last_error}"
            ) from last_error
        if self._fixtures is None:
            self._fixtures = dict(observation.fixtures)
        for identity, location in self.expected.items():
            if observation.objects[identity].location != location:
                raise _SceneUnavailable(
                    f"{identity} left its expected {location}"
                )
        if source_change is not None:
            self._source_refresh_pending = True
            self.source_pickup_pose = None
            self._record(
                "source_registration_deferred",
                frame_id=observation.frame_id,
                **source_change,
            )
        if output_change is not None:
            self._fixtures = dict(self._fixtures)
            self._fixtures["output"] = observation.fixtures["output"].copy()
            self._record(
                "output_registration_updated_during_review",
                frame_id=observation.frame_id,
                **output_change,
            )
        if pending_motion:
            self._fixtures = dict(self._fixtures)
            for name in pending_motion:
                self._fixtures[name] = observation.fixtures[name].copy()
            self._pickup_motion_pending.difference_update(pending_motion)
            for name, change in contact_motion.items():
                self._record(
                    "pickup_fixture_motion_accepted",
                    fixture=name,
                    cause="gripper_close",
                    frame_id=observation.frame_id,
                    **change,
                )
        self.observation = observation
        if self.planner is not None and not getattr(
            self, "_source_refresh_pending", False
        ):
            held_role = (
                self.expected.get(self.selected.identity)
                if self.selected is not None
                else None
            )
            self.planner.update(
                observation,
                active=None
                if self.selected is None
                else self.selected.identity,
                held_role=held_role if held_role in live_motion.ROLES else None,
                relative=self.relative,
            )
        registration = getattr(self.source, "registration_evidence", None)
        source_fit = (
            registration.get("source", {}).get("source_refinement")
            if isinstance(registration, dict)
            else None
        )
        self._record(
            "observation",
            frame_id=observation.frame_id,
            source_refinement=source_fit,
            captured_at_unix_s=observation.captured_at,
            fixture_pose_source=observation.fixture_pose_source,
            fixtures={
                name: pose.tolist()
                for name, pose in observation.fixtures.items()
            },
            inventory={
                identity: usb.location
                for identity, usb in observation.objects.items()
            },
            objects={
                identity: usb.world_pose.tolist()
                for identity, usb in observation.objects.items()
            },
            pose_evidence={
                identity: {
                    "pose_source": usb.pose_source,
                    "pose_measured": usb.pose_measured,
                    "slot": usb.slot,
                }
                for identity, usb in observation.objects.items()
            },
        )
        return observation

    def _can_reanchor_trays(
        self,
        observation: live_scene.Observation,
        drift: dict[str, dict[str, float]],
    ) -> bool:
        """Accept settled source/output tray moves only while arms park."""
        return (
            self._fixtures is not None
            and self.relative is None
            and bool(drift)
            and set(drift).issubset(MOVABLE_TRAY_FIXTURES)
            and all(
                observation.objects[identity].location == location
                for identity, location in self.expected.items()
            )
            and all(self._parked(role) for role in live_motion.ROLES)
        )

    def _can_review_output(self, observation: live_scene.Observation) -> bool:
        """Allow read-only output verification after a confirmed retreat."""
        release = self._last_release_evidence or {}
        selected = self.selected
        parked_at = release.get("parked_at_unix_s")
        return (
            self.planner is not None
            and selected is not None
            and self.relative is None
            and release.get("identity") == selected.identity
            and release.get("slot") == selected.slot
            and release.get("role") == "destination_arm"
            and release.get("location") == "output"
            and type(parked_at) in (int, float)
            and 0 < parked_at < observation.captured_at
            and self.expected.get(selected.identity) == "output"
            and all(self._parked(role) for role in live_motion.ROLES)
        )

    def _source_pose_cluster(
        self,
        samples: list[live_scene.Observation],
        *,
        spread_m: float | None = None,
    ) -> tuple[int, ...]:
        """Require a unique, mutually consistent majority including now."""
        size = len(samples)
        minimum = max(3, size // 2 + 1)
        if size < minimum:
            return ()
        conflicts = {
            (i, j)
            for i, j in itertools.combinations(range(size), 2)
            if self._fixture_drift_exceeded(
                "source",
                *live_scene.errors(
                    samples[i].fixtures["source"],
                    samples[j].fixtures["source"],
                ),
                distance_limit_m=spread_m,
            )
        }
        for count in range(size, minimum - 1, -1):
            clusters = [
                group
                for group in itertools.combinations(range(size), count)
                if conflicts.isdisjoint(itertools.combinations(group, 2))
            ]
            if clusters:
                if len(clusters) != 1 or clusters[0][-1] != size - 1:
                    return ()
                # A second repeatable location indicates competing poses,
                # not isolated measurement noise.
                others = [i for i in range(size) if i not in clusters[0]]
                if any(
                    pair not in conflicts
                    for pair in itertools.combinations(others, 2)
                ):
                    return ()
                return clusters[0]
        return ()

    def _recover_source_cluster(
        self, samples: list[live_scene.Observation]
    ) -> tuple[int, ...]:
        """Allow wider scatter only around a strictly settled final pose."""
        if len(samples) < SOURCE_RECENT_FRAMES:
            return ()
        recent = samples[-SOURCE_RECENT_FRAMES:]
        if not self._source_pose_cluster(recent[-SOURCE_CONFIRMATION_FRAMES:]):
            return ()
        cluster = self._source_pose_cluster(
            recent, spread_m=SOURCE_RECOVERY_SPREAD_M
        )
        final_indices = tuple(range(len(recent)))[-SOURCE_CONFIRMATION_FRAMES:]
        if (
            len(cluster) < SOURCE_RECENT_FRAMES - 1
            or cluster[-SOURCE_CONFIRMATION_FRAMES:] != final_indices
        ):
            return ()
        start = len(samples) - SOURCE_RECENT_FRAMES
        self._record(
            "source_registration_recovered",
            frame_ids=[recent[index].frame_id for index in cluster],
            maximum_spread_m=SOURCE_RECOVERY_SPREAD_M,
        )
        return tuple(start + index for index in cluster)

    def _read_source_view(
        self, seen: set[str]
    ) -> live_scene.Observation | None:
        """Check parking and reject reused frames across registration rounds."""
        scene = self._observe(fit_active=False, review_output=True)
        if not self._can_review_output(scene):
            raise RuntimeError("Source registration requires parked arms")
        if not scene.frame_id or scene.frame_id in seen:
            return None
        seen.add(scene.frame_id)
        return scene

    def _next_source_view(
        self, samples: list[live_scene.Observation], seen: set[str]
    ) -> live_scene.Observation | None:
        """Read a distinct, consecutive source view with both arms parked."""
        scene = self._read_source_view(seen)
        if scene is None:
            return None
        gap = scene.captured_at - samples[-1].captured_at
        if not 0 < gap <= self.settings["scene"]["maximum_age_s"]:
            return None
        return scene

    def _confirm_recent_source(
        self, samples: list[live_scene.Observation], seen: set[str]
    ) -> tuple[int, ...]:
        """Confirm a late consensus with consecutive fresh parked views."""
        recent = self._source_pose_cluster(samples[-SOURCE_RECENT_FRAMES:])
        if len(recent) < SOURCE_RECENT_FRAMES - 1:
            if not any(
                self._source_pose_cluster([earlier, *samples[-2:]])
                for earlier in samples[:-3]
            ):
                return self._recover_source_cluster(samples)
            self._record(
                "source_registration_resampling",
                frame_ids=[item.frame_id for item in samples[-2:]],
                maximum_extra_frames=SOURCE_RECENT_FRAMES,
            )
            for _ in range(SOURCE_RECENT_FRAMES):
                scene = self._next_source_view(samples, seen)
                if scene is None:
                    return ()
                samples.append(scene)
                recent = self._source_pose_cluster(
                    samples[-SOURCE_RECENT_FRAMES:]
                )
                if len(recent) >= SOURCE_RECENT_FRAMES - 1:
                    break
            else:
                return ()
        start = len(samples) - SOURCE_RECENT_FRAMES
        cluster = [start + index for index in recent]
        self._record(
            "source_registration_confirming",
            frame_ids=[samples[index].frame_id for index in cluster],
            required_frames=SOURCE_CONFIRMATION_FRAMES,
        )
        for _ in range(SOURCE_CONFIRMATION_FRAMES):
            scene = self._next_source_view(samples, seen)
            if scene is None or any(
                self._fixture_drift_exceeded(
                    "source",
                    *live_scene.errors(
                        samples[index].fixtures["source"],
                        scene.fixtures["source"],
                    ),
                )
                for index in cluster
            ):
                return ()
            cluster.append(len(samples))
            samples.append(scene)
        return tuple(cluster)

    def _retry_source_registration(
        self, samples: list[live_scene.Observation], seen: set[str]
    ) -> tuple[int, ...]:
        """Wait for fresh consensus after the initial source fit failed."""
        last_time = self.observation.captured_at
        if samples:
            last_time = max(last_time, samples[-1].captured_at)
        samples.clear()
        for retry in range(1, ONLINE_RETRIES + 1):
            self._record(
                "source_registration_retry",
                retry=retry,
                maximum_retries=ONLINE_RETRIES,
                maximum_extra_frames=SOURCE_RECENT_FRAMES,
            )
            for _ in range(SOURCE_RECENT_FRAMES):
                scene = self._read_source_view(seen)
                if scene is None or scene.captured_at <= last_time:
                    samples.clear()
                    continue
                gap = scene.captured_at - last_time
                last_time = scene.captured_at
                if gap > self.settings["scene"]["maximum_age_s"]:
                    samples.clear()
                samples.append(scene)
                del samples[:-SOURCE_RECENT_FRAMES]
                cluster = self._recover_source_cluster(samples)
                if cluster:
                    return cluster
        raise _SceneUnavailable(
            "Moved source tray did not settle before pickup "
            f"after {ONLINE_RETRIES} registration retries"
        )

    def _refresh_source(self) -> live_scene.Observation:
        """Rebuild the collision scene only after the moved tray settles."""
        samples: list[live_scene.Observation] = []
        seen: set[str] = set()
        cluster: tuple[int, ...] = ()
        deadline = SCENE_OBSERVATION_ATTEMPTS
        for attempt in range(1, SOURCE_REFRESH_MAX_ATTEMPTS + 1):
            if attempt > deadline:
                break
            scene = self._read_source_view(seen)
            if scene is None:
                continue
            if samples:
                gap = scene.captured_at - samples[-1].captured_at
                if gap <= 0:
                    continue
                if gap > self.settings["scene"]["maximum_age_s"]:
                    deadline = min(
                        SOURCE_REFRESH_MAX_ATTEMPTS,
                        attempt + SCENE_OBSERVATION_ATTEMPTS - 1,
                    )
                    self._record(
                        "source_registration_window_reset",
                        frame_id=scene.frame_id,
                        gap_s=gap,
                        remaining_attempts=deadline - attempt,
                    )
                    samples.clear()
            samples.append(scene)
            cluster = self._source_pose_cluster(samples)
            if not cluster and attempt > SCENE_OBSERVATION_ATTEMPTS:
                cluster = self._recover_source_cluster(samples)
            elif not cluster and len(samples) == SCENE_OBSERVATION_ATTEMPTS:
                cluster = self._confirm_recent_source(samples, seen)
            if cluster:
                break
        if not cluster:
            cluster = self._retry_source_registration(samples, seen)
        scene = samples[-1]
        pose = scene.fixtures["source"]
        # Keep the latest inlier and its projected slots, occupancy and
        # timestamps together. Never copy a prior pose into a new frame.
        self.planner.update(scene, active=None, held_role=None, relative=None)
        self._fixtures["source"] = pose.copy()
        self._source_refresh_pending = False
        self._record(
            "source_registration_refreshed",
            frame_ids=[samples[index].frame_id for index in cluster],
            rejected_frame_ids=[
                item.frame_id for index, item in enumerate(samples)
                if index not in cluster
            ],
            T_world_source=pose.tolist(),
        )
        return scene

    def _fixture_drift_exceeded(
        self,
        name: str,
        distance_m: float,
        angle_rad: float,
        *,
        distance_limit_m: float | None = None,
    ) -> bool:
        """Apply the configured drift gate for one fixture class."""
        if distance_limit_m is None:
            distance_limit_m = self.settings.get(
                f"{name}_fixture_drift_m",
                self.settings["fixture_drift_m"],
            )
        return distance_m > distance_limit_m or angle_rad > self.settings.get(
            f"{name}_fixture_drift_rad",
            self.settings["fixture_drift_rad"],
        )

    def _parked(self, role: str) -> bool:
        """Compare the inactive arm with its accepted parking pose."""
        position, angle = live_scene.errors(
            self._motion().world_tcp(role),
            live_scene.rigid(self.settings["arms"][role]["park_world_tcp"]),
        )
        return (
            position <= self.settings["motion"]["position_tolerance_m"]
            and angle <= self.settings["motion"]["rotation_tolerance_rad"]
        )

    def _park(self, role: str, *, startup: bool = False) -> None:
        """Return along the measured transit corridor to the parking pose."""
        self._transit(role)
        self._move(
            role,
            live_scene.rigid(self.settings["arms"][role]["park_world_tcp"]),
            allow_unparked_inactive=startup,
        )

    def _startup_observation(self) -> live_scene.Observation:
        """Build the configured collision layout for startup parking."""
        fixtures = {
            name: live_scene.rigid(item["T_world_fixture"])
            for name, item in self.settings["scene"]["fixtures"].items()
        }
        slots = {}
        objects = {}
        for name in ("source", "output"):
            fixture = fixtures[name]
            slots[name] = {}
            for item in self.settings["scene"]["fixtures"][name]["slots"]:
                slot = tuple(int(value) for value in item["slot"])
                pose = fixture @ live_scene.rigid(item["T_fixture_usb_target"])
                slots[name][slot] = pose
                if name == "source":
                    identity = f"usb_{slot[0] * 4 + slot[1]}"
                    objects[identity] = live_scene.Usb(
                        identity, slot, name, pose
                    )
        return live_scene.Observation(
            "configured_startup_parking",
            0.0,
            fixtures,
            slots,
            objects,
            {},
            "configured",
        )

    def _ensure_startup_parking(self) -> None:
        """Move every arm to its accepted park before startup checks."""
        missing = [role for role in live_motion.ROLES if not self._parked(role)]
        if missing and self.planner is None:
            raise RuntimeError(
                "Automatic startup parking requires registered kinematics"
            )
        if missing:
            observation = self._startup_observation()
            self.observation = observation
            self.planner.update(
                observation, active=None, held_role=None, relative=None
            )
            self._record(
                "startup_parking_started",
                roles=missing,
                frame_id=observation.frame_id,
            )
            for role in missing:
                self._park(role, startup=True)
        if not all(self._parked(role) for role in live_motion.ROLES):
            raise RuntimeError("Startup parking did not reach every arm")
        for role in live_motion.ROLES:
            self._require_startup_gripper_open(role)
        self._record("startup_parking_complete")
        self._finish_startup_recovery()

    def _require_startup_gripper_open(self, role: str) -> None:
        """Require an empty open jaw after the arm has reached its park."""
        low, high = self.settings["arms"][role]["open_feedback_range"]
        state = self.arms[role].state()
        if state.gripper == 0:
            unavailable = state.gripper_source == "gripper_state.actpos"
            reason = (
                "RM Plus feedback is unavailable after restart"
                if unavailable
                else "closed empty jaw after startup parking"
            )
            self._record(
                "startup_gripper_initialization",
                role=role,
                before_feedback=state.gripper,
                reason=reason,
            )
            if unavailable:
                self.arms[role].enable_rm_plus()
            self._gripper(role, opening=True)
            state = self.arms[role].state()
        for retry in range(1, ONLINE_ATTEMPTS):
            if live_motion.gripper_endpoint_matches(
                state, low, high, opening=True
            ):
                break
            self._record(
                "startup_gripper_read_retry",
                role=role,
                retry=retry,
                feedback=state.gripper,
            )
            self._motion().wait(0.02)
            state = self.arms[role].state()
        if live_motion.gripper_endpoint_matches(state, low, high, opening=True):
            if not low <= state.gripper <= high:
                self._record(
                    "startup_gripper_open_state_accepted",
                    role=role,
                    feedback=state.gripper,
                    motion_state=state.gripper_motion_state,
                    configured_feedback_range=[low, high],
                )
            return
        raise RuntimeError(
            f"{role} must be empty and open after startup parking "
            f"(feedback {state.gripper}, expected {low}..{high}, "
            f"motion_state={state.gripper_motion_state})"
        )

    def _finish_startup_recovery(self) -> None:
        """Leave the startup state window without touching force sensors."""
        if getattr(self, "motion", None) is None:
            return
        motion = self._motion()
        motion.end_startup_motion()

    def _prealign_placement(self, role: str, target: np.ndarray) -> None:
        """Apply a large tool yaw while the arm is still over the source."""
        if self.planner is None:
            return
        current = self._motion().world_tcp(role)
        angle = live_scene.errors(current, target)[1]
        if angle <= np.deg2rad(30):
            return
        aligned = current.copy()
        current_rot = current[:3, :3]
        target_rot = target[:3, :3]
        x_proj = float(current_rot[:, 0] @ target_rot[:, 0])
        y_proj = float(current_rot[:, 1] @ target_rot[:, 0])
        proj_norm = math.hypot(x_proj, y_proj)
        if (
            float(current_rot[:, 2] @ target_rot[:, 2]) > 0.9
            and proj_norm > 1e-6
        ):
            cos_yaw = x_proj / proj_norm
            sin_yaw = y_proj / proj_norm
            yaw_rot = np.array(
                [
                    [cos_yaw, -sin_yaw, 0.0],
                    [sin_yaw, cos_yaw, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=float,
            )
            aligned[:3, :3] = current_rot @ yaw_rot
        else:
            aligned[:3, :3] = target_rot
        self._record(
            "placement_prealign",
            role=role,
            measured_rotation_rad=angle,
            T_world_tcp=aligned.tolist(),
        )
        # Keep this direct and local. Rotating during the long transport can
        # select a different seven-axis IK branch and leave its TCP envelope.
        try:
            self._move(role, aligned, insertion=True, smooth_direct=True)
        except ValueError as error:
            self._record(
                "placement_prealign_skipped",
                role=role,
                error=str(error),
            )

    def _transit(self, role: str, *, reverse: bool = False) -> None:
        """Visit the accepted transit corridor in the selected direction."""
        if self.planner is not None:
            # Registered paths are generated and checked inside _move().
            return
        points = self.settings["arms"][role]["transit_world_tcp"]
        for point in reversed(points) if reverse else points:
            self._move(role, live_scene.rigid(point))

    def _move(
        self,
        role: str,
        target: np.ndarray,
        *,
        insertion: bool = False,
        smooth_approach: bool = False,
        smooth_direct: bool = False,
        output_retry: bool = False,
        detector_retry: bool = False,
        allow_unparked_inactive: bool = False,
        thickness_offsets_m: tuple[float, ...] = (0.0,),
        time_scale: float | None = None,
    ) -> np.ndarray:
        """Allow only one moving arm while the other remains parked."""
        if getattr(self, "_source_refresh_pending", False):
            raise RuntimeError("Moved source tray requires registration")
        inactive = next(item for item in live_motion.ROLES if item != role)
        if not allow_unparked_inactive and not self._parked(inactive):
            raise RuntimeError(
                f"{inactive} is not at its accepted parking pose"
            )
        # Keep explicitly paced recovery on the dense path; smooth all normal moves.
        smooth_transit = time_scale is None
        if time_scale is None:
            time_scale = (
                self.policy.insertion_time_scale
                if insertion and not smooth_direct
                else self.policy.motion_time_scale
            )
        effective = target
        self._record("move", role=role, T_world_tcp=effective.tolist())
        if self.planner is not None:
            motion = self._motion()
            states = {name: arm.state() for name, arm in self.arms.items()}
            if allow_unparked_inactive:
                for name, state in list(states.items()):
                    if (
                        state.gripper == 0
                        and state.gripper_source == "gripper_state.actpos"
                        and hasattr(self.arms[name], "enable_rm_plus")
                    ):
                        self._record(
                            "startup_gripper_rm_plus_enabled",
                            role=name,
                            before_feedback=state.gripper,
                        )
                        self.arms[name].enable_rm_plus()
                        states[name] = self.arms[name].state()
            planning_started = time.monotonic()
            failures = []
            plan = None
            for offset_m in thickness_offsets_m:
                candidate = target.copy()
                candidate[:3, 3] += target[:3, :3] @ np.array(
                    [0.0, 0.0, offset_m]
                )
                try:
                    candidate_plan = self.planner.plan(
                        role,
                        candidate,
                        states,
                        insertion=insertion,
                        smooth_transit=smooth_transit,
                        smooth_approach=smooth_approach,
                        smooth_direct=smooth_direct,
                        output_retry=output_retry,
                        detector_retry=detector_retry,
                    )
                except ValueError as error:
                    failures.append(f"{offset_m:.3f} m: {error}")
                    continue
                effective = candidate
                plan = candidate_plan
                break
            if plan is None:
                raise ValueError(
                    "No checked path for grasp offsets: " + "; ".join(failures)
                )
            motion.check()
            if not np.isclose(thickness_offsets_m[0], 0.0) or not np.isclose(
                effective[2, 3], target[2, 3]
            ):
                self._record(
                    "grasp_thickness_offset_selected",
                    role=role,
                    offset_m=float(
                        (
                            np.linalg.inv(target)[:3, :3]
                            @ (effective[:3, 3] - target[:3, 3])
                        )[2]
                    ),
                    T_world_tcp=effective.tolist(),
                    failed_offsets=failures,
                )
            original_plan = plan
            for retry in range(1, ONLINE_ATTEMPTS):
                try:
                    self._execute_route(plan, time_scale, planning_started)
                    return effective
                except live_motion.PlanStartChanged as error:
                    self._record(
                        "checked_path_replan",
                        role=role,
                        retry=retry,
                        reason=str(error),
                        limit_rad=live_motion.MAX_START_REPLAN_RAD,
                    )
                # Bound cumulative drift from the first plan across retries.
                try:
                    self._wait_wrist_stable(role)
                    if not allow_unparked_inactive and not self._parked(
                        inactive
                    ):
                        raise RuntimeError(f"{inactive} left its parking pose")
                    states = motion.plan_start_states(
                        original_plan, replanning=True
                    )
                    planning_started = time.monotonic()
                    plan = self.planner.plan(
                        role,
                        effective,
                        states,
                        insertion=insertion,
                        smooth_transit=smooth_transit,
                        smooth_approach=smooth_approach,
                        smooth_direct=smooth_direct,
                        output_retry=output_retry,
                        detector_retry=detector_retry,
                    )
                except (RuntimeError, ValueError, OSError) as cause:
                    raise live_motion.CheckedMotionError(
                        f"{role} could not replan from measured joints: {cause}"
                    ) from cause
            self._execute_route(plan, time_scale, planning_started)
            return effective
        self._motion().move(role, target, time_scale=time_scale)
        return target

    def _execute_route(
        self,
        plan: registered_motion.Plan,
        time_scale: float,
        planning_started: float,
    ) -> None:
        """Record the route and the result of a single execution attempt."""
        role = plan.role
        self._record(
            "checked_path",
            role=role,
            method=plan.method,
            planning_s=time.monotonic() - planning_started,
            original_joint_commands=plan.original_command_count,
            planned_joint_commands=len(plan.command_indices),
            joint_waypoints=len(plan.joints_rad),
            collision_checks=plan.collision_checks,
            fixtures={
                name: pose.tolist()
                for name, pose in self.observation.fixtures.items()
            },
        )
        started = time.monotonic()
        try:
            self._motion().execute_plan(plan, time_scale=time_scale)
        except RuntimeError as error:
            self._record(
                "checked_path_failed",
                role=role,
                execution_s=time.monotonic() - started,
                error=str(error),
            )
            raise
        self._record(
            "checked_path_completed",
            role=role,
            joint_commands=len(plan.command_indices)
            or len(plan.joints_rad) - 1,
            execution_s=time.monotonic() - started,
        )

    def _above(
        self, role: str, target: np.ndarray, *, location: str | None = None
    ) -> np.ndarray:
        """Map the policy's approach height to the measured controller TCP."""
        if self.planner is not None:
            return self.planner.above(
                role, target, self.policy.approach_height_m, fixture=location
            )
        result = target.copy()
        result[2, 3] = (
            self.policy.approach_height_m
            + self.settings["arms"][role]["approach_height_offset_m"]
        )
        if result[2, 3] - target[2, 3] < self.settings["minimum_lift_m"]:
            raise RuntimeError(
                "Policy approach height provides insufficient lift"
            )
        return result

    def _gripper(self, role: str, *, opening: bool) -> None:
        """Execute a discrete opening or grasp using configured endpoints."""
        command = live_motion.gripper_command(
            self.config, role, opening=opening
        )
        self._record(
            "gripper",
            role=role,
            mode="open_close",
            action="open" if opening else "close",
            command=command,
            opening=opening,
        )
        try:
            self._motion().gripper(role, command, opening=opening)
        except RuntimeError as error:
            self._record(
                "gripper_feedback_failure",
                role=role,
                action="open" if opening else "close",
                command=command,
                error=str(error),
            )
            raise

    def _require_selected(self) -> live_scene.Usb:
        """Refuse a skill without an observed paired USB identity."""
        if self.selected is None:
            raise RuntimeError("No USB is selected")
        return self.selected

    def _logical_slot(
        self, fixture: str, entry: dict[str, Any]
    ) -> tuple[int, int]:
        """Preserve the selected physical hole across all re-registrations."""
        slot = tuple(entry["slot"])
        if fixture == "output":
            return usb_plan.logical_slot(
                slot, getattr(self, "output_mapping", usb_plan.SLOTS)
            )
        return slot

    def _with_refined_fixture(
        self,
        observation: live_scene.Observation,
        fixture: str,
        pose: np.ndarray,
    ) -> live_scene.Observation:
        """Apply one measured local fixture correction to scene geometry."""
        previous = observation.fixtures[fixture]
        correction = live_scene.rigid(pose) @ np.linalg.inv(previous)
        fixtures = {
            name: value.copy() for name, value in observation.fixtures.items()
        }
        fixtures[fixture] = live_scene.rigid(pose)
        slots = {
            name: {key: value.copy() for key, value in entries.items()}
            for name, entries in observation.slots.items()
        }
        if fixture in slots:
            local_targets = {
                self._logical_slot(fixture, entry): live_scene.rigid(
                    entry["T_fixture_usb_target"]
                )
                for entry in self.settings["scene"]["fixtures"][fixture][
                    "slots"
                ]
            }
            for slot, local in local_targets.items():
                slots[fixture][slot] = fixtures[fixture] @ local
        objects = {}
        for identity, usb in observation.objects.items():
            world = usb.world_pose.copy()
            if usb.location == fixture:
                world = correction @ world
            objects[identity] = dataclasses.replace(usb, world_pose=world)
        return live_scene.Observation(
            f"{observation.frame_id}+wrist:{fixture}",
            time.time(),
            fixtures,
            slots,
            objects,
            observation.lamp,
            f"{observation.fixture_pose_source}+wrist_refinement",
        )

    def _output_reobserve_lift_pose(
        self,
        role: str,
        current: np.ndarray,
        lift_m: float,
    ) -> np.ndarray:
        """Compute a clamped vertical lift pose above the current TCP."""
        lifted = live_scene.rigid(current)
        target_z = float(lifted[2, 3]) + float(lift_m)
        bounds = (
            self.settings.get("arms", {})
            .get(role, {})
            .get("tcp_bounds_world_m")
        )
        if bounds is not None:
            max_z = float(bounds[1][2]) - OUTPUT_REOBSERVE_BOUNDS_MARGIN_M
            target_z = min(target_z, max_z)
        lifted[2, 3] = max(float(lifted[2, 3]), target_z)
        return lifted

    def _with_reobserved_output(
        self,
        observation: live_scene.Observation,
        pose: np.ndarray,
        *,
        frame_id: str,
        captured_at: float,
        output_slots: dict[tuple[int, int], np.ndarray] | None = None,
    ) -> live_scene.Observation:
        """Update the cached scene observation with a new output tray pose."""
        previous = live_scene.rigid(observation.fixtures["output"])
        new_pose = live_scene.rigid(pose)
        correction = new_pose @ np.linalg.inv(previous)
        fixtures = {
            name: value.copy() for name, value in observation.fixtures.items()
        }
        fixtures["output"] = new_pose
        slots = {
            name: {key: value.copy() for key, value in entries.items()}
            for name, entries in observation.slots.items()
        }
        if output_slots:
            slots["output"] = {
                key: live_scene.rigid(value)
                for key, value in output_slots.items()
            }
        elif "output" in slots:
            scene_fixtures = self.settings.get("scene", {}).get("fixtures", {})
            configured_slots = scene_fixtures.get("output", {}).get("slots")
            if configured_slots:
                for entry in configured_slots:
                    local = live_scene.rigid(entry["T_fixture_usb_target"])
                    slot = self._logical_slot("output", entry)
                    slots["output"][slot] = new_pose @ local
            else:
                for slot, value in list(slots["output"].items()):
                    slots["output"][slot] = correction @ value
        objects = {}
        for identity, usb in observation.objects.items():
            world = usb.world_pose.copy()
            if usb.location == "output":
                world = correction @ world
            objects[identity] = dataclasses.replace(usb, world_pose=world)
        return live_scene.Observation(
            frame_id,
            captured_at,
            fixtures,
            slots,
            objects,
            observation.lamp,
            observation.fixture_pose_source,
        )

    def _reobserve_output_tray(self, role: str, *, retry: int) -> None:
        """Re-localize the output tray from two settled head frames."""
        if self.observation is None:
            raise RuntimeError("Output re-observation needs a prior scene")
        if self.cameras is None:
            raise RuntimeError("Head camera manager is unavailable")
        motion = self._motion()
        selected = self._require_selected()
        timeout_ms = int(self.settings["scene"]["timeout_s"] * 1000)
        use_localize = callable(getattr(self.source, "localize", None))
        context: dict[str, Any] = {
            "active_usb_id": selected.identity,
            "expected_locations": self.expected,
            "fit_active_pose": False,
        }
        if self.relative is not None:
            context["held"] = {
                "id": selected.identity,
                "role": role,
                "T_world_usb_prediction": (
                    motion.world_tcp(role) @ self.relative
                ).tolist(),
            }
        candidate_pose: np.ndarray | None = None
        candidate_frame_id = ""
        settled: tuple[
            np.ndarray,
            str,
            float,
            dict[tuple[int, int], np.ndarray] | None,
            float,
            float,
            list[str],
        ] | None = None
        last_error: Exception | None = None
        for attempt in range(SCENE_OBSERVATION_ATTEMPTS):
            try:
                if use_localize:
                    frames = self.cameras.snapshot_by_position(
                        retries=1, timeout_ms=timeout_ms
                    )
                    localized = self.source.localize(frames["head"])
                    pose = live_scene.rigid(localized["fixtures"]["output"])
                    frame_id = str(localized["frame_id"])
                    captured_at = float(localized["captured_at_unix_s"])
                    raw_slots = localized.get("slots", {}).get("output", [])
                    output_slots = (
                        {
                            self._logical_slot(
                                "output", entry
                            ): live_scene.rigid(entry["T_world_usb_target"])
                            for entry in raw_slots
                        }
                        if raw_slots
                        else None
                    )
                else:
                    captured = self._capture_scene(context)
                    pose = live_scene.rigid(captured.fixtures["output"])
                    frame_id = str(captured.frame_id)
                    captured_at = float(captured.captured_at)
                    raw_slots = captured.slots.get("output", {})
                    output_slots = (
                        {
                            slot: value.copy()
                            for slot, value in raw_slots.items()
                        }
                        if raw_slots
                        else None
                    )
            except (camera.FrameUnavailable, OSError, ValueError) as error:
                last_error = error
                motion.check()
                if attempt + 1 < SCENE_OBSERVATION_ATTEMPTS:
                    self._record(
                        "output_reobserve_retry",
                        role=role,
                        retry=retry,
                        attempt=attempt + 1,
                        error=str(error),
                    )
                    if not isinstance(error, camera.FrameUnavailable):
                        self.cameras.warmup(frames=2)
                continue
            motion.check()
            if candidate_pose is None:
                candidate_pose = pose
                candidate_frame_id = frame_id
                last_error = RuntimeError(
                    "Output tray re-observation awaits a second settled frame"
                )
                self._record(
                    "output_insertion_reobserve_candidate",
                    role=role,
                    retry=retry,
                    frame_id=frame_id,
                )
                if attempt + 1 < SCENE_OBSERVATION_ATTEMPTS:
                    self.cameras.warmup(frames=2)
                continue
            distinct_frame = bool(
                candidate_frame_id
                and frame_id
                and frame_id != candidate_frame_id
            )
            stability_m, stability_rad = live_scene.errors(
                candidate_pose, pose
            )
            if (
                distinct_frame
                and stability_m <= TRAY_FIXTURE_REANCHOR_STABILITY_M
                and stability_rad <= TRAY_FIXTURE_REANCHOR_STABILITY_RAD
            ):
                settled = (
                    pose,
                    frame_id,
                    captured_at,
                    output_slots,
                    stability_m,
                    stability_rad,
                    [candidate_frame_id, frame_id],
                )
                break
            if distinct_frame:
                candidate_pose = pose
                candidate_frame_id = frame_id
            last_error = RuntimeError(
                "Output tray pose unsettled between frames "
                f"({stability_m:.4f} m, {stability_rad:.4f} rad)"
            )
            if attempt + 1 < SCENE_OBSERVATION_ATTEMPTS:
                self.cameras.warmup(frames=2)
        if settled is None:
            raise RuntimeError(
                "Output tray re-observation failed after "
                f"{SCENE_OBSERVATION_ATTEMPTS} attempts: {last_error}"
            ) from last_error
        (
            settled_pose,
            settled_frame_id,
            settled_captured_at,
            settled_slots,
            stability_m,
            stability_rad,
            frame_ids,
        ) = settled
        previous_pose = live_scene.rigid(self.observation.fixtures["output"])
        distance_m, angle_rad = live_scene.errors(previous_pose, settled_pose)
        self.observation = self._with_reobserved_output(
            self.observation,
            settled_pose,
            frame_id=settled_frame_id,
            captured_at=settled_captured_at,
            output_slots=settled_slots,
        )
        if self._fixtures is not None:
            self._fixtures = dict(self._fixtures)
            self._fixtures["output"] = settled_pose.copy()
        if self.planner is not None:
            self.planner.update(
                self.observation,
                active=selected.identity,
                held_role=role,
                relative=self.relative,
            )
        servo_map = getattr(self, "_last_placement_visual_servo_world", None)
        if isinstance(servo_map, dict):
            servo_map.pop("output", None)
        self._record(
            "output_insertion_reobserved",
            id=selected.identity,
            slot=selected.slot,
            role=role,
            retry=retry,
            method="localize" if use_localize else "scene_capture",
            frame_ids=frame_ids,
            distance_from_previous_m=distance_m,
            angle_from_previous_rad=angle_rad,
            stability_m=stability_m,
            stability_rad=stability_rad,
            T_world_output=previous_pose.tolist(),
            reobserved_T_world_output=settled_pose.tolist(),
        )

    def _refine_fixture_with_wrist(
        self,
        role: str,
        fixture: str,
        *,
        source_approach: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        """Return only the accepted D405 frames, or none on head fallback."""
        settings = self.settings.get("wrist_fixture_refinement", {})
        if (
            settings.get("enabled") is not True
            or self.observation is None
            or not hasattr(self.source, "refine_wrist")
        ):
            return []
        if self.cameras is None:
            raise RuntimeError("Wrist camera manager is unavailable")
        camera_name = self.config["perception"]["camera_role_mapping"][role]
        camera_position = self.config["perception"]["cameras"][camera_name][
            "position"
        ]
        self._wait_wrist_stable(role)
        matches = []
        successful_matches = []
        required = int(settings["minimum_consecutive_matches"])
        last_error: Exception | None = None
        disagreement = None
        for attempt in range(WRIST_VERIFICATION_ATTEMPTS):
            frames = self.cameras.snapshot_by_position(
                retries=ONLINE_ATTEMPTS,
                timeout_ms=int(self.settings["scene"]["timeout_s"] * 1000),
            )
            frame = frames.get(camera_position)
            if frame is None:
                raise RuntimeError(
                    f"{role} wrist camera {camera_name} produced no frame"
                )
            before = self._motion().world_tcp(role)
            self._save_wrist_evidence(
                frame, role, f"fixture_{fixture}", attempt
            )
            try:
                evidence = self.source.refine_wrist(
                    role, fixture, frame, before
                )
            except (OSError, ValueError) as error:
                matches.clear()
                last_error = error
                self._record(
                    "wrist_fixture_refinement_retry",
                    role=role,
                    fixture=fixture,
                    attempt=attempt + 1,
                    error=str(error),
                )
                self.cameras.warmup(frames=2)
                continue
            after = self._motion().world_tcp(role)
            drift_m, drift_rad = live_scene.errors(before, after)
            if (
                drift_m > self.wrist.settings["maximum_tcp_drift_m"]
                or drift_rad > self.wrist.settings["maximum_tcp_drift_rad"]
            ):
                raise RuntimeError(f"{role} moved during wrist refinement")
            evidence.update(
                attempt=attempt + 1,
                tcp_drift_m=drift_m,
                tcp_drift_rad=drift_rad,
            )
            self._record("wrist_fixture_refinement", **evidence)
            # A missing depth frame must not hide a tray displacement
            # between the original matches and the extra centering frames.
            reference = matches
            if source_approach is not None and not matches:
                reference = successful_matches
            if reference:
                distance, angle = live_scene.errors(
                    live_scene.rigid(reference[0]["T_world_fixture"]),
                    live_scene.rigid(evidence["T_world_fixture"]),
                )
                if self._fixture_drift_exceeded(fixture, distance, angle):
                    # Start another sequence at this frame without moving the
                    # arm or mixing incompatible fits across a dropout.
                    disagreement = (
                        "Consecutive wrist fixture refinements disagree "
                        f"({fixture}: {distance * 1000:.2f} mm, "
                        f"{angle:.5f} rad)"
                    )
                    self._record(
                        "wrist_fixture_refinement_retry",
                        role=role,
                        fixture=fixture,
                        attempt=attempt + 1,
                        error=disagreement,
                        previous_frame_id=reference[0]["frame_id"],
                        frame_id=evidence["frame_id"],
                        distance_m=distance,
                        angle_rad=angle,
                    )
                    matches.clear()
                    successful_matches.clear()
            matches.append(evidence)
            successful_matches.append(evidence)
            if len(matches) >= required:
                disagreement = None
                if source_approach is not None and (
                    attempt + 1 < WRIST_VERIFICATION_ATTEMPTS
                ):
                    along, across = self._source_pad_offsets(
                        source_approach, matches
                    )
                    has_jaw_depth = any(
                        "usb_center_y_m" in (item.get("source_pad") or {})
                        for item in matches
                    )
                    if not along or (has_jaw_depth and not across):
                        self._record(
                            "source_pad_resample",
                            attempt=attempt + 1,
                            frame_ids=[item["frame_id"] for item in matches],
                        )
                        continue
                break
        if len(matches) < required and disagreement is not None:
            raise RuntimeError(disagreement)
        if len(matches) < required:
            consistent_matches: list[dict[str, Any]] = []
            for evidence in successful_matches:
                if not consistent_matches:
                    consistent_matches.append(evidence)
                    continue
                distance, angle = live_scene.errors(
                    live_scene.rigid(
                        consistent_matches[0]["T_world_fixture"]
                    ),
                    live_scene.rigid(evidence["T_world_fixture"]),
                )
                if (
                    distance <= self.settings["fixture_drift_m"]
                    and angle <= self.settings["fixture_drift_rad"]
                    and not self._fixture_drift_exceeded(
                        fixture, distance, angle
                    )
                ):
                    consistent_matches.append(evidence)
            if len(consistent_matches) >= required:
                matches = consistent_matches
                self._record(
                    "wrist_fixture_refinement_intermittent_accepted",
                    role=role,
                    fixture=fixture,
                    matches=len(matches),
                    attempts=WRIST_VERIFICATION_ATTEMPTS,
                    maximum_stability_m=self.settings["fixture_drift_m"],
                    maximum_stability_rad=self.settings["fixture_drift_rad"],
                )
        if len(matches) < required:
            if settings.get("allow_head_registration_fallback") is not True:
                raise RuntimeError(
                    f"Wrist fixture refinement failed: {last_error}"
                ) from last_error
            self._record(
                "wrist_fixture_refinement_fallback",
                role=role,
                fixture=fixture,
                reason=str(last_error),
                retained_source="bundle_head_rgbd",
            )
            return []
        first = live_scene.rigid(matches[0]["T_world_fixture"])
        if (fixture == "source" and role == "source_arm") or (
            fixture == "output" and role == "destination_arm"
        ):
            measured = first
            first = self.observation.fixtures[fixture].copy()
            first[2, 3] = measured[2, 3]
            self._record(
                "wrist_fixture_depth_only",
                role=role,
                fixture=fixture,
                measured_T_world_fixture=measured.tolist(),
                applied_T_world_fixture=first.tolist(),
            )
        self.observation = self._with_refined_fixture(
            self.observation, fixture, first
        )
        self._record(
            "wrist_fixture_refined",
            role=role,
            fixture=fixture,
            matches=len(matches),
            T_world_fixture=first.tolist(),
            frame_ids=[item["frame_id"] for item in matches],
        )
        if self.planner is not None and self.selected is not None:
            self.planner.update(
                self.observation,
                active=self.selected.identity,
                held_role=(
                    self.expected.get(self.selected.identity)
                    if self.relative is not None
                    else None
                ),
                relative=self.relative,
            )
        return matches

    @staticmethod
    def _source_pad_consensus(
        approach: np.ndarray,
        matches: list[dict[str, Any]],
        *,
        across_jaws: bool = False,
    ) -> dict[str, float]:
        """Find a unique majority within 1 mm, counting each frame once."""
        component = "y" if across_jaws else "x"
        axis = approach[:2, 1 if across_jaws else 0]
        offsets = {}
        for item in matches:
            frame = item.get("frame_id")
            sample = item.get("source_pad")
            if not frame or frame in offsets or not sample:
                continue
            measured = np.array([sample["tcp_x_m"], sample["tcp_y_m"]])
            usb = sample.get(f"usb_center_{component}_m")
            pad = sample.get(f"pad_center_{component}_m")
            if usb is None or pad is None:
                continue
            offset = usb - pad
            tracking = (measured - approach[:2, 3]) @ axis
            value = float(offset + tracking)
            if math.isfinite(value) and abs(value) <= 0.008:
                offsets[frame] = value
        # Two agreeing frames are sufficient on the fast path. After a
        # disagreement, require three votes to reject a single outlier.
        minimum = max(2 if len(offsets) == 2 else 3, len(offsets) // 2 + 1)
        groups = []
        for low in set(offsets.values()):
            group = {
                key: x for key, x in offsets.items() if low <= x <= low + 0.001
            }
            if len(group) >= minimum:
                if len(group) > minimum:
                    groups.clear()
                    minimum = len(group)
                groups.append(group)
        return groups[0] if len(groups) == 1 else {}

    def _source_pad_offsets(
        self,
        approach: np.ndarray,
        matches: list[dict[str, Any]],
    ) -> tuple[dict[str, float], dict[str, float]]:
        """Require both axes to describe the same set of observed plugs."""
        along = self._source_pad_consensus(approach, matches)
        matching = [m for m in matches if m.get("frame_id") in along]
        across = self._source_pad_consensus(
            approach, matching, across_jaws=True
        )
        if len(across) <= len(along) / 2:
            across = {}
        return along, across

    def _center_source_pickup(
        self,
        pickup: np.ndarray,
        approach: np.ndarray,
        matches: list[dict[str, Any]],
    ) -> np.ndarray:
        """Align the checked descent to the plug in the open gripper frame."""
        samples, across = self._source_pad_offsets(approach, matches)
        if not samples:
            self._record(
                "source_pad_no_consensus",
                frame_ids=[item.get("frame_id") for item in matches],
            )
            return pickup
        offsets = list(samples.values())
        x = float(np.median(offsets))
        y = float(np.median(list(across.values()))) if across else 0.0
        # Use the narrow jaw axis only with independent depth support.
        # Bound the combined correction by the original 4 mm limit.
        local = np.array([
            x if abs(x) >= 0.002 else 0.0,
            np.clip(y, -0.002, 0.002) if abs(y) >= 0.001 else 0.0,
        ])
        if not local.any():
            return pickup
        local /= max(1.0, np.linalg.norm(local) / 0.004)
        correction = approach[:2, :2] @ local
        centered = pickup.copy()
        centered[:2, 3] += correction
        self._record(
            "source_usb_centered",
            frame_ids=list(samples),
            measured_offsets_m=offsets,
            jaw_offsets_m=across,
            correction_tool_xy_m=local.tolist(),
            correction_world_xy_m=correction.tolist(),
        )
        return centered

    def _fresh_source_pickup(
        self, identity: str
    ) -> tuple[dict[str, Any] | None, float | None]:
        """Return a recent source pose measured before the handoff wait."""
        cached = self.source_pickup_pose
        if cached is None or cached["identity"] != identity:
            return None, None
        age = time.time() - cached["captured_at"]
        if not 0 <= age <= SOURCE_PICKUP_MAX_AGE_S:
            return None, age
        return cached, age

    def _fixed_detector_pick_tcp_target(
        self, role: str, location: str
    ) -> np.ndarray | None:
        """Return the taught grasp TCP for destination pickup from detector."""
        if role != "destination_arm" or location != "detector":
            return None
        target = self.settings.get("detector_pick_tcp_target") or {}
        if target.get("enabled") is not True:
            return None
        if target.get("role") != "destination_arm":
            raise ValueError(
                "detector_pick_tcp_target.role must be destination_arm"
            )
        return live_scene.rigid(target["T_world_controller_tcp"])

    def _fixed_detector_pick_usb_pose(
        self,
        role: str,
        fixed_pick: np.ndarray,
        observation: live_scene.Observation,
    ) -> tuple[np.ndarray, str]:
        """Build the seated detector USB pose aligned under a taught pick."""
        grasp_nominal = live_scene.rigid(
            self.settings["arms"][role]["T_usb_controller_tcp"]
        )
        pickup_pose = live_scene.rigid(
            fixed_pick @ np.linalg.inv(grasp_nominal)
        )
        target_cfg = self.settings.get("detector_pick_tcp_target") or {}
        configured_z = target_cfg.get("seated_usb_z_world_m")
        if configured_z is not None:
            seated_z = float(configured_z)
            z_source = "configured_seated_usb_z_world_m"
        else:
            registered_usb = observation.fixtures["detector"] @ (
                live_scene.rigid(self.settings["T_detector_usb_target"])
            )
            seated_z = float(registered_usb[2, 3])
            z_source = "registered_detector_usb_target"
        if not np.isfinite(seated_z) or seated_z >= float(fixed_pick[2, 3]):
            raise ValueError(
                "detector_pick_tcp_target seated USB Z must lie below the "
                "taught grasp TCP Z"
            )
        pickup_pose = pickup_pose.copy()
        pickup_pose[0, 3] = float(fixed_pick[0, 3])
        pickup_pose[1, 3] = float(fixed_pick[1, 3])
        pickup_pose[2, 3] = seated_z
        return live_scene.rigid(pickup_pose), z_source

    def _pick_above(
        self,
        role: str,
        location: str,
        target: np.ndarray,
        *,
        fixed_contact: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute the pickup approach pose, honoring taught clearance."""
        if fixed_contact is None:
            return self._above(role, target, location=location)
        above_offset = (
            self.settings.get("detector_pick_tcp_target") or {}
        ).get("above_offset_m")
        if above_offset is None:
            return self._above(role, fixed_contact, location=location)
        offset_m = float(above_offset)
        if (
            not np.isfinite(offset_m)
            or offset_m < self.settings["minimum_lift_m"]
        ):
            raise RuntimeError(
                "detector_pick_tcp_target.above_offset_m provides "
                "insufficient lift"
            )
        above = fixed_contact.copy()
        above[2, 3] += offset_m
        return above

    def _pick(self, role: str, location: str) -> None:
        """Approach an observed USB and verify its lift independently."""
        selected = self._require_selected()
        self.verified_seating = None
        self._verified_seating_basis = None
        self._last_placement_target_usb = None
        fixed_pick = self._fixed_detector_pick_tcp_target(role, location)
        cached, cache_age = (
            self._fresh_source_pickup(selected.identity)
            if role == "source_arm"
            else (None, None)
        )
        reuse_source_pose = cached is not None
        current_observation = self._observe(
            fit_active=not reuse_source_pose and fixed_pick is None
        )
        if reuse_source_pose and self.source_pickup_pose is None:
            reuse_source_pose = False
            current_observation = self._observe(
                fit_active=fixed_pick is None
            )
        observed = current_observation.objects[selected.identity]
        if observed.location != location:
            raise RuntimeError("Selected USB is no longer at the pickup")
        if fixed_pick is not None:
            if self.planner is not None:
                self.planner._inside(role, fixed_pick)
            pickup_pose, seated_z_source = self._fixed_detector_pick_usb_pose(
                role,
                fixed_pick,
                current_observation,
            )
            objects = dict(current_observation.objects)
            objects[selected.identity] = dataclasses.replace(
                observed,
                world_pose=pickup_pose.copy(),
                pose_source="fixed_detector_pick_tcp_target",
            )
            current_observation = dataclasses.replace(
                current_observation, objects=objects
            )
            self.observation = current_observation
            if self.planner is not None:
                self.planner.update(
                    self.observation,
                    active=selected.identity,
                    held_role=None,
                    relative=None,
                )
            self._record(
                "pick_fixed_detector_tcp_selected",
                role=role,
                id=selected.identity,
                location=location,
                T_world_controller_tcp=fixed_pick.tolist(),
                implied_T_world_usb=pickup_pose.tolist(),
                seated_usb_z_world_m=float(pickup_pose[2, 3]),
                seated_usb_z_source=seated_z_source,
                source=str(
                    (
                        self.settings.get("detector_pick_tcp_target") or {}
                    ).get("source", "")
                ),
            )
        else:
            if reuse_source_pose:
                pickup_pose = cached["world_pose"].copy()
                self._record(
                    "source_pickup_pose_reused",
                    id=selected.identity,
                    frame_id=cached["frame_id"],
                    age_s=cache_age,
                )
            registered_fallback = (
                observed.pose_source
                == "registered_slot_after_bundle_occupancy"
            )
            if (
                not reuse_source_pose
                and not observed.pose_measured
                and not registered_fallback
            ):
                raise RuntimeError(
                    "Pickup requires an independently fitted USB pose"
                )
            if not reuse_source_pose:
                if registered_fallback:
                    if location == "source":
                        pickup_pose = current_observation.slots["source"][
                            selected.slot
                        ].copy()
                    elif location == "detector":
                        pickup_pose = current_observation.fixtures[
                            "detector"
                        ] @ live_scene.rigid(
                            self.settings["T_detector_usb_target"]
                        )
                    else:
                        raise RuntimeError(
                            f"No registered fallback pose for {location}"
                        )
                    self._record(
                        "registered_pickup_pose_fallback",
                        role=role,
                        id=selected.identity,
                        location=location,
                        pose_source=observed.pose_source,
                    )
                else:
                    pickup_pose = observed.world_pose
            pickup_pose = self._stabilized_pickup_pose(
                pickup_pose,
                observation=current_observation,
                location=location,
                role=role,
            )
        target = (
            self._fixed_grasp_target(role, fixed_pick)
            if fixed_pick is not None
            else self._grasp_target(role, pickup_pose)
        )
        above = self._pick_above(
            role, location, target, fixed_contact=fixed_pick
        )
        for attempt in range(ONLINE_ATTEMPTS):
            self._record(
                "pick_substage_started",
                role=role,
                attempt=attempt + 1,
                checkpoint="above_selected_usb",
                T_world_tcp=above.tolist(),
            )
            if attempt == 0:
                self._transit(role, reverse=True)
            self._move(role, above)
            recovery_pose = above
            closing = False
            try:
                self._gripper(role, opening=True)
                center_source = (
                    role == "source_arm"
                    and location == "source"
                    and attempt == 0
                )
                matches = (
                    self._refine_fixture_with_wrist(
                        role,
                        location,
                        source_approach=above if center_source else None,
                    )
                    if fixed_pick is None
                    else []
                )
                if matches:
                    refined = self.observation.objects[selected.identity]
                    if refined.location != location:
                        raise RuntimeError(
                            "Wrist refinement changed the selected USB location"
                        )
                    fused = self._fuse_wrist_pickup_pose(
                        pickup_pose,
                        refined.world_pose,
                        role=role,
                        location=location,
                        anchor_measured=observed.pose_measured,
                    )
                    if center_source:
                        fused = self._center_source_pickup(
                            fused, above, matches
                        )
                    pickup_pose = self._stabilized_pickup_pose(
                        fused,
                        observation=self.observation,
                        location=location,
                        role=role,
                    )
                    objects = dict(self.observation.objects)
                    objects[selected.identity] = dataclasses.replace(
                        refined, world_pose=pickup_pose.copy()
                    )
                    self.observation = dataclasses.replace(
                        self.observation, objects=objects
                    )
                    if self.planner is not None:
                        self.planner.update(
                            self.observation,
                            active=selected.identity,
                            held_role=None,
                            relative=None,
                        )
                    target = self._grasp_target(role, pickup_pose)
                    above = self._above(role, target, location=location)
                    self._move(role, above)
                    recovery_pose = above
                if self._wrist_pickup_visual_servo_enabled(location):
                    servo_pickup, servo_target, servo_applied = (
                        self._visual_servo_pickup_target(
                            role, location, pickup_pose, target
                        )
                    )
                    if servo_applied:
                        shift_m = float(
                            np.linalg.norm(
                                servo_target[:2, 3] - target[:2, 3]
                            )
                        )
                        pickup_pose = servo_pickup
                        target = servo_target
                        if fixed_pick is not None:
                            fixed_pick = fixed_pick.copy()
                            fixed_pick[:2, 3] = target[:2, 3]
                        objects = dict(self.observation.objects)
                        objects[selected.identity] = dataclasses.replace(
                            objects[selected.identity],
                            world_pose=pickup_pose.copy(),
                        )
                        self.observation = dataclasses.replace(
                            self.observation, objects=objects
                        )
                        if self.planner is not None:
                            self.planner.update(
                                self.observation,
                                active=selected.identity,
                                held_role=None,
                                relative=None,
                            )
                        above = self._pick_above(
                            role,
                            location,
                            target,
                            fixed_contact=(
                                fixed_pick if fixed_pick is not None else None
                            ),
                        )
                        if shift_m >= WRIST_PICKUP_VISUAL_SERVO_MIN_SHIFT_M:
                            self._move(
                                role,
                                above,
                                insertion=True,
                                smooth_direct=True,
                            )
                        recovery_pose = above
                descent_target = self._move(
                    role,
                    target,
                    insertion=True,
                    smooth_direct=True,
                    thickness_offsets_m=GRASP_THICKNESS_OFFSETS_M,
                )
                motion = self._motion()
                motion.begin_grasp_motion(role)
                try:
                    contact_target = self._probe_grasp_contact(
                        role, descent_target
                    )
                    grasp = np.linalg.inv(pickup_pose) @ contact_target
                    above = self._pick_above(
                        role,
                        location,
                        contact_target,
                        fixed_contact=contact_target
                        if fixed_pick is not None
                        else None,
                    )
                    if location in ("source", "output"):
                        if not hasattr(self, "_pickup_motion_pending"):
                            self._pickup_motion_pending = set()
                        self._pickup_motion_pending.add(location)
                    closing = True
                    self._gripper(role, opening=False)
                    closing = False
                    # Plan the lift with the carried proxy. Its pose is still
                    # a prediction until the observation below confirms it.
                    self.relative = np.linalg.inv(grasp)
                    self._verify_wrist_grasp(role, "closed")
                    self.expected[selected.identity] = role
                    if self.planner is not None:
                        self.planner.update(
                            self.observation,
                            active=selected.identity,
                            held_role=role,
                            relative=self.relative,
                        )
                    settings = self.settings.get("wrist_grasp_verification", {})
                    micro_lifted = settings.get("enabled") is True
                    if micro_lifted:
                        micro_lift = contact_target.copy()
                        micro_lift[2, 3] += float(settings["micro_lift_m"])
                        self._move(role, micro_lift, insertion=True)
                        self._verify_wrist_grasp(role, "micro_lift")
                    self._move(
                        role,
                        above,
                        insertion=True,
                        smooth_approach=not micro_lifted,
                        smooth_direct=micro_lifted,
                    )
                    self._verify_grasp_lift(
                        role,
                        target=contact_target,
                        pickup_pose=pickup_pose,
                    )
                finally:
                    motion.end_grasp_motion(role)
                return
            except live_motion.GripperConfirmationError as error:
                if not closing:
                    raise
                state = self.arms[role].state()
                low, high = self.settings["arms"][role]["open_feedback_range"]
                closed_empty = state.gripper == 1 or (
                    state.gripper == 0
                    and state.gripper_source == "rm_plus_state_info.pos[0]"
                )
                if not closed_empty and not low <= state.gripper <= high:
                    raise
                self._recover_failed_pick(
                    role,
                    recovery_pose=recovery_pose,
                    original_error=error,
                )
                if attempt + 1 >= ONLINE_ATTEMPTS:
                    if getattr(self, "operator", None) is not None:
                        self._park(role)
                        raise _RecoveredEmptyPick(
                            f"Empty pickup at {location}"
                        ) from error
                    raise
                pose_refreshed = False
                if fixed_pick is None:
                    (
                        current_observation,
                        observed,
                        pickup_pose,
                    ) = self._refresh_pick_pose_after_failure(
                        role,
                        location,
                        previous=pickup_pose,
                    )
                    target = self._grasp_target(role, pickup_pose)
                    above = self._above(role, target, location=location)
                    pose_refreshed = True
                else:
                    scene = self._observe(fit_active=False)
                    if scene.objects[selected.identity].location != location:
                        raise RuntimeError("USB moved during pickup recovery")
                self._record(
                    "pick_substage_retry",
                    role=role,
                    failed_attempt=attempt + 1,
                    retained_stage="pick_approach",
                    pose_refreshed=pose_refreshed,
                    error=str(error),
                )

    def _refresh_pick_pose_after_failure(
        self,
        role: str,
        location: str,
        *,
        previous: np.ndarray,
    ) -> tuple[live_scene.Observation, live_scene.Usb, np.ndarray]:
        """Reobserve moved fixtures after retreating from a failed pickup."""
        selected = self._require_selected()
        observation = self._observe(fit_active=True)
        observed = observation.objects[selected.identity]
        if observed.location != location:
            raise RuntimeError(
                "Contact recovery changed the selected USB location"
            )
        registered_fallback = (
            observed.pose_source == "registered_slot_after_bundle_occupancy"
        )
        if observed.pose_measured:
            pickup_pose = observed.world_pose
        elif registered_fallback and location == "source":
            pickup_pose = observation.slots["source"][selected.slot]
            self._record(
                "contact_recovery_registered_pose_fallback",
                role=role,
                id=selected.identity,
                location=location,
                pose_source=observed.pose_source,
            )
        elif registered_fallback and location == "detector":
            pickup_pose = observation.fixtures["detector"] @ live_scene.rigid(
                self.settings["T_detector_usb_target"]
            )
            self._record(
                "contact_recovery_registered_pose_fallback",
                role=role,
                id=selected.identity,
                location=location,
                pose_source=observed.pose_source,
            )
        else:
            raise RuntimeError(
                "Contact recovery requires a measured or registered USB pose"
            )
        pickup_pose = self._stabilized_pickup_pose(
            pickup_pose,
            observation=observation,
            location=location,
            role=role,
        )
        distance, angle = live_scene.errors(previous, pickup_pose)
        self._record(
            "pick_pose_refreshed_after_failure",
            role=role,
            id=selected.identity,
            location=location,
            frame_id=observation.frame_id,
            pose_source=observed.pose_source,
            pose_measured=observed.pose_measured,
            translation_change_m=distance,
            rotation_change_rad=angle,
        )
        return observation, observed, pickup_pose

    def _verify_grasp_lift(
        self,
        role: str,
        *,
        target: np.ndarray,
        pickup_pose: np.ndarray,
    ) -> None:
        """Confirm the full lift with wrist RGB-D or the unobstructed head."""
        current = self._motion().world_tcp(role)
        commanded_lift = float(np.linalg.norm(current[:3, 3] - target[:3, 3]))
        if commanded_lift < self.settings["minimum_lift_m"]:
            raise RuntimeError("The measured grasp lift is below its minimum")
        if getattr(self, "wrist", None) is not None:
            # The raised arm can cover most of the fixed head camera. The
            # calibrated wrist camera measures the same held CAD volume
            # without that self-occlusion, and remains independent of the
            # predicted source pose used to choose its image region.
            try:
                self._verify_wrist_grasp(role, "full_lift")
                method = "wrist_rgbd"
            except RuntimeError as visual_error:
                state = self.arms[role].state()
                low, high = self.settings["arms"][role]["grasp_feedback_range"]
                if not live_motion.gripper_endpoint_matches(
                    state, low, high, opening=False
                ):
                    raise
                method = "gripper_feedback_after_wrist_insufficient"
                self._record(
                    "grasp_lift_gripper_fallback",
                    role=role,
                    gripper=state.gripper,
                    grasp_feedback_range=[low, high],
                    visual_error=str(visual_error),
                )
            self._record(
                "grasp_lift_verified",
                role=role,
                method=method,
                commanded_lift_m=commanded_lift,
            )
            return
        lifted = self._observe().objects[self._require_selected().identity]
        if (
            lifted.location != role
            or not lifted.pose_measured
            or lifted.world_pose[2, 3] - pickup_pose[2, 3]
            < self.settings["minimum_lift_m"]
        ):
            raise RuntimeError(
                "Independent object observation did not confirm lift"
            )
        measured = np.linalg.inv(current) @ lifted.world_pose
        distance, angle = live_scene.errors(self.relative, measured)
        if (
            distance > self.settings["grasp_transform_tolerance_m"]
            or angle > self.settings["grasp_transform_tolerance_rad"]
        ):
            raise RuntimeError("Observed grasp differs from the measured grasp")
        self.relative = measured
        self._record(
            "grasp_lift_verified",
            role=role,
            method="head_rgbd",
            commanded_lift_m=commanded_lift,
        )

    def _recover_failed_pick(
        self,
        role: str,
        *,
        recovery_pose: np.ndarray,
        original_error: Exception,
    ) -> None:
        """Open the empty jaw and retreat to the current pick approach."""
        errors = []
        motion = self.motion
        if motion is None:
            raise RuntimeError("Movement monitor is unavailable")
        try:
            self._gripper(role, opening=True)
        except Exception as error:
            errors.append(f"gripper: {error}")
        motion.begin_grasp_motion(role)
        try:
            self._move(
                role,
                recovery_pose,
                time_scale=4.0,
            )
        except Exception as error:
            errors.append(f"retreat: {error}")
        finally:
            motion.end_grasp_motion(role)
        self._record(
            "pick_failure_local_recovery",
            role=role,
            retained_stage="pick_approach",
            original_error=str(original_error),
            recovery_errors=errors,
            T_world_tcp=recovery_pose.tolist(),
        )
        if errors:
            raise RuntimeError(
                f"{role} local pick recovery failed; "
                f"original error: {original_error}; "
                f"recovery errors: {'; '.join(errors)}"
            ) from original_error

    def _probe_grasp_contact(
        self, role: str, safe_target: np.ndarray
    ) -> np.ndarray:
        """Descend the open jaws with bounded positions and no force input."""
        motion = self._motion()
        current = motion.world_tcp(role)
        clearance = float(self.settings.get("grasp_contact_clearance_m", 0.0))
        floor = safe_target.copy()
        floor[2, 3] -= max(0.0, clearance)
        step = float(self.settings.get("grasp_contact_probe_step_m", 0.0005))
        position_tolerance = float(
            self.settings.get(
                "grasp_contact_probe_position_tolerance_m", 0.0003
            )
        )
        policy = getattr(self, "policy", None)
        time_scale = (
            float(policy.motion_time_scale) if policy is not None else 1.0
        )
        self._record(
            "grasp_contact_probe_started",
            role=role,
            step_m=step,
            position_tolerance_m=position_tolerance,
            floor_z_m=float(floor[2, 3]),
        )
        if current[2, 3] > floor[2, 3] + 1e-9:
            target = current.copy()
            target[2, 3] = floor[2, 3]
            motion.move(
                role,
                target,
                time_scale=time_scale,
                position_tolerance_m=position_tolerance,
                continuous=True,
            )
            current = motion.world_tcp(role)
            self._record(
                "grasp_contact_probe",
                role=role,
                T_world_tcp=current.tolist(),
            )
        self._record(
            "grasp_contact_probe_completed",
            role=role,
            T_world_tcp=current.tolist(),
            target_z_m=float(floor[2, 3]),
        )
        return current

    def _fixed_grasp_target(
        self, role: str, fixed_tcp: np.ndarray
    ) -> np.ndarray:
        """Apply configured vertical grasp clearance to a taught TCP pose."""
        target = live_scene.rigid(fixed_tcp).copy()
        clearance = float(self.settings.get("grasp_contact_clearance_m", 0.0))
        target[2, 3] += clearance
        if clearance:
            self._record(
                "grasp_contact_clearance",
                role=role,
                clearance_m=clearance,
            )
        return target

    def _grasp_target(self, role: str, pickup_pose: np.ndarray) -> np.ndarray:
        """Map the USB pose to the configured vertical grasp clearance."""
        grasp = live_scene.rigid(
            self.settings["arms"][role]["T_usb_controller_tcp"]
        )
        motion = getattr(self, "motion", None)
        if motion is not None:
            current = motion.world_tcp(role)
            _, target, _, _, _ = live_scene.closest_symmetric_usb_pose(
                pickup_pose,
                np.linalg.inv(grasp),
                current,
            )
        else:
            target = pickup_pose @ grasp
        clearance = float(self.settings.get("grasp_contact_clearance_m", 0.0))
        target[2, 3] += clearance
        if clearance:
            self._record(
                "grasp_contact_clearance",
                role=role,
                clearance_m=clearance,
            )
        return target

    def _stabilized_pickup_pose(
        self,
        measured: np.ndarray,
        *,
        observation: live_scene.Observation,
        location: str,
        role: str,
    ) -> np.ndarray:
        """Keep measured translation while binding grasp axes to the fixture."""
        pickup = live_scene.rigid(measured).copy()
        mode = self.settings.get("grasp_orientation_mode", "registered_slot")
        if mode == "measured":
            return pickup
        selected = self._require_selected()
        if location == "source":
            registered = observation.slots["source"][selected.slot]
        elif location == "detector":
            registered = observation.fixtures["detector"] @ live_scene.rigid(
                self.settings["T_detector_usb_target"]
            )
        else:
            raise RuntimeError(
                f"No registered pickup orientation for {location}"
            )
        _, delta_rad = live_scene.errors(pickup, registered)
        pickup[:3, :3] = registered[:3, :3]
        if (
            location == "source"
            and pickup[2, 3]
            < float(registered[2, 3]) - SOURCE_PICKUP_MAX_BELOW_SLOT_Z_M
        ):
            measured_z = float(pickup[2, 3])
            pickup[2, 3] = float(registered[2, 3])
            self._record(
                "pickup_depth_clamped",
                role=role,
                id=selected.identity,
                location=location,
                measured_z_m=measured_z,
                registered_z_m=float(registered[2, 3]),
                applied_z_m=float(pickup[2, 3]),
                max_below_slot_m=SOURCE_PICKUP_MAX_BELOW_SLOT_Z_M,
            )
        delta_m = float(np.linalg.norm(pickup[:3, 3] - registered[:3, 3]))
        self._record(
            "pickup_orientation_stabilized",
            role=role,
            id=selected.identity,
            location=location,
            source="registered_slot",
            measured_orientation_error_rad=delta_rad,
            translation_retained_m=delta_m,
        )
        return live_scene.rigid(pickup)

    def _fuse_wrist_pickup_pose(
        self,
        anchor: np.ndarray,
        refined: np.ndarray,
        *,
        role: str,
        location: str,
        anchor_measured: bool,
    ) -> np.ndarray:
        """Refine source depth while retaining the planned lateral approach."""
        fused = live_scene.rigid(refined).copy()
        anchor = live_scene.rigid(anchor)
        refined_xy = fused[:2, 3].copy()
        if location == "source":
            fused[:3, :3] = anchor[:3, :3]
            fused[:2, 3] = anchor[:2, 3]
        self._record(
            "wrist_pickup_pose_updated",
            role=role,
            location=location,
            anchor_xy_m=anchor[:2, 3].tolist(),
            refined_xy_m=refined_xy.tolist(),
            correction_xy_m=(fused[:2, 3] - refined_xy).tolist(),
            anchor_measured=anchor_measured,
        )
        return live_scene.rigid(fused)

    def _verify_wrist_grasp(self, role: str, stage: str) -> None:
        """Require a held USB match in the calibrated wrist camera."""
        if getattr(self, "wrist", None) is None or self.relative is None:
            return
        if self.cameras is None:
            raise RuntimeError("Wrist camera manager is unavailable")
        settings = self.settings["wrist_grasp_verification"]
        camera_name = self.config["perception"]["camera_role_mapping"][role]
        camera_position = self.config["perception"]["cameras"][camera_name][
            "position"
        ]
        self._wait_wrist_stable(role)
        matches = []
        required = int(settings["minimum_consecutive_matches"])
        last_error = None
        for attempt in range(WRIST_VERIFICATION_ATTEMPTS):
            frames = self.cameras.snapshot_by_position(
                retries=ONLINE_ATTEMPTS,
                timeout_ms=int(self.settings["scene"]["timeout_s"] * 1000),
            )
            frame = frames.get(camera_position)
            if frame is None:
                raise RuntimeError(
                    f"{role} wrist camera {camera_name} produced no frame"
                )
            before = self._motion().world_tcp(role)
            self._save_wrist_evidence(frame, role, stage, attempt)
            try:
                evidence = self.wrist.verify(frame, role, before, self.relative)
            except (OSError, ValueError) as error:
                matches.clear()
                last_error = error
                self._record(
                    "wrist_grasp_retry",
                    role=role,
                    stage=stage,
                    attempt=attempt + 1,
                    error=str(error),
                )
                self.cameras.warmup(frames=2)
                continue
            after = self._motion().world_tcp(role)
            drift_m, drift_rad = live_scene.errors(before, after)
            if (
                drift_m > settings["maximum_tcp_drift_m"]
                or drift_rad > settings["maximum_tcp_drift_rad"]
            ):
                raise RuntimeError(
                    f"{role} moved during wrist verification: "
                    f"{drift_m:.6f} m, {drift_rad:.6f} rad"
                )
            evidence.update(
                stage=stage,
                attempt=attempt + 1,
                tcp_drift_m=drift_m,
                tcp_drift_rad=drift_rad,
            )
            matches.append(evidence)
            self._record("wrist_grasp_verification", **evidence)
            if len(matches) >= required:
                break
            if attempt + 1 < WRIST_VERIFICATION_ATTEMPTS:
                self.cameras.warmup(frames=1)
        if len(matches) < required:
            if stage in ("closed", "micro_lift"):
                motion = self._motion()
                state = self.arms[role].state()
                low, high = self.settings["arms"][role]["grasp_feedback_range"]
                motion.check()
                if live_motion.gripper_endpoint_matches(
                    state, low, high, opening=False
                ):
                    self._record(
                        "wrist_grasp_feedback_fallback",
                        role=role,
                        stage=stage,
                        gripper=state.gripper,
                        grasp_feedback_range=[low, high],
                        visual_error=str(last_error),
                    )
                    return
            raise RuntimeError(
                f"{role} wrist grasp verification failed at {stage}: "
                f"{last_error}"
            ) from last_error
        self._record(
            "wrist_grasp_verified",
            role=role,
            stage=stage,
            matches=len(matches),
            frame_ids=[item["frame_id"] for item in matches],
        )

    def _refine_held_xy_with_wrist(self, role: str, *, stage: str) -> bool:
        """Measure in-hand XY offset without changing grasp orientation."""
        if getattr(self, "wrist", None) is None or self.relative is None:
            return False
        if self.cameras is None:
            raise RuntimeError("Wrist camera manager is unavailable")
        settings = self.settings["wrist_grasp_verification"]
        camera_name = self.config["perception"]["camera_role_mapping"][role]
        camera_position = self.config["perception"]["cameras"][camera_name][
            "position"
        ]
        self._wait_wrist_stable(role)
        shifts: list[np.ndarray] = []
        frame_ids: list[str] = []
        last_error: Exception | None = None
        maximum_world_shift_m = (
            WRIST_XY_MAXIMUM_PLACEMENT_SHIFT_M
            if stage.startswith("placement_")
            else WRIST_XY_MAXIMUM_WORLD_SHIFT_M
        )
        for attempt in range(WRIST_VERIFICATION_ATTEMPTS):
            frames = self.cameras.snapshot_by_position(
                retries=ONLINE_ATTEMPTS,
                timeout_ms=int(self.settings["scene"]["timeout_s"] * 1000),
            )
            frame = frames.get(camera_position)
            if frame is None:
                raise RuntimeError(
                    f"{role} wrist camera {camera_name} produced no frame"
                )
            before = self._motion().world_tcp(role)
            self._save_wrist_evidence(frame, role, f"{stage}_xy", attempt)
            try:
                evidence = self.wrist.verify(
                    frame,
                    role,
                    before,
                    self.relative,
                    refine_xy=True,
                )
            except (OSError, ValueError) as error:
                shifts.clear()
                frame_ids.clear()
                last_error = error
                self._record(
                    "wrist_xy_refinement_retry",
                    role=role,
                    stage=stage,
                    attempt=attempt + 1,
                    error=str(error),
                )
                self.cameras.warmup(frames=2)
                continue
            after = self._motion().world_tcp(role)
            drift_m, drift_rad = live_scene.errors(before, after)
            if (
                drift_m > settings["maximum_tcp_drift_m"]
                or drift_rad > settings["maximum_tcp_drift_rad"]
            ):
                raise RuntimeError(
                    f"{role} moved during wrist XY refinement: "
                    f"{drift_m:.6f} m, {drift_rad:.6f} rad"
                )
            try:
                if (
                    evidence["inlier_fraction"]
                    < WRIST_XY_MINIMUM_INLIER_FRACTION
                ):
                    raise ValueError("XY refinement inliers are insufficient")
                if evidence["inlier_rmse_m"] > WRIST_XY_MAXIMUM_RMSE_M:
                    raise ValueError("XY refinement RMSE is too large")
                if (
                    evidence["alignment_rotation_norm_rad"]
                    > WRIST_XY_MAXIMUM_ROTATION_RAD
                ):
                    raise ValueError("XY refinement rotation is too large")
                predicted = live_scene.rigid(evidence["T_world_predicted_usb"])
                local_shift = np.asarray(
                    evidence["local_alignment_translation_m"], dtype=float
                )
                if (
                    local_shift.shape != (3,)
                    or not np.isfinite(local_shift).all()
                ):
                    raise ValueError("XY refinement shift is invalid")
                world_shift = predicted[:3, :3] @ local_shift
                world_shift[2] = 0.0
                shift_m = float(np.linalg.norm(world_shift))
                if shift_m > maximum_world_shift_m:
                    raise ValueError("XY refinement world shift is too large")
            except ValueError as error:
                shifts.clear()
                frame_ids.clear()
                last_error = error
                self._record(
                    "wrist_xy_refinement_retry",
                    role=role,
                    stage=stage,
                    attempt=attempt + 1,
                    error=str(error),
                )
                self.cameras.warmup(frames=2)
                continue
            shifts.append(world_shift)
            frame_ids.append(str(evidence["frame_id"]))
            self._record(
                "wrist_held_xy_sample",
                role=role,
                stage=stage,
                frame_id=evidence["frame_id"],
                predicted_usb_center_world_m=predicted[:3, 3].tolist(),
                measured_xy_correction_world_m=world_shift.tolist(),
                inlier_fraction=evidence["inlier_fraction"],
                model_coverage=evidence["model_coverage"],
                inlier_rmse_m=evidence["inlier_rmse_m"],
                alignment_rotation_rad=evidence["alignment_rotation_norm_rad"],
                tcp_drift_m=drift_m,
                tcp_drift_rad=drift_rad,
            )
            if len(shifts) >= 2:
                spread = float(np.linalg.norm(shifts[-1] - shifts[-2]))
                if spread <= WRIST_XY_MAXIMUM_SAMPLE_SPREAD_M:
                    break
                shifts = shifts[-1:]
                frame_ids = frame_ids[-1:]
        if len(shifts) < 2:
            self._record(
                "wrist_held_xy_refinement_rejected",
                role=role,
                stage=stage,
                visual_error=str(last_error),
            )
            return False
        correction_world = np.median(np.asarray(shifts[-2:]), axis=0)
        current = self._motion().world_tcp(role)
        predicted_usb = current @ self.relative
        measured_usb = predicted_usb.copy()
        measured_usb[:3, 3] += correction_world
        refined = np.linalg.inv(current) @ measured_usb
        refined[:3, :3] = self.relative[:3, :3]
        tcp_correction = refined[:3, 3] - self.relative[:3, 3]
        correction_m = float(np.linalg.norm(tcp_correction))
        if correction_m > maximum_world_shift_m:
            self._record(
                "wrist_held_xy_refinement_rejected",
                role=role,
                stage=stage,
                visual_error="Refined TCP correction is too large",
                correction_m=correction_m,
                maximum_world_shift_m=maximum_world_shift_m,
            )
            return False
        previous = self.relative
        self.relative = live_scene.rigid(refined)
        if self.planner is not None and self.selected is not None:
            if self.observation is None:
                raise RuntimeError("XY refinement requires an observation")
            self.planner.update(
                self.observation,
                active=self.selected.identity,
                held_role=role,
                relative=self.relative,
            )
        self._record(
            "wrist_held_xy_refined",
            role=role,
            stage=stage,
            frame_ids=frame_ids[-2:],
            sample_spread_m=float(np.linalg.norm(shifts[-1] - shifts[-2])),
            measured_xy_correction_world_m=correction_world.tolist(),
            tcp_correction_m=tcp_correction.tolist(),
            correction_norm_m=correction_m,
            maximum_world_shift_m=maximum_world_shift_m,
            previous_tcp_usb_translation_m=previous[:3, 3].tolist(),
            refined_tcp_usb_translation_m=self.relative[:3, 3].tolist(),
        )
        return True

    def _wait_wrist_stable(self, role: str) -> None:
        """Wait for residual motion to settle before fresh RGB-D frames."""
        motion = self._motion()
        previous = motion.world_tcp(role)
        stable_since = None
        deadline = time.monotonic() + float(
            self.settings["motion"]["settle_timeout_s"]
        )
        while True:
            motion.wait(WRIST_SETTLE_SAMPLE_S)
            current = motion.world_tcp(role)
            distance, rotation = live_scene.errors(previous, current)
            if (
                distance <= WRIST_STABLE_POSITION_M
                and rotation <= WRIST_STABLE_ROTATION_RAD
            ):
                stable_since = stable_since or time.monotonic()
                if time.monotonic() - stable_since >= WRIST_STABLE_WINDOW_S:
                    self._record(
                        "wrist_tcp_stable",
                        role=role,
                        position_step_m=distance,
                        rotation_step_rad=rotation,
                    )
                    return
            else:
                stable_since = None
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"{role} did not settle before wrist verification"
                )
            previous = current

    def _save_wrist_evidence(
        self,
        frame: camera.Frame,
        role: str,
        stage: str,
        attempt: int,
    ) -> None:
        """Retain the exact RGB-D frame that authorized a grasp."""
        import cv2  # noqa: PLC0415 - analysis-only dependency

        directory = self.output / "wrist_grasp"
        directory.mkdir(parents=True, exist_ok=True)
        stem = f"{role}.{stage}.{attempt + 1}"
        # The verifier and fixture matcher fit the undistorted image. Save that
        # exact geometry so projected CAD points can be reviewed without a
        # second, potentially different, rectification step.
        evidence_frame = wrist_grasp.undistort_rgbd(frame)
        color_path = directory / f"{stem}.color.jpg"
        if not cv2.imwrite(str(color_path), evidence_frame.color):
            raise RuntimeError(f"Cannot write {color_path}")
        if evidence_frame.depth is not None:
            depth_path = directory / f"{stem}.depth.png"
            if not cv2.imwrite(str(depth_path), evidence_frame.depth):
                raise RuntimeError(f"Cannot write {depth_path}")

    def _target(self, location: str) -> np.ndarray:
        """Get a registered seating target in the USB CAD frame."""
        observation = self.observation
        if observation is None:
            raise RuntimeError("No current scene registration")
        if location == "detector":
            return observation.fixtures["detector"] @ live_scene.rigid(
                self.settings["T_detector_usb_target"]
            )
        return observation.slots["output"][self._require_selected().slot]

    def _apply_output_head_anchor_offset(
        self,
        role: str,
        target_usb: np.ndarray,
        *,
        location: str,
    ) -> np.ndarray:
        """Compensate systematic head-camera XY drift using taught detector."""
        if role != "destination_arm" or location != "output":
            return target_usb
        insertion = self.settings.get("insertion", {})
        compensated = "T_world_head_camera_compensated" in getattr(
            self, "config", {}
        ).get("perception", {})
        if not insertion.get("use_output_head_anchor_offset", not compensated):
            return target_usb
        fixed_pick = self._fixed_detector_pick_tcp_target(
            "destination_arm", "detector"
        )
        observation = getattr(self, "observation", None)
        if (
            fixed_pick is None
            or observation is None
            or "detector" not in observation.fixtures
            or "T_detector_usb_target" not in self.settings
        ):
            return target_usb
        head_detector_usb = observation.fixtures["detector"] @ (
            live_scene.rigid(self.settings["T_detector_usb_target"])
        )
        raw_delta_xy = fixed_pick[:2, 3] - head_detector_usb[:2, 3]
        norm = float(np.linalg.norm(raw_delta_xy))
        clamped = norm > OUTPUT_HEAD_ANCHOR_MAX_OFFSET_M
        applied_delta_xy = (
            raw_delta_xy * (OUTPUT_HEAD_ANCHOR_MAX_OFFSET_M / norm)
            if clamped
            else raw_delta_xy.copy()
        )
        adjusted = target_usb.copy()
        adjusted[:2, 3] += applied_delta_xy
        self._record(
            "output_head_anchor_offset_applied",
            role=role,
            location=location,
            head_detector_usb_xy_m=head_detector_usb[:2, 3].tolist(),
            taught_detector_pick_xy_m=fixed_pick[:2, 3].tolist(),
            raw_delta_xy_m=raw_delta_xy.tolist(),
            applied_delta_xy_m=applied_delta_xy.tolist(),
            clamped=clamped,
            original_target_usb_xy_m=target_usb[:2, 3].tolist(),
            compensated_target_usb_xy_m=adjusted[:2, 3].tolist(),
        )
        return adjusted

    def _resume_output_residual(self, scene: live_scene.Observation) -> None:
        """Reuse a verified offset only for the same partial tray and layout."""
        history = getattr(self, "_output_history", None)
        if (
            not history
            or not self.complete
            or sorted(self.complete) != history["inventory"]
            or self.settings.get("slide", {}).get("search_mode") != "heuristic"
            or type(history["count"]) is not int
            or not 2 <= history["count"] <= len(self.complete)
        ):
            return
        try:
            prior = live_scene.rigid(history["fixture_pose"])
            local = np.asarray(history["local_xy_m"], dtype=float)
        except (TypeError, ValueError, OverflowError):
            return
        distance, angle = live_scene.errors(prior, scene.fixtures["output"])
        if (
            local.shape != (2,)
            or not np.isfinite(local).all()
            or np.linalg.norm(local) > LEARNED_INSERTION_RESIDUAL_MAX_M
            or distance > LEARNED_INSERTION_RESIDUAL_FIXTURE_MOVE_M
            or angle > LEARNED_INSERTION_RESIDUAL_FIXTURE_ROT_RAD
        ):
            return
        self._learned_insertion_residual["output"] = {
            "local_xy_m": local,
            "fixture_pose": prior,
            "count": history["count"],
        }
        self._record(
            "learned_insertion_residual_restored",
            source_run=history["run"],
            frame_id=scene.frame_id,
            samples=history["count"],
            local_residual_xy_m=local.tolist(),
            fixture_move_m=distance,
            fixture_rotation_rad=angle,
        )

    def _apply_learned_insertion_residual(
        self,
        role: str,
        target_usb: np.ndarray,
        *,
        location: str,
    ) -> np.ndarray:
        """Apply bounded fixture-local XY residual from verified insertions."""
        applied_map = getattr(self, "_last_applied_residual_local", None)
        if applied_map is None:
            applied_map = {}
            self._last_applied_residual_local = applied_map
        if LEARNED_INSERTION_RESIDUAL_ROLES.get(location) != role:
            return target_usb
        fixture = location
        applied_map[fixture] = np.zeros(2, dtype=float)
        learned_map = getattr(self, "_learned_insertion_residual", None)
        if not learned_map or fixture not in learned_map:
            return target_usb
        observation = getattr(self, "observation", None)
        if observation is None or fixture not in observation.fixtures:
            return target_usb
        entry = learned_map[fixture]
        current_fixture = live_scene.rigid(observation.fixtures[fixture])
        prior_fixture = live_scene.rigid(entry["fixture_pose"])
        move_m, rot_rad = live_scene.errors(prior_fixture, current_fixture)
        if (
            move_m > LEARNED_INSERTION_RESIDUAL_FIXTURE_MOVE_M
            or rot_rad > LEARNED_INSERTION_RESIDUAL_FIXTURE_ROT_RAD
        ):
            learned_map.pop(fixture, None)
            self._record(
                "learned_insertion_residual_reset",
                fixture=fixture,
                fixture_move_m=move_m,
                fixture_rotation_rad=rot_rad,
            )
            return target_usb
        local_xy = np.asarray(entry["local_xy_m"], dtype=float).copy()
        norm = float(np.linalg.norm(local_xy))
        if norm > LEARNED_INSERTION_RESIDUAL_MAX_M and norm > 0.0:
            local_xy *= LEARNED_INSERTION_RESIDUAL_MAX_M / norm
        world_delta = current_fixture[:3, :2] @ local_xy
        adjusted = target_usb.copy()
        adjusted[:2, 3] += world_delta[:2]
        applied_map[fixture] = local_xy.copy()
        self._record(
            "learned_insertion_residual_applied",
            role=role,
            fixture=fixture,
            local_residual_xy_m=local_xy.tolist(),
            world_delta_xy_m=world_delta[:2].tolist(),
            samples=int(entry["count"]),
        )
        return adjusted

    def _slide_config(self, fixture: str) -> dict[str, Any]:
        """Return merged slide settings with optional detector overrides."""
        raw = dict(self.settings.get("slide") or {})
        if fixture == "detector":
            overrides = self.settings.get("detector_slide") or {}
            if not isinstance(overrides, dict):
                raise ValueError(
                    "online_backend.detector_slide must be a mapping"
                )
            raw.update(overrides)
        return raw

    def _update_learned_insertion_residual(
        self, fixture: str, result: dict[str, Any]
    ) -> None:
        """Learn an offset only after verifying the released USB in its slot."""
        expected_role = LEARNED_INSERTION_RESIDUAL_ROLES.get(fixture)
        if (
            expected_role is None
            or result.get("outcome") != "reached"
            or result.get("outside_search_radius")
            or result.get("fixture") != fixture
            or result.get("role") != expected_role
            or self._slide_config(fixture).get("search_mode") != "heuristic"
        ):
            return
        observation = getattr(self, "observation", None)
        if observation is None or fixture not in observation.fixtures:
            return
        raw_offset = result.get("offset_xy_m")
        if raw_offset is None:
            return
        offset_world = np.asarray(raw_offset, dtype=float)
        if offset_world.shape != (3,) or not np.isfinite(offset_world).all():
            return
        current_fixture = live_scene.rigid(observation.fixtures[fixture])
        insertion_fixture = live_scene.rigid(result["fixture_at_insertion"])
        movement, rotation = live_scene.errors(
            insertion_fixture, current_fixture
        )
        if (
            movement > LEARNED_INSERTION_RESIDUAL_FIXTURE_MOVE_M
            or rotation > LEARNED_INSERTION_RESIDUAL_FIXTURE_ROT_RAD
        ):
            return
        measured_local = (insertion_fixture[:3, :3].T @ offset_world)[:2]
        servo_map = getattr(self, "_last_placement_visual_servo_world", {})
        servo_world = np.asarray(
            servo_map.get(fixture, np.zeros(3)), dtype=float
        )
        servo_local = (insertion_fixture[:3, :3].T @ servo_world)[:2]
        applied_map = getattr(self, "_last_applied_residual_local", {})
        applied_local = np.asarray(
            applied_map.get(fixture, np.zeros(2)), dtype=float
        )
        total_local = applied_local + servo_local + measured_local
        learned_map = getattr(self, "_learned_insertion_residual", None)
        if learned_map is None:
            learned_map = {}
            self._learned_insertion_residual = learned_map
        previous = learned_map.get(fixture)
        if previous is None:
            alpha = 0.8
            updated = alpha * total_local
            count = 1
        else:
            prior_fixture = live_scene.rigid(previous["fixture_pose"])
            move_m, rot_rad = live_scene.errors(prior_fixture, current_fixture)
            if (
                move_m > LEARNED_INSERTION_RESIDUAL_FIXTURE_MOVE_M
                or rot_rad > LEARNED_INSERTION_RESIDUAL_FIXTURE_ROT_RAD
            ):
                alpha = 0.8
                updated = alpha * total_local
                count = 1
            else:
                alpha = 0.5
                prev_local = np.asarray(previous["local_xy_m"], dtype=float)
                updated = (1.0 - alpha) * prev_local + alpha * total_local
                count = int(previous["count"]) + 1
        norm = float(np.linalg.norm(updated))
        clamped = norm > LEARNED_INSERTION_RESIDUAL_MAX_M
        if clamped and norm > 0.0:
            updated *= LEARNED_INSERTION_RESIDUAL_MAX_M / norm
        learned_map[fixture] = {
            "local_xy_m": updated.copy(),
            "fixture_pose": current_fixture.copy(),
            "count": count,
        }
        self._record(
            "learned_insertion_residual_updated",
            fixture=fixture,
            measured_step_local_xy_m=measured_local.tolist(),
            total_local_xy_m=total_local.tolist(),
            residual_local_xy_m=updated.tolist(),
            clamped=clamped,
            samples=count,
        )

    def _select_placement_target(
        self,
        role: str,
        target_usb: np.ndarray,
        *,
        location: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Choose the 0/180-deg symmetric USB placement closest to the arm."""
        if self.relative is None:
            raise RuntimeError("A verified grasp transform is missing")
        fixed = self._fixed_detector_tcp_target(role, location)
        if fixed is not None:
            adjusted = self._apply_learned_insertion_residual(
                role, fixed, location=location
            )
            fitted = self._fit_placement_tcp_to_envelope(role, adjusted)
            self._record(
                "placement_fixed_release_tcp_selected",
                role=role,
                location=location,
                T_world_controller_tcp=fitted.tolist(),
                source=str(
                    self.settings["insertion"]["detector_tcp_target"].get(
                        "source", ""
                    )
                ),
            )
            return fitted @ self.relative, fitted
        target_usb = self._apply_output_head_anchor_offset(
            role, target_usb, location=location
        )
        target_usb = self._apply_learned_insertion_residual(
            role, target_usb, location=location
        )
        current = self._motion().world_tcp(role)
        (
            chosen_usb,
            chosen_tcp,
            symmetry_deg,
            rotation_rad,
            alternative_rad,
        ) = live_scene.closest_symmetric_usb_pose(
            target_usb, self.relative, current
        )
        fitted_tcp = self._fit_placement_tcp_to_envelope(role, chosen_tcp)
        if not np.array_equal(fitted_tcp, chosen_tcp):
            chosen_tcp = fitted_tcp
            chosen_usb = chosen_tcp @ self.relative
        self._record(
            "placement_symmetry_selected",
            role=role,
            location=location,
            symmetry_deg=symmetry_deg,
            rotation_rad=rotation_rad,
            alternative_rotation_rad=alternative_rad,
        )
        return chosen_usb, chosen_tcp

    def _fixed_detector_tcp_target(
        self, role: str, location: str
    ) -> np.ndarray | None:
        """Return the measured release TCP for source-to-detector placement."""
        if role != "source_arm" or location != "detector":
            return None
        target = self.settings.get("insertion", {}).get(
            "detector_tcp_target", {}
        )
        if target.get("enabled") is not True:
            return None
        if target.get("role") != "source_arm":
            raise ValueError(
                "insertion.detector_tcp_target.role must be source_arm"
            )
        return live_scene.rigid(target["T_world_controller_tcp"])

    def _fit_placement_tcp_to_envelope(
        self, role: str, target: np.ndarray
    ) -> np.ndarray:
        """Clamp a small visual XY correction to the accepted TCP envelope."""
        if self.planner is None:
            return target
        bounds = np.asarray(
            self.settings["arms"][role]["tcp_bounds_world_m"],
            dtype=float,
        )
        safety_margin_m = registered_motion.IK_POSITION_TOLERANCE_M + 1e-6
        fitted = target.copy()
        fitted[:2, 3] = np.clip(
            fitted[:2, 3],
            bounds[0, :2] + safety_margin_m,
            bounds[1, :2] - safety_margin_m,
        )
        correction_m = float(np.linalg.norm(fitted[:3, 3] - target[:3, 3]))
        maximum_m = float(
            self.settings.get("insertion", {}).get(
                "maximum_envelope_clamp_m",
                PLACEMENT_ENVELOPE_CLAMP_M,
            )
        )
        if not np.isfinite(maximum_m) or not 0 < maximum_m <= 0.05:
            raise ValueError(
                "insertion.maximum_envelope_clamp_m must be in 0..0.05"
            )
        if correction_m > maximum_m:
            raise RuntimeError(
                "Refined placement target exceeds the TCP envelope by "
                f"{correction_m:.6f} m; allowed {maximum_m:.6f} m"
            )
        if correction_m:
            self._record(
                "placement_target_envelope_clamped",
                role=role,
                original_T_world_tcp=target.tolist(),
                applied_T_world_tcp=fitted.tolist(),
                correction_m=correction_m,
                maximum_correction_m=maximum_m,
                safety_margin_m=safety_margin_m,
            )
        return fitted

    def _wrist_placement_closed_loop_enabled(self, location: str) -> bool:
        """Return whether insertion should refresh its target in stages."""
        if location != "detector":
            return False
        insertion = self.settings.get("insertion", {})
        refinement = self.settings.get("wrist_fixture_refinement", {})
        return (
            insertion.get("mode") == "bundle_force_position"
            and refinement.get("enabled") is True
            and hasattr(getattr(self, "source", None), "refine_wrist")
        )

    def _wrist_visual_servo_enabled(self, location: str) -> bool:
        """Return whether pre-search wrist visual servoing should run."""
        if location not in ("detector", "output"):
            return False
        insertion = self.settings.get("insertion", {})
        if insertion.get("wrist_visual_servo", True) is False:
            return False
        wrist = getattr(self, "wrist", None)
        return (
            wrist is not None
            and getattr(wrist, "enabled", False) is True
            and getattr(self, "cameras", None) is not None
            and self.relative is not None
        )

    def _wrist_pickup_visual_servo_enabled(self, location: str) -> bool:
        """Return whether open-jaw pickup wrist visual servoing should run."""
        if location not in ("source", "detector"):
            return False
        pickup_cfg = self.settings.get("pickup_visual_servo") or {}
        if pickup_cfg.get("enabled", True) is False:
            return False
        wrist = getattr(self, "wrist", None)
        return (
            wrist is not None
            and getattr(wrist, "enabled", False) is True
            and getattr(self, "cameras", None) is not None
        )

    def _visual_servo_pickup_target(
        self,
        role: str,
        location: str,
        pickup_pose: np.ndarray,
        target: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """Compensate pickup TCP XY using open jaws and standing USB."""
        pickup_cfg = self.settings.get("pickup_visual_servo") or {}
        default_max_corr = (
            WRIST_PICKUP_VISUAL_SERVO_SOURCE_MAX_CORRECTION_M
            if location == "source"
            else WRIST_VISUAL_SERVO_MAX_CORRECTION_M
        )
        max_correction_m = float(
            pickup_cfg.get("max_correction_m", default_max_corr)
        )
        max_spread_m = float(
            pickup_cfg.get(
                "max_sample_spread_m",
                WRIST_VISUAL_SERVO_MAX_SAMPLE_SPREAD_M,
            )
        )
        max_drift_m = float(self.wrist.settings["maximum_tcp_drift_m"])
        max_drift_rad = float(self.wrist.settings["maximum_tcp_drift_rad"])

        self._wait_wrist_stable(role)
        camera_name = self.config["perception"]["camera_role_mapping"][role]
        camera_position = self.config["perception"]["cameras"][camera_name][
            "position"
        ]
        flange_tcp = live_scene.rigid(
            self.config["arms"][role]["T_real_flange_controller_tcp"]
        )
        tcp_camera = np.linalg.inv(flange_tcp) @ self.wrist.transforms[role]
        surface_z = self._fixture_surface_z_world_m(location, pickup_pose)
        predicted_usb = np.array(
            [
                float(pickup_pose[0, 3]),
                float(pickup_pose[1, 3]),
                surface_z + 0.020,
            ],
            dtype=float,
        )

        samples: list[
            tuple[wrist_visual_servo.PickupVisualServoEstimate, np.ndarray]
        ] = []
        last_error = "no_consistent_samples"
        timeout_ms = int(self.settings["scene"]["timeout_s"] * 1000)
        for attempt in range(WRIST_VISUAL_SERVO_ATTEMPTS):
            try:
                frames = self.cameras.snapshot_by_position(
                    retries=ONLINE_ATTEMPTS,
                    timeout_ms=timeout_ms,
                )
                frame = frames.get(camera_position)
                if frame is None:
                    raise ValueError(
                        f"{role} wrist camera {camera_name} produced no frame"
                    )
                before = self._motion().world_tcp(role)
                self._save_wrist_evidence(
                    frame, role, f"pickup_visual_servo_{location}", attempt
                )
                world_camera = before @ tcp_camera
                estimate = wrist_visual_servo.estimate_pickup_xy_error(
                    frame,
                    before,
                    world_camera,
                    predicted_usb,
                    surface_z,
                    max_correction_m=max_correction_m,
                )
                after = self._motion().world_tcp(role)
                drift_m, drift_rad = live_scene.errors(before, after)
                if drift_m > max_drift_m or drift_rad > max_drift_rad:
                    raise ValueError(
                        f"{role} moved during pickup visual servo: "
                        f"{drift_m:.6f} m, {drift_rad:.6f} rad"
                    )
            except (OSError, RuntimeError, ValueError) as error:
                samples.clear()
                last_error = str(error)
                self._record(
                    "pickup_visual_servo_retry",
                    role=role,
                    location=location,
                    attempt=attempt + 1,
                    error=last_error,
                )
                if hasattr(self.cameras, "warmup"):
                    self.cameras.warmup(frames=2)
                continue
            servoed_xy = before[:2, 3] + estimate.delta_xy_world_m
            samples.append((estimate, servoed_xy))
            self._record(
                "pickup_visual_servo_sample",
                role=role,
                location=location,
                attempt=attempt + 1,
                servoed_tcp_xy_world_m=servoed_xy.tolist(),
                **estimate.to_evidence(),
            )
            if len(samples) >= 2:
                spread = float(
                    np.linalg.norm(samples[-1][1] - samples[-2][1])
                )
                if spread <= max_spread_m:
                    break
                last_error = f"sample spread {spread:.5f} m > {max_spread_m}"
                samples = samples[-1:]

        if len(samples) < 2:
            self._record(
                "pickup_visual_servo_skipped",
                role=role,
                location=location,
                reason=last_error,
            )
            return pickup_pose, target, False

        pair = samples[-2:]
        spread_m = float(np.linalg.norm(pair[1][1] - pair[0][1]))
        servoed_xy = np.median(
            np.asarray([pair[0][1], pair[1][1]], dtype=float), axis=0
        )
        applied_delta_xy = servoed_xy - target[:2, 3]
        correction_m = float(np.linalg.norm(applied_delta_xy))
        if not np.isfinite(correction_m) or correction_m > max_correction_m:
            self._record(
                "pickup_visual_servo_skipped",
                role=role,
                location=location,
                reason=(
                    f"target shift {correction_m:.5f} m exceeds "
                    f"{max_correction_m:.5f} m"
                ),
                applied_delta_xy_world_m=applied_delta_xy.tolist(),
            )
            return pickup_pose, target, False

        adjusted_target = target.copy()
        adjusted_target[:2, 3] = servoed_xy
        try:
            fitted_target = self._fit_placement_tcp_to_envelope(
                role, adjusted_target
            )
        except (RuntimeError, ValueError) as error:
            self._record(
                "pickup_visual_servo_skipped",
                role=role,
                location=location,
                reason=str(error),
            )
            return pickup_pose, target, False

        final_delta_xy = fitted_target[:2, 3] - target[:2, 3]
        adjusted_pickup = pickup_pose.copy()
        adjusted_pickup[:2, 3] += final_delta_xy
        self._record(
            "pickup_visual_servo_applied",
            role=role,
            location=location,
            frame_ids=[pair[0][0].frame_id, pair[1][0].frame_id],
            sample_spread_m=spread_m,
            applied_delta_xy_world_m=final_delta_xy.tolist(),
            correction_norm_m=float(np.linalg.norm(final_delta_xy)),
            original_target_tcp_xy_world_m=target[:2, 3].tolist(),
            compensated_target_tcp_xy_world_m=fitted_target[:2, 3].tolist(),
            jaw_gap_m=float(
                0.5 * (pair[0][0].jaw_gap_m + pair[1][0].jaw_gap_m)
            ),
        )
        return adjusted_pickup, fitted_target, True

    def _build_insertion_visual_guide(
        self,
        role: str,
        location: str,
        fixture: str,
        target: np.ndarray,
    ) -> _InsertionVisualGuide | None:
        """Create a non-blocking wrist vision guide if live camera allows."""
        if not self._wrist_visual_servo_enabled(location):
            return None
        insertion = self.settings.get("insertion", {})
        if insertion.get("wrist_search_visual_guidance", True) is False:
            return None
        cameras_map = getattr(self.cameras, "cameras", None)
        if not isinstance(cameras_map, dict):
            return None
        camera_name = self.config["perception"]["camera_role_mapping"][role]
        camera_position = self.config["perception"]["cameras"][camera_name][
            "position"
        ]
        camera_obj = next(
            (
                cam
                for cam in cameras_map.values()
                if getattr(cam, "position", None) == camera_position
                and callable(getattr(cam, "latest", None))
            ),
            None,
        )
        if camera_obj is None:
            return None
        flange_tcp = live_scene.rigid(
            self.config["arms"][role]["T_real_flange_controller_tcp"]
        )
        tcp_camera = np.linalg.inv(flange_tcp) @ self.wrist.transforms[role]
        target_usb = target @ self.relative
        predicted_opening = np.array(
            [
                float(target_usb[0, 3]),
                float(target_usb[1, 3]),
                self._fixture_surface_z_world_m(fixture, target_usb),
            ],
            dtype=float,
        )
        usb_bounds = tuple(
            float(val)
            for val in self.settings.get("scene", {}).get(
                "usb_half_extents_m",
                wrist_visual_servo.DEFAULT_USB_HALF_EXTENTS_M,
            )
        )
        max_correction_m = float(
            insertion.get(
                "wrist_visual_servo_max_correction_m",
                WRIST_VISUAL_SERVO_MAX_CORRECTION_M,
            )
        )
        return _InsertionVisualGuide(
            camera_obj=camera_obj,
            role=role,
            location=location,
            fixture=fixture,
            tcp_camera=tcp_camera,
            tcp_usb=self.relative,
            predicted_opening_world_m=predicted_opening,
            usb_half_extents_m=usb_bounds,
            max_correction_m=max_correction_m,
            record_cb=self._record,
        )

    def _fixture_surface_z_world_m(
        self, fixture: str, target_usb: np.ndarray
    ) -> float:
        """Compute expected top-surface world Z for a placement fixture."""
        observation = getattr(self, "observation", None)
        scene_fixtures = self.settings.get("scene", {}).get("fixtures", {})
        bounds = scene_fixtures.get(fixture, {}).get("bounds_fixture_m")
        if (
            observation is not None
            and fixture in observation.fixtures
            and isinstance(bounds, list)
            and len(bounds) == 2
            and len(bounds[1]) == 3
        ):
            top_local = np.array([0.0, 0.0, float(bounds[1][2]), 1.0])
            top_world = live_scene.rigid(observation.fixtures[fixture]) @ (
                top_local
            )
            if np.isfinite(top_world[2]):
                return float(top_world[2])
        offset = 0.009 if fixture == "detector" else 0.011
        return float(target_usb[2, 3]) - offset

    def _visual_servo_placement_target(
        self,
        role: str,
        location: str,
        fixture: str,
        target_usb: np.ndarray,
        target: np.ndarray,
        axis: np.ndarray,
        servo_height_m: float,
        *,
        already_at_servo: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compensate relative USB-to-opening XY error before insertion."""
        if not already_at_servo:
            servo_pose = self._placement_waypoint(target, axis, servo_height_m)
            self._move(role, servo_pose, insertion=True, smooth_direct=True)
        try:
            self._wait_wrist_stable(role)
        except RuntimeError as error:
            self._record(
                "placement_visual_servo_skipped",
                role=role,
                location=location,
                fixture=fixture,
                reason=str(error),
            )
            return target_usb, target

        insertion = self.settings.get("insertion", {})
        max_correction_m = float(
            insertion.get(
                "wrist_visual_servo_max_correction_m",
                WRIST_VISUAL_SERVO_MAX_CORRECTION_M,
            )
        )
        max_spread_m = float(
            insertion.get(
                "wrist_visual_servo_max_sample_spread_m",
                WRIST_VISUAL_SERVO_MAX_SAMPLE_SPREAD_M,
            )
        )
        wrist_settings = self.settings.get("wrist_grasp_verification", {})
        max_drift_m = float(wrist_settings.get("maximum_tcp_drift_m", 0.002))
        max_drift_rad = float(
            wrist_settings.get("maximum_tcp_drift_rad", 0.01)
        )
        camera_name = self.config["perception"]["camera_role_mapping"][role]
        camera_position = self.config["perception"]["cameras"][camera_name][
            "position"
        ]
        flange_tcp = live_scene.rigid(
            self.config["arms"][role]["T_real_flange_controller_tcp"]
        )
        tcp_camera = np.linalg.inv(flange_tcp) @ self.wrist.transforms[role]
        usb_bounds = tuple(
            float(v)
            for v in self.settings.get("scene", {}).get(
                "usb_half_extents_m",
                wrist_visual_servo.DEFAULT_USB_HALF_EXTENTS_M,
            )
        )
        predicted_opening = np.array(
            [
                float(target_usb[0, 3]),
                float(target_usb[1, 3]),
                self._fixture_surface_z_world_m(fixture, target_usb),
            ],
            dtype=float,
        )

        samples: list[
            tuple[wrist_visual_servo.VisualServoEstimate, np.ndarray]
        ] = []
        last_error: str = "no_consistent_samples"
        timeout_ms = int(self.settings["scene"]["timeout_s"] * 1000)
        for attempt in range(WRIST_VISUAL_SERVO_ATTEMPTS):
            try:
                frames = self.cameras.snapshot_by_position(
                    retries=ONLINE_ATTEMPTS,
                    timeout_ms=timeout_ms,
                )
                frame = frames.get(camera_position)
                if frame is None:
                    raise ValueError(
                        f"{role} wrist camera {camera_name} produced no frame"
                    )
                before = self._motion().world_tcp(role)
                self._save_wrist_evidence(
                    frame, role, f"visual_servo_{fixture}", attempt
                )
                world_camera = before @ tcp_camera
                estimate = wrist_visual_servo.estimate_insertion_xy_error(
                    frame,
                    before,
                    world_camera,
                    self.relative,
                    predicted_opening,
                    fixture,
                    usb_half_extents_m=usb_bounds,
                    max_correction_m=max_correction_m,
                )
                after = self._motion().world_tcp(role)
                drift_m, drift_rad = live_scene.errors(before, after)
                if drift_m > max_drift_m or drift_rad > max_drift_rad:
                    raise ValueError(
                        f"{role} moved during visual servo: "
                        f"{drift_m:.6f} m, {drift_rad:.6f} rad"
                    )
            except (OSError, RuntimeError, ValueError) as error:
                samples.clear()
                last_error = str(error)
                self._record(
                    "placement_visual_servo_retry",
                    role=role,
                    location=location,
                    fixture=fixture,
                    attempt=attempt + 1,
                    error=last_error,
                )
                if hasattr(self.cameras, "warmup"):
                    self.cameras.warmup(frames=2)
                continue
            servoed_xy = before[:2, 3] + estimate.delta_xy_world_m
            samples.append((estimate, servoed_xy))
            self._record(
                "placement_visual_servo_sample",
                role=role,
                location=location,
                fixture=fixture,
                attempt=attempt + 1,
                servoed_tcp_xy_world_m=servoed_xy.tolist(),
                **estimate.to_evidence(),
            )
            if len(samples) >= 2:
                spread = float(
                    np.linalg.norm(samples[-1][1] - samples[-2][1])
                )
                if spread <= max_spread_m:
                    break
                last_error = f"sample spread {spread:.5f} m > {max_spread_m}"
                samples = samples[-1:]

        if len(samples) < 2:
            self._record(
                "placement_visual_servo_skipped",
                role=role,
                location=location,
                fixture=fixture,
                reason=last_error,
            )
            return target_usb, target

        pair = samples[-2:]
        spread_m = float(np.linalg.norm(pair[1][1] - pair[0][1]))
        servoed_xy = np.median(
            np.asarray([pair[0][1], pair[1][1]], dtype=float), axis=0
        )
        applied_delta_xy = servoed_xy - target[:2, 3]
        correction_m = float(np.linalg.norm(applied_delta_xy))
        if not np.isfinite(correction_m) or correction_m > max_correction_m:
            self._record(
                "placement_visual_servo_skipped",
                role=role,
                location=location,
                fixture=fixture,
                reason=(
                    f"target shift {correction_m:.5f} m exceeds "
                    f"{max_correction_m:.5f} m"
                ),
                applied_delta_xy_world_m=applied_delta_xy.tolist(),
            )
            return target_usb, target

        adjusted = target.copy()
        adjusted[:2, 3] = servoed_xy
        try:
            fitted = self._fit_placement_tcp_to_envelope(role, adjusted)
        except (RuntimeError, ValueError) as error:
            self._record(
                "placement_visual_servo_skipped",
                role=role,
                location=location,
                fixture=fixture,
                reason=str(error),
            )
            return target_usb, target

        final_delta_xy = fitted[:2, 3] - target[:2, 3]
        adjusted_usb = fitted @ self.relative
        servo_map = getattr(self, "_last_placement_visual_servo_world", None)
        if servo_map is None:
            servo_map = {}
            self._last_placement_visual_servo_world = servo_map
        servo_map[fixture] = np.array(
            [final_delta_xy[0], final_delta_xy[1], 0.0], dtype=float
        )
        self._record(
            "placement_visual_servo_applied",
            role=role,
            location=location,
            fixture=fixture,
            servo_height_m=servo_height_m,
            frame_ids=[pair[0][0].frame_id, pair[1][0].frame_id],
            sample_spread_m=spread_m,
            applied_delta_xy_world_m=final_delta_xy.tolist(),
            correction_norm_m=float(np.linalg.norm(final_delta_xy)),
            original_target_tcp_xy_world_m=target[:2, 3].tolist(),
            compensated_target_tcp_xy_world_m=fitted[:2, 3].tolist(),
            surface_z_world_m=float(
                0.5
                * (
                    pair[0][0].surface_z_world_m
                    + pair[1][0].surface_z_world_m
                )
            ),
        )
        return adjusted_usb, fitted

    def _placement_axis(self, location: str) -> np.ndarray:
        """Return the measured upward detector insertion normal."""
        if self.observation is None:
            raise RuntimeError("Insertion requires a registered fixture")
        axis = self.observation.fixtures[location][:3, 2].copy()
        length = float(np.linalg.norm(axis))
        if not np.isfinite(length) or length < 0.1:
            raise RuntimeError("Registered insertion axis is invalid")
        axis /= length
        if axis[2] < 0.8:
            raise RuntimeError("Registered insertion axis is not upward")
        return axis

    def _placement_waypoint(
        self, target: np.ndarray, axis: np.ndarray, distance_m: float
    ) -> np.ndarray:
        """Offset an insertion TCP target along the measured fixture normal."""
        waypoint = target.copy()
        waypoint[:3, 3] += axis * float(distance_m)
        return waypoint

    def _placement_above(
        self, role: str, location: str, target: np.ndarray
    ) -> np.ndarray:
        """Use the measured release's blind-search height when configured."""
        if self._fixed_detector_tcp_target(role, location) is not None:
            return self._placement_waypoint(
                target,
                self._placement_axis(location),
                WRIST_PLACEMENT_REFINEMENT_START_M,
            )
        return self._above(role, target, location=location)

    def _closed_loop_placement_descent(
        self,
        role: str,
        location: str,
        target_usb: np.ndarray,
        target: np.ndarray,
        *,
        start_refined: bool = False,
        final_distance_override_m: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Refine once for a taught TCP or in stages for a moving target."""
        insertion = self.settings.get("insertion", {})
        start_m = float(
            insertion.get(
                "wrist_refinement_start_height_m",
                WRIST_PLACEMENT_REFINEMENT_START_M,
            )
        )
        step_m = float(
            insertion.get(
                "wrist_refinement_step_m",
                WRIST_PLACEMENT_REFINEMENT_STEP_M,
            )
        )
        depth_m = float(insertion["detector_target_depth_m"])
        clearance_m = float(insertion["clearance_m"])
        final_distance_m = (
            float(final_distance_override_m)
            if final_distance_override_m is not None
            else depth_m + clearance_m
        )
        require_fixture = (
            insertion.get("require_wrist_refinement", True) is True
        )
        require_grasp = (
            insertion.get("require_wrist_grasp_refinement", False) is True
        )
        if (
            not np.isfinite(start_m)
            or not np.isfinite(step_m)
            or not 0.03 <= start_m <= 0.20
            or not 0.005 <= step_m <= 0.05
        ):
            raise ValueError("Invalid wrist placement refinement distances")
        if start_m <= final_distance_m:
            raise ValueError(
                "Wrist placement refinement must start above insertion"
            )
        self._record(
            "placement_wrist_closed_loop",
            role=role,
            location=location,
            start_height_m=start_m,
            step_height_m=step_m,
            insertion_clearance_m=clearance_m,
            final_height_m=final_distance_m,
            require_fixture_refinement=require_fixture,
            require_grasp_refinement=require_grasp,
        )

        axis = self._placement_axis(location)
        fixed = self._fixed_detector_tcp_target(role, location) is not None
        if not start_refined:
            self._move(
                role,
                self._placement_waypoint(target, axis, start_m),
                insertion=True,
                smooth_direct=True,
            )
        distance_m = start_m
        checkpoint = 0
        while True:
            checkpoint += 1
            if checkpoint > WRIST_PLACEMENT_MAX_CHECKPOINTS:
                raise RuntimeError(
                    "Wrist placement descent exceeded checkpoint limit"
                )
            previous_target = target.copy()
            reused_previous = bool(start_refined and checkpoint == 1)
            if reused_previous:
                fixture_refined = True
                grasp_refined = True
            else:
                fixture_refined = bool(
                    self._refine_fixture_with_wrist(role, location)
                )
                grasp_refined = self._refine_held_xy_with_wrist(
                    role, stage=f"placement_{location}_{checkpoint}"
                )
            allow_head_fallback = (
                self.settings.get("wrist_fixture_refinement", {}).get(
                    "allow_head_registration_fallback"
                )
                is True
            )
            if (
                require_fixture
                and not fixture_refined
                and not allow_head_fallback
            ):
                raise RuntimeError(
                    "Wrist detector refinement failed at "
                    f"{distance_m:.3f} m above insertion"
                )
            if require_grasp and not grasp_refined:
                raise RuntimeError(
                    "Wrist held-object refinement failed at "
                    f"{distance_m:.3f} m above insertion"
                )
            target_usb = self._target(location)
            target_usb, target = self._select_placement_target(
                role, target_usb, location=location
            )
            axis = self._placement_axis(location)
            # A taught release pose does not move with a new hole fit. Keep
            # the upper wrist check and plan directly to the force handoff.
            if fixed and fixture_refined and grasp_refined:
                next_distance_m = final_distance_m
            else:
                next_distance_m = max(final_distance_m, distance_m - step_m)
            waypoint = self._placement_waypoint(target, axis, next_distance_m)
            self._record(
                "placement_wrist_checkpoint",
                role=role,
                location=location,
                checkpoint=checkpoint,
                measured_distance_m=distance_m,
                next_distance_m=next_distance_m,
                fixture_refined=fixture_refined,
                grasp_refined=grasp_refined,
                reused_previous=reused_previous,
                target_shift_m=float(
                    np.linalg.norm(target[:3, 3] - previous_target[:3, 3])
                ),
                target_usb_center_world_m=target_usb[:3, 3].tolist(),
                T_world_tcp=waypoint.tolist(),
            )
            self._move(role, waypoint, insertion=True, smooth_direct=True)
            if next_distance_m <= final_distance_m + 1e-9:
                break
            distance_m = next_distance_m

        clear = self._placement_waypoint(target, axis, final_distance_m)
        return target_usb, target, axis, clear

    def _bundle_insert(
        self,
        motion: live_motion.MotionController,
        role: str,
        location: str,
        fixture: str,
        target: np.ndarray,
        axis: np.ndarray,
        clear: np.ndarray,
        depth_m: float,
        slide: bundle_slide.Settings,
        clearance_m: float,
        *,
        timeout_s: float | None = None,
    ) -> None:
        """Run force-guided insertion and continue searching on recoverable faults."""
        selected = self._require_selected()
        retries = 0
        deadline = (
            None if timeout_s is None else time.monotonic() + float(timeout_s)
        )
        while True:
            remaining_s = (
                None if deadline is None else deadline - time.monotonic()
            )
            if remaining_s is not None and remaining_s <= 0.0:
                timeout_error = live_motion.InsertionTimeout(
                    f"{role} insertion timed out after "
                    f"{float(timeout_s):.2f}s",
                    {
                        "target_depth_m": float(depth_m),
                        "elapsed_s": float(timeout_s) - remaining_s,
                        "timeout_s": float(timeout_s),
                        "stall_retries": retries,
                        "output_retry_stopped": True,
                    },
                )
                self._record(
                    timeout_error.event_name,
                    id=selected.identity,
                    slot=selected.slot,
                    role=role,
                    fixture=fixture,
                    reason=str(timeout_error),
                    **timeout_error.evidence,
                )
                raise timeout_error
            guide = self._build_insertion_visual_guide(
                role, location, fixture, target
            )
            if guide is not None:
                guide.start()
            try:
                kwargs: dict[str, Any] = {}
                if guide is not None:
                    kwargs["visual_hint_provider"] = guide.poll
                if remaining_s is not None:
                    kwargs["timeout_s"] = remaining_s
                result = motion.bundle_insert(
                    role, target, axis, depth_m, slide, clearance_m, **kwargs
                )
            except live_motion.InsertionTimeout as error:
                if guide is not None:
                    guide.stop()
                self._record(
                    error.event_name,
                    id=selected.identity,
                    slot=selected.slot,
                    role=role,
                    fixture=fixture,
                    reason=str(error),
                    stall_retries=retries,
                    **error.evidence,
                )
                raise
            except (
                bundle_slide.InsertionStall,
                live_motion.InsertionError,
            ) as error:
                if guide is not None:
                    guide.stop()
                self._record(
                    error.event_name,
                    id=selected.identity,
                    slot=selected.slot,
                    role=role,
                    fixture=fixture,
                    reason=str(error),
                    stall_retries=retries,
                    **error.evidence,
                )
                if deadline is not None and time.monotonic() >= deadline:
                    elapsed_s = float(timeout_s) + max(
                        0.0, time.monotonic() - deadline
                    )
                    timeout_error = live_motion.InsertionTimeout(
                        f"{role} insertion timed out after "
                        f"{elapsed_s:.2f}s (limit {float(timeout_s):.2f}s)",
                        {
                            "target_depth_m": float(depth_m),
                            "elapsed_s": elapsed_s,
                            "timeout_s": float(timeout_s),
                            "stall_retries": retries,
                            "last_error": str(error),
                            "output_retry_stopped": True,
                        },
                    )
                    self._record(
                        timeout_error.event_name,
                        id=selected.identity,
                        slot=selected.slot,
                        role=role,
                        fixture=fixture,
                        reason=str(timeout_error),
                        **timeout_error.evidence,
                    )
                    raise timeout_error from error
                self._retry_stalled_insertion(
                    motion,
                    error,
                    role=role,
                    fixture=fixture,
                    axis=axis,
                    clear=clear,
                    retries=retries,
                    slide=slide,
                )
                retries += 1
                continue
            finally:
                if guide is not None:
                    guide.stop()
            break
        self._record(
            "bundle_force_insertion",
            role=role,
            fixture=fixture,
            stall_retries=retries,
            **result,
        )
        outcome = result.get("outcome")
        if outcome != "reached":
            raise RuntimeError(f"Unexpected insertion outcome: {outcome}")
        self._last_insertion_evidence = {
            "identity": selected.identity,
            "slot": selected.slot,
            "role": role,
            "fixture": fixture,
            "location": location,
            "outcome": outcome,
            "target_depth_m": result.get("target_depth_m"),
            "measured_insertion_m": result.get("measured_insertion_m"),
            "surface_depth_m": result.get("surface_depth_m"),
            "target_z_confirmed": result.get(
                "stop_confirmation", {}
            ).get("target_z_confirmed", False),
            "direct_tray_entry": result.get("direct_tray_entry", False),
        }
        if (
            fixture in LEARNED_INSERTION_RESIDUAL_ROLES
            and self.observation is not None
            and fixture in self.observation.fixtures
        ):
            offset_xy = result.get("offset_xy_m")
            outside_radius = bool(
                result.get("stop_confirmation", {}).get(
                    "outside_search_radius", False
                )
            )
            if not outside_radius and offset_xy is not None:
                offset_vec = np.asarray(offset_xy, dtype=float)
                if (
                    offset_vec.shape == (3,)
                    and np.isfinite(offset_vec).all()
                    and float(np.linalg.norm(offset_vec)) > slide.radius_m
                ):
                    outside_radius = True
            self._last_insertion_evidence.update(
                offset_xy_m=offset_xy,
                outside_search_radius=outside_radius,
                fixture_at_insertion=self.observation.fixtures[fixture].tolist(),
            )

    def _retry_stalled_insertion(
        self,
        motion: live_motion.MotionController,
        error: bundle_slide.InsertionStall | live_motion.InsertionError,
        *,
        role: str,
        fixture: str,
        axis: np.ndarray,
        clear: np.ndarray,
        retries: int,
        maximum_retries: int | None = None,
        slide: bundle_slide.Settings,
    ) -> None:
        """Retreat safely to the checked clear pose and continue searching."""
        del maximum_retries
        evidence = error.evidence
        depth_m = evidence.get("inserted_depth_m")
        normal_n = evidence.get("normal_N")
        lift_start = evidence.get("tray_lift_start_tcp")
        tray_lift = (
            lift_start is not None
            and evidence.get("phase") == "settle"
            and role == "destination_arm"
            and fixture == "output"
            and self.planner is not None
        )
        self._record(
            "bundle_insertion_stall_retry",
            role=role,
            fixture=fixture,
            retry=retries + 1,
            inserted_depth_m=depth_m,
            normal_N=normal_n,
            lateral_N=evidence.get("lateral_N"),
            moment_Nm=evidence.get("moment_Nm"),
            clear_tcp_world_m=clear[:3, 3].tolist(),
        )
        motion.check()
        if tray_lift:
            stopped = live_scene.rigid(lift_start)
            current = motion.world_tcp(role)
            distance, angle = live_scene.errors(current, stopped)
            lift_m = float((clear[:3, 3] - current[:3, 3]) @ axis)
            if (
                distance <= slide.progress_m
                and angle <= live_motion.TRAY_LIFT_ROTATION_TOLERANCE_RAD
                and lift_m > slide.arrival_m
            ):
                lifted = current.copy()
                lifted[:3, 3] += axis * lift_m
                self._move(role, lifted, insertion=True)
                actual = motion.world_tcp(role)
                self._record(
                    "bundle_tray_rebound_lifted",
                    role=role,
                    lift_m=lift_m,
                    T_world_tcp=actual.tolist(),
                )
        if (
            fixture == "output"
            and role == "destination_arm"
            and evidence.get("output_retry_stopped") is True
            and self.planner is not None
        ):
            self._move(
                role,
                clear,
                insertion=True,
                smooth_approach=True,
                output_retry=True,
            )
        elif (
            fixture == "detector"
            and role == "source_arm"
            and getattr(self, "planner", None) is not None
        ):
            self._move(
                role,
                clear,
                insertion=True,
                smooth_approach=True,
                detector_retry=True,
            )
        else:
            self._move(role, clear, insertion=True, smooth_approach=True)
        self._record(
            "bundle_insertion_stall_retreat_complete",
            role=role,
            fixture=fixture,
            retry=retries + 1,
            retained_grasp=True,
        )

    def _place(self, role: str, location: str) -> None:
        """Place from the measured grasp transform and verify release."""
        selected = self._require_selected()
        self._last_insertion_evidence = None
        self._last_release_evidence = None
        servo_map = getattr(self, "_last_placement_visual_servo_world", None)
        if servo_map is None:
            servo_map = {}
            self._last_placement_visual_servo_world = servo_map
        servo_map.pop("detector" if location == "detector" else "output", None)
        if self.relative is None:
            raise RuntimeError("A verified grasp transform is missing")
        if getattr(self, "wrist", None) is None:
            self._observe()
        else:
            if self.observation is None:
                raise RuntimeError("A held placement needs prior registration")
            age_s = time.time() - self.observation.captured_at
            if not 0 <= age_s <= HELD_PLACEMENT_REGISTRATION_MAX_AGE_S:
                raise RuntimeError("Held placement scene registration is stale")
            self._record(
                "held_placement_registration_reused",
                role=role,
                frame_id=self.observation.frame_id,
                age_s=age_s,
            )
            if self.planner is not None:
                self.planner.update(
                    self.observation,
                    active=selected.identity,
                    held_role=role,
                    relative=self.relative,
                )
        target_usb = self._target(location)
        if location == "detector":
            if self.observation.occupant("detector") is not None:
                raise RuntimeError("Detector is occupied")
        elif any(
            item.location == "output" and item.slot == selected.slot
            for item in self.observation.objects.values()
        ):
            raise RuntimeError("Output slot is occupied")
        target_usb, target = self._select_placement_target(
            role, target_usb, location=location
        )
        above = self._placement_above(role, location, target)
        motion = self._motion()
        motion.begin_grasp_motion(role)
        try:
            self._prealign_placement(role, target)
            self._transit(role)
            self._move(role, above)
            start_refined = False
            if self._refine_fixture_with_wrist(role, location):
                if not (role == "destination_arm" and location == "output"):
                    start_refined = self._refine_held_xy_with_wrist(
                        role, stage=f"placement_{location}"
                    )
                target_usb = self._target(location)
                target_usb, target = self._select_placement_target(
                    role, target_usb, location=location
                )
                refined_above = self._placement_above(role, location, target)
                if not np.array_equal(above, refined_above):
                    above = refined_above
                    self._move(role, above)
            insertion = self.settings.get("insertion", {})
            clear = None
            axis = None
            bundle_mode = insertion.get(
                "mode"
            ) == "bundle_force_position" and hasattr(motion, "bundle_insert")
            fixture = "detector" if location == "detector" else "output"
            visual_servo = bundle_mode and self._wrist_visual_servo_enabled(
                location
            )
            depth_m = 0.0
            servo_height_m: float | None = None
            if bundle_mode:
                depth_m = float(
                    insertion[
                        "detector_target_depth_m"
                        if fixture == "detector"
                        else "tray_target_depth_m"
                    ]
                )
                if visual_servo:
                    servo_height_m = depth_m + float(
                        insertion.get(
                            "wrist_visual_servo_clearance_m",
                            WRIST_VISUAL_SERVO_CLEARANCE_M,
                        )
                    )
            if bundle_mode and self._wrist_placement_closed_loop_enabled(
                location
            ):
                start_h = float(
                    insertion.get(
                        "wrist_refinement_start_height_m",
                        WRIST_PLACEMENT_REFINEMENT_START_M,
                    )
                )
                override_h = (
                    servo_height_m
                    if servo_height_m is not None and servo_height_m < start_h
                    else None
                )
                target_usb, target, axis, clear = (
                    self._closed_loop_placement_descent(
                        role,
                        location,
                        target_usb,
                        target,
                        start_refined=start_refined,
                        final_distance_override_m=override_h,
                    )
                )
                above = self._placement_above(role, location, target)
            if bundle_mode:
                slide = bundle_slide.Settings.load(self._slide_config(fixture))
                output_reobserve = (
                    location == "output" and role == "destination_arm"
                )
                output_timeout_s = float(
                    insertion.get(
                        "output_insertion_timeout_s",
                        OUTPUT_INSERTION_TIMEOUT_S,
                    )
                )
                reobserve_lift_m = float(
                    insertion.get(
                        "output_reobserve_lift_m",
                        OUTPUT_REOBSERVE_LIFT_M,
                    )
                )
                max_reobserve_retries = int(
                    insertion.get(
                        "output_reobserve_max_retries",
                        OUTPUT_REOBSERVE_MAX_RETRIES,
                    )
                )
                reobserve_retries = 0
                while True:
                    if axis is None:
                        axis = self.observation.fixtures[fixture][:3, 2].copy()
                        axis /= np.linalg.norm(axis)
                    if visual_servo and servo_height_m is not None:
                        already_at_servo = (
                            clear is not None
                            and abs(
                                float(
                                    (clear[:3, 3] - target[:3, 3]) @ axis
                                )
                                - servo_height_m
                            )
                            < 1e-4
                        )
                        target_usb, target = (
                            self._visual_servo_placement_target(
                                role,
                                location,
                                fixture,
                                target_usb,
                                target,
                                axis,
                                servo_height_m,
                                already_at_servo=already_at_servo,
                            )
                        )
                        clear = None
                    if clear is None:
                        clear = target.copy()
                        clear[:3, 3] += axis * (
                            depth_m + float(insertion["clearance_m"])
                        )
                        self._record(
                            "placement_target_alignment",
                            role=role,
                            location=location,
                            target_usb_center_world_m=(
                                target_usb[:3, 3].tolist()
                            ),
                            target_tcp_world_m=target[:3, 3].tolist(),
                            clear_tcp_world_m=clear[:3, 3].tolist(),
                            tcp_usb_translation_m=(
                                self.relative[:3, 3].tolist()
                            ),
                        )
                        self._move(
                            role, clear, insertion=True, smooth_direct=True
                        )
                    else:
                        self._record(
                            "placement_target_alignment",
                            role=role,
                            location=location,
                            target_usb_center_world_m=(
                                target_usb[:3, 3].tolist()
                            ),
                            target_tcp_world_m=target[:3, 3].tolist(),
                            clear_tcp_world_m=clear[:3, 3].tolist(),
                            tcp_usb_translation_m=(
                                self.relative[:3, 3].tolist()
                            ),
                        )
                    try:
                        self._bundle_insert(
                            motion,
                            role,
                            location,
                            fixture,
                            target,
                            axis,
                            clear,
                            depth_m,
                            slide,
                            float(insertion["clearance_m"]),
                            timeout_s=(
                                output_timeout_s if output_reobserve else None
                            ),
                        )
                        break
                    except live_motion.InsertionTimeout as error:
                        if not output_reobserve:
                            raise
                        if reobserve_retries >= max_reobserve_retries:
                            self._record(
                                "output_insertion_reobserve_exhausted",
                                id=selected.identity,
                                slot=selected.slot,
                                role=role,
                                fixture=fixture,
                                retries=reobserve_retries,
                                max_retries=max_reobserve_retries,
                                timeout_s=output_timeout_s,
                                reason=str(error),
                            )
                            raise RuntimeError(
                                "Output insertion timed out after "
                                f"{reobserve_retries} re-observation retries: "
                                f"{error}"
                            ) from error
                        reobserve_retries += 1
                        self._record(
                            "output_insertion_timeout_retry",
                            id=selected.identity,
                            slot=selected.slot,
                            role=role,
                            fixture=fixture,
                            retry=reobserve_retries,
                            max_retries=max_reobserve_retries,
                            lift_m=reobserve_lift_m,
                            timeout_s=output_timeout_s,
                            reason=str(error),
                        )
                        lifted = self._output_reobserve_lift_pose(
                            role,
                            motion.world_tcp(role),
                            reobserve_lift_m,
                        )
                        self._move(
                            role,
                            lifted,
                            insertion=True,
                            smooth_approach=True,
                            output_retry=True,
                        )
                        self._reobserve_output_tray(
                            role, retry=reobserve_retries
                        )
                        target_usb = self._target(location)
                        target_usb, target = self._select_placement_target(
                            role, target_usb, location=location
                        )
                        above = self._placement_above(role, location, target)
                        axis = self.observation.fixtures[fixture][:3, 2].copy()
                        axis /= np.linalg.norm(axis)
                        self._prealign_placement(role, target)
                        self._move(role, above)
                        if self._refine_fixture_with_wrist(role, location):
                            target_usb = self._target(location)
                            target_usb, target = (
                                self._select_placement_target(
                                    role, target_usb, location=location
                                )
                            )
                            axis = (
                                self.observation.fixtures[fixture][:3, 2]
                                .copy()
                            )
                            axis /= np.linalg.norm(axis)
                            refined_above = self._placement_above(
                                role, location, target
                            )
                            if not np.array_equal(above, refined_above):
                                above = refined_above
                                self._move(role, above)
                        clear = None
            else:
                self._record(
                    "placement_target_alignment",
                    role=role,
                    location=location,
                    target_usb_center_world_m=target_usb[:3, 3].tolist(),
                    target_tcp_world_m=target[:3, 3].tolist(),
                    tcp_usb_translation_m=self.relative[:3, 3].tolist(),
                )
                self._move(role, target, insertion=True)
            above = self._placement_above(role, location, target)
            self._gripper(role, opening=True)
            self._last_release_evidence = {
                "identity": selected.identity,
                "slot": selected.slot,
                "role": role,
                "location": location,
            }
            self._record(
                "placement_release_confirmed",
                id=selected.identity,
                role=role,
                location=location,
            )
        finally:
            motion.end_grasp_motion(role)
        if self.planner is not None:
            self.planner.released(selected.identity, target_usb)
        self._move(role, above, insertion=True, smooth_direct=True)
        self._last_placement_target_usb = target_usb.copy()
        self.relative = None
        self.expected[selected.identity] = location
        self._park(role)
        self._last_release_evidence["parked_at_unix_s"] = time.time()
        self._record(
            "placement_retreat_confirmed", **self._last_release_evidence
        )
        if location == "detector":
            self._confirm_detector_release()

    def _confirm_detector_release(self) -> None:
        """Resume verification after release without repeating the motion."""
        try:
            self._stable("detector")
        except RuntimeError as error:
            raise RuntimeError(
                f"{self._require_selected().identity} released at detector "
                f"and source_arm parked; seating unconfirmed: {error}"
            ) from error
        self._update_learned_insertion_residual(
            "detector", self._last_insertion_evidence or {}
        )

    def _seating_verification_target(
        self,
        location: str,
        observation: live_scene.Observation,
    ) -> np.ndarray:
        """Return the seating target in the head-camera observation frame."""
        if location == "detector":
            if (
                self._fixed_detector_tcp_target("source_arm", "detector")
                is not None
                and "detector" in observation.fixtures
                and "T_detector_usb_target" in self.settings
            ):
                return observation.fixtures["detector"] @ live_scene.rigid(
                    self.settings["T_detector_usb_target"]
                )
            if getattr(self, "_last_placement_target_usb", None) is not None:
                return self._last_placement_target_usb
        return self._target(location)

    def _placement_occupancy_allowed(
        self, selected: live_scene.Usb, location: str
    ) -> bool:
        """Bind occupancy evidence to this completed insertion and retreat."""
        if location not in ("detector", "output"):
            return False
        detector = location == "detector"
        role = "source_arm" if detector else "destination_arm"
        depth_key = (
            "detector_target_depth_m" if detector else "tray_target_depth_m"
        )
        insertion = self._last_insertion_evidence or {}
        release = self._last_release_evidence or {}
        target = insertion.get("target_depth_m")
        measured = insertion.get("measured_insertion_m")
        tolerance = self._slide_config(location).get(
            "target_z_tolerance_m", bundle_slide.Settings.target_z_tolerance_m
        )
        parked_at = release.get("parked_at_unix_s")
        return (
            self.settings.get("allow_registered_pose_fallback") is True
            and insertion.get("fixture") == location
            and insertion.get("outcome") == "reached"
            and all(
                item.get("identity") == selected.identity
                and item.get("slot") == selected.slot
                and item.get("location") == location
                and item.get("role") == role
                for item in (insertion, release)
            )
            and all(
                type(value) in (float, int) and math.isfinite(value)
                for value in (target, measured, parked_at)
            )
            and target == self.settings.get("insertion", {}).get(depth_key)
            and target > 0
            and abs(measured - target) <= tolerance + 1e-12
            and (
                measured >= target
                or insertion.get("target_z_confirmed") is True
            )
            and parked_at > 0
        )

    def _stable(self, location: str) -> None:
        """Retry visual confirmation without repeating insertion or release."""
        for attempt in range(ONLINE_ATTEMPTS):
            try:
                self._verify_seating_once(location)
                return
            except _SeatingTimeout as error:
                if attempt + 1 == ONLINE_ATTEMPTS:
                    raise
                self._motion().check()
                self._record(
                    "seating_verification_retry",
                    location=location,
                    retry=attempt + 1,
                    reason=str(error),
                )

    def _verify_seating_once(self, location: str) -> None:
        """Require fresh object pose, low velocity and seating dwell."""
        selected = self._require_selected()
        if self.verified_seating == (selected.identity, location):
            return
        duration = (
            self.settings["detector_dwell_s"]
            if location == "detector"
            else self.settings["output_dwell_s"]
        )
        deadline = time.monotonic() + self.settings["verification_timeout_s"]
        since = None
        previous = None
        insertion = self._last_insertion_evidence
        release = self._last_release_evidence
        physical_insertion = (
            isinstance(insertion, dict)
            and insertion.get("location") == location
            and insertion.get("outcome") == "reached"
            and isinstance(release, dict)
            and release.get("identity") == selected.identity
            and release.get("location") == location
        )
        fallback_since = None
        fallback_previous = None
        fallback_samples = 0
        allow_occupancy = self._placement_occupancy_allowed(selected, location)
        occupancy_frames = {}
        occupancy_started = 0.0
        occupancy_motion = _SeatingMotion()
        initial_resume_detector = bool(
            getattr(self, "initial_resume", False) and location == "detector"
        )
        resume_since = None
        resume_motion = _SeatingMotion()
        resume_previous_frame_id = None
        resume_samples = 0
        fallback_gap_s = min(
            5.0, max(2.5, float(self.settings["verification_timeout_s"]) / 3)
        )
        last_fallback_error = None
        observed_frames = 0
        measured_frames = 0
        while time.monotonic() < deadline:
            observation = (
                self._observe(review_output=True)
                if location == "output"
                else self._observe()
            )
            usb = observation.objects[selected.identity]
            if usb.identity != selected.identity or usb.slot != selected.slot:
                raise RuntimeError("Seating observation changed USB or slot")
            observed_frames += 1
            measured_frames += int(usb.pose_measured)
            target = self._seating_verification_target(location, observation)
            tracked_pose = (
                np.linalg.inv(target) @ usb.world_pose
                if location == "output"
                else usb.world_pose
            )
            delta = usb.world_pose[:3, 3] - target[:3, 3]
            _, angle = live_scene.symmetric_usb_errors(usb.world_pose, target)
            valid = (
                usb.location == location
                and usb.pose_measured
                and np.linalg.norm(delta[:2]) <= 0.0005
                and abs(delta[2]) <= 0.0006
                and angle <= np.deg2rad(3)
            )
            last_fallback_error = {
                "xy_m": float(np.linalg.norm(delta[:2])),
                "z_m": float(abs(delta[2])),
                "angle_rad": float(angle),
            }
            if valid and previous is not None:
                elapsed = observation.captured_at - previous[0]
                distance, rotation = live_scene.errors(
                    previous[1], tracked_pose
                )
                valid = (
                    0 < elapsed <= self.settings["stability_max_gap_s"]
                    and distance / elapsed <= 0.004
                    and rotation / elapsed <= 0.15
                )
            else:
                valid = False
            since = (
                observation.captured_at
                if valid and since is None
                else (since if valid else None)
            )
            previous = (
                (observation.captured_at, tracked_pose)
                if usb.pose_measured and usb.location == location
                else None
            )
            if (
                since is not None
                and observation.captured_at - since >= duration
            ):
                self.verified_seating = (selected.identity, location)
                self._verified_seating_basis = "strict"
                self._record(
                    "seating_verified", id=selected.identity, location=location
                )
                return
            within_limits = (
                np.linalg.norm(delta[:2]) <= 0.006
                and abs(delta[2]) <= 0.012
                and angle <= np.deg2rad(12)
            )
            fallback_valid = (
                physical_insertion
                and usb.location == location
                and usb.pose_measured
                and within_limits
            )
            if fallback_valid and fallback_previous is not None:
                elapsed = observation.captured_at - fallback_previous[0]
                distance, rotation = live_scene.errors(
                    fallback_previous[1], tracked_pose
                )
                fallback_valid = (
                    0 < elapsed <= fallback_gap_s
                    and distance / elapsed <= 0.004
                    and rotation / elapsed <= 0.15
                )
            if fallback_valid:
                if fallback_previous is None:
                    fallback_samples = 1
                else:
                    if fallback_since is None:
                        fallback_since = fallback_previous[0]
                    fallback_samples += 1
                fallback_previous = (
                    observation.captured_at,
                    tracked_pose,
                )
            else:
                fallback_since = None
                fallback_previous = None
                fallback_samples = 0
            if (
                fallback_samples >= 2
                and fallback_since is not None
                and observation.captured_at - fallback_since >= duration
            ):
                self.verified_seating = (selected.identity, location)
                self._verified_seating_basis = "physical_insertion"
                self._record(
                    "seating_verified_physical_insertion",
                    id=selected.identity,
                    location=location,
                    verification_basis=(
                        "measured_force_insertion_and_release"
                    ),
                    frame_id=observation.frame_id,
                    strict_pose_error=last_fallback_error,
                    fallback_pose_limits={
                        "xy_m": 0.006,
                        "z_m": 0.012,
                        "angle_rad": float(np.deg2rad(12)),
                    },
                    insertion=insertion,
                    release=release,
                )
                return
            if allow_occupancy:
                if usb.pose_measured and not within_limits:
                    allow_occupancy = False
                occupied = (
                    usb.location == location
                    and within_limits
                    and (
                        usb.pose_measured
                        or usb.pose_source
                        == "registered_slot_after_bundle_occupancy"
                    )
                    and observation.captured_at > release["parked_at_unix_s"]
                    and observation.frame_id not in occupancy_frames
                )
                if (
                    location == "detector"
                    and occupancy_motion.slot is not None
                    and observation.captured_at - occupancy_motion.slot[0]
                    > fallback_gap_s
                ):
                    occupancy_frames.clear()
                    occupancy_motion = _SeatingMotion()
                if occupied and occupancy_motion.update(
                    observation.captured_at,
                    target,
                    usb,
                    fallback_gap_s,
                    relative_to_slot=location == "output",
                ):
                    if not occupancy_frames:
                        occupancy_started = observation.captured_at
                    occupancy_frames[observation.frame_id] = usb.pose_source
                else:
                    occupancy_frames.clear()
                    occupancy_motion = _SeatingMotion()
                if location == "detector":
                    confirmed = (
                        len(occupancy_frames) >= 2
                        and usb.pose_measured
                        and usb.pose_source == "independent_fit"
                        and "registered_slot_after_bundle_occupancy"
                        in occupancy_frames.values()
                    )
                    basis = "insertion_release_park_occupancy_and_fit"
                else:
                    confirmed = len(occupancy_frames) >= 3
                    basis = "insertion_release_park_occupancy"
                dwell = observation.captured_at - occupancy_started
                if confirmed and dwell >= duration:
                    self.verified_seating = (selected.identity, location)
                    self._verified_seating_basis = f"{location}_occupancy"
                    self._record(
                        "seating_verified_physical_insertion",
                        id=selected.identity,
                        location=location,
                        verification_basis=basis,
                        strict_pose_error=last_fallback_error,
                        frame_id=observation.frame_id,
                        frame_sources=occupancy_frames.copy(),
                        dwell_s=dwell,
                        insertion=insertion,
                        release=release,
                    )
                    return
            resume_pose_valid = (
                usb.pose_source == "registered_slot_after_bundle_occupancy"
                or (usb.pose_measured and within_limits)
            )
            resume_valid = (
                initial_resume_detector
                and usb.location == location
                and resume_pose_valid
                and observation.frame_id != resume_previous_frame_id
                and resume_motion.update(
                    observation.captured_at, target, usb, fallback_gap_s
                )
            )
            if resume_valid:
                if resume_since is None:
                    resume_since = observation.captured_at
                resume_samples += 1
                resume_previous_frame_id = observation.frame_id
            else:
                resume_since = None
                resume_motion = _SeatingMotion()
                resume_previous_frame_id = None
                resume_samples = 0
            if (
                resume_samples >= 2
                and resume_since is not None
                and observation.captured_at - resume_since >= duration
            ):
                self.verified_seating = (selected.identity, location)
                self._verified_seating_basis = "initial_resume"
                self._record(
                    "seating_verified_initial_resume",
                    id=selected.identity,
                    location=location,
                    verification_basis="initial_detector_occupancy_stability",
                    frame_id=observation.frame_id,
                    pose_source=usb.pose_source,
                    pose_measured=usb.pose_measured,
                    strict_pose_error=last_fallback_error,
                    fallback_pose_limits={
                        "xy_m": 0.006,
                        "z_m": 0.012,
                        "angle_rad": float(np.deg2rad(12)),
                    },
                )
                return
            self._motion().wait(0.05)
        raise _SeatingTimeout(
            f"{location} independent seating verification timed out "
            f"(usb={selected.identity}, frames={observed_frames}, "
            f"measured={measured_frames}, "
            f"stable_occupancy_frames={len(occupancy_frames)})"
        )

    def _lamp_evidence(
        self,
        observation: live_scene.Observation,
        *,
        force_fresh: bool = False,
    ) -> tuple[str, dict[str, Any]]:
        """Return current lamp evidence without repeating scene registration."""
        age = time.time() - observation.captured_at
        if not force_fresh and 0 <= age <= LAMP_MAX_AGE_S:
            return observation.frame_id, observation.lamp
        if self.cameras is None:
            raise RuntimeError("Head camera is unavailable for lamp evidence")

        for retry in range(1, ONLINE_ATTEMPTS):
            try:
                return self._fresh_lamp()
            except (camera.FrameUnavailable, OSError) as error:
                self._record(
                    "lamp_frame_retry", retry=retry, reason=str(error)
                )
                self._motion().wait(0.02)
        return self._fresh_lamp()

    def _fresh_lamp(self) -> tuple[str, dict[str, Any]]:
        """Read a single fresh lamp frame without resetting the gate."""
        timeout_ms = min(int(self.settings["scene"]["timeout_s"] * 1000), 250)
        frame = self._read_head(max(1, timeout_ms))
        if frame is None:
            frames = self.cameras.snapshot_by_position(
                retries=1, timeout_ms=max(1, timeout_ms)
            )
            frame = frames.get("head")
        if frame is None:
            raise camera.FrameUnavailable("Head camera produced no lamp frame")

        age = time.time() - frame.timestamp
        if not 0 <= age <= LAMP_MAX_AGE_S:
            raise camera.FrameUnavailable(
                f"Head lamp frame is {age * 1000:.1f} ms old"
            )
        classifier = getattr(self.source, "classifier", None)
        if classifier is None:
            raise RuntimeError("Lamp classifier is unavailable")
        lamp = classifier.classify(frame.color)
        if lamp.get("visible") is not True or lamp.get("state") not in (
            "off",
            "green",
            "blue",
        ):
            raise camera.FrameUnavailable(
                f"Fresh lamp classification failed: {lamp}"
            )
        frame_id = frame.frame_id or f"head:{frame.timestamp:.9f}"
        self._record(
            "lamp_observation",
            frame_id=frame_id,
            age_s=age,
            lamp=lamp,
        )
        return frame_id, lamp

    def _update_handoff(self) -> str:
        """Combine current lamp, seating and source parking evidence."""
        selected = self._require_selected()
        if self.gate is None:
            raise RuntimeError("No handoff cycle is armed")
        verified = self.verified_seating == (selected.identity, "detector")
        cached = getattr(self, "observation", None)
        cached_usb = (
            cached.objects.get(selected.identity)
            if cached is not None
            else None
        )
        if (
            getattr(self, "cameras", None) is not None
            and verified
            and cached is not None
            and cached_usb is not None
            and cached_usb.location == "detector"
        ):
            observation = cached
            frame_id, lamp = self._lamp_evidence(
                observation, force_fresh=True
            )
        else:
            observation = self._observe(fit_active=False)
            frame_id, lamp = self._lamp_evidence(observation)
        now = time.monotonic()
        source_settings = self.settings["arms"]["source_arm"]
        released = live_motion.gripper_endpoint_matches(
            self.arms["source_arm"].state(),
            *source_settings["open_feedback_range"],
            opening=True,
        )
        usb = observation.objects[selected.identity]
        seating_target = self._seating_verification_target(
            "detector", observation
        )
        delta_vec = usb.world_pose[:3, 3] - seating_target[:3, 3]
        delta, angle = live_scene.symmetric_usb_errors(
            usb.world_pose, seating_target
        )
        seating_basis = getattr(self, "_verified_seating_basis", None)
        if seating_basis in ("physical_insertion", "detector_occupancy"):
            pose_seated = (
                (seating_basis != "detector_occupancy" or usb.pose_measured)
                and np.linalg.norm(delta_vec[:2]) <= 0.006
                and abs(delta_vec[2]) <= 0.012
                and angle <= np.deg2rad(12)
            )
        elif seating_basis == "initial_resume":
            pose_seated = (
                usb.pose_source == "registered_slot_after_bundle_occupancy"
                or (
                    np.linalg.norm(delta_vec[:2]) <= 0.006
                    and abs(delta_vec[2]) <= 0.012
                    and angle <= np.deg2rad(12)
                )
            )
        else:
            pose_seated = delta <= 0.0006 and angle <= np.deg2rad(3)
        status = self.gate.update(
            lamp,
            frame_id,
            now,
            {
                "cycle_id": selected.identity,
                "monotonic_s": now,
                "seated": bool(
                    usb.location == "detector"
                    and verified
                    and pose_seated
                ),
                "released": bool(released),
                "source_arm_clear": bool(self._parked("source_arm")),
                "independent_pose_evidence": True,
            },
        )
        self._record("handoff", **status)
        if status["handoff_ready"]:
            return "ready"
        if (
            now - (self.handoff_started or now)
            >= self.settings["handoff_timeout_s"]
        ):
            return "timeout"
        return "wait"

    def _choose_plan(
        self, observation: live_scene.Observation
    ) -> live_scene.Observation:
        """Bind a reviewed queue and recheck occupancy before any pickup."""
        while True:
            inventory = usb_plan.Inventory.read(
                observation, self.output_mapping
            )
            if not inventory.source and inventory.detector is None:
                return observation
            if self.relative is not None or not all(
                self._parked(role) for role in live_motion.ROLES
            ):
                raise RuntimeError("Ordering requires both arms parked")
            plan = self.operator.select(
                inventory,
                self._plan_frame.color,
                self.source.registration_evidence,
                self._motion().wait,
            )
            if plan is not None:
                self.plan = plan
                self.output_mapping = plan.mapping
                usb_plan.save_mapping(self.plan_path, plan.mapping)
                self._record(
                    "operator_plan",
                    pairs=plan.pairs(),
                    output_mapping=plan.mapping,
                    model=self.operator.choice,
                    frame_id=observation.frame_id,
                )
            observation = self._observe(
                fit_active=inventory.detector is not None
            )
            if plan is not None:
                return observation

    def _safe_checkpoint(self, stage: str) -> bool:
        """Require measured empty, parked arms before a supervised retry."""
        self._motion().check()
        if self.relative is not None or stage == "place_output":
            return False
        if stage == "place_detector":
            release = self._last_release_evidence or {}
            if not (
                release.get("identity") == self._require_selected().identity
                and release.get("location") == "detector"
                and release.get("parked_at_unix_s")
            ):
                return False
        return all(
            self._parked(role)
            and live_motion.gripper_endpoint_matches(
                self.arms[role].state(),
                *self.settings["arms"][role]["open_feedback_range"],
                opening=True,
            )
            for role in live_motion.ROLES
        )

    def _restart_permit(self, stage: str) -> None:
        """Discard stale green and retain OFF only for this same cycle."""
        selected = self._require_selected()
        gate = self.gate
        self.authorized = False
        self.handoff_started = None
        seen = gate.off_seen and stage not in (
            "wait_source_permission", "pick_source"
        )
        gate.arm(
            selected.identity,
            selected.slot,
            selected.identity,
            time.monotonic(),
            initial_detector_resume=gate.initial_detector_resume,
        )
        gate.off_seen = seen

    def perform(self, stage: str) -> task_graph.SkillResult:
        """Keep the graph at its last successful edge during local recovery."""
        operator = getattr(self, "operator", None)
        if operator is None:
            return self._perform_once(stage)
        failures = self._checkpoint_failures
        retry = False
        while True:
            identity = self.selected.identity if self.selected else ""
            operator.progress(stage, identity, self.complete)
            try:
                if retry and stage in ("pick_detector", "authorize_handoff"):
                    self._stable("detector")
                    while True:
                        status = self._perform_once("check_handoff")["route"]
                        if status == "timeout":
                            raise _PermitUnavailable("Handoff timeout")
                        if status == "ready":
                            break
                        self._motion().wait(0.05)
                    if stage == "pick_detector":
                        self._perform_once("authorize_handoff")
                if retry and stage == "pick_source":
                    self.source_pickup_pose = None
                    self._perform_once("wait_source_permission")
                result = self._perform_once(stage, retry=retry)
                if result["route"] == "timeout":
                    raise _PermitUnavailable("Handoff timeout")
                if stage != "wait_handoff" and result["route"] != "wait":
                    failures.clear()
                return result
            except RuntimeError as error:
                cause = error
                if stage == "place_detector" and isinstance(
                    error.__cause__,
                    (
                        _SceneUnavailable,
                        _SeatingTimeout,
                        camera.FrameUnavailable,
                    ),
                ):
                    cause = error.__cause__
                if not isinstance(
                    cause,
                    (
                        _SceneUnavailable,
                        _SeatingTimeout,
                        _PermitUnavailable,
                        _RecoveredEmptyPick,
                        camera.FrameUnavailable,
                    ),
                ) or not self._safe_checkpoint(stage):
                    raise
                detail = str(cause.__cause__ or cause).split(":")[0]
                reason = re.sub(r"\d+(\.\d+)?", "#", detail)[:100]
                fault = (identity, stage, f"{type(cause).__name__} {reason}")
                count = failures.get(fault, 0) + 1
                failures[fault] = count
                self._record(
                    "agent_checkpoint",
                    stage=stage,
                    id=identity,
                    count=count,
                    error=str(error),
                    completed=sorted(self.complete),
                )
                delay, frames = operator.recover(
                    fault, count, self._motion().wait
                )
                self._motion().wait(delay)
                if frames:
                    self.cameras.warmup(frames=frames)
                if not self._safe_checkpoint(stage):
                    raise
                if stage in (
                    "wait_source_permission",
                    "pick_source",
                    "check_handoff",
                    "authorize_handoff",
                    "pick_detector",
                ):
                    self._restart_permit(stage)
                self._record(
                    "agent_checkpoint_retry",
                    stage=stage,
                    id=identity,
                    count=count,
                    delay_s=delay,
                    frames=frames,
                )
                retry = True

    def _perform_once(
        self, stage: str, *, retry: bool = False
    ) -> task_graph.SkillResult:
        """Execute a skill with fresh inventory and current permits."""
        self._motion().check()
        self._record("skill_started", stage=stage)
        route = "continue"
        operator = getattr(self, "operator", None)
        if stage == "prepare":
            if not retry:
                self._ensure_startup_parking()
            observation = self._observe()
            if (
                getattr(self, "output_mapping", usb_plan.SLOTS)
                != usb_plan.SLOTS
                and all(
                    item.location == "source"
                    for item in observation.objects.values()
                )
            ):
                self.output_mapping = usb_plan.SLOTS
                usb_plan.save_mapping(self.plan_path, self.output_mapping)
                observation = self._observe()
            if any(observation.occupant(role) for role in live_motion.ROLES):
                raise RuntimeError("Initial grippers must be empty")
            self.expected = {
                identity: usb.location
                for identity, usb in observation.objects.items()
            }
            if self.planner is not None:
                self._record(
                    "registered_layout_batch_check_deferred",
                    reason="every_motion_requires_a_complete_checked_path",
                    frame_id=observation.frame_id,
                )
            for usb in observation.objects.values():
                if usb.location == "output":
                    self.selected = usb
                    if self.commissioning:
                        # Commissioning starts with an existing partial batch.
                        # The complete inventory observation confirms occupied
                        # output slots; newly placed objects still pass
                        # _stable() in verify_output before completion.
                        self._record(
                            "preexisting_output_inventory_accepted",
                            id=usb.identity,
                            slot=list(usb.slot),
                            frame_id=observation.frame_id,
                        )
                    else:
                        self._stable("output")
                    self.complete.add(usb.identity)
            self.selected = None
            self._resume_output_residual(observation)
        elif stage == "observe":
            if getattr(self, "_source_refresh_pending", False):
                observation = self._refresh_source()
            else:
                observation = self._observe()
            if operator is not None and operator.pending:
                observation = self._choose_plan(observation)
            plan = getattr(self, "plan", None)
            self.selected = observation.occupant("detector")
            self.initial_resume = self.selected is not None
            if self.selected is None:
                pending = sorted(
                    (
                        item
                        for item in observation.objects.values()
                        if item.location == "source"
                    ),
                    key=lambda item: item.slot,
                )
                if plan is not None:
                    pending = [
                        observation.objects[f"usb_{index}"]
                        for index in plan.order
                        if f"usb_{index}" not in self.complete
                    ]
                self.selected = pending[0] if pending else None
            if self.selected is None:
                if plan is None and any(
                    usb.location != "output"
                    for usb in observation.objects.values()
                ):
                    raise RuntimeError(
                        "Inventory is incomplete at batch completion"
                    )
                route = "complete"
            else:
                if not self.initial_resume:
                    fitted_observation = self._observe()
                    fitted = fitted_observation.objects[self.selected.identity]
                    if fitted.location != "source":
                        raise RuntimeError(
                            f"{fitted.identity} left its expected source"
                        )
                    self.selected = fitted
                    observation = fitted_observation
                self.source_pickup_pose = (
                    {
                        "identity": self.selected.identity,
                        "world_pose": self.selected.world_pose.copy(),
                        "captured_at": observation.captured_at,
                        "frame_id": observation.frame_id,
                    }
                    if self.selected.pose_measured
                    else None
                )
                route = (
                    "detector_to_right"
                    if self.initial_resume
                    else "left_to_detector"
                )
                self.authorized = False
                self.verified_seating = None
                self._verified_seating_basis = None
                self._last_placement_target_usb = None
                self.relative = None
                self.handoff_started = None
                self.gate = detector_vision.VisualHandoffGate(
                    0.25,
                    0.3,
                    0.25,
                    self.settings["handoff_timeout_s"],
                )
                self.gate.arm(
                    self.selected.identity,
                    self.selected.slot,
                    self.selected.identity,
                    time.monotonic(),
                    initial_detector_resume=self.initial_resume,
                )
        elif stage == "wait_source_permission":
            if not self._parked("destination_arm"):
                raise RuntimeError("Receiving arm is not clear")
            observation = self._observe(fit_active=False, recheck_output=True)
            if observation.occupant("detector") is not None:
                raise RuntimeError("Detector is not empty")
            # Visible OFF must be sustained before inserting a source USB.
            # Start the visual gate timeout after scene registration. The
            # preceding observation can take several seconds on the real
            # workcell and must not consume the pre-insertion OFF window.
            self.gate.started = time.monotonic()
            deadline = self.gate.started + self.settings["handoff_timeout_s"]
            while time.monotonic() < deadline:
                if (
                    getattr(self, "cameras", None) is not None
                    and self.gate.last_frame_id is not None
                ):
                    frame_id, lamp = self._lamp_evidence(
                        observation, force_fresh=True
                    )
                else:
                    frame_id, lamp = self._lamp_evidence(observation)
                self.gate.update(lamp, frame_id, time.monotonic())
                if self.gate.off_seen:
                    break
                self._motion().wait(0.05)
            else:
                raise _PermitUnavailable(
                    "Detector did not show stable visible OFF"
                )
        elif stage == "pick_source":
            self._pick("source_arm", "source")
        elif stage == "place_detector":
            if retry:
                self._confirm_detector_release()
            else:
                self._place("source_arm", "detector")
            if operator is not None and operator.hold_detector:
                self._choose_plan(self.observation)
                self.verified_seating = None
                self._verified_seating_basis = None
                self._stable("detector")
                self._restart_permit("check_handoff")
        elif stage == "check_handoff":
            if self.gate is None:
                raise RuntimeError("No handoff cycle is armed")
            if self.initial_resume:
                self._stable("detector")
                self.initial_resume = False
            if self.handoff_started is None:
                self.handoff_started = time.monotonic()
                # The four-second handoff deadline starts after insertion and
                # retreat (or initial detector seating verification), while
                # preserving any pre-insertion OFF evidence.
                self.gate.started = self.handoff_started
            route = self._update_handoff()
        elif stage == "wait_handoff":
            self._motion().wait(0.05)
        elif stage == "authorize_handoff":
            if self._update_handoff() != "ready":
                raise _PermitUnavailable(
                    "Handoff evidence expired before authorization"
                )
            self.authorized = True
        elif stage == "pick_detector":
            if not self.authorized or self._update_handoff() != "ready":
                raise _PermitUnavailable("No current handoff permit")
            self._pick("destination_arm", "detector")
            self.authorized = False
        elif stage == "place_output":
            self._place("destination_arm", "output")
        elif stage == "verify_output":
            self._stable("output")
            identity = self._require_selected().identity
            release = self._last_release_evidence or {}
            if (
                identity not in self.complete
                and release.get("identity") == identity
            ):
                self._update_learned_insertion_residual(
                    "output", self._last_insertion_evidence or {}
                )
            self.complete.add(identity)
            self.authorized = False
        else:
            raise ValueError(f"Unknown task stage: {stage}")
        selected = self.selected
        return {
            "stage": stage,
            "time_s": time.monotonic() - self.started,
            "source_row": 0 if selected is None else selected.slot[0],
            "source_column": 0 if selected is None else selected.slot[1],
            "handoff_authorized": self.authorized,
            "route": route,
            "usb_id": "" if selected is None else selected.identity,
        }

    def close(self) -> None:
        """Stop both arms and close every opened device on all exit paths."""
        if self.motion is not None:
            try:
                self.motion.close()
            except Exception as error:
                self.cleanup_errors.append(f"Motion cleanup: {error}")
        for arm in self.arms.values():
            try:
                arm.close()
            except Exception as error:
                self.cleanup_errors.append(f"Controller cleanup: {error}")
        self.arms.clear()
        if self.cameras is not None:
            try:
                self.cameras.close()
            except Exception as error:
                self.cleanup_errors.append(f"Camera cleanup: {error}")
            self.cameras = None
