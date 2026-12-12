"""Execute paired-slot USB skills using observed objects and measured TCPs."""

from __future__ import annotations

import dataclasses
import json
import os
import time
from collections import abc
from pathlib import Path
from typing import Any

import numpy as np

from common import task_graph
from perception import detector_vision
from sim2real import bundle_slide
from sim2real import camera
from sim2real import live_motion
from sim2real import live_scene
from sim2real import realman
from sim2real import registered_motion
from sim2real import scene_calibrated
from sim2real import wrist_grasp
from simulation import skill_policy

SCENE_OBSERVATION_ATTEMPTS = 6
LAMP_MAX_AGE_S = 0.25
SOURCE_PICKUP_MAX_AGE_S = 10.0
HELD_PLACEMENT_REGISTRATION_MAX_AGE_S = 300.0
GRASP_THICKNESS_OFFSETS_M = (0.0, -0.001, 0.001, -0.002, 0.002)
WRIST_STABLE_POSITION_M = 0.0002
WRIST_STABLE_ROTATION_RAD = 0.001
WRIST_STABLE_WINDOW_S = 0.1
WRIST_SETTLE_SAMPLE_S = 0.02
WRIST_VERIFICATION_ATTEMPTS = 6
WRIST_XY_MINIMUM_INLIER_FRACTION = 0.8
WRIST_XY_MAXIMUM_RMSE_M = 0.0015
WRIST_XY_MAXIMUM_ROTATION_RAD = 0.12
WRIST_XY_MAXIMUM_WORLD_SHIFT_M = 0.008
WRIST_XY_MAXIMUM_PLACEMENT_SHIFT_M = 0.025
WRIST_XY_MAXIMUM_SAMPLE_SPREAD_M = 0.003
WRIST_PLACEMENT_REFINEMENT_START_M = 0.10
WRIST_PLACEMENT_REFINEMENT_STEP_M = 0.03
WRIST_PLACEMENT_MAX_CHECKPOINTS = 32
PLACEMENT_ENVELOPE_CLAMP_M = 0.05
LOCAL_PICK_ATTEMPTS = 2
CAMERA_STREAM_PUBLISH_INTERVAL_S = 0.1


class OnlineBackend:
    """A serial, observed-state TaskBackend for all twelve paired USB slots."""

    def __init__(
        self,
        config: dict[str, Any],
        policy: skill_policy.SkillPolicy,
        output: Path,
        *,
        commissioning: bool = False,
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
        self._pickup_motion_pending: set[str] = set()
        self.source_pickup_pose: dict[str, Any] | None = None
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
        self.events.append(item)
        with (self.output / "evidence.jsonl").open("a") as stream:
            stream.write(json.dumps(item, allow_nan=False) + "\n")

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
            value = self.config.get("perception", {}).get("T_world_head_camera")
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

    def _observe(self, *, fit_active: bool = True) -> live_scene.Observation:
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
        for attempt in range(SCENE_OBSERVATION_ATTEMPTS):
            frames = self.cameras.snapshot_by_position(
                timeout_ms=int(self.settings["scene"]["timeout_s"] * 1000)
            )
            try:
                observation = self.source.observe(frames, context)
            except (OSError, ValueError) as error:
                last_error = error
                motion.check()
                if attempt + 1 < SCENE_OBSERVATION_ATTEMPTS:
                    self._record(
                        "scene_observation_retry",
                        attempt=attempt + 1,
                        error=str(error),
                    )
                    self.cameras.warmup(frames=2)
                continue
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
            break
        if observation is None:
            raise RuntimeError(
                "Scene observation failed after "
                f"{SCENE_OBSERVATION_ATTEMPTS} attempts: {last_error}"
            ) from last_error
        if self._fixtures is None:
            self._fixtures = dict(observation.fixtures)
        for identity, location in self.expected.items():
            if observation.objects[identity].location != location:
                raise RuntimeError(f"{identity} left its expected {location}")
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
        if self.planner is not None:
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
        self._record(
            "observation",
            frame_id=observation.frame_id,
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
        )
        return observation

    def _fixture_drift_exceeded(
        self, name: str, distance_m: float, angle_rad: float
    ) -> bool:
        """Apply the configured drift gate for one fixture class."""
        return distance_m > self.settings.get(
            f"{name}_fixture_drift_m",
            self.settings["fixture_drift_m"],
        ) or angle_rad > self.settings.get(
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
        aligned[:3, :3] = target[:3, :3]
        self._record(
            "placement_prealign",
            role=role,
            measured_rotation_rad=angle,
            T_world_tcp=aligned.tolist(),
        )
        # Keep this direct and local. Rotating during the long transport can
        # select a different seven-axis IK branch and leave its TCP envelope.
        self._move(role, aligned, insertion=True)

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
        allow_unparked_inactive: bool = False,
        thickness_offsets_m: tuple[float, ...] = (0.0,),
        direct_time_scale: float | None = None,
    ) -> np.ndarray:
        """Allow only one moving arm while the other remains parked."""
        inactive = next(item for item in live_motion.ROLES if item != role)
        if not allow_unparked_inactive and not self._parked(inactive):
            raise RuntimeError(
                f"{inactive} is not at its accepted parking pose"
            )
        effective = target
        self._record("move", role=role, T_world_tcp=effective.tolist())
        if self.planner is not None:
            motion = self._motion()
            states = {name: arm.state() for name, arm in self.arms.items()}
            failures = []
            plan = None
            for offset_m in thickness_offsets_m:
                candidate = target.copy()
                candidate[:3, 3] += target[:3, :3] @ np.array(
                    [0.0, 0.0, offset_m]
                )
                try:
                    candidate_plan = self.planner.plan(
                        role, candidate, states, insertion=insertion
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
            self._record(
                "checked_path",
                role=role,
                method=plan.method,
                joint_waypoints=len(plan.joints_rad),
                collision_checks=plan.collision_checks,
                fixtures={
                    name: pose.tolist()
                    for name, pose in self.observation.fixtures.items()
                },
            )
            if direct_time_scale is None:
                motion.execute_plan(
                    plan,
                    time_scale=self.policy.insertion_time_scale
                    if insertion
                    else self.policy.motion_time_scale,
                )
            else:
                motion.move(role, effective, time_scale=direct_time_scale)
            return effective
        self._motion().move(
            role,
            target,
            time_scale=self.policy.insertion_time_scale
            if insertion
            else self.policy.motion_time_scale,
        )
        return target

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
                tuple(entry["slot"]): live_scene.rigid(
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

    def _refine_fixture_with_wrist(self, role: str, fixture: str) -> bool:
        """Refine locally with D405 and retain an explicit fallback."""
        settings = self.settings.get("wrist_fixture_refinement", {})
        if (
            settings.get("enabled") is not True
            or self.observation is None
            or not hasattr(self.source, "refine_wrist")
        ):
            return False
        if self.cameras is None:
            raise RuntimeError("Wrist camera manager is unavailable")
        camera_name = self.config["perception"]["camera_role_mapping"][role]
        camera_position = self.config["perception"]["cameras"][camera_name][
            "position"
        ]
        self._wait_wrist_stable(role)
        matches = []
        required = int(settings["minimum_consecutive_matches"])
        last_error: Exception | None = None
        for attempt in range(WRIST_VERIFICATION_ATTEMPTS):
            frames = self.cameras.snapshot_by_position(
                retries=3,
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
            matches.append(evidence)
            self._record("wrist_fixture_refinement", **evidence)
            if len(matches) >= required:
                break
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
            return False
        first = live_scene.rigid(matches[0]["T_world_fixture"])
        for evidence in matches[1:]:
            distance, angle = live_scene.errors(
                first, live_scene.rigid(evidence["T_world_fixture"])
            )
            if self._fixture_drift_exceeded(fixture, distance, angle):
                raise RuntimeError(
                    "Consecutive wrist fixture refinements disagree"
                )
        if fixture == "source" and role == "source_arm":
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
        return True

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
        observed = current_observation.objects[selected.identity]
        if observed.location != location:
            raise RuntimeError("Selected USB is no longer at the pickup")
        if fixed_pick is not None:
            if self.planner is not None:
                self.planner._inside(role, fixed_pick)
            grasp_nominal = live_scene.rigid(
                self.settings["arms"][role]["T_usb_controller_tcp"]
            )
            pickup_pose = live_scene.rigid(
                fixed_pick @ np.linalg.inv(grasp_nominal)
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
        target = self._grasp_target(role, pickup_pose)
        above = self._pick_above(
            role, location, target, fixed_contact=fixed_pick
        )
        recovery_pose = above
        last_error: Exception | None = None
        for attempt in range(LOCAL_PICK_ATTEMPTS):
            self._record(
                "pick_substage_started",
                role=role,
                attempt=attempt + 1,
                checkpoint="above_selected_usb",
                T_world_tcp=above.tolist(),
            )
            try:
                if attempt == 0:
                    self._transit(role, reverse=True)
                    self._move(role, above)
                else:
                    self._move(role, above)
                self._gripper(role, opening=True)
                if fixed_pick is None and self._refine_fixture_with_wrist(
                    role, location
                ):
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
                    recovery_pose = above
                    self._move(role, above)
                descent_target = self._move(
                    role,
                    target,
                    insertion=True,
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
                    self._gripper(role, opening=False)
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
                    if settings.get("enabled") is True:
                        micro_lift = contact_target.copy()
                        micro_lift[2, 3] += float(settings["micro_lift_m"])
                        self._move(role, micro_lift, insertion=True)
                        self._verify_wrist_grasp(role, "micro_lift")
                    self._move(role, above, insertion=True)
                    self._verify_grasp_lift(
                        role,
                        target=contact_target,
                        pickup_pose=pickup_pose,
                    )
                finally:
                    motion.end_grasp_motion(role)
                return
            except Exception as error:
                self._recover_failed_pick(
                    role,
                    recovery_pose=recovery_pose,
                    original_error=error,
                )
                last_error = error
                if attempt + 1 >= LOCAL_PICK_ATTEMPTS:
                    raise
                pose_refreshed = False
                if fixed_pick is None and isinstance(
                    error,
                    live_motion.GripperConfirmationError,
                ):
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
                    recovery_pose = above
                    pose_refreshed = True
                self._record(
                    "pick_substage_retry",
                    role=role,
                    failed_attempt=attempt + 1,
                    retained_stage="pick_approach",
                    pose_refreshed=pose_refreshed,
                    error=str(last_error),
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
                direct_time_scale=4.0,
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
        time_scale = float(
            self.settings.get("grasp_contact_probe_time_scale", 4.0)
        )
        self._record(
            "grasp_contact_probe_started",
            role=role,
            step_m=step,
            position_tolerance_m=position_tolerance,
            floor_z_m=float(floor[2, 3]),
        )
        while current[2, 3] > floor[2, 3] + 1e-9:
            target = current.copy()
            target[2, 3] = max(floor[2, 3], current[2, 3] - step)
            motion.move(
                role,
                target,
                time_scale=time_scale,
                position_tolerance_m=position_tolerance,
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

    def _grasp_target(self, role: str, pickup_pose: np.ndarray) -> np.ndarray:
        """Map the USB pose to the configured vertical grasp clearance."""
        grasp = live_scene.rigid(
            self.settings["arms"][role]["T_usb_controller_tcp"]
        )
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
        delta_m, delta_rad = live_scene.errors(pickup, registered)
        pickup[:3, :3] = registered[:3, :3]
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
                retries=3,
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
                retries=3,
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
            fitted = self._fit_placement_tcp_to_envelope(role, fixed)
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
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Refresh the wrist target every three centimetres above the hole."""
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
        final_distance_m = depth_m + clearance_m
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
        self._move(
            role,
            self._placement_waypoint(target, axis, start_m),
            insertion=True,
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
            fixture_refined = self._refine_fixture_with_wrist(role, location)
            grasp_refined = self._refine_held_xy_with_wrist(
                role, stage=f"placement_{location}_{checkpoint}"
            )
            if require_fixture and not fixture_refined:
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
                target_shift_m=float(
                    np.linalg.norm(target[:3, 3] - previous_target[:3, 3])
                ),
                target_usb_center_world_m=target_usb[:3, 3].tolist(),
                T_world_tcp=waypoint.tolist(),
            )
            self._move(role, waypoint, insertion=True)
            if next_distance_m <= final_distance_m + 1e-9:
                break
            distance_m = next_distance_m

        clear = self._placement_waypoint(target, axis, final_distance_m)
        return target_usb, target, axis, clear

    def _bundle_insert_with_retraction(
        self,
        motion: live_motion.MotionController,
        role: str,
        location: str,
        fixture: str,
        target_usb: np.ndarray,
        target: np.ndarray,
        axis: np.ndarray,
        clear: np.ndarray,
        depth_m: float,
        slide: bundle_slide.Settings,
        clearance_m: float,
        insertion: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Retry insertion after a vertical force-triggered recovery lift."""
        maximum_retractions = insertion.get("maximum_force_retractions", 3)
        if (
            type(maximum_retractions) is not int
            or not 1 <= maximum_retractions <= 5
        ):
            raise ValueError(
                "insertion.maximum_force_retractions must be an integer in 1..5"
            )
        retractions = 0
        while True:
            result = motion.bundle_insert(
                role,
                target,
                axis,
                depth_m,
                slide,
                clearance_m,
            )
            self._record(
                "bundle_force_insertion",
                role=role,
                fixture=fixture,
                retraction_count=retractions,
                **result,
            )
            outcome = result.get("outcome")
            if outcome == "reached":
                self._last_insertion_evidence = {
                    "role": role,
                    "fixture": fixture,
                    "location": location,
                    "outcome": outcome,
                    "target_depth_m": result.get("target_depth_m"),
                    "measured_insertion_m": result.get(
                        "measured_insertion_m"
                    ),
                    "surface_depth_m": result.get("surface_depth_m"),
                }
                return target_usb, target, axis, clear
            if outcome != "force_retracted":
                raise RuntimeError(
                    f"Unexpected bundle insertion outcome: {outcome}"
                )
            retractions += 1
            self._record(
                "bundle_force_retraction_recovery",
                role=role,
                fixture=fixture,
                retraction_count=retractions,
                maximum_force_retractions=maximum_retractions,
                **result,
            )
            if retractions >= maximum_retractions:
                raise RuntimeError(
                    "Insertion force limit was reached after "
                    f"{retractions} recovery lifts"
                )

            target_usb = self._target(location)
            target_usb, target = self._select_placement_target(
                role, target_usb, location=location
            )
            if self._wrist_placement_closed_loop_enabled(location):
                target_usb, target, axis, clear = (
                    self._closed_loop_placement_descent(
                        role, location, target_usb, target
                    )
                )
            else:
                axis = self.observation.fixtures[fixture][:3, 2].copy()
                axis /= np.linalg.norm(axis)
                clear = target.copy()
                clear[:3, 3] += axis * (depth_m + clearance_m)
                self._move(role, clear, insertion=True)

    def _place(self, role: str, location: str) -> None:
        """Place from the measured grasp transform and verify release."""
        selected = self._require_selected()
        self._last_insertion_evidence = None
        self._last_release_evidence = None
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
            if self._refine_fixture_with_wrist(role, location):
                self._refine_held_xy_with_wrist(
                    role, stage=f"placement_{location}"
                )
                target_usb = self._target(location)
                target_usb, target = self._select_placement_target(
                    role, target_usb, location=location
                )
                above = self._placement_above(role, location, target)
                self._move(role, above)
            insertion = self.settings.get("insertion", {})
            clear = None
            axis = None
            if (
                insertion.get("mode") == "bundle_force_position"
                and hasattr(motion, "bundle_insert")
                and self._wrist_placement_closed_loop_enabled(location)
            ):
                target_usb, target, axis, clear = (
                    self._closed_loop_placement_descent(
                        role, location, target_usb, target
                    )
                )
                above = self._placement_above(role, location, target)
            self._record(
                "placement_target_alignment",
                role=role,
                location=location,
                target_usb_center_world_m=target_usb[:3, 3].tolist(),
                target_tcp_world_m=target[:3, 3].tolist(),
                tcp_usb_translation_m=self.relative[:3, 3].tolist(),
            )
            if insertion.get("mode") == "bundle_force_position" and hasattr(
                motion, "bundle_insert"
            ):
                fixture = "detector" if location == "detector" else "output"
                depth_m = float(
                    insertion[
                        "detector_target_depth_m"
                        if fixture == "detector"
                        else "tray_target_depth_m"
                    ]
                )
                if axis is None:
                    axis = self.observation.fixtures[fixture][:3, 2].copy()
                    axis /= np.linalg.norm(axis)
                slide = bundle_slide.Settings.load(self.settings["slide"])
                if clear is None:
                    clear = target.copy()
                    clear[:3, 3] += axis * (
                        depth_m + float(insertion["clearance_m"])
                    )
                    self._move(role, clear, insertion=True)
                target_usb, target, axis, clear = (
                    self._bundle_insert_with_retraction(
                        motion,
                        role,
                        location,
                        fixture,
                        target_usb,
                        target,
                        axis,
                        clear,
                        depth_m,
                        slide,
                        float(insertion["clearance_m"]),
                        insertion,
                    )
                )
            else:
                self._move(role, target, insertion=True)
            above = self._placement_above(role, location, target)
            self._gripper(role, opening=True)
            self._last_release_evidence = {
                "identity": selected.identity,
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
        self._move(role, above, insertion=True)
        self._last_placement_target_usb = target_usb.copy()
        self.relative = None
        self.expected[selected.identity] = location
        self._park(role)
        if location == "detector":
            self._stable(location)

    def _stable(self, location: str) -> None:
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
        initial_resume_detector = bool(
            getattr(self, "initial_resume", False) and location == "detector"
        )
        resume_since = None
        resume_previous = None
        resume_previous_frame_id = None
        resume_samples = 0
        fallback_gap_s = min(
            5.0, max(2.5, float(self.settings["verification_timeout_s"]) / 3)
        )
        last_fallback_error = None
        while time.monotonic() < deadline:
            observation = self._observe()
            usb = observation.objects[selected.identity]
            target = (
                self._last_placement_target_usb
                if location == "detector"
                and getattr(self, "_last_placement_target_usb", None)
                is not None
                else self._target(location)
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
            if previous is not None:
                elapsed = observation.captured_at - previous[0]
                distance, rotation = live_scene.errors(
                    previous[1], usb.world_pose
                )
                valid = (
                    valid
                    and 0 < elapsed <= self.settings["stability_max_gap_s"]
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
            previous = (observation.captured_at, usb.world_pose)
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
            fallback_valid = (
                physical_insertion
                and usb.location == location
                and usb.pose_measured
                and np.linalg.norm(delta[:2]) <= 0.006
                and abs(delta[2]) <= 0.012
                and angle <= np.deg2rad(12)
            )
            if fallback_valid and fallback_previous is not None:
                elapsed = observation.captured_at - fallback_previous[0]
                distance, rotation = live_scene.errors(
                    fallback_previous[1], usb.world_pose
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
                    usb.world_pose,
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
            resume_pose_valid = (
                usb.pose_source == "registered_slot_after_bundle_occupancy"
                or (
                    usb.pose_measured
                    and np.linalg.norm(delta[:2]) <= 0.006
                    and abs(delta[2]) <= 0.012
                    and angle <= np.deg2rad(12)
                )
            )
            resume_valid = (
                initial_resume_detector
                and usb.location == location
                and resume_pose_valid
            )
            if resume_valid and resume_previous is not None:
                elapsed = observation.captured_at - resume_previous[0]
                distance, rotation = live_scene.errors(
                    resume_previous[1], usb.world_pose
                )
                resume_valid = (
                    observation.frame_id != resume_previous_frame_id
                    and 0 < elapsed <= fallback_gap_s
                    and distance / elapsed <= 0.004
                    and rotation / elapsed <= 0.15
                )
            if resume_valid:
                if resume_previous is None:
                    resume_samples = 1
                else:
                    if resume_since is None:
                        resume_since = resume_previous[0]
                    resume_samples += 1
                resume_previous = (
                    observation.captured_at,
                    usb.world_pose,
                )
                resume_previous_frame_id = observation.frame_id
            else:
                resume_since = None
                resume_previous = None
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
        raise RuntimeError(
            f"{location} independent seating verification timed out"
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

        frame = None
        connected = getattr(self.cameras, "cameras", None)
        if isinstance(connected, abc.Mapping):
            head = next(
                (
                    item
                    for item in connected.values()
                    if getattr(item, "position", None) == "head"
                ),
                None,
            )
            if head is not None:
                timeout_ms = min(
                    int(self.settings["scene"]["timeout_s"] * 1000), 250
                )
                frame = head.read(timeout_ms=max(1, timeout_ms))
        if frame is None:
            timeout_ms = min(
                int(self.settings["scene"]["timeout_s"] * 1000), 250
            )
            frames = self.cameras.snapshot_by_position(
                retries=1, timeout_ms=max(1, timeout_ms)
            )
            frame = frames.get("head")
        if frame is None:
            raise RuntimeError("Head camera produced no fresh lamp frame")

        age = time.time() - frame.timestamp
        if not 0 <= age <= LAMP_MAX_AGE_S:
            raise RuntimeError(f"Head lamp frame is {age * 1000:.1f} ms old")
        classifier = getattr(self.source, "classifier", None)
        if classifier is None:
            raise RuntimeError("Lamp classifier is unavailable")
        lamp = classifier.classify(frame.color)
        if lamp.get("visible") is not True or lamp.get("state") not in (
            "off",
            "green",
            "blue",
        ):
            raise RuntimeError(f"Fresh lamp classification failed: {lamp}")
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
        seating_target = (
            self._last_placement_target_usb
            if getattr(self, "_last_placement_target_usb", None) is not None
            else self._target("detector")
        )
        delta_vec = usb.world_pose[:3, 3] - seating_target[:3, 3]
        delta, angle = live_scene.symmetric_usb_errors(
            usb.world_pose, seating_target
        )
        seating_basis = getattr(self, "_verified_seating_basis", None)
        if seating_basis == "physical_insertion":
            pose_seated = (
                np.linalg.norm(delta_vec[:2]) <= 0.006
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

    def perform(self, stage: str) -> task_graph.SkillResult:
        """Execute a skill with fresh inventory and current permits."""
        self._motion().check()
        self._record("skill_started", stage=stage)
        route = "continue"
        if stage == "prepare":
            self._ensure_startup_parking()
            observation = self._observe()
            if any(observation.occupant(role) for role in live_motion.ROLES):
                raise RuntimeError("Initial grippers must be empty")
            self.expected = {
                identity: usb.location
                for identity, usb in observation.objects.items()
            }
            if self.planner is not None:
                states = {name: arm.state() for name, arm in self.arms.items()}
                self.planner.synchronize(states)
                self.planner.check_layout(self.policy.approach_height_m)
                self._record("registered_layout_reachability_passed")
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
        elif stage == "observe":
            observation = self._observe()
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
                self.selected = pending[0] if pending else None
            if self.selected is None:
                if any(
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
            observation = self._observe(fit_active=False)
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
                raise RuntimeError("Detector did not show stable visible OFF")
        elif stage == "pick_source":
            self._pick("source_arm", "source")
        elif stage == "place_detector":
            self._place("source_arm", "detector")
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
                raise RuntimeError(
                    "Handoff evidence expired before authorization"
                )
            self.authorized = True
        elif stage == "pick_detector":
            if not self.authorized or self._update_handoff() != "ready":
                raise RuntimeError("No current handoff permit")
            self._pick("destination_arm", "detector")
            self.authorized = False
        elif stage == "place_output":
            self._place("destination_arm", "output")
        elif stage == "verify_output":
            self._stable("output")
            self.complete.add(self._require_selected().identity)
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
