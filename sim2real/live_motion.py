"""Serialize Cartesian motion and monitor both arms during slow perception."""

from __future__ import annotations

import math
import threading
import time
from typing import TYPE_CHECKING
from typing import Any

import numpy as np
from scipy.spatial import transform

from sim2real import bundle_slide
from sim2real import live_scene

if TYPE_CHECKING:
    from sim2real import registered_motion

ROLES = ("source_arm", "destination_arm")
FORCE_READ_ATTEMPTS = 5
FORCE_READ_RETRY_S = 0.02
FRAME_VERIFY_PERIOD_S = 0.5
GRIPPER_PROTECTION_GRACE_S = 2.0
GRIPPER_TRANSIENT_FAULT_LIMIT_S = 1.0
RM_PLUS_GRASP_MIN_FEEDBACK = 2
RM_PLUS_GRASP_MAX_FEEDBACK = 40
UNCHECKED_CARTESIAN_MAX_ROTATION_RAD = math.radians(30.0)
UNCHECKED_CARTESIAN_MAX_TCP_Z_UP = 0.25
BUNDLE_CONTROL_PERIOD_S = 0.02
BUNDLE_MIN_DT_S = 0.005
BUNDLE_MAX_DT_S = 0.10
BUNDLE_GUARD_PERIOD_S = 0.20


class GripperConfirmationError(RuntimeError):
    """The measured gripper endpoint did not confirm the commanded action."""


class CheckedMotionError(RuntimeError):
    """A checked path failed and the current pose needs reassessment."""


def gripper_endpoint_matches(
    state: Any,
    low: int,
    high: int,
    *,
    opening: bool,
) -> bool:
    """Return whether feedback confirms an opening or closing endpoint."""
    if low <= state.gripper <= high:
        return True
    return (
        opening
        and state.gripper_source == "rm_plus_state_info.pos[0]"
        and state.gripper_motion_state == 2
    ) or (
        not opening
        and RM_PLUS_GRASP_MIN_FEEDBACK
        <= state.gripper
        < RM_PLUS_GRASP_MAX_FEEDBACK
    )


def gripper_command(config: dict[str, Any], role: str, *, opening: bool) -> int:
    """Select a configured endpoint for a discrete open or close action."""
    arm = (config.get("arms") or {}).get(role) or {}
    online = config.get("online_backend") or {}
    settings = (online.get("arms") or {}).get(role) or {}
    if settings.get("gripper_mode") != "open_close":
        raise ValueError(
            f"online_backend.arms.{role}.gripper_mode must be 'open_close'"
        )
    for name in ("gripper_open_command", "gripper_close_command"):
        value = arm.get(name)
        if type(value) is not int or not 1 <= value <= 1000:
            raise ValueError(
                f"arms.{role}.{name} must be an integer in 1..1000"
            )
    if arm["gripper_open_command"] == arm["gripper_close_command"]:
        raise ValueError(
            f"arms.{role}.gripper_open_command and gripper_close_command "
            "must differ"
        )
    return arm["gripper_open_command" if opening else "gripper_close_command"]


def verify_frames(
    frames: dict[str, Any], arm_config: dict[str, Any], role: str
) -> None:
    """Require the accepted TCP and the unshifted World work frame."""
    if (
        frames["tool"]["name"] != arm_config["tool_frame_name"]
        or frames["work"]["name"] != "World"
        or max(
            live_scene.errors(
                live_scene.pose_matrix(frames["tool"]["pose"]),
                live_scene.rigid(arm_config["T_real_flange_controller_tcp"]),
            )
        )
        > 1e-6
        or max(
            live_scene.errors(
                live_scene.pose_matrix(frames["work"]["pose"]),
                np.eye(4),
            )
        )
        > 1e-6
    ):
        raise RuntimeError(f"{role} controller tool/work frame differs")


class MotionController:
    """Own bounded moves, gripper polling, force monitoring and stop cleanup."""

    def __init__(self, arms: dict[str, Any], config: dict[str, Any]) -> None:
        """Start state monitoring without touching either force sensor."""
        self.arms = arms
        self.config = config
        self.settings = config["online_backend"]["motion"]
        self._fault: str | None = None
        self._fault_lock = threading.Lock()
        self._load_lock = threading.Lock()
        self._load_action_role: str | None = None
        self._startup_transient = True
        self._protection_role: str | None = None
        self._protection_until = 0.0
        self._load_reference = {role: np.zeros(6) for role in ROLES}
        self._closed = threading.Event()
        self._bias = {role: np.zeros(6) for role in ROLES}
        self._last_frame_verify = {role: -math.inf for role in ROLES}
        self._last_gripper_poll = {role: -math.inf for role in ROLES}
        self._bundle_active_role: str | None = None
        self._last_poll = time.monotonic()
        self._thread: threading.Thread | None = None
        try:
            self._poll()
            self._thread = threading.Thread(
                target=self._monitor, name="usb-state-monitor", daemon=True
            )
            self._thread.start()
        except BaseException:
            self.stop()
            raise

    def _force(self, role: str) -> np.ndarray:
        """Read one fixed compensated frame; never fall back to raw data."""
        for attempt in range(FORCE_READ_ATTEMPTS):
            force = self.arms[role].force()
            values = None if force is None else force.work_frame
            result = np.asarray(values, dtype=float)
            if result.shape == (6,) and np.isfinite(result).all():
                return result
            if attempt + 1 < FORCE_READ_ATTEMPTS:
                time.sleep(FORCE_READ_RETRY_S)
        raise RuntimeError(f"{role} compensated force data is unavailable")

    def _world_wrench(self, role: str, wrench: np.ndarray) -> np.ndarray:
        """Rotate a controller World wrench into the application world axes."""
        rotation = live_scene.rigid(
            self.config["arms"][role]["T_world_real_base"]
        )[:3, :3]
        return np.concatenate(
            (rotation @ wrench[:3], rotation @ wrench[3:])
        )

    def _poll(self) -> None:
        """Read every arm and reject missing state or feedback."""
        last_verify = getattr(self, "_last_frame_verify", None)
        if last_verify is None:
            last_verify = {name: -math.inf for name in ROLES}
            self._last_frame_verify = last_verify
        last_gripper = getattr(self, "_last_gripper_poll", None)
        if last_gripper is None:
            last_gripper = {name: -math.inf for name in ROLES}
            self._last_gripper_poll = last_gripper
        with self._load_lock:
            bundle_role = getattr(self, "_bundle_active_role", None)
        for role in ROLES:
            if time.monotonic() - last_verify[role] >= FRAME_VERIFY_PERIOD_S:
                verify_frames(
                    self.arms[role].frame_transforms(),
                    self.config["arms"][role],
                    role,
                )
                last_verify[role] = time.monotonic()
            with self._load_lock:
                transient = (
                    self._load_action_role == role
                    or getattr(self, "_startup_transient", False)
                )
                if (
                    self._protection_role == role
                    and time.monotonic() > self._protection_until
                ):
                    self._protection_role = None
                confirming = (
                    transient or self._protection_role == role
                )
            now_poll = time.monotonic()
            fast_pose = (
                self._fast_arm_pose(role)
                if (
                    bundle_role == role
                    and now_poll - last_gripper[role] < BUNDLE_GUARD_PERIOD_S
                )
                else None
            )
            if fast_pose is not None:
                tcp_pose, raw_joints = fast_pose
            else:
                state = self.arms[role].state(
                    allow_current_protection=confirming
                )
                tcp_pose = state.tcp_pose
                raw_joints = state.joints
                last_gripper[role] = now_poll
                motion_state = state.gripper_motion_state
                with self._load_lock:
                    transient_since = getattr(
                        self, "_gripper_transient_since", None
                    )
                    if transient_since is None:
                        transient_since = {name: None for name in ROLES}
                        self._gripper_transient_since = transient_since
                    if motion_state == 6:
                        if not confirming:
                            raise RuntimeError(
                                f"{role} gripper motion fault outside "
                                "a confirmation window"
                            )
                        now = time.monotonic()
                        since = transient_since[role]
                        if since is None:
                            transient_since[role] = now
                        elif (
                            now - since > GRIPPER_TRANSIENT_FAULT_LIMIT_S
                        ):
                            raise RuntimeError(
                                f"{role} gripper motion fault persisted for "
                                f"{now - since:.3f} s"
                            )
                    else:
                        transient_since[role] = None
            live_scene.pose_matrix(tcp_pose)
            joints = np.asarray(raw_joints, dtype=float)
            limits = np.asarray(
                self.config["online_backend"]["arms"][role]["joint_limits_deg"]
            )
            if (
                joints.shape != (7,)
                or not np.isfinite(joints).all()
                or np.any(joints < limits[:, 0])
                or np.any(joints > limits[:, 1])
            ):
                raise RuntimeError(f"{role} joint limit or state violation")
        self._last_poll = time.monotonic()

    def _monitor(self) -> None:
        """Monitor while the owner waits for vision or graph work."""
        interval = float(self.settings["monitor_period_s"])
        while not self._closed.wait(interval):
            try:
                self._poll()
            except Exception as error:
                with self._fault_lock:
                    self._fault = f"{type(error).__name__}: {error}"
                self.stop()
                return

    def check(self) -> None:
        """Refuse commands after any watchdog error or delayed feedback."""
        with self._fault_lock:
            fault = self._fault
        if fault:
            raise RuntimeError(f"Motion monitor stopped the run: {fault}")
        if self._closed.is_set():
            raise RuntimeError("Motion controller is closed")
        if (
            time.monotonic() - self._last_poll
            > self.settings["feedback_timeout_s"]
        ):
            self.stop()
            raise RuntimeError("Motion feedback deadline expired")

    def wait(self, duration_s: float) -> None:
        """Wait with continuous monitor checks and an interruptible deadline."""
        deadline = time.monotonic() + duration_s
        while time.monotonic() < deadline:
            self.check()
            self._closed.wait(min(0.02, max(0, deadline - time.monotonic())))
        self.check()

    def _fast_arm_pose(
        self, role: str
    ) -> tuple[tuple[float, ...], tuple[float, ...]] | None:
        """Read pose and joints without gripper I/O when supported."""
        arm = self.arms[role]
        if callable(getattr(type(arm), "arm_pose", None)):
            return arm.arm_pose()
        return None

    def world_tcp(self, role: str) -> np.ndarray:
        """Read the controller TCP expressed in the measured world frame."""
        self.check()
        fast = self._fast_arm_pose(role)
        tcp_pose = self.arms[role].state().tcp_pose if fast is None else fast[0]
        base = live_scene.rigid(self.config["arms"][role]["T_world_real_base"])
        return base @ live_scene.pose_matrix(tcp_pose)

    def _inside(self, role: str, pose: np.ndarray) -> None:
        """Check measured world TCP positions against accepted motion bounds."""
        bounds = np.asarray(
            self.config["online_backend"]["arms"][role]["tcp_bounds_world_m"]
        )
        if np.any(pose[:3, 3] < bounds[0]) or np.any(pose[:3, 3] > bounds[1]):
            raise RuntimeError(f"{role} target leaves accepted TCP bounds")

    def move(
        self,
        role: str,
        target: np.ndarray,
        *,
        time_scale: float = 1.0,
        position_tolerance_m: float | None = None,
        rotation_tolerance_rad: float | None = None,
    ) -> None:
        """Follow short Cartesian lines while monitoring both arms."""
        self.check()
        action_position_tolerance = (
            float(position_tolerance_m)
            if position_tolerance_m is not None
            else float(self.settings["position_tolerance_m"])
        )
        action_rotation_tolerance = (
            float(rotation_tolerance_rad)
            if rotation_tolerance_rad is not None
            else float(self.settings["rotation_tolerance_rad"])
        )
        start = self.world_tcp(role)
        target = live_scene.rigid(target)
        self._inside(role, start)
        self._inside(role, target)
        distance, angle = live_scene.errors(start, target)
        if angle > UNCHECKED_CARTESIAN_MAX_ROTATION_RAD:
            raise RuntimeError(
                f"{role} Cartesian move requires a collision-checked path: "
                f"rotation {angle:.3f} rad exceeds "
                f"{UNCHECKED_CARTESIAN_MAX_ROTATION_RAD:.3f} rad"
            )
        if target[2, 2] > UNCHECKED_CARTESIAN_MAX_TCP_Z_UP:
            raise RuntimeError(
                f"{role} Cartesian target reverses the downward TCP axis"
            )
        count = max(
            1,
            math.ceil(distance / self.settings["maximum_step_m"]),
            math.ceil(angle / self.settings["maximum_step_rad"]),
        )
        interpolator = transform.Slerp(
            [0, 1],
            transform.Rotation.from_matrix(
                np.stack([start[:3, :3], target[:3, :3]])
            ),
        )
        base_inverse = np.linalg.inv(
            live_scene.rigid(self.config["arms"][role]["T_world_real_base"])
        )
        speed = min(
            int(self.settings["speed_percent"]),
            max(1, int(self.settings["speed_percent"] / time_scale)),
        )
        for fraction in np.linspace(0, 1, count + 1)[1:]:
            self.check()
            waypoint = np.eye(4)
            waypoint[:3, :3] = interpolator(float(fraction)).as_matrix()
            waypoint[:3, 3] = (
                start[:3, 3] * (1 - fraction) + target[:3, 3] * fraction
            )
            code = self.arms[role].move_linear(
                live_scene.pose_values(base_inverse @ waypoint), speed=speed
            )
            if code != 0:
                self.stop()
                raise RuntimeError(f"{role} Cartesian move rejected: {code}")
            deadline = time.monotonic() + self.settings["settle_timeout_s"]
            while True:
                self.check()
                position, rotation = live_scene.errors(
                    self.world_tcp(role), waypoint
                )
                if (
                    position <= action_position_tolerance
                    and rotation <= action_rotation_tolerance
                ):
                    break
                if time.monotonic() >= deadline:
                    self.stop()
                    raise RuntimeError(f"{role} Cartesian move timed out")
                self.wait(0.02)

    def gripper(self, role: str, command: int, *, opening: bool) -> None:
        """Send a nonblocking command and verify measured opening or grasp."""
        self.check()
        with self._load_lock:
            retain_grasp_envelope = self._load_action_role == role
            self._load_action_role = role
            self._protection_role = role
            self._protection_until = (
                time.monotonic()
                + float(self.settings["gripper_timeout_s"])
                + GRIPPER_PROTECTION_GRACE_S
            )
        command_code = self.arms[role].set_gripper(
            command, block=False, timeout=1.0
        )
        settings = self.config["online_backend"]["arms"][role]
        deadline = time.monotonic() + self.settings["gripper_timeout_s"]
        low, high = (
            settings["open_feedback_range"]
            if opening
            else settings["grasp_feedback_range"]
        )
        stable_since = None
        last_state = None
        minimum_feedback = None
        maximum_feedback = None
        while time.monotonic() < deadline:
            self.check()
            state = self.arms[role].state(
                allow_current_protection=True
            )
            last_state = state
            minimum_feedback = (
                state.gripper
                if minimum_feedback is None
                else min(minimum_feedback, state.gripper)
            )
            maximum_feedback = (
                state.gripper
                if maximum_feedback is None
                else max(maximum_feedback, state.gripper)
            )
            if gripper_endpoint_matches(
                state, low, high, opening=opening
            ):
                stable_since = stable_since or time.monotonic()
                if time.monotonic() - stable_since >= 0.2:
                    with self._load_lock:
                        self._load_reference[role] = np.zeros(6)
                        if not retain_grasp_envelope:
                            self._load_action_role = None
                        self._protection_until = (
                            time.monotonic() + GRIPPER_PROTECTION_GRACE_S
                        )
                    return
            else:
                stable_since = None
            self.wait(0.02)
        with self._load_lock:
            if not retain_grasp_envelope:
                self._load_action_role = None
            self._protection_role = None
        self.stop()
        detail = (
            ""
            if command_code == 0
            else f" (vendor code {command_code})"
        )
        if last_state is not None:
            detail += (
                f" (command={command}, expected={low}..{high}, "
                f"last_feedback={last_state.gripper}, "
                f"observed={minimum_feedback}..{maximum_feedback}, "
                f"source={last_state.gripper_source}, "
                f"motion_state={last_state.gripper_motion_state})"
            )
        raise GripperConfirmationError(
            f"{role} gripper feedback did not confirm the action{detail}"
        )

    def begin_grasp_motion(self, role: str) -> None:
        """Use the configured grasp-motion wrench envelope for one lift."""
        self.check()
        with self._load_lock:
            if self._load_action_role not in (None, role):
                raise RuntimeError("Another arm already owns the load envelope")
            self._load_action_role = role

    def end_grasp_motion(self, role: str) -> None:
        """Restore ordinary collision limits after a bounded grasp move."""
        with self._load_lock:
            if self._load_action_role == role:
                self._load_action_role = None

    def end_startup_motion(self) -> None:
        """Restore ordinary force limits after startup recovery."""
        self.check()
        with self._load_lock:
            self._startup_transient = False

    def begin_local_recovery(self, role: str, error: Exception) -> bool:
        """Report that movement faults do not require force recovery."""
        del role, error
        with self._fault_lock:
            fault = self._fault
        if fault is None:
            return False
        raise RuntimeError(f"Cannot locally recover from monitor fault: {fault}")

    def end_local_recovery(self, role: str) -> None:
        """Accept a completed positional recovery."""
        del role

    def _begin_bundle_force(self, role: str) -> None:
        """Capture the bundle-entry load after all force-free positioning."""
        self.check()
        samples = np.asarray([self._force(role) for _ in range(3)])
        bias = samples.mean(axis=0)
        with self._load_lock:
            self._bias[role] = bias
            self._load_reference[role] = np.zeros(6)

    def _tracking_pose(
        self, role: str
    ) -> tuple[tuple[float, ...], np.ndarray]:
        """Read the TCP pose and convert controller joint degrees to radians."""
        fast = self._fast_arm_pose(role)
        if fast is None:
            state = self.arms[role].state()
            fast = state.tcp_pose, state.joints
        joints_rad = np.deg2rad(fast[1])
        if joints_rad.shape != (7,) or not np.isfinite(joints_rad).all():
            raise RuntimeError(f"{role} invalid joint feedback")
        return fast[0], joints_rad

    def _joint_tolerance_rad(self) -> float:
        """Use the tighter checked-path limit for both motion modes."""
        planning = self.config["online_backend"]["path_planning"]
        return min(
            planning["maximum_joint_step_rad"],
            planning["maximum_joint_tracking_error_rad"],
        )

    def _check_stationary_arm(
        self,
        role: str,
        initial_rad: np.ndarray,
        tolerance_rad: float,
        stage: str,
    ) -> None:
        """Check cumulative joint drift from the fixed starting pose."""
        _, current_rad = self._tracking_pose(role)
        drift = np.abs(current_rad - initial_rad)
        worst = int(np.argmax(drift))
        if drift[worst] > tolerance_rad:
            raise RuntimeError(
                f"Inactive arm moved during {stage} "
                f"({role} J{worst + 1}, "
                f"start={math.degrees(initial_rad[worst]):.4f} deg, "
                f"current={math.degrees(current_rad[worst]):.4f} deg, "
                f"drift={drift[worst]:.6f} rad > {tolerance_rad:.6f} rad)"
            )

    def execute_plan(
        self, plan: registered_motion.Plan, *, time_scale: float = 1.0
    ) -> None:
        """Execute checked joint samples with continuous measured monitoring."""
        try:
            self._execute_checked_plan(plan, time_scale)
        except (RuntimeError, ValueError, OSError) as error:
            self.stop()
            raise CheckedMotionError(str(error)) from error

    def _execute_checked_plan(
        self, plan: registered_motion.Plan, time_scale: float
    ) -> None:
        """Track each bounded joint command against the planned TCP samples."""
        self.check()
        role = plan.role
        inactive = next(item for item in ROLES if item != role)
        initial_states = {name: arm.state() for name, arm in self.arms.items()}
        start_tolerance = self._joint_tolerance_rad()
        for name, state in initial_states.items():
            movement = float(
                np.max(
                    np.abs(
                        np.deg2rad(state.joints) - plan.initial_joints_rad[name]
                    )
                )
            )
            if movement > start_tolerance:
                raise RuntimeError(
                    "Measured joints changed after planning "
                    f"({name}: {movement:.6f} rad > {start_tolerance:.6f} rad)"
                )
        speed = min(
            int(self.settings["speed_percent"]),
            max(1, int(self.settings["speed_percent"] / time_scale)),
        )
        base = live_scene.rigid(self.config["arms"][role]["T_world_real_base"])
        previous = 0
        measured = np.deg2rad(initial_states[role].joints)
        indices = plan.command_indices or range(1, len(plan.joints_rad))
        for command, index in enumerate(indices, start=1):
            joints = plan.joints_rad[index]
            target = plan.tcp_targets[index]
            start_joints = measured
            self.check()
            for sample in plan.tcp_targets[previous + 1 : index + 1]:
                self._inside(role, sample)
            code = self.arms[role].move_joint(
                np.rad2deg(joints).tolist(), speed=speed, block=False
            )
            if code != 0:
                raise RuntimeError(
                    f"{role} checked joint move rejected: {code}"
                )
            started = time.monotonic()
            deadline = started + self.settings["settle_timeout_s"]
            poll_started = started
            max_travel = 0.0
            while True:
                self.check()
                self._check_stationary_arm(
                    inactive,
                    plan.initial_joints_rad[inactive],
                    start_tolerance,
                    "checked path",
                )
                tcp, measured = self._tracking_pose(role)
                max_travel = max(
                    max_travel, float(np.max(np.abs(measured - start_joints)))
                )
                if index > previous + 1:
                    segment = plan.joints_rad[previous : index + 1]
                    errors = np.max(np.abs(segment - measured), axis=1)
                    if np.min(errors) > start_tolerance:
                        raise RuntimeError(f"{role} left checked joint path")
                position, angle = live_scene.errors(
                    base @ live_scene.pose_matrix(tcp), target
                )
                joint_errors = np.abs(measured - joints)
                if (
                    np.max(joint_errors) <= start_tolerance
                    and position <= self.settings["position_tolerance_m"]
                    and angle <= self.settings["rotation_tolerance_rad"]
                ):
                    break
                now = time.monotonic()
                if now >= deadline:
                    worst = int(np.argmax(joint_errors))
                    raise RuntimeError(
                        f"{role} checked joint move timed out "
                        f"(command={command}/{len(indices)}, waypoint={index}, "
                        f"elapsed={now - started:.2f}s, speed={speed}%, "
                        f"max_travel={max_travel:.6f}rad, "
                        f"J{worst + 1}={measured[worst]:.6f}rad, "
                        f"target={joints[worst]:.6f}rad, "
                        f"joint_error={joint_errors[worst]:.6f}"
                        f"/{start_tolerance:.6f}rad, "
                        f"tcp_error={position * 1000:.2f}mm, "
                        f"rotation_error={angle:.5f}rad)"
                    )
                # Both arm reads are synchronous and count toward the period.
                remaining = 0.02 - (now - poll_started)
                if remaining > 0:
                    self.wait(remaining)
                poll_started = time.monotonic()
            previous = index

    def bundle_insert(
        self,
        role: str,
        goal: np.ndarray,
        axis: np.ndarray,
        depth_m: float,
        settings: bundle_slide.Settings,
        clearance_m: float,
    ) -> dict[str, Any]:
        """Run the bundle's force-position search and insertion controller."""
        self.check()
        role = str(role)
        if role not in ROLES:
            raise ValueError(f"Unknown arm role: {role}")
        goal = live_scene.rigid(goal)
        axis = np.asarray(axis, dtype=float)
        if axis.shape != (3,) or not np.isfinite(axis).all():
            raise ValueError("Insertion axis must be a finite 3-vector")
        length = float(np.linalg.norm(axis))
        if abs(length - 1.0) > 0.005:
            raise ValueError("Insertion axis must be unit length")
        axis /= length
        if not 0.001 <= clearance_m <= 0.02:
            raise ValueError("Insertion clearance must be in 1..20 mm")
        self._inside(role, goal)
        mouth = goal[:3, 3] + axis * float(depth_m)
        clear = goal.copy()
        clear[:3, 3] = mouth + axis * float(clearance_m)
        self._inside(role, clear)
        start = self.world_tcp(role)
        position, angle = live_scene.errors(start, clear)
        if (
            position > self.settings["position_tolerance_m"]
            or angle > self.settings["rotation_tolerance_rad"]
        ):
            self.stop()
            raise RuntimeError(
                f"{role} is not at the checked insertion approach pose"
            )
        inactive = next(item for item in ROLES if item != role)
        _, initial_inactive_rad = self._tracking_pose(inactive)
        stationary_tolerance = self._joint_tolerance_rad()
        self._begin_bundle_force(role)
        holding_settings = self.config["online_backend"]["arms"][role]
        low, high = holding_settings["grasp_feedback_range"]
        force_sign = math.copysign(1.0, -float(goal[:3, 2] @ axis))
        force_origin: np.ndarray | None = None
        force_active = False
        sent = 0
        samples = 0
        began = time.monotonic()
        deadline = began + settings.timeout_s
        base = live_scene.rigid(
            self.config["arms"][role]["T_world_real_base"]
        )
        inverse_base = np.linalg.inv(base)
        controller: bundle_slide.Controller | None = None
        state = None
        last_guard_at = -math.inf
        last_command_at: float | None = None
        load_lock = getattr(self, "_load_lock", None)
        if load_lock is not None:
            with load_lock:
                self._bundle_active_role = role
        else:
            self._bundle_active_role = role
        try:
            while time.monotonic() < deadline:
                loop_start = time.monotonic()
                self.check()
                state = self.world_tcp(role)
                with self._load_lock:
                    reference = self._load_reference[role].copy()
                delta = self._force(role) - self._bias[role] - reference
                now = time.monotonic()
                world_delta = self._world_wrench(role, delta)
                vertical_force = float(world_delta[2])
                if (
                    abs(vertical_force)
                    > settings.force_retract_threshold_N
                ):
                    if force_active:
                        if self.arms[role].stop_force_position_move() != 0:
                            raise RuntimeError(
                                "Cannot leave force-position control"
                            )
                        force_active = False
                        self.wait(0.05)
                    self.arms[role].clear_trajectory()
                    retract = self.world_tcp(role)
                    retract[2, 3] += settings.force_retract_lift_m
                    self._inside(role, retract)
                    self.move(role, retract, time_scale=1.0)
                    final = self.world_tcp(role)
                    return {
                        "outcome": "force_retracted",
                        "method": "world_vertical_force_retract",
                        "vertical_force_delta_N": vertical_force,
                        "force_retract_threshold_N": (
                            settings.force_retract_threshold_N
                        ),
                        "retract_lift_m": settings.force_retract_lift_m,
                        "events": [] if controller is None
                        else controller.events,
                        "sent_points": sent,
                        "feedback_samples": samples,
                        "elapsed_s": time.monotonic() - began,
                        "T_world_tcp": final.tolist(),
                    }
                if controller is None:
                    controller = bundle_slide.Controller(
                        state,
                        goal,
                        axis,
                        depth_m,
                        settings,
                        now,
                        native_force=True,
                        confirm_entry=True,
                    )
                controller.observe(state, world_delta, now)
                samples += 1
                if now - last_guard_at >= BUNDLE_GUARD_PERIOD_S:
                    holding = self.arms[role].state(
                        allow_current_protection=True
                    )
                    if not gripper_endpoint_matches(
                        holding, low, high, opening=False
                    ):
                        raise RuntimeError(
                            "Held jaw width changed during insertion"
                        )
                    self._check_stationary_arm(
                        inactive,
                        initial_inactive_rad,
                        stationary_tolerance,
                        "force insertion",
                    )
                    last_guard_at = now
                if controller.done:
                    if self.arms[role].stop_force_position_move() != 0:
                        raise RuntimeError(
                            "Cannot leave force-position control"
                        )
                    force_active = False
                    if self.arms[role].stop() != 0:
                        raise RuntimeError("Insertion finish stop was rejected")
                    self.arms[role].clear_trajectory()
                    self.wait(0.05)
                    final = self.world_tcp(role)
                    final_depth = controller.inserted_depth(final[:3, 3])
                    required = float(depth_m) - max(
                        settings.arrival_m, 0.0015
                    )
                    if final_depth < required:
                        raise RuntimeError(
                            "Slide final depth regressed during stop"
                        )
                    return {
                        "outcome": "reached",
                        "method": "bundle_slide_force_position",
                        "phase": controller.phase,
                        "target_depth_m": float(depth_m),
                        "measured_insertion_m": final_depth,
                        "surface_depth_m": controller.surface,
                        "offset_xy_m": controller.lateral(
                            final[:3, 3] - controller.mouth
                        ).tolist(),
                        "events": controller.events,
                        "sent_points": sent,
                        "feedback_samples": samples,
                        "force_retract_threshold_N": (
                            settings.force_retract_threshold_N
                        ),
                        "force_retract_lift_m": settings.force_retract_lift_m,
                        "elapsed_s": time.monotonic() - began,
                        "T_world_tcp": final.tolist(),
                    }

                dt = (
                    BUNDLE_CONTROL_PERIOD_S
                    if last_command_at is None
                    else min(
                        BUNDLE_MAX_DT_S,
                        max(BUNDLE_MIN_DT_S, now - last_command_at),
                    )
                )
                last_command_at = now
                target = controller.command(state, dt)
                tool_z_force = force_sign * (
                    settings.insertion_force_N
                    if controller.phase == "insert"
                    else settings.normal_force_N
                )
                if controller.phase == "approach":
                    z_speed = settings.approach_speed_m_s
                elif controller.phase in ("settle", "insert"):
                    z_speed = settings.insert_speed_m_s
                else:
                    z_speed = settings.normal_speed_m_s
                xy_mode = (
                    settings.insert_xy_control_mode
                    if controller.phase in ("settle", "insert")
                    else 3
                )
                xy_speed = (
                    max(0.002, settings.slide_speed_m_s)
                    if xy_mode in (1, 2)
                    else 0.0
                )
                if not force_active:
                    target = state.copy()
                    force_origin = state[:3, 3].copy()
                    code = self.arms[role].start_force_position_move()
                    if (
                        code == 1
                        and sent == 0
                        and controller.phase == "approach"
                    ):
                        native = self._force(role)
                        if np.linalg.norm(native[:3]) < 6.0:
                            try:
                                clear_code = self.arms[role].clear_force_data()
                            except Exception:
                                clear_code = -1
                            if clear_code == 0:
                                self.wait(0.15)
                                self._bias[role] = self._force(role)
                                delta = (
                                    self._force(role)
                                    - self._bias[role]
                                    - reference
                                )
                                code = (
                                    self.arms[role].start_force_position_move()
                                )
                    if code != 0:
                        raise RuntimeError(
                            f"Force-position mode was rejected: {code}"
                        )
                    force_active = True
                elif force_origin is not None:
                    tool_z = goal[:3, 2]
                    if controller.phase == "approach":
                        target[:3, 3] = force_origin
                    else:
                        # The firmware controls tool Z on a fixed plane.
                        # Floating XY follows the measured center on both
                        # arms. Never pull a partly seated USB back to entry.
                        if xy_mode == 1:
                            target[:3, 3] = state[:3, 3]
                        offset = float(
                            (target[:3, 3] - force_origin) @ tool_z
                        )
                        target[:3, 3] -= tool_z * offset
                self._inside(role, target)
                controller_target = live_scene.pose_values(
                    inverse_base @ target
                )
                code = self.arms[role].force_position_move(
                    controller_target,
                    tool_z_force_n=tool_z_force,
                    z_speed_m_s=z_speed,
                    xy_control_mode=xy_mode,
                    xy_speed_m_s=xy_speed,
                )
                if code != 0:
                    raise RuntimeError(
                        f"Force-position point was rejected: {code}"
                    )
                sent += 1
                remaining = (
                    loop_start + BUNDLE_CONTROL_PERIOD_S - time.monotonic()
                )
                if remaining > 0:
                    self.wait(remaining)
                else:
                    self.check()
            raise TimeoutError("Force-guided insertion timed out")
        except BaseException:
            if force_active:
                try:
                    self.arms[role].stop_force_position_move()
                except Exception:
                    pass
            self.stop()
            try:
                self.arms[role].clear_trajectory()
            except Exception:
                pass
            raise
        finally:
            if load_lock is not None:
                with load_lock:
                    self._bundle_active_role = None
            else:
                self._bundle_active_role = None

    def stop(self) -> None:
        """Attempt to stop both arms even if one controller rejects stopping."""
        for arm in self.arms.values():
            try:
                arm.stop()
            except Exception:
                # Keep attempting the other controller; retain the first fault.
                continue

    def close(self) -> None:
        """Stop monitoring and movement without issuing a new target."""
        self._closed.set()
        self.stop()
        if self._thread is not None:
            self._thread.join(timeout=1.0)


def validate_settings(config: dict[str, Any]) -> list[str]:
    """Check finite, conservative limits without opening controllers."""
    gaps = []
    online = config.get("online_backend", {})
    clearance = online.get("grasp_contact_clearance_m", 0.0)
    if (
        isinstance(clearance, bool)
        or not isinstance(clearance, (int, float))
        or not math.isfinite(clearance)
        or not 0 <= clearance <= 0.03
    ):
        gaps.append(
            "online_backend.grasp_contact_clearance_m is invalid"
        )
    settings = online.get("motion") or {}
    limits = {
        "speed_percent": (0, 10),
        "maximum_step_m": (0, 0.02),
        "maximum_step_rad": (0, 0.1),
        "position_tolerance_m": (0, 0.005),
        "rotation_tolerance_rad": (0, 0.1),
        "settle_timeout_s": (0, 30),
        "gripper_timeout_s": (0, 15),
        "monitor_period_s": (0, 0.05),
        "feedback_timeout_s": (0, 0.5),
        "sdk_timeout_ms": (0, 100),
    }
    for name, (low, high) in limits.items():
        value = settings.get(name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not low < value <= high
        ):
            gaps.append(f"online_backend.motion.{name} is invalid")
    probe_step = online.get("grasp_contact_probe_step_m", 0.0005)
    probe_tolerance = online.get(
        "grasp_contact_probe_position_tolerance_m", 0.0003
    )
    probe_scale = online.get("grasp_contact_probe_time_scale", 4.0)
    if (
        isinstance(probe_step, bool)
        or not isinstance(probe_step, (int, float))
        or not math.isfinite(probe_step)
        or not 0.0001 <= probe_step <= 0.005
    ):
        gaps.append("online_backend.grasp_contact_probe_step_m is invalid")
    if (
        isinstance(probe_tolerance, bool)
        or not isinstance(probe_tolerance, (int, float))
        or not math.isfinite(probe_tolerance)
        or isinstance(probe_step, bool)
        or not isinstance(probe_step, (int, float))
        or not math.isfinite(probe_step)
        or not 0 < probe_tolerance <= probe_step
    ):
        gaps.append(
            "online_backend.grasp_contact_probe_position_tolerance_m "
            "is invalid"
        )
    if (
        isinstance(probe_scale, bool)
        or not isinstance(probe_scale, (int, float))
        or not math.isfinite(probe_scale)
        or not 1 <= probe_scale <= 10
    ):
        gaps.append(
            "online_backend.grasp_contact_probe_time_scale is invalid"
        )
    for role in ROLES:
        arm = (online.get("arms") or {}).get(role) or {}
        prefix = f"online_backend.arms.{role}"
        for name in ("park_world_tcp", "T_usb_controller_tcp"):
            try:
                live_scene.rigid(arm.get(name))
            except (TypeError, ValueError) as error:
                gaps.append(f"{prefix}.{name}: {error}")
        for name, shape, axis in (
            ("tcp_bounds_world_m", (2, 3), 0),
            ("joint_limits_deg", (7, 2), 1),
        ):
            try:
                values = np.asarray(arm.get(name), dtype=float)
                valid = (
                    values.shape == shape
                    and np.isfinite(values).all()
                    and np.all(np.diff(values, axis=axis) > 0)
                )
            except (TypeError, ValueError):
                valid = False
            if not valid:
                gaps.append(
                    f"{prefix}.{name} requires finite ordered bounds "
                    f"with shape {shape}"
                )
        for name in ("open_feedback_range", "grasp_feedback_range"):
            pair = arm.get(name)
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or any(type(value) is not int for value in pair)
                or not 1 <= pair[0] <= pair[1] <= 1000
            ):
                gaps.append(f"{prefix}.{name} requires [low, high] in 1..1000")
    return gaps
