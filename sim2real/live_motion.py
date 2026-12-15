"""Serialize Cartesian motion and monitor both arms during slow perception."""

from __future__ import annotations

import math
import threading
import time
from collections import abc
from typing import TYPE_CHECKING
from typing import Any

import numpy as np
from scipy.spatial import transform

from sim2real import ONLINE_ATTEMPTS
from sim2real import bundle_slide
from sim2real import live_scene

if TYPE_CHECKING:
    from sim2real import realman
    from sim2real import registered_motion

ROLES = ("source_arm", "destination_arm")
FORCE_READ_ATTEMPTS = ONLINE_ATTEMPTS
FORCE_READ_RETRY_S = 0.01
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
TRAY_LIFT_ROTATION_TOLERANCE_RAD = 0.005
OUTPUT_WITHDRAWAL_TOLERANCE_M = 0.00015
MAX_START_REPLAN_RAD = 1.0
_STOP_DEPTH_WINDOW = 3
_STOP_DEPTH_ATTEMPTS = ONLINE_ATTEMPTS
_DIRECT_TRAY_STOP_XY_RADIUS_M = 0.003
_TRAY_STOP_XY_MARGIN_M = 0.002
_TRAY_STOP_XY_CAP_M = 0.008
_MAX_BLEND_RADIUS = 30
_MIN_BLEND_RADIUS = 5


def _safe_blend_radius(
    prev_joints: np.ndarray,
    corner_joints: np.ndarray,
    next_joints: np.ndarray,
    max_deviation_rad: float,
) -> int:
    """Bound RealMan joint blend radius so corners stay inside tracking tol."""
    incoming = corner_joints - prev_joints
    outgoing = next_joints - corner_joints
    len_in = float(np.max(np.abs(incoming)))
    len_out = float(np.max(np.abs(outgoing)))
    if len_in < 1e-6 or len_out < 1e-6 or max_deviation_rad <= 0.0:
        return 0
    short_len = min(len_in, len_out)
    jump = 0.25 * float(
        np.max(np.abs(short_len * (outgoing / len_out - incoming / len_in)))
    )
    if jump <= 1e-9:
        return _MAX_BLEND_RADIUS
    radius = int(math.floor(100.0 * max_deviation_rad / jump))
    if radius < _MIN_BLEND_RADIUS:
        return 0
    return min(_MAX_BLEND_RADIUS, radius)


def checked_joints_deg(
    role: str, readings: tuple[float, ...], arm: dict[str, Any]
) -> np.ndarray:
    """Check measured angles against the hardware limits before conversion."""
    joints = np.asarray(readings, dtype=float)
    if joints.shape != (7,):
        raise ValueError(
            f"{role} expected 7 joint readings, got {joints.shape}"
        )
    limits = np.asarray(arm["joint_limits_deg"], dtype=float)
    invalid = (
        ~np.isfinite(joints)
        | (joints < limits[:, 0])
        | (joints > limits[:, 1])
    )
    if invalid.any():
        details = ", ".join(
            f"J{index + 1}={joints[index]:.6f} deg "
            f"outside [{limits[index, 0]:.6f}, {limits[index, 1]:.6f}]"
            for index in np.flatnonzero(invalid)
        )
        raise ValueError(f"{role} joint limit or state violation ({details})")
    return joints


class InsertionError(RuntimeError):
    """Preserve insertion measurements when stopping without release."""

    event_name: str

    def __init__(self, reason: str, evidence: dict[str, Any]) -> None:
        """Keep the original failure alongside the depth readings."""
        self.evidence = evidence
        super().__init__(reason)


class InsertionDepthError(InsertionError):
    """Stopped insertion could not be confirmed."""

    event_name = "bundle_insertion_depth_unconfirmed"


class InsertionForceLimit(InsertionError):
    """The vertical force delta exceeded the insertion limit."""

    event_name = "bundle_insertion_force_stopped"


class InsertionTimeout(InsertionError):
    """Insertion exceeded its allowed time budget."""

    event_name = "bundle_insertion_timeout"


class GripperConfirmationError(RuntimeError):
    """The measured gripper endpoint did not confirm the commanded action."""


class CheckedMotionError(RuntimeError):
    """A checked path failed and the current pose needs reassessment."""


class PlanStartChanged(CheckedMotionError):
    """Only the moving arm shifted before the first command was sent."""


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
        deadline = time.monotonic() + 0.15
        for attempt in range(FORCE_READ_ATTEMPTS):
            force = self.arms[role].force()
            values = None if force is None else force.work_frame
            result = np.asarray(values, dtype=float)
            if result.shape == (6,) and np.isfinite(result).all():
                return result
            if (
                attempt + 1 == FORCE_READ_ATTEMPTS
                or time.monotonic() + FORCE_READ_RETRY_S >= deadline
            ):
                break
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
            try:
                checked_joints_deg(
                    role,
                    raw_joints,
                    self.config["online_backend"]["arms"][role],
                )
            except ValueError as error:
                raise RuntimeError(str(error)) from error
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
        continuous: bool = False,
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
        count = (
            1
            if continuous
            else max(
                1,
                math.ceil(distance / self.settings["maximum_step_m"]),
                math.ceil(angle / self.settings["maximum_step_rad"]),
            )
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
        except CheckedMotionError:
            self.stop()
            raise
        except (RuntimeError, ValueError, OSError) as error:
            self.stop()
            raise CheckedMotionError(str(error)) from error

    def plan_start_states(
        self, plan: registered_motion.Plan, *, replanning: bool = False
    ) -> dict[str, realman.ArmState]:
        """Allow a larger start change only when discarding the old route."""
        self.check()
        role = plan.role
        inactive = next(item for item in ROLES if item != role)
        initial_states = {name: arm.state() for name, arm in self.arms.items()}
        start_tolerance = self._joint_tolerance_rad()
        # Never attribute a change of both arms to active-arm settling.
        for name in (inactive, role):
            joints = np.deg2rad(initial_states[name].joints)
            if joints.shape != (7,) or not np.isfinite(joints).all():
                raise CheckedMotionError(f"{name} invalid starting joints")
            movement = float(
                np.max(np.abs(joints - plan.initial_joints_rad[name]))
            )
            limit = MAX_START_REPLAN_RAD if name == role else start_tolerance
            if movement > limit:
                raise CheckedMotionError(
                    "Measured joints changed after planning "
                    f"({name}: {movement:.6f} rad > {limit:.6f} rad)"
                )
            if movement > start_tolerance and not replanning:
                raise PlanStartChanged(
                    "Measured joints changed after planning "
                    f"({name}: {movement:.6f} rad > {start_tolerance:.6f} rad)"
                )
        return initial_states

    def _check_output_withdrawal(self, slide: bundle_slide.Settings) -> None:
        """Stop a partial output withdrawal if load or grip changes."""
        role = "destination_arm"
        low, high = self.config["online_backend"]["arms"][role][
            "grasp_feedback_range"
        ]
        state = self.arms[role].state(allow_current_protection=True)
        if not gripper_endpoint_matches(state, low, high, opening=False):
            raise RuntimeError("Output withdrawal lost the held USB")
        wrench = self._insertion_wrench(role)
        if not slide.unloaded(
            float(wrench[2]),
            float(np.linalg.norm(wrench[:2])),
            float(np.linalg.norm(wrench[3:])),
        ):
            raise RuntimeError(
                f"Output withdrawal still under load: {wrench.tolist()}"
            )

    def _execute_checked_plan(
        self, plan: registered_motion.Plan, time_scale: float
    ) -> None:
        """Track each bounded joint command against the planned TCP samples."""
        initial_states = self.plan_start_states(plan)
        role = plan.role
        inactive = next(item for item in ROLES if item != role)
        start_tolerance = self._joint_tolerance_rad()
        speed = min(
            int(self.settings["speed_percent"]),
            max(1, int(self.settings["speed_percent"] / time_scale)),
        )
        base = live_scene.rigid(self.config["arms"][role]["T_world_real_base"])
        withdrawal = None
        position_limit = self.settings["position_tolerance_m"]
        angle_limit = self.settings["rotation_tolerance_rad"]
        if plan.method == "output_withdrawal":
            if role != "destination_arm":
                raise RuntimeError("Invalid output withdrawal arm")
            withdrawal = bundle_slide.Settings.load(
                self.config["online_backend"]["slide"]
            )
            position_limit = min(position_limit, OUTPUT_WITHDRAWAL_TOLERANCE_M)
            angle_limit = min(angle_limit, TRAY_LIFT_ROTATION_TOLERANCE_RAD)
            for _ in range(_STOP_DEPTH_WINDOW):
                self.wait(0.05)
                self._check_output_withdrawal(withdrawal)
                distance, angle = live_scene.errors(
                    self.world_tcp(role), plan.tcp_targets[0]
                )
                if distance > position_limit or angle > angle_limit:
                    raise RuntimeError("Output withdrawal start pose changed")
        previous = 0
        measured = np.deg2rad(initial_states[role].joints)
        indices = tuple(
            plan.command_indices or range(1, len(plan.joints_rad))
        )
        batches: list[list[tuple[int, int]]] = []
        if (
            getattr(plan, "smoothed", False)
            and withdrawal is None
            and len(indices) > 1
        ):
            current_batch: list[tuple[int, int]] = []
            batch_prev = 0
            for pos_idx, index in enumerate(indices):
                if pos_idx + 1 < len(indices):
                    next_index = indices[pos_idx + 1]
                    radius = _safe_blend_radius(
                        plan.joints_rad[batch_prev],
                        plan.joints_rad[index],
                        plan.joints_rad[next_index],
                        0.5 * start_tolerance,
                    )
                else:
                    radius = 0
                current_batch.append((index, radius))
                batch_prev = index
                if radius == 0:
                    batches.append(current_batch)
                    current_batch = []
            if current_batch:
                batches.append(current_batch)
        else:
            batches = [[(index, 0)] for index in indices]

        command = 0
        for batch in batches:
            command += len(batch)
            index = batch[-1][0]
            joints = plan.joints_rad[index]
            target = plan.tcp_targets[index]
            start_joints = measured
            self.check()
            if withdrawal is not None:
                self._check_output_withdrawal(withdrawal)
            for sample in plan.tcp_targets[previous + 1 : index + 1]:
                self._inside(role, sample)
            if len(batch) == 1:
                code = self.arms[role].move_joint(
                    np.rad2deg(joints).tolist(), speed=speed, block=False
                )
                if code != 0:
                    raise RuntimeError(
                        f"{role} checked joint move rejected: {code}"
                    )
            else:
                for step_pos, (wp_index, radius) in enumerate(batch):
                    is_last = step_pos + 1 == len(batch)
                    wp_deg = np.rad2deg(plan.joints_rad[wp_index]).tolist()
                    code = self.arms[role].move_joint(
                        wp_deg,
                        speed=speed,
                        blend_radius=0 if is_last else radius,
                        connect=0 if is_last else 1,
                        block=False,
                    )
                    if code != 0:
                        raise RuntimeError(
                            f"{role} checked joint move rejected: {code}"
                        )
            base_timeout = float(self.settings["settle_timeout_s"])
            segment_span = float(
                np.sum(
                    np.max(
                        np.abs(
                            np.diff(
                                plan.joints_rad[previous : index + 1], axis=0
                            )
                        ),
                        axis=1,
                    )
                )
            )
            timeout_s = (
                base_timeout
                if base_timeout < 1.0
                else max(
                    base_timeout,
                    base_timeout + segment_span / max(0.05, 0.015 * speed),
                )
            )
            started = time.monotonic()
            deadline = started + timeout_s
            poll_started = started
            max_travel = 0.0
            while True:
                self.check()
                if withdrawal is not None:
                    self._check_output_withdrawal(withdrawal)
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
                actual = base @ live_scene.pose_matrix(tcp)
                position, angle = live_scene.errors(actual, target)
                if withdrawal is not None:
                    origin = plan.tcp_targets[previous]
                    if (
                        actual[2, 3] < origin[2, 3] - position_limit
                        or actual[2, 3] > target[2, 3] + position_limit
                        or (
                            target[2, 3] > origin[2, 3] + position_limit
                            and np.linalg.norm(actual[:2, 3] - target[:2, 3])
                            > position_limit
                        )
                    ):
                        raise RuntimeError(
                            "Output withdrawal left checked path"
                        )
                joint_errors = np.abs(measured - joints)
                if (
                    np.max(joint_errors) <= start_tolerance
                    and position <= position_limit
                    and angle <= angle_limit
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

    def _insertion_wrench(self, role: str) -> np.ndarray:
        """Return the world wrench relative to the loaded approach pose."""
        with self._load_lock:
            reference = self._load_reference[role].copy()
        delta = self._force(role) - self._bias[role] - reference
        return self._world_wrench(role, delta)

    def _confirm_stopped_insertion(
        self,
        role: str,
        controller: bundle_slide.Controller,
        before_stop: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Confirm consecutive stable depth readings without sending moves."""
        tolerance = controller.c.target_z_tolerance_m
        required = controller.depth - tolerance
        target_z = float(
            controller.goal[2, 3]
            + (controller.depth - controller.effective_target_depth())
            * controller.axis[2]
        )
        spread_limit = min(controller.c.arrival_m, 0.0005)
        check_xy = controller.output_tray or controller.fixed_detector_stop
        search_radius = controller.c.radius_m
        stop_radius = search_radius
        if controller.output_tray:
            if controller.direct_tray_entry:
                stop_radius = min(search_radius, _DIRECT_TRAY_STOP_XY_RADIUS_M)
            elif (
                controller.theta > 0
                and controller.surface is not None
                and search_radius < _TRAY_STOP_XY_CAP_M
            ):
                # A tilted USB can leave the TCP outside the commanded spiral.
                # Permit this only during stationary confirmation after search.
                stop_radius = min(
                    search_radius + _TRAY_STOP_XY_MARGIN_M, _TRAY_STOP_XY_CAP_M
                )
        samples: list[dict[str, Any]] = []
        evidence = {
            "phase": controller.phase,
            "entry_basis": (
                controller.events[-1].get("entry_basis")
                if controller.events
                else None
            ),
            "trigger_normal_N": (
                controller.events[-1].get("trigger_normal_N")
                if controller.events
                else None
            ),
            "target_depth_m": controller.depth,
            "target_z_m": target_z,
            "target_z_tolerance_m": tolerance,
            "surface_depth_m": controller.surface,
            "direct_tray_entry": controller.direct_tray_entry,
            "depth_reference": (
                "registered_mouth"
                if controller.output_tray or controller.surface is None
                else "contact"
            ),
            "required_insertion_m": required,
            "maximum_spread_m": spread_limit,
            "before_stop_nominal_m": controller.inward(before_stop[:3, 3]),
            "before_stop_inserted_m": controller.inserted_depth(
                before_stop[:3, 3]
            ),
            "before_stop_tcp_world_m": before_stop[:3, 3].tolist(),
            "samples": samples,
        }
        if controller.fixed_detector_stop:
            evidence["depth_reference"] = "fixed_detector_late_contact"
            evidence["required_insertion_m"] = controller.depth
            evidence["minimum_contact_travel_m"] = (
                controller.fixed_detector_min_travel
            )
        if check_xy:
            before_offset = controller.lateral(
                before_stop[:3, 3] - controller.mouth
            )
            before_radius = float(np.linalg.norm(before_offset))
            evidence.update(
                search_radius_m=search_radius,
                stop_radius_m=stop_radius,
                before_stop_xy_radius_m=before_radius,
                outside_search_radius=before_radius > search_radius,
            )
        started = time.monotonic()
        for attempt in range(_STOP_DEPTH_ATTEMPTS):
            try:
                self.wait(0.05 if attempt == 0 else BUNDLE_CONTROL_PERIOD_S)
                final = live_scene.rigid(self.world_tcp(role))
            except (RuntimeError, ValueError, OSError) as error:
                raise InsertionDepthError(
                    f"Slide stop feedback failed: {error}", evidence
                ) from error
            position = final[:3, 3]
            samples.append({
                "elapsed_s": time.monotonic() - started,
                "tcp_world_m": position.tolist(),
                "z_error_m": float(position[2] - target_z),
                "nominal_depth_m": controller.inward(position),
                "inserted_depth_m": controller.inserted_depth(position),
                "contact_travel_m": controller.contact_travel(position),
            })
            if check_xy:
                offset = controller.lateral(position - controller.mouth)
                distance = float(np.linalg.norm(offset))
                samples[-1]["xy_radius_m"] = distance
                if distance > search_radius:
                    evidence["outside_search_radius"] = True
                if distance > stop_radius:
                    fixture = "Tray" if controller.output_tray else "Detector"
                    raise InsertionDepthError(
                        f"{fixture} entry left the allowed XY radius "
                        f"({distance * 1000:.3f} > "
                        f"{stop_radius * 1000:.3f} mm)",
                        evidence,
                    )
            if len(samples) < _STOP_DEPTH_WINDOW:
                continue
            window = samples[-_STOP_DEPTH_WINDOW:]
            depths = [sample["inserted_depth_m"] for sample in window]
            spread = max(depths) - min(depths)
            minimum_travel = controller.c.progress_m
            if controller.fixed_detector_stop:
                minimum_travel = controller.fixed_detector_min_travel
                if min(depths) < controller.depth:
                    continue
            if evidence.get("outside_search_radius"):
                minimum_travel = max(required, minimum_travel)
            if (
                evidence.get("outside_search_radius")
                or controller.fixed_detector_stop
            ):
                points = [np.asarray(s["tcp_world_m"]) for s in window]
                xy_spread = max(
                    float(np.linalg.norm(controller.lateral(p - q)))
                    for i, p in enumerate(points)
                    for q in points[:i]
                )
                evidence["xy_spread_m"] = xy_spread
                if xy_spread > spread_limit:
                    continue
            # Contact at the mouth alone cannot establish insertion.
            if check_xy and any(
                s["contact_travel_m"] < minimum_travel for s in window
            ):
                continue
            if (
                spread <= spread_limit
                and max(abs(d - controller.depth) for d in depths)
                <= tolerance + 1e-12
                and max(abs(s["z_error_m"]) for s in window)
                <= tolerance + 1e-12
            ):
                evidence["target_z_confirmed"] = True
                return final, evidence

        detail = ""
        if check_xy:
            travel = min(s["contact_travel_m"] for s in window)
            detail = f", contact travel={travel * 1000:.3f}mm"
        raise InsertionDepthError(
            "Slide stopped depth not confirmed "
            f"(before={1000 * evidence['before_stop_inserted_m']:.2f}mm, "
            f"last={1000 * depths[-1]:.2f}mm, "
            f"target={1000 * controller.depth:.2f}mm "
            f"+/-{1000 * tolerance:.2f}mm, "
            f"spread={1000 * spread:.2f}mm{detail})",
            evidence,
        )

    def _stopped_tray_lift_pose(
        self, role: str, controller: bundle_slide.Controller
    ) -> np.ndarray | None:
        """Check unloaded, stationary feedback after force control stops."""
        stopped = []
        started = time.monotonic()
        for _ in range(_STOP_DEPTH_WINDOW):
            self.wait(0.05)
            pose = live_scene.rigid(self.world_tcp(role))
            wrench = self._insertion_wrench(role)
            if (
                time.monotonic() - started > controller.c.entry_timeout_s
                or not controller.tray_lift_clear(pose[:3, 3], wrench)
            ):
                return None
            for previous in stopped:
                distance, angle = live_scene.errors(pose, previous)
                if (
                    distance > controller.c.progress_m
                    or angle > TRAY_LIFT_ROTATION_TOLERANCE_RAD
                ):
                    return None
            stopped.append(pose)
        return stopped[-1]

    def bundle_insert(
        self,
        role: str,
        goal: np.ndarray,
        axis: np.ndarray,
        depth_m: float,
        settings: bundle_slide.Settings,
        clearance_m: float,
        *,
        visual_hint_provider: (
            abc.Callable[[np.ndarray, str, float], np.ndarray | None] | None
        ) = None,
        timeout_s: float | None = None,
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
        if timeout_s is not None:
            if (
                isinstance(timeout_s, bool)
                or not isinstance(timeout_s, (int, float))
                or not math.isfinite(timeout_s)
                or timeout_s <= 0.0
            ):
                raise ValueError(
                    "Insertion timeout must be a positive finite number"
                )
            timeout_s = float(timeout_s)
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

        def check_insertion_guard() -> None:
            holding = self.arms[role].state(allow_current_protection=True)
            if not gripper_endpoint_matches(holding, low, high, opening=False):
                raise RuntimeError("Held jaw width changed during insertion")
            self._check_stationary_arm(
                inactive,
                initial_inactive_rad,
                stationary_tolerance,
                "force insertion",
            )

        force_sign = math.copysign(1.0, -float(goal[:3, 2] @ axis))
        force_origin: np.ndarray | None = None
        force_active = False
        sent = 0
        samples = 0
        began = time.monotonic()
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
            while True:
                loop_start = time.monotonic()
                self.check()
                state = self.world_tcp(role)
                world_delta = self._insertion_wrench(role)
                now = time.monotonic()
                vertical_force = float(world_delta[2])
                if abs(vertical_force) > settings.force_limit_N:
                    position = state[:3, 3]
                    evidence = {
                        "target_depth_m": float(depth_m),
                        "trigger_world_tcp": state.tolist(),
                        "trigger_nominal_depth_m": float(
                            (mouth - position) @ axis
                        ),
                        "vertical_force_delta_N": vertical_force,
                        "force_limit_N": settings.force_limit_N,
                        "sent_points": sent,
                        "feedback_samples": samples + 1,
                        "elapsed_s": now - began,
                    }
                    if controller is not None:
                        evidence.update(
                            phase=controller.phase,
                            surface_depth_m=controller.surface,
                            direct_tray_entry=controller.direct_tray_entry,
                            trigger_contact_travel_m=controller.contact_travel(
                                position
                            ),
                            trigger_inserted_depth_m=controller.inserted_depth(
                                position
                            ),
                            events=controller.events,
                        )
                    raise InsertionForceLimit(
                        f"Insertion vertical delta {vertical_force:.2f} N "
                        f"exceeds +/-{settings.force_limit_N:.2f} N",
                        evidence,
                    )
                if controller is None:
                    insertion = self.config["online_backend"].get(
                        "insertion", {}
                    )
                    fixed = insertion.get("detector_tcp_target") or {}
                    controller = bundle_slide.Controller(
                        state,
                        goal,
                        axis,
                        depth_m,
                        settings,
                        now,
                        native_force=True,
                        confirm_entry=True,
                        output_tray=role == "destination_arm",
                        fixed_detector_target=(
                            role == "source_arm"
                            and fixed.get("enabled") is True
                            and fixed.get("role") == role
                            and math.isclose(
                                fixed["T_world_controller_tcp"][2][3],
                                goal[2, 3],
                                abs_tol=1e-9,
                            )
                        ),
                    )
                try:
                    controller.observe(state, world_delta, now)
                except bundle_slide.InsertionStall as error:
                    partial_output = error.evidence.get("phase") == "insert"
                    if (
                        not force_active
                        or role != "destination_arm"
                        or not (
                            partial_output
                            or controller.tray_rebound_needs_lift()
                        )
                    ):
                        raise
                    arm = self.arms[role]
                    if arm.stop_force_position_move() != 0:
                        if partial_output:
                            raise RuntimeError("Cannot leave stalled insertion")
                        raise
                    force_active = False
                    if arm.stop() != 0 or arm.clear_trajectory() != 0:
                        if partial_output:
                            raise RuntimeError("Cannot stop stalled insertion")
                        raise
                    if partial_output:
                        check_insertion_guard()
                        error.evidence["output_retry_stopped"] = True
                        raise
                    stopped = self._stopped_tray_lift_pose(role, controller)
                    if stopped is None:
                        raise
                    check_insertion_guard()
                    error.evidence["tray_lift_start_tcp"] = stopped.tolist()
                    raise
                samples += 1
                if controller.done:
                    if self.arms[role].stop_force_position_move() != 0:
                        raise RuntimeError(
                            "Cannot leave force-position control"
                        )
                    force_active = False
                    if self.arms[role].stop() != 0:
                        raise RuntimeError("Insertion finish stop was rejected")
                    self.arms[role].clear_trajectory()
                    final, confirmation = self._confirm_stopped_insertion(
                        role, controller, state
                    )
                    check_insertion_guard()
                    final_depth = controller.inserted_depth(final[:3, 3])
                    return {
                        "outcome": "reached",
                        "method": "bundle_slide_force_position",
                        "phase": controller.phase,
                        "target_depth_m": float(depth_m),
                        "measured_insertion_m": final_depth,
                        "direct_tray_entry": controller.direct_tray_entry,
                        "contact_travel_m": controller.contact_travel(
                            final[:3, 3]
                        ),
                        "surface_depth_m": controller.surface,
                        "stop_confirmation": confirmation,
                        "offset_xy_m": controller.lateral(
                            final[:3, 3] - controller.mouth
                        ).tolist(),
                        "events": controller.events,
                        "sent_points": sent,
                        "feedback_samples": samples,
                        "visual_hints_applied": controller.visual_hint_count,
                        "force_limit_N": settings.force_limit_N,
                        "elapsed_s": time.monotonic() - began,
                        "T_world_tcp": final.tolist(),
                    }

                if timeout_s is not None and now - began >= timeout_s:
                    if force_active:
                        arm = self.arms[role]
                        if arm.stop_force_position_move() != 0:
                            raise RuntimeError(
                                "Cannot leave timed-out insertion"
                            )
                        force_active = False
                        if arm.stop() != 0 or arm.clear_trajectory() != 0:
                            raise RuntimeError(
                                "Cannot stop timed-out insertion"
                            )
                    check_insertion_guard()
                    elapsed_s = now - began
                    raise InsertionTimeout(
                        f"{role} insertion timed out after "
                        f"{elapsed_s:.2f}s (limit {timeout_s:.2f}s)",
                        {
                            "target_depth_m": float(depth_m),
                            "elapsed_s": elapsed_s,
                            "timeout_s": timeout_s,
                            "phase": controller.phase,
                            "surface_depth_m": controller.surface,
                            "direct_tray_entry": controller.direct_tray_entry,
                            "contact_travel_m": controller.contact_travel(
                                state[:3, 3]
                            ),
                            "inserted_depth_m": controller.inserted_depth(
                                state[:3, 3]
                            ),
                            "sent_points": sent,
                            "feedback_samples": samples,
                            "T_world_tcp": state.tolist(),
                            "events": list(controller.events),
                            "output_retry_stopped": True,
                        },
                    )

                if visual_hint_provider is not None:
                    hint = visual_hint_provider(state, controller.phase, now)
                    if hint is not None:
                        controller.apply_visual_hint(hint, state[:3, 3], now)

                if now - last_guard_at >= BUNDLE_GUARD_PERIOD_S:
                    check_insertion_guard()
                    last_guard_at = now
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
                # Slow down based on actual distance to the tray goal.
                # A change in contact height must not change the endpoint.
                near_tray_goal = controller.output_tray and (
                    controller.direct_tray_entry
                    or controller.depth - controller.inward(state[:3, 3])
                    <= settings.max_lead_m
                )
                if settings.hover_search or controller.phase in (
                    "hover_lift",
                    "hover_move",
                    "hover_probe",
                ):
                    z_force_n, z_speed, xy_mode = controller.force_command(
                        state[:3, 3],
                        near_tray_goal=near_tray_goal,
                        guard_period_s=BUNDLE_GUARD_PERIOD_S,
                    )
                else:
                    z_force_n = (
                        settings.insertion_force_N
                        if controller.phase == "insert"
                        and not near_tray_goal
                        else settings.normal_force_N
                    )
                    if controller.phase == "approach":
                        z_speed = settings.approach_speed_m_s
                    elif near_tray_goal:
                        z_speed = min(
                            settings.insert_speed_m_s,
                            min(settings.target_z_tolerance_m, 0.001)
                            / (2 * BUNDLE_GUARD_PERIOD_S),
                        )
                    elif controller.phase in ("settle", "insert"):
                        z_speed = settings.insert_speed_m_s
                    else:
                        z_speed = settings.normal_speed_m_s
                    xy_mode = (
                        settings.insert_xy_control_mode
                        if controller.phase in ("settle", "insert")
                        else 3
                    )
                tool_z_force = force_sign * z_force_n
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
