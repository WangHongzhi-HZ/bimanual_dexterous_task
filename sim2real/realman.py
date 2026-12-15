"""Read and command one RealMan arm through the vendor SDK.

The backend uses this module for measured state, pose commands, gripper
commands, and six-axis force feedback. The geometry and command conventions
follow the SLA RealMan controller, including the RM Plus gripper range of
1..1000. Importing this module does not load the vendor SDK or open a device.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import threading
import time
from typing import Any
from typing import Protocol

from sim2real import ONLINE_ATTEMPTS

GRIPPER_MIN = 1
GRIPPER_MAX = 1000
RM_PLUS_BAUDRATE = 115200
RM_PLUS_READY_ATTEMPTS = 60
RM_PLUS_READY_RETRY_S = 0.05
FRAME_READ_ATTEMPTS = ONLINE_ATTEMPTS
FRAME_READ_RETRY_S = 0.01
_READ_RETRY_WINDOW_S = 0.15


@functools.cache
def _sdk() -> object:
    """Import the vendor SDK only when an arm is opened."""
    from Robotic_Arm import rm_robot_interface  # noqa: PLC0415 - lazy

    return rm_robot_interface


@dataclasses.dataclass(frozen=True)
class ArmState:
    """One arm reading: TCP pose (m, rad), joints (deg), and gripper."""

    tcp_pose: tuple[float, ...]
    joints: tuple[float, ...]
    gripper: int
    timestamp: float
    gripper_source: str = "unspecified"
    gripper_motion_state: int | None = None


@dataclasses.dataclass(frozen=True)
class GripperFeedback:
    """Measured position and controller protocol, without unit conversion."""

    position: int
    source: str
    protocol_mode: int
    state: dict[str, Any]


class GripperReader(Protocol):
    """Vendor queries needed to select and read the current gripper protocol."""

    def rm_get_rm_plus_mode(self) -> tuple[int, int]:
        """Read the enabled RM Plus baud rate, or zero when disabled."""
        ...

    def rm_get_rm_plus_state_info(self) -> tuple[int, dict[str, Any]]:
        """Read the RM Plus end-effector state."""
        ...

    def rm_get_gripper_state(self) -> tuple[int, dict[str, Any]]:
        """Read the traditional controller gripper state."""
        ...


class GripperFeedbackUnavailable(RuntimeError):
    """The controller query failed before a device state could be validated."""


class _ArmReadUnavailable(RuntimeError):
    """No controller state was returned by the SDK."""


def read_gripper_feedback(
    controller: GripperReader,
    *,
    allow_current_protection: bool = False,
    retry_read: bool = True,
) -> GripperFeedback:
    """Read the active gripper protocol without changing controller settings.

    RM Plus uses the same first-DoF position as SLA's UDP feedback. Its
    synchronous query avoids enabling UDP or sending SLA's warmup command.
    An active but unavailable RM Plus device never falls back to ``actpos``.

    Args:
        controller: Connected vendor SDK controller.
        retry_read: Retry transient Plus reads when confirming a command.
        allow_current_protection: Permit the gripper motor's transient
            current-protection state while an explicit clamp command is being
            confirmed. The same bounded window permits a vendor fault-status
            sample only when the system and DoF errors are clear. Persistent
            protection or fault status fails after that command ends.

    Returns:
        Current position, source field, protocol mode and original state.

    Raises:
        RuntimeError: Protocol, feedback, device health or position is invalid.
    """
    mode_code, mode = controller.rm_get_rm_plus_mode()
    if mode_code != 0 or type(mode) is not int or mode < 0:
        raise GripperFeedbackUnavailable(
            f"Cannot read gripper protocol (code={mode_code})"
        )
    if mode:
        source = "rm_plus_state_info.pos[0]"
        attempts = (
            ONLINE_ATTEMPTS if allow_current_protection and retry_read else 1
        )
        for attempt in range(attempts):
            code, state = controller.rm_get_rm_plus_state_info()
            if code == 0 or attempt + 1 == attempts:
                break
            time.sleep(0.03)
    else:
        code, state = controller.rm_get_gripper_state()
        source = "gripper_state.actpos"
    if code != 0:
        raise GripperFeedbackUnavailable(
            f"Cannot read {source} (code={code})"
        )
    try:
        if mode:
            motion_state = state["dof_state"][0]
            if (
                state["sys_state"] != 0
                or state["dof_err"][0] != 0
                or (
                    motion_state not in range(5)
                    and not (
                        allow_current_protection
                        and motion_state in (5, 6)
                    )
                )
            ):
                fault = {
                    "sys_state": state["sys_state"],
                    "dof_state": state["dof_state"][0],
                    "dof_err": state["dof_err"][0],
                    "pos": state["pos"][0],
                    "speed": state["speed"][0],
                    "current": state["current"][0],
                }
                raise RuntimeError(
                    f"RM Plus gripper reports a device fault: {fault}"
                )
            position = state["pos"][0]
        else:
            if state["error"] != 0:
                raise RuntimeError("Legacy gripper reports a device fault")
            position = state["actpos"]
        if type(position) is not int or not 0 <= position <= GRIPPER_MAX:
            raise RuntimeError(f"Invalid measured gripper position: {position}")
    except (KeyError, IndexError, TypeError) as error:
        raise RuntimeError(f"Malformed {source} feedback") from error
    return GripperFeedback(position, source, mode, state)


@dataclasses.dataclass(frozen=True)
class ArmForce:
    """Six-axis wrench in the sensor, zeroed, work, and tool frames."""

    raw: tuple[float, ...] | None
    zeroed: tuple[float, ...] | None
    work_frame: tuple[float, ...] | None
    tool_frame: tuple[float, ...] | None


def force_vector(force: ArmForce | None) -> tuple[float, ...] | None:
    """Return the first usable six-axis wrench.

    Args:
        force: A six-axis reading, or None when the arm has no sensor.

    Returns:
        Six values from the work frame, then the zeroed and raw frames, or
        None when no complete reading is available.
    """
    if force is None:
        return None
    for values in (force.work_frame, force.zeroed, force.raw):
        if (
            values is not None and len(values) >= 6
            and all(math.isfinite(float(value)) for value in values[:6])
        ):
            return tuple(float(value) for value in values[:6])
    return None


class RealManArm:
    """A connected RealMan arm. Create one instance per arm."""

    def __init__(
        self, ip: str, port: int = 8080, *, read_only: bool = False,
        timeout_ms: int | None = None,
    ) -> None:
        """Connect to one controller.

        Args:
            ip: Controller IP address.
            port: Controller SDK port, normally 8080.
            read_only: Refuse commands and disconnect without sending a stop.
            timeout_ms: Optional vendor command response deadline.

        Raises:
            ConnectionError: The SDK rejects the connection.
        """
        sdk = _sdk()
        self.ip = str(ip)
        self.port = int(port)
        self.read_only = read_only
        self._lock = threading.RLock()
        self._arm = sdk.RoboticArm(sdk.rm_thread_mode_e.RM_TRIPLE_MODE_E)
        if timeout_ms is not None:
            if type(timeout_ms) is not int or not 1 <= timeout_ms <= 500:
                raise ValueError("SDK timeout must be in [1, 500] ms")
            self._arm.rm_set_timeout(timeout_ms)
        handle = self._arm.rm_create_robot_arm(self.ip, self.port)
        if handle is None or getattr(handle, "id", -1) <= 0:
            raise ConnectionError(f"[{self.ip}] SDK refused the connection")

    def _read_arm_state(self) -> dict[str, Any]:
        """Check the SDK result and arm faults while holding the arm lock."""
        code, state = self._arm.rm_get_current_arm_state()
        if code != 0:
            raise _ArmReadUnavailable(
                f"[{self.ip}] state read failed (arm={code})"
            )
        faults = state.get("err")
        if faults is not None:
            codes = faults.get("err") if isinstance(faults, dict) else None
            if (
                not isinstance(codes, list)
                or faults.get("err_len") != len(codes)
            ):
                raise RuntimeError(f"[{self.ip}] malformed arm fault state")
            codes = [value for value in codes if value not in (0, "0")]
            if codes:
                raise RuntimeError(f"[{self.ip}] controller faults: {codes}")
        return state

    def _read_feedback(
        self, *, gripper: bool, allow_current_protection: bool = False
    ) -> tuple[dict[str, Any], GripperFeedback | None]:
        """Refresh both readings together after a transient SDK failure."""
        deadline = time.monotonic() + _READ_RETRY_WINDOW_S
        for attempt in range(ONLINE_ATTEMPTS):
            try:
                with self._lock:
                    arm = self._read_arm_state()
                    if not gripper:
                        return arm, None
                    feedback = read_gripper_feedback(
                        self._arm,
                        allow_current_protection=allow_current_protection,
                        retry_read=False,
                    )
                    return arm, feedback
            except (_ArmReadUnavailable, GripperFeedbackUnavailable):
                if (
                    attempt + 1 == ONLINE_ATTEMPTS
                    or time.monotonic() + FRAME_READ_RETRY_S >= deadline
                ):
                    raise
                time.sleep(FRAME_READ_RETRY_S)

    def arm_pose(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Read finite controller TCP pose and joints without gripper I/O.

        Returns:
            TCP pose (m, rad) and seven joint angles (deg).

        Raises:
            RuntimeError: The controller state read fails or is not finite.
        """
        arm, _ = self._read_feedback(gripper=False)
        pose = tuple(float(value) for value in arm["pose"][:6])
        joints = tuple(float(value) for value in arm["joint"][:7])
        if (
            len(pose) != 6
            or len(joints) != 7
            or not all(math.isfinite(value) for value in (*pose, *joints))
        ):
            raise RuntimeError(f"[{self.ip}] malformed arm state")
        return pose, joints

    def state(self, *, allow_current_protection: bool = False) -> ArmState:
        """Read a complete, finite arm state.

        Returns:
            TCP pose, joint angles, gripper position, and host timestamp.

        Args:
            allow_current_protection: Permit transient protection only while
                the caller is actively confirming a gripper endpoint.

        Raises:
            RuntimeError: A state or gripper read fails or is not finite.
        """
        arm, feedback = self._read_feedback(
            gripper=True, allow_current_protection=allow_current_protection
        )
        assert feedback is not None
        pose = tuple(float(value) for value in arm["pose"][:6])
        joints = tuple(float(value) for value in arm["joint"][:7])
        if (
            len(pose) != 6
            or len(joints) != 7
            or not all(math.isfinite(value) for value in (*pose, *joints))
        ):
            raise RuntimeError(f"[{self.ip}] malformed arm state")
        return ArmState(
            pose,
            joints,
            feedback.position,
            time.time(),
            feedback.source,
            (
                int(feedback.state["dof_state"][0])
                if feedback.protocol_mode
                else None
            ),
        )

    def active_tool_frame(self) -> tuple[str, str]:
        """Read the active tool and work frame names without changing them.

        Returns:
            Active tool name and active work-frame name.

        Raises:
            RuntimeError: Either controller read fails.
        """
        with self._lock:
            tool_code, tool = self._arm.rm_get_current_tool_frame()
            work_code, work = self._arm.rm_get_current_work_frame()
        if tool_code != 0 or work_code != 0:
            raise RuntimeError(
                f"[{self.ip}] frame read failed "
                f"(tool={tool_code}, work={work_code})"
            )
        return str(tool["name"]), str(work["name"])

    def enable_rm_plus(
        self, baudrate: int = RM_PLUS_BAUDRATE
    ) -> None:
        """Enable RM Plus and require fresh feedback before returning.

        Args:
            baudrate: RM Plus end-effector baud rate.

        Raises:
            RuntimeError: The protocol is rejected, unavailable or faulty.
        """
        self._require_control()
        if type(baudrate) is not int or baudrate <= 0:
            raise ValueError("RM Plus baud rate must be a positive integer")
        with self._lock:
            code = self._arm.rm_set_rm_plus_mode(baudrate)
            if code != 0:
                raise RuntimeError(
                    f"[{self.ip}] cannot enable RM Plus (code={code})"
                )
            for attempt in range(RM_PLUS_READY_ATTEMPTS):
                try:
                    feedback = read_gripper_feedback(self._arm)
                    if feedback.protocol_mode != baudrate:
                        raise GripperFeedbackUnavailable(
                            "RM Plus protocol is not ready "
                            f"(mode={feedback.protocol_mode}, "
                            f"expected={baudrate})"
                        )
                    return
                except GripperFeedbackUnavailable as error:
                    if attempt + 1 == RM_PLUS_READY_ATTEMPTS:
                        raise RuntimeError(
                            f"[{self.ip}] RM Plus feedback unavailable "
                            f"after enabling {baudrate}: {error}"
                        ) from error
                    time.sleep(RM_PLUS_READY_RETRY_S)

    def move_pose(
        self,
        pose: tuple[float, ...] | list[float],
        *,
        speed: int = 20,
        block: bool = False,
    ) -> int:
        """Command an absolute TCP pose in metres and XYZ Euler radians.

        Args:
            pose: Six finite values ``[x, y, z, rx, ry, rz]``.
            speed: Controller speed percentage.
            block: Whether the SDK call waits for completion.

        Returns:
            Vendor return code; zero means accepted.
        """
        self._require_control()
        values = [float(value) for value in pose]
        if len(values) != 6 or not all(
            math.isfinite(value) for value in values
        ):
            raise ValueError("A pose command requires six finite values")
        with self._lock:
            return self._arm.rm_movej_p(
                values, int(speed), 0, 0, 1 if block else 0
            )

    def move_joint(
        self,
        joints: tuple[float, ...] | list[float],
        *,
        speed: int = 20,
        blend_radius: int = 0,
        connect: int = 0,
        block: bool = True,
    ) -> int:
        """Command absolute joint angles in degrees."""
        self._require_control()
        values = [float(value) for value in joints]
        if len(values) != 7 or not all(
            math.isfinite(value) for value in values
        ):
            raise ValueError("A joint command requires seven finite values")
        radius = int(blend_radius)
        flag = int(connect)
        if not 0 <= radius <= 100 or flag not in (0, 1):
            raise ValueError("Invalid joint blend_radius or connect flag")
        with self._lock:
            return self._arm.rm_movej(
                values, int(speed), radius, flag, 1 if block else 0
            )

    def move_linear(
        self, pose: tuple[float, ...], *, speed: int
    ) -> int:
        """Send a nonblocking Cartesian line without blending or queuing."""
        self._require_control()
        values = [float(value) for value in pose]
        if (
            len(values) != 6
            or not all(math.isfinite(value) for value in values)
            or not 1 <= speed <= 100
        ):
            raise ValueError("Invalid Cartesian pose or speed")
        with self._lock:
            return self._arm.rm_movel(values, int(speed), 0, 0, 0)

    def frame_transforms(self) -> dict[str, dict[str, object]]:
        """Read actual active frame definitions, including their transforms."""
        tool_code = -1
        work_code = -1
        tool: dict[str, object] = {}
        work: dict[str, object] = {}
        deadline = time.monotonic() + _READ_RETRY_WINDOW_S
        for attempt in range(FRAME_READ_ATTEMPTS):
            with self._lock:
                tool_code, tool = self._arm.rm_get_current_tool_frame()
                if tool_code == 0:
                    work_code, work = self._arm.rm_get_current_work_frame()
                else:
                    work_code = -1
            if tool_code == 0 and work_code == 0:
                return {"tool": tool, "work": work}
            if (
                attempt + 1 == FRAME_READ_ATTEMPTS
                or time.monotonic() + FRAME_READ_RETRY_S >= deadline
            ):
                break
            time.sleep(FRAME_READ_RETRY_S)
        raise RuntimeError(
            f"[{self.ip}] cannot read frame definitions "
            f"(tool={tool_code}, work={work_code})"
        )

    def set_gripper(
        self,
        position: int,
        *,
        block: bool = True,
        timeout: float = 12.0,
    ) -> int:
        """Command the gripper to a raw position in 1..1000.

        Args:
            position: Target position; values outside the range are clamped.
            block: Whether the SDK waits for completion.
            timeout: Maximum retry window for an accepted command.

        Returns:
            Vendor return code; zero means accepted.
        """
        self._require_control()
        target = max(GRIPPER_MIN, min(GRIPPER_MAX, int(position)))
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            wait = (
                max(1, math.ceil(deadline - time.monotonic()))
                if block
                else max(1, int(timeout))
            )
            with self._lock:
                code = self._arm.rm_set_gripper_position(
                    target, bool(block), wait
                )
            if code == 0:
                return code
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return code
            time.sleep(min(0.3, remaining))

    def force(self) -> ArmForce | None:
        """Read the six-axis wrench, or None when no sensor is available."""
        with self._lock:
            code, data = self._arm.rm_get_force_data()
        if code != 0:
            return None

        def values(key: str) -> tuple[float, ...] | None:
            raw = data.get(key)
            if raw is None:
                return None
            return tuple(float(value) for value in raw)

        return ArmForce(
            values("force_data"),
            values("zero_force_data"),
            values("work_zero_force_data"),
            values("tool_zero_force_data"),
        )

    def start_force_position_move(self) -> int:
        """Enter RealMan firmware force-position compensation mode."""
        self._require_control()
        with self._lock:
            return self._arm.rm_start_force_position_move()

    def stop_force_position_move(self) -> int:
        """Leave force-position mode while retaining measured feedback."""
        self._require_control()
        with self._lock:
            return self._arm.rm_stop_force_position_move()

    def force_position_move(
        self,
        pose: tuple[float, ...],
        *,
        tool_z_force_n: float,
        z_speed_m_s: float,
        xy_control_mode: int,
        xy_speed_m_s: float,
    ) -> int:
        """Stream one RealMan force-position point in controller coordinates."""
        self._require_control()
        values = [float(value) for value in pose]
        if len(values) != 6 or not all(
            math.isfinite(value) for value in values
        ):
            raise ValueError("Force-position pose requires six finite values")
        for name, value in (
            ("tool_z_force_n", tool_z_force_n),
            ("z_speed_m_s", z_speed_m_s),
            ("xy_speed_m_s", xy_speed_m_s),
        ):
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if xy_control_mode not in (1, 2, 3, 4):
            raise ValueError("XY force-position mode must be 1, 2, 3 or 4")
        if z_speed_m_s <= 0 or xy_speed_m_s < 0:
            raise ValueError("Force-position speeds are invalid")
        params = _sdk().rm_force_position_move_t(
            flag=1,
            pose=values,
            sensor=1,
            mode=1,
            follow=False,
            control_mode=[
                xy_control_mode,
                xy_control_mode,
                4,
                3,
                3,
                3,
            ],
            desired_force=[0.0, 0.0, float(tool_z_force_n), 0.0, 0.0, 0.0],
            limit_vel=[
                float(xy_speed_m_s),
                float(xy_speed_m_s),
                float(z_speed_m_s),
                0.0,
                0.0,
                0.0,
            ],
        )
        with self._lock:
            return self._arm.rm_force_position_move(params)

    def clear_force_data(self) -> int:
        """Clear the controller's current six-axis force zero."""
        self._require_control()
        with self._lock:
            return self._arm.rm_clear_force_data()

    def clear_trajectory(self) -> int:
        """Clear queued position-stream trajectory points."""
        self._require_control()
        with self._lock:
            return self._arm.rm_set_delete_current_trajectory()

    def stop(self) -> int:
        """Stop motion and clear the pending controller trajectory."""
        self._require_control()
        with self._lock:
            try:
                self._arm.rm_stop_force_position_move()
            except Exception:
                pass
            code = self._arm.rm_set_arm_stop()
            if code != 0:
                code = self._arm.rm_set_arm_slow_stop()
            self._arm.rm_set_delete_current_trajectory()
        return code

    def close(self) -> None:
        """Stop motion and release the SDK handle."""
        if not self.read_only:
            try:
                self.stop()
            except Exception:
                pass
        try:
            with self._lock:
                self._arm.rm_delete_robot_arm()
        except Exception:
            pass

    def _require_control(self) -> None:
        """Reject every actuator command on a read-only SDK connection."""
        if self.read_only:
            raise PermissionError("This controller connection is read only")

    def __enter__(self) -> RealManArm:
        """Return this connected arm as a context manager."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Stop motion and release the SDK handle on context exit."""
        self.close()
