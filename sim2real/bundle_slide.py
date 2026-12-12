"""Bundle force-guided slide-search controller for USB insertion.

The controller is independent of the RealMan SDK. It observes measured TCP
and wrench feedback and emits bounded waypoints while the controller firmware
tracks a tool-axis force and permits lateral compliance.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np


@dataclasses.dataclass(frozen=True)
class Settings:
    """Bundle-compatible slide-search settings."""

    radius_m: float = 0.006
    pitch_m: float = 0.0003
    slide_speed_m_s: float = 0.006
    approach_speed_m_s: float = 0.005
    normal_speed_m_s: float = 0.006
    insert_speed_m_s: float = 0.005
    normal_force_N: float = 3.0
    insertion_force_N: float = 8.0
    contact_N: float = 1.2
    entry_force_drop_N: float = 0.3
    admittance_m_s_N: float = 0.0005
    max_lead_m: float = 0.004
    acceleration_m_s2: float = 0.05
    surface_uncertainty_m: float = 0.008
    reload_travel_m: float = 0.005
    pause_drop_m: float = 0.0002
    entry_drop_m: float = 0.0008
    entry_hold_s: float = 0.15
    entry_timeout_s: float = 1.5
    jam_timeout_s: float = 6.0
    progress_m: float = 0.0001
    arrival_m: float = 0.0005
    reaction_sign: float = 1.0
    timeout_s: float = 180.0
    insert_xy_control_mode: int = 1
    force_retract_threshold_N: float = 25.0
    force_retract_lift_m: float = 0.05

    @classmethod
    def load(cls, values: dict[str, Any]) -> Settings:
        """Validate a complete settings mapping."""
        raw = dict(values)
        raw.pop("force_stop_N", None)
        result = cls(**raw)
        for name, value in dataclasses.asdict(result).items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"Invalid slide setting: {name}")
            if name != "reaction_sign" and value <= 0:
                raise ValueError(f"Slide setting must be positive: {name}")
        if result.reaction_sign not in (-1.0, 1.0):
            raise ValueError("Slide reaction_sign must be +1 or -1")
        if result.insert_xy_control_mode not in (1, 2, 3):
            raise ValueError(
                "Slide insert_xy_control_mode must be 1, 2 or 3"
            )
        return result


class Controller:
    """Drive the bundle approach, spiral search and force insertion states."""

    def __init__(
        self,
        start: np.ndarray,
        goal: np.ndarray,
        axis: np.ndarray,
        depth_m: float,
        settings: Settings,
        now: float,
        *,
        native_force: bool = True,
    ) -> None:
        """Initialize from a bounded pose directly above the selected mouth."""
        self.c = settings
        self.native_force = native_force
        self.start = np.asarray(start, dtype=float).copy()
        self.goal = np.asarray(goal, dtype=float).copy()
        self.axis = _vector(axis, 3)
        self.axis /= np.linalg.norm(self.axis)
        if self.start.shape != (4, 4) or self.goal.shape != (4, 4):
            raise ValueError("Slide start and goal must be SE(3) matrices")
        if not 0.001 <= depth_m <= 0.025:
            raise ValueError("Slide insertion depth must be 1..25 mm")
        self.depth = float(depth_m)
        self.mouth = self.goal[:3, 3] + self.axis * self.depth
        x_axis = self.goal[:3, 0]
        self.e1 = x_axis - float(x_axis @ self.axis) * self.axis
        if np.linalg.norm(self.e1) < 0.1:
            raise ValueError("Slide pose axis differs from insertion axis")
        self.e1 /= np.linalg.norm(self.e1)
        self.e2 = np.cross(self.axis, self.e1)
        self.center = self.mouth.copy()
        if np.linalg.norm(
            self.lateral(self.start[:3, 3] - self.mouth)
        ) > max(settings.arrival_m, 0.002):
            raise ValueError("Align above the target before slide search")
        if self.inward(self.start[:3, 3]) > 0.002:
            raise ValueError("Slide must start above the hole mouth")
        self.target = self.start.copy()
        self.phase = "approach"
        self.events: list[dict[str, Any]] = []
        self.surface: float | None = None
        self.search_surface: float | None = None
        self.theta = 0.0
        self.offset = np.zeros(3)
        self.anchor = np.zeros(3)
        self.pressure = 0.0
        self.contact_hold_pending = False
        self.entry_since: float | None = None
        self.progress_at = float(now)
        self.progress_depth = self.inward(self.start[:3, 3])
        self.began = float(now)
        self.velocity = np.zeros(3)
        self.stable = 0
        self.done = False

    def inward(self, position: np.ndarray) -> float:
        """Return depth measured inward from the nominal mouth."""
        return float((self.mouth - position) @ self.axis)

    def inserted_depth(self, position: np.ndarray) -> float:
        """Return insertion depth relative to contact when it was observed."""
        depth = self.inward(position)
        return depth - self.surface if self.surface is not None else depth

    def effective_target_depth(self) -> float:
        """Include only the configured surface-uncertainty allowance."""
        if self.surface is not None:
            return min(
                self.depth + self.c.surface_uncertainty_m,
                self.surface + self.depth,
            )
        return self.depth

    def lateral(self, value: np.ndarray) -> np.ndarray:
        """Remove the insertion-axis component."""
        return value - float(value @ self.axis) * self.axis

    def transition(self, phase: str, now: float, **extra: Any) -> None:
        """Record one controller state transition."""
        self.events.append(
            {
                "phase": phase,
                "time_s": float(now - self.began),
                **extra,
            }
        )
        self.phase = phase
        self.progress_at = float(now)
        self.entry_since = None

    @property
    def vendor_force_active(self) -> bool:
        """Return whether firmware owns the insertion axis."""
        return self.native_force

    def spiral_displacement(
        self, actual_position: np.ndarray, dt: float
    ) -> np.ndarray:
        """Advance the Archimedean spiral by the bounded lateral travel."""
        c = self.c
        target = self.target[:3, 3]
        pending = self.lateral(self.center + self.offset - target)
        lead_room = max(
            0.0,
            c.max_lead_m
            - float(
                np.linalg.norm(
                    self.lateral(target - actual_position)
                )
            ),
        )
        pitch = c.pitch_m / (2 * math.pi)
        current_speed = float(
            np.linalg.norm(self.lateral(self.velocity))
        )
        lateral_speed = min(
            c.slide_speed_m_s,
            current_speed + c.acceleration_m_s2 * dt,
        )
        travel = (
            min(lateral_speed * dt, lead_room)
            - float(np.linalg.norm(pending))
        )
        if travel <= 0:
            return pending

        def length(theta: float) -> float:
            return 0.5 * pitch * (
                theta * math.hypot(1.0, theta) + math.asinh(theta)
            )

        maximum = c.radius_m / pitch
        required = length(self.theta) + travel
        low = self.theta
        high = min(
            maximum,
            low + travel / (pitch * math.hypot(1.0, low)) + 0.5,
        )
        while high < maximum and length(high) < required:
            high = min(maximum, high * 2.0 + 0.5)
        if length(high) > required:
            for _ in range(24):
                middle = 0.5 * (low + high)
                if length(middle) < required:
                    low = middle
                else:
                    high = middle
            self.theta = low
        else:
            self.theta = high
        radius = pitch * self.theta
        self.offset = radius * (
            math.cos(self.theta) * self.e1
            + math.sin(self.theta) * self.e2
        )
        return self.lateral(self.center + self.offset - target)

    def observe(
        self,
        actual: np.ndarray,
        delta: np.ndarray,
        now: float,
    ) -> dict[str, Any]:
        """Update contact/search/insertion state from measured feedback."""
        position = np.asarray(actual, dtype=float)[:3, 3]
        wrench = _vector(delta, 6)
        normal = float(wrench[:3] @ self.axis) * self.c.reaction_sign
        lateral = float(np.linalg.norm(self.lateral(wrench[:3])))
        moment = float(np.linalg.norm(wrench[3:]))
        depth = self.inward(position)
        target_depth = self.effective_target_depth()
        c = self.c
        if np.linalg.norm(
            self.lateral(position - self.mouth)
        ) > c.radius_m + 0.005:
            raise RuntimeError("Slide pose is outside the search radius")
        if depth > target_depth + 0.005:
            raise RuntimeError("Slide pose is deeper than its bound")
        self.pressure = normal

        if self.phase == "approach":
            if normal >= c.contact_N:
                if abs(depth) > c.surface_uncertainty_m:
                    raise RuntimeError(
                        "Surface is outside expected mouth uncertainty"
                    )
                self.surface = depth
                self.search_surface = depth
                self.anchor = self.lateral(position - self.mouth)
                self.contact_hold_pending = True
                self.transition(
                    "search",
                    now,
                    surface_depth_m=depth,
                    trigger_normal_N=normal,
                )
            elif depth >= c.surface_uncertainty_m:
                self.surface = 0.0
                self.search_surface = 0.0
                self.anchor = self.lateral(position - self.mouth)
                self.contact_hold_pending = True
                self.transition(
                    "insert",
                    now,
                    entry_basis="CAD mouth, unobstructed approach",
                )
                self.progress_depth = depth
        elif self.phase == "search":
            xy = self.lateral(position - self.mouth)
            sink = depth - float(self.search_surface)
            force_drop = (
                c.normal_force_N - normal >= c.entry_force_drop_N
            )
            if sink >= c.pause_drop_m or (
                sink >= min(c.pause_drop_m, 0.0001) and force_drop
            ):
                self.anchor = xy
                self.contact_hold_pending = True
                basis = (
                    "measured_sink"
                    if sink >= c.pause_drop_m
                    else "sink_and_force_drop"
                )
                self.transition(
                    "entry",
                    now,
                    search_xy_m=[
                        float(xy @ self.e1),
                        float(xy @ self.e2),
                    ],
                    candidate_basis=basis,
                    sink_m=sink,
                    surface_depth_m=self.search_surface,
                )
                if sink >= c.entry_drop_m:
                    self.entry_since = now
            else:
                maximum = c.radius_m / (c.pitch_m / (2 * math.pi))
                remaining = self.lateral(
                    self.center + self.offset - self.mouth
                )
                if (
                    self.theta >= maximum - 1e-6
                    and np.linalg.norm(xy - remaining)
                    <= max(c.arrival_m, 0.001)
                ):
                    raise RuntimeError("Slide search radius exhausted")
        elif self.phase == "entry":
            sink = depth - float(self.search_surface)
            if sink >= c.entry_drop_m:
                if self.entry_since is None:
                    self.entry_since = now
                elif now - self.entry_since >= c.entry_hold_s:
                    self.anchor = self.lateral(position - self.mouth)
                    self.transition(
                        "insert",
                        now,
                        entry_basis="sustained measured sink",
                        sink_m=sink,
                    )
                    self.progress_depth = depth
            else:
                self.entry_since = None
                if now - self.progress_at >= c.entry_timeout_s:
                    self.search_surface = max(
                        float(self.search_surface), depth
                    )
                    self.transition(
                        "search",
                        now,
                        rejected_shallow_dip=True,
                        updated_surface_depth_m=self.search_surface,
                    )

        if self.phase == "insert":
            remaining = target_depth - depth
            if remaining <= c.arrival_m:
                self.stable += 1
                if self.stable >= (1 if self.native_force else 2):
                    self.done = True
            else:
                self.stable = 0
                if depth - self.progress_depth >= c.progress_m:
                    self.progress_at = now
                    self.progress_depth = depth
                elif now - self.progress_at >= c.jam_timeout_s:
                    raise RuntimeError("Slide insertion jammed or stalled")

        return {
            "phase": self.phase,
            "depth_m": depth,
            "inserted_depth_m": self.inserted_depth(position),
            "target_depth_m": target_depth,
            "normal_N": normal,
            "lateral_N": lateral,
            "moment_Nm": moment,
        }

    def command(self, actual: np.ndarray, dt: float) -> np.ndarray:
        """Generate the next bounded target pose."""
        position = np.asarray(actual, dtype=float)[:3, 3]
        c = self.c
        if self.native_force:
            lead = self.lateral(self.target[:3, 3] - position)
            length = float(np.linalg.norm(lead))
            if length > c.max_lead_m:
                lead *= c.max_lead_m / length
            self.target[:3, 3] = position + lead
            self.velocity = self.lateral(self.velocity)
        if self.contact_hold_pending:
            outward_lead = (
                0.0
                if self.native_force
                else max(
                    0.0,
                    float(
                        (self.target[:3, 3] - position) @ self.axis
                    ),
                )
            )
            self.target[:3, 3] = position + self.axis * outward_lead
            self.velocity.fill(0.0)
            self.contact_hold_pending = False
            return self.target.copy()
        dt = float(dt)
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Slide control interval must be positive")
        lateral = np.zeros(3)
        normal_speed = 0.0
        if self.native_force:
            if self.phase == "search":
                lateral = self.spiral_displacement(position, dt)
            elif self.phase in ("entry", "insert"):
                lateral = self.anchor - self.lateral(
                    self.target[:3, 3] - self.mouth
                )
        elif self.phase == "approach":
            normal_speed = c.approach_speed_m_s
        elif self.phase == "insert":
            normal_speed = c.insert_speed_m_s * float(
                np.clip(
                    1 - self.pressure / c.insertion_force_N,
                    -1.0,
                    1.0,
                )
            )
            remaining = self.effective_target_depth() - self.inward(
                position
            )
            normal_speed = min(normal_speed, max(0.0, remaining) / dt)
            lateral = self.anchor - self.lateral(
                self.target[:3, 3] - self.mouth
            )
        else:
            normal_speed = float(
                np.clip(
                    c.admittance_m_s_N * (c.normal_force_N - self.pressure),
                    -c.normal_speed_m_s,
                    c.normal_speed_m_s,
                )
            )
            if self.phase == "search":
                lateral = self.spiral_displacement(position, dt)
            else:
                lateral = self.anchor - self.lateral(
                    self.target[:3, 3] - self.mouth
                )
        length = float(np.linalg.norm(lateral))
        if length > c.slide_speed_m_s * dt:
            lateral *= c.slide_speed_m_s * dt / length
        velocity = lateral / dt - self.axis * normal_speed
        change = velocity - self.velocity
        change_norm = float(np.linalg.norm(change))
        if change_norm > c.acceleration_m_s2 * dt:
            change *= c.acceleration_m_s2 * dt / change_norm
        self.velocity += change
        desired = self.target.copy()
        desired[:3, 3] += self.velocity * dt
        if self.phase in ("entry", "insert"):
            desired[:3, 3] += self.anchor - self.lateral(
                desired[:3, 3] - self.mouth
            )
            self.velocity = self.axis * float(self.velocity @ self.axis)
        lead = desired[:3, 3] - position
        if self.native_force:
            lead = self.lateral(lead)
        lead_norm = float(np.linalg.norm(lead))
        if lead_norm > c.max_lead_m:
            desired[:3, 3] = position + lead * (
                c.max_lead_m / lead_norm
            )
        if not self.native_force:
            depth_limit = self.effective_target_depth()
            if self.phase == "entry":
                depth_limit = min(
                    depth_limit,
                    float(self.surface)
                    + c.entry_drop_m
                    + c.arrival_m,
                )
            excess = self.inward(desired[:3, 3]) - depth_limit
            if excess > 0:
                desired[:3, 3] += self.axis * excess
        desired[:3, :3] = self.goal[:3, :3]
        self.target = desired
        return desired.copy()


def _vector(value: object, length: int) -> np.ndarray:
    """Validate and copy a finite vector."""
    result = np.asarray(value, dtype=float)
    if result.shape != (length,) or not np.isfinite(result).all():
        raise ValueError(f"Expected a finite vector of length {length}")
    return result.copy()
