"""Bundle force-guided slide-search controller for USB insertion.

The controller is independent of the RealMan SDK. It observes measured TCP
and wrench feedback and emits bounded waypoints while the controller firmware
tracks a tool-axis force and permits lateral compliance.
"""

from __future__ import annotations

import dataclasses
import math
from collections import deque
from typing import Any

import numpy as np

_MAX_LEVER_M = 0.35
_MAX_SUPPORT_OFFSET_M = 0.0065


class InsertionStall(RuntimeError):
    """Retain the final feedback and phase history after a stalled insert."""

    def __init__(self, evidence: dict[str, Any]) -> None:
        """Expose the stall measurements to the workflow after motion stops."""
        self.evidence = evidence
        super().__init__(
            "Slide insertion jammed or stalled "
            f"(phase={evidence['phase']}, "
            f"inserted={1000 * evidence['inserted_depth_m']:.2f}mm, "
            f"remaining={1000 * evidence['remaining_m']:.2f}mm, "
            f"normal={evidence['normal_N']:.2f}N, "
            f"stalled={evidence['stalled_s']:.2f}s)"
        )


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
    search_mode: str = "spiral"
    adaptive_surface_tracking: bool = False
    surface_track_tau_s: float = 0.25
    surface_track_max_rate_m_s: float = 0.0012
    entry_stall_timeout_s: float = 0.35
    partial_dip_ratio: float = 0.35
    probe_step_m: float = 0.0007
    max_probe_steps: int = 6
    heuristic_wrench_force_N: float = 0.4
    edge_shift_m: float = 0.001
    edge_hold_s: float = 0.06

    @classmethod
    def load(cls, values: dict[str, Any]) -> Settings:
        """Validate a complete settings mapping."""
        raw = dict(values)
        raw.pop("force_stop_N", None)
        result = cls(**raw)
        if result.search_mode not in ("spiral", "heuristic"):
            raise ValueError(
                "Slide search_mode must be 'spiral' or 'heuristic'"
            )
        if not isinstance(result.adaptive_surface_tracking, bool):
            raise ValueError("Slide adaptive_surface_tracking must be boolean")
        if type(result.max_probe_steps) is not int or not (
            1 <= result.max_probe_steps <= 24
        ):
            raise ValueError(
                "Slide max_probe_steps must be an integer in 1..24"
            )
        non_numeric = {"search_mode", "adaptive_surface_tracking"}
        for name, value in dataclasses.asdict(result).items():
            if name in non_numeric:
                continue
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
        if not 0.1 <= result.partial_dip_ratio < 1.0:
            raise ValueError("Slide partial_dip_ratio must be in [0.1, 1.0)")
        if result.search_mode == "heuristic" and (
            result.probe_step_m > result.radius_m
            or result.edge_hold_s >= result.entry_timeout_s
        ):
            raise ValueError("Invalid slide probe distance or edge hold time")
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
        confirm_entry: bool = False,
    ) -> None:
        """Initialize from a bounded pose directly above the selected mouth."""
        self.c = settings
        self.native_force = native_force
        self.confirm_entry = confirm_entry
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
        self._settle_start_depth = 0.0
        self._settle_started = 0.0
        self._settle_samples: list[dict[str, Any]] = []
        self._rebound_recovered = False
        self.began = float(now)
        self.velocity = np.zeros(3)
        self.stable = 0
        self.done = False
        self._last_obs_time: float | None = None
        self._last_obs_depth: float | None = None
        self._support_reference: np.ndarray | None = None
        self._reference_ratio = np.zeros(3)
        self._reference_position = np.zeros(3)
        self._flat_samples: deque[tuple[np.ndarray, np.ndarray]] = deque(
            maxlen=24
        )
        self._lever_m: float | None = None
        self._flat_support = np.zeros(3)
        self._shear_range = 0.0
        self._edge_direction: np.ndarray | None = None
        self._edge_since: float | None = None
        self._edge_samples = 0
        self._edge_evidence: dict[str, Any] = {}
        self._moment_probe_used = False
        self._support_magnitude = 0.0
        self._probe_support = 0.0
        self._entry_progress_sink = 0.0
        self._entry_progress_at = float(now)
        self._probe_origin = np.zeros(3)
        self._probe_best_xy = np.zeros(3)
        self._probe_best_sink = 0.0
        self._probe_queue: list[np.ndarray] = []
        self._probe_visited: list[np.ndarray] = []
        self._probe_target = np.zeros(3)
        self._probe_steps_used = 0
        self._probe_samples: list[dict[str, Any]] = []
        self._probe_step_started = float(now)
        self._last_probe_xy: np.ndarray | None = None

    def _clamp_to_radius(self, xy: np.ndarray) -> np.ndarray:
        """Clamp a lateral vector relative to mouth inside radius_m."""
        xy_lat = self.lateral(xy)
        norm = float(np.linalg.norm(xy_lat))
        if norm > self.c.radius_m and norm > 0.0:
            return xy_lat * (self.c.radius_m / norm)
        return xy_lat

    def _reset_edge(self) -> None:
        """Discard stale evidence when contact or the search region changes."""
        self._edge_since = None
        self._edge_samples = 0
        self._edge_direction = None

    def _fit_flat_contact(
        self, ratio: np.ndarray, support: np.ndarray
    ) -> None:
        """Estimate the effective moment arm from flat sliding contact.

        For normal n and axial distance L from the wrench origin, the
        observed n x M / Fn is the support point plus L * Ft / Fn. Fit
        one common slope across both tangents and a constant grasp bias.
        Require varying friction and submillimetre residuals before use.
        """
        self._flat_samples.append((ratio, support))
        if len(self._flat_samples) < 8:
            return
        ratios, supports = np.asarray(self._flat_samples).transpose(1, 0, 2)
        centered = ratios - ratios.mean(axis=0)
        energy = float(np.sum(centered**2))
        if energy < len(ratios) * 0.05**2:
            return
        lever = float(np.sum(centered * supports) / energy)
        if not 0.0 <= lever <= _MAX_LEVER_M:
            return
        corrected = supports - lever * ratios
        baseline = corrected.mean(axis=0)
        residuals = np.linalg.norm(corrected - baseline, axis=1)
        if (
            np.max(residuals) > self.c.edge_shift_m
            or np.mean(residuals**2) > (0.5 * self.c.edge_shift_m) ** 2
            or np.linalg.norm(baseline) > _MAX_SUPPORT_OFFSET_M
        ):
            return
        self._lever_m = lever
        self._flat_support = baseline
        self._shear_range = float(np.max(np.linalg.norm(ratios, axis=1)))
        self._reset_edge()

    def _support_cue(self, wrench: np.ndarray) -> np.ndarray | None:
        """Estimate the unsupported side after removing sliding friction."""
        if not (
            self.c.contact_N <= self.pressure
            <= self.c.normal_force_N + self.c.contact_N
        ):
            return None
        scale = self.c.reaction_sign / self.pressure
        shear = self.lateral(wrench[:3])
        cue = np.cross(wrench[3:], self.axis) * scale
        if self._lever_m is not None:
            ratio = shear * scale
            if np.linalg.norm(ratio) > self._shear_range + 1e-6:
                return None
            cue += self._flat_support + self._lever_m * ratio
        elif (
            np.linalg.norm(shear) > self.c.heuristic_wrench_force_N
            or np.linalg.norm(shear) * _MAX_LEVER_M
            > 0.5 * self.c.edge_shift_m * self.pressure
        ):
            return None
        if not (
            self.c.edge_shift_m <= np.linalg.norm(cue) <= _MAX_SUPPORT_OFFSET_M
        ):
            return None
        return cue

    def _edge_candidate(
        self,
        now: float,
        xy: np.ndarray,
        sink: float,
        wrench: np.ndarray,
        dt: float,
    ) -> bool:
        """Detect sustained unloading or a shift in the support distribution.

        The moment divided by normal load is a direction cue only. Changes in
        sliding friction can create a similar torque at the wrist, so compare
        samples at similar shear and check the cue by probing locally.
        """
        settings = self.c
        normal = self.pressure
        if dt <= 0 or dt > 0.15 or normal < settings.contact_N:
            self._reset_edge()
            self._support_reference = None
            self._flat_samples.clear()
            self._lever_m = None
            self._edge_evidence = {"contact": "uncertain"}
            return False
        if normal > settings.normal_force_N + settings.contact_N:
            self._reset_edge()
            self._support_reference = None
            self._edge_evidence = {"contact": "loaded", "normal_N": normal}
            return False
        shear = self.lateral(wrench[:3]) * settings.reaction_sign
        support = (
            np.cross(self.axis, wrench[3:]) * settings.reaction_sign / normal
        )
        partial = sink >= settings.partial_dip_ratio * settings.entry_drop_m
        unloaded = (
            settings.normal_force_N - normal >= settings.entry_force_drop_N
        )
        ratio = shear / normal
        if (
            self._lever_m is None
            and self.phase == "search"
            and not unloaded
            and abs(sink) < settings.pause_drop_m
        ):
            self._fit_flat_contact(ratio, support)
        if self._support_reference is None and not unloaded and not partial:
            self._support_reference = support
            self._reference_ratio = ratio
            self._reference_position = xy
        direction = None
        shift = 0.0
        if self._support_reference is not None and self._lever_m is None:
            delta = self._support_reference - support
            shift = float(np.linalg.norm(delta))
            ratio_change = np.linalg.norm(ratio - self._reference_ratio)
            travel = np.linalg.norm(xy - self._reference_position)
            if (
                settings.edge_shift_m <= shift <= _MAX_SUPPORT_OFFSET_M
                and ratio_change * _MAX_LEVER_M <= 0.5 * settings.edge_shift_m
                and np.linalg.norm(shear) <= settings.heuristic_wrench_force_N
                and (partial or travel >= 0.5 * settings.probe_step_m)
            ):
                direction = delta / shift
            elif self.phase == "search" and not unloaded and not partial:
                weight = min(1.0, dt / 0.20)
                self._support_reference -= weight * delta
                self._reference_ratio += weight * (
                    ratio - self._reference_ratio
                )
                self._reference_position += weight * (
                    xy - self._reference_position
                )
        cue = self._support_cue(wrench)
        self._support_magnitude = 0.0
        if cue is not None and not unloaded:
            self._support_magnitude = float(np.linalg.norm(cue))
            direction = cue / self._support_magnitude
        if direction is None and not (partial and unloaded):
            self._reset_edge()
        else:
            previous = self._edge_direction
            if (direction is None) != (previous is None) or (
                direction is not None
                and previous is not None
                and direction @ previous < 0.8
            ):
                self._reset_edge()
            if self._edge_since is None:
                self._edge_since = now
            self._edge_direction = direction
            self._edge_samples += 1
        duration = 0.0 if self._edge_since is None else now - self._edge_since
        confirmed = self._edge_samples >= 3 and duration >= settings.edge_hold_s
        self._edge_evidence = {
            "contact": "possible_edge" if confirmed else "unconfirmed",
            "support_shift_m": shift,
            "effective_lever_m": self._lever_m,
            "axial_support_offset_m": self._support_magnitude,
            "normal_N": normal,
            "lateral_N": float(np.linalg.norm(shear)),
            "sink_m": sink,
            "edge_duration_s": duration,
            "edge_direction_world": (
                None if direction is None else direction.tolist()
            ),
        }
        return confirmed

    def _build_probe_neighbors(self, origin: np.ndarray) -> list[np.ndarray]:
        """Generate bounded local probe points ordered by wrench cue."""
        step = self.c.probe_step_m
        directions = [
            self.e1,
            -self.e1,
            self.e2,
            -self.e2,
        ]
        cue = self._edge_direction
        if cue is not None:
            directions.sort(
                key=lambda direction: float(direction @ cue), reverse=True
            )
        candidates: list[np.ndarray] = []
        for direction in directions:
            point = self._clamp_to_radius(origin + step * direction)
            if all(
                float(np.linalg.norm(point - prev)) > 0.35 * step
                for prev in self._probe_visited
            ):
                candidates.append(point)
        return candidates

    def _new_probe_region(self, xy: np.ndarray) -> bool:
        """Avoid repeatedly probing the same rejected contact."""
        if self._probe_steps_used >= self.c.max_probe_steps:
            return False
        return self._last_probe_xy is None or (
            np.linalg.norm(xy - self._last_probe_xy)
            >= 1.5 * self.c.probe_step_m
        )

    def _start_local_probe(self, now: float, sink: float) -> None:
        """Start a bounded hill-climbing micro-probe around a partial dip."""
        self._probe_origin = self._clamp_to_radius(self.anchor)
        self._last_probe_xy = self._probe_origin.copy()
        self._probe_best_xy = self._probe_origin.copy()
        self._probe_best_sink = float(sink)
        self._probe_support = self._support_magnitude
        self._probe_samples = []
        self._probe_visited = [self._probe_origin.copy()]
        if sink < self.c.partial_dip_ratio * self.c.entry_drop_m:
            self._moment_probe_used = True
            self._probe_queue = self._directed_probe(self._probe_origin)
        else:
            self._probe_queue = self._build_probe_neighbors(self._probe_origin)
        if not self._probe_queue:
            self.transition(
                "search",
                now,
                rejected_shallow_dip=True,
                updated_surface_depth_m=self.search_surface,
            )
            return
        self._advance_probe(now)
        self.transition(
            "probe",
            now,
            probe_origin_xy_m=[
                float(self._probe_origin @ self.e1),
                float(self._probe_origin @ self.e2),
            ],
            partial_sink_m=self._probe_best_sink,
            contact_evidence=self._edge_evidence,
            samples=self._probe_samples,
        )

    def _advance_probe(self, now: float) -> None:
        """Count the step on dispatch, including interrupted probes."""
        self._probe_target = self._probe_queue.pop(0)
        self._probe_visited.append(self._probe_target.copy())
        self._probe_step_started = float(now)
        self._probe_steps_used += 1

    def _directed_probe(self, origin: np.ndarray) -> list[np.ndarray]:
        """Return a single unvisited step toward the suspected opening."""
        if self._edge_direction is None:
            return []
        target = self._clamp_to_radius(
            origin + self.c.probe_step_m * self._edge_direction
        )
        if any(
            np.linalg.norm(target - point) < 0.35 * self.c.probe_step_m
            for point in self._probe_visited
        ):
            return []
        return [target]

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

    def _settle_deadline(self) -> float:
        """Bound both uninterrupted stagnation and total low-force dwell."""
        return min(
            self.progress_at + self.c.entry_timeout_s,
            self._settle_started + 2 * self.c.entry_timeout_s,
            self._settle_started + self.c.jam_timeout_s,
        )

    def _recover_unloaded_rebound(
        self, depth: float, xy: np.ndarray, now: float
    ) -> bool:
        """Resume a spiral once after an unconfirmed dip fully springs back."""
        c = self.c
        if (
            self._rebound_recovered
            or c.search_mode != "heuristic"
            or len(self._settle_samples) < 2
            or now >= self._settle_deadline()
            or np.linalg.norm(xy) > c.radius_m
            or self.progress_depth > self._settle_start_depth
        ):
            return False
        previous, current = self._settle_samples[-2:]
        if current["time_s"] <= previous["time_s"]:
            return False
        for sample in (previous, current):
            measured = self._settle_start_depth + sample["advance_m"]
            if (
                measured > min(0.0, float(self.search_surface))
                or measured - float(self.surface) >= c.entry_drop_m
                or sample["advance_m"] > -c.entry_drop_m
                or abs(sample["normal_N"]) >= c.contact_N
                or sample["lateral_N"] >= c.contact_N
            ):
                return False

        # Keep the spiral angle and radius. First hold the measured pose to
        # discard any pending lateral command from before the false entry.
        self._rebound_recovered = True
        self.contact_hold_pending = True
        self.anchor = xy.copy()
        self.stable = 0
        self._reset_edge()
        self._support_reference = None
        self.transition(
            "search",
            now,
            recovered_unloaded_rebound=True,
            depth_m=depth,
            surface_depth_m=self.search_surface,
            offset_xy_m=xy.tolist(),
        )
        return True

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
        self.offset = pitch * self.theta * (
            math.cos(self.theta) * self.e1 + math.sin(self.theta) * self.e2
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
        lateral_vec = self.lateral(wrench[:3])
        lateral = float(np.linalg.norm(lateral_vec))
        moment = float(np.linalg.norm(wrench[3:]))
        depth = self.inward(position)
        target_depth = self.effective_target_depth()
        c = self.c
        dt_obs = (
            float(now - self._last_obs_time)
            if self._last_obs_time is not None
            else 0.0
        )
        prev_depth = self._last_obs_depth
        self._last_obs_time = float(now)
        self._last_obs_depth = depth
        if np.linalg.norm(
            self.lateral(position - self.mouth)
        ) > c.radius_m + 0.005:
            raise RuntimeError("Slide pose is outside the search radius")
        if depth > target_depth + 0.005:
            raise RuntimeError("Slide pose is deeper than its bound")
        self.pressure = normal
        xy = self.lateral(position - self.mouth)
        if (
            not self.done
            and self.phase not in ("settle", "insert")
            and depth >= self.depth - c.arrival_m
        ):
            previous_phase = self.phase
            self.anchor = xy
            self.transition(
                "insert",
                now,
                entry_basis="measured nominal target depth",
                previous_phase=previous_phase,
                depth_m=depth,
                nominal_target_depth_m=self.depth,
                target_tolerance_m=c.arrival_m,
                trigger_normal_N=normal,
            )
            self.progress_depth = depth
            self.done = True
        edge = False
        if c.search_mode == "heuristic" and self.phase in ("search", "entry"):
            edge = self._edge_candidate(
                now, xy, depth - float(self.search_surface), wrench, dt_obs
            )
            self.events[-1].setdefault("wrench_samples", []).append({
                "time_s": now - self.began,
                "offset_xy_m": xy.tolist(),
                "depth_m": depth,
                "delta_wrench_world": wrench.tolist(),
                "effective_lever_m": self._lever_m,
                "edge_direction_world": self._edge_evidence.get(
                    "edge_direction_world"
                ),
                "edge_confirmed": edge,
            })

        if self.phase == "approach":
            entry_depth = min(c.surface_uncertainty_m, self.depth)
            if depth >= entry_depth:
                self.surface = 0.0
                self.search_surface = 0.0
                self.anchor = self.lateral(position - self.mouth)
                self.contact_hold_pending = True
                basis = (
                    "CAD mouth, resistance past mouth uncertainty"
                    if normal >= c.contact_N
                    else "CAD mouth, unobstructed approach"
                )
                self.transition(
                    "insert",
                    now,
                    entry_basis=basis,
                    depth_m=depth,
                    trigger_normal_N=normal,
                )
                self.progress_depth = depth
            elif normal >= c.contact_N:
                if depth < -c.surface_uncertainty_m:
                    raise RuntimeError(
                        "Surface is outside expected mouth uncertainty "
                        f"(depth={depth:.4f} m, "
                        f"limit=+/-{c.surface_uncertainty_m:.4f} m, "
                        f"normal={normal:.2f} N)"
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
                    search_mode=c.search_mode,
                )
        elif self.phase == "search":
            sink = depth - float(self.search_surface)
            force_drop = (
                c.normal_force_N - normal >= c.entry_force_drop_N
            )
            if (
                c.adaptive_surface_tracking
                and prev_depth is not None
                and dt_obs > 1e-4
                and normal >= c.contact_N
                and not force_drop
                and sink < c.pause_drop_m
            ):
                dz_dt = (depth - prev_depth) / dt_obs
                if abs(dz_dt) <= c.surface_track_max_rate_m_s and not edge:
                    alpha = min(1.0, dt_obs / c.surface_track_tau_s)
                    updated = float(self.search_surface) + alpha * (
                        depth - float(self.search_surface)
                    )
                    low_bound = float(self.surface) - c.surface_uncertainty_m
                    high_bound = float(self.surface) + c.surface_uncertainty_m
                    self.search_surface = float(
                        np.clip(updated, low_bound, high_bound)
                    )
                    sink = depth - float(self.search_surface)
            if sink >= c.pause_drop_m or (
                sink >= min(c.pause_drop_m, 0.0001) and force_drop
            ):
                self.anchor = xy
                self.contact_hold_pending = True
                self._entry_progress_sink = sink
                self._entry_progress_at = float(now)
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
                    contact_evidence=self._edge_evidence,
                    sink_m=sink,
                    surface_depth_m=self.search_surface,
                )
                if sink >= c.entry_drop_m:
                    self.entry_since = now
            elif (
                edge
                and not self._moment_probe_used
                and self._new_probe_region(xy)
            ):
                self.anchor = xy
                self.contact_hold_pending = True
                self._start_local_probe(now, sink)
            else:
                maximum = 2 * math.pi * c.radius_m / c.pitch_m
                remaining = self.lateral(
                    self.center + self.offset - self.mouth
                )
                if (
                    self.theta >= maximum - 1e-6
                    and np.linalg.norm(xy - remaining)
                    <= max(c.arrival_m, 0.001)
                ):
                    raise RuntimeError("Slide search radius exhausted")
        elif self.phase == "probe":
            sink = depth - float(self.search_surface)
            self._probe_samples.append({
                "time_s": float(now - self.began),
                "step": self._probe_steps_used,
                "target_offset_world_m": self._probe_target.tolist(),
                "measured_offset_world_m": xy.tolist(),
                "sink_m": sink,
                "delta_wrench_world": wrench.tolist(),
            })
            # Stop on a new unloaded dip. A probe from a stalled partial
            # dip already has depth and unloading before its first step.
            unloading = c.normal_force_N - normal >= c.entry_force_drop_N
            loaded = normal > c.normal_force_N + c.contact_N
            advance = sink - max(0.0, self._probe_best_sink)
            if loaded or sink >= c.entry_drop_m or (
                unloading and advance >= min(c.pause_drop_m, 0.0001)
            ):
                self.anchor = xy
                self.contact_hold_pending = True
                self._entry_progress_sink = sink
                self._entry_progress_at = float(now)
                self.transition(
                    "entry",
                    now,
                    search_xy_m=[
                        float(xy @ self.e1),
                        float(xy @ self.e2),
                    ],
                    candidate_basis=(
                        "probe_load_hold" if loaded else "heuristic_probe_entry"
                    ),
                    sink_m=sink,
                    surface_depth_m=self.search_surface,
                )
                if sink >= c.entry_drop_m:
                    self.entry_since = now
            else:
                if (
                    sink >= c.partial_dip_ratio * c.entry_drop_m
                    and sink > self._probe_best_sink + c.progress_m
                ):
                    self._probe_best_sink = sink
                    self._probe_best_xy = xy.copy()
                    self._probe_origin = xy.copy()
                    self._probe_queue = self._build_probe_neighbors(xy)
                dist_to_target = float(np.linalg.norm(xy - self._probe_target))
                probe_tol = min(c.arrival_m, 0.35 * c.probe_step_m)
                arrived = (
                    dist_to_target <= max(probe_tol, 0.00015)
                    and now - self._probe_step_started >= 0.06
                )
                if arrived or now - self._probe_step_started >= 0.30:
                    cue = self._support_cue(wrench)
                    if (
                        arrived
                        and not self._probe_queue
                        and self._probe_support > 0
                        and self._edge_direction is not None
                        and cue is not None
                        and cue @ self._edge_direction
                        > self._probe_support + c.progress_m
                    ):
                        self._probe_support = float(np.linalg.norm(cue))
                        self._edge_direction = cue / self._probe_support
                        self._probe_queue = self._directed_probe(xy)
                    if (
                        self._probe_steps_used >= c.max_probe_steps
                        or not self._probe_queue
                    ):
                        self._last_probe_xy = self._probe_best_xy.copy()
                        self._reset_edge()
                        self._support_reference = None
                        self.search_surface = min(
                            float(self.surface) + c.surface_uncertainty_m,
                            max(float(self.search_surface), depth),
                        )
                        self.transition(
                            "search",
                            now,
                            probe_exhausted=True,
                            probe_steps_used=self._probe_steps_used,
                            best_probe_sink_m=self._probe_best_sink,
                            updated_surface_depth_m=self.search_surface,
                        )
                    else:
                        self._advance_probe(now)
        elif self.phase == "entry":
            sink = depth - float(self.search_surface)
            if sink > self._entry_progress_sink + c.progress_m:
                self._entry_progress_sink = sink
                self._entry_progress_at = float(now)
            if sink >= c.entry_drop_m:
                if self.entry_since is None:
                    self.entry_since = now
                elif now - self.entry_since >= c.entry_hold_s:
                    self.anchor = self.lateral(position - self.mouth)
                    self.transition(
                        "settle" if self.confirm_entry else "insert",
                        now,
                        entry_basis="sustained measured sink",
                        sink_m=sink,
                        trigger_normal_N=normal,
                    )
                    self.progress_depth = depth
                    if self.confirm_entry:
                        self._settle_started = now
                        self._settle_start_depth = depth
                        self._settle_samples = []
                        self.events[-1]["samples"] = self._settle_samples
                        self.stable = 0
            else:
                self.entry_since = None
                fast_reject = False
                if c.adaptive_surface_tracking or c.search_mode == "heuristic":
                    stalled = (
                        now - self._entry_progress_at >= c.entry_stall_timeout_s
                    )
                    rebounded = (
                        now - self.progress_at >= 0.12
                        and sink < 0.5 * c.pause_drop_m
                        and normal >= c.contact_N
                    )
                    fast_reject = stalled or rebounded
                if (
                    now - self.progress_at >= c.entry_timeout_s
                    or fast_reject
                ):
                    if (
                        edge
                        and sink >= c.partial_dip_ratio * c.entry_drop_m
                        and self._new_probe_region(xy)
                    ):
                        self._start_local_probe(now, sink)
                    else:
                        self.search_surface = min(
                            float(self.surface) + c.surface_uncertainty_m,
                            max(float(self.search_surface), depth),
                        )
                        self.transition(
                            "search",
                            now,
                            rejected_shallow_dip=True,
                            fast_rejected=bool(fast_reject),
                            contact_evidence=self._edge_evidence,
                            updated_surface_depth_m=self.search_surface,
                        )

        elif self.phase == "settle":
            # Measure total descent from entry, but time stalls from the last
            # new depth milestone. Rebounds must not renew the time budget.
            advance = depth - self._settle_start_depth
            self.anchor = xy
            if depth - self.progress_depth >= c.progress_m:
                self.progress_depth = depth
                self.progress_at = now
            self._settle_samples.append({
                "time_s": now - self._settle_started,
                "delta_wrench_world": wrench.tolist(),
                "advance_m": advance,
                "offset_xy_m": xy.tolist(),
                "normal_N": normal,
                "lateral_N": lateral,
                "moment_Nm": moment,
            })
            if (
                not self._recover_unloaded_rebound(depth, xy, now)
                and advance >= max(c.pause_drop_m, c.progress_m)
                # A loaded rim can deflect enough to look like entry.
                and abs(normal) <= c.normal_force_N + c.contact_N
                and now < self._settle_deadline()
            ):
                self.stable += 1
                if self.stable >= 2:
                    self.transition(
                        "insert",
                        now,
                        entry_basis="continued low-force descent",
                        advance_m=advance,
                        sink_m=depth - float(self.search_surface),
                        trigger_normal_N=normal,
                    )
                    self.progress_depth = depth
                    self.stable = 0
            else:
                self.stable = 0

        if self.phase in ("settle", "insert"):
            remaining = target_depth - depth
            if remaining <= c.arrival_m:
                self.stable += 1
                if self.stable >= (1 if self.native_force else 2):
                    self.done = True
            else:
                if self.phase == "insert":
                    self.stable = 0
                    if depth - self.progress_depth >= c.progress_m:
                        self.progress_at = now
                        self.progress_depth = depth
                    deadline = self.progress_at + c.jam_timeout_s
                else:
                    deadline = self._settle_deadline()
                if now >= deadline:
                    raise InsertionStall(
                        {
                            "phase": self.phase,
                            "duration_s": now - self.began,
                            "stalled_s": now - self.progress_at,
                            "inserted_depth_m": self.inserted_depth(position),
                            "target_depth_m": self.depth,
                            "remaining_m": remaining,
                            "surface_depth_m": self.surface,
                            "offset_xy_m": xy.tolist(),
                            "normal_N": normal,
                            "lateral_N": lateral,
                            "moment_Nm": moment,
                            "delta_wrench_world": wrench.tolist(),
                            "T_world_tcp": actual.tolist(),
                            "events": self.events.copy(),
                        }
                    )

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
        if self.contact_hold_pending or self.phase == "settle":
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
            elif self.phase == "probe":
                lateral = self.lateral(
                    self.mouth + self._probe_target - self.target[:3, 3]
                )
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
            elif self.phase == "probe":
                lateral = self.lateral(
                    self.mouth + self._probe_target - self.target[:3, 3]
                )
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
        if c.search_mode == "heuristic" and self.phase in ("search", "probe"):
            offset = self.lateral(desired[:3, 3] - self.mouth)
            desired[:3, 3] += self._clamp_to_radius(offset) - offset
            if np.linalg.norm(self.lateral(desired[:3, 3] - position)) > (
                c.max_lead_m + 1e-9
            ):
                raise RuntimeError(
                    "No slide target within radius and lead limits"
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
