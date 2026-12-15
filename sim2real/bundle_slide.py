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
_REBOUND_MAX_MOMENT_NM = 0.05
_REBOUND_MAX_SAMPLE_GAP_S = 0.15
_DETECTOR_REBOUND_MIN_RATIO = 0.75
_DETECTOR_REBOUND_MAX_RESIDUAL_RATIO = 0.35
_TRAY_STOP_OFFSET_M = 0.0015
_VISUAL_HINT_COOLDOWN_S = 0.4
_VISUAL_HINT_MIN_DELTA_M = 0.0008
_VISUAL_HINT_MIN_SHIFT_M = 0.0005


class InsertionStall(RuntimeError):
    """Retain the final feedback and phase history after a stalled insert."""

    event_name = "bundle_insertion_stalled"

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
    target_z_tolerance_m: float = 0.002
    reaction_sign: float = 1.0
    timeout_s: float = 180.0
    insert_xy_control_mode: int = 1
    force_limit_N: float = 25.0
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
    hover_search: bool = False
    hover_clearance_m: float = 0.0025
    hover_step_m: float = 0.0007
    hover_lift_speed_m_s: float = 0.018
    hover_probe_force_N: float = 2.0
    hover_contact_hold_s: float = 0.06
    hover_probe_timeout_s: float = 1.0

    @classmethod
    def load(cls, values: dict[str, Any]) -> Settings:
        """Validate a complete settings mapping."""
        raw = dict(values)
        raw.pop("force_stop_N", None)
        # Older workcell files paired the limit with an automatic lift.
        raw.pop("force_retract_lift_m", None)
        if "force_retract_threshold_N" in raw:
            limit = raw.pop("force_retract_threshold_N")
            if raw.setdefault("force_limit_N", limit) != limit:
                raise ValueError("Conflicting slide force limits")
        result = cls(**raw)
        if result.search_mode not in ("spiral", "heuristic"):
            raise ValueError(
                "Slide search_mode must be 'spiral' or 'heuristic'"
            )
        if not isinstance(result.adaptive_surface_tracking, bool):
            raise ValueError("Slide adaptive_surface_tracking must be boolean")
        if not isinstance(result.hover_search, bool):
            raise ValueError("Slide hover_search must be boolean")
        if type(result.max_probe_steps) is not int or not (
            1 <= result.max_probe_steps <= 24
        ):
            raise ValueError(
                "Slide max_probe_steps must be an integer in 1..24"
            )
        non_numeric = {
            "search_mode",
            "adaptive_surface_tracking",
            "hover_search",
        }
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
        if not 0.0005 <= result.hover_clearance_m <= 0.010:
            raise ValueError(
                "Slide hover_clearance_m must be in [0.0005, 0.010]"
            )
        if result.hover_step_m > result.radius_m:
            raise ValueError("Slide hover_step_m cannot exceed radius_m")
        if result.search_mode == "heuristic" and (
            result.probe_step_m > result.radius_m
            or result.edge_hold_s >= result.entry_timeout_s
        ):
            raise ValueError("Invalid slide probe distance or edge hold time")
        return result

    def unloaded(self, normal: float, lateral: float, moment: float) -> bool:
        """Require low axial, lateral and torque readings before recovery."""
        unloaded = 0.5 * self.contact_N
        return (
            abs(normal) < unloaded
            and lateral < max(self.heuristic_wrench_force_N, unloaded)
            and moment < _REBOUND_MAX_MOMENT_NM
        )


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
        output_tray: bool = False,
        fixed_detector_target: bool = False,
    ) -> None:
        """Initialize from a bounded pose directly above the selected mouth."""
        self.c = settings
        self.native_force = native_force
        self.confirm_entry = confirm_entry
        self.output_tray = output_tray
        self.fixed_detector_target = fixed_detector_target
        self.fixed_detector_stop = False
        self.direct_tray_entry = False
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
        self._search_cycle = 0
        self._at_search_end_since: float | None = None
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
        self._settle_trigger_normal = 0.0
        self._rebound_recovered = False
        self._rebound_count = 0
        self._last_rebound_xy: np.ndarray | None = None
        self._last_rebound_theta: float | None = None
        self._rejected_dip_xy: np.ndarray | None = None
        self._stalled_settle_xy: np.ndarray | None = None
        self._stalled_settle_depth: float | None = None
        self._detector_rebound_pending = False
        self._hover_target_xy = np.zeros(3)
        self._hover_contact_since: float | None = None
        self._hover_probe_deepest: float = float(self.progress_depth)
        self._hover_surface_samples: deque[float] = deque(maxlen=7)
        self._hover_probe_count = 0
        self.visual_hint_count = 0
        self._last_visual_hint_at = -math.inf
        self._visual_hint_xy: np.ndarray | None = None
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

    def contact_travel(self, position: np.ndarray) -> float:
        """Return travel after first contact, even when contact was late."""
        depth = self.inward(position)
        return depth - self.surface if self.surface is not None else depth

    def inserted_depth(self, position: np.ndarray) -> float:
        """Measure insertion against the reference used for the stop."""
        if self.output_tray or self.fixed_detector_stop:
            return self.inward(position)
        return self.contact_travel(position)

    def effective_target_depth(self) -> float:
        """Only the detector uses a contact-relative endpoint."""
        if (
            not self.output_tray
            and not self.fixed_detector_stop
            and self.surface is not None
        ):
            return min(
                self.depth + self.c.surface_uncertainty_m,
                self.surface + self.depth,
            )
        return self.depth

    @property
    def fixed_detector_min_travel(self) -> float:
        """Require contact travel within one tolerance of the usual minimum."""
        return self.depth - 2 * self.c.target_z_tolerance_m

    def _at_fixed_detector_target(self) -> bool:
        """Check a straight descent when the two depth bands are disjoint."""
        settings = self.c
        tolerance = settings.target_z_tolerance_m
        if (
            not self.fixed_detector_target
            or self.output_tray
            or not self.native_force
            or not self.confirm_entry
            or self.surface is None
            or self.surface <= 2 * tolerance + 1e-12
            or self.fixed_detector_min_travel <= 0
            or self.theta != 0
            or self._search_cycle > 0
            or self._moment_probe_used
            or self._probe_steps_used
            or self._rebound_recovered
            or self.events[-1].get("previous_phase") != "insert"
            or len(self._settle_samples) < 2
        ):
            return False
        previous, current = self._settle_samples[-2:]
        gap = current["time_s"] - previous["time_s"]
        if (
            not 0 < gap <= _REBOUND_MAX_SAMPLE_GAP_S
            or current["advance_m"] - previous["advance_m"]
            < settings.progress_m
            or self._settle_start_depth + current["advance_m"] - self.surface
            < self.fixed_detector_min_travel
        ):
            return False
        for sample in (previous, current):
            depth = self._settle_start_depth + sample["advance_m"]
            if (
                not self.depth <= depth <= self.depth + tolerance
                or abs(sample["normal_N"]) >= settings.contact_N
                or sample["lateral_N"] >= settings.normal_force_N
                or sample["moment_Nm"] >= settings.contact_N * _MAX_LEVER_M
                or math.hypot(*sample["offset_xy_m"]) > settings.radius_m
            ):
                return False
        return True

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
        self._at_search_end_since = None
        self.progress_at = float(now)
        self.entry_since = None

    @property
    def vendor_force_active(self) -> bool:
        """Return whether firmware owns the insertion axis."""
        return self.native_force

    def _hover_target_depth(self) -> float:
        """Return inward depth corresponding to mid-air hover clearance."""
        return float(self.search_surface) - self.c.hover_clearance_m

    def _next_hover_target(self) -> np.ndarray:
        """Return the next spiral XY point for floating probe search."""
        if self._visual_hint_xy is not None:
            target = self._clamp_to_radius(self._visual_hint_xy)
            self._visual_hint_xy = None
            self.offset = target.copy()
            return target
        c = self.c
        base = self.lateral(self.center - self.mouth)
        pitch = c.pitch_m / (2 * math.pi)
        if self.theta <= 0.0:
            radius = min(c.pitch_m, c.radius_m)
            self.theta = radius / pitch if pitch > 0 else 0.0
        else:
            current_r = max(c.pitch_m, pitch * self.theta)
            self.theta += c.hover_step_m / current_r
            radius = pitch * self.theta
            if radius > c.radius_m:
                self._search_cycle += 1
                self.theta = 0.0
                target = self._clamp_to_radius(base)
                self.offset = target.copy()
                return target
        angle_offset = self._search_cycle * 2 * math.pi * 0.61803398875
        angle = self.theta + angle_offset
        target = base + radius * (
            math.cos(angle) * self.e1 + math.sin(angle) * self.e2
        )
        target = self._clamp_to_radius(target)
        self.offset = target.copy()
        return target

    def apply_visual_hint(
        self,
        delta_xy_world_m: np.ndarray,
        position: np.ndarray,
        now: float,
    ) -> dict[str, Any] | None:
        """Steer active search toward a visually observed hole offset."""
        if self.done or self.phase not in (
            "search",
            "probe",
            "hover_lift",
            "hover_move",
            "hover_probe",
        ):
            return None
        if float(now) - self._last_visual_hint_at < _VISUAL_HINT_COOLDOWN_S:
            return None
        pos = _vector(position, 3)
        if (
            self.surface is not None
            and self.inward(pos) - self.surface >= self.c.pause_drop_m
        ):
            return None
        raw = np.asarray(delta_xy_world_m, dtype=float)
        if raw.shape == (2,):
            delta_world = np.array([raw[0], raw[1], 0.0], dtype=float)
        elif raw.shape == (3,):
            delta_world = raw.copy()
        else:
            return None
        if not np.isfinite(delta_world).all():
            return None
        delta_lat = self.lateral(delta_world)
        delta_norm = float(np.linalg.norm(delta_lat))
        max_hint_m = max(self.c.radius_m * 1.5, 0.010)
        if not (_VISUAL_HINT_MIN_DELTA_M <= delta_norm <= max_hint_m):
            return None
        current_xy = self.lateral(pos - self.mouth)
        suggested_xy = self._clamp_to_radius(current_xy + delta_lat)
        center_xy = self.lateral(self.center - self.mouth)
        center_shift = float(np.linalg.norm(suggested_xy - center_xy))
        if center_shift < _VISUAL_HINT_MIN_SHIFT_M:
            if not self.c.hover_search:
                return None
            hover_shift = float(
                np.linalg.norm(suggested_xy - self._hover_target_xy)
            )
            if hover_shift < _VISUAL_HINT_MIN_SHIFT_M:
                return None
        self.center = self.mouth + suggested_xy
        self.theta = 0.0
        self.offset = np.zeros(3)
        self._search_cycle = 0
        self._at_search_end_since = None
        self.visual_hint_count += 1
        self._last_visual_hint_at = float(now)
        if self.c.hover_search:
            if self.phase == "hover_move":
                self._hover_target_xy = suggested_xy.copy()
                self.offset = suggested_xy.copy()
                self._visual_hint_xy = None
            else:
                self._visual_hint_xy = suggested_xy.copy()
        elif self.phase == "probe":
            self.transition(
                "search",
                now,
                reason="visual_hint",
                center_offset_m=suggested_xy.tolist(),
            )
        event = {
            "phase": self.phase,
            "event": "visual_hint_applied",
            "time_s": float(now - self.began),
            "delta_xy_world_m": [float(delta_lat[0]), float(delta_lat[1])],
            "center_offset_m": suggested_xy.tolist(),
            "hint_count": self.visual_hint_count,
        }
        self.events.append(event)
        return event

    def _start_hover_lift(
        self, now: float, xy: np.ndarray, **extra: Any
    ) -> None:
        """Lift straight off the tray before moving XY to the next point."""
        self.anchor = xy.copy()
        self.contact_hold_pending = True
        self._hover_contact_since = None
        self.stable = 0
        self.transition("hover_lift", now, **extra)

    def force_command(
        self,
        position: np.ndarray,
        *,
        near_tray_goal: bool = False,
        guard_period_s: float = 0.2,
    ) -> tuple[float, float, int]:
        """Return (signed_z_force_n, z_speed_m_s, xy_control_mode)."""
        c = self.c
        if self.phase == "approach":
            z_force = c.hover_probe_force_N if c.hover_search else (
                c.normal_force_N
            )
            return z_force, c.approach_speed_m_s, 3
        if self.phase == "hover_lift":
            lift_force = max(c.hover_probe_force_N, 2.5)
            return -lift_force, c.hover_lift_speed_m_s, 3
        if self.phase == "hover_move":
            depth = self.inward(position)
            z_err = self._hover_target_depth() - depth
            if z_err < -0.0003:
                speed = min(
                    c.hover_lift_speed_m_s, max(0.004, abs(z_err) * 10.0)
                )
                return -max(c.hover_probe_force_N, 2.0), speed, 3
            if z_err > 0.0010:
                speed = min(c.normal_speed_m_s, max(0.002, z_err * 5.0))
                return min(c.hover_probe_force_N, 1.5), speed, 3
            return -0.3, 0.0005, 3
        if self.phase == "hover_probe":
            return c.hover_probe_force_N, c.normal_speed_m_s, 3
        if self.phase in ("settle", "insert"):
            z_force = (
                c.insertion_force_N
                if self.phase == "insert" and not near_tray_goal
                else c.normal_force_N
            )
            if near_tray_goal:
                z_speed = min(
                    c.insert_speed_m_s,
                    min(c.target_z_tolerance_m, 0.001)
                    / (2 * guard_period_s),
                )
            else:
                z_speed = c.insert_speed_m_s
            return z_force, z_speed, c.insert_xy_control_mode
        return c.normal_force_N, c.normal_speed_m_s, 3
    def _start_settle(
        self, now: float, depth: float, trigger_normal_n: float = 0.0
    ) -> None:
        """Hold the current XY while checking for continued low-force sink."""
        self._settle_started = now
        self._settle_start_depth = depth
        self.progress_depth = depth
        self._settle_samples = []
        self._settle_trigger_normal = float(trigger_normal_n)
        self.events[-1]["samples"] = self._settle_samples
        self.stable = 0

    def _settle_deadline(self) -> float:
        """Trigger recovery only after uninterrupted stagnation in settle."""
        return self.progress_at + self.c.entry_timeout_s

    def _tray_rebound_clear(self, *, full: bool) -> bool:
        """Check clearance after unloading a dip that stayed above the mouth."""
        c = self.c
        if (
            self._settle_start_depth >= 0
            or len(self._settle_samples) < 3
            or any(
                self._settle_start_depth + sample["advance_m"] >= 0
                for sample in self._settle_samples
            )
        ):
            return False
        if not full and (
            len(self._settle_samples) < 4
            or max(
                self._settle_trigger_normal,
                self._settle_samples[0]["normal_N"],
            )
            <= c.normal_force_N + c.contact_N
        ):
            return False

        # A small axial force alone can also mean a sideways jam.
        recent = self._settle_samples[-3:]
        for sample in recent:
            if sample["advance_m"] >= 0 or not self.c.unloaded(
                sample["normal_N"], sample["lateral_N"], sample["moment_Nm"]
            ):
                return False
        for first, second in zip(recent, recent[1:]):
            gap = second["time_s"] - first["time_s"]
            if not 0 < gap <= _REBOUND_MAX_SAMPLE_GAP_S:
                return False

        # Require the last two poses to agree after at least half the dip
        # has sprung back. Check both the tracked and first-contact surfaces.
        dip = self._settle_start_depth - float(self.search_surface)
        for sample in recent[-2:]:
            advance = sample["advance_m"]
            measured = self._settle_start_depth + advance
            if (
                measured > -c.entry_drop_m
                or -advance < 0.5 * max(c.entry_drop_m, dip)
                or dip + advance > c.arrival_m
                or measured - float(self.surface) >= c.entry_drop_m
            ):
                return False
        return self._rebound_pose_stable()

    def _rebound_pose_stable(self) -> bool:
        """Require consistent depth and lateral position after unloading."""
        previous, current = self._settle_samples[-2:]
        return (
            abs(current["advance_m"] - previous["advance_m"])
            <= self.c.progress_m
            and math.dist(current["offset_xy_m"], previous["offset_xy_m"])
            <= self.c.progress_m
        )

    def _tray_dip_peak(self) -> float:
        """Measure the deepest point from the entry probe through settling."""
        entry = self.events[-2]
        return max(
            max(sample["depth_m"] for sample in entry["wrench_samples"]),
            self._settle_start_depth,
            self._settle_start_depth
            + max(sample["advance_m"] for sample in self._settle_samples),
        )

    def _tray_lift_clearance(self, depth: float, *, above_mouth: bool) -> bool:
        """Check the same depth references before and after stopping."""
        settings = self.c
        if self.surface is None:
            return False
        if not above_mouth:
            return (
                depth <= -settings.arrival_m
                and depth - self.surface < settings.entry_drop_m
            )
        return (
            settings.adaptive_surface_tracking
            and self.search_surface is not None
            and self.surface < self.search_surface
            and depth <= -max(settings.entry_drop_m, settings.arrival_m)
            and depth - self.search_surface <= 0.5 * settings.entry_drop_m
            and depth - self.surface < 2 * settings.entry_drop_m
        )

    def tray_rebound_needs_lift(self) -> bool:
        """Identify a stalled rim dip requiring a stopped clearance check."""
        settings = self.c
        recent = self._settle_samples[-3:]
        if (
            not self.output_tray
            or self.phase != "settle"
            or settings.search_mode != "heuristic"
            or self.theta <= 0
            or self.surface is None
            or self.search_surface is None
            or self.search_surface >= 0
            or self._settle_trigger_normal
            <= settings.normal_force_N + settings.contact_N
            or self.progress_depth > self._settle_start_depth
            or len(recent) < 3
            or len(self.events) < 2
            or self.events[-2]["phase"] != "entry"
        ):
            return False
        entry = self.events[-2].get("wrench_samples", [])
        if not entry or not self._can_recover_rebound(
            np.asarray(recent[-1]["offset_xy_m"])
        ):
            return False
        peak = self._tray_dip_peak()
        above_mouth = peak <= -settings.arrival_m
        if above_mouth:
            initial_sink = self.events[-2].get("sink_m", math.inf)
            if initial_sink + self.search_surface > -settings.arrival_m:
                return False
            recent = self._settle_samples[-4:]
            if len(recent) < 4:
                return False
            last_gap = recent[-1]["time_s"] - recent[-2]["time_s"]
            span = recent[-1]["time_s"] - recent[0]["time_s"]
            if (
                not 0 < last_gap <= settings.entry_stall_timeout_s
                or span > 3 * _REBOUND_MAX_SAMPLE_GAP_S
            ):
                return False
        elif not 0 <= peak <= settings.pause_drop_m:
            return False
        for earlier, later in zip(recent[:2], recent[1:3]):
            gap = later["time_s"] - earlier["time_s"]
            if not 0 < gap <= _REBOUND_MAX_SAMPLE_GAP_S:
                return False
        for sample in recent:
            depth = self._settle_start_depth + sample["advance_m"]
            if (
                not self._tray_lift_clearance(depth, above_mouth=above_mouth)
                or -sample["advance_m"] < 0.5 * settings.entry_drop_m
                or math.hypot(*sample["offset_xy_m"]) > settings.radius_m
                or not self.c.unloaded(
                    sample["normal_N"], sample["lateral_N"], sample["moment_Nm"]
                )
            ):
                return False
        return True

    def tray_lift_clear(self, position: np.ndarray, wrench: np.ndarray) -> bool:
        """Require fresh unloaded feedback above the mouth before lifting."""
        return (
            self._tray_lift_clearance(
                self.inward(position),
                above_mouth=self._tray_dip_peak() <= -self.c.arrival_m,
            )
            and np.linalg.norm(self.lateral(position - self.mouth))
            <= self.c.radius_m
            and self.c.unloaded(
                float(wrench[:3] @ self.axis),
                float(np.linalg.norm(self.lateral(wrench[:3]))),
                float(np.linalg.norm(wrench[3:])),
            )
        )

    def _can_recover_rebound(self, xy: np.ndarray) -> bool:
        """Allow repeated rebound recovery only at distinct spiral spots."""
        if (
            self._last_rebound_xy is None
            or self._last_rebound_theta is None
        ):
            return True
        c = self.c
        min_shift = max(c.arrival_m, 0.5 * c.pitch_m)
        return (
            self.theta > self._last_rebound_theta
            and float(np.linalg.norm(xy - self._last_rebound_xy)) >= min_shift
        )

    def _loaded_detector_rebound(self) -> bool:
        """Recognize a loaded detector rim dip that sprang back unloaded."""
        c = self.c
        loaded = c.normal_force_N + c.contact_N
        if (
            self.output_tray
            or self.surface is None
            or self.search_surface is None
            or len(self._settle_samples) < 3
            or max(
                self._settle_trigger_normal,
                self._settle_samples[0]["normal_N"],
            )
            <= loaded
        ):
            return False
        dip = self._settle_start_depth - float(self.search_surface)
        if dip < c.entry_drop_m:
            return False
        previous, current = self._settle_samples[-2:]
        gap = current["time_s"] - previous["time_s"]
        if not 0 < gap <= _REBOUND_MAX_SAMPLE_GAP_S:
            return False
        min_rebound = _DETECTOR_REBOUND_MIN_RATIO * max(c.entry_drop_m, dip)
        max_residual = _DETECTOR_REBOUND_MAX_RESIDUAL_RATIO * c.entry_drop_m
        max_moment = c.contact_N * _MAX_LEVER_M
        for sample in (previous, current):
            advance = sample["advance_m"]
            measured = self._settle_start_depth + advance
            if (
                abs(sample["normal_N"]) >= c.contact_N
                or sample["lateral_N"] >= c.contact_N
                or sample["moment_Nm"] >= max_moment
                or -advance < min_rebound
                or dip + advance > max_residual
                or measured - float(self.surface) >= c.entry_drop_m
            ):
                return False
        return self._rebound_pose_stable()

    def _detector_surface_rebound(self, xy: np.ndarray, now: float) -> bool:
        """Recognize a shallow detector dip that returned to sliding contact."""
        settings = self.c
        if (
            self.output_tray
            or not self.native_force
            or not self.confirm_entry
            or settings.search_mode != "heuristic"
            or not settings.adaptive_surface_tracking
            or self.theta <= 0
            or self.surface is None
            or self.search_surface is None
            or not self._can_recover_rebound(xy)
            or len(self._settle_samples) < 4
        ):
            return False
        dip = self._settle_start_depth - self.search_surface
        advance_peak = max(
            sample["advance_m"] for sample in self._settle_samples
        )
        peak_depth = self._settle_start_depth + max(0.0, advance_peak)
        if (
            dip < settings.entry_drop_m
            or advance_peak >= settings.pause_drop_m
            or peak_depth >= self.depth - settings.target_z_tolerance_m
            or peak_depth - self.surface >= 2 * settings.entry_drop_m
            or max(sample["normal_N"] for sample in self._settle_samples)
            <= settings.normal_force_N + settings.contact_N
        ):
            return False
        recent = self._settle_samples[-3:]
        residual = _DETECTOR_REBOUND_MAX_RESIDUAL_RATIO * settings.entry_drop_m
        for sample in recent:
            advance = sample["advance_m"]
            depth = self._settle_start_depth + advance
            normal = sample["normal_N"]
            if (
                -advance < _DETECTOR_REBOUND_MIN_RATIO * dip
                or abs(depth - self.surface) > residual
                or abs(depth - self.search_surface) > residual
                or not settings.contact_N <= normal <= settings.normal_force_N
                or sample["lateral_N"] >= settings.contact_N
                or sample["moment_Nm"] >= settings.contact_N * _MAX_LEVER_M
                or math.hypot(*sample["offset_xy_m"]) > settings.radius_m
            ):
                return False
        for first, second in zip(recent, recent[1:]):
            gap = second["time_s"] - first["time_s"]
            if (
                not 0 < gap <= _REBOUND_MAX_SAMPLE_GAP_S
                or abs(second["advance_m"] - first["advance_m"])
                > settings.progress_m
                or math.dist(first["offset_xy_m"], second["offset_xy_m"])
                > settings.progress_m
            ):
                return False
        return True

    def _recover_unloaded_rebound(
        self, depth: float, xy: np.ndarray, now: float
    ) -> bool:
        """Resume the same spiral after an unloaded false entry."""
        c = self.c
        if (
            not self._can_recover_rebound(xy)
            or c.search_mode != "heuristic"
            or len(self._settle_samples) < 2
            or np.linalg.norm(xy) > c.radius_m
            or self.progress_depth > self._settle_start_depth
        ):
            return False
        previous, current = self._settle_samples[-2:]
        if current["time_s"] <= previous["time_s"]:
            return False
        deadline = self._settle_deadline()
        if now >= deadline and (
            not self.output_tray
            or self._settle_started + previous["time_s"] >= deadline
        ):
            return False
        full_rebound = True
        for sample in (previous, current):
            measured = self._settle_start_depth + sample["advance_m"]
            if (
                measured > min(0.0, float(self.search_surface))
                or measured - float(self.surface) >= c.entry_drop_m
                or sample["advance_m"] > -c.entry_drop_m
                or abs(sample["normal_N"]) >= c.contact_N
                or sample["lateral_N"] >= c.contact_N
            ):
                full_rebound = False
                break
        previous_surface = self.search_surface
        rebound_kind = "full"
        if self.output_tray:
            if not self._tray_rebound_clear(full=full_rebound):
                return False
            if not full_rebound:
                rebound_kind = "shallow_tray"
                # Avoid immediately detecting the residual dip again. Keep the
                # nominal mouth, first contact and insertion goal unchanged.
                self.search_surface = max(float(previous_surface), depth)
        elif not full_rebound:
            if not self._loaded_detector_rebound():
                return False
            rebound_kind = "loaded_detector"
            self.search_surface = min(
                float(self.surface) + c.surface_uncertainty_m,
                max(float(previous_surface), depth),
            )

        self._resume_spiral(depth, xy, now, previous_surface, rebound_kind)
        return True

    def _resume_spiral(
        self,
        depth: float,
        xy: np.ndarray,
        now: float,
        previous_surface: float,
        rebound_kind: str,
    ) -> None:
        """Hold the measured position once, then continue the same spiral."""
        self._rebound_recovered = True
        self._rebound_count += 1
        self._last_rebound_xy = xy.copy()
        self._last_rebound_theta = float(self.theta)
        self._detector_rebound_pending = rebound_kind == "loaded_detector"
        self.contact_hold_pending = True
        self.anchor = xy.copy()
        self.stable = 0
        self._reset_edge()
        self._support_reference = None
        if self.c.hover_search:
            self._hover_contact_since = None
            self.transition(
                "hover_lift",
                now,
                recovered_unloaded_rebound=rebound_kind != "detector_surface",
                rebound_kind=rebound_kind,
                rebound_count=self._rebound_count,
                spiral_theta_rad=float(self.theta),
                spiral_radius_m=float(np.linalg.norm(self.offset)),
                previous_search_surface_m=previous_surface,
                depth_m=depth,
                surface_depth_m=self.search_surface,
                offset_xy_m=xy.tolist(),
            )
            return
        self.transition(
            "search",
            now,
            recovered_unloaded_rebound=rebound_kind != "detector_surface",
            rebound_kind=rebound_kind,
            rebound_count=self._rebound_count,
            spiral_theta_rad=float(self.theta),
            spiral_radius_m=float(np.linalg.norm(self.offset)),
            rebound_m=(
                -self._settle_samples[-1]["advance_m"]
                if self._settle_samples
                else 0.0
            ),
            previous_search_surface_m=previous_surface,
            depth_m=depth,
            surface_depth_m=self.search_surface,
            offset_xy_m=xy.tolist(),
        )

    def spiral_displacement(
        self, actual_position: np.ndarray, dt: float
    ) -> np.ndarray:
        """Advance the Archimedean spiral by the bounded lateral travel."""
        c = self.c
        target = self.target[:3, 3]
        pending = self.lateral(self.center + self.offset - target)
        lead = float(np.linalg.norm(self.lateral(target - actual_position)))
        pitch = c.pitch_m / (2 * math.pi)
        current_speed = float(
            np.linalg.norm(self.lateral(self.velocity))
        )
        lateral_speed = min(
            c.slide_speed_m_s,
            current_speed + c.acceleration_m_s2 * dt,
        )
        budget = min(lateral_speed * dt, max(0.0, c.max_lead_m - lead))
        if self.native_force and c.search_mode == "heuristic":
            # A slow feedback cycle must not consume several unsampled pitches.
            budget = min(budget, c.pitch_m)
        travel = budget - float(np.linalg.norm(pending))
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
        bounded = self._clamp_to_radius(
            self.lateral(self.center - self.mouth) + self.offset
        )
        return self.lateral(self.mouth + bounded - target)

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
        detector_rebound = self._detector_rebound_pending
        self._detector_rebound_pending = False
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
        nominal_limit = self.depth - c.target_z_tolerance_m - 1e-12
        reached = target_depth - depth <= c.target_z_tolerance_m + 1e-12
        # Keep descending slightly past the lower tray tolerance during low-load
        # insertion so unloading springback after stop does not dip below it.
        tray_stop_margin = (
            max(0.0, c.target_z_tolerance_m - _TRAY_STOP_OFFSET_M)
            if self.output_tray and self.phase in ("settle", "insert")
            else 0.0
        )
        if tray_stop_margin > 0.0 and depth >= nominal_limit:
            if depth - self.progress_depth >= c.progress_m:
                self.progress_depth = depth
                self.progress_at = now
        tray_buffer_pending = (
            tray_stop_margin > 0.0
            and depth >= nominal_limit
            and depth < nominal_limit + tray_stop_margin
            and abs(normal) <= c.insertion_force_N
            and now - self.progress_at
            < min(c.entry_stall_timeout_s, c.jam_timeout_s)
        )
        # Only the detector can need a low-force hold past the nominal goal.
        needs_hold = not reached and (
            self.phase == "insert"
            or (
                self.phase == "settle"
                and self._settle_start_depth < nominal_limit
            )
        )
        if (
            not self.done
            and depth >= nominal_limit
            and not tray_buffer_pending
            and (
                self.output_tray
                or self.phase not in ("settle", "insert")
                or needs_hold
            )
        ):
            previous_phase = self.phase
            # Stop even on first contact inside the band. Retain the contact
            # sample so the stopped readings can distinguish a loaded rim.
            if (
                self.output_tray
                and self.phase == "approach"
                and normal >= c.contact_N
            ):
                self.surface = depth
            self.anchor = xy
            self.transition(
                "insert" if reached else "settle",
                now,
                entry_basis=(
                    "measured nominal target depth"
                    if reached
                    else "nominal depth reached before contact-relative target"
                ),
                previous_phase=previous_phase,
                depth_m=depth,
                surface_depth_m=self.surface,
                inserted_depth_m=self.inserted_depth(position),
                effective_target_depth_m=target_depth,
                nominal_target_depth_m=self.depth,
                target_tolerance_m=c.target_z_tolerance_m,
                trigger_normal_N=normal,
            )
            self.progress_depth = depth
            if reached:
                self.done = True
            else:
                self._start_settle(now, depth)
        edge = False
        if c.search_mode == "heuristic" and self.phase in ("search", "entry"):
            edge = self._edge_candidate(
                now, xy, depth - float(self.search_surface), wrench, dt_obs
            )
            self.events[-1].setdefault("wrench_samples", []).append({
                "time_s": now - self.began,
                "offset_xy_m": xy.tolist(),
                "command_offset_xy_m": self.lateral(
                    self.target[:3, 3] - self.mouth
                ).tolist(),
                "depth_m": depth,
                "delta_wrench_world": wrench.tolist(),
                "effective_lever_m": self._lever_m,
                "edge_direction_world": self._edge_evidence.get(
                    "edge_direction_world"
                ),
                "edge_confirmed": edge,
            })

        near_rebound = (
            self.output_tray
            and self._last_rebound_xy is not None
            and depth < -c.entry_drop_m
            and math.dist(xy, self._last_rebound_xy) < c.arrival_m
        )
        if self.phase == "approach":
            entry_depth = min(c.surface_uncertainty_m, self.depth)
            if self.fixed_detector_target and not self.output_tray:
                # Past 3 * tolerance inside a fixed detector, neither the
                # contact-relative target nor fixed_detector_late_contact can
                # complete within [depth, depth + tolerance].
                entry_depth = min(entry_depth, 3 * c.target_z_tolerance_m)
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
                if c.hover_search:
                    if depth >= 0.0:
                        self.surface = 0.0
                        self.search_surface = 0.0
                        if depth >= nominal_limit:
                            self.direct_tray_entry = bool(self.output_tray)
                            self.transition(
                                "insert",
                                now,
                                entry_basis="hover_direct_slot_entry",
                                direct_tray_entry=self.direct_tray_entry,
                                depth_m=depth,
                                trigger_normal_N=normal,
                            )
                            self.progress_depth = depth
                        else:
                            next_phase = (
                                "settle" if self.confirm_entry else "insert"
                            )
                            self.transition(
                                next_phase,
                                now,
                                entry_basis="hover_direct_slot_contact",
                                depth_m=depth,
                                trigger_normal_N=normal,
                            )
                            if next_phase == "settle":
                                self._start_settle(now, depth, normal)
                            else:
                                self.progress_depth = depth
                    else:
                        self._hover_surface_samples.clear()
                        self._hover_surface_samples.append(depth)
                        self._hover_contact_since = now
                        self._hover_probe_deepest = depth
                        self.transition(
                            "hover_probe",
                            now,
                            probe_index=0,
                            surface_depth_m=depth,
                            trigger_normal_N=normal,
                            search_mode="hover",
                        )
                else:
                    self.transition(
                        "search",
                        now,
                        surface_depth_m=depth,
                        trigger_normal_N=normal,
                        search_mode=c.search_mode,
                    )
        elif self.phase == "hover_lift":
            self.anchor = xy
            hover_depth = self._hover_target_depth()
            unloaded = abs(normal) < 0.5 * c.contact_N
            lifted = depth <= hover_depth and unloaded
            timed_clear = (
                now - self.progress_at >= 0.8
                and depth
                <= float(self.search_surface) - 0.5 * c.hover_clearance_m
                and unloaded
            )
            if lifted or timed_clear:
                self._hover_target_xy = self._next_hover_target()
                self.contact_hold_pending = True
                self.transition(
                    "hover_move",
                    now,
                    target_xy_m=[
                        float(self._hover_target_xy @ self.e1),
                        float(self._hover_target_xy @ self.e2),
                    ],
                    hover_depth_m=depth,
                    search_cycle=self._search_cycle,
                    spiral_theta_rad=float(self.theta),
                )
        elif self.phase == "hover_move":
            if normal >= c.contact_N:
                self._start_hover_lift(
                    now, xy, unexpected_contact_N=normal, depth_m=depth
                )
            elif (
                float(np.linalg.norm(xy - self._hover_target_xy))
                <= c.arrival_m
                and depth
                <= float(self.search_surface) - 0.5 * c.hover_clearance_m
            ):
                self.anchor = self._hover_target_xy.copy()
                self.contact_hold_pending = True
                self._hover_contact_since = None
                self._hover_probe_deepest = depth
                self._hover_probe_count += 1
                self.transition(
                    "hover_probe",
                    now,
                    probe_index=self._hover_probe_count,
                    probe_xy_m=[
                        float(self.anchor @ self.e1),
                        float(self.anchor @ self.e2),
                    ],
                    start_depth_m=depth,
                )
        elif self.phase == "hover_probe":
            sink = depth - float(self.search_surface)
            if depth >= self._hover_probe_deepest + c.progress_m:
                self._hover_probe_deepest = depth
                self._hover_contact_since = None
            if depth >= nominal_limit or (
                (sink >= c.entry_drop_m or depth >= 0.0)
                and abs(normal) <= c.normal_force_N + c.contact_N
            ):
                self.anchor = xy
                self.contact_hold_pending = True
                if depth >= nominal_limit:
                    next_phase = "insert"
                else:
                    next_phase = "settle" if self.confirm_entry else "insert"
                self.transition(
                    next_phase,
                    now,
                    entry_basis="hover_probe_drop",
                    sink_m=sink,
                    trigger_normal_N=normal,
                    probe_index=self._hover_probe_count,
                )
                if next_phase == "settle":
                    self._start_settle(now, depth, normal)
                else:
                    self.progress_depth = depth
            elif normal >= c.contact_N:
                if self._hover_contact_since is None:
                    self._hover_contact_since = now
                if now - self._hover_contact_since >= c.hover_contact_hold_s:
                    if (
                        depth < 0.0
                        and abs(depth - float(self.surface)) <= 0.002
                    ):
                        self._hover_surface_samples.append(depth)
                        self.search_surface = float(
                            np.median(self._hover_surface_samples)
                        )
                    self._start_hover_lift(
                        now,
                        xy,
                        surface_contact_depth_m=depth,
                        trigger_normal_N=normal,
                        probe_index=self._hover_probe_count,
                    )
            else:
                self._hover_contact_since = None
                if now - self.progress_at >= c.hover_probe_timeout_s:
                    self._start_hover_lift(
                        now,
                        xy,
                        probe_timeout_s=now - self.progress_at,
                        probe_index=self._hover_probe_count,
                    )
        elif self.phase == "search":
            sink = depth - float(self.search_surface)
            loaded = normal > c.normal_force_N + c.contact_N
            force_drop = (
                c.normal_force_N - normal >= c.entry_force_drop_N
            )
            if (
                c.adaptive_surface_tracking
                and prev_depth is not None
                and dt_obs > 1e-4
                and normal >= c.contact_N
                and not loaded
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
            rebounding = (
                prev_depth is not None
                and depth < prev_depth - 0.5 * c.progress_m
                and normal >= c.contact_N
            )
            detector_residual = (
                detector_rebound
                and 0 < dt_obs <= _REBOUND_MAX_SAMPLE_GAP_S
                and self._last_rebound_xy is not None
                and math.dist(xy, self._last_rebound_xy) < c.arrival_m
                and depth < 0
                and sink < c.pause_drop_m
            )
            residual_dip = (
                (near_rebound or detector_residual)
                and self.theta == self._last_rebound_theta
                and sink < 0.5 * c.entry_drop_m
                and depth - float(self.surface) < c.entry_drop_m
                and self.c.unloaded(normal, lateral, moment)
            )
            load_hold = near_rebound and loaded and sink >= c.pause_drop_m
            shallow_dip = sink >= c.pause_drop_m or (
                sink >= min(c.pause_drop_m, 0.0001) and force_drop
            )
            if detector_residual and residual_dip and shallow_dip:
                self.events[-1]["skipped_residual_dip_m"] = sink
            pause = (
                shallow_dip
                and not loaded
                and not rebounding
                and not residual_dip
            )
            if (
                self._rejected_dip_xy is not None
                and float(np.linalg.norm(xy - self._rejected_dip_xy))
                >= c.pitch_m
            ):
                self._rejected_dip_xy = None
            if (
                self._stalled_settle_xy is not None
                and float(np.linalg.norm(xy - self._stalled_settle_xy))
                >= c.pitch_m
            ):
                self._stalled_settle_xy = None
                self._stalled_settle_depth = None
            near_rejected_dip = self._rejected_dip_xy is not None
            same_stalled_settle = (
                self._stalled_settle_xy is not None
                and self._stalled_settle_depth is not None
                and depth <= self._stalled_settle_depth + c.progress_m
            )
            load_hold = load_hold and not same_stalled_settle
            pause = pause and not near_rejected_dip
            if (
                (sink >= c.entry_drop_m and not same_stalled_settle)
                or load_hold
                or pause
            ):
                self.anchor = xy
                self.contact_hold_pending = True
                self._entry_progress_sink = sink
                self._entry_progress_at = float(now)
                if load_hold:
                    basis = "tray_rebound_load_hold"
                elif sink >= c.pause_drop_m:
                    basis = "measured_sink"
                else:
                    basis = "sink_and_force_drop"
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
                # Allow delayed depth feedback at the last point.
                if (
                    self.theta < maximum - 1e-6
                    or np.linalg.norm(xy - remaining) > max(c.arrival_m, 0.001)
                ):
                    self._at_search_end_since = None
                elif self._at_search_end_since is None:
                    self._at_search_end_since = now
                elif now - self._at_search_end_since >= c.entry_hold_s:
                    self.theta = 0.0
                    self._search_cycle += 1
                    self.offset = np.zeros(3)
                    self._at_search_end_since = None
                    self._moment_probe_used = False
                    self._probe_steps_used = 0
                    self._last_probe_xy = None
                    self._last_rebound_xy = None
                    self._last_rebound_theta = None
                    self._rejected_dip_xy = None
                    self._stalled_settle_xy = None
                    self._stalled_settle_depth = None
                    self._reset_edge()
                    self._support_reference = None
                    self.contact_hold_pending = True
                    self.anchor = xy.copy()
                    if (
                        self.surface is not None
                        and c.contact_N <= normal <= c.normal_force_N + c.contact_N
                        and depth < nominal_limit
                    ):
                        self.search_surface = float(
                            np.clip(
                                depth,
                                float(self.surface) - c.surface_uncertainty_m,
                                float(self.surface) + c.surface_uncertainty_m,
                            )
                        )
                    self.transition(
                        "search",
                        now,
                        search_cycle_restarted=True,
                        previous_radius_m=c.radius_m,
                        sink_m=sink,
                        normal_N=normal,
                        updated_surface_depth_m=self.search_surface,
                    )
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
                        if not loaded:
                            self.search_surface = min(
                                float(self.surface) + c.surface_uncertainty_m,
                                max(float(self.search_surface), depth),
                            )
                        self._rejected_dip_xy = xy.copy()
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
            loaded = normal > c.normal_force_N + c.contact_N
            if not loaded and sink > self._entry_progress_sink + c.progress_m:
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
                        self._start_settle(now, depth, normal)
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
                    fast_reject = (stalled or rebounded) and not (
                        near_rebound and loaded
                    )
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
                        if near_rebound and loaded:
                            self.contact_hold_pending = True
                        if not loaded:
                            self.search_surface = min(
                                float(self.surface) + c.surface_uncertainty_m,
                                max(float(self.search_surface), depth),
                            )
                        self._rejected_dip_xy = xy.copy()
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
                now < self._settle_deadline()
                and self._at_fixed_detector_target()
            ):
                self.fixed_detector_stop = True
                self.events[-1]["stop_basis"] = "fixed_detector_late_contact"
                self.events[-1]["contact_travel_m"] = self.contact_travel(
                    position
                )
                target_depth = self.depth
            if (
                # A nominal-depth mismatch cannot authorize a new search
                # or an increase in insertion force.
                self._settle_start_depth < nominal_limit
                and not self._recover_unloaded_rebound(depth, xy, now)
                and advance >= max(c.pause_drop_m, c.progress_m)
                # A loaded rim can deflect enough to look like entry.
                and abs(normal) <= c.normal_force_N + c.contact_N
                and now < self._settle_deadline()
            ):
                self.stable += 1
                if self.stable >= 2:
                    # Direct entries retain a tighter lateral release check.
                    self.direct_tray_entry = bool(
                        self.output_tray
                        and self.theta == 0.0
                        and self._search_cycle == 0
                        and not self._moment_probe_used
                        and not self._rebound_recovered
                        and self.contact_travel(position) >= 2 * c.entry_drop_m
                        and np.linalg.norm(xy) <= min(c.radius_m, 0.002)
                    )
                    self.transition(
                        "insert",
                        now,
                        entry_basis="continued low-force descent",
                        direct_tray_entry=self.direct_tray_entry,
                        effective_target_depth_m=target_depth,
                        advance_m=advance,
                        sink_m=depth - float(self.search_surface),
                        trigger_normal_N=normal,
                    )
                    self._rejected_dip_xy = None
                    self._stalled_settle_xy = None
                    self._stalled_settle_depth = None
                    self.progress_depth = depth
                    self.stable = 0
            else:
                self.stable = 0

        if self.phase in ("settle", "insert"):
            remaining = target_depth - depth
            if (
                remaining <= c.target_z_tolerance_m + 1e-12
                and not tray_buffer_pending
            ):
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
                if (
                    self.phase == "settle"
                    and now >= deadline
                    and (
                        depth < nominal_limit
                        or self.contact_travel(position) < 2 * c.entry_drop_m
                    )
                ):
                    if self.surface is None:
                        self.surface = depth
                    if self.search_surface is None:
                        self.search_surface = float(self.surface)
                    rebound_kind = (
                        "detector_surface"
                        if self._detector_surface_rebound(xy, now)
                        else "settle_stalled"
                    )
                    previous_surface = float(self.search_surface)
                    if depth < nominal_limit and not c.hover_search:
                        self.search_surface = min(
                            float(self.surface) + c.surface_uncertainty_m,
                            max(previous_surface, depth),
                        )
                    if rebound_kind == "settle_stalled":
                        peak_depth = max(
                            depth,
                            self._settle_start_depth,
                            max(
                                (
                                    self._settle_start_depth
                                    + sample["advance_m"]
                                    for sample in self._settle_samples
                                ),
                                default=depth,
                            ),
                        )
                        self._rejected_dip_xy = xy.copy()
                        self._stalled_settle_xy = xy.copy()
                        self._stalled_settle_depth = float(peak_depth)
                    self._resume_spiral(
                        depth, xy, now, previous_surface, rebound_kind
                    )
                elif now >= deadline:
                    raise InsertionStall(
                        {
                            "phase": self.phase,
                            "duration_s": now - self.began,
                            "stalled_s": now - self.progress_at,
                            "inserted_depth_m": self.inserted_depth(position),
                            "contact_travel_m": self.contact_travel(position),
                            "nominal_depth_m": depth,
                            "target_depth_m": self.depth,
                            "remaining_m": remaining,
                            "surface_depth_m": self.surface,
                            "search_surface_m": self.search_surface,
                            "spiral_theta_rad": float(self.theta),
                            "spiral_radius_m": float(
                                np.linalg.norm(self.offset)
                            ),
                            "search_radius_m": c.radius_m,
                            "rebound_count": self._rebound_count,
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
            elif self.phase == "hover_move":
                lateral = self._hover_target_xy - self.lateral(
                    self.target[:3, 3] - self.mouth
                )
            elif self.phase in (
                "entry",
                "insert",
                "hover_lift",
                "hover_probe",
            ):
                lateral = self.anchor - self.lateral(
                    self.target[:3, 3] - self.mouth
                )
        elif self.phase == "approach":
            normal_speed = c.approach_speed_m_s
        elif self.phase == "hover_lift":
            normal_speed = -c.hover_lift_speed_m_s
            lateral = self.anchor - self.lateral(
                self.target[:3, 3] - self.mouth
            )
        elif self.phase == "hover_move":
            z_err = self._hover_target_depth() - self.inward(position)
            normal_speed = float(
                np.clip(
                    z_err / dt,
                    -c.hover_lift_speed_m_s,
                    c.hover_lift_speed_m_s,
                )
            )
            lateral = self._hover_target_xy - self.lateral(
                self.target[:3, 3] - self.mouth
            )
        elif self.phase == "hover_probe":
            normal_speed = c.normal_speed_m_s
            lateral = self.anchor - self.lateral(
                self.target[:3, 3] - self.mouth
            )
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
        step_limit = c.slide_speed_m_s * dt
        if (
            self.native_force
            and c.search_mode == "heuristic"
            and self.phase == "search"
        ):
            # This also bounds the return to the spiral after a local probe.
            step_limit = min(step_limit, c.pitch_m)
        if length > step_limit:
            lateral *= step_limit / length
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
        elif self.phase == "hover_move":
            offset = self.lateral(desired[:3, 3] - self.mouth)
            desired[:3, 3] += self._clamp_to_radius(offset) - offset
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
