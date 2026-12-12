"""Observe support through integrated physical contact impulses."""

from __future__ import annotations

import collections
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.spatial import transform as spatial_transform

from simulation import usb_cycle


class SupportWindow:
    """Integrate contact support over a fixed observation window."""

    def __init__(self, window_s: float = 0.1) -> None:
        """Initialize the configured task state.

        Args:
            window_s: Duration of the support evidence window in seconds.
        """
        self.window_s = window_s
        self.history = collections.deque()
        self.last_time = None
        self.detector_dwell = 0.0
        self.output_dwell = 0.0
        self.inspection = False
        self.previous_detector = False
        self.previous_output = False

    def update(
        self,
        now: float,
        impulses: np.ndarray,
        actual: np.ndarray,
        output_target: np.ndarray,
        released: bool,
    ) -> dict[str, Any]:
        """Update evidence and apply the configured timing and safety.

        gates.

        Args:
            now: Current observation time in seconds.
            impulses: Impulses for this operation.
            actual: Actual for this operation.
            output_target: Output target for this operation.
            released: Released for this operation.

        Returns:
            Computed result with the existing schema and coordinate
            conventions.

        Raises:
            ValueError: Input values violate the required conventions.
        """
        now = float(now)
        if self.last_time is not None and now < self.last_time:
            raise ValueError("Monotonic support observations required")
        dt = 0.0 if self.last_time is None else now - self.last_time
        if dt > 0 or not self.history:
            self.history.append((now, np.array(impulses).copy(), actual.copy()))
        self.last_time = now
        cutoff = now - self.window_s
        while len(self.history) > 2 and self.history[1][0] <= cutoff + 1e-10:
            self.history.popleft()
        ready = self.history[0][0] <= cutoff + 1e-10
        force = np.zeros(3)
        linear = angular = float("inf")
        if ready and len(self.history) >= 2:
            a, b = self.history[0], self.history[1]
            fraction = np.clip((cutoff - a[0]) / max(b[0] - a[0], 1e-12), 0, 1)
            old_impulse = (1 - fraction) * a[1] + fraction * b[1]
            force = (impulses - old_impulse) / self.window_s
            # At 50 Hz the 100 ms boundary coincides with a recorded pose.
            old_pose = a[2] if fraction < 0.5 else b[2]
            linear = float(
                np.linalg.norm(actual[:3, 3] - old_pose[:3, 3]) / self.window_s
            )
            angular = float(
                spatial_transform.Rotation.from_matrix(
                    old_pose[:3, :3].T @ actual[:3, :3]
                ).magnitude()
                / self.window_s
            )
        detector = np.eye(4)
        detector[:3, 3] = [0.015, -0.05, 0.0403313171]
        det_seated = ready and usb_cycle.UsbCycleEnv.seated(
            actual, detector, linear, angular, force[1]
        )
        out_seated = ready and usb_cycle.UsbCycleEnv.seated(
            actual, output_target, linear, angular, force[2]
        )
        detector_qualified = bool(det_seated and released)
        output_qualified = bool(out_seated and released)
        self.detector_dwell = (
            (self.detector_dwell + dt if self.previous_detector else 0.0)
            if detector_qualified
            else 0.0
        )
        self.output_dwell = (
            (self.output_dwell + dt if self.previous_output else 0.0)
            if output_qualified
            else 0.0
        )
        self.previous_detector, self.previous_output = (
            detector_qualified,
            output_qualified,
        )
        if self.detector_dwell >= 0.8:
            self.inspection = True
        # A result stays recorded, while the visible lamp follows occupancy.
        lamp = 1 if self.inspection and det_seated else 2 if det_seated else 0
        return {
            "support_mean_N": force,
            "linear_speed_m_s": linear,
            "angular_speed_rad_s": angular,
            "full_window": ready,
            "detector_dwell_s": self.detector_dwell,
            "output_dwell_s": self.output_dwell,
            "inspection": self.inspection,
            "lamp": lamp,
        }


class IntegratedSupportEnv(usb_cycle.UsbCycleEnv):
    """Sample support impulses at every contact dynamics step."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        """Initialize the configured task state."""
        self.support_ready = False
        self.support_impulse = np.zeros(3)
        self.support_window = SupportWindow()
        self.support_records = []
        self.force_buffer = np.zeros(6)
        super().__init__(*args, **kwargs)
        self.floor_ids = {
            self.id("geom", name): i
            for i, name in enumerate(
                ("source_floor", "detector_support", "output_floor")
            )
        }
        active = getattr(self, "active_usb_name", "usb_0")
        self.payload_geom = self.id("geom", active + "_contact")
        self.support_ready = True
        self.observe()

    def accumulate_impulse(self) -> None:
        """Integrate support contact impulses over a simulation step."""
        contacts = self.data.contact
        n = self.data.ncon
        # Only the active payload's three possible support floors are relevant.
        g1, g2 = contacts.geom1[:n], contacts.geom2[:n]
        involved = np.flatnonzero(
            (g1 == self.payload_geom) | (g2 == self.payload_geom)
        )
        for c in involved:
            partner = int(g2[c] if g1[c] == self.payload_geom else g1[c])
            index = self.floor_ids.get(partner)
            if index is not None:
                mujoco.mj_contactForce(
                    self.model, self.data, int(c), self.force_buffer
                )
                self.support_impulse[index] += (
                    max(0.0, float(self.force_buffer[0]))
                    * self.model.opt.timestep
                )

    def step(
        self,
        target_q: np.ndarray,
        jaw: float | None,
        velocity: np.ndarray | None = None,
    ) -> None:
        """Advance contact dynamics with the requested arm and jaw.

        controls.

        Args:
            target_q: Target q for this operation.
            jaw: Requested jaw drive angle; None retains the existing
                target.
            velocity: Velocity for this operation.

        Raises:
            usb_cycle.TaskFailure: The required task or environment
                condition is unavailable.
        """
        # Identical position/velocity control and physical step to the baseline.
        physics_model, physics_state = self.model, self.data
        velocity = np.zeros(14) if velocity is None else velocity
        correction = (
            (
                -physics_model.actuator_biasprm[self.aa, 2]
                + physics_model.dof_damping[self.ad]
            )
            * velocity
            / physics_model.actuator_gainprm[self.aa, 0]
        )
        physics_state.ctrl[self.aa] = np.clip(
            target_q + correction, *physics_model.actuator_ctrlrange[self.aa].T
        )
        physics_state.ctrl[self.ja] = np.repeat(jaw, 2)
        for _ in range(round(0.02 / physics_model.opt.timestep)):
            before = physics_state.time
            mujoco.mj_step(physics_model, physics_state)
            if (
                physics_state.time <= before
                or not np.isfinite(physics_state.qpos).all()
                or physics_state.warning.number.any()
            ):
                raise usb_cycle.TaskFailure(
                    "Unstable dynamics/numerical warning"
                )
            self.accumulate_impulse()
        mujoco.mj_forward(physics_model, physics_state)
        self.qcmd, self.jawcmd = target_q.copy(), jaw.copy()
        self.observe()
        if self.max_forbidden_force > 10.0:
            raise usb_cycle.TaskFailure(
                "Unintended robot contact exceeded 10 N"
            )
        if physics_state.xpos[self.usb, 2] < -0.01:
            raise usb_cycle.TaskFailure("USB dropped below tabletop")

    def observe(self) -> tuple[dict[str, list[float]], dict[str, float]]:
        """Collect the current task evidence without advancing.

        simulation time.

        Returns:
            Computed result with the existing schema and coordinate
            conventions.
        """
        start = len(self.events)
        fingers, supports = super().observe()
        if not self.support_ready:
            return fingers, supports
        # Replace the point-sampled evaluation, keeping raw contact telemetry.
        self.events[start:] = [
            e for e in self.events[start:] if e["event"] != "inspection_pass"
        ]
        previous = self.support_window.inspection
        measurement = self.support_window.update(
            self.data.time,
            self.support_impulse,
            self.body_pose(),
            self.slot_pose("output", self.slot),
            all(max(f) < 0.01 for f in fingers.values()),
        )
        self.inspection = measurement["inspection"]
        self.detector_dwell = measurement["detector_dwell_s"]
        self.destination_dwell = measurement["output_dwell_s"]
        self.indicator.set(measurement["lamp"])
        if self.inspection and not previous:
            self.events.append(
                {
                    "time_s": float(self.data.time),
                    "event": "inspection_pass",
                    "usb": getattr(self, "active_usb_name", "usb_0"),
                    "source_slot": list(self.slot),
                    "released": True,
                    "support_force_N": float(measurement["support_mean_N"][1]),
                    "support_observation": (
                        "Every-physics-step impulse / 100 ms"
                    ),
                }
            )
        record = {
            "time": float(self.data.time),
            "active_usb_index": getattr(self, "active_usb_index", 0),
            "cumulative_support_impulse_Ns": self.support_impulse.copy(),
            **measurement,
        }
        if (
            not self.support_records
            or self.data.time - self.support_records[-1]["time"] >= 0.019
        ):
            self.support_records.append(record)
        self.samples[-1]["indicator"] = measurement["lamp"]
        return fingers, supports

    def save_support(self, directory: Path) -> None:
        """Save the sampled support evidence for independent auditing.

        Args:
            directory: Directory containing the scene, trace, and acceptance
                report.
        """
        s = self.support_records
        np.savez_compressed(
            directory / "support_impulses.npz",
            time=np.array([r["time"] for r in s]),
            active_usb_index=np.array(
                [r["active_usb_index"] for r in s], dtype=np.int32
            ),
            cumulative_impulse_Ns=np.array(
                [r["cumulative_support_impulse_Ns"] for r in s]
            ),
            support_mean_N=np.array([r["support_mean_N"] for r in s]),
            linear_speed_m_s=np.array([r["linear_speed_m_s"] for r in s]),
            angular_speed_rad_s=np.array([r["angular_speed_rad_s"] for r in s]),
            lamp=np.array([r["lamp"] for r in s]),
        )
