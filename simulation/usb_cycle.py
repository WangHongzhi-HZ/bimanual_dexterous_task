#!/home/ym-gpu-3/miniforge3/bin/python
"""Execute contact driven dual arm USB transfer and playback."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial import transform as spatial_transform

from assets import physical_model
from assets import viewer as assets_viewer
from common import paths
from perception import detector_indicator
from replay import fit_capture_replay
from replay import replay_capture

ROOT = paths.REPO_ROOT
OUT = physical_model.OUT
SIDES = ("left", "right")
ROLE = {"source_arm": "right", "destination_arm": "left"}
DOWN = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def save(path: Path, value: object) -> None:
    """Write a JSON result while preserving the existing output schema.

    Args:
        path: Input or output path for this operation.
        value: Value for this operation.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def pose(
    position: np.ndarray, rotation: np.ndarray | None = None
) -> np.ndarray:
    """Pose.

    Args:
        position: Position for this operation.
        rotation: Rotation matrix; None uses the identity orientation.

    Returns:
        Computed coordinates or samples in the established frame convention.
    """
    t = np.eye(4)
    t[:3, 3] = position
    if rotation is not None:
        t[:3, :3] = rotation
    return t


def rz(angle: float) -> np.ndarray:
    """Construct a rotation matrix about the vertical axis.

    Args:
        angle: Angle for this operation.

    Returns:
        Computed coordinates or samples in the established frame convention.
    """
    return spatial_transform.Rotation.from_euler("z", angle).as_matrix()


def slot_offset(slot: Sequence[int]) -> np.ndarray:
    """Return one tray slot position in the tray frame.

    Args:
        slot: Tray row and column indices.

    Returns:
        Slot position relative to the tray origin, in metres.
    """
    row, col = slot
    return np.array([-0.051 + 0.034 * col, 0.05 - 0.05 * row, 0.0213])


class TaskFailure(RuntimeError):
    """Reject a phase when a physical or evidence precondition fails."""

    pass


class UsbCycleEnv:
    """Execute contact dynamics and track physical task acceptance."""

    def __init__(
        self,
        seed: int = 0,
        split: str = "development",
        slot: Sequence[int] = (2, 2),
    ) -> None:
        """Initialize the configured task state.

        Args:
            seed: Seed for this operation.
            split: Split for this operation.
            slot: Tray row and column indices.
        """
        self.model_path = OUT / "model.xml"
        if not self.model_path.exists():
            physical_model.build()
        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.data = mujoco.MjData(self.model)
        self.ik = mujoco.MjData(self.model)
        self.aq, self.ad, self.aa, self.jq, self.ja = replay_capture.indices(
            self.model
        )
        self.seed, self.split, self.slot = int(seed), split, tuple(slot)
        self.sites = {s: self.id("site", s + "_cycle_grasp") for s in SIDES}
        self.usb = self.id("body", "usb_0")
        self.usb_q = self.model.jnt_qposadr[self.id("joint", "usb_0_free")]
        self.usb_v = self.model.jnt_dofadr[self.id("joint", "usb_0_free")]
        self.fingers = {
            s: {
                self.id("geom", s + "_finger_6_piece_proxy"),
                self.id("geom", s + "_finger_35_piece_proxy"),
            }
            for s in SIDES
        }
        self.indicator = detector_indicator.DetectorIndicator(self.model)
        self.events, self.samples, self.phase_metrics = [], [], []
        self.phase = "reset"
        self.owner = None
        self.inspection = False
        self.detector_dwell = 0.0
        self.destination_dwell = 0.0
        self.last_observation_time = 0.0
        self.last_logged = -1.0
        self.max_ncon = 0
        self.minimum_distance = 0.0
        self.max_forbidden_force = 0.0
        # MuJoCo centres and rotates mesh vertices at compilation. Preserve each
        # compiled geom transform and apply a world-space delta to it.
        self.visual_poses = {}
        for g in range(self.model.ngeom):
            name = (
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            )
            if name.startswith(("visual_source", "visual_output")):
                self.visual_poses[g] = pose(
                    self.model.geom_pos[g].copy(),
                    spatial_transform.Rotation.from_quat(
                        self.model.geom_quat[g][[1, 2, 3, 0]]
                    ).as_matrix(),
                )
        self.reset()

    def id(self, kind: str, name: str) -> int:
        """Resolve a named MuJoCo object and reject missing.

        identifiers.

        Args:
            kind: Kind for this operation.
            name: Name for this operation.

        Returns:
            Process exit status; zero indicates success.

        Raises:
            ValueError: Input values violate the required conventions.
        """
        index = mujoco.mj_name2id(
            self.model, getattr(mujoco.mjtObj, "mjOBJ_" + kind.upper()), name
        )
        if index < 0:
            raise ValueError(f"Missing {kind}: {name}")
        return index

    def reset(self) -> None:
        """Reset all physical state and task confirmation history.

        Raises:
            TaskFailure: The required task or environment condition is
                unavailable.
        """
        self.events, self.samples, self.phase_metrics = [], [], []
        self.phase, self.owner = "reset", None
        self.inspection = False
        self.detector_dwell = self.destination_dwell = (
            self.last_observation_time
        ) = 0.0
        self.last_logged = -1.0
        self.max_ncon = 0
        self.minimum_distance = self.max_forbidden_force = 0.0
        rng = np.random.default_rng(self.seed)
        r = json.loads(
            (
                ROOT / ("replay/dataset_layout/right_000689/layout_report.json")
            ).read_text()
        )
        self.trays = {}
        self.layout_changes = {}
        for fixture in ("source", "output"):
            t = np.array(r["tray_fits"][fixture]["T_world_tray"])
            # Development seed zero preserves the image-registered layout.
            delta = (
                np.zeros(3)
                if self.seed == 0
                else rng.uniform([-0.012, -0.012, -0.06], [0.012, 0.012, 0.06])
            )
            t[:3, 3] += [delta[0], delta[1], 0]
            t[:3, :3] = rz(delta[2]) @ t[:3, :3]
            self.trays[fixture] = t
            self.layout_changes[fixture] = delta.tolist()
            b = self.id("body", fixture)
            self.model.body_pos[b] = t[:3, 3]
            self.model.body_quat[b] = spatial_transform.Rotation.from_matrix(
                t[:3, :3]
            ).as_quat()[[3, 0, 1, 2]]
            # All visual tray parts move by the same rigid transform.
            for g in range(self.model.ngeom):
                name = (
                    mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g)
                    or ""
                )
                if name.startswith("visual_" + fixture):
                    anchor = next(
                        v
                        for v in self._visual_elements()
                        if v.get("name") == "visual_" + fixture + "_tray"
                    )
                    from replay import replay_dataset_layout

                    new = (
                        t
                        @ np.linalg.inv(
                            replay_dataset_layout.element_pose(anchor)
                        )
                        @ self.visual_poses[g]
                    )
                    self.model.geom_pos[g] = new[:3, 3]
                    self.model.geom_quat[g] = (
                        spatial_transform.Rotation.from_matrix(
                            new[:3, :3]
                        ).as_quat()[[3, 0, 1, 2]]
                    )
        # Occupancy comes from the registered real episode. Active ID remains 0.
        placements = [
            {"body": "usb_0", "fixture": "source", "slot": list(self.slot)}
        ]
        occupied = {("source", self.slot)}
        for item in r["usb_placements"][1:]:
            key = (item["fixture"], tuple(item["slot"]))
            if key in occupied or key == ("output", self.slot):
                continue
            placements.append(item)
            occupied.add(key)
        # Fill unused physical payloads into other free source slots.
        for row in range(3):
            for col in range(4):
                key = ("source", (row, col))
                if len(placements) < 12 and key not in occupied:
                    placements.append({"fixture": "source", "slot": [row, col]})
                    occupied.add(key)
        self.placements = []
        mujoco.mj_resetData(self.model, self.data)
        for i, item in enumerate(placements[:12]):
            t = self.slot_pose(item["fixture"], item["slot"])
            t[2, 3] += 0.0001  # Explicit 0.1 mm initial settling clearance.
            j = self.id("joint", f"usb_{i}_free")
            adr = self.model.jnt_qposadr[j]
            self.data.qpos[adr : adr + 3] = t[:3, 3]
            self.data.qpos[adr + 3 : adr + 7] = (
                spatial_transform.Rotation.from_matrix(t[:3, :3]).as_quat()[
                    [3, 0, 1, 2]
                ]
            )
            self.placements.append(
                {
                    "body": f"usb_{i}",
                    "fixture": item["fixture"],
                    "slot": list(item["slot"]),
                }
            )
        reference = np.load(ROOT / ("replay/20261118_143128/reference.npz"))
        fit_capture_replay.set_robot(
            self.model, self.data, reference["qpos"][0], [0.79, 0.79]
        )
        self.qcmd = self.data.qpos[self.aq].copy()
        self.jawcmd = np.array([0.79, 0.79])
        self.data.ctrl[self.aa] = self.qcmd
        self.data.ctrl[self.ja] = np.repeat(self.jawcmd, 2)
        mujoco.mj_forward(self.model, self.data)
        self.indicator.set(0)
        self.observe()
        if self.data.ncon > 2000:
            raise TaskFailure(("Reset rejected: excessive initial contacts"))

    @staticmethod
    def _visual_elements() -> list[ET.Element]:
        """Visual elements.

        Returns:
            Computed coordinates or samples in the established frame
            convention.
        """
        if not hasattr(UsbCycleEnv, "_visual_cache"):
            UsbCycleEnv._visual_cache = list(
                ET.parse(physical_model.FULL).getroot().iter("geom")
            )
        return UsbCycleEnv._visual_cache

    def slot_pose(self, fixture: np.ndarray, slot: Sequence[int]) -> np.ndarray:
        """Compute a tray slot pose from its row and column indices.

        Args:
            fixture: Fixture for this operation.
            slot: Tray row and column indices.

        Returns:
            Computed coordinates or samples in the established frame
            convention.
        """
        row, col = slot
        return self.trays[fixture] @ pose(slot_offset((row, col)))

    def body_pose(self) -> np.ndarray:
        """Read the active USB world transform.

        Returns:
            Computed coordinates or samples in the established frame
            convention.
        """
        return pose(
            self.data.xpos[self.usb].copy(),
            self.data.xmat[self.usb].reshape(3, 3).copy(),
        )

    def grip_pose(self, side: str) -> np.ndarray:
        """Read the selected arm physical grasp transform.

        Args:
            side: Model arm name, left or right.

        Returns:
            Computed coordinates or samples in the established frame
            convention.
        """
        i = self.sites[side]
        return pose(
            self.data.site_xpos[i].copy(),
            self.data.site_xmat[i].reshape(3, 3).copy(),
        )

    def contact_state(
        self,
    ) -> tuple[dict[str, list[float]], dict[str, float], float]:
        """Summarize contact forces involving the active USB.

        Returns:
            Computed result with the existing schema and coordinate
            conventions.
        """
        normal = {s: {g: 0.0 for g in gs} for s, gs in self.fingers.items()}
        support = {"detector": 0.0, "output": 0.0, "source": 0.0}
        forbidden = 0.0
        wrench = np.zeros(6)
        for c in range(self.data.ncon):
            con = self.data.contact[c]
            g1, g2 = int(con.geom1), int(con.geom2)
            b1, b2 = self.model.geom_bodyid[[g1, g2]]
            mujoco.mj_contactForce(self.model, self.data, c, wrench)
            f = max(0.0, float(wrench[0]))
            if self.usb in (b1, b2):
                partner = g2 if b1 == self.usb else g1
                for side, gs in self.fingers.items():
                    if partner in gs:
                        normal[side][partner] += f
                name = (
                    mujoco.mj_id2name(
                        self.model, mujoco.mjtObj.mjOBJ_GEOM, partner
                    )
                    or ""
                )
                if name == "detector_support":
                    support["detector"] += f
                for fixture in ("source", "output"):
                    if name == fixture + "_floor":
                        support[fixture] += f
            else:
                # Robot/fixture and inter-arm collisions; self link guards may
                # touch under conservative convex envelopes and are logged too.
                names = [
                    mujoco.mj_id2name(
                        self.model, mujoco.mjtObj.mjOBJ_BODY, int(b)
                    )
                    or ""
                    for b in (b1, b2)
                ]
                robot = [n.startswith(("left_", "right_")) for n in names]
                if any(robot):
                    forbidden = max(forbidden, f)
        return (
            {s: list(v.values()) for s, v in normal.items()},
            support,
            forbidden,
        )

    @staticmethod
    def seated(
        actual: np.ndarray,
        target: np.ndarray,
        linear_speed: float,
        angular_speed: float,
        support_force: float,
    ) -> bool:
        """Check slot alignment, support, motion, and release.

        tolerances.

        Args:
            actual: Actual for this operation.
            target: Target for this operation.
            linear_speed: Measured USB linear speed in meters per second.
            angular_speed: Measured USB angular speed in radians per second.
            support_force: Measured support normal force in newtons.

        Returns:
            Whether the acceptance condition is satisfied.
        """
        delta = target[:3, :3].T @ (actual[:3, 3] - target[:3, 3])
        angle = np.linalg.norm(
            spatial_transform.Rotation.from_matrix(
                target[:3, :3].T @ actual[:3, :3]
            ).as_rotvec()
        )
        return (
            np.max(np.abs(delta[:2])) < 0.0005
            and abs(delta[2]) < 0.0006
            and angle < np.deg2rad(3)
            and linear_speed < 0.004
            and angular_speed < 0.15
            and support_force > 0.015
        )

    def observe(self) -> tuple[dict[str, list[float]], dict[str, float]]:
        """Collect the current task evidence without advancing.

        simulation time.

        Returns:
            Computed result with the existing schema and coordinate
            conventions.
        """
        fingers, supports, forbidden = self.contact_state()
        actual = self.body_pose()
        velocity = self.data.qvel[self.usb_v : self.usb_v + 6]
        grip_free = all(max(f) < 0.01 for f in fingers.values())
        det_target = pose([0.015, -0.05, 0.0403313171])
        det_seated = self.seated(
            actual,
            det_target,
            np.linalg.norm(velocity[:3]),
            np.linalg.norm(velocity[3:]),
            supports["detector"],
        )
        dt = max(0.0, self.data.time - self.last_observation_time)
        self.last_observation_time = float(self.data.time)
        self.detector_dwell = (
            self.detector_dwell + dt if det_seated and grip_free else 0.0
        )
        if self.detector_dwell >= 0.8 and not self.inspection:
            self.inspection = True
            self.events.append(
                {
                    "time_s": self.data.time,
                    "event": "inspection_pass",
                    "usb": getattr(self, "active_usb_name", "usb_0"),
                    "source_slot": list(self.slot),
                    "released": True,
                    "support_force_N": supports["detector"],
                }
            )
        in_detector = (
            np.linalg.norm(actual[:2, 3] - det_target[:2, 3]) < 0.002
            and actual[2, 3] < 0.045
        )
        self.indicator.set(
            1 if self.inspection and in_detector else 2 if det_seated else 0
        )
        out_seated = self.seated(
            actual,
            self.slot_pose("output", self.slot),
            np.linalg.norm(velocity[:3]),
            np.linalg.norm(velocity[3:]),
            supports["output"],
        )
        self.destination_dwell = (
            self.destination_dwell + dt if out_seated and grip_free else 0.0
        )
        self.max_ncon = max(self.max_ncon, self.data.ncon)
        self.minimum_distance = min(
            self.minimum_distance,
            float(self.data.contact.dist[: self.data.ncon].min())
            if self.data.ncon
            else 0.0,
        )
        self.max_forbidden_force = max(self.max_forbidden_force, forbidden)
        if self.data.time - self.last_logged >= 0.019:
            self.samples.append(
                {
                    "time": float(self.data.time),
                    "qpos": self.data.qpos.copy(),
                    "qvel": self.data.qvel.copy(),
                    "phase": self.phase,
                    "active_usb_index": getattr(self, "active_usb_index", 0),
                    "usb": actual.copy(),
                    "fingers": np.array([fingers[s] for s in SIDES]),
                    "supports": np.array(
                        [supports[k] for k in ("source", "detector", "output")]
                    ),
                    "indicator": 1
                    if self.inspection and in_detector
                    else 2
                    if det_seated
                    else 0,
                    "contacts": int(self.data.ncon),
                    "forbidden_force": forbidden,
                    "arm_force": self.data.actuator_force[self.aa].copy(),
                    "jaw_force": self.data.actuator_force[self.ja].copy(),
                }
            )
            self.last_logged = self.data.time
        return fingers, supports

    def step(
        self,
        target_q: np.ndarray,
        jaw: float | None,
        velocity: np.ndarray | None = None,
    ) -> None:
        """Only actuator controls change the live state after reset.

        Args:
            target_q: Target q for this operation.
            jaw: Requested jaw drive angle; None retains the existing
                target.
            velocity: Velocity for this operation.

        Raises:
            TaskFailure: The required task or environment condition is
                unavailable.
        """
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
                raise TaskFailure("Unstable dynamics/numerical warning")
        mujoco.mj_forward(physics_model, physics_state)
        self.qcmd, self.jawcmd = target_q.copy(), jaw.copy()
        self.observe()
        if self.max_forbidden_force > 10.0:
            raise TaskFailure(
                (
                    "Robot contact with fixture, another arm or an "
                    "unintended payload exceeded 10 N"
                )
            )
        if physics_state.xpos[self.usb, 2] < -0.01:
            raise TaskFailure("USB dropped below tabletop")

    def solve(
        self, side: str, target: np.ndarray, initial: np.ndarray
    ) -> np.ndarray:
        """Solve arm IK for the requested grasp target.

        Args:
            side: Model arm name, left or right.
            target: Target for this operation.
            initial: Initial for this operation.

        Returns:
            Computed coordinates or samples in the established frame
            convention.

        Raises:
            TaskFailure: The required task or environment condition is
                unavailable.
        """
        physics_model, physics_state = self.model, self.ik
        physics_state.qpos[:] = self.data.qpos
        physics_state.qpos[self.aq] = initial
        si = SIDES.index(side)
        qp, dv = self.aq[7 * si : 7 * si + 7], self.ad[7 * si : 7 * si + 7]
        limits = physics_model.jnt_range[
            [self.id("joint", f"{side}_joint_{i + 1}") for i in range(7)]
        ]
        jp, jr = (
            np.zeros((3, physics_model.nv)),
            np.zeros((3, physics_model.nv)),
        )
        for _ in range(160):
            mujoco.mj_kinematics(physics_model, physics_state)
            mujoco.mj_comPos(physics_model, physics_state)
            site = self.sites[side]
            ep = target[:3, 3] - physics_state.site_xpos[site]
            er = spatial_transform.Rotation.from_matrix(
                target[:3, :3] @ physics_state.site_xmat[site].reshape(3, 3).T
            ).as_rotvec()
            if np.linalg.norm(ep) < 2e-6 and np.linalg.norm(er) < 2e-5:
                return physics_state.qpos[self.aq].copy()
            mujoco.mj_jacSite(physics_model, physics_state, jp, jr, site)
            jac = np.vstack([jp[:, dv], 0.15 * jr[:, dv]])
            delta = jac.T @ np.linalg.solve(
                jac @ jac.T + 1e-7 * np.eye(6), np.r_[ep, 0.15 * er]
            )
            delta *= min(1.0, 0.08 / max(np.max(np.abs(delta)), 1e-12))
            physics_state.qpos[qp] = np.clip(
                physics_state.qpos[qp] + delta,
                limits[:, 0] + 1e-5,
                limits[:, 1] - 1e-5,
            )
        raise TaskFailure(
            (
                ("IK unreachable ")
                + format(side, "")
                + (", error ")
                + format(np.linalg.norm(ep) * 1000, ".2f")
                + (" mm/")
                + format(np.degrees(np.linalg.norm(er)), ".2f")
                + (" deg")
            )
        )

    def move(
        self,
        name: str,
        side: str,
        target: np.ndarray,
        seconds: float,
        jaw: float | None = None,
    ) -> None:
        """Execute a timed arm motion using the existing controller.

        Args:
            name: Name for this operation.
            side: Model arm name, left or right.
            target: Target for this operation.
            seconds: Seconds for this operation.
            jaw: Requested jaw drive angle; None retains the existing
                target.

        Raises:
            TaskFailure: The required task or environment condition is
                unavailable.
        """
        self.phase = name
        start = self.grip_pose(side)
        qprev = self.qcmd.copy()
        jaw_start = self.jawcmd.copy()
        jaw_end = jaw_start.copy()
        if jaw is not None:
            jaw_end[SIDES.index(side)] = jaw
        interp = spatial_transform.Slerp(
            [0, 1],
            spatial_transform.Rotation.from_matrix(
                [start[:3, :3], target[:3, :3]]
            ),
        )
        for i in range(1, int(np.ceil(seconds / 0.02)) + 1):
            u = min(i * 0.02 / seconds, 1.0)
            a = u * u * u * (10 + u * (-15 + 6 * u))
            t = pose(
                (1 - a) * start[:3, 3] + a * target[:3, 3],
                interp(a).as_matrix(),
            )
            q = self.solve(side, t, qprev)
            vel = (q - qprev) / 0.02
            if np.max(np.abs(vel)) > 2.0:
                raise TaskFailure(
                    (
                        ("Excessive IK joint speed ")
                        + format(np.max(np.abs(vel)), ".3f")
                        + (" rad/s")
                    )
                )
            self.step(q, (1 - a) * jaw_start + a * jaw_end, vel)
            qprev = q
        print(
            (
                format(self.data.time, "6.2f")
                + ("s ")
                + format(name, "")
                + (": usb=")
                + format(self.data.xpos[self.usb].round(5), "")
                + (", fingers=")
                + format(self.observe()[0][side], "")
            ),
            flush=True,
        )
        self.events.append(
            {"time_s": self.data.time, "event": "phase_complete", "phase": name}
        )

    def hold(
        self,
        name: str,
        seconds: float,
        side: str | None = None,
        jaw: float | None = None,
    ) -> None:
        """Hold the selected arm and jaw state for a timed phase.

        Args:
            name: Name for this operation.
            seconds: Seconds for this operation.
            side: Model arm name, left or right.
            jaw: Requested jaw drive angle; None retains the existing
                target.
        """
        self.phase = name
        target = self.jawcmd.copy()
        if jaw is not None:
            target[SIDES.index(side)] = jaw
        for _ in range(int(np.ceil(seconds / 0.02))):
            self.step(self.qcmd, target)

    def require_grasp(self, side: str, base_height: float) -> None:
        """Reject a phase unless the selected gripper holds the USB.

        Args:
            side: Model arm name, left or right.
            base_height: Base height for this operation.

        Raises:
            TaskFailure: The required task or environment condition is
                unavailable.
        """
        forces, _ = self.observe()
        lift = self.data.xpos[self.usb, 2] - base_height
        if min(forces[side]) < 0.02 or lift < 0.035:
            raise TaskFailure(
                (
                    format(side, "")
                    + (" grasp failed: lift=")
                    + format(lift * 1000, ".2f")
                    + (" mm, finger normals=")
                    + format(forces[side], "")
                )
            )
        self.events.append(
            {
                "time_s": self.data.time,
                "event": "contact_grasp_lift",
                "usb_id": getattr(self, "active_usb_name", "usb_0"),
                "arm": side,
                "lift_m": float(lift),
                "finger_normals_N": forces[side],
            }
        )

    def run_cycle(self) -> None:
        """Execute the complete USB transfer and gated handoff.

        sequence.

        Raises:
            TaskFailure: The required task or environment condition is
                unavailable.
        """
        source, destination = ROLE["source_arm"], ROLE["destination_arm"]
        self.hold("settle", 0.6)
        # Keep the inactive arm away from the shared detector.
        self.move(
            "park_destination",
            destination,
            pose([0.23, -0.02, 0.24], DOWN),
            3.0,
        )
        initial = self.slot_pose("source", self.slot)
        source_rotation = initial[:3, :3] @ DOWN
        pickup = pose(initial[:3, 3] + [0, 0, 0.010], source_rotation)
        above = pickup.copy()
        above[2, 3] = 0.16
        self.move("source_approach", source, above, 3.0)
        self.move("source_descend", source, pickup, 3.0)
        self.hold("source_close", 1.0, source, 0.905639)
        self.move("source_lift", source, above, 3.0)
        self.hold("source_grasp_hold", 0.6)
        self.require_grasp(source, initial[2, 3])
        self.owner = source
        relative = np.linalg.inv(self.grip_pose(source)) @ self.body_pose()
        det = pose([0.015, -0.05, 0.0403313171])
        over = det.copy()
        over[2, 3] = 0.14
        self.move(
            "detector_approach", source, over @ np.linalg.inv(relative), 4.0
        )
        self.move("detector_insert", source, det @ np.linalg.inv(relative), 4.0)
        self.hold("detector_release", 1.0, source, 0.79)
        self.move(
            "source_withdraw", source, over @ np.linalg.inv(relative), 3.0
        )
        self.move(
            "source_clear_shared_space",
            source,
            pose([-0.23, -0.02, 0.24], DOWN),
            3.0,
        )
        self.owner = None
        self.hold("inspection_dwell", 1.2)
        if not self.inspection:
            raise TaskFailure(
                (
                    "Detector did not confirm released, supported and "
                    "stable insertion"
                )
            )
        if np.linalg.norm(self.grip_pose(source)[:3, 3] - det[:3, 3]) < 0.15:
            raise TaskFailure(
                "Source arm has not cleared detector handoff space"
            )
        self.events.append(
            {
                "time_s": self.data.time,
                "event": "handoff",
                "from": source,
                "to": destination,
                "source_slot": list(self.slot),
            }
        )
        measured = self.body_pose()
        pickup = pose(measured[:3, 3] + [0, 0, 0.010], rz(0) @ DOWN)
        above = pickup.copy()
        above[2, 3] = 0.16
        self.move("destination_approach", destination, above, 3.0)
        self.move("destination_descend", destination, pickup, 3.0)
        self.hold("destination_close", 1.0, destination, 0.905639)
        self.move("detector_extract", destination, above, 3.0)
        self.hold("destination_grasp_hold", 0.6)
        self.require_grasp(destination, measured[2, 3])
        self.owner = destination
        relative = np.linalg.inv(self.grip_pose(destination)) @ self.body_pose()
        final = self.slot_pose("output", self.slot)
        over = final.copy()
        over[2, 3] = 0.14
        self.move(
            "output_approach", destination, over @ np.linalg.inv(relative), 4.0
        )
        self.move(
            "output_insert", destination, final @ np.linalg.inv(relative), 4.0
        )
        self.hold("output_release", 1.0, destination, 0.79)
        self.move(
            "destination_withdraw",
            destination,
            over @ np.linalg.inv(relative),
            3.0,
        )
        self.move(
            "destination_clear",
            destination,
            pose([0.23, -0.02, 0.24], DOWN),
            3.0,
        )
        self.owner = None
        self.hold("output_stability", 2.0)
        if self.destination_dwell < 1.5:
            raise TaskFailure(
                ("Output USB is not released and stable in the matching slot")
            )

    def write_result(
        self, directory: Path, failure: str | None, wall: float
    ) -> dict[str, Any]:
        """Save the physical trace, report, and source provenance.

        Args:
            directory: Directory containing the scene, trace, and acceptance
                report.
            failure: Recorded task failure, or None for a successful run.
            wall: Wall for this operation.

        Returns:
            Physical acceptance report written alongside the trace.
        """
        directory.mkdir(parents=True, exist_ok=True)
        s = self.samples
        np.savez_compressed(
            directory / "trace.npz",
            time=np.array([v["time"] for v in s]),
            qpos_all=np.array([v["qpos"] for v in s]),
            qvel_all=np.array([v["qvel"] for v in s]),
            phase=np.array([v["phase"] for v in s]),
            active_usb_index=np.array(
                [v["active_usb_index"] for v in s], dtype=np.int32
            ),
            usb_pose=np.array([v["usb"] for v in s]),
            finger_normals_N=np.array([v["fingers"] for v in s]),
            supports_N=np.array([v["supports"] for v in s]),
            detector_indicator=np.array([v["indicator"] for v in s]),
            contacts=np.array([v["contacts"] for v in s]),
            forbidden_force_N=np.array([v["forbidden_force"] for v in s]),
            arm_force_Nm=np.array([v["arm_force"] for v in s]),
            jaw_force_Nm=np.array([v["jaw_force"] for v in s]),
        )
        # Save the actual reset geometry for reproducible GPU playback.
        mujoco.mj_saveLastXML(str(directory / "scene.xml"), self.model)
        source_grasp = any(
            e["event"] == "contact_grasp_lift"
            and e["arm"] == ROLE["source_arm"]
            for e in self.events
        )
        destination_grasp = any(
            e["event"] == "contact_grasp_lift"
            and e["arm"] == ROLE["destination_arm"]
            for e in self.events
        )
        report = {
            "schema": "usb_contact_cycle_v1",
            "seed": self.seed,
            "split": self.split,
            "success": failure is None
            and source_grasp
            and destination_grasp
            and self.inspection
            and self.destination_dwell >= 1.5,
            "failure": failure,
            "last_phase": self.phase,
            "simulation_seconds": float(self.data.time),
            "wall_seconds": wall,
            "role_mapping": ROLE,
            "source_slot_zero_based": list(self.slot),
            "target_slot_zero_based": list(self.slot),
            "usb_id": getattr(self, "active_usb_name", "usb_0"),
            "source_contact_lift": source_grasp,
            "detector_pass": self.inspection,
            "destination_contact_lift": destination_grasp,
            "released_output_dwell_s": self.destination_dwell,
            "final_usb_world_pose": self.body_pose().tolist(),
            "layout_delta_xy_yaw": self.layout_changes,
            "trays_world_pose": {k: v.tolist() for k, v in self.trays.items()},
            "initial_occupancy": self.placements,
            "model_sha256": hashlib.sha256(
                self.model_path.read_bytes()
            ).hexdigest(),
            "max_contacts": self.max_ncon,
            "minimum_contact_distance_m": self.minimum_distance,
            "max_robot_contact_force_N": self.max_forbidden_force,
            "numerical_warnings": self.data.warning.number.tolist(),
            "events": self.events,
            "payload_pose_writes_after_reset": 0,
            "payload_external_force": False,
            "payload_weld": False,
            "dynamics_calibrated": False,
            "observations": (
                "Simulator ground-truth object/fixture poses; real "
                "perception adapter still required."
            ),
            "real_hardware_trial": False,
            "controller_sha256": hashlib.sha256(
                Path(__file__).read_bytes()
            ).hexdigest(),
            "protocol_sha256": hashlib.sha256(
                (ROOT / "configs/usb_cycle_protocol.json").read_bytes()
            ).hexdigest(),
        }
        save(directory / "report.json", report)
        return report


def compute(
    seed: int, split: str, slot: Sequence[int], output: Path | None = None
) -> dict[str, Any]:
    """Execute the physical replay and save its trace and report.

    Args:
        seed: Seed for this operation.
        split: Split for this operation.
        slot: Tray row and column indices.
        output: Optional isolated output path; None uses the established
            default.

    Returns:
        Computed result with the existing schema and coordinate conventions.
    """
    env = UsbCycleEnv(seed, split, slot)
    begin = time.perf_counter()
    failure = None
    try:
        env.run_cycle()
    except TaskFailure as e:
        failure = str(e)
        print("FAILED:", failure, flush=True)
    result = env.write_result(
        output or OUT / f"{split}_{seed:04d}",
        failure,
        time.perf_counter() - begin,
    )
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "success",
                    "failure",
                    "simulation_seconds",
                    "wall_seconds",
                )
            }
        ),
        flush=True,
    )
    return result


def playback(
    directory: Path,
    renderer: str = "gpu",
    camera: str = "head",
    speed: float = 1.0,
    loop: bool = False,
    video: bool | None = None,
) -> None:
    """Display or render a recorded physical cycle.

    Args:
        directory: Directory containing the scene, trace, and acceptance
            report.
        renderer: Renderer for this operation.
        camera: Camera for this operation.
        speed: Playback speed multiplier.
        loop: Whether playback restarts after the final frame.
        video: Whether to export video alongside the physical trial.

    Raises:
        RuntimeError: The required task or environment condition is
            unavailable.
    """
    assets_viewer.configure_renderer(renderer)
    physics_model = mujoco.MjModel.from_xml_path(str(directory / "scene.xml"))
    physics_state = mujoco.MjData(physics_model)
    with np.load(directory / "trace.npz") as a:
        trace = {k: a[k] for k in a.files}
    lamp = detector_indicator.DetectorIndicator(physics_model)
    cam = {
        "head": "head_d435",
        "source-wrist": "right_d405",
        "destination-wrist": "left_d405",
    }

    def frame(i: int) -> None:
        """Frame.

        Args:
            i: I for this operation.
        """
        physics_state.qpos[:] = trace["qpos_all"][i]
        physics_state.qvel[:] = trace["qvel_all"][i]
        physics_state.time = trace["time"][i]
        lamp.set(int(trace["detector_indicator"][i]))
        mujoco.mj_forward(physics_model, physics_state)

    if video:
        import cv2

        camera_id = cam.get(camera, "head_d435")
        (
            physics_model.vis.global_.offwidth,
            physics_model.vis.global_.offheight,
        ) = 1280, 720
        opt = mujoco.MjvOption()
        opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        writer = cv2.VideoWriter(
            str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25, (1280, 720)
        )
        if not writer.isOpened():
            raise RuntimeError(f"Cannot open video {video}")
        with mujoco.Renderer(physics_model, 720, 1280) as r:
            for t in np.arange(0, trace["time"][-1], 1 / 25):
                i = min(
                    np.searchsorted(trace["time"], t), len(trace["time"]) - 1
                )
                frame(i)
                r.update_scene(
                    physics_state, camera=camera_id, scene_option=opt
                )
                image = r.render().copy()
                cv2.putText(
                    image,
                    f"{t:.2f}s {trace['phase'][i]}",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                )
                writer.write(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        writer.release()
        return
    from mujoco import viewer as mujoco_viewer

    paused, restart = False, False

    def key(k: int) -> None:
        """Key.

        Args:
            k: K for this operation.
        """
        nonlocal paused, restart
        if k == 32:
            paused = not paused
        if k in (ord("r"), ord("R")):
            restart = True

    with mujoco_viewer.launch_passive(
        physics_model, physics_state, key_callback=key
    ) as viewer:
        viewer.opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        if camera in cam:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            viewer.cam.fixedcamid = mujoco.mj_name2id(
                physics_model, mujoco.mjtObj.mjOBJ_CAMERA, cam[camera]
            )
        else:
            viewer.cam.lookat[:] = [0, 0, 0.15]
            viewer.cam.distance = 1.2
            viewer.cam.azimuth = 90
            viewer.cam.elevation = -35
        t, previous = 0.0, time.monotonic()
        while viewer.is_running():
            now = time.monotonic()
            if restart:
                t, restart = 0.0, False
            if not paused:
                t += (now - previous) * speed
            previous = now
            if t > trace["time"][-1]:
                if loop:
                    t = 0.0
                else:
                    t = float(trace["time"][-1])
                    paused = True
            i = min(np.searchsorted(trace["time"], t), len(trace["time"]) - 1)
            with viewer.lock():
                frame(i)
            viewer.sync()
            time.sleep(1 / 60)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the module command line interface.

    Args:
        argv: Command arguments; None reads the process command line.

    Returns:
        Process exit status; zero indicates success.
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "command", choices=("build", "run", "view", "video", "validate")
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--split", choices=("development", "heldout"), default="development"
    )
    p.add_argument(
        "--slot", type=int, nargs=2, default=(2, 2), metavar=("ROW", "COL")
    )
    p.add_argument("--directory", type=Path)
    p.add_argument(
        "--renderer", choices=("gpu", "auto", "software"), default="gpu"
    )
    p.add_argument(
        "--camera",
        choices=("head", "source-wrist", "destination-wrist", "free"),
        default="head",
    )
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--loop", action="store_true")
    p.add_argument(
        "--workers",
        type=int,
        default=2,
        help=("heldout validation CPU workers"),
    )
    a = p.parse_args()
    if not (0 <= a.slot[0] < 3 and 0 <= a.slot[1] < 4):
        p.error("slot must be zero-based row 0..2, column 0..3")
    if a.command == "build":
        print(physical_model.build())
    elif a.command == "run":
        r = compute(a.seed, a.split, a.slot, a.directory)
        raise SystemExit(0 if r["success"] else 1)
    elif a.command == "validate":
        import concurrent.futures

        config = json.loads(
            (ROOT / "configs/usb_cycle_protocol.json").read_text()
        )
        save(
            OUT / "heldout_protocol_frozen.json",
            {
                "config": config,
                "config_sha256": hashlib.sha256(
                    (ROOT / "configs/usb_cycle_protocol.json").read_bytes()
                ).hexdigest(),
                "controller_sha256": hashlib.sha256(
                    Path(__file__).read_bytes()
                ).hexdigest(),
                "model_sha256": hashlib.sha256(
                    (OUT / "model.xml").read_bytes()
                ).hexdigest(),
                "created_unix_seconds": time.time(),
            },
        )
        reports = []
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=a.workers
        ) as executor:
            pending = [
                executor.submit(compute, case["seed"], "heldout", case["slot"])
                for case in config["heldout_cases"]
            ]
            for job in concurrent.futures.as_completed(pending):
                reports.append(job.result())
        reports.sort(key=lambda r: r["seed"])
        save(
            OUT / "heldout_summary.json",
            {
                "protocol": config,
                "results": reports,
                "successes": sum(r["success"] for r in reports),
                "trials": len(reports),
                "real_hardware_trial": False,
            },
        )
        raise SystemExit(0 if all(r["success"] for r in reports) else 1)
    else:
        directory = a.directory or OUT / f"{a.split}_{a.seed:04d}"
        playback(
            directory,
            a.renderer,
            a.camera,
            a.speed,
            a.loop,
            directory / "head_physical_cycle.mp4"
            if a.command == "video"
            else None,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
