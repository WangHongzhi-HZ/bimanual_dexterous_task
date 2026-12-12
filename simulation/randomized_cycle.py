"""Conserve paired-slot USB inventory across randomized physical episodes."""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import mujoco
import numpy as np
from scipy.spatial import transform

from common import paths
from simulation import arm_motion
from simulation import contact_support
from simulation import shared_workspace
from simulation import skill_policy
from simulation import tray_layout
from simulation import usb_cycle
from simulation import visual_cycle

CONFIG = paths.CONFIGS_DIR / "gap_usb_cycle/randomization.json"
USB_COUNT = 12


@dataclasses.dataclass
class Episode:
    """Reproducible initial conditions with one USB per paired tray slot."""

    seed: int
    placements: list[dict[str, Any]]
    tray_delta: dict[str, list[float]]
    lighting: dict[str, Any]
    order: list[int]
    layout_constraints: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class _GraspPlan:
    """One jaw symmetry with checked pickup and placement descents."""

    cost: float
    rotation: np.ndarray
    symmetry_deg: float
    pickup_height: float
    placement_height: float
    pickup_above: np.ndarray
    placement_above: np.ndarray


def sample_episode(
    seed: int,
    config_path: Path = CONFIG,
    detector: str = "random",
    left_count: int | None = None,
    lighting: str = "random",
) -> Episode:
    """Sample inventory, camera-visible tray poses and illumination.

    Args:
        seed: Nonnegative seed shared by all recorded episode conditions.
        config_path: Randomization ranges and fixed USB count.
        detector: Initial detector mode: random, empty or occupied.
        left_count: Exact initial source count, or None to sample it.
        lighting: Random, standard, dim, bright, warm, cool or backlit.

    Returns:
        Initial conditions; each USB retains its row and column identity.

    Raises:
        ValueError: A count, mode or randomization range is invalid.
    """
    config = json.loads(config_path.read_text())
    if config.get("version") != 2:
        raise ValueError("Camera-constrained randomization requires version 2")
    if seed < 0 or config["total_usb"] != USB_COUNT:
        raise ValueError("This model requires a nonnegative seed and 12 USBs")
    if detector not in ("random", "empty", "occupied"):
        raise ValueError("Unknown initial detector mode")
    if lighting not in ("random", "standard", "dim", "bright", "warm", "cool",
                        "backlit"):
        raise ValueError("Unknown lighting mode")
    streams = np.random.SeedSequence(seed).spawn(3)
    inventory_rng, layout_rng, light_rng = [
        np.random.default_rng(stream) for stream in streams
    ]
    probability = float(config["detector_probability"])
    if not 0 <= probability <= 1:
        raise ValueError("Detector probability must be in [0, 1]")
    occupied = (inventory_rng.random() < probability
                if detector == "random" else detector == "occupied")
    if detector == "random" and left_count == USB_COUNT:
        occupied = False
    detector_id = int(inventory_rng.integers(USB_COUNT)) if occupied else -1
    available = [index for index in range(USB_COUNT) if index != detector_id]
    count = (int(inventory_rng.integers(len(available) + 1))
             if left_count is None else left_count)
    if not 0 <= count <= len(available):
        raise ValueError("Source and detector counts exceed the 12 USB total")
    source_ids = set(
        int(index)
        for index in inventory_rng.choice(available, count, replace=False))
    placements = [{
        "body": f"usb_{index}",
        "fixture": ("detector" if index == detector_id else
                    "source" if index in source_ids else "output"),
        "slot": [index // 4, index % 4],
    } for index in range(USB_COUNT)]
    yaw = float(config["tray_yaw_half_range_deg"])
    tray_delta, layout_constraints = tray_layout.sample(
        layout_rng, config["tray_placement"], yaw)
    ranges = config["lighting"]

    def draw(name: str) -> float:
        bounds = np.asarray(ranges[name], dtype=float)
        if (bounds.shape != (2,) or not np.isfinite(bounds).all() or
                bounds[0] < 0 or bounds[0] > bounds[1]):
            raise ValueError(f"Invalid lighting range: {name}")
        return float(light_rng.uniform(*bounds))

    illumination = {
        name: draw(name)
        for name in ("ambient_gain", "direct_gain", "specular_gain",
                     "exposure_gain", "gamma", "sensor_noise_sigma")
    }
    illumination["white_balance_gain"] = light_rng.uniform(
        *ranges["white_balance_gain"], size=3).tolist()
    illumination["light_position_delta"] = light_rng.uniform(
        -np.asarray(ranges["light_position_jitter_m"]),
        np.asarray(ranges["light_position_jitter_m"]),
    ).tolist()
    illumination["light_direction_delta"] = light_rng.uniform(
        -ranges["light_direction_jitter"],
        ranges["light_direction_jitter"],
        size=3,
    ).tolist()
    illumination["shadows"] = bool(light_rng.integers(2))
    illumination["mode"] = lighting
    if lighting == "standard":
        illumination.update(
            ambient_gain=1.0,
            direct_gain=1.0,
            specular_gain=1.0,
            exposure_gain=1.0,
            gamma=1.0,
            sensor_noise_sigma=0.0,
            white_balance_gain=[1.0, 1.0, 1.0],
            light_position_delta=[0.0, 0.0, 0.0],
            light_direction_delta=[0.0, 0.0, 0.0],
            shadows=True,
        )
    elif lighting == "dim":
        illumination.update(ambient_gain=0.5, direct_gain=0.45)
        illumination.update(exposure_gain=0.8, gamma=1.1)
    elif lighting == "bright":
        illumination.update(ambient_gain=1.5, direct_gain=1.6)
        illumination.update(exposure_gain=1.2, gamma=0.9)
    elif lighting == "warm":
        illumination["white_balance_gain"] = [1.12, 1.0, 0.84]
    elif lighting == "cool":
        illumination["white_balance_gain"] = [0.85, 1.0, 1.12]
    elif lighting == "backlit":
        illumination.update(ambient_gain=0.65, direct_gain=1.55)
        illumination["light_position_delta"] = [0.0, 0.6, 0.05]
        illumination["light_direction_delta"] = [0.0, -0.65, 0.0]
        illumination["shadows"] = True
    if illumination["exposure_gain"] <= 0 or illumination["gamma"] <= 0:
        raise ValueError("Exposure and gamma must be positive")
    return Episode(
        seed,
        placements,
        tray_delta,
        illumination,
        inventory_rng.permutation(USB_COUNT).tolist(),
        layout_constraints,
    )


class RandomizedCycleEnv(visual_cycle.VisualCycleEnv):
    """Transfer every pending USB without changing the physical object count.

    Attributes:
        episode: Sampled conditions for replay and auditing.
        inventory: Current logical location and fixed slot of each USB.
        inventory_history: Counts and identities at every committed transition.
        transfers: Completed, contact-verified transfers.
        final_check: Physical final-slot and support measurements.
    """

    def __init__(
        self,
        episode: Episode,
        directory: Path,
        record_video: bool = True,
        fault: str = "none",
        policy: skill_policy.SkillPolicy | None = None,
    ) -> None:
        """Initialize randomized geometry before creating the RGB renderer.

        Args:
            episode: Sampled initial conditions.
            directory: Task output directory.
            record_video: Whether to export the full RGB video.
            fault: Optional recorded-image fault injection.
            policy: Bounded skill parameters; None retains baseline behavior.
        """
        self.policy = policy or skill_policy.SkillPolicy()
        self.episode = episode
        self.inventory = copy.deepcopy(episode.placements)
        self.inventory_history: list[dict[str, Any]] = []
        self.transfers: list[dict[str, Any]] = []
        self.final_check: dict[str, Any] | None = None
        self._collect_output_support = False
        self._output_impulse = np.zeros(USB_COUNT)
        self._final_support: list[tuple[float, np.ndarray]] = []
        self.initial_detector_resume = False
        self.fault_occlusion_start_s = 0.0
        self.fault_frozen_start_s = 0.0
        self.render_shadows = bool(episode.lighting["shadows"])
        self._current_transfer: dict[str, Any] | None = None
        self.workspace: shared_workspace.SharedWorkspace | None = None
        self._workspace_owner: str | None = None
        self.workspace_events: list[dict[str, Any]] = []
        self._initialized = False
        super().__init__(
            seed=0,
            split="randomized",
            directory=directory,
            fault=fault,
            record_video=record_video,
        )
        self.seed = episode.seed
        self.workspace = shared_workspace.SharedWorkspace(self.model)
        self.usb_bodies = [
            self.id("body", f"usb_{i}") for i in range(USB_COUNT)
        ]
        self._body_to_usb = {
            body: index for index, body in enumerate(self.usb_bodies)
        }
        self.motion = arm_motion.ArmMotion(self)
        self._source_height = self.policy.approach_height_m
        self._destination_height = self.policy.approach_height_m
        self._detector_height = 0.14
        self._output_height = 0.14
        self._goal_postures: dict[str, np.ndarray] = {}
        self._controller_hashes = {
            str(Path(module.__file__).resolve().relative_to(paths.REPO_ROOT)):
                hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
            for module in (arm_motion, visual_cycle)
        }
        self._controller_hashes[str(
            Path(__file__).resolve().relative_to(paths.REPO_ROOT))] = (
                hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        self._record_inventory("initial")
        self.profile["episode_lighting"] = episode.lighting
        self.profile["initial_detector_resume_policy"] = (
            "Only the verified episode-initial occupant may resume from "
            "fresh stable green without an observed empty detector.")
        usb_cycle.save(
            self.directory / "episode.json",
            {
                "schema": "randomized_usb_episode_v1",
                **dataclasses.asdict(episode),
                "trays_world_pose": {
                    name: pose.tolist() for name, pose in self.trays.items()
                },
            },
        )

    def reset(self) -> None:
        """Place all 12 objects once, before any task physics is advanced.

        Raises:
            RuntimeError: A live randomized episode is reset in place.
        """
        if self._initialized:
            raise RuntimeError("Create a new episode instead of resetting live")
        super().reset()
        self.events, self.samples, self.phase_metrics = [], [], []
        for fixture, delta in self.episode.tray_delta.items():
            old = self.trays[fixture].copy()
            target = old.copy()
            target[:2, 3] += delta[:2]
            target[:3, :3] = usb_cycle.rz(delta[2]) @ old[:3, :3]
            change = target @ np.linalg.inv(old)
            body = self.id("body", fixture)
            self.model.body_pos[body] = target[:3, 3]
            self.model.body_quat[body] = transform.Rotation.from_matrix(
                target[:3, :3]).as_quat()[[3, 0, 1, 2]]
            for geom in self.visual_poses:
                name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM,
                                         geom)
                if name.startswith("visual_" + fixture):
                    current = usb_cycle.pose(
                        self.model.geom_pos[geom],
                        transform.Rotation.from_quat(
                            self.model.geom_quat[geom][[1, 2, 3,
                                                        0]]).as_matrix(),
                    )
                    moved = change @ current
                    self.model.geom_pos[geom] = moved[:3, 3]
                    self.model.geom_quat[geom] = (
                        transform.Rotation.from_matrix(
                            moved[:3, :3]).as_quat()[[3, 0, 1, 2]])
            self.trays[fixture] = target
            self.layout_changes[fixture] = delta
        self.placements = copy.deepcopy(self.inventory)
        for index, item in enumerate(self.inventory):
            target = (usb_cycle.pose([0.015, -0.05, 0.0403313171])
                      if item["fixture"] == "detector" else self.slot_pose(
                          item["fixture"], item["slot"]))
            target[2, 3] += 0.0001
            joint = self.id("joint", f"usb_{index}_free")
            address = self.model.jnt_qposadr[joint]
            self.data.qpos[address:address + 3] = target[:3, 3]
            self.data.qpos[address + 3:address +
                           7] = (transform.Rotation.from_matrix(
                               target[:3, :3]).as_quat()[[3, 0, 1, 2]])
        # Initial parked joint states are set only during reset. Every later
        # movement uses actuator controls and contact dynamics.
        for side, x in (
            (usb_cycle.ROLE["source_arm"], -0.23),
            (usb_cycle.ROLE["destination_arm"], 0.23),
        ):
            initial = self.data.qpos[self.aq].copy()
            solved = self.solve(
                side, usb_cycle.pose([x, -0.02, 0.24], usb_cycle.DOWN), initial)
            self.data.qpos[self.aq] = solved
        self.qcmd = self.data.qpos[self.aq].copy()
        self._park_commands = self.qcmd.copy()
        self.data.ctrl[self.aa] = self.qcmd
        self._apply_lighting()
        active = next(
            (i for i, item in enumerate(self.inventory)
             if item["fixture"] == "detector"),
            next(
                (i for i in self.episode.order
                 if self.inventory[i]["fixture"] == "source"),
                0,
            ),
        )
        self._set_active(active)
        mujoco.mj_forward(self.model, self.data)
        self.last_logged = -1.0
        self.observe()
        self._initialized = True

    def _apply_lighting(self) -> None:
        """Modify physical lights independently from camera response."""
        lighting = self.episode.lighting
        tint = np.asarray(lighting["white_balance_gain"])
        for index in range(self.model.nlight):
            self.model.light_ambient[index] *= lighting["ambient_gain"] * tint
            self.model.light_diffuse[index] *= lighting["direct_gain"] * tint
            self.model.light_specular[index] *= lighting["specular_gain"]
            self.model.light_pos[index] += lighting["light_position_delta"]
            direction = (self.model.light_dir[index] +
                         lighting["light_direction_delta"])
            self.model.light_dir[index] = direction / np.linalg.norm(direction)
            self.model.light_castshadow[index] = lighting["shadows"]

    def process_rgb(self, image: np.ndarray) -> np.ndarray:
        """Apply reproducible exposure, gamma, white balance and sensor noise.

        Args:
            image: Rendered BGR pixels under the sampled physical lights.

        Returns:
            Simulated camera RGB response, still in BGR channel order.
        """
        lighting = self.episode.lighting
        values = image.astype(np.float32) / 255.0
        values *= lighting["exposure_gain"]
        values *= np.asarray(lighting["white_balance_gain"][::-1],
                             dtype=np.float32)
        values = np.power(np.clip(values, 0, 1), lighting["gamma"]) * 255
        sigma = lighting["sensor_noise_sigma"]
        if sigma:
            rng = np.random.default_rng(
                np.random.SeedSequence(
                    [self.episode.seed,
                     getattr(self, "capture_id", 0), 917]))
            values += rng.normal(0, sigma, values.shape).astype(np.float32)
        return np.clip(values, 0, 255).astype(np.uint8)

    def _set_active(self, index: int) -> None:
        """Change the observed object without changing its physical state."""
        self.active_usb_index = index
        self.active_usb_name = f"usb_{index}"
        self.usb = self.id("body", self.active_usb_name)
        joint = self.id("joint", self.active_usb_name + "_free")
        self.usb_q = self.model.jnt_qposadr[joint]
        self.usb_v = self.model.jnt_dofadr[joint]
        self.slot = tuple(self.inventory[index]["slot"])
        self.initial_detector_resume = (
            not self.transfers and
            self.inventory[index]["fixture"] == "detector" and
            self.episode.placements[index]["fixture"] == "detector")
        if hasattr(self, "payload_geom"):
            self.payload_geom = self.id("geom",
                                        self.active_usb_name + "_contact")

    def move(
        self,
        name: str,
        side: str,
        target: np.ndarray,
        seconds: float,
        jaw: float | None = None,
    ) -> None:
        """Execute a complete checked path using physical actuator controls.

        Args:
            name: Physical motion phase.
            side: Model arm name.
            target: Cartesian destination for this phase.
            seconds: Requested motion duration.
            jaw: Optional gripper drive target.

        Raises:
            usb_cycle.TaskFailure: Planning, collision or physical checks fail.
        """
        target = target.copy()
        if name in ("source_approach", "source_lift"):
            target[2, 3] = self._source_height
        elif name in ("destination_approach", "detector_extract"):
            target[2, 3] = self._destination_height
        elif name in ("detector_approach", "source_withdraw"):
            target[2, 3] += self._detector_height - 0.14
        elif name in ("output_approach", "destination_withdraw"):
            target[2, 3] += self._output_height - 0.14
        insertion = name in ("source_descend", "destination_descend",
                             "detector_insert", "output_insert")
        seconds *= (self.policy.insertion_time_scale
                    if insertion else self.policy.motion_time_scale)
        goal = None
        if name in ("destination_clear", "source_clear_shared_space"):
            goal = self.qcmd.copy()
            index = usb_cycle.SIDES.index(side)
            selected = slice(7 * index, 7 * index + 7)
            goal[selected] = self._park_commands[selected]
        elif name in self._goal_postures:
            goal = self.qcmd.copy()
            index = usb_cycle.SIDES.index(side)
            selected = slice(7 * index, 7 * index + 7)
            goal[selected] = self._goal_postures.pop(name)[selected]
        motion = self.motion.plan(side, name, target, seconds, goal)
        self.phase = name
        jaw_target = self.jawcmd.copy()
        if jaw is not None:
            jaw_target[usb_cycle.SIDES.index(side)] = jaw
        previous = self.qcmd.copy()
        for command in motion.commands:
            velocity = (command - previous) / 0.02
            self.step(command, jaw_target, velocity)
            previous = command
        self.events.append({
            "time_s": float(self.data.time),
            "event": "phase_complete",
            "phase": name,
            **self.motion.evidence(motion),
        })
        print(
            f"{self.data.time:6.2f}s {name}: {motion.method}, "
            f"{motion.collision_checks} checked configurations",
            flush=True,
        )

    def grasp_rotation(self, fixture: str, measured: np.ndarray) -> np.ndarray:
        """Choose jaw symmetry and reachable approach heights before grasping.

        Args:
            fixture: Source tray or detector.
            measured: Observed USB world transform.

        Returns:
            Downward grasp rotation selected from two parallel-jaw symmetries.

        Raises:
            usb_cycle.TaskFailure: No complete endpoint chain is reachable.
        """
        side = usb_cycle.ROLE[
            "source_arm" if fixture == "source" else "destination_arm"]
        candidates = []
        failures = []
        for flip in (0.0, np.pi):
            rotation = (usb_cycle.rz(flip) @
                        (measured[:3, :3] if fixture == "source" else np.eye(3))
                        @ usb_cycle.DOWN)
            pickup = usb_cycle.pose(measured[:3, 3] + [0, 0, 0.010], rotation)
            relative = np.linalg.inv(pickup) @ measured
            final = (usb_cycle.pose([0.015, -0.05, 0.0403313171])
                     if fixture == "source" else
                     self.slot_pose("output", self.slot))
            try:
                pick_joints = self.motion.solve(side, pickup, self.qcmd,
                                                restarts=4)
                for height in (self.policy.approach_height_m, 0.14, 0.12,
                               0.10, 0.08):
                    above = pickup.copy()
                    above[2, 3] = height
                    try:
                        phase = ("source_descend" if fixture == "source" else
                                 "destination_descend")
                        above_joints, pick_joints = self.motion.preview_contact(
                            side, phase, above, pickup, pick_joints)
                        break
                    except usb_cycle.TaskFailure:
                        continue
                else:
                    raise usb_cycle.TaskFailure(
                        "No collision-free reachable grasp clearance")
                for placement_height in (0.14, 0.12, 0.10, 0.08):
                    over = final.copy()
                    over[2, 3] = placement_height
                    phase = ("detector_insert" if fixture == "source" else
                             "output_insert")
                    try:
                        over_joints, _ = self.motion.preview_contact(
                            side, phase, over @ np.linalg.inv(relative),
                            final @ np.linalg.inv(relative), above_joints,
                            relative)
                        break
                    except usb_cycle.TaskFailure:
                        continue
                else:
                    raise usb_cycle.TaskFailure(
                        "No checked placement approach for this jaw symmetry")
                travel = (
                    np.linalg.norm(above_joints - self.qcmd) +
                    np.linalg.norm(pick_joints - above_joints) +
                    np.linalg.norm(over_joints - above_joints))
                candidates.append(_GraspPlan(
                    float(travel), rotation, float(np.rad2deg(flip)), height,
                    placement_height, above_joints, over_joints))
            except usb_cycle.TaskFailure as error:
                failures.append(str(error))
        if not candidates:
            raise usb_cycle.TaskFailure(
                f"Wide-layout grasp unavailable for {fixture} "
                f"{self.active_usb_name}: {failures}")
        chosen = min(candidates, key=lambda candidate: candidate.cost)
        if fixture == "source":
            self._source_height = chosen.pickup_height
            self._detector_height = chosen.placement_height
            self._goal_postures["source_approach"] = chosen.pickup_above
            self._goal_postures["detector_approach"] = chosen.placement_above
        else:
            self._destination_height = chosen.pickup_height
            self._output_height = chosen.placement_height
            self._goal_postures["destination_approach"] = chosen.pickup_above
            self._goal_postures["output_approach"] = chosen.placement_above
        self.events.append({
            "event": "grasp_plan_selected",
            "time_s": float(self.data.time),
            "usb_id": self.active_usb_name,
            "fixture": fixture,
            "jaw_symmetry_deg": chosen.symmetry_deg,
            "grasp_approach_height_m": chosen.pickup_height,
            "placement_clearance_height_m": chosen.placement_height,
            "candidate_count": len(candidates),
            "complete_contact_descents_checked": True,
        })
        return chosen.rotation

    def prepare_transfer(self) -> None:
        """Reject unreachable pending slots before starting physical transfer.

        Raises:
            usb_cycle.TaskFailure: A required grasp or minimum clearance pose
                cannot be reached in either jaw symmetry.
        """
        checked = 0
        for item in self.inventory:
            if item["fixture"] == "output":
                continue
            fixtures = (("source", "output") if item["fixture"] == "source"
                        else ("output",))
            for fixture in fixtures:
                side = usb_cycle.ROLE[
                    "source_arm" if fixture == "source" else "destination_arm"]
                target = self.slot_pose(fixture, item["slot"])
                self.motion.begin(side, "reachability_preflight")
                for flip in (0.0, np.pi):
                    pickup = usb_cycle.pose(
                        target[:3, 3] + [0, 0, 0.010],
                        usb_cycle.rz(flip) @ target[:3, :3] @ usb_cycle.DOWN)
                    above = pickup.copy()
                    above[2, 3] = 0.08 if fixture == "source" else 0.09
                    try:
                        joints = self.motion.solve(
                            side, pickup, self.qcmd, restarts=4)
                        self.motion.solve(side, above, joints, restarts=2)
                        break
                    except usb_cycle.TaskFailure:
                        continue
                else:
                    raise usb_cycle.TaskFailure(
                        f"No downward grasp/clearance solution: {item['body']} "
                        f"{fixture} slot {item['slot']}; world position "
                        f"{target[:3, 3].round(5).tolist()}")
                checked += 1
        self.events.append({
            "event": "layout_reachability_preflight",
            "time_s": float(self.data.time),
            "checked_slot_approaches": checked,
            "scope": "pose reachability; paths checked before each motion",
        })
        super().prepare_transfer()

    def hold(
        self,
        name: str,
        seconds: float,
        side: str | None = None,
        jaw: float | None = None,
    ) -> None:
        """Apply the explored jaw setting only to grasp-closing phases.

        Args:
            name: Physical hold phase.
            seconds: Original duration; stability windows remain unchanged.
            side: Optional model arm whose gripper is commanded.
            jaw: Original jaw target for non-grasp phases.
        """
        if name in ("source_close", "destination_close"):
            jaw = self.policy.gripper_close_rad
        super().hold(name, seconds, side, jaw)

    def _record_inventory(self, event: str) -> None:
        """Require one object per origin slot and at most one detector USB."""
        if (len(self.inventory) != USB_COUNT or
                len({item["body"] for item in self.inventory}) != USB_COUNT or
                len({tuple(item["slot"]) for item in self.inventory
                    }) != USB_COUNT):
            raise usb_cycle.TaskFailure(
                "USB count or paired-slot identity lost")
        counts = {
            fixture: sum(item["fixture"] == fixture for item in self.inventory)
            for fixture in ("source", "output", "detector", "source_arm",
                            "destination_arm")
        }
        if sum(counts.values()) != USB_COUNT or counts["detector"] > 1:
            raise usb_cycle.TaskFailure("Inventory conservation violated")
        self.inventory_history.append({
            "time_s": float(self.data.time),
            "event": event,
            "counts": counts,
            "total": USB_COUNT,
            "placements": copy.deepcopy(self.inventory),
        })

    def _check_workspace(self) -> None:
        """Stop an active transfer if the opposite arm enters the workspace."""
        if self.workspace is None or self._workspace_owner is None:
            return
        opposite = next(
            side for side in usb_cycle.SIDES if side != self._workspace_owner)
        measurement = self.workspace.measure(self.data, opposite)
        if not measurement["clear"]:
            self.workspace_events.append({
                **measurement,
                "event": "shared_workspace_violation",
                "owner": self._workspace_owner,
                "usb_id": self.active_usb_name,
            })
            raise usb_cycle.TaskFailure(
                f"Shared workspace occupied by {opposite}: "
                f"{measurement['nearest_geom']}, "
                f"clearance {measurement['clearance_m']:.4f} m")

    def step(
        self,
        target_q: np.ndarray,
        jaw: np.ndarray,
        velocity: np.ndarray | None = None,
    ) -> None:
        """Check the opposite arm before and after each actuator control step.

        Args:
            target_q: Both arms' joint position targets.
            jaw: Both grippers' drive targets.
            velocity: Optional joint velocity feedforward.

        Raises:
            usb_cycle.TaskFailure: An arm intrudes or physical control fails.
        """
        self._check_workspace()
        super().step(target_q, jaw, velocity)
        self._check_workspace()

    def _claim_workspace(self, side: str) -> None:
        """Require fresh, stable physical clearance before starting an arm."""
        if self.workspace is None or self._workspace_owner is not None:
            raise usb_cycle.TaskFailure("Shared workspace is already reserved")
        opposite = next(arm for arm in usb_cycle.SIDES if arm != side)
        started = float(self.data.time)
        clear_since = None
        self.phase = side + "_wait_shared_workspace"
        while True:
            measurement = self.workspace.measure(self.data, opposite)
            if measurement["clear"]:
                if clear_since is None:
                    clear_since = float(self.data.time)
                if self.data.time - clear_since >= (
                        shared_workspace.CLEAR_STABLE_S - 1e-8):
                    self._workspace_owner = side
                    self.workspace_events.append({
                        "event": "shared_workspace_acquired",
                        "owner": side,
                        "usb_id": self.active_usb_name,
                        "cycle_id": self.cycle_id,
                        "time_s": float(self.data.time),
                        "opposite_arm": measurement,
                        "clear_since_s": clear_since,
                    })
                    return
            else:
                clear_since = None
            if self.data.time - started >= shared_workspace.WAIT_TIMEOUT_S:
                raise usb_cycle.TaskFailure(
                    f"Shared workspace wait timed out: {opposite} remains "
                    f"inside at {measurement['nearest_geom']}")
            self.step(self.qcmd, self.jawcmd)

    def _release_workspace(self, side: str) -> None:
        """Release the reservation only after its arm physically exits."""
        if self.workspace is None or self._workspace_owner != side:
            raise usb_cycle.TaskFailure("Shared workspace owner mismatch")
        measurement = self.workspace.measure(self.data, side)
        if not measurement["clear"]:
            raise usb_cycle.TaskFailure(
                f"{side} has not left the shared workspace")
        self.workspace_events.append({
            **measurement,
            "event": "shared_workspace_released",
            "owner": side,
            "usb_id": self.active_usb_name,
            "cycle_id": self.cycle_id,
        })
        self._workspace_owner = None

    def select_pending(self) -> str:
        """Prioritize an occupied detector, then remaining source slots.

        Returns:
            left_to_detector, detector_to_right or complete.
        """
        detector = next(
            (i for i, item in enumerate(self.inventory)
             if item["fixture"] == "detector"),
            None,
        )
        source = next(
            (i for i in self.episode.order
             if self.inventory[i]["fixture"] == "source"),
            None,
        )
        if detector is None and source is None:
            self._verify_episode()
            return "complete"
        index = detector if detector is not None else source
        self._set_active(index)
        self.support_window = contact_support.SupportWindow()
        self.support_impulse.fill(0)
        self.inspection = False
        self.detector_dwell = self.destination_dwell = 0.0
        self.last_observation_time = float(self.data.time)
        self.authorized = None
        self.cycle_id = (
            f"episode_{self.seed}_{len(self.transfers)}_{self.active_usb_name}")
        self.gate.arm(
            self.cycle_id,
            self.slot,
            self.active_usb_name,
            float(self.data.time),
            initial_detector_resume=self.initial_detector_resume,
        )
        self._current_transfer = {
            "usb_id": self.active_usb_name,
            "slot": list(self.slot),
            "initial_location": self.inventory[index]["fixture"],
            "cycle_id": self.cycle_id,
            "started_s": float(self.data.time),
            "initial_detector_resume": self.initial_detector_resume,
        }
        self.last_logged = -1.0
        self.last_capture = float("-inf")
        self.observe()
        self._record_inventory("selected_" + self.active_usb_name)
        return ("detector_to_right"
                if detector is not None else "left_to_detector")

    def pick_source(self) -> np.ndarray:
        """Physically grasp the selected source USB and record custody.

        Returns:
            Measured USB transform relative to the source grasp TCP.

        Raises:
            usb_cycle.TaskFailure: Entry clearance, motion or grasp fails.
        """
        if self._workspace_owner is None:
            self.await_source_permission()
        if self._workspace_owner != usb_cycle.ROLE["source_arm"]:
            raise usb_cycle.TaskFailure("Source workspace permission missing")
        relative = super().pick_source()
        self.inventory[self.active_usb_index]["fixture"] = "source_arm"
        self._record_inventory("source_grasp")
        return relative

    def await_source_permission(self) -> None:
        """Wait for an empty detector and the right arm's physical exit.

        Raises:
            usb_cycle.TaskFailure: The detector is occupied, the workspace
                is reserved, or the opposite arm fails to exit in time.
        """
        if any(item["fixture"] == "detector" for item in self.inventory):
            raise usb_cycle.TaskFailure("Detector must be empty before supply")
        self._claim_workspace(usb_cycle.ROLE["source_arm"])

    def place_detector(self, relative: np.ndarray) -> None:
        """Release into the detector without losing the original slot.

        Args:
            relative: Verified USB transform relative to the source TCP.

        Raises:
            usb_cycle.TaskFailure: Placement fails or the source arm cannot
                physically leave the shared workspace.
        """
        super().place_detector(relative)
        self._release_workspace(usb_cycle.ROLE["source_arm"])
        self.inventory[self.active_usb_index]["fixture"] = "detector"
        self._record_inventory("detector_release")

    def pick_detector(self) -> np.ndarray:
        """Extract only after the fresh per-object visual gate permits it.

        Returns:
            Measured USB transform relative to the destination grasp TCP.

        Raises:
            usb_cycle.TaskFailure: Entry, visual authorization or grasp fails.
        """
        self._claim_workspace(usb_cycle.ROLE["destination_arm"])
        relative = super().pick_detector()
        self.inventory[self.active_usb_index]["fixture"] = "destination_arm"
        self._record_inventory("destination_grasp")
        return relative

    def place_output(self, relative: np.ndarray) -> None:
        """Place in the paired right slot and confirm the right arm exits.

        Args:
            relative: USB transform relative to the receiving grasp TCP.

        Raises:
            usb_cycle.TaskFailure: Placement fails or the receiving arm
                cannot physically leave the shared workspace.
        """
        super().place_output(relative)
        self._release_workspace(usb_cycle.ROLE["destination_arm"])

    def verify_output(self) -> None:
        """Commit the right-tray placement after verifying physical support."""
        super().verify_output()
        self.inventory[self.active_usb_index]["fixture"] = "output"
        self.transfers.append({
            **self._current_transfer,
            "finished_s": float(self.data.time),
            "handoff": copy.deepcopy(self.authorized),
            "released_output_dwell_s": self.destination_dwell,
        })
        self._record_inventory("output_verified")

    def accumulate_impulse(self) -> None:
        """Sample all output supports only during the final physical probe."""
        super().accumulate_impulse()
        if not self._collect_output_support:
            return
        floor = self.id("geom", "output_floor")
        wrench = np.zeros(6)
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            if floor not in (contact.geom1, contact.geom2):
                continue
            partner = (contact.geom2
                       if contact.geom1 == floor else contact.geom1)
            body = int(self.model.geom_bodyid[partner])
            usb_index = self._body_to_usb.get(body)
            if usb_index is not None:
                mujoco.mj_contactForce(self.model, self.data, index, wrench)
                self._output_impulse[usb_index] += (max(0, float(wrench[0])) *
                                                    self.model.opt.timestep)
        self._final_support.append(
            (float(self.data.time), self._output_impulse.copy()))

    def _verify_episode(self) -> None:
        """Measure all 12 final poses and physical support at output slots."""
        if any(item["fixture"] != "output" for item in self.inventory):
            raise usb_cycle.TaskFailure("Not every USB reached its paired slot")
        self._output_impulse.fill(0)
        self._final_support = [(float(self.data.time),
                                self._output_impulse.copy())]
        self._collect_output_support = True
        start = float(self.data.time)
        try:
            self.hold("batch_final_support", 0.4)
        finally:
            self._collect_output_support = False
        force = self._output_impulse / (self.data.time - start)
        measurements = []
        for index, item in enumerate(self.inventory):
            body = self.usb_bodies[index]
            actual = usb_cycle.pose(
                self.data.xpos[body],
                self.data.xmat[body].reshape(3, 3),
            )
            target = self.slot_pose("output", item["slot"])
            joint = self.id("joint", f"usb_{index}_free")
            address = self.model.jnt_dofadr[joint]
            speed = float(np.linalg.norm(self.data.qvel[address:address + 3]))
            spin = float(np.linalg.norm(self.data.qvel[address + 3:address +
                                                       6]))
            measurements.append({
                "usb_id":
                    item["body"],
                "slot":
                    item["slot"],
                "position_error_mm":
                    float(np.linalg.norm(actual[:3, 3] - target[:3, 3]) * 1000),
                "support_N":
                    float(force[index]),
                "pass":
                    bool(
                        self.seated(actual, target, speed, spin,
                                    float(force[index]))),
            })
        self.final_check = {
            "pass": all(item["pass"] for item in measurements),
            "total_usb": USB_COUNT,
            "measurements": measurements,
        }
        if not self.final_check["pass"]:
            raise usb_cycle.TaskFailure(
                "Final paired-slot physics check failed")
        self._record_inventory("episode_complete")

    def save_support(self, directory: Path) -> None:
        """Include every USB's final contact impulse evidence.

        Args:
            directory: Task output directory.
        """
        super().save_support(directory)
        path = directory / "support_impulses.npz"
        with np.load(path) as archive:
            arrays = {name: archive[name] for name in archive.files}
        arrays["final_support_time"] = np.array(
            [item[0] for item in self._final_support])
        arrays["final_output_impulse_Ns"] = np.array(
            [item[1] for item in self._final_support]).reshape(-1, USB_COUNT)
        np.savez_compressed(path, **arrays)

    def finish(self, failure: str | None, wall: float) -> dict[str, Any]:
        """Save inventory alongside the RGB and physics trace.

        Args:
            failure: Execution error, or None after successful completion.
            wall: Measured execution wall time in seconds.

        Returns:
            Batch result with all fixed-count and paired-slot evidence.
        """
        current_hashes = {
            name: hashlib.sha256(
                (paths.REPO_ROOT / name).read_bytes()).hexdigest()
            for name in self._controller_hashes
        }
        if current_hashes != self._controller_hashes:
            failure = failure or "Controller sources changed during execution"
        report = super().finish(failure, wall)
        # mj_saveLastXML preserves numeric light fields but not changes to
        # light_castshadow. Serialize that flag for faithful later playback.
        scene = self.directory / "scene.xml"
        tree = ElementTree.parse(scene)
        for light in tree.getroot().iter("light"):
            name = light.get("name")
            if name:
                index = self.id("light", name)
                light.set(
                    "castshadow",
                    "true" if self.model.light_castshadow[index] else "false",
                )
        tree.write(scene, encoding="utf-8", xml_declaration=True)
        report.update(
            schema="usb_randomized_batch_v1",
            success=bool(failure is None and self.final_check and
                         self.final_check["pass"]),
            randomized_episode=dataclasses.asdict(self.episode),
            inventory_history=self.inventory_history,
            final_inventory=copy.deepcopy(self.inventory),
            transfers=self.transfers,
            shared_workspace=shared_workspace.specification(),
            shared_workspace_events=self.workspace_events,
            skill_policy=self.policy.document(),
            skill_policy_sha256=self.policy.digest(),
            motion_controller_sha256=self._controller_hashes,
            final_inventory_check=self.final_check,
            total_usb=USB_COUNT,
            physical_usb_bodies=len(self.usb_bodies),
            scene_sha256=hashlib.sha256(scene.read_bytes()).hexdigest(),
            initial_detector_resume=any(item["fixture"] == "detector"
                                        for item in self.episode.placements),
        )
        usb_cycle.save(self.directory / "report.json", report)
        return report
