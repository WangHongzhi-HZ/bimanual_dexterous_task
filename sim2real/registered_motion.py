"""Plan and check complete joint paths against registered workcell geometry."""

from __future__ import annotations

import copy
import dataclasses
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import mujoco
import numpy as np
from scipy import optimize
from scipy.spatial import transform

from kinematics import tcp_frames
from replay import fit_capture_replay
from sim2real import live_motion
from sim2real import live_scene
from sim2real import supplied_calibration

FIXED_WORKCELL_CAMERA_GEOMS = {
    "visual_head_camera_body": "fixed_workcell_camera_body",
    "visual_head_camera_front": "fixed_workcell_camera_front",
    "visual_head_adapter": "fixed_workcell_camera_adapter",
    "visual_head_angle_brackets": "fixed_workcell_camera_angle_brackets",
    "visual_head_profiles": "fixed_workcell_camera_profiles",
}
IK_POSITION_TOLERANCE_M = 0.0005
IK_ROTATION_TOLERANCE_RAD = 0.005
IK_CONTINUITY_WEIGHT = 0.002
IK_TRACKING_MAX_STEP_RAD = 0.35
IK_LOCAL_FAST_ACCEPT_RAD = 1.0
SOURCE_J6_MARGIN_RAD = np.deg2rad(0.05)
MAX_COMMAND_JOINT_DELTA_RAD = 0.03
MAX_APPROACH_DEVIATION_M = 0.00015
MAX_APPROACH_ROTATION_RAD = 0.0015
LINEAR_SMOOTHING_PASSES = 3
OUTPUT_WITHDRAWAL_STEP_M = 0.0005
OUTPUT_CONTACT_TOLERANCE_M = 0.00001
OUTPUT_MAX_INITIAL_OVERLAP_M = 0.001
DETECTOR_MAX_INITIAL_OVERLAP_M = 0.004
DETECTOR_WITHDRAWAL_XY_RADIUS_M = 0.015


def _set_pose(element: ElementTree.Element, pose: np.ndarray) -> None:
    """Write a rigid MJCF pose without mutating any supplied model file."""
    element.set("pos", " ".join(map(str, pose[:3, 3])))
    quaternion = transform.Rotation.from_matrix(pose[:3, :3]).as_quat()
    element.set("quat", " ".join(map(str, quaternion[[3, 0, 1, 2]])))


def resources() -> list[Path]:
    """List all model bytes used by the private kinematic collision checker."""
    root = ElementTree.parse(tcp_frames.PHYSICAL_MODEL).getroot()
    files = {tcp_frames.PHYSICAL_MODEL, supplied_calibration.SOURCE_MODEL}
    for element in root.findall("./asset/mesh"):
        # Inline collision meshes are already covered by the model XML hash.
        if "file" not in element.attrib:
            continue
        filename = Path(element.attrib["file"])
        files.add(
            filename
            if filename.is_absolute()
            else tcp_frames.PHYSICAL_MODEL.parent / filename
        )
    return sorted(files)


def validate_settings(config: dict[str, Any]) -> None:
    """Require bounded planning tolerances before any hardware connection."""
    settings = config["online_backend"]["path_planning"]
    if settings.get("kind") != "registered_kinematics":
        raise ValueError("path_planning.kind must be registered_kinematics")
    limits = {
        "collision_margin_m": (0.0005, 0.003),
        "maximum_joint_step_rad": (0.001, 0.015),
        "maximum_joint_tracking_error_rad": (0.001, 0.035),
        "fk_position_tolerance_m": (0.0001, 0.005),
        "fk_rotation_tolerance_rad": (0.001, 0.05),
        "approach_clearance_m": (0.035, 0.15),
        "transit_clearance_m": (0.035, 0.15),
    }
    for name, (low, high) in limits.items():
        value = settings.get(name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
            or not low <= value <= high
        ):
            raise ValueError(f"path_planning.{name} is invalid")
    for flag in (
        "adaptive_approach_clearance",
        "allow_partial_tray_reachability",
    ):
        value = settings.get(flag, False)
        if not isinstance(value, bool):
            raise ValueError(f"path_planning.{flag} is invalid")


@dataclasses.dataclass(frozen=True)
class Plan:
    """A fully checked route; every joint sample precedes physical execution."""

    role: str
    joints_rad: np.ndarray
    tcp_targets: tuple[np.ndarray, ...]
    initial_joints_rad: dict[str, np.ndarray]
    collision_checks: int
    method: str
    command_indices: tuple[int, ...] = ()
    original_command_count: int = 0
    smoothed: bool = False


@dataclasses.dataclass
class _OutputWithdrawal:
    """Track existing slot contacts only while lifting out of the tray."""

    start: np.ndarray
    height: float
    contacts: dict[str, float] | None = None
    prefixes: tuple[str, ...] = (
        "online_output_straight_",
        "online_output_lead",
    )
    max_initial_overlap_m: float = OUTPUT_MAX_INITIAL_OVERLAP_M

    def check(self, tcp: np.ndarray, contacts: dict[str, float]) -> None:
        """Reject lateral travel, new contacts and increasing penetration."""
        _, angle = live_scene.errors(self.start, tcp)
        if (
            tcp[2, 3] < self.height
            or np.linalg.norm(tcp[:2, 3] - self.start[:2, 3])
            > MAX_APPROACH_DEVIATION_M
            or angle > MAX_APPROACH_ROTATION_RAD
        ):
            raise ValueError("Output withdrawal left the vertical path")
        if self.contacts is None:
            if not contacts:
                raise ValueError("No initial output slot contact")
        else:
            for name, distance in contacts.items():
                previous = self.contacts.get(name)
                if (
                    previous is None
                    or distance < previous - OUTPUT_CONTACT_TOLERANCE_M
                ):
                    raise ValueError(f"New or deeper output contact: {name}")
                contacts[name] = max(previous, distance)
        self.contacts = contacts
        self.height = tcp[2, 3]


class RegisteredPlanner:
    """Own a private measured-state model, using no dynamic simulation steps."""

    def __init__(self, config: dict[str, Any]) -> None:
        """Assemble supplied robot proxies and original fixture primitives."""
        validate_settings(config)
        self.config = config
        self.online = config["online_backend"]
        self.settings = self.online["path_planning"]
        root = ElementTree.parse(tcp_frames.PHYSICAL_MODEL).getroot()
        world = root.find("worldbody")
        if world is None:
            raise ValueError("Kinematic model has no world body")
        camera_geoms = []
        found_camera_geoms = set()
        for element in root.iter("geom"):
            name = element.get("name")
            if name in FIXED_WORKCELL_CAMERA_GEOMS:
                clone = copy.deepcopy(element)
                clone.set("name", FIXED_WORKCELL_CAMERA_GEOMS[name])
                clone.set("contype", "1")
                clone.set("conaffinity", "1")
                clone.attrib.pop("material", None)
                camera_geoms.append(clone)
                found_camera_geoms.add(name)
        missing_camera_geoms = (
            set(FIXED_WORKCELL_CAMERA_GEOMS) - found_camera_geoms
        )
        if missing_camera_geoms:
            raise ValueError(
                "Fixed workcell camera collision geometry is missing: "
                + ", ".join(sorted(missing_camera_geoms))
            )
        for element in list(world):
            if element.tag != "body" or element.get("name") not in (
                "left_base",
                "right_base",
            ):
                world.remove(element)
        fixed_camera = ElementTree.SubElement(
            world, "body", name="fixed_workcell_camera"
        )
        fixed_camera.extend(camera_geoms)
        for name in ("actuator", "sensor", "keyframe", "equality"):
            for element in root.findall(name):
                root.remove(element)
        for body in world.iter("body"):
            for element in list(body):
                if element.tag in ("camera", "light"):
                    body.remove(element)
                elif (
                    element.tag == "geom" and element.get("contype", "0") == "0"
                ):
                    body.remove(element)
        original = ElementTree.parse(
            supplied_calibration.SOURCE_MODEL
        ).getroot()
        tabletop = original.find(".//geom[@name='tabletop']")
        if tabletop is None:
            raise ValueError("Supplied tabletop collision box is missing")
        table = ElementTree.SubElement(
            world,
            "geom",
            name="online_table",
            type="box",
            size=tabletop.attrib["size"],
            contype="1",
            conaffinity="1",
        )
        _set_pose(table, supplied_calibration._pose(tabletop))
        waste = original.find(".//body[@name='waste']")
        if waste is None:
            raise ValueError("Supplied waste-bin collision boxes are missing")
        for source in waste.findall("geom"):
            if source.get("type") != "box":
                raise ValueError("Unsupported supplied waste-bin geometry")
            geom = ElementTree.SubElement(
                world,
                "geom",
                name="online_" + source.attrib["name"],
                type="box",
                size=source.attrib["size"],
                contype="1",
                conaffinity="1",
            )
            _set_pose(
                geom,
                supplied_calibration._pose(waste)
                @ supplied_calibration._pose(source),
            )
        self.fixture_names = {
            "source": "source",
            "output": "output",
            "detector": "tester",
        }
        for name, original_name in self.fixture_names.items():
            pose = live_scene.rigid(
                self.online["scene"]["fixtures"][name]["T_world_fixture"]
            )
            body = ElementTree.SubElement(
                world, "body", name=f"online_fixture_{name}", mocap="true"
            )
            _set_pose(body, pose)
            source = original.find(f".//body[@name='{original_name}']")
            if source is None:
                raise ValueError(f"Supplied {name} collision geometry missing")
            for element in source.findall("geom"):
                if element.get("type") != "box":
                    continue
                contype = int(element.get("contype", "1"))
                conaffinity = int(element.get("conaffinity", "1"))
                if contype == 0 and conaffinity == 0:
                    continue
                geom = ElementTree.SubElement(
                    body,
                    "geom",
                    name="online_" + element.attrib["name"],
                    type="box",
                    size=element.attrib["size"],
                    contype=str(contype),
                    conaffinity=str(conaffinity),
                )
                _set_pose(
                    geom,
                    np.linalg.inv(pose) @ supplied_calibration._pose(element),
                )
        for index in range(12):
            body = ElementTree.SubElement(
                world,
                "body",
                name=f"online_usb_{index}",
                pos=f"{10 + index} 0 0",
            )
            ElementTree.SubElement(
                body, "freejoint", name=f"online_usb_{index}"
            )
            ElementTree.SubElement(
                body,
                "geom",
                name=f"online_usb_{index}",
                type="box",
                size="0.0061 0.0195 0.0023",
                mass="0.02",
                contype="1",
                conaffinity="1",
            )
        for role in live_motion.ROLES:
            arm = config["arms"][role]
            side = arm["model_arm"]
            base = world.find(f"./body[@name='{side}_base']")
            flange = world.find(f".//body[@name='{side}_link_7']")
            if base is None or flange is None:
                raise ValueError(f"{role} kinematic chain missing")
            _set_pose(base, live_scene.rigid(arm["T_world_real_base"]))
            site = ElementTree.SubElement(
                flange, "site", name=f"online_{role}_tcp", size="0.001"
            )
            _set_pose(
                site, live_scene.rigid(arm["T_real_flange_controller_tcp"])
            )
        used_meshes = {
            element.attrib["mesh"]
            for element in root.iter("geom")
            if "mesh" in element.attrib
        }
        asset = root.find("asset")
        if asset is not None:
            for element in list(asset):
                if (
                    element.tag != "mesh"
                    or element.get("name") not in used_meshes
                ):
                    asset.remove(element)
        for geom in root.iter("geom"):
            geom.set("margin", str(self.settings["collision_margin_m"]))
        self.model = mujoco.MjModel.from_xml_string(
            ElementTree.tostring(root, encoding="unicode")
        )
        self.data = mujoco.MjData(self.model)
        self.q = {}
        self.limits = {}
        self.sites = {}
        self._arm_geoms = {}
        names = [self.model.geom(i).name for i in range(self.model.ngeom)]
        for role in live_motion.ROLES:
            side = config["arms"][role]["model_arm"]
            self._arm_geoms[role] = np.array(
                [name.startswith(side + "_") for name in names]
            )
            joints = [
                self.model.joint(f"{side}_joint_{i + 1}").id for i in range(7)
            ]
            self.q[role] = self.model.jnt_qposadr[joints]
            self.limits[role] = np.deg2rad(
                self.online["arms"][role]["joint_limits_deg"]
            )
            self.sites[role] = self.model.site(f"online_{role}_tcp").id
        self._observation: live_scene.Observation | None = None
        self._active: str | None = None
        self._held_role: str | None = None
        self._relative: np.ndarray | None = None
        self._checks = 0

    def update(
        self,
        observation: live_scene.Observation,
        *,
        active: str | None,
        held_role: str | None,
        relative: np.ndarray | None,
    ) -> None:
        """Replace fixture and USB geometry with the current observation."""
        self._observation = observation
        self._active = active
        self._held_role = held_role
        self._relative = relative
        for name, pose in observation.fixtures.items():
            body = self.model.body(f"online_fixture_{name}").id
            mocap = self.model.body_mocapid[body]
            self.data.mocap_pos[mocap] = pose[:3, 3]
            self.data.mocap_quat[mocap] = transform.Rotation.from_matrix(
                pose[:3, :3]
            ).as_quat()[[3, 0, 1, 2]]
        for usb in observation.objects.values():
            self._usb_pose(usb.identity, usb.world_pose)

    def _usb_pose(self, identity: str, pose: np.ndarray) -> None:
        """Place the independent collision proxy in original USB CAD axes."""
        index = int(identity.removeprefix("usb_"))
        joint = self.model.joint(f"online_usb_{index}").id
        address = self.model.jnt_qposadr[joint]
        self.data.qpos[address : address + 3] = pose[:3, 3]
        self.data.qpos[address + 3 : address + 7] = (
            transform.Rotation.from_matrix(pose[:3, :3]).as_quat()[[3, 0, 1, 2]]
        )

    def released(self, identity: str, planned_pose: np.ndarray) -> None:
        """Keep a released-object proxy at its target during tool withdrawal.

        This is a collision assumption, not successful seating evidence.
        The next independent observation must confirm the actual placement.
        """
        if identity != self._active:
            raise ValueError("Released proxy differs from the active USB")
        self._held_role = None
        self._relative = None
        self._usb_pose(identity, planned_pose)

    def tcp(self, role: str) -> np.ndarray:
        """Read controller TCP forward kinematics from the private state."""
        site = self.sites[role]
        result = np.eye(4)
        result[:3, :3] = self.data.site_xmat[site].reshape(3, 3)
        result[:3, 3] = self.data.site_xpos[site]
        return result

    def synchronize(self, states: dict[str, Any]) -> dict[str, np.ndarray]:
        """Check joint FK against the controller's independent TCP readings."""
        initial = {}
        for role, state in states.items():
            joints = np.deg2rad(
                live_motion.checked_joints_deg(
                    role, state.joints, self.online["arms"][role]
                )
            )
            initial[role] = joints.copy()
            self.data.qpos[self.q[role]] = joints
            fit = self.online["arms"][role]["gripper_readback_calibration"]
            low, high = fit["reading_range"]
            reading = state.gripper
            if not low <= reading <= high:
                if live_motion.gripper_endpoint_matches(
                    state, low, high, opening=True
                ):
                    reading = high
                elif (
                    reading == 0
                    and state.gripper_source == "rm_plus_state_info.pos[0]"
                ):
                    reading = low
                else:
                    raise ValueError(
                        f"{role}: jaw feedback leaves calibrated range "
                        f"(feedback={state.gripper}, "
                        f"source={state.gripper_source}, "
                        f"motion_state={state.gripper_motion_state})"
                    )
            drive = fit["drive_at_reading_84_rad"] + fit[
                "slope_rad_per_reading"
            ] * (reading - 84)
            side = self.config["arms"][role]["model_arm"]
            for part, sign in fit_capture_replay.SIGNS.items():
                joint = self.model.joint(f"{side}_{part}").id
                self.data.qpos[self.model.jnt_qposadr[joint]] = drive * sign
        mujoco.mj_forward(self.model, self.data)
        for role, state in states.items():
            actual = live_scene.rigid(
                self.config["arms"][role]["T_world_real_base"]
            ) @ live_scene.pose_matrix(state.tcp_pose)
            distance, angle = live_scene.errors(self.tcp(role), actual)
            if (
                distance > self.settings["fk_position_tolerance_m"]
                or angle > self.settings["fk_rotation_tolerance_rad"]
            ):
                raise ValueError(f"{role}: model FK disagrees with controller")
        return initial

    def above(
        self,
        role: str,
        target: np.ndarray,
        policy_height_m: float,
        *,
        fixture: str | None = None,
    ) -> np.ndarray:
        """Transport the policy's nominal approach clearance with the tray."""
        name = "source" if role == "source_arm" else "output"
        nominal_fixture = self.online["scene"]["fixtures"][name]
        nominal = (
            live_scene.rigid(nominal_fixture["T_world_fixture"])
            @ live_scene.rigid(
                nominal_fixture["slots"][0]["T_fixture_usb_target"]
            )
            @ live_scene.rigid(
                self.online["arms"][role]["T_usb_controller_tcp"]
            )
        )
        fixture = fixture or name
        measured = (
            self._observation.fixtures[fixture]
            if self._observation is not None
            else live_scene.rigid(
                self.online["scene"]["fixtures"][fixture]["T_world_fixture"]
            )
        )
        up = measured[:3, 2]
        if up[2] < 0.9:
            raise ValueError("Registered fixture normal is not upward")
        nominal_clearance = max(
            self.settings["approach_clearance_m"],
            self.online["minimum_lift_m"] / up[2],
            policy_height_m
            + self.online["arms"][role]["approach_height_offset_m"]
            - nominal[2, 3],
        )
        result = target.copy()
        result[:3, 3] += up * nominal_clearance
        if self.settings.get("adaptive_approach_clearance") is not True:
            return result
        min_clearance = self.online["minimum_lift_m"] / up[2]
        if nominal_clearance <= min_clearance + 1e-6:
            return result
        saved = self.data.qpos[self.q[role]].copy()
        try:
            for clearance in np.linspace(nominal_clearance, min_clearance, 8):
                candidate = target.copy()
                candidate[:3, 3] += up * float(clearance)
                try:
                    self._inside(role, candidate)
                    self._solve(role, candidate, saved)
                except ValueError:
                    continue
                return candidate
        finally:
            self.data.qpos[self.q[role]] = saved
            mujoco.mj_kinematics(self.model, self.data)
        return result

    def _inside(self, role: str, target: np.ndarray) -> None:
        """Keep all routes inside the existing accepted TCP envelope."""
        bounds = np.asarray(self.online["arms"][role]["tcp_bounds_world_m"])
        if np.any(target[:3, 3] < bounds[0]) or np.any(
            target[:3, 3] > bounds[1]
        ):
            raise ValueError(f"{role}: registered target leaves TCP envelope")

    def check_layout(self, policy_height_m: float) -> None:
        """Reject inaccessible batch targets before issuing the first motion."""
        if self._observation is None:
            raise ValueError("Path planning requires a complete live scene")
        allow_partial = (
            self.settings.get("allow_partial_tray_reachability") is True
        )
        for role, name in (
            ("source_arm", "source"),
            ("destination_arm", "output"),
        ):
            grasp = live_scene.rigid(
                self.online["arms"][role]["T_usb_controller_tcp"]
            )
            detector_target = (
                "detector",
                self._observation.fixtures["detector"]
                @ live_scene.rigid(self.online["T_detector_usb_target"]),
            )
            require_any_slot = False
            if not allow_partial:
                targets = [
                    (name, pose)
                    for pose in self._observation.slots[name].values()
                ]
                targets.append(detector_target)
            else:
                objects = self._observation.objects
                if objects:
                    if name == "source":
                        needed_slots = {
                            item.slot
                            for item in objects.values()
                            if item.location == "source"
                        }
                    else:
                        needed_slots = {
                            item.slot
                            for item in objects.values()
                            if item.location != "output"
                        }
                    targets = [
                        (name, self._observation.slots[name][slot])
                        for slot in sorted(needed_slots)
                    ]
                    targets.append(detector_target)
                else:
                    targets = [detector_target]
                    require_any_slot = True
            initial = self.data.qpos[self.q[role]].copy()
            reference_tcp = self.tcp(role).copy()
            grasp_relative = np.linalg.inv(grasp)
            try:
                for fixture, usb in targets:
                    _, grasp_target, _, _, _ = (
                        live_scene.closest_symmetric_usb_pose(
                            usb, grasp_relative, reference_tcp
                        )
                    )
                    for target in (
                        grasp_target,
                        self.above(
                            role,
                            grasp_target,
                            policy_height_m,
                            fixture=fixture,
                        ),
                    ):
                        self._inside(role, target)
                        self._solve(role, target, initial)
                if require_any_slot:
                    last_error: ValueError | None = None
                    reachable_slot = False
                    for usb in self._observation.slots[name].values():
                        _, grasp_target, _, _, _ = (
                            live_scene.closest_symmetric_usb_pose(
                                usb, grasp_relative, reference_tcp
                            )
                        )
                        try:
                            for target in (
                                grasp_target,
                                self.above(
                                    role,
                                    grasp_target,
                                    policy_height_m,
                                    fixture=name,
                                ),
                            ):
                                self._inside(role, target)
                                self._solve(role, target, initial)
                        except ValueError as error:
                            last_error = error
                            continue
                        reachable_slot = True
                        break
                    if not reachable_slot and last_error is not None:
                        raise last_error
            finally:
                self.data.qpos[self.q[role]] = initial
        mujoco.mj_forward(self.model, self.data)

    def _solve(
        self,
        role: str,
        target: np.ndarray,
        initial: np.ndarray,
        *,
        max_step_rad: float | None = None,
    ) -> np.ndarray:
        """Solve continuity-regularized bounded IK without branch flips."""
        self._inside(role, target)
        limits = self.limits[role]

        def residual(joints: np.ndarray) -> np.ndarray:
            self.data.qpos[self.q[role]] = joints
            mujoco.mj_kinematics(self.model, self.data)
            current = self.tcp(role)
            rotation = transform.Rotation.from_matrix(
                target[:3, :3] @ current[:3, :3].T
            ).as_rotvec()
            return np.r_[target[:3, 3] - current[:3, 3], 0.15 * rotation]

        def regularized_residual(joints: np.ndarray) -> np.ndarray:
            return np.r_[
                residual(joints), IK_CONTINUITY_WEIGHT * (joints - initial)
            ]

        def within_pose_tolerance(joints: np.ndarray) -> bool:
            error = residual(joints)
            return (
                np.linalg.norm(error[:3]) <= IK_POSITION_TOLERANCE_M
                and np.linalg.norm(error[3:]) / 0.15 <= IK_ROTATION_TOLERANCE_RAD
            )

        def fit_from(
            seed: np.ndarray, bounds: np.ndarray, max_nfev: int
        ) -> np.ndarray | None:
            fit = optimize.least_squares(
                regularized_residual,
                np.clip(seed, bounds[:, 0], bounds[:, 1]),
                bounds=(bounds[:, 0], bounds[:, 1]),
                max_nfev=max_nfev,
                ftol=1e-9,
                xtol=1e-9,
                gtol=1e-9,
            )
            candidate = fit.x.copy()
            if not within_pose_tolerance(candidate):
                polished = optimize.least_squares(
                    residual,
                    candidate,
                    bounds=(bounds[:, 0], bounds[:, 1]),
                    max_nfev=80,
                    ftol=1e-9,
                    xtol=1e-9,
                    gtol=1e-9,
                )
                candidate = polished.x.copy()
            if not within_pose_tolerance(candidate):
                return None
            if max_step_rad is not None and (
                float(np.max(np.abs(candidate - initial))) > max_step_rad
            ):
                return None
            return candidate

        def solve_from(seed: np.ndarray, *, max_nfev: int) -> np.ndarray | None:
            candidate = fit_from(seed, limits, max_nfev)
            if (
                candidate is None
                or role != "source_arm"
                or max_step_rad is None
                or candidate[5] <= limits[5, 1] - SOURCE_J6_MARGIN_RAD
            ):
                return candidate
            buffered = limits.copy()
            buffered[5, 1] -= SOURCE_J6_MARGIN_RAD
            return fit_from(candidate, buffered, max_nfev)

        local = solve_from(initial, max_nfev=80)
        if local is not None and (
            max_step_rad is not None
            or float(np.max(np.abs(local - initial))) <= IK_LOCAL_FAST_ACCEPT_RAD
        ):
            return local

        center = (limits[:, 0] + limits[:, 1]) / 2
        seeds = [
            initial,
            np.zeros(7),
            center,
        ]
        for elbow in (-1.0, 1.0):
            for wrist in (-1.0, 1.0):
                for last_joint in (-np.pi, 0.0, np.pi):
                    seed = center.copy()
                    seed[1] = 0.3
                    seed[2] = 0.5 * elbow
                    seed[3] = 1.4
                    seed[4] = 0.3 * wrist
                    seed[5] = 0.7
                    seed[6] = last_joint
                    seeds.append(seed)

        solutions = [local] if local is not None else []
        for seed in seeds:
            if seed is initial and local is not None:
                continue
            candidate = solve_from(seed, max_nfev=100)
            if candidate is not None:
                solutions.append(candidate)
        if not solutions:
            raise ValueError(f"{role}: registered target is unreachable")
        return min(
            solutions,
            key=lambda joints: (
                np.max(np.abs(joints - initial)),
                np.linalg.norm(joints - initial),
            ),
        )

    def _valid(
        self,
        role: str,
        joints: np.ndarray,
        *,
        allow_held_support_contact: bool = False,
        allow_output_retreat: bool = False,
        withdrawal: _OutputWithdrawal | None = None,
    ) -> None:
        """Check the entire arm, inactive arm, fixtures and carried USB."""
        self._checks += 1
        self.data.qpos[self.q[role]] = joints
        mujoco.mj_kinematics(self.model, self.data)
        if self._relative is not None and self._held_role == role:
            if self._active is None:
                raise ValueError("Held collision proxy has no USB identity")
            self._usb_pose(self._active, self.tcp(role) @ self._relative)
        mujoco.mj_forward(self.model, self.data)
        side = self.config["arms"][role]["model_arm"]
        active_geom = None
        if self._active is not None:
            active_geom = f"online_{self._active}"
        # Static fixtures can produce thousands of contacts at every sample.
        # Apply the same moving-arm / carried-object filter in bulk before
        # resolving names and pair-specific exceptions.
        contacts = self.data.contact
        relevant = self._arm_geoms[role][contacts.geom]
        if self._held_role == role and active_geom is not None:
            relevant |= contacts.geom == self.model.geom(active_geom).id
        close = contacts.dist < self.settings["collision_margin_m"]
        slot_contacts = {}
        for index in np.flatnonzero(close & np.any(relevant, axis=1)):
            contact = contacts[int(index)]
            geoms = [
                self.model.geom(int(g)) for g in (contact.geom1, contact.geom2)
            ]
            names = [geom.name for geom in geoms]
            moving = [name.startswith(side + "_") for name in names]
            active = [name == active_geom for name in names]
            if all(moving):
                jaw_pair = any(
                    f"{side}_finger_6" in name for name in names
                ) and any(f"{side}_finger_35" in name for name in names)
                if jaw_pair or contact.dist >= 0:
                    continue
            if any(active):
                partner = names[1] if active[0] else names[0]
                if (
                    withdrawal is not None
                    and partner.startswith(withdrawal.prefixes)
                    and contact.dist >= -withdrawal.max_initial_overlap_m
                ):
                    slot_contacts[partner] = min(
                        slot_contacts.get(partner, 0.0),
                        float(contact.dist),
                    )
                    continue
                pickup_location = self._observation.objects[
                    self._active
                ].location
                support_prefix = (
                    "online_test_"
                    if pickup_location == "detector"
                    else f"online_{pickup_location}_"
                )
                if (
                    allow_held_support_contact
                    and self._held_role == role
                    and (
                        partner == "online_table"
                        or partner.startswith(support_prefix)
                    )
                ):
                    # A measured, seated USB can touch its tray geometry and
                    # overlap the global table by the CAD insertion depth.
                    # Permit those contacts during a checked vertical lift;
                    # horizontal transit and downward insertion still reject
                    # them.
                    continue
                if (
                    allow_output_retreat
                    and self._held_role == role
                    and (
                        partner == "online_table"
                        or partner.startswith("online_output_")
                    )
                ):
                    continue
                if partner in (
                    f"{side}_finger_6_piece_proxy",
                    f"{side}_finger_35_piece_proxy",
                ):
                    continue
                # Only the supplied floor/support can contact an aligned USB;
                # slot walls and the other tray remain collision obstacles.
                floors = {
                    "online_source_floor": "source",
                    "online_output_floor": "output",
                    "online_test_floor": "detector",
                }
                if partner in floors and contact.dist >= -0.0006:
                    identity = self._observation.objects[self._active]
                    name = floors[partner]
                    target = (
                        self._observation.slots[name][identity.slot]
                        if name != "detector"
                        else self._observation.fixtures[name]
                        @ live_scene.rigid(self.online["T_detector_usb_target"])
                    )
                    geom = geoms[0] if active[0] else geoms[1]
                    body = int(self.model.geom_bodyid[geom.id])
                    actual = np.eye(4)
                    actual[:3, :3] = self.data.xmat[body].reshape(3, 3)
                    actual[:3, 3] = self.data.xpos[body]
                    delta = target[:3, :3].T @ (actual[:3, 3] - target[:3, 3])
                    _, angle = live_scene.symmetric_usb_errors(target, actual)
                    if np.max(
                        np.abs(delta[:2])
                    ) <= 0.0006 and angle <= np.deg2rad(3):
                        continue
            raise ValueError(f"{role}: collision {names[0]} / {names[1]}")
        if withdrawal is not None:
            withdrawal.check(self.tcp(role), slot_contacts)

    def _output_lift(
        self, role: str, start: np.ndarray, target: np.ndarray
    ) -> np.ndarray | None:
        """Limit withdrawal to the held USB in its empty paired output slot."""
        if (
            role != "destination_arm"
            or self._held_role != role
            or self._relative is None
            or self._active is None
        ):
            return None
        item = self._observation.objects[self._active]
        if item.location != "detector" or any(
            usb.location == "output" and usb.slot == item.slot
            for usb in self._observation.objects.values()
        ):
            return None
        slot = self._observation.slots["output"][item.slot]
        held = start @ self._relative
        _, angle = live_scene.symmetric_usb_errors(slot, held)
        delta = held[:3, 3] - slot[:3, 3]
        if (
            not 0 < delta[2] < self.online["insertion"]["tray_target_depth_m"]
            or np.linalg.norm(delta[:2]) > 0.002
            or angle > np.deg2rad(3)
            or target[2, 3] <= start[2, 3]
            or np.linalg.norm(target[:2, 3] - start[:2, 3]) > 0.002
        ):
            return None
        lifted = start.copy()
        lifted[2, 3] = target[2, 3]
        return lifted

    def _can_output_vertical_retreat(self, role: str) -> bool:
        """Allow a straight upward retreat above a moved output tray."""
        if (
            role != "destination_arm"
            or self._held_role != role
            or self._relative is None
            or self._active is None
            or self._observation is None
        ):
            return False
        item = self._observation.objects[self._active]
        return item.location == "detector" and not any(
            usb.location == "output" and usb.slot == item.slot
            for usb in self._observation.objects.values()
        )

    def _detector_lift(
        self, role: str, start: np.ndarray, target: np.ndarray
    ) -> np.ndarray | None:
        """Limit detector withdrawal to the held USB lifting above the slot."""
        if (
            role != "source_arm"
            or self._held_role != role
            or self._relative is None
            or self._active is None
            or "detector" not in self._observation.fixtures
        ):
            return None
        item = self._observation.objects[self._active]
        if item.location != "source" or any(
            usb.location == "detector"
            for usb in self._observation.objects.values()
        ):
            return None
        detector = self._observation.fixtures["detector"] @ live_scene.rigid(
            self.online["T_detector_usb_target"]
        )
        held = start @ self._relative
        _, angle = live_scene.symmetric_usb_errors(detector, held)
        delta = held[:3, 3] - detector[:3, 3]
        detector_depth = self.online["insertion"]["detector_target_depth_m"]
        if (
            not -DETECTOR_MAX_INITIAL_OVERLAP_M
            <= delta[2]
            <= detector_depth + DETECTOR_MAX_INITIAL_OVERLAP_M
            or np.linalg.norm(delta[:2]) > DETECTOR_WITHDRAWAL_XY_RADIUS_M
            or angle > np.deg2rad(5)
            or target[2, 3] <= start[2, 3]
            or np.linalg.norm(target[:2, 3] - start[:2, 3])
            > DETECTOR_WITHDRAWAL_XY_RADIUS_M
        ):
            return None
        lifted = start.copy()
        lifted[2, 3] = target[2, 3]
        return lifted

    def plan(
        self,
        role: str,
        target: np.ndarray,
        states: dict[str, Any],
        *,
        insertion: bool,
        smooth_transit: bool = True,
        smooth_approach: bool = False,
        smooth_direct: bool = False,
        output_retry: bool = False,
        detector_retry: bool = False,
    ) -> Plan:
        """Check a direct or overhead route completely before returning it."""
        if self._observation is None:
            raise ValueError("No registered collision scene")
        initial = self.synchronize(states)
        start = self.tcp(role).copy()
        held_vertical_lift = bool(
            self._relative is not None
            and self._held_role == role
            and target[2, 3] > start[2, 3]
            and np.linalg.norm(target[:2, 3] - start[:2, 3]) <= 0.002
        )
        routes = [("direct", [target])]
        if output_retry and insertion:
            routes.append(("output_withdrawal", [target]))
        if detector_retry and insertion:
            routes.append(("detector_withdrawal", [target]))
        if (
            output_retry
            and insertion
            and held_vertical_lift
            and self._can_output_vertical_retreat(role)
        ):
            routes.append(("output_vertical_retreat", [target]))
        if not insertion:
            fixtures_top = max(
                (
                    pose
                    @ np.r_[
                        0,
                        0,
                        self.online["scene"]["fixtures"][name][
                            "bounds_fixture_m"
                        ][1][2],
                        1,
                    ]
                )[2]
                for name, pose in self._observation.fixtures.items()
            )
            height = max(
                start[2, 3],
                target[2, 3],
                fixtures_top + self.settings["transit_clearance_m"],
            )
            for extra in (0.0, 0.025, 0.05):
                above_start, above_target = start.copy(), target.copy()
                above_start[2, 3] = above_target[2, 3] = height + extra
                routes.append(("overhead", [above_start, above_target, target]))
            if self.settings.get("adaptive_approach_clearance") is True:
                low_height = max(
                    min(start[2, 3], target[2, 3]),
                    fixtures_top + self.settings["transit_clearance_m"],
                )
                for extra in (0.0, 0.025):
                    candidate_height = low_height + extra
                    if candidate_height < height - 0.005:
                        low_start, low_target = start.copy(), target.copy()
                        low_start[2, 3] = low_target[2, 3] = candidate_height
                        routes.append(
                            ("low_overhead", [low_start, low_target, target])
                        )
            # A straight line is shortest. If blocked, try the shortest
            # permitted clearance route before raising the arm further.
            routes[1:] = sorted(
                routes[1:],
                key=lambda route: sum(
                    np.linalg.norm(b[:3, 3] - a[:3, 3])
                    for a, b in zip([start, *route[1]], route[1])
                ),
            )
        failure = "No route attempted"
        for method, route in routes:
            if method == "output_withdrawal":
                lifted = self._output_lift(role, start, target)
                if lifted is None:
                    continue
                route = [lifted, target]
            elif method == "detector_withdrawal":
                lifted = self._detector_lift(role, start, target)
                if lifted is None:
                    continue
                route = [lifted, target]
            self.data.qpos[self.q[role]] = initial[role]
            joints = initial[role].copy()
            samples = [joints.copy()]
            targets = [start.copy()]
            commands = []
            original_count = 0
            smoothed_any = False
            current = start.copy()
            self._checks = 0
            if method == "output_withdrawal":
                withdrawal = _OutputWithdrawal(start, start[2, 3])
            elif method == "detector_withdrawal":
                withdrawal = _OutputWithdrawal(
                    start,
                    start[2, 3],
                    prefixes=("online_test_",),
                    max_initial_overlap_m=DETECTOR_MAX_INITIAL_OVERLAP_M,
                )
            else:
                withdrawal = None
            output_retreat = method == "output_vertical_retreat"
            support = (
                held_vertical_lift
                and withdrawal is None
                and not output_retreat
            )
            try:
                self._valid(
                    role,
                    joints,
                    allow_held_support_contact=support,
                    allow_output_retreat=output_retreat,
                    withdrawal=withdrawal,
                )
                for endpoint in route:
                    leg_start = len(samples) - 1
                    first_command = len(commands)
                    distance, angle = live_scene.errors(current, endpoint)
                    if len(route) > 1 and distance < 1e-12 and angle < 1e-12:
                        continue
                    step = OUTPUT_WITHDRAWAL_STEP_M if withdrawal else 0.005
                    count = max(
                        1,
                        int(np.ceil(distance / step)),
                        int(np.ceil(angle / 0.025)),
                    )
                    rotations = transform.Slerp(
                        [0, 1],
                        transform.Rotation.from_matrix(
                            np.stack([current[:3, :3], endpoint[:3, :3]])
                        ),
                    )
                    for fraction in np.linspace(0, 1, count + 1)[1:]:
                        waypoint = np.eye(4)
                        waypoint[:3, :3] = rotations(fraction).as_matrix()
                        waypoint[:3, 3] = (
                            current[:3, 3] * (1 - fraction)
                            + endpoint[:3, 3] * fraction
                        )
                        solved = self._solve(
                            role,
                            waypoint,
                            joints,
                            max_step_rad=IK_TRACKING_MAX_STEP_RAD,
                        )
                        steps = max(
                            1,
                            int(
                                np.ceil(
                                    np.max(np.abs(solved - joints))
                                    / self.settings["maximum_joint_step_rad"]
                                )
                            ),
                        )
                        # Keep the original checked commands as a fallback.
                        first = len(samples) - 1
                        for portion in np.linspace(0, 1, steps + 1)[1:]:
                            sample = joints + (solved - joints) * portion
                            self._valid(
                                role,
                                sample,
                                allow_held_support_contact=support,
                                allow_output_retreat=output_retreat,
                                withdrawal=withdrawal,
                            )
                            actual = self.tcp(role).copy()
                            self._inside(role, actual)
                            if output_retreat:
                                if actual[2, 3] < targets[-1][2, 3] - 0.0001:
                                    raise ValueError(
                                        f"{role}: output retreat moved down"
                                    )
                                if (
                                    np.linalg.norm(
                                        actual[:2, 3] - start[:2, 3]
                                    )
                                    > 0.002
                                ):
                                    raise ValueError(
                                        f"{role}: output retreat drifted"
                                    )
                                if live_scene.errors(start, actual)[1] > 0.01:
                                    raise ValueError(
                                        f"{role}: output retreat rotated"
                                    )
                            samples.append(sample.copy())
                            targets.append(actual)
                        self._append_commands(samples, targets, first, commands)
                        joints = solved
                    original_count += len(commands) - first_command
                    if withdrawal is not None:
                        self._valid(role, joints)
                        withdrawal = None
                    if output_retreat:
                        self._valid(role, joints)
                    precise = (
                        insertion or held_vertical_lift
                    ) and not smooth_direct
                    if (
                        method not in (
                            "output_withdrawal",
                            "detector_withdrawal",
                            "output_vertical_retreat",
                        )
                        and smooth_transit
                        and (not precise or smooth_approach)
                    ):
                        smoothed_any = (
                            self._smooth_leg(
                                role,
                                samples,
                                targets,
                                commands,
                                leg_start,
                                first_command,
                                precise=precise,
                                held_vertical_lift=held_vertical_lift,
                            )
                            or smoothed_any
                        )
                    current = endpoint
                if (
                    len(route) > 1
                    and method not in (
                        "output_withdrawal",
                        "detector_withdrawal",
                    )
                    and smooth_transit
                    and not insertion
                    and not held_vertical_lift
                ):
                    smoothed_any = (
                        self._smooth_leg(
                            role,
                            samples,
                            targets,
                            commands,
                            0,
                            0,
                            precise=False,
                            held_vertical_lift=False,
                        )
                        or smoothed_any
                    )
                return Plan(
                    role,
                    np.asarray(samples),
                    tuple(targets),
                    initial,
                    self._checks,
                    method,
                    tuple(commands),
                    original_count,
                    smoothed=smoothed_any,
                )
            except ValueError as error:
                failure = str(error)
        raise ValueError(f"No checked {role} path: {failure}")

    def _check_linear_segment(
        self,
        role: str,
        start_joints: np.ndarray,
        end_joints: np.ndarray,
        start_pose: np.ndarray,
        end_pose: np.ndarray,
        *,
        precise: bool,
        held_vertical_lift: bool,
    ) -> tuple[list[np.ndarray], list[np.ndarray]] | None:
        """Validate one linear joint-space segment against collisions and bounds."""
        joint_step = self.settings["maximum_joint_step_rad"]
        travel = float(np.max(np.abs(end_joints - start_joints)))
        subdivisions = max(2, int(np.ceil(travel / joint_step)))
        points = np.linspace(start_joints, end_joints, subdivisions + 1)[1:]
        checked: list[np.ndarray] = []
        tcps: list[np.ndarray] = []
        try:
            for point in points:
                self._valid(
                    role,
                    point,
                    allow_held_support_contact=held_vertical_lift,
                )
                actual = self.tcp(role).copy()
                self._inside(role, actual)
                checked.append(point.copy())
                tcps.append(actual)
        except ValueError:
            return None
        if precise:
            p0 = start_pose[:3, 3]
            p1 = end_pose[:3, 3]
            seg_vec = p1 - p0
            seg_len2 = float(seg_vec @ seg_vec)
            actual_pos = np.asarray([pose[:3, 3] for pose in tcps])
            if seg_len2 > 1e-12:
                raw_frac = ((actual_pos - p0) @ seg_vec) / seg_len2
                if np.any(np.diff(raw_frac) < -1e-4):
                    return None
                frac = np.clip(raw_frac, 0.0, 1.0)
                reference = p0 + frac[:, None] * seg_vec
            else:
                frac = np.linspace(0.0, 1.0, len(tcps) + 1)[1:]
                reference = np.repeat(p0[None, :], len(tcps), axis=0)
            if (
                float(np.max(np.linalg.norm(actual_pos - reference, axis=1)))
                > MAX_APPROACH_DEVIATION_M
            ):
                return None
            rot_pair = transform.Rotation.from_matrix(
                np.stack([start_pose[:3, :3], end_pose[:3, :3]])
            )
            expected = transform.Slerp([0.0, 1.0], rot_pair)(frac)
            measured = transform.Rotation.from_matrix(
                np.asarray([pose[:3, :3] for pose in tcps])
            )
            if (
                float(np.max((expected.inv() * measured).magnitude()))
                > MAX_APPROACH_ROTATION_RAD
            ):
                return None
        return checked, tcps

    def _smooth_leg(
        self,
        role: str,
        samples: list[np.ndarray],
        targets: list[np.ndarray],
        commands: list[int],
        start: int,
        first_command: int,
        *,
        precise: bool,
        held_vertical_lift: bool,
    ) -> bool:
        """Prune redundant waypoints and apply collision-checked linear smoothing."""
        old_count = len(commands) - first_command
        if old_count < 2:
            return False
        path = np.asarray(samples[start:])
        poses = np.asarray(targets[start:])
        last = len(path) - 1
        if last < 2:
            return False

        waypoint_joints = [path[0].copy()]
        waypoint_poses = [poses[0].copy()]
        segments: list[tuple[list[np.ndarray], list[np.ndarray]]] = []
        relaxed = False
        try:
            # Step 1: greedy visibility pruning along the checked joint polyline.
            curr = 0
            while curr < last:
                direct = self._check_linear_segment(
                    role,
                    path[curr],
                    path[last],
                    poses[curr],
                    poses[last],
                    precise=precise,
                    held_vertical_lift=held_vertical_lift,
                )
                if direct is not None:
                    waypoint_joints.append(path[last].copy())
                    waypoint_poses.append(poses[last].copy())
                    segments.append(direct)
                    break
                low = curr + 1
                high = last - 1
                best_index = -1
                best_segment = None
                while low <= high:
                    mid = (low + high) // 2
                    candidate = self._check_linear_segment(
                        role,
                        path[curr],
                        path[mid],
                        poses[curr],
                        poses[mid],
                        precise=precise,
                        held_vertical_lift=held_vertical_lift,
                    )
                    if candidate is not None:
                        best_index = mid
                        best_segment = candidate
                        low = mid + 1
                    else:
                        high = mid - 1
                if best_segment is None:
                    return False
                waypoint_joints.append(path[best_index].copy())
                waypoint_poses.append(poses[best_index].copy())
                segments.append(best_segment)
                curr = best_index

            # Step 2: linear smoothing of interior corners on free-space paths.
            if not precise and len(waypoint_joints) >= 3:
                for _ in range(LINEAR_SMOOTHING_PASSES):
                    changed = False
                    for idx in range(1, len(waypoint_joints) - 1):
                        candidate_q = (
                            0.5 * waypoint_joints[idx]
                            + 0.25 * waypoint_joints[idx - 1]
                            + 0.25 * waypoint_joints[idx + 1]
                        )
                        left_seg = self._check_linear_segment(
                            role,
                            waypoint_joints[idx - 1],
                            candidate_q,
                            waypoint_poses[idx - 1],
                            waypoint_poses[idx],
                            precise=False,
                            held_vertical_lift=held_vertical_lift,
                        )
                        if left_seg is None:
                            continue
                        candidate_pose = left_seg[1][-1]
                        right_seg = self._check_linear_segment(
                            role,
                            candidate_q,
                            waypoint_joints[idx + 1],
                            candidate_pose,
                            waypoint_poses[idx + 1],
                            precise=False,
                            held_vertical_lift=held_vertical_lift,
                        )
                        if right_seg is None:
                            continue
                        waypoint_joints[idx] = candidate_q
                        waypoint_poses[idx] = candidate_pose
                        segments[idx - 1] = left_seg
                        segments[idx] = right_seg
                        changed = True
                        relaxed = True
                    if not changed:
                        break
                # Re-prune if corner relaxation opened a direct line of sight.
                idx = 0
                while idx < len(waypoint_joints) - 2:
                    shortcut = self._check_linear_segment(
                        role,
                        waypoint_joints[idx],
                        waypoint_joints[idx + 2],
                        waypoint_poses[idx],
                        waypoint_poses[idx + 2],
                        precise=False,
                        held_vertical_lift=held_vertical_lift,
                    )
                    if shortcut is not None:
                        del waypoint_joints[idx + 1]
                        del waypoint_poses[idx + 1]
                        segments[idx : idx + 2] = [shortcut]
                        relaxed = True
                    else:
                        idx += 1
        finally:
            self._valid(
                role, path[-1], allow_held_support_contact=held_vertical_lift
            )

        if len(segments) >= old_count and not relaxed:
            return False
        checked = [waypoint_joints[0]]
        tcp = [waypoint_poses[0]]
        indices: list[int] = []
        for seg_joints, seg_tcps in segments:
            checked.extend(seg_joints)
            tcp.extend(seg_tcps)
            indices.append(start + len(checked) - 1)
        samples[start:] = checked
        targets[start:] = tcp
        commands[first_command:] = indices
        return True

    def _append_commands(
        self,
        samples: list[np.ndarray],
        targets: list[np.ndarray],
        first: int,
        commands: list[int],
    ) -> None:
        """Keep short, bounded commands along a checked joint line."""
        motion = self.online["motion"]
        last = len(samples) - 1
        while first < last:
            end = min(first + 3, last)
            while end > first + 1:
                distance, angle = live_scene.errors(
                    targets[first], targets[end]
                )
                if (
                    np.max(np.abs(samples[end] - samples[first]))
                    <= MAX_COMMAND_JOINT_DELTA_RAD
                    and distance <= motion["maximum_step_m"]
                    and angle <= motion["maximum_step_rad"]
                ):
                    break
                end -= 1
            commands.append(end)
            first = end
