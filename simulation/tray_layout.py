"""Sample tray poses inside the task head camera's tabletop footprint."""

from __future__ import annotations

import dataclasses
import functools
import itertools
import json
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import mujoco
import numpy as np
from scipy.spatial import transform

from assets import physical_model
from common import paths
from replay import replay_capture
from simulation import arm_motion
from simulation import usb_cycle

_LAYOUT = (paths.REPO_ROOT /
           "replay/dataset_layout/right_000689/layout_report.json")
_SIGNS = np.array(list(itertools.product((-1, 1), repeat=3)))


def _corners(lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Return the eight corners of an axis-aligned bounding box."""
    return np.where(_SIGNS < 0, lower, upper)


def _geom_points(model: mujoco.MjModel, data: mujoco.MjData,
                 index: int) -> np.ndarray:
    """Return world vertices or a conservative primitive bounding box."""
    if model.geom_type[index] == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[index]
        start = model.mesh_vertadr[mesh]
        points = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
    else:
        size = model.geom_size[index].copy()
        if model.geom_type[index] == mujoco.mjtGeom.mjGEOM_CAPSULE:
            size = np.array([size[0], size[0], size[0] + size[1]])
        elif model.geom_type[index] == mujoco.mjtGeom.mjGEOM_CYLINDER:
            size = np.array([size[0], size[0], size[1]])
        elif model.geom_type[index] == mujoco.mjtGeom.mjGEOM_SPHERE:
            size[:] = size[0]
        points = _SIGNS * size
    return (points @ data.geom_xmat[index].reshape(3, 3).T +
            data.geom_xpos[index])


def _separated(first: np.ndarray, second: np.ndarray, clearance: float) -> bool:
    """Check convex footprints for a separating axis with the requested gap."""
    for polygon in (first, second):
        edges = np.roll(polygon, -1, axis=0) - polygon
        axes = np.column_stack((-edges[:, 1], edges[:, 0]))
        axes /= np.linalg.norm(axes, axis=1)[:, None]
        for axis in axes:
            a, b = first @ axis, second @ axis
            if (a.max() + clearance <= b.min() or
                    b.max() + clearance <= a.min()):
                return True
    return False


@dataclasses.dataclass
class _PlanningEnv:
    """Minimal encoder of the arm model required by the motion solver."""

    model: mujoco.MjModel
    aq: np.ndarray
    ad: np.ndarray
    sites: dict[str, int]

    def id(self, kind: str, name: str) -> int:
        """Resolve one MuJoCo object by type and name."""
        obj = getattr(mujoco.mjtObj, f"mjOBJ_{kind.upper()}")
        return mujoco.mj_name2id(self.model, obj, name)


@dataclasses.dataclass
class _Reachability:
    """Check complete tray slot sets against the vertical grasp workspace."""

    motion: arm_motion.ArmMotion
    initial: np.ndarray
    bases: dict[str, np.ndarray]

    def reachable(self, fixture: str, tray_pose: np.ndarray) -> bool:
        """Return whether every slot admits a checked vertical grasp."""
        side = usb_cycle.ROLE[
            "source_arm" if fixture == "source" else "destination_arm"
        ]
        height = 0.08 if fixture == "source" else 0.09
        slots = []
        for row in range(3):
            for column in range(4):
                target = tray_pose @ usb_cycle.pose(
                    usb_cycle.slot_offset((row, column))
                )
                distance = np.linalg.norm(target[:3, 3] - self.bases[side])
                slots.append((distance, target))
        for _, target in sorted(slots, key=lambda item: item[0],
                                reverse=True):
            if not self._slot_reachable(target, side, height):
                return False
        return True

    def _slot_reachable(self, target: np.ndarray, side: str,
                        height: float) -> bool:
        """Check both jaw symmetries of one slot and its approach pose."""
        rotation = target[:3, :3] @ usb_cycle.DOWN
        for flip in (0.0, np.pi):
            pickup = usb_cycle.pose(
                target[:3, 3] + [0, 0, 0.010],
                usb_cycle.rz(flip) @ rotation,
            )
            try:
                joints = self.motion.solve(side, pickup, self.initial,
                                           restarts=4)
                above = pickup.copy()
                above[2, 3] = height
                self.motion.solve(side, above, joints, restarts=2)
                return True
            except usb_cycle.TaskFailure:
                continue
        return False


def _reachability(model: mujoco.MjModel,
                  data: mujoco.MjData) -> _Reachability:
    """Build one cached solver for tray sampling."""
    aq, ad, _, _, _ = replay_capture.indices(model)
    env = _PlanningEnv(
        model,
        aq,
        ad,
        {
            side: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE,
                                    f"{side}_cycle_grasp")
            for side in usb_cycle.SIDES
        },
    )
    reference = np.load(
        paths.REPO_ROOT / "replay/20261118_143128/reference.npz"
    )
    initial = np.zeros(len(aq))
    for index in range(2):
        initial[7 * index:7 * index + 7] = reference["qpos"][0][index]
    bases = {
        side: data.xpos[mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_base")].copy()
        for side in usb_cycle.SIDES
    }
    return _Reachability(arm_motion.ArmMotion(env), initial, bases)


@dataclasses.dataclass
class CameraTabletop:
    """Geometry needed for reproducible sampling without opening a camera."""

    nominal: dict[str, np.ndarray]
    bounds: dict[str, tuple[np.ndarray, np.ndarray]]
    obstacles: list[np.ndarray]
    table_lower: np.ndarray
    table_upper: np.ndarray
    camera_position: np.ndarray
    camera_rotation: np.ndarray
    frustum: np.ndarray
    image_wh: np.ndarray
    divider_x: float
    reachability: _Reachability | None = dataclasses.field(default=None,
                                                           repr=False)

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project world points with the same frustum as the RGB renderer.

        Args:
            points: World coordinates, with shape (N, 3).

        Returns:
            Pixel coordinates and positive camera depths.
        """
        local = (points - self.camera_position) @ self.camera_rotation
        depth = -local[:, 2]
        near, center, bottom, top = self.frustum
        half_width = (top - bottom) * self.image_wh[0] / self.image_wh[1] / 2
        plane = near * local[:, :2] / depth[:, None]
        uv = np.column_stack((
            0.5 + (plane[:, 0] - center) / (2 * half_width),
            1 - (plane[:, 1] - bottom) / (top - bottom),
        ))
        return uv * self.image_wh, depth

    def visible_table(self, margin: float) -> np.ndarray:
        """Intersect inset image corner rays with the physical tabletop.

        Args:
            margin: Border excluded from each side of the image, in pixels.

        Returns:
            Four world points defining the camera footprint on the table.

        Raises:
            ValueError: A corner ray does not intersect the table in front
                of the camera.
        """
        uv = np.array([
            [margin, margin],
            [self.image_wh[0] - margin, margin],
            self.image_wh - margin,
            [margin, self.image_wh[1] - margin],
        ]) / self.image_wh
        near, center, bottom, top = self.frustum
        half_width = (top - bottom) * self.image_wh[0] / self.image_wh[1] / 2
        local = np.column_stack((
            center + (2 * uv[:, 0] - 1) * half_width,
            top - uv[:, 1] * (top - bottom),
            np.full(4, -near),
        ))
        rays = local @ self.camera_rotation.T
        distance = ((self.table_upper[2] - self.camera_position[2]) /
                    rays[:, 2])
        if not np.isfinite(distance).all() or np.any(distance <= 0):
            raise ValueError("Head camera corner rays must face the tabletop")
        return self.camera_position + distance[:, None] * rays

    def sample(
            self, rng: np.random.Generator, config: dict[str, Any],
            yaw_half_range: float
    ) -> tuple[dict[str, list[float]], dict[str, Any]]:
        """Rejection-sample complete trays, preserving their left/right roles.

        Args:
            rng: Episode layout random stream, separate from inventory/light.
            config: Camera border, physical clearance and attempt budget.
            yaw_half_range: Maximum absolute world yaw, in degrees.

        Returns:
            Tray deltas and the actual camera/tabletop constraint evidence.

        Raises:
            ValueError: Constraints are invalid or no placement is found.
        """
        margin = float(config["image_margin_px"])
        clearance = float(config["minimum_clearance_m"])
        attempts = config["maximum_attempts"]
        require_reach = bool(
            config.get("require_robot_reachability", True)
        )
        if (not np.isfinite([margin, clearance, yaw_half_range]).all() or
                not 0 <= margin < min(self.image_wh) / 2 or clearance < 0 or
                not 0 <= yaw_half_range <= 90 or
                not isinstance(attempts, int) or attempts <= 0):
            raise ValueError("Invalid camera-constrained tray sampling limits")
        visible = self.visible_table(margin)
        lower = np.maximum(visible[:, :2].min(0), self.table_lower[:2])
        upper = np.minimum(visible[:, :2].max(0), self.table_upper[:2])
        if np.any(lower >= upper):
            raise ValueError("Head camera has no usable tabletop footprint")
        deltas, evidence = {}, {}
        occupied = list(self.obstacles)
        for name in ("source", "output"):
            angle = np.deg2rad(rng.uniform(-yaw_half_range, yaw_half_range))
            rotation = transform.Rotation.from_euler("z", angle).as_matrix()
            box_lower, box_upper = self.bounds[name]
            rotated = _corners(box_lower, box_upper) @ rotation.T
            polygon = np.array([
                [box_lower[0], box_lower[1]],
                [box_upper[0], box_lower[1]],
                [box_upper[0], box_upper[1]],
                [box_lower[0], box_upper[1]],
            ]) @ rotation[:2, :2].T
            low = lower - rotated[:, :2].min(0) + clearance
            high = upper - rotated[:, :2].max(0) - clearance
            if name == "source":
                high[0] = min(high[0], self.divider_x - polygon[:, 0].max())
            else:
                low[0] = max(low[0], self.divider_x - polygon[:, 0].min())
            if np.any(low >= high):
                raise ValueError(f"No visible tabletop domain for {name} tray")
            for attempt in range(1, attempts + 1):
                xy = rng.uniform(low, high)
                footprint = polygon + xy
                position = np.r_[xy, self.nominal[name][2, 3]]
                pixels, depth = self.project(rotated + position)
                near = self.frustum[0]
                if (np.any(depth <= near) or np.any(pixels < margin) or
                        np.any(pixels > self.image_wh - margin)):
                    continue
                if any(not _separated(footprint, other, clearance)
                       for other in occupied):
                    continue
                nominal = self.nominal[name]
                nominal_yaw = np.arctan2(nominal[1, 0], nominal[0, 0])
                if require_reach:
                    tray_pose = nominal.copy()
                    tray_pose[:2, 3] = xy
                    tray_pose[:3, :3] = rotation @ nominal[:3, :3]
                    if not self.reachability.reachable(name, tray_pose):
                        continue
                deltas[name] = [
                    *(xy - nominal[:2, 3]).tolist(),
                    float(angle - nominal_yaw),
                ]
                evidence[name] = {
                    "position_world_m": position.tolist(),
                    "yaw_world_deg": float(np.rad2deg(angle)),
                    "image_bounds_xyxy": [
                        *pixels.min(0).tolist(), *pixels.max(0).tolist()
                    ],
                    "attempts": attempt,
                }
                occupied.append(footprint)
                break
            else:
                raise ValueError(
                    f"No valid {name} tray placement in {attempts} attempts")
        return deltas, {
            "mode": "head_camera_tabletop",
            "camera": "head_d435",
            "image_wh": self.image_wh.astype(int).tolist(),
            "image_margin_px": margin,
            "minimum_clearance_m": clearance,
            "yaw_world_range_deg": [-yaw_half_range, yaw_half_range],
            "visible_table_polygon_world_m": visible.tolist(),
            "table_bounds_world_m": [
                self.table_lower.tolist(),
                self.table_upper.tolist()
            ],
            "trays": evidence,
            "occlusion_checked": False,
            "robot_reachability_checked": require_reach,
        }


@functools.lru_cache(maxsize=1)
def _load_scene(model_path: Path, model_stamp: int, visual_stamp: int,
                layout_stamp: int) -> CameraTabletop:
    """Cache compiled geometry, invalidating it when source files change.

    Args:
        model_path: Physical task model with the calibrated head camera.
        model_stamp: Model modification time, used only as a cache key.
        visual_stamp: Visual model modification time for the cache key.
        layout_stamp: Registered tray layout modification time for the key.

    Returns:
        Camera projection, tray envelopes and stationary obstacle footprints.
    """
    del model_stamp, visual_stamp, layout_stamp
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    root = ElementTree.parse(physical_model.FULL).getroot()
    report = json.loads(_LAYOUT.read_text())
    nominal = {
        name: np.array(report["tray_fits"][name]["T_world_tray"])
        for name in ("source", "output")
    }
    bounds = {}
    for name in nominal:
        anchor = root.find(f'.//geom[@name="visual_{name}_tray"]')
        anchor_position = np.fromstring(anchor.get("pos"), sep=" ")
        anchor_quat = np.fromstring(anchor.get("quat", "1 0 0 0"), sep=" ")
        anchor_rotation = transform.Rotation.from_quat(
            anchor_quat[[1, 2, 3, 0]]).as_matrix()
        points = []
        for index in range(model.ngeom):
            geom_name = model.geom(index).name
            body_name = model.body(model.geom_bodyid[index]).name
            world = None
            if geom_name.startswith(f"visual_{name}"):
                world = ((_geom_points(model, data, index) - anchor_position)
                         @ anchor_rotation)
            elif body_name in (name, f"{name}_proxy_frame"):
                body = model.body(name).id
                world = ((_geom_points(model, data, index) - data.xpos[body])
                         @ data.xmat[body].reshape(3, 3))
            if world is not None:
                points.append(world)
        # Bound every possible seated USB, including visual mesh vertices.
        usb_points = []
        body = model.body("usb_0").id
        for index in range(model.ngeom):
            if model.geom_bodyid[index] == body:
                usb_points.append(
                    (_geom_points(model, data, index) - data.xpos[body])
                    @ data.xmat[body].reshape(3, 3))
        payload = np.concatenate(usb_points)
        for row, column in itertools.product(range(3), range(4)):
            points.append(payload +
                          [-0.051 + 0.034 * column, 0.05 - 0.05 * row, 0.0214])
        vertices = np.concatenate(points)
        bounds[name] = vertices.min(0), vertices.max(0)
    obstacles = []
    for name in ("tester", "waste", "left_base", "right_base"):
        points = np.concatenate([
            _geom_points(model, data, index)
            for index in range(model.ngeom)
            if model.body(model.geom_bodyid[index]).name == name
        ])
        lower, upper = points[:, :2].min(0), points[:, :2].max(0)
        obstacles.append(
            np.array([lower, [upper[0], lower[1]], upper, [lower[0],
                                                           upper[1]]]))
    table = _geom_points(model, data, model.geom("task_table").id)
    camera_id = model.camera("head_d435").id
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
    camera.fixedcamid = camera_id
    scene = mujoco.MjvScene(model, maxgeom=2000)
    mujoco.mjv_updateScene(model, data, mujoco.MjvOption(), None, camera,
                           mujoco.mjtCatBit.mjCAT_ALL, scene)
    gl_camera = scene.camera[0]
    return CameraTabletop(
        nominal, bounds, obstacles, table.min(0), table.max(0),
        data.cam_xpos[camera_id].copy(),
        data.cam_xmat[camera_id].reshape(3, 3).copy(),
        np.array([
            gl_camera.frustum_near, gl_camera.frustum_center,
            gl_camera.frustum_bottom, gl_camera.frustum_top
        ]), np.array([1280.0, 720.0]),
        float(data.xpos[model.body("tester").id, 0]),
        _reachability(model, data))


def sample(
        rng: np.random.Generator, config: dict[str, Any],
        yaw_half_range: float) -> tuple[dict[str, list[float]], dict[str, Any]]:
    """Sample tray deltas and constraint evidence using calibrated scene data.

    Args:
        rng: Seeded episode layout stream.
        config: Camera/tabletop placement settings.
        yaw_half_range: Absolute world yaw limit, at most 90 degrees.

    Returns:
        Planar deltas from registered poses and sampling evidence.

    Raises:
        ValueError: Placement mode or geometric constraints are invalid.
        FileNotFoundError: Required task model or calibration is missing.
    """
    if config["mode"] != "head_camera_tabletop":
        raise ValueError("Tray positions must use the head camera tabletop")
    model = physical_model.OUT / "model.xml"
    scene = _load_scene(model,
                        model.stat().st_mtime_ns,
                        physical_model.FULL.stat().st_mtime_ns,
                        _LAYOUT.stat().st_mtime_ns)
    return scene.sample(rng, config, yaw_half_range)
