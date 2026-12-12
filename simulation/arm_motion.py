"""Plan bounded, collision-checked arm motion for wide tray layouts."""

from __future__ import annotations

import copy
import dataclasses
import hashlib
from typing import Any

import mujoco
import numpy as np
from scipy import optimize
from scipy.spatial import transform

from simulation import usb_cycle

_CONTROL_DT = 0.02
_EDGE_STEP_RAD = 0.015
_MAX_SPEED_RAD_S = 1.2
_MAX_ACCELERATION_RAD_S2 = 2.5


@dataclasses.dataclass
class Motion:
    """A complete command sequence checked before physical execution."""

    commands: np.ndarray
    method: str
    collision_checks: int
    waypoint_count: int
    maximum_speed_rad_s: float
    maximum_acceleration_rad_s2: float


class ArmMotion:
    """Keep all planning changes in private model and state copies."""

    def __init__(self, env: usb_cycle.UsbCycleEnv) -> None:
        """Cache joint conventions and collision geometry from the task.

        Args:
            env: Live simulation; planning never writes to its physical state.
        """
        self.env = env
        self.model = copy.copy(env.model)
        self.model.geom_margin[:] = np.maximum(self.model.geom_margin, 0.002)
        self.state = mujoco.MjData(self.model)
        self.jac_position = np.zeros((3, self.model.nv))
        self.jac_rotation = np.zeros_like(self.jac_position)
        self.indices = {
            side: env.aq[7 * index:7 * index + 7]
            for index, side in enumerate(usb_cycle.SIDES)
        }
        self.dofs = {
            side: env.ad[7 * index:7 * index + 7]
            for index, side in enumerate(usb_cycle.SIDES)
        }
        self.limits = {
            side:
                self.model.jnt_range[[
                    env.id("joint", f"{side}_joint_{index + 1}")
                    for index in range(7)
                ]].copy() for side in usb_cycle.SIDES
        }
        self.body_names = [
            self.model.body(index).name for index in range(self.model.nbody)
        ]
        self.checks = 0
        self.last_collision: list[str] | None = None
        self._relative: np.ndarray | None = None
        self._allowed_fixture: str | None = None

    def begin(self, side: str, phase: str) -> None:
        """Snapshot current observations and define intentional contact.

        Args:
            side: Model arm name.
            phase: Physical task phase whose path will be planned.
        """
        self.state.qpos[:] = self.env.data.qpos
        self.state.qvel[:] = 0
        self.state.ctrl[:] = self.env.data.ctrl
        self.checks = 0
        self.last_collision = None
        held = ((self.env.owner == side and
                 self.env.jawcmd[usb_cycle.SIDES.index(side)] > 0.88) or
                phase in ("source_lift", "detector_extract"))
        self._relative = None
        if held:
            # Anchor the observed payload at the commanded path start. Small
            # servo tracking error must not move it into the table in planning.
            self.state.qpos[self.env.aq] = self.env.qcmd
            mujoco.mj_kinematics(self.model, self.state)
            site = self.env.sites[side]
            grip = usb_cycle.pose(self.state.site_xpos[site],
                                  self.state.site_xmat[site].reshape(3, 3))
            self._relative = np.linalg.inv(grip) @ self.env.body_pose()
        self._allowed_fixture = {
            "source_lift": "source",
            "detector_extract": "tester",
            "detector_insert": "tester",
            "output_insert": "output",
        }.get(phase)

    def solve(self,
              side: str,
              target: np.ndarray,
              initial: np.ndarray,
              restarts: int = 0,
              collision_free: bool = False) -> np.ndarray:
        """Solve a pose with joint bounds and deterministic alternate seeds.

        Args:
            side: Model arm name.
            target: Desired world grasp TCP transform.
            initial: Both arms' joint vector used to rank continuous solutions.
            restarts: Additional bounded least-squares seeds after local IK.
            collision_free: Require a valid posture before accepting a pose.

        Returns:
            Both arms' joints; the opposite arm retains its input values.

        Raises:
            usb_cycle.TaskFailure: No pose solution satisfies the tolerances.
        """
        selected = self.indices[side]
        dofs = self.dofs[side]
        limits = self.limits[side]
        self.state.qpos[self.env.aq] = initial
        site = self.env.sites[side]

        def residual(joints: np.ndarray) -> np.ndarray:
            self.state.qpos[selected] = joints
            mujoco.mj_kinematics(self.model, self.state)
            rotation = self.state.site_xmat[site].reshape(3, 3)
            return np.r_[
                target[:3, 3] - self.state.site_xpos[site],
                0.15 * transform.Rotation.
                from_matrix(target[:3, :3] @ rotation.T).as_rotvec(),
            ]

        joints = initial[7 * usb_cycle.SIDES.index(side):7 *
                         usb_cycle.SIDES.index(side) + 7].copy()
        for _ in range(200):
            error = residual(joints)
            if (np.linalg.norm(error[:3]) < 2e-6 and
                    np.linalg.norm(error[3:]) < 3e-6):
                result = initial.copy()
                result[7 * usb_cycle.SIDES.index(side):7 *
                       usb_cycle.SIDES.index(side) + 7] = joints
                if not collision_free or self.valid(side, result):
                    return result
                break
            mujoco.mj_comPos(self.model, self.state)
            mujoco.mj_jacSite(self.model, self.state, self.jac_position,
                              self.jac_rotation, site)
            jacobian = np.vstack(
                (self.jac_position[:, dofs], 0.15 * self.jac_rotation[:, dofs]))
            delta = jacobian.T @ np.linalg.solve(
                jacobian @ jacobian.T + 1e-7 * np.eye(6), error)
            delta *= min(1.0, 0.08 / max(np.max(np.abs(delta)), 1e-12))
            updated = np.clip(joints + delta, limits[:, 0] + 1e-5,
                              limits[:, 1] - 1e-5)
            if np.max(np.abs(updated - joints)) < 1e-9:
                break
            joints = updated
        rng = np.random.default_rng(271828)
        seeds = [joints] + [
            rng.uniform(limits[:, 0] * 0.85, limits[:, 1] * 0.85)
            for _ in range(restarts)
        ]
        for seed in seeds if restarts else []:
            fit = optimize.least_squares(residual,
                                         seed,
                                         bounds=(limits[:, 0] + 1e-5,
                                                 limits[:, 1] - 1e-5),
                                         max_nfev=180,
                                         ftol=1e-10,
                                         xtol=1e-10,
                                         gtol=1e-10)
            error = residual(fit.x)
            if (np.linalg.norm(error[:3]) < 2e-6 and
                    np.linalg.norm(error[3:]) < 3e-6):
                result = initial.copy()
                offset = 7 * usb_cycle.SIDES.index(side)
                result[offset:offset + 7] = fit.x
                if not collision_free or self.valid(side, result):
                    return result
        error = residual(joints)
        raise usb_cycle.TaskFailure(
            f"Pose IK failed for {side}: "
            f"{np.linalg.norm(error[:3]) * 1000:.2f} mm/"
            f"{np.rad2deg(np.linalg.norm(error[3:]) / 0.15):.2f} deg")

    def valid(self, side: str, joints: np.ndarray) -> bool:
        """Check robot and carried-object contact on the private state.

        Args:
            side: Moving arm.
            joints: Both arms' candidate joint values.

        Returns:
            Whether contact is limited to the active grasp and named fixture.
        """
        self.checks += 1
        self.state.qpos[self.env.aq] = joints
        mujoco.mj_kinematics(self.model, self.state)
        if self._relative is not None:
            site = self.env.sites[side]
            grip = usb_cycle.pose(self.state.site_xpos[site],
                                  self.state.site_xmat[site].reshape(3, 3))
            payload = grip @ self._relative
            address = self.env.usb_q
            self.state.qpos[address:address + 3] = payload[:3, 3]
            self.state.qpos[address + 3:address +
                            7] = (transform.Rotation.from_matrix(
                                payload[:3, :3]).as_quat()[[3, 0, 1, 2]])
        mujoco.mj_forward(self.model, self.state)
        for contact in self.state.contact:
            if contact.dist >= 0.001:
                continue
            geoms = (int(contact.geom1), int(contact.geom2))
            bodies = [int(self.model.geom_bodyid[geom]) for geom in geoms]
            names = [self.body_names[body] for body in bodies]
            moving = [name.startswith(side + "_") for name in names]
            # The two jaws intentionally meet when the planning state applies
            # the closed command without a payload between them.
            jaw_pair = (
                any(name.startswith(f"{side}_a_") for name in names) and
                any(name.startswith(f"{side}_b_") for name in names)
            )
            if all(moving) and jaw_pair:
                continue
            # Guard capsules for nearby links already have conservative radii.
            # Keep their actual positive gap rather than adding a second gap.
            if all(moving) and contact.dist >= 0:
                continue
            active = [body == self.env.usb for body in bodies]
            if not any(moving) and not (self._relative is not None and
                                        any(active)):
                continue
            if any(active):
                partner = geoms[1] if active[0] else geoms[0]
                partner_body = names[1] if active[0] else names[0]
                if partner in self.env.fingers[side]:
                    continue
                if (self.model.geom(partner).name == "task_table" and
                        contact.dist >= 0):
                    continue
                if (not any(moving) and partner_body
                        in (self._allowed_fixture,
                            f"{self._allowed_fixture}_proxy_frame")):
                    continue
            self.last_collision = [self.model.geom(geom).name for geom in geoms]
            return False
        return True

    def _edge(self, side: str, start: np.ndarray, goal: np.ndarray) -> bool:
        """Check a densely sampled joint segment including its end."""
        count = max(1,
                    int(np.ceil(np.max(np.abs(goal - start)) / _EDGE_STEP_RAD)))
        return all(
            self.valid(side, start + (goal - start) * index / count)
            for index in range(1, count + 1))

    def _joint_path(self, side: str, start: np.ndarray, goal: np.ndarray,
                    phase: str) -> list[np.ndarray]:
        """Connect two postures directly or with bounded bidirectional trees."""
        if self._edge(side, start, goal):
            return [start, goal]
        digest = hashlib.sha256(
            f"{getattr(self.env, 'seed', 0)}:{side}:{phase}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        offset = 7 * usb_cycle.SIDES.index(side)
        selected = slice(offset, offset + 7)
        limits = self.limits[side]
        trees = [([start], [-1]), ([goal], [-1])]

        def extend(tree: tuple[list[np.ndarray], list[int]],
                   target: np.ndarray) -> tuple[int | None, bool]:
            nodes, parents = tree
            nearest = int(
                np.argmin([
                    np.linalg.norm(node[selected] - target[selected])
                    for node in nodes
                ]))
            difference = target - nodes[nearest]
            distance = np.linalg.norm(difference[selected])
            candidate = nodes[nearest] + difference * min(
                1.0, 0.25 / max(distance, 1e-12))
            if not self._edge(side, nodes[nearest], candidate):
                return None, False
            nodes.append(candidate)
            parents.append(nearest)
            return len(nodes) - 1, distance <= 0.25

        def chain(tree: tuple[list[np.ndarray], list[int]],
                  index: int) -> list[np.ndarray]:
            path = []
            while index >= 0:
                path.append(tree[0][index])
                index = tree[1][index]
            return path[::-1]

        for iteration in range(600):
            first = iteration % 2
            target = goal.copy()
            target[selected] = rng.uniform(limits[:, 0], limits[:, 1])
            index, _ = extend(trees[first], target)
            if index is None:
                continue
            target = trees[first][0][index]
            for _ in range(80):
                other, reached = extend(trees[1 - first], target)
                if other is None:
                    break
                if reached:
                    left = chain(trees[first], index)
                    right = chain(trees[1 - first], other)
                    path = left + right[-2::-1]
                    if first:
                        path.reverse()
                    # Deterministic shortcuts keep execution compact.
                    compact = [path[0]]
                    current = 0
                    while current < len(path) - 1:
                        following = len(path) - 1
                        while (following > current + 1 and not self._edge(
                                side, path[current], path[following])):
                            following -= 1
                        if not self._edge(side, path[current], path[following]):
                            raise usb_cycle.TaskFailure(
                                "A planned joint edge became invalid")
                        compact.append(path[following])
                        current = following
                    return compact
        raise usb_cycle.TaskFailure(
            f"No collision-free joint path for {phase}: "
            f"{self.last_collision}")

    def _cartesian_path(
        self,
        side: str,
        target: np.ndarray,
        start: np.ndarray,
        initial_pose: np.ndarray | None = None,
    ) -> list[np.ndarray]:
        """Precompute a straight, fixed-orientation contact approach."""
        initial = (self.env.grip_pose(side)
                   if initial_pose is None else initial_pose)
        distance = np.linalg.norm(target[:3, 3] - initial[:3, 3])
        angle = transform.Rotation.from_matrix(
            target[:3, :3] @ initial[:3, :3].T).magnitude()
        count = max(2, int(np.ceil(max(distance / 0.001,
                                       angle / np.deg2rad(1)))))
        rotations = transform.Slerp([0, 1],
                                    transform.Rotation.from_matrix(
                                        [initial[:3, :3], target[:3, :3]]))
        path = [start]
        for amount in np.linspace(0, 1, count + 1)[1:]:
            pose = usb_cycle.pose(
                (1 - amount) * initial[:3, 3] + amount * target[:3, 3],
                rotations(amount).as_matrix())
            joints = self.solve(side, pose, path[-1])
            if not self._edge(side, path[-1], joints):
                raise usb_cycle.TaskFailure(
                    f"Contact path blocked: {self.last_collision}")
            path.append(joints)
        return path

    def preview_contact(
        self,
        side: str,
        phase: str,
        upper: np.ndarray,
        lower: np.ndarray,
        initial: np.ndarray,
        relative: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Find a posture whose complete contact descent is collision-free.

        Args:
            side: Moving arm.
            phase: Descent phase specifying the permitted support fixture.
            upper: World TCP pose at the start of a vertical descent.
            lower: World TCP pose at its end.
            initial: Both arms' joints used to seed the posture search.
            relative: Hypothetical grasp-to-USB transform, or None for an
                empty, open gripper before pickup.

        Returns:
            Start and end postures on the same checked IK branch.

        Raises:
            usb_cycle.TaskFailure: No checked contact branch was found.
        """
        self.begin(side, phase)
        if relative is not None:
            self._relative = relative.copy()
            for part, sign in usb_cycle.fit_capture_replay.SIGNS.items():
                joint = self.model.joint(f"{side}_{part}").id
                address = self.model.jnt_qposadr[joint]
                self.state.qpos[address] = (self.env.policy.gripper_close_rad *
                                            sign)
        rng = np.random.default_rng(314159)
        offset = 7 * usb_cycle.SIDES.index(side)
        limits = self.limits[side]
        failure = None
        for attempt in range(6):
            seed = initial.copy()
            if attempt:
                seed[offset:offset + 7] = rng.uniform(limits[:, 0] * 0.85,
                                                      limits[:, 1] * 0.85)
            try:
                above = self.solve(side,
                                   upper,
                                   seed,
                                   restarts=2,
                                   collision_free=True)
                path = self._cartesian_path(side, lower, above, upper)
                return above, path[-1]
            except usb_cycle.TaskFailure as error:
                failure = str(error)
        raise usb_cycle.TaskFailure(
            f"No checked contact approach for {phase}: {failure}")

    @staticmethod
    def _commands(path: list[np.ndarray], seconds: float,
                  cartesian: bool) -> np.ndarray:
        """Retime checked waypoints with bounded speed and acceleration."""
        points = np.array(path)
        distances = np.max(np.abs(np.diff(points, axis=0)), axis=1)
        if cartesian:
            lengths = np.r_[0, np.cumsum(np.maximum(distances, 1e-9))]
            lengths /= lengths[-1]
            duration = max(seconds, 1.875 * distances.sum() / _MAX_SPEED_RAD_S)
            for _ in range(8):
                steps = max(2, int(np.ceil(duration / _CONTROL_DT)))
                u = np.linspace(0, 1, steps + 1)
                amount = u**3 * (10 - 15 * u + 6 * u**2)
                commands = np.column_stack([
                    np.interp(amount, lengths, points[:, joint])
                    for joint in range(points.shape[1])
                ])
                velocity = np.diff(commands, axis=0) / _CONTROL_DT
                acceleration = np.diff(np.vstack(
                    (np.zeros((1, points.shape[1])), velocity,
                     np.zeros((1, points.shape[1])))),
                                       axis=0) / _CONTROL_DT
                factor = max(
                    np.max(np.abs(velocity)) / _MAX_SPEED_RAD_S,
                    np.sqrt(
                        np.max(np.abs(acceleration)) /
                        _MAX_ACCELERATION_RAD_S2))
                if factor <= 1.001:
                    return commands[1:]
                duration *= factor * 1.02
            raise usb_cycle.TaskFailure("Could not bound Cartesian joint rates")
        commands = []
        weights = np.maximum(distances, 1e-6)
        for index, (start, goal) in enumerate(zip(points, points[1:])):
            displacement = np.max(np.abs(goal - start))
            duration = max(
                seconds * weights[index] / weights.sum(),
                1.875 * displacement / _MAX_SPEED_RAD_S,
                np.sqrt(5.774 * displacement / _MAX_ACCELERATION_RAD_S2),
                2 * _CONTROL_DT)
            steps = int(np.ceil(duration / _CONTROL_DT))
            u = np.arange(1, steps + 1) / steps
            amount = u**3 * (10 - 15 * u + 6 * u**2)
            commands.extend(start + amount[:, None] * (goal - start))
        return np.array(commands)

    def plan(self,
             side: str,
             phase: str,
             target: np.ndarray,
             seconds: float,
             goal: np.ndarray | None = None) -> Motion:
        """Check an entire motion before returning actuator commands.

        Args:
            side: Moving arm.
            phase: Task phase controlling contact allowances and path type.
            target: Desired world TCP pose.
            seconds: Requested minimum duration.
            goal: Optional preselected park posture for the moving arm.

        Returns:
            Bounded commands and planning evidence.

        Raises:
            usb_cycle.TaskFailure: IK, collision checks or planning fail.
        """
        self.begin(side, phase)
        start = self.env.qcmd.copy()
        if not self.valid(side, start):
            raise usb_cycle.TaskFailure(
                f"Planning start in collision: {self.last_collision}")
        cartesian = phase in ("source_descend", "source_lift",
                              "destination_descend", "detector_extract",
                              "detector_insert", "output_insert",
                              "source_withdraw", "destination_withdraw")
        if cartesian:
            path = self._cartesian_path(side, target, start)
            method = "checked_cartesian"
        else:
            if goal is None:
                goal = self.solve(side,
                                  target,
                                  start,
                                  restarts=8,
                                  collision_free=True)
            else:
                goal = self.solve(side, target, goal, collision_free=True)
            if not self.valid(side, goal):
                raise usb_cycle.TaskFailure(
                    f"Planning goal in collision: {self.last_collision}")
            path = self._joint_path(side, start, goal, phase)
            method = ("checked_joint_direct"
                      if len(path) == 2 else "checked_joint_bidirectional")
        commands = self._commands(path, seconds, cartesian)
        velocity = np.diff(np.vstack((start, commands)), axis=0) / _CONTROL_DT
        acceleration = np.diff(np.vstack((np.zeros(
            (1, len(start))), velocity, np.zeros((1, len(start))))),
                               axis=0) / _CONTROL_DT
        speed = float(np.max(np.abs(velocity)))
        acceleration = float(np.max(np.abs(acceleration)))
        if (speed > _MAX_SPEED_RAD_S * 1.01 or
                acceleration > _MAX_ACCELERATION_RAD_S2 * 1.01):
            raise usb_cycle.TaskFailure("Planned command rates exceed bounds")
        return Motion(commands, method, self.checks, len(path), speed,
                      acceleration)

    def evidence(self, motion: Motion) -> dict[str, Any]:
        """Describe the sampled checks and bounds used for a motion."""
        return {
            "path":
                motion.method,
            "checked_configurations":
                motion.collision_checks,
            "waypoint_count":
                motion.waypoint_count,
            "control_steps":
                len(motion.commands),
            "edge_joint_step_rad":
                _EDGE_STEP_RAD,
            "robot_clearance_m":
                0.001,
            "speed_limit_rad_s":
                _MAX_SPEED_RAD_S,
            "acceleration_limit_rad_s2":
                _MAX_ACCELERATION_RAD_S2,
            "maximum_command_speed_rad_s":
                motion.maximum_speed_rad_s,
            "maximum_command_acceleration_rad_s2":
                motion.maximum_acceleration_rad_s2,
            "payload_in_planning_state_only":
                self._relative is not None,
        }
