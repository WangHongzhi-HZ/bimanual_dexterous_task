"""Measure arm collision geometry against the central handoff workspace."""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

CENTER_M = (0.015, -0.05, 0.0403313171)
RADIUS_M = 0.15
CLEAR_STABLE_S = 0.2
WAIT_TIMEOUT_S = 4.0


class SharedWorkspace:
    """Check both arms, including their collision proxies and grippers."""

    def __init__(self, model: mujoco.MjModel) -> None:
        """Cache the collision geometry belonging to each arm.

        Args:
            model: Task model with named left and right robot bodies.

        Raises:
            ValueError: An arm has no collision geometry.
        """
        self.model = model
        self.geoms: dict[str, np.ndarray] = {}
        for side in ("left", "right"):
            selected = []
            for index in range(model.ngeom):
                body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY,
                                         int(model.geom_bodyid[index])) or ""
                if (body.startswith(side + "_") and
                    (model.geom_contype[index] or
                     model.geom_conaffinity[index])):
                    selected.append(index)
            if not selected:
                raise ValueError(f"No collision geometry for {side} arm")
            self.geoms[side] = np.array(selected, dtype=int)

    def measure(self, data: mujoco.MjData, side: str) -> dict[str, Any]:
        """Measure whether an arm is completely outside the handoff sphere.

        Capsule and box distances use their actual collision envelopes.
        Other geometry uses a conservative enclosing sphere.

        Args:
            data: Forward-computed physical state of this model.
            side: Model arm name, left or right.

        Returns:
            Closest geometry, signed clearance and occupancy. Clearance is
            positive outside the workspace and negative when overlapping.
        """
        selected = self.geoms[side]
        rotations = data.geom_xmat[selected].reshape(-1, 3, 3)
        offsets = np.asarray(CENTER_M) - data.geom_xpos[selected]
        local = np.einsum("nji,nj->ni", rotations, offsets)
        sizes = self.model.geom_size[selected]
        kinds = self.model.geom_type[selected]
        distances = (np.linalg.norm(local, axis=1) -
                     self.model.geom_rbound[selected])
        capsules = kinds == mujoco.mjtGeom.mjGEOM_CAPSULE
        capsule_offsets = local[capsules].copy()
        capsule_offsets[:, 2] -= np.clip(capsule_offsets[:, 2],
                                         -sizes[capsules, 1], sizes[capsules,
                                                                    1])
        distances[capsules] = (np.linalg.norm(capsule_offsets, axis=1) -
                               sizes[capsules, 0])
        boxes = kinds == mujoco.mjtGeom.mjGEOM_BOX
        distances[boxes] = np.linalg.norm(np.maximum(
            np.abs(local[boxes]) - sizes[boxes], 0),
                                          axis=1)
        nearest = int(np.argmin(distances))
        clearance = float(distances[nearest] - RADIUS_M)
        return {
            "time_s":
                float(data.time),
            "arm":
                side,
            "clear":
                bool(np.isfinite(clearance) and clearance > 0),
            "clearance_m":
                clearance,
            "nearest_geom":
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM,
                                  int(selected[nearest])),
        }


def specification() -> dict[str, Any]:
    """Return the physical workspace and entry timing used by the controller."""
    return {
        "center_m": list(CENTER_M),
        "radius_m": RADIUS_M,
        "clear_stable_s": CLEAR_STABLE_S,
        "wait_timeout_s": WAIT_TIMEOUT_S,
        "geometry": "all arm collision proxies, including grippers",
        "scheduling": "one complete transfer at a time",
    }
