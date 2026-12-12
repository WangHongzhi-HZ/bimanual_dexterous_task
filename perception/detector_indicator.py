"""Display encoded detector lamp states in MuJoCo."""

from __future__ import annotations

import mujoco
import numpy as np

OFF, GREEN, BLUE = 0, 1, 2
COLORS = {
    OFF: np.array([0.55, 0.56, 0.53, 1.0], dtype=float),
    GREEN: np.array([0.025, 1.0, 0.12, 1.0], dtype=float),
    BLUE: np.array([0.025, 0.22, 1.0, 1.0], dtype=float),
}


class DetectorIndicator:
    """Map encoded lamp states onto MuJoCo diffuser colors."""

    def __init__(self, model: mujoco.MjModel) -> None:
        """Initialize the configured task state.

        Args:
            model: Compiled MuJoCo scene used for geometry and dynamics.

        Raises:
            ValueError: Input values violate the required conventions.
        """
        self.model = model
        self.geom = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, "visual_detector_diffuser"
        )
        if self.geom < 0:
            raise ValueError(
                ("Indicator replay requires the detector diffuser geometry.")
            )
        self.material = int(model.geom_matid[self.geom])
        if self.material < 0:
            raise ValueError(("Detector diffuser needs an emissive material."))
        self.previous = None

    def set(self, state: int) -> None:
        """Display the requested state on the detector lamp geometry.

        Args:
            state: Encoded lamp state: 0 off, 1 green, or 2 blue.

        Raises:
            ValueError: Input values violate the required conventions.
        """
        value = int(state)
        if value not in COLORS:
            raise ValueError(f"Unknown detector indicator state: {value}")
        if value == self.previous:
            return
        self.model.geom_rgba[self.geom] = COLORS[value]
        self.model.mat_rgba[self.material] = COLORS[value]
        self.model.mat_emission[self.material] = 0.0 if value == OFF else 1.0
        self.previous = value
