"""Bounded physical skill parameters for simulation exploration."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from pathlib import Path
from typing import Any

SCHEMA = "usb_skill_policy_v1"
BOUNDS = {
    "motion_time_scale": (0.8, 1.25),
    "insertion_time_scale": (0.85, 1.25),
    "approach_height_m": (0.15, 0.18),
    "gripper_close_rad": (0.903, 0.909),
}


@dataclasses.dataclass(frozen=True)
class SkillPolicy:
    """Searchable parameters that leave task acceptance and interlocks fixed."""

    motion_time_scale: float = 1.0
    insertion_time_scale: float = 1.0
    approach_height_m: float = 0.16
    gripper_close_rad: float = 0.905639

    def __post_init__(self) -> None:
        """Reject nonfinite parameters or values outside supported bounds."""
        for name, (lower, upper) in BOUNDS.items():
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value,
                                                          (int, float)) or
                    not math.isfinite(value) or not lower <= value <= upper):
                raise ValueError(f"{name} must be in [{lower}, {upper}]")

    def document(self) -> dict[str, Any]:
        """Return the reproducible policy document used by the executor."""
        return {"schema": SCHEMA, "parameters": dataclasses.asdict(self)}

    def digest(self) -> str:
        """Hash the schema and all parameters, excluding provenance text."""
        payload = json.dumps(self.document(), sort_keys=True, allow_nan=False)
        return hashlib.sha256(payload.encode()).hexdigest()


def load(path: Path | None) -> SkillPolicy:
    """Load a bounded policy, or retain the original controller defaults.

    Args:
        path: Policy document, or None for the original baseline.

    Returns:
        Validated physical skill parameters.

    Raises:
        ValueError: The schema, parameter names or parameter values are invalid.
    """
    if path is None:
        return SkillPolicy()
    document = json.loads(path.read_text())
    if (not isinstance(document, dict) or document.get("schema") != SCHEMA or
            set(document) - {"schema", "parameters", "provenance"}):
        raise ValueError("Invalid USB skill policy schema or fields")
    parameters = document.get("parameters")
    if not isinstance(parameters, dict) or set(parameters) != set(BOUNDS):
        raise ValueError("A policy must contain exactly the four skill fields")
    return SkillPolicy(**parameters)
