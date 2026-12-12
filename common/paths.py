"""Resolve workspace data paths without depending on the caller's.

directory.
"""

from __future__ import annotations

import os
from pathlib import Path


def find_repo_root(start: Path | None = None) -> Path:
    """Find the workspace root, honoring BDT_ROOT or legacy USB_TRAY_ROOT.

    Args:
        start: File or directory from which to search ancestors.

    Returns:
        The absolute workspace directory.

    Raises:
        FileNotFoundError: The override is invalid or no root marker exists.
    """
    override_name = "BDT_ROOT" if os.environ.get("BDT_ROOT") else "USB_TRAY_ROOT"
    override = os.environ.get(override_name)
    if override:
        root = Path(override).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(
                f"{override_name} is not a directory: {root}"
            )
        return root
    origin = (start if start is not None else Path(__file__)).resolve()
    directory = origin if origin.is_dir() else origin.parent
    for candidate in (directory, *directory.parents):
        if any(
            (candidate / marker).is_file()
            for marker in ("COPY_MANIFEST.json", "pyproject.toml")
        ):
            return candidate
    raise FileNotFoundError(
        f"No Bimanual Dexterous Tasks workspace marker above {origin}"
    )


REPO_ROOT = find_repo_root()
CONFIGS_DIR = REPO_ROOT / "configs"
INPUTS_DIR = REPO_ROOT / "inputs"
REAL_DATA_DIR = REPO_ROOT / "realData"
CALIBRATION_DIR = REPO_ROOT / "calibration"
REPLAY_DIR = REPO_ROOT / "replay"
SIMULATION_DIR = REPO_ROOT / "simulation"
