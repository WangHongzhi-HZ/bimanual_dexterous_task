"""Bind operator-confirmed same-workcell gripper history without a new trial."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from common import paths
from sim2real import live_motion

SCHEMA = "usb_same_workcell_gripper_history_v1"


def _path(value: str) -> Path:
    """Resolve a recorded source without depending on the working directory."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else paths.REPO_ROOT / path


def _basis(config: dict[str, Any]) -> dict[str, Any]:
    """Require exact endpoint commands and source-derived feedback intervals."""
    sources = {}
    arms = {}
    for role in live_motion.ROLES:
        arm = config["arms"][role]
        online = config["online_backend"]["arms"][role]
        provenance = arm["gripper_command_provenance"]
        command_path = _path(provenance["source"])
        command_source = json.loads(command_path.read_text())
        commands = command_source[provenance["field"]]
        actual = [arm["gripper_open_command"], arm["gripper_close_command"]]
        if online["gripper_mode"] != "open_close" or commands != actual:
            raise ValueError(f"{role}: commands differ from supplied history")
        feedback_path = paths.REPLAY_DIR / (
            f"multi_episode/gripper_{arm['model_arm']}.json"
        )
        feedback = json.loads(feedback_path.read_text())
        low, high = feedback["reading_range"]
        if online["open_feedback_range"] != [
            int(high) - 2,
            int(high),
        ] or online["grasp_feedback_range"] != [int(low), int(low) + 2]:
            raise ValueError(f"{role}: feedback differs from supplied history")
        for path in (command_path, feedback_path):
            sources[str(path.resolve())] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
        arms[role] = {
            "ip": arm["ip"],
            "port": arm["port"],
            "gripper_model": provenance["gripper_model"],
            "tool_frame_name": arm["tool_frame_name"],
            "T_real_flange_controller_tcp": arm["T_real_flange_controller_tcp"],
            "commands": actual,
            "open_feedback_range": online["open_feedback_range"],
            "grasp_feedback_range": online["grasp_feedback_range"],
        }
    return {"arms": arms, "sources_sha256": sources}


def confirm_reuse(config: dict[str, Any]) -> dict[str, Any]:
    """Record an explicitly given operator confirmation of unchanged history.

    Call only after the operator confirms the historical measurements apply to
    this workcell. This records historical reuse, never a new physical trial.

    Args:
        config: Current running configuration with supplied gripper sources.

    Returns:
        A copy with source hashes and the operator's same-workcell attestation.
    """
    result = copy.deepcopy(config)
    result["online_backend"]["gripper_history_reuse"] = {
        "schema": SCHEMA,
        "confirmed_by_user": True,
        "same_workcell": True,
        "new_physical_trial_performed": False,
        "confirmation": (
            "用户确认历史夹爪资料与当前工位一致，"
            "复用原张开/夹紧命令及反馈范围，不重复测量。"
        ),
        **_basis(config),
    }
    return result


def validated(config: dict[str, Any]) -> bool:
    """Accept only a confirmed device and unchanged hashed measurement basis."""
    receipt = config.get("online_backend", {}).get("gripper_history_reuse", {})
    if (
        not isinstance(receipt, dict)
        or receipt.get("schema") != SCHEMA
        or receipt.get("confirmed_by_user") is not True
        or receipt.get("same_workcell") is not True
        or receipt.get("new_physical_trial_performed") is not False
    ):
        return False
    try:
        current = _basis(config)
        return all(receipt.get(key) == value for key, value in current.items())
    except (OSError, KeyError, TypeError, ValueError):
        return False
