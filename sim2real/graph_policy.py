"""Freeze a rehearsed task graph and inspect gaps without opening hardware."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
from collections import abc
from pathlib import Path
from typing import Any

import numpy as np

from common import paths
from common import task_graph
from sim2real import tool_frames
from simulation import rehearse_graph
from simulation import skill_policy

OUTPUT = paths.SIMULATION_DIR / "usb_cycle/policy/current"
HARDWARE = tool_frames.HARDWARE
SCHEMA = "usb_graph_policy_package_v1"


def _hash(path: Path) -> str:
    """Hash exact artifact bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rigid_transform(value: object) -> bool:
    """Require a finite SE(3) transform instead of accepting a filled field."""
    try:
        matrix = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return False
    return bool(
        matrix.shape == (4, 4)
        and np.isfinite(matrix).all()
        and np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-7)
        and np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5)
        and np.isclose(np.linalg.det(matrix[:3, :3]), 1.0, atol=1e-5)
    )


def _entrypoint_available(value: object) -> bool:
    """Check that a configured backend class can be imported."""
    if not isinstance(value, str) or "." not in value:
        return False
    module_name, _, attribute = value.rpartition(".")
    try:
        module = importlib.import_module(module_name)
    except (ImportError, OSError):
        return False
    return callable(getattr(module, attribute, None))


CONTACT_MEASUREMENTS = (
    "normal_force_vs_gripper_command",
    "jaw_aperture_vs_command",
    "slip_force_measurement",
    "insert_extract_force_displacement",
)


def _simulation_contact_alignment(measurements: object) -> bool:
    """Check that the recorded contact profile matches the reference scene."""
    if not isinstance(measurements, abc.Mapping):
        return False
    alignment = measurements.get("simulation_alignment")
    if (
        not isinstance(alignment, abc.Mapping)
        or alignment.get("status") != "simulation_only"
    ):
        return False
    scene = alignment.get("scene")
    digest = alignment.get("scene_sha256")
    if (
        not isinstance(scene, str)
        or not isinstance(digest, str)
        or not scene
        or Path(scene).is_absolute()
    ):
        return False
    path = paths.REPO_ROOT / scene
    return path.is_file() and _hash(path) == digest


def hardware_gaps(config: dict[str, Any]) -> list[dict[str, str]]:
    """Report missing real inputs without importing SDKs or opening devices.

    Args:
        config: Measured hardware configuration, or the existing template.

    Returns:
        Deployment blockers identified by stable codes and descriptions.
    """
    gaps = []
    backend = config.get("real_backend")
    if not isinstance(backend, abc.Mapping) or not _entrypoint_available(
        backend.get("entrypoint")
    ):
        gaps.append(
            {
                "code": "real_task_backend_missing",
                "detail": (
                    "No importable real TaskBackend is configured. The MuJoCo "
                    "backend alone cannot execute a measured-state transfer."
                ),
            }
        )
    else:
        if backend.get("validated") is not True:
            gaps.append(
                {
                    "code": "real_backend_unvalidated",
                    "detail": (
                        "A real backend is configured but has not completed a "
                        "physical trial. Replay, live lamp/force checks, "
                        "and measured arm feedback still require hardware "
                        "validation."
                    ),
                }
            )
        reference = backend.get("reference")
        if (
            not isinstance(reference, str)
            or not (paths.REPO_ROOT / reference).is_file()
        ):
            gaps.append(
                {
                    "code": "real_backend_reference_missing",
                    "detail": (
                        "The configured real backend reference trajectory is "
                        "missing."
                    ),
                }
            )
        if backend.get("allow_unverified_output") is not True:
            gaps.append(
                {
                    "code": "real_output_verification_missing",
                    "detail": (
                        "The backend can replay the transfer but cannot "
                        "verify the released USB at the output slot without a "
                        "live object-pose source. It therefore stops before "
                        "reporting success."
                    ),
                }
            )
        if backend.get("initial_detector") != "empty":
            gaps.append(
                {
                    "code": "reference_replay_unsupported_state",
                    "detail": (
                        "The reference starts from an empty detector and "
                        "picks the source USB first."
                    ),
                }
            )
        gaps.append(
            {
                "code": "reference_replay_scene_dependency",
                "detail": (
                    "The real backend replays one recorded successful cycle at "
                    "the configured slot. It does not register live tray, "
                    "USB, slot, or inventory poses, so a changed scene still "
                    "requires a matching reference or live perception."
                ),
            }
        )
    if config.get("hardware_control_authorized") is not True:
        gaps.append(
            {
                "code": "hardware_control_disabled",
                "detail": (
                    "This configuration authorizes read-only access. Motion, "
                    "gripper control and tool switching are not authorized."
                ),
            }
        )
    calibration = config.get("calibration_sources")
    if (
        calibration
        and not calibration["source_acceptance"]["physical_real2sim_acceptance"]
    ):
        gaps.append(
            {
                "code": "supplied_calibration_acceptance_pending",
                "detail": (
                    "Supplied calibration parameters are loaded. The source "
                    "file still reports physical_real2sim_acceptance=false."
                ),
            }
        )
    for role in ("source_arm", "destination_arm"):
        arm = config.get("arms", {}).get(role, {})
        fields = []
        if not isinstance(arm.get("ip"), str) or not arm["ip"].strip():
            fields.append("ip")
        if (
            not isinstance(arm.get("port"), int)
            or isinstance(arm.get("port"), bool)
            or not 1 <= arm["port"] <= 65535
        ):
            fields.append("port")
        for name in (
            "T_world_real_base",
            "T_real_flange_recorded_tcp",
            "T_real_flange_grasp_tcp",
            "T_real_flange_controller_tcp",
        ):
            if not _rigid_transform(arm.get(name)):
                fields.append(name)
        expected_tool = arm.get("tool_frame_name")
        if not isinstance(expected_tool, str) or not expected_tool.strip():
            fields.append("tool_frame_name")
        elif arm.get("active_tool_frame_name") != expected_tool:
            gaps.append(
                {
                    "code": f"{role}_tool_frame_not_active",
                    "detail": (
                        f"Expected {expected_tool!r}; controller reports "
                        f"{arm.get('active_tool_frame_name')!r}. No switch "
                        "has been performed."
                    ),
                }
            )
        for name in ("gripper_open_command", "gripper_close_command"):
            command = arm.get(name)
            if (
                isinstance(command, bool)
                or not isinstance(command, (int, float))
                or not math.isfinite(command)
            ):
                fields.append(name)
        if fields:
            gaps.append(
                {
                    "code": f"{role}_configuration",
                    "detail": "Missing or invalid measured fields: "
                    + ", ".join(fields),
                }
            )
        provenance = arm.get("gripper_command_provenance")
        if (
            not isinstance(provenance, abc.Mapping)
            or provenance.get("measured_on_this_workcell") is not True
        ):
            gaps.append(
                {
                    "code": f"{role}_gripper_command_unverified",
                    "detail": (
                        "Gripper commands are reference values; grasp "
                        "and release have not been checked on this workcell."
                    ),
                }
            )
    perception = config.get("perception", {})
    if not _rigid_transform(perception.get("T_world_head_camera")):
        gaps.append(
            {
                "code": "task_camera_calibration",
                "detail": (
                    "The relocated task camera needs measured intrinsics and "
                    "extrinsics. Host-connected cameras are excluded."
                ),
            }
        )
    cameras = perception.get("cameras")
    if (
        not isinstance(cameras, abc.Mapping)
        or "head" not in cameras
        or not {"source_wrist", "destination_wrist"}.issubset(cameras)
    ):
        gaps.append(
            {
                "code": "task_camera_configuration",
                "detail": (
                    "Live task capture needs head, source-wrist and "
                    "destination-wrist RealSense serials."
                ),
            }
        )
    pose_stream = perception.get("usb_pose_stream")
    if not pose_stream:
        gaps.append(
            {
                "code": "live_scene_observation",
                "detail": (
                    "No live task-camera USB/slot/inventory observation source "
                    "is configured."
                ),
            }
        )
    elif (
        not isinstance(pose_stream, abc.Mapping)
        or pose_stream.get("service_verified") is not True
    ):
        gaps.append(
            {
                "code": "usb_pose_service_unverified",
                "detail": (
                    "A USB pose service URL is configured but has not produced "
                    "a verified live pose. Camera capture alone cannot provide "
                    "USB, tray, or slot registration."
                ),
            }
        )
    measurements = config.get("contact_measurements") or {}
    hardware_contact = not any(
        measurements.get(name) is None for name in CONTACT_MEASUREMENTS
    )
    simulation_contact = _simulation_contact_alignment(measurements)
    if not hardware_contact and not simulation_contact:
        gaps.append(
            {
                "code": "contact_measurements",
                "detail": (
                    "No verified simulation contact alignment or hardware "
                    "contact measurement is recorded."
                ),
            }
        )
    return gaps


def export(directory: Path, output: Path) -> dict[str, Any]:
    """Export graph, bounded parameters and provenance rather than a trajectory.

    Args:
        directory: Evaluated graph revision with its feedback checkpoint.
        output: Empty destination for the frozen policy.

    Returns:
        Manifest describing simulation coverage and deployment blockers.

    Raises:
        ValueError: Inputs changed after evaluation or no case was evaluated.
        FileExistsError: The output directory is occupied.
    """
    state = json.loads((directory / "state.json").read_text())
    if (
        state.get("schema") != rehearse_graph.SCHEMA
        or state["input_sha256"] != task_graph.source_hashes()
    ):
        raise ValueError("Source inputs changed; rehearse the revised policy")
    if not state["results"]:
        raise ValueError("Evaluate at least one case before exporting a draft")
    if (
        state["workflow_sha256"] != _hash(directory / "workflow.json")
        or state["skill_policy_sha256"]
        != skill_policy.load(directory / "skill_policy.json").digest()
    ):
        raise ValueError("Frozen rehearsal graph or skill parameters changed")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Choose an empty policy output directory")
    output.mkdir(parents=True, exist_ok=True)
    for name in ("workflow.json", "skill_policy.json"):
        (output / name).write_bytes((directory / name).read_bytes())
    summary = rehearse_graph.summarize(state)
    manifest = {
        "schema": SCHEMA,
        "kind": "executable_task_graph",
        "files": {
            name: _hash(output / name)
            for name in ("workflow.json", "skill_policy.json")
        },
        "runtime": state["runtime"],
        "backend_contract": "common.task_graph.TaskBackend.perform",
        "required_tools": [f"usb.{name}" for name in task_graph.STAGES],
        "backend": {
            "simulation": "simulation.gap_cycle.MujocoBackend",
            "real": None,
            "planning_pose_source": "simulator_ground_truth",
        },
        "source_sha256": state["input_sha256"],
        "rehearsal": {
            "source_directory": str(directory.resolve()),
            "state_sha256": _hash(directory / "state.json"),
            **summary,
        },
        "deployment_status": "blocked",
        "real_hardware_validated": False,
        "hardware_commands_sent": 0,
        "notes": (
            "Changing backends preserves the graph tool contract. This "
            "package requires matching skill implementations and measured "
            "real observations. It does not contain a real robot driver."
        ),
    }
    rehearse_graph.save(output / "manifest.json", manifest)
    return manifest


def check(directory: Path, config: Path) -> dict[str, Any]:
    """Check package integrity and report the current deployment capability."""
    hardware = json.loads(config.read_text())
    if hardware.get("online_backend"):
        from sim2real import real_runtime  # noqa: PLC0415

        result = real_runtime.check(
            directory, config, real_runtime.deployment_path(config)
        )
        return {
            **result,
            "hardware_ready": result["ready_to_execute"],
            "blockers": [
                {"code": "online_deployment", "detail": detail}
                for detail in result["blockers"]
            ],
        }
    manifest = json.loads((directory / "manifest.json").read_text())
    expected = {"workflow.json", "skill_policy.json"}
    if (
        manifest.get("schema") != SCHEMA
        or set(manifest.get("files", {})) != expected
    ):
        raise ValueError("Invalid graph policy package")
    integrity = all(
        _hash(directory / name) == digest
        for name, digest in manifest["files"].items()
    )
    current_sources = task_graph.source_hashes() == manifest["source_sha256"]
    hardware = json.loads(config.read_text())
    contact = hardware.get("contact_measurements") or {}
    hardware_contact = not any(
        contact.get(name) is None for name in CONTACT_MEASUREMENTS
    )
    simulation_contact = _simulation_contact_alignment(contact)
    if hardware_contact:
        contact_mode = "hardware"
    elif simulation_contact:
        contact_mode = "simulation"
    else:
        contact_mode = "missing"
    gaps = hardware_gaps(hardware)
    if hardware.get("tool_alignment"):
        try:
            tool_frames.controller_transforms(config)
        except (KeyError, OSError, TypeError, ValueError) as error:
            gaps.append(
                {
                    "code": "controller_tool_evidence",
                    "detail": str(error),
                }
            )
    if not integrity:
        gaps.append(
            {
                "code": "package_integrity",
                "detail": "The exported graph or skill parameters changed.",
            }
        )
    if not current_sources:
        gaps.append(
            {
                "code": "source_inputs_changed",
                "detail": "Local code/assets differ from the rehearsed policy.",
            }
        )
    if not manifest["rehearsal"]["simulation_release_passed"]:
        gaps.append(
            {
                "code": "simulation_coverage_incomplete",
                "detail": (
                    "This graph revision has not passed all training, held-out "
                    "and independent 12-slot batch cases."
                ),
            }
        )
    return {
        "schema": SCHEMA,
        "package": str(directory.resolve()),
        "hardware_configuration": str(config.resolve()),
        "supplied_calibration": hardware.get("calibration_sources"),
        "controller_tools": {
            role: {
                key: hardware["arms"][role].get(key)
                for key in (
                    "ip",
                    "model_arm",
                    "tool_frame_name",
                    "active_tool_frame_name",
                    "active_tool_matches_expected",
                )
            }
            for role in ("source_arm", "destination_arm")
        },
        "integrity_passed": integrity,
        "current_sources_match": current_sources,
        "simulation_release_passed": manifest["rehearsal"][
            "simulation_release_passed"
        ],
        "contact_alignment": {
            "mode": contact_mode,
            "simulation_alignment_verified": simulation_contact,
            "hardware_measurements_present": hardware_contact,
        },
        "hardware_ready": not gaps,
        "blockers": gaps,
        "devices_opened": 0,
        "hardware_commands_sent": 0,
    }


def main(argv: abc.Sequence[str] | None = None) -> int:
    """Export or check a policy without connecting to hardware."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "check"))
    parser.add_argument("--directory", type=Path, default=rehearse_graph.OUTPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--config", type=Path, default=HARDWARE)
    args = parser.parse_args(argv)
    try:
        if args.action == "export":
            result = export(args.directory.resolve(), args.output.resolve())
        else:
            result = check(args.output.resolve(), args.config)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Policy packaging failed: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if args.action == "export" or result["hardware_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
