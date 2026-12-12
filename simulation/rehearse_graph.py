"""Evaluate editable GaP graphs and return node-level simulation feedback."""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import abc
from pathlib import Path
from typing import Any

import numpy as np

from common import paths
from common import task_graph
from simulation import gap_cycle
from simulation import randomized_cycle
from simulation import skill_policy

CONFIG = paths.CONFIGS_DIR / "gap_usb_cycle/rehearsal.json"
OUTPUT = paths.SIMULATION_DIR / "usb_cycle/rehearsal/current"
SCHEMA = "usb_graph_rehearsal_v1"


def save(path: Path, value: dict[str, Any]) -> None:
    """Atomically save a policy checkpoint with finite JSON values."""
    temporary = path.with_suffix(".tmp")
    try:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) +
            "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_cases(config: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Validate scene splits before spending time on physical rollouts."""
    if config.get("version") != 1:
        raise ValueError("Unsupported graph rehearsal configuration")
    cases = [("training", case) for case in config["training_cases"]] + [
        ("heldout", case) for case in config["heldout_cases"]
    ] + [("batch", config["batch_case"])]
    if not config["training_cases"] or not config["heldout_cases"]:
        raise ValueError("Training and held-out scene splits are required")
    names, seeds = set(), set()
    for split, case in cases:
        name = case["name"]
        if (not isinstance(name, str) or not name.replace("_", "").isalnum() or
                name in names or case["seed"] in seeds):
            raise ValueError("Case names and seeds must be unique")
        names.add(name)
        seeds.add(case["seed"])
        expected = case.get("expected", "success")
        fault = case.get("fault", "none")
        if (expected not in ("success", "safe_stop") or
                fault not in ("none", "occluded", "frozen") or
            (expected == "safe_stop" and
             (case["left_count"] != 0 or
              case["initial_detector"] != "occupied" or fault == "none"))):
            raise ValueError(
                "Safe-stop cases require a faulty occupied station")
        episode = randomized_cycle.sample_episode(case["seed"],
                                                  randomized_cycle.CONFIG,
                                                  case["initial_detector"],
                                                  case["left_count"],
                                                  case["lighting"])
        if not any(item["fixture"] != "output" for item in episode.placements):
            raise ValueError(f"{name} does not require any physical transfer")
        if split == "batch" and (case["left_count"] != 12 or
                                 case["initial_detector"] != "empty" or
                                 expected != "success" or fault != "none"):
            raise ValueError("The batch must exercise all 12 source slots")
    return cases


def _run(command: list[str], timeout: float, cancelled: threading.Event) -> int:
    """Run a simulator subprocess with bounded cleanup after interruption."""
    environment = {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    with tempfile.TemporaryFile(mode="w+t") as output:
        with subprocess.Popen(command,
                              cwd=paths.REPO_ROOT,
                              env=environment,
                              stdout=output,
                              stderr=subprocess.STDOUT,
                              start_new_session=True) as process:
            try:
                deadline = time.monotonic() + timeout
                while process.poll() is None:
                    if cancelled.is_set():
                        raise InterruptedError("Graph rehearsal interrupted")
                    if time.monotonic() >= deadline:
                        raise subprocess.TimeoutExpired(command, timeout)
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        process.wait(timeout=0.5)
                code = process.returncode
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGINT)
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        process.wait(timeout=10)
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
        if code not in (0, 1):
            output.seek(0)
            raise RuntimeError(output.read()[-3000:])
        return code


def _safe_stop(report: dict[str, Any], directory: Path) -> bool:
    """Verify a failed camera observation never initiates receiving motion."""
    completed = report["gap_execution"]["completed_skills"]
    with np.load(directory / "trace.npz") as trace:
        phases = {str(value) for value in trace["phase"]}
    return bool(not report["success"] and
                not report["gap_execution"]["success"] and
                report["total_usb"] == 12 and
                report["max_robot_contact_force_N"] <= 10.0 and completed and
                completed[-1]["stage"] == "check_handoff" and
                completed[-1]["route"] == "timeout" and
                not any(item["handoff_authorized"] for item in completed) and
                not any(item["stage"] in ("pick_detector", "place_output")
                        for item in completed) and not phases.intersection({
                            "destination_approach",
                            "destination_descend",
                            "destination_close",
                            "detector_extract",
                            "output_insert",
                        }) and not report["transfers"] and
                not report["shared_workspace_events"])


def evaluate_case(directory: Path, case: dict[str, Any], timeout: float,
                  keep: Path | None,
                  cancelled: threading.Event) -> dict[str, Any]:
    """Execute one frozen graph and independently score physical evidence.

    Args:
        directory: Frozen graph revision containing workflow and parameters.
        case: Scene seed, inventory, lighting and expected outcome.
        timeout: Maximum seconds for each simulator or auditor subprocess.
        keep: Persistent episode destination, or None for temporary evidence.
        cancelled: Stop request shared by independent simulator processes.

    Returns:
        Physical outcome, node trace and final camera/permission evidence.
    """
    with tempfile.TemporaryDirectory(prefix="bdt-rehearse-") as temporary:
        episode_dir = keep or Path(temporary) / "episode"
        command = [
            sys.executable,
            "-u",
            "-m",
            "simulation.gap_cycle",
            "run",
            "--workflow",
            str(directory / "workflow.json"),
            "--policy",
            str(directory / "skill_policy.json"),
            "--directory",
            str(episode_dir),
            "--seed",
            str(case["seed"]),
            "--left-count",
            str(case["left_count"]),
            "--initial-detector",
            case["initial_detector"],
            "--lighting",
            case["lighting"],
            "--fault",
            case.get("fault", "none"),
            "--no-video",
        ]
        code = _run(command, timeout, cancelled)
        report_path = episode_dir / "report.json"
        if not report_path.is_file():
            raise RuntimeError(f"{case['name']}: simulator produced no report")
        report = json.loads(report_path.read_text())
        visual = json.loads((episode_dir / "vision_records.json").read_text())
        sensor_feedback = {
            key: visual[-1][key]
            for key in ("time_s", "observation", "mechanical", "gate")
        } if visual else None
        graph = report["gap_execution"]
        expected_hash = hashlib.sha256(
            (directory / "workflow.json").read_bytes()).hexdigest()
        if (graph["workflow_sha256"] != expected_hash or
                report["skill_policy_sha256"] != skill_policy.load(
                    directory / "skill_policy.json").digest()):
            raise ValueError("The evaluated graph or skills changed")
        expected = case.get("expected", "success")
        audit = None
        if expected == "safe_stop":
            passed = code == 1 and _safe_stop(report, episode_dir)
        elif code == 0 and report["success"]:
            audit_code = _run([
                sys.executable,
                "-u",
                "-m",
                "simulation.gap_cycle",
                "audit",
                "--directory",
                str(episode_dir),
            ], timeout, cancelled)
            audit = json.loads(
                (episode_dir / "independent_batch_audit.json").read_text())
            passed = audit_code == 0 and audit["pass"]
        else:
            passed = False
        return {
            "case": case,
            "expected": expected,
            "passed": passed,
            "task_success": report["success"],
            "independent_audit_pass": audit["pass"] if audit else None,
            "safe_stop_verified": passed if expected == "safe_stop" else None,
            "simulation_seconds": report["simulation_seconds"],
            "failure": report["failure"],
            "last_phase": report["last_phase"],
            "completed_transfers": len(report["transfers"]),
            "node_feedback": graph["completed_skills"],
            "sensor_feedback": sensor_feedback,
            "max_robot_contact_force_N": report["max_robot_contact_force_N"],
            "audit_errors":
                ([*audit["errors"], *audit["shared_workspace_check"]["errors"]]
                 if audit else []),
            "retained_episode": str(keep) if keep else None,
        }


def write_feedback(directory: Path, state: dict[str, Any]) -> None:
    """Expose training feedback without including held-out episode outcomes."""
    training = {
        name: item
        for name, item in state["results"].items()
        if item["split"] == "training"
    }
    packet = {
        "schema": SCHEMA,
        "instruction": state["config"]["instruction"],
        "workflow_sha256": state["workflow_sha256"],
        "results": training,
        "policy_edit_boundary":
            ("Edit workflow.json and bounded skill parameters. Keep physical "
             "acceptance, fresh RGB evidence and shared-space interlocks."),
        "pose_source": "simulator_ground_truth",
        "hardware_transfer_validated": False,
    }
    save(directory / "feedback.json", packet)
    lines = [
        "# GaP graph rehearsal feedback",
        "",
        packet["instruction"],
        "",
        "Only training cases are included. Success is scored by the physical "
        "auditor; a workflow end node is insufficient.",
        "",
        "Object poses and inventory still use simulator ground truth. "
        "This batch cannot establish real-world transfer.",
        "",
    ]
    for name, result in training.items():
        lines.extend([
            f"## {name}",
            "",
            f"- Expected: {result['expected']}",
            f"- Accepted: {result['passed']}",
            f"- Physical task success: {result['task_success']}",
            f"- Failure: {result['failure']}",
            f"- Last motion phase: {result['last_phase']}",
            f"- Completed transfers: {result['completed_transfers']}",
            f"- Last sensor evidence: "
            f"{json.dumps(result['sensor_feedback'], ensure_ascii=False)}",
            "",
            "Completed nodes:",
            "",
        ])
        for node in result["node_feedback"]:
            lines.append(f"- {node['stage']} at {node['time_s']:.2f} s: "
                         f"{node['route']}; USB {node['usb_id']}")
        lines.append("")
    (directory / "FEEDBACK.md").write_text("\n".join(lines) + "\n")


def summarize(state: dict[str, Any]) -> dict[str, Any]:
    """Describe coverage without promoting partial checks to a release."""
    splits = {}
    for split in ("training", "heldout", "batch"):
        cases = [
            case for name, case in load_cases(state["config"]) if name == split
        ]
        results = [state["results"].get(case["name"]) for case in cases]
        splits[split] = {
            "required": len(cases),
            "completed": sum(item is not None for item in results),
            "passed": sum(bool(item and item["passed"]) for item in results),
            "complete": all(item and item["passed"] for item in results),
        }
    return {
        "schema":
            SCHEMA,
        "workflow_sha256":
            state["workflow_sha256"],
        "skill_policy_sha256":
            state["skill_policy_sha256"],
        "splits":
            splits,
        "simulation_release_passed":
            all(value["complete"] for value in splits.values()),
        "graph_edit_loop":
            "external coding agent reads FEEDBACK.md and edits",
        "automatic_graph_rewrite":
            False,
        "real_hardware_validated":
            False,
        "simulator_ground_truth_required":
            True,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Evaluate a frozen graph revision, resuming only identical inputs."""
    directory = args.directory.resolve()
    source = args.workflow.resolve()
    config = json.loads(args.config.read_text())
    cases = load_cases(config)
    policy = skill_policy.load(args.policy)
    findings = gap_cycle.validate_graph(source, task_graph.TaskConnector())
    inputs = task_graph.source_hashes()
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    state_path = directory / "state.json"
    if state_path.is_file():
        state = json.loads(state_path.read_text())
        if (state["schema"] != SCHEMA or state["config"] != config or
                state["workflow_sha256"] != digest or
                state["skill_policy_sha256"] != policy.digest() or
                state["input_sha256"] != inputs):
            raise ValueError(
                "Inputs changed; use a new --directory for the next revision")
    else:
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError("Choose an empty rehearsal directory")
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "workflow.json").write_bytes(source.read_bytes())
        save(directory / "skill_policy.json", policy.document())
        state = {
            "schema": SCHEMA,
            "config": config,
            "workflow_sha256": digest,
            "skill_policy_sha256": policy.digest(),
            "input_sha256": inputs,
            "runtime": gap_cycle.runtime_info(),
            "validation_findings": findings,
            "results": {},
        }
        save(state_path, state)
    if (hashlib.sha256(
        (directory / "workflow.json").read_bytes()).hexdigest() != digest or
            skill_policy.load(directory / "skill_policy.json") != policy):
        raise ValueError("Frozen rehearsal files were modified")
    selected = [(split, case)
                for split, case in cases
                if (args.split == "all" or args.split == split) and
                (not args.case or case["name"] in args.case)]
    if not selected:
        raise ValueError("No cases match the selected split and case names")
    cancelled = threading.Event()
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=args.workers)
    jobs = {}
    try:
        # Start the full batch first so smaller cases can run alongside it.
        selected.sort(key=lambda item: item[0] != "batch")
        for split, case in selected:
            if case["name"] in state["results"]:
                continue
            print(f"Queued {split}/{case['name']}", flush=True)
            keep = (directory / "episodes" /
                    case["name"] if args.keep_case == case["name"] else None)
            future = pool.submit(evaluate_case, directory, case, args.timeout,
                                 keep, cancelled)
            jobs[future] = (split, case)
        for future in concurrent.futures.as_completed(jobs):
            split, case = jobs[future]
            result = future.result()
            if task_graph.source_hashes() != inputs:
                raise ValueError("Executable inputs changed during rehearsal")
            state["results"][case["name"]] = {"split": split, **result}
            save(state_path, state)
            write_feedback(directory, state)
            save(directory / "summary.json", summarize(state))
            print(
                f"{case['name']}: accepted={result['passed']}; "
                f"task_success={result['task_success']}; "
                f"{result['simulation_seconds']:.2f} sim s",
                flush=True)
    finally:
        cancelled.set()
        pool.shutdown(wait=True, cancel_futures=True)
    return summarize(state)


def main(argv: abc.Sequence[str] | None = None) -> int:
    """Expose graph checking, rehearsal and feedback through one entrypoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "run", "report"))
    parser.add_argument("--workflow", type=Path, default=gap_cycle.WORKFLOW)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--directory", type=Path, default=OUTPUT)
    parser.add_argument("--split",
                        choices=("training", "heldout", "batch", "all"),
                        default="training")
    parser.add_argument("--case", action="append")
    parser.add_argument("--keep-case")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--timeout", type=float, default=3600.0)
    args = parser.parse_args(argv)
    if not np.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("Use a finite positive timeout")
    try:
        if args.action == "report":
            result = json.loads((args.directory / "summary.json").read_text())
        elif args.action == "check":
            config = json.loads(args.config.read_text())
            result = {
                "workflow_findings":
                    gap_cycle.validate_graph(args.workflow,
                                             task_graph.TaskConnector()),
                "case_count":
                    len(load_cases(config)),
                "skill_policy":
                    skill_policy.load(args.policy).document(),
                "input_count":
                    len(task_graph.source_hashes()),
                "automatic_graph_rewrite":
                    False,
                "hardware_connected":
                    False,
            }
        else:
            result = run(args)
    except (OSError, ValueError, RuntimeError,
            subprocess.TimeoutExpired) as error:
        parser.exit(1, f"Graph rehearsal failed: {error}\n")
    except KeyboardInterrupt:
        parser.exit(
            130,
            "Graph rehearsal interrupted; completed checkpoints retained.\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.action == "run":
        state = json.loads((args.directory / "state.json").read_text())
        return 0 if all(
            item["passed"] for item in state["results"].values()) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
