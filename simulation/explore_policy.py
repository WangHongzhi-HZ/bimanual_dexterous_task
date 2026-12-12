"""Search bounded USB skills and freeze a physically validated policy."""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any
from typing import TextIO

import numpy as np

from common import paths
from common import task_graph
from simulation import gap_cycle
from simulation import randomized_cycle
from simulation import skill_policy
from simulation import usb_cycle

CONFIG = paths.CONFIGS_DIR / "gap_usb_cycle/exploration.json"
OUTPUT = paths.SIMULATION_DIR / "usb_cycle/exploration/current"
SCHEMA = "usb_skill_exploration_v1"


def _save(path: Path, document: dict[str, Any]) -> None:
    """Commit a checkpoint atomically, keeping the previous file on failure."""
    temporary = path.with_suffix(".tmp")
    try:
        with temporary.open("w") as stream:
            json.dump(document, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _hash(path: Path) -> str:
    """Identify an input by its actual bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_study(args: argparse.Namespace) -> dict[str, Any]:
    """Freeze candidates, independent scene splits and executable inputs."""
    config = json.loads(args.config.read_text())
    if config["version"] != 1:
        raise ValueError("Unsupported exploration configuration version")
    count = (args.candidates
             if args.candidates is not None else config["candidate_count"])
    seed = (args.search_seed
            if args.search_seed is not None else config["search_seed"])
    if (isinstance(count, bool) or not isinstance(count, int) or
            not 2 <= count <= 64 or isinstance(seed, bool) or
            not isinstance(seed, int) or seed < 0):
        raise ValueError("Use 2..64 candidates and a nonnegative search seed")
    bounds = config["search_bounds"]
    if set(bounds) != set(skill_policy.BOUNDS):
        raise ValueError(
            "Search bounds must name exactly the four skill fields")
    for name, allowed in skill_policy.BOUNDS.items():
        values = np.asarray(bounds[name], dtype=float)
        if (values.shape != (2,) or not np.isfinite(values).all() or
                not allowed[0] <= values[0] <= values[1] <= allowed[1]):
            raise ValueError(f"Unsupported search bounds for {name}")
    rng = np.random.default_rng(seed)
    policies = [{
        "id": "baseline",
        **skill_policy.SkillPolicy().document(),
    }]
    for index in range(1, count):
        parameters = {
            name: float(rng.uniform(*bounds[name]))
            for name in skill_policy.BOUNDS
        }
        policy = skill_policy.SkillPolicy(**parameters)
        policies.append({"id": f"candidate_{index:03d}", **policy.document()})
    training = config["training_cases"]
    heldout = config["heldout_cases"]
    batch = config["batch_case"]
    if len(training) < 2 or len(heldout) < 2:
        raise ValueError("Use at least two training and two held-out cases")
    seen_seeds, seen_names = set(), set()
    scenes = {}
    for case in [*training, *heldout, batch]:
        if set(case) != {
                "name", "seed", "left_count", "initial_detector", "lighting"
        } or not re.fullmatch(r"[a-zA-Z0-9_]+", case["name"]):
            raise ValueError("Invalid exploration case fields or name")
        if (case["seed"] in seen_seeds or case["name"] in seen_names):
            raise ValueError(
                "Training, held-out and batch cases must be disjoint")
        seen_seeds.add(case["seed"])
        seen_names.add(case["name"])
        episode = randomized_cycle.sample_episode(case["seed"],
                                                  args.randomization_config,
                                                  case["initial_detector"],
                                                  case["left_count"],
                                                  case["lighting"])
        pending = [
            item for item in episode.placements if item["fixture"] != "output"
        ]
        if not pending:
            raise ValueError("An exploration case must require a real transfer")
        scenes[case["name"]] = {
            "pending_usb": len(pending),
            "initial_placements": episode.placements,
            "tray_delta": episode.tray_delta,
            "lighting": episode.lighting,
        }
    if batch["left_count"] != 12 or batch["initial_detector"] != "empty":
        raise ValueError("The final batch must exercise all 12 source slots")
    inputs = [
        gap_cycle.WORKFLOW,
        args.config.resolve(),
        args.randomization_config.resolve(),
        usb_cycle.OUT / "model.xml",
        paths.REPO_ROOT / "configs/usb_cycle_protocol.json",
        paths.REPO_ROOT / "configs/visual_cycle_protocol.json",
        paths.REPO_ROOT / "replay/20261118_143128/model_calibrated.xml",
        paths.REPO_ROOT / "replay/20261118_143128/reference.npz",
        paths.REPO_ROOT /
        "replay/dataset_layout/right_000689/layout_report.json",
    ]
    for package in ("common", "assets", "kinematics", "perception",
                    "calibration", "replay", "simulation", "evaluation",
                    "sim2real"):
        inputs.extend(sorted((paths.REPO_ROOT / package).glob("*.py")))
    original_assets = paths.REPO_ROOT / "COPY_MANIFEST.json"
    inputs.append(original_assets)
    for item in json.loads(original_assets.read_text())["files"]:
        asset = paths.REPO_ROOT / item["path"]
        if _hash(asset) != item["sha256"]:
            raise ValueError(f"Original copied asset changed: {item['path']}")
        inputs.append(asset)
    profile = paths.SIMULATION_DIR / "usb_cycle/visual_loop/profile.json"
    inputs.append(profile)
    for filename in json.loads(profile.read_text())["reference_images"]:
        inputs.append(paths.REPO_ROOT / filename)
    return {
        "schema":
            SCHEMA,
        "method":
            "seeded bounded random search with a baseline control",
        "search_seed":
            seed,
        "policies":
            policies,
        "training_cases":
            training,
        "heldout_cases":
            heldout,
        "batch_case":
            batch,
        "sampled_scenes":
            scenes,
        "randomization_config":
            str(args.randomization_config.resolve()),
        "randomization_snapshot":
            json.loads(args.randomization_config.read_text()),
        "runtime":
            gap_cycle.runtime_info(),
        "input_sha256": {
            str(path.resolve()): _hash(path) for path in inputs
        },
        "protected_constraints": {
            "total_usb": 12,
            "paired_slot_identity": True,
            "fresh_visual_handoff": True,
            "shared_workspace_interlock": True,
            "acceptance_thresholds_changed": False,
            "payload_pose_forcing": False,
        },
        "real_hardware_validated":
            False,
    }


def _command(
    command: list[str],
    output: TextIO,
    cancelled: threading.Event,
    timeout: float,
) -> int:
    """Run one isolated simulator process with bounded cancellation latency."""
    environment = {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    with subprocess.Popen(
            command,
            cwd=paths.REPO_ROOT,
            env=environment,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
    ) as process:
        deadline = time.monotonic() + timeout
        try:
            while process.poll() is None:
                if cancelled.is_set():
                    raise InterruptedError("Exploration was interrupted")
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Trial exceeded {timeout:.0f} seconds")
                with contextlib.suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=0.5)
            return process.returncode
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def _evaluate(
    policy: dict[str, Any],
    case: dict[str, Any],
    stage: str,
    study: dict[str, Any],
    cancelled: threading.Event,
    timeout: float,
    retained: Path | None = None,
) -> dict[str, Any]:
    """Execute and audit one candidate, cleaning its temporary artifacts."""
    identity = f"{stage}/{policy['id']}/{case['name']}"
    parameters = skill_policy.SkillPolicy(**policy["parameters"])
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="bdt-explore-") as temporary:
        scratch = Path(temporary)
        policy_path = scratch / "policy.json"
        policy_path.write_text(json.dumps(parameters.document()))
        directory = retained or scratch / "episode"
        command = [
            sys.executable,
            "-u",
            "-m",
            "simulation.gap_cycle",
            "run",
            "--seed",
            str(case["seed"]),
            "--left-count",
            str(case["left_count"]),
            "--initial-detector",
            case["initial_detector"],
            "--lighting",
            case["lighting"],
            "--randomization-config",
            study["randomization_config"],
            "--policy",
            str(policy_path),
            "--no-video",
            "--directory",
            str(directory),
        ]
        with tempfile.TemporaryFile(mode="w+t") as output:
            result = _command(command, output, cancelled, timeout)
            report_path = directory / "report.json"
            if not report_path.exists():
                output.seek(0)
                raise RuntimeError("Simulator produced no report: " +
                                   output.read()[-2000:])
            report = json.loads(report_path.read_text())
            if report.get("skill_policy_sha256") != parameters.digest():
                raise RuntimeError("Executed policy does not match candidate")
            audited = False
            audit_errors = []
            if result == 0 and report["success"]:
                audit_result = _command([
                    sys.executable, "-u", "-m", "simulation.gap_cycle", "audit",
                    "--directory",
                    str(directory)
                ], output, cancelled, timeout)
                audit_path = directory / "independent_batch_audit.json"
                if not audit_path.is_file():
                    raise RuntimeError("Independent audit produced no evidence")
                audit = json.loads(audit_path.read_text())
                audited = audit_result == 0 and audit["pass"]
                audit_errors = [
                    *audit["errors"],
                    *audit["shared_workspace_check"]["errors"],
                ]
            expected = study["sampled_scenes"][case["name"]]["pending_usb"]
            passed = bool(result == 0 and report["success"] and audited and
                          len(report["transfers"]) == expected and
                          report["total_usb"] == 12)
            final = report.get("final_inventory_check")
            outcome = {
                "trial_id":
                    identity,
                "stage":
                    stage,
                "candidate_id":
                    policy["id"],
                "policy_sha256":
                    parameters.digest(),
                "case":
                    case,
                "status":
                    "passed" if passed else "rejected",
                "passed":
                    passed,
                "simulation_seconds":
                    report["simulation_seconds"],
                "wall_seconds":
                    time.monotonic() - started,
                "completed_transfers":
                    len(report["transfers"]),
                "expected_transfers":
                    expected,
                "independent_audit_pass":
                    audited,
                "audit_errors":
                    audit_errors,
                "failure":
                    report["failure"],
                "last_phase":
                    report["last_phase"],
                "max_robot_contact_force_N":
                    report["max_robot_contact_force_N"],
                "max_final_position_error_mm": (max(
                    item["position_error_mm"] for item in final["measurements"])
                                                if final else None),
                "transferred_slots": [{
                    "usb_id": item["usb_id"],
                    "slot": item["slot"]
                } for item in report["transfers"]],
            }
        if retained is not None:
            # Keep provenance valid after the temporary policy file is removed.
            executed_policy = retained / "executed_policy.json"
            executed_policy.write_text(
                json.dumps(parameters.document(), indent=2) + "\n")
            report["gap_execution"]["skill_policy_path"] = str(executed_policy)
            _save(report_path, report)
        return outcome


def _phase(
    stage: str,
    policies: list[dict[str, Any]],
    cases: list[dict[str, Any]],
    study: dict[str, Any],
    results: dict[str, Any],
    args: argparse.Namespace,
    cancelled: threading.Event,
) -> None:
    """Evaluate missing trials, checkpointing each completed physical result."""
    jobs = [(policy, case)
            for policy in policies
            for case in cases
            if f"{stage}/{policy['id']}/{case['name']}" not in results]
    total = len(policies) * len(cases)
    completed = total - len(jobs)
    if not jobs:
        return
    with concurrent.futures.ThreadPoolExecutor(
            max_workers=args.workers) as pool:
        pending = {}
        for policy, case in jobs:
            future = pool.submit(_evaluate, policy, case, stage, study,
                                 cancelled, args.trial_timeout)
            pending[future] = policy, case
        heartbeat = time.monotonic()
        try:
            while pending:
                done, _ = concurrent.futures.wait(
                    pending,
                    timeout=1,
                    return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:
                    policy, case = pending.pop(future)
                    result = future.result()
                    results[result["trial_id"]] = result
                    _save(args.directory / "results.json", results)
                    completed += 1
                    print(
                        f"{stage} {completed}/{total}: {policy['id']} "
                        f"{case['name']} {result['status']}, "
                        f"{result['simulation_seconds']:.2f} sim s",
                        flush=True)
                if time.monotonic() - heartbeat >= 30:
                    print(
                        f"{stage}: {completed}/{total} completed; "
                        f"{min(len(pending), args.workers)} workers active",
                        flush=True)
                    heartbeat = time.monotonic()
        except BaseException:
            cancelled.set()
            for future in pending:
                future.cancel()
            raise


def _ranking(
    policies: list[dict[str, Any]],
    cases: list[dict[str, Any]],
    results: dict[str, Any],
) -> list[dict[str, Any]]:
    """Rank only fully successful training candidates by simulated task time."""
    ranking = []
    for policy in policies:
        trials = [
            results[f"training/{policy['id']}/{case['name']}"] for case in cases
        ]
        ranking.append({
            "candidate_id":
                policy["id"],
            "all_passed":
                all(item["passed"] for item in trials),
            "passed_cases":
                sum(item["passed"] for item in trials),
            "case_count":
                len(cases),
            "mean_simulation_seconds":
                float(np.mean([item["simulation_seconds"] for item in trials])),
        })
    return sorted(ranking,
                  key=lambda item:
                  (not item["all_passed"], -item["passed_cases"], item[
                      "mean_simulation_seconds"], item["candidate_id"]))


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Search, evaluate a frozen winner and publish only after batch acceptance.

    Args:
        args: Validated exploration command options.

    Returns:
        Checkpointed study summary with explicit acceptance status.

    Raises:
        ValueError: Resume inputs differ from the frozen study.
        FileExistsError: The output directory is not an owned study.
    """
    study = _build_study(args)
    args.directory = args.directory.resolve()
    manifest = args.directory / "study.json"
    if args.directory.exists() and any(args.directory.iterdir()):
        if not args.resume or not manifest.is_file():
            raise FileExistsError(
                "Use an empty exploration directory, or --resume its study")
        if json.loads(manifest.read_text()) != study:
            raise ValueError(
                "Frozen study inputs changed; start a new directory")
    else:
        args.directory.mkdir(parents=True, exist_ok=True)
        _save(manifest, study)
    results_path = args.directory / "results.json"
    results = json.loads(
        results_path.read_text()) if results_path.exists() else {}
    summary_path = args.directory / "summary.json"
    selected_path = args.directory / "selected_policy.json"
    summary = {
        "schema": SCHEMA,
        "status": "training",
        "success": False,
        "method": study["method"],
        "real_hardware_validated": False,
        "study_sha256": _hash(manifest),
    }
    _save(summary_path, summary)
    cancelled = threading.Event()
    try:
        _phase("training", study["policies"], study["training_cases"], study,
               results, args, cancelled)
        ranking = _ranking(study["policies"], study["training_cases"], results)
        summary["training_ranking"] = ranking
        feasible = [row for row in ranking if row["all_passed"]]
        if not feasible:
            summary["status"] = "no_feasible_training_policy"
            _save(summary_path, summary)
            return summary
        winner_id = feasible[0]["candidate_id"]
        winner = next(
            item for item in study["policies"] if item["id"] == winner_id)
        summary.update(status="heldout", frozen_winner=winner)
        original = next(
            row for row in ranking if row["candidate_id"] == "baseline")
        summary["training_time_reduction_percent"] = (
            100 * (1 - feasible[0]["mean_simulation_seconds"] /
                   original["mean_simulation_seconds"])
            if original["all_passed"] else None)
        _save(summary_path, summary)
        controls = [
            item for item in study["policies"]
            if item["id"] in ("baseline", winner_id)
        ]
        _phase("heldout", controls, study["heldout_cases"], study, results,
               args, cancelled)
        heldout = [
            results[f"heldout/{winner_id}/{case['name']}"]
            for case in study["heldout_cases"]
        ]
        baseline = [
            results[f"heldout/baseline/{case['name']}"]
            for case in study["heldout_cases"]
        ]
        summary["heldout"] = {
            "winner_passed":
                sum(item["passed"] for item in heldout),
            "baseline_passed":
                sum(item["passed"] for item in baseline),
            "case_count":
                len(heldout),
            "winner_mean_simulation_seconds":
                float(np.mean([item["simulation_seconds"] for item in heldout])
                     ),
            "baseline_mean_simulation_seconds":
                float(np.mean([item["simulation_seconds"] for item in baseline])
                     ),
        }
        summary["heldout"]["time_reduction_percent"] = (
            100 *
            (1 - summary["heldout"]["winner_mean_simulation_seconds"] /
             summary["heldout"]["baseline_mean_simulation_seconds"]) if all(
                 item["passed"] for item in baseline) else None)
        if not all(item["passed"] for item in heldout):
            summary["status"] = "heldout_rejected"
            _save(summary_path, summary)
            return summary
        if (all(item["passed"] for item in baseline) and
                summary["heldout"]["winner_mean_simulation_seconds"]
                > summary["heldout"]["baseline_mean_simulation_seconds"] +
                0.02):
            summary["status"] = "heldout_time_regression"
            _save(summary_path, summary)
            return summary
        summary["status"] = "batch_acceptance"
        _save(summary_path, summary)
        batch = study["batch_case"]
        key = f"batch/{winner_id}/{batch['name']}"
        retained = args.directory / "best_episode"
        if key not in results:
            if retained.exists() and any(retained.iterdir()):
                prior = retained / "report.json"
                if not prior.is_file():
                    raise FileExistsError(
                        "Incomplete batch output has no verifiable report")
                document = json.loads(prior.read_text())
                if (document.get("skill_policy_sha256")
                        != skill_policy.SkillPolicy(
                            **winner["parameters"]).digest() or
                        document.get("seed") != batch["seed"]):
                    raise FileExistsError("Batch output does not match study")
                shutil.rmtree(retained)
            print(f"batch: frozen {winner_id}, all 12 source slots", flush=True)
            results[key] = _evaluate(winner, batch, "batch", study, cancelled,
                                     args.trial_timeout, retained)
            _save(results_path, results)
        summary["batch"] = results[key]
        if results[key]["passed"]:
            from evaluation import audit_randomized_cycle

            if not retained.is_dir() or not (retained /
                                             "report.json").is_file():
                raise FileNotFoundError("Retained batch evidence is missing")
            if not audit_randomized_cycle.audit(retained)["pass"]:
                raise RuntimeError("Retained batch failed independent reaudit")
            policy = skill_policy.SkillPolicy(**winner["parameters"])
            document = policy.document()
            document["provenance"] = {
                "study_sha256": _hash(manifest),
                "candidate_id": winner_id,
                "heldout_passed": True,
                "all_12_slots_passed": True,
                "simulation_only": True,
                "real_hardware_validated": False,
            }
            _save(selected_path, document)
            summary.update(status="accepted",
                           success=True,
                           selected_policy=str(selected_path),
                           selected_policy_sha256=policy.digest(),
                           replay_directory=str(retained))
        else:
            summary["status"] = "batch_rejected"
        _save(summary_path, summary)
    except BaseException as error:
        cancelled.set()
        summary.update(status="interrupted" if isinstance(
            error, (KeyboardInterrupt, InterruptedError)) else "error",
                       error=f"{type(error).__name__}: {error}")
        _save(summary_path, summary)
        raise
    return summary


def main() -> int:
    """Validate, execute, report or replay a physical exploration study."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "run", "report", "view"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--directory", type=Path, default=OUTPUT)
    parser.add_argument("--randomization-config",
                        type=Path,
                        default=randomized_cycle.CONFIG)
    parser.add_argument("--candidates", type=int)
    parser.add_argument("--search-seed", type=int)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--trial-timeout", type=float, default=1800)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--camera",
                        default="free",
                        choices=("free", "head", "source-wrist",
                                 "destination-wrist"))
    args = parser.parse_args()
    if (not 1 <= args.workers <= 4 or not math.isfinite(args.trial_timeout) or
            args.trial_timeout <= 0):
        parser.error("Use 1..4 workers and a positive trial timeout")
    try:
        if args.action == "check":
            study = _build_study(args)
            result = {
                "schema":
                    study["schema"],
                "candidate_count":
                    len(study["policies"]),
                "training_trials":
                    len(study["policies"]) * len(study["training_cases"]),
                "heldout_case_count":
                    len(study["heldout_cases"]),
                "batch_usb_count":
                    12,
                "policies":
                    study["policies"],
                "sampled_scenes":
                    study["sampled_scenes"],
                "protected_constraints":
                    study["protected_constraints"],
                "graph_findings":
                    gap_cycle.validate_graph(gap_cycle.WORKFLOW,
                                             task_graph.TaskConnector()),
            }
        elif args.action == "run":
            result = run(args)
        else:
            result = json.loads((args.directory / "summary.json").read_text())
            if args.action == "view":
                usb_cycle.playback(args.directory / "best_episode", "gpu",
                                   args.camera, 1.0, True)
                return 0
            records_path = args.directory / "results.json"
            records = (list(json.loads(records_path.read_text()).values())
                       if records_path.exists() else [])
            result["completed_trials"] = len(records)
            result["trial_progress"] = {
                stage: {
                    "completed":
                        sum(row["stage"] == stage
                            for row in records),
                    "passed":
                        sum(row["stage"] == stage and row["passed"]
                            for row in records),
                } for stage in ("training", "heldout", "batch")
            }
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if args.action != "run" or result["success"] else 1
    except (OSError, ValueError, RuntimeError, TimeoutError) as error:
        parser.exit(1, f"Exploration failed: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Exploration interrupted; use --resume to continue.\n")


if __name__ == "__main__":
    raise SystemExit(main())
