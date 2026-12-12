"""Run the USB transfer graph with the official Graph-as-Policy executor."""

from __future__ import annotations

import argparse
import hashlib
import json
import secrets
import shutil
import time
from collections import abc
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from assets import viewer
from common import paths
from common import task_graph
from simulation import randomized_cycle
from simulation import shared_workspace
from simulation import skill_policy
from simulation import usb_cycle
from simulation import visual_cycle

WORKFLOW = paths.CONFIGS_DIR / "gap_usb_cycle/workflow.json"
OUTPUT = paths.SIMULATION_DIR / "usb_cycle/gap/current"
STAGES = task_graph.STAGES


class MujocoBackend:
    """Adapt physical MuJoCo skills to the shared task graph interface."""

    def __init__(self, env: visual_cycle.VisualCycleEnv) -> None:
        """Bind an already initialized simulation on its owner thread."""
        self.env = env
        self.slot = tuple(env.slot)
        self.relative: np.ndarray | None = None
        self.route = "continue"
        self._single_complete = False
        self._handoff_started: float | None = None

    def perform(self, stage: str) -> task_graph.SkillResult:
        """Execute one task skill using simulated sensing and dynamics.

        Args:
            stage: Tool selected by the shared graph runtime.

        Returns:
            Skill result, including explicit handoff wait/ready/timeout routes.
        """
        if stage != "observe" and tuple(self.env.slot) != self.slot:
            raise usb_cycle.TaskFailure(
                "The source slot changed during transfer")
        print(
            f"GaP {stage}: simulation time {self.env.data.time:.2f} s",
            flush=True,
        )
        if stage == "prepare":
            self.env.prepare_transfer()
        elif stage == "observe":
            if isinstance(self.env, randomized_cycle.RandomizedCycleEnv):
                self.route = self.env.select_pending()
            else:
                self.route = ("complete"
                              if self._single_complete else "left_to_detector")
            self.slot = tuple(self.env.slot)
            self.relative = None
            self._handoff_started = None
        elif stage == "wait_source_permission":
            if self.route != "left_to_detector":
                raise usb_cycle.TaskFailure("No source USB was selected")
            if isinstance(self.env, randomized_cycle.RandomizedCycleEnv):
                self.env.await_source_permission()
            else:
                workspace = shared_workspace.SharedWorkspace(self.env.model)
                destination = usb_cycle.ROLE["destination_arm"]
                if not workspace.measure(self.env.data, destination)["clear"]:
                    raise usb_cycle.TaskFailure(
                        "Receiving arm has not left the shared workspace")
                self.env.hold("source_wait_shared_workspace",
                              shared_workspace.CLEAR_STABLE_S)
                if not workspace.measure(self.env.data, destination)["clear"]:
                    raise usb_cycle.TaskFailure(
                        "Receiving arm reentered the shared workspace")
        elif stage == "pick_source":
            self.relative = self.env.pick_source()
        elif stage == "place_detector":
            self.env.place_detector(self._require_relative())
            self.relative = None
        elif stage == "check_handoff":
            if self._handoff_started is None:
                self._handoff_started = float(self.env.data.time)
            state = self.env.gate.status(float(self.env.data.time))
            if state["handoff_ready"]:
                route = "ready"
            elif self.env.data.time - self._handoff_started >= 4.0 - 1e-8:
                route = "timeout"
            else:
                route = "wait"
            return self._result(stage, route)
        elif stage == "wait_handoff":
            self.env.hold("visual_handoff_wait", 0.2)
        elif stage == "authorize_handoff":
            if (self.relative is not None or self.route
                    not in ("detector_to_right", "left_to_detector")):
                raise usb_cycle.TaskFailure("No detector occupant was selected")
            self.env.authorize_handoff()
        elif stage == "pick_detector":
            self.relative = self.env.pick_detector()
        elif stage == "place_output":
            self.env.place_output(self._require_relative())
            self.relative = None
        elif stage == "verify_output":
            self.env.verify_output()
            self._single_complete = True
        return self._result(stage,
                            self.route if stage == "observe" else "continue")

    def _result(self, stage: str, route: str) -> task_graph.SkillResult:
        """Describe a completed skill without exporting simulator handles."""
        return {
            "stage": stage,
            "time_s": float(self.env.data.time),
            "source_row": self.env.slot[0],
            "source_column": self.env.slot[1],
            "handoff_authorized": self.env.authorized is not None,
            "route": route,
            "usb_id": getattr(self.env, "active_usb_name", "usb_0"),
        }

    def _require_relative(self) -> np.ndarray:
        """Require a transform obtained from a verified physical grasp."""
        if self.relative is None:
            raise usb_cycle.TaskFailure("A verified grasp transform is missing")
        return self.relative


def validate_graph(workflow_path: Path,
                   connector: task_graph.TaskConnector) -> list[dict[str, str]]:
    """Validate the workflow against the official schema and tool types.

    Args:
        workflow_path: A v3 workflow.json file.
        connector: Registry of the USB simulation tools.

    Returns:
        Validation findings, including their severity.

    Raises:
        ValueError: Structural or type validation reports an error.
    """
    from gap.runtime import validate
    from gap.runtime import workflow

    graph = workflow.load_workflow(workflow_path)
    issues = validate.validate_workflow(graph,
                                        tool_registry=connector.tool_registry)
    findings = [{
        "severity": issue.severity,
        "message": str(issue)
    } for issue in issues]
    if any(issue.severity == "error" for issue in issues):
        raise ValueError(json.dumps(findings, ensure_ascii=False))
    return findings


def runtime_info() -> dict[str, str]:
    """Identify the official runtime and the unchanged physics version."""
    import gap
    from gap.runtime import executor

    engine = Path(executor.__file__).resolve()
    return {
        "gap_version": gap.__version__,
        "executor": str(engine),
        "executor_sha256": hashlib.sha256(engine.read_bytes()).hexdigest(),
        "mujoco_version": mujoco.__version__,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Execute a graph-driven contact transfer and save its final evidence.

    Args:
        args: Validated command line options.

    Returns:
        Combined graph, RGB and physical task result.
    """
    from evaluation import raw_layout_cycle

    info = runtime_info()
    validate_graph(args.workflow, task_graph.TaskConnector())
    episode = None
    policy = skill_policy.load(args.policy)
    if args.scenario == "randomized" and not args.capture:
        episode = randomized_cycle.sample_episode(
            args.seed,
            args.randomization_config,
            args.initial_detector,
            args.left_count,
            args.lighting,
        )
    if not visual_cycle.PROFILE.exists():
        raise FileNotFoundError("Run ./start.sh vision-prepare first")
    viewer.configure_renderer("gpu")
    directory = args.directory.resolve()
    if directory.exists() and any(directory.iterdir()):
        prior = directory / "report.json"
        if not prior.is_file() or "gap_execution" not in json.loads(
                prior.read_text()):
            raise FileExistsError(
                "Output is not an owned GaP run; select an empty --directory")
        shutil.rmtree(directory)
    if args.capture:
        env = raw_layout_cycle.RawLayoutEnv(args.capture,
                                            directory,
                                            record_video=not args.no_video)
        env.fault = args.fault
    elif args.scenario == "registered":
        env = visual_cycle.VisualCycleEnv(
            seed=args.seed,
            slot=args.slot or (2, 2),
            directory=directory,
            fault=args.fault,
            record_video=not args.no_video,
        )
    else:
        print(
            "Initial randomized inventory: " + json.dumps({
                "seed": episode.seed,
                "counts": {
                    name:
                        sum(item["fixture"] == name
                            for item in episode.placements)
                    for name in ("source", "output", "detector")
                },
                "lighting": episode.lighting["mode"],
            }),
            flush=True,
        )
        env = randomized_cycle.RandomizedCycleEnv(episode, directory,
                                                  not args.no_video, args.fault,
                                                  policy)
    executed_workflow = directory / "workflow.json"
    shutil.copyfile(args.workflow, executed_workflow)
    connector = task_graph.TaskConnector(MujocoBackend(env))
    begin = time.perf_counter()
    graph_success = False
    failure = None
    try:
        graph_success = task_graph.execute_graph(executed_workflow, connector,
                                                 directory / "graph")
        if not graph_success or not connector.episode_complete:
            failure = connector.failure or "GaP did not complete every skill"
    except Exception as error:
        failure = connector.failure or f"{type(error).__name__}: {error}"
        if (connector.completed and
                connector.completed[-1]["stage"] == "check_handoff" and
                connector.completed[-1]["route"] == "timeout"):
            failure = "Visual handoff timed out: " + json.dumps(
                env.gate.status(float(env.data.time)), ensure_ascii=False)
    except BaseException:
        connector.close()
        env.finish("Execution interrupted", time.perf_counter() - begin)
        raise
    report = env.finish(failure, time.perf_counter() - begin)
    report["gap_execution"] = {
        **info,
        "success":
            graph_success and connector.episode_complete,
        "workflow":
            str(args.workflow),
        "workflow_sha256":
            hashlib.sha256(executed_workflow.read_bytes()).hexdigest(),
        "executed_workflow":
            str(executed_workflow),
        "completed_skills":
            connector.completed,
        "trace":
            str(directory / "graph"),
        "capture":
            args.capture,
        "policy_source":
            "Authored v3 graph executed by official GaP runtime",
        "automatic_graph_generation":
            False,
        "self_learning":
            False,
        "real_robot_execution":
            False,
        "skill_policy_path":
            str(args.policy.resolve()) if args.policy else None,
    }
    report["success"] = bool(report["success"] and
                             report["gap_execution"]["success"])
    usb_cycle.save(directory / "report.json", report)
    return report


def main(argv: abc.Sequence[str] | None = None) -> int:
    """Dispatch graph validation, execution, audit or GPU playback.

    Args:
        argv: Command arguments, or None to read the process arguments.

    Returns:
        Zero on success, or one when graph execution or auditing fails.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "run", "view", "audit"))
    parser.add_argument("--workflow", type=Path, default=WORKFLOW)
    parser.add_argument("--directory", type=Path, default=OUTPUT)
    parser.add_argument("--capture",
                        choices=("20261109_143442", "20261116_214943"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--scenario",
                        choices=("randomized", "registered"),
                        default="randomized")
    parser.add_argument("--randomization-config",
                        type=Path,
                        default=randomized_cycle.CONFIG)
    parser.add_argument(
        "--initial-detector",
        choices=("random", "empty", "occupied"),
        default="random",
    )
    parser.add_argument("--left-count", type=int)
    parser.add_argument(
        "--lighting",
        choices=("random", "standard", "dim", "bright", "warm", "cool",
                 "backlit"),
        default="random",
    )
    parser.add_argument("--slot", type=int, nargs=2)
    parser.add_argument("--fault",
                        choices=("none", "occluded", "frozen"),
                        default="none")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--policy", type=Path)
    parser.add_argument(
        "--camera",
        choices=("free", "head", "source-wrist", "destination-wrist"),
        default="head",
    )
    parser.add_argument("--speed", type=float, default=1.0)
    args = parser.parse_args(argv)
    args.workflow = args.workflow.resolve()
    if args.seed is None:
        args.seed = (secrets.randbits(32) if args.scenario == "randomized" and
                     not args.capture else 0)
    if args.seed < 0 or args.speed <= 0:
        parser.error("Seed must be nonnegative and speed must be positive")
    if args.slot and not (0 <= args.slot[0] < 3 and 0 <= args.slot[1] < 4):
        parser.error("Slot requires row 0..2 and column 0..3")
    if args.capture and (args.slot is not None or args.seed):
        parser.error("A registered capture supplies its own slot and layout")
    if args.scenario == "randomized" and not args.capture and args.slot:
        parser.error("Randomized inventory fixes one USB per paired slot")
    if args.left_count is not None and not 0 <= args.left_count <= 12:
        parser.error("Initial source count must be in 0..12")
    if args.initial_detector == "occupied" and args.left_count == 12:
        parser.error("One detector USB leaves at most 11 source USBs")
    if (args.capture or args.scenario == "registered") and (
            args.left_count is not None or args.initial_detector != "random" or
            args.lighting != "random" or args.policy is not None):
        parser.error("Inventory, lighting and policy require randomized mode")
    if args.action == "view":
        usb_cycle.playback(args.directory, "gpu", args.camera, args.speed, True)
        return 0
    if args.action == "audit":
        from evaluation import audit_visual_cycle

        report = json.loads((args.directory / "report.json").read_text())
        if report["schema"] == "usb_randomized_batch_v1":
            from evaluation import audit_randomized_cycle

            result = audit_randomized_cycle.audit(args.directory)
        else:
            result = audit_visual_cycle.audit(args.directory)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["pass"] else 1
    try:
        if args.action == "check":
            policy = skill_policy.load(args.policy)
            result = {
                **runtime_info(),
                "workflow":
                    str(args.workflow),
                "findings":
                    validate_graph(args.workflow, task_graph.TaskConnector()),
                "skills":
                    list(STAGES),
                "skill_policy":
                    policy.document(),
                "skill_policy_sha256":
                    policy.digest(),
            }
            if args.scenario == "randomized" and not args.capture:
                episode = randomized_cycle.sample_episode(
                    args.seed,
                    args.randomization_config,
                    args.initial_detector,
                    args.left_count,
                    args.lighting,
                )
                result["randomized_initial_state"] = {
                    "seed": episode.seed,
                    "counts": {
                        name:
                            sum(item["fixture"] == name
                                for item in episode.placements)
                        for name in ("source", "output", "detector")
                    },
                    "total_usb": randomized_cycle.USB_COUNT,
                    "tray_delta_xy_yaw_rad": episode.tray_delta,
                    "layout_constraints": episode.layout_constraints,
                    "lighting": episode.lighting,
                }
        else:
            result = run(args)
    except ImportError as error:
        parser.exit(
            1,
            f"GaP runtime unavailable: {error}. "
            "Use the configured BDT_GAP_PYTHON environment.\n",
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"GaP configuration failed: {error}\n")
    if args.action == "run":
        summary = {
            "success":
                result["success"],
            "failure":
                result["failure"],
            "simulation_seconds":
                result["simulation_seconds"],
            "wall_seconds":
                result["wall_seconds"],
            "skill_invocations":
                len(result["gap_execution"]["completed_skills"]),
            "output":
                str(args.directory.resolve()),
        }
        if "randomized_episode" in result:
            initial = result["randomized_episode"]
            summary.update(
                seed=initial["seed"],
                total_usb=result["total_usb"],
                initial_counts={
                    name:
                        sum(item["fixture"] == name
                            for item in initial["placements"])
                    for name in ("source", "output", "detector")
                },
                completed_transfers=len(result["transfers"]),
                final_right_count=sum(item["fixture"] == "output"
                                      for item in result["final_inventory"]),
            )
    else:
        summary = result
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if result.get("success", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
