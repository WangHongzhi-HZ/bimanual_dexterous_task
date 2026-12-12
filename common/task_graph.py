"""Execute a USB task graph against an explicit, replaceable task backend."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import queue
import threading
from collections import abc
from concurrent import futures
from pathlib import Path
from typing import Protocol
from typing import TypedDict

from common import paths

STAGES = (
    "prepare",
    "observe",
    "wait_source_permission",
    "pick_source",
    "place_detector",
    "check_handoff",
    "wait_handoff",
    "authorize_handoff",
    "pick_detector",
    "place_output",
    "verify_output",
)
PREDECESSORS = {
    "prepare": {"ready"},
    "observe": {"prepare", "verify_output"},
    "wait_source_permission": {"observe"},
    "pick_source": {"wait_source_permission"},
    "place_detector": {"pick_source"},
    "check_handoff": {"observe", "place_detector", "wait_handoff"},
    "wait_handoff": {"check_handoff"},
    "authorize_handoff": {"observe", "place_detector", "check_handoff"},
    "pick_detector": {"authorize_handoff"},
    "place_output": {"pick_detector"},
    "verify_output": {"place_output"},
}


class SkillResult(TypedDict):
    """Backend-neutral evidence returned by one completed skill."""

    stage: str
    time_s: float
    source_row: int
    source_column: int
    handoff_authorized: bool
    route: str
    usb_id: str


class TaskBackend(Protocol):
    """Task skill boundary shared by simulation and future hardware drivers.

    Implementations own observations, measured transforms, control and
    interlocks. A hardware implementation must use live task sensors and
    measured robot state; it must never substitute a simulator's object state.
    """

    def perform(self, stage: str) -> SkillResult:
        """Execute a skill and return fresh evidence on the owner thread."""


@dataclasses.dataclass
class SkillRequest:
    """A pending request from the graph worker to the backend owner."""

    stage: str
    previous: str
    result: futures.Future[SkillResult]


class TaskConnector:
    """Register the same graph tool names independently of the backend."""

    def __init__(self, backend: TaskBackend | None = None) -> None:
        """Create tools without constructing a robot or opening a camera."""
        from gap_core import tools

        self.backend = backend
        self.tool_registry = tools.ToolRegistry()
        self.requests: queue.Queue[SkillRequest] = queue.Queue()
        self.stage = "ready"
        self.failure: str | None = None
        self.completed: list[SkillResult] = []
        self.episode_complete = False
        self._owner = threading.get_ident()
        self._closed = threading.Event()
        self._pending: set[futures.Future[SkillResult]] = set()
        self._lock = threading.Lock()
        for stage in STAGES:
            self.tool_registry.register_callable(
                f"usb.{stage}",
                self._make_tool(stage),
                summary=f"Execute the {stage} USB task skill.",
                requires_ctx=False,
            )

    def _make_tool(self, stage: str) -> abc.Callable[..., SkillResult]:
        """Bind the typed tool interface to an owner-thread request."""

        def invoke(previous: str) -> SkillResult:
            """Execute after the declared predecessor.

            Args:
                previous: Expected previously completed skill.

            Returns:
                Fresh evidence from the selected backend.
            """
            request = SkillRequest(stage, previous, futures.Future())
            with self._lock:
                if self._closed.is_set():
                    raise RuntimeError("Task connector is closed")
                self._pending.add(request.result)
                self.requests.put(request)
            try:
                return request.result.result()
            finally:
                with self._lock:
                    self._pending.discard(request.result)

        return invoke

    def serve(self, request: SkillRequest) -> None:
        """Execute a request and stop the sequence after any backend failure."""
        try:
            if threading.get_ident() != self._owner:
                raise RuntimeError("Backend calls require the owner thread")
            if self.backend is None:
                raise RuntimeError("Validation connector has no backend")
            allowed = PREDECESSORS[request.stage]
            if (self.failure or request.previous != self.stage or
                    self.stage not in allowed):
                raise ValueError(
                    f"Invalid transition {self.stage} -> {request.stage}; "
                    f"graph supplied {request.previous!r}")
            result = self.backend.perform(request.stage)
            if result["stage"] != request.stage:
                raise ValueError("Backend returned a different skill")
            self.stage = request.stage
            self.completed.append(result)
            self.episode_complete = (request.stage == "observe" and
                                     result["route"] == "complete")
        except Exception as error:
            self.failure = (f"{request.stage}: {type(error).__name__}: {error}")
            request.result.set_exception(error)
        except BaseException:
            request.result.set_exception(
                RuntimeError("Task execution interrupted"))
            raise
        else:
            request.result.set_result(result)

    def close(self) -> None:
        """Reject pending calls without issuing additional backend commands."""
        with self._lock:
            self._closed.set()
            for result in self._pending:
                if not result.done():
                    result.set_exception(RuntimeError("Task execution stopped"))


def execute_graph(workflow: Path, connector: TaskConnector,
                  directory: Path) -> bool:
    """Run the official GaP executor while servicing the backend owner.

    Args:
        workflow: Frozen workflow JSON selected for this execution.
        connector: Tools and the selected task backend.
        directory: Destination for the official execution trace.

    Returns:
        Whether the graph reached a successful end node.
    """
    from gap.runtime import executor

    engine = executor.WorkflowExecutor(
        workflow,
        tool_registry=connector.tool_registry,
        trace_dir=directory,
        max_node_workers=1,
    )
    with futures.ThreadPoolExecutor(max_workers=1) as pool:
        execution = pool.submit(engine.execute)
        try:
            while not execution.done():
                try:
                    request = connector.requests.get(timeout=0.05)
                except queue.Empty:
                    continue
                connector.serve(request)
            execution.result()
        finally:
            connector.close()
    return engine.exit_status == "success"


def source_hashes() -> dict[str, str]:
    """Fingerprint executable inputs and verify immutable copied assets.

    Returns:
        Repository-relative input names and their SHA-256 digests.

    Raises:
        ValueError: An original copied asset no longer matches its receipt.
    """
    root = paths.REPO_ROOT
    files = {
        root / "pyproject.toml",
        root / "simulation/usb_cycle/model.xml",
        root / "simulation/usb_cycle/visual_loop/profile.json",
        root / "replay/20261118_143128/model_calibrated.xml",
        root / "replay/20261118_143128/reference.npz",
        root / "replay/dataset_layout/right_000689/layout_report.json",
    }
    for package in ("common", "assets", "kinematics", "perception",
                    "calibration", "replay", "simulation", "evaluation",
                    "sim2real"):
        files.update((root / package).glob("*.py"))
    files.update((root / "configs").rglob("*.json"))
    profile = json.loads(
        (root / "simulation/usb_cycle/visual_loop/profile.json").read_text())
    files.update(root / name for name in profile["reference_images"])
    manifest = root / "COPY_MANIFEST.json"
    files.add(manifest)
    for item in json.loads(manifest.read_text())["files"]:
        path = root / item["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Original copied asset changed: {item['path']}")
        files.add(path)
    return {
        str(path.relative_to(root)):
            hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(files)
    }
