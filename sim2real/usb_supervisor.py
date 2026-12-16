"""Coordinate the operator, model worker and the sole robot owner thread."""

from __future__ import annotations

import base64
import dataclasses
import difflib
import json
import secrets
import threading
from collections import abc
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from sim2real import usb_agent
from sim2real import usb_plan

MAX_RETRIES = 5


def retry_timing(fault: tuple[str, str, str], count: int) -> tuple[float, int]:
    """Return a visual retry delay and the number of frames to flush."""
    return 0.5, 0


def recovery_patch(
    fault: tuple[str, str, str], delay: float, frames: int
) -> str:
    """Limit the candidate change to one repeatedly failing checkpoint."""
    if (
        type(delay) not in (int, float)
        or not 0.5 <= delay <= 5
        or type(frames) is not int
        or not 0 <= frames <= 5
    ):
        raise ValueError("恢复参数超出允许范围")
    path = "sim2real/usb_supervisor.py"
    original = Path(__file__).read_text(encoding="utf-8")
    updated = original.replace(
        "    return 0.5, 0\n",
        f"    if count > MAX_RETRIES and fault == {fault!r}:\n"
        f"        return {delay!r}, {frames}\n"
        "    return 0.5, 0\n",
        1,
    )
    compile(updated, path, "exec")
    return "".join(
        difflib.unified_diff(
            original.splitlines(True),
            updated.splitlines(True),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
        )
    )


class Supervisor:
    """Offer immutable snapshots and admit commands only at checkpoints."""

    def __init__(self, directory: Path) -> None:
        """Start a coalescing status observer that cannot command the robot."""
        self.directory = directory
        self.lock = threading.Lock()
        self.models = [usb_agent.LOCAL]
        self.inventory: usb_plan.Inventory | None = None
        self.snapshot: dict[str, Any] = {}
        self.plan: usb_plan.Plan | None = None
        self.pending = True
        self.hold_detector = False
        self.choice = usb_agent.LOCAL
        self.command = ""
        self.view: dict[str, Any] = {
            "phase": "starting",
            "note": "等待双盘定位",
            "pairs": [],
            "revision": secrets.token_hex(16),
            "done": [],
        }
        self._wake = threading.Event()
        self.reported = threading.Event()
        self._closed = False
        self._latest: dict[str, Any] | None = None
        threading.Thread(target=self._monitor, daemon=True).start()

    def close(self) -> None:
        """Discard pending advisory messages on run exit."""
        with self.lock:
            self._closed = True
            self._wake.set()

    def finish(self, summary: dict[str, Any]) -> None:
        """Offer the terminal result to the UI after device cleanup."""
        with self.lock:
            self._change(
                "finished" if summary["success"] else "stopped",
                note=summary["failure"]
                or ("计划完成" if summary["success"] else "任务未完成"),
                done=summary["completed_usb_ids"],
            )
        self.reported.wait(1.5)

    def _change(self, phase: str, **fields: object) -> None:
        self.view.update(phase=phase, revision=secrets.token_hex(16), **fields)
        self.command = ""

    def status(self, revision: str) -> dict[str, Any]:
        """Avoid resending the frozen image on every progress poll."""
        with self.lock:
            response = {**self.view, "model": self.choice}
            if revision != self.view["revision"] and self.inventory:
                response.update(self.snapshot)
            return response

    def request(self, data: dict[str, Any]) -> dict[str, Any]:
        """Validate a UI action twice if it involves waiting for a model."""
        action = data.get("action")
        if action == "models":
            models = usb_agent.discover()
            with self.lock:
                self.models = models
            return {"models": models}
        with self.lock:
            self._validate(data)
            phase = self.view["phase"]
            if action == "pause" and phase == "running":
                self.pending = True
                self.view["note"] = "本件完成后重新排程"
                return {}
            if action in ("retry", "abort") and phase == "paused":
                self.command = action
                return {}
            if phase != "planning" or self.inventory is None:
                raise ValueError("当前阶段不能更改任务")
            if action == "refresh":
                self.command = action
                return {}
            inventory = self.inventory
            choice = data.get("model")
            if choice not in self.models:
                raise ValueError("请刷新模型列表")
        if action == "parse":
            draft = usb_agent.parse_order(
                choice, data.get("text"), dataclasses.asdict(inventory)
            )
        elif action in ("preview", "confirm"):
            if not {"source", "output", "remaining"} <= data.keys():
                raise ValueError("请提供完整的计划")
            draft = data
        else:
            raise ValueError("未知操作")
        plan = inventory.plan(draft)
        with self.lock:
            self._validate(data)
            if action == "confirm":
                if data.get("pairs") != plan.pairs():
                    raise ValueError("预览已变更，请重新确认")
                self.plan = plan
                self.choice = choice
                self.hold_detector = data.get("hold") is True
                self.command = action
        return {
            "pairs": plan.pairs(),
            "source": draft["source"],
            "output": draft["output"],
            "remaining": draft["remaining"],
        }

    def _validate(self, data: dict[str, Any]) -> None:
        if self.command or data.get("revision") != self.view["revision"]:
            raise ValueError("任务状态已变化，请刷新后再操作")

    def _wait(self, wait: abc.Callable[[float], None]) -> str:
        while True:
            with self.lock:
                if self.command:
                    return self.command
            wait(0.1)

    def select(
        self,
        inventory: usb_plan.Inventory,
        image: np.ndarray,
        registration: dict[str, Any],
        wait: abc.Callable[[float], None],
    ) -> usb_plan.Plan | None:
        """Wait under the motion watchdog, using only the registered frame."""
        height, width = image.shape[:2]
        success, jpeg = cv2.imencode(".jpg", image)
        if not success:
            raise ValueError("无法编码头部画面")
        points = []
        for tray in ("source", "output"):
            for hole in registration[tray]["holes"]:
                pixels = hole.get("mouth_uv")
                if pixels is None:
                    continue
                points.append(
                    [
                        tray,
                        int(hole["row"]) * 4 + int(hole["col"]),
                        float(pixels[0]) / width,
                        float(pixels[1]) / height,
                    ]
                )
        with self.lock:
            self.inventory = inventory
            pending = []
            if self.plan is not None:
                pending = [
                    pair
                    for pair in self.plan.pairs()
                    if pair[0] in inventory.source
                    or pair[0] == inventory.detector
                ]
            self.snapshot = {
                "image": base64.b64encode(jpeg).decode("ascii"),
                "points": points,
                "inventory": dataclasses.asdict(inventory),
                "pending": pending,
            }
            self._change("planning", note="请确认执行顺序", pairs=[])
        command = self._wait(wait)
        with self.lock:
            self.inventory = None
            self.snapshot = {}
            if command == "refresh":
                self._change("starting", note="正在重新定位")
                return None
            self.pending = False
            self._change("running", pairs=self.plan.pairs(), note="计划已确认")
            return self.plan

    def progress(self, stage: str, identity: str, completed: set[str]) -> None:
        """Publish progress without delaying the motion owner."""
        if stage == "wait_handoff":
            return
        with self.lock:
            status = {
                "stage": stage,
                "usb": identity,
                "done": sorted(completed),
            }
            if (
                self.view.get("stage") == stage
                and self.view.get("usb") == identity
            ):
                return
            self.view.update(status)
            if self.choice != usb_agent.LOCAL:
                self._latest = status
                self._wake.set()

    def _monitor(self) -> None:
        while self._wake.wait():
            with self.lock:
                self._wake.clear()
                if self._closed:
                    return
                status = self._latest
                revision = self.view["revision"]
                choice = self.choice
            try:
                reply = usb_agent.ask(
                    choice,
                    '异步监控 USB 工位，返回 {"note":"简短中文进度"}。'
                    "stage 是当前阶段，done 是已验收项。" + json.dumps(status),
                )
                note = str(reply["note"])[:180]
            except (KeyError, ValueError):
                note = "模型监控暂不可用，本机监控仍在运行"
            with self.lock:
                if revision == self.view["revision"] and not self.pending:
                    self.view.update(note=note, report_stage=status["stage"])

    def recover(
        self,
        fault: tuple[str, str, str],
        count: int,
        wait: abc.Callable[[float], None],
    ) -> tuple[float, int]:
        """Consult the agent only after a reversible boundary is verified."""
        with self.lock:
            self._change(
                "recovering",
                note="正在评估恢复点",
                fault=list(fault),
                count=count,
                patch=None,
            )
        decision: dict[str, Any] = {}
        finished = threading.Event()

        def evaluate() -> None:
            try:
                decision.update(
                    usb_agent.ask(
                        self.choice,
                        "USB 任务在安全检查点失败。只输出 JSON 对象，"
                        "action 为 retry 或 pause，note 为中文建议。"
                        "连续失败超过五次请另给 delay_s (0.5..5) 和 "
                        "frames (0..5)，仅可改变重观测等待和丢弃旧帧数。"
                        + json.dumps(
                            {"usb_stage_error": fault, "count": count}
                        ),
                    )
                )
            except ValueError:
                decision["note"] = "模型不可用，按本机恢复规则处理"
            finally:
                finished.set()

        if self.choice != usb_agent.LOCAL:
            threading.Thread(target=evaluate, daemon=True).start()
            while not finished.is_set():
                wait(0.1)
        timing = retry_timing(fault, count)
        patch = None
        if count > MAX_RETRIES and decision:
            try:
                delay = decision["delay_s"]
                frames = decision["frames"]
                candidate = recovery_patch(fault, delay, frames)
                patch = f"recovery-{secrets.token_hex(5)}.patch"
                (self.directory / patch).write_text(candidate, encoding="utf-8")
                timing = (delay, frames)
            except (ValueError, KeyError, OSError):
                patch = None
        note = str(decision.get("note", "已确认可恢复检查点"))[:200]
        if count > MAX_RETRIES or decision.get("action", "retry") != "retry":
            with self.lock:
                self._change("paused", note=note, patch=patch, timing=timing)
            if self._wait(wait) != "retry":
                raise RuntimeError("操作员终止恢复")
        with self.lock:
            self._change("running", note=note)
        return timing
