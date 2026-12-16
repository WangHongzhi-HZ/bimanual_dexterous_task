#!/usr/bin/env python3
"""Read-only web monitor for real USB-cycle task runs.

The server follows a run directory, tails its append-only ``evidence.jsonl``
stream, and serves the latest wrist image with projected detector geometry.
It never imports the robot SDK and never sends hardware commands.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import errno
import http.client
import http.server
import json
import math
import mimetypes
import re
import threading
import time
import urllib.parse
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

if TYPE_CHECKING:
    from sim2real import usb_supervisor

DEFAULT_RUNS_ROOT = Path("/home/ym/usb_cycle_real/usb_real_runs")
DEFAULT_CONFIG = Path("/home/ym/usb_cycle_real/hardware.run.json")
DEFAULT_CAMERA_EVIDENCE = Path(
    "/home/ym/usb_cycle_real/camera.wrist-aligned.20261210.v1.json"
)
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8765
MAX_RUNS = 80
MAX_RECENT_EVENTS = 40
CAMERA_ROLE_ORDER = ("head", "source_arm", "destination_arm")
CAMERA_ROLE_LABELS = {
    "head": "头部相机",
    "source_arm": "源臂腕部",
    "destination_arm": "接收臂腕部",
}
DEFAULT_CAMERA_POSITIONS = {
    "head": "head",
    "source_arm": "left_wrist",
    "destination_arm": "right_wrist",
}
ALLOWED_RUN_IMAGE_FOLDERS = ("wrist_grasp", "live_cameras")

_RUN_NAME_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")
_FAILURE_NODE_PATTERN = re.compile(
    r"(?:first node error -- |subgraph ')([A-Za-z0-9_]+)"
)


@dataclasses.dataclass(frozen=True)
class StageSpec:
    """A user-facing task stage rendered in the workflow timeline."""

    key: str
    label: str
    short_label: str


STAGES = (
    StageSpec("prepare", "准备双臂", "准备"),
    StageSpec("observe", "场景观测", "观测"),
    StageSpec("wait_source_permission", "等待源端许可", "源端许可"),
    StageSpec("pick_source", "抓取源盘 USB", "源盘抓取"),
    StageSpec("place_detector", "放入检测台", "检测台放置"),
    StageSpec("check_handoff", "交接检查", "交接检查"),
    StageSpec("wait_handoff", "等待交接条件", "等待交接"),
    StageSpec("authorize_handoff", "授权交接", "授权"),
    StageSpec("pick_detector", "从检测台抓取", "检测台抓取"),
    StageSpec("place_output", "放入输出盘", "输出盘放置"),
    StageSpec("verify_output", "校验输出", "输出校验"),
)
STAGE_BY_KEY = {stage.key: stage for stage in STAGES}
STAGE_INDEX = {stage.key: index for index, stage in enumerate(STAGES)}

EVENT_LABELS = {
    "skill_started": "技能开始",
    "startup_parking_started": "返回停车位",
    "startup_parking_complete": "停车位就绪",
    "startup_gripper_open_state_accepted": "启动夹爪状态",
    "observation": "场景观测",
    "lamp_observation": "灯态观测",
    "pick_substage_started": "抓取子阶段",
    "pick_substage_retry": "抓取子阶段重试",
    "pick_failure_local_recovery": "抓取局部恢复",
    "source_pickup_pose_reused": "复用源端抓取位姿",
    "pickup_orientation_stabilized": "抓取姿态稳定",
    "grasp_contact_clearance": "抓取间隙检查",
    "wrist_tcp_stable": "腕部相机稳定",
    "wrist_fixture_refinement": "腕部目标精定位",
    "wrist_fixture_refinement_retry": "目标精定位重试",
    "wrist_fixture_refined": "目标精定位完成",
    "wrist_fixture_depth_only": "目标深度定位",
    "wrist_grasp_verification": "腕部夹持校验",
    "wrist_grasp_verified": "夹持校验通过",
    "wrist_grasp_retry": "夹持校验重试",
    "wrist_grasp_feedback_fallback": "夹爪反馈回退",
    "wrist_held_xy_sample": "夹持物 XY 采样",
    "wrist_held_xy_refined": "夹持物 XY 修正",
    "wrist_held_xy_refinement_rejected": "夹持物 XY 修正拒绝",
    "wrist_xy_refinement_retry": "夹持物 XY 重试",
    "placement_wrist_closed_loop": "插入闭环开始",
    "placement_wrist_checkpoint": "插入视觉检查点",
    "placement_symmetry_selected": "插入姿态选择",
    "placement_target_alignment": "插入目标对齐",
    "grasp_contact_probe_started": "接触搜索开始",
    "grasp_contact_probe": "接触搜索",
    "grasp_contact_probe_completed": "接触搜索完成",
    "force_recovery": "力保护抬升",
    "bundle_insertion_force_stopped": "插入力超限停止",
    "placement_release_confirmed": "夹爪释放完成",
    "seating_verified_physical_insertion": "物理插入验收通过",
    "seating_verified_initial_resume": "初始检测台占位验收通过",
    "move": "机械臂移动",
    "checked_path": "路径检查",
    "gripper": "夹爪动作",
    "registered_layout_reachability_passed": "布局可达性通过",
    "held_placement_registration_reused": "复用夹持配准",
}

ROLE_LABELS = {
    "source_arm": "源臂",
    "destination_arm": "接收臂",
}
FIXTURE_LABELS = {
    "source": "源盘",
    "output": "输出盘",
    "detector": "检测台",
}


class MonitorError(ValueError):
    """A user-visible monitor request error."""


@dataclasses.dataclass
class EvidenceCache:
    """Incremental parser state for one append-only evidence file."""

    inode: int = -1
    offset: int = 0
    partial: bytes = b""
    events: list[dict[str, Any]] = dataclasses.field(default_factory=list)

    def read(self, path: Path) -> list[dict[str, Any]]:
        """Read only bytes appended since the previous call."""
        try:
            stat = path.stat()
        except FileNotFoundError:
            self.inode = -1
            self.offset = 0
            self.partial = b""
            self.events.clear()
            return self.events
        if stat.st_ino != self.inode or stat.st_size < self.offset:
            self.inode = stat.st_ino
            self.offset = 0
            self.partial = b""
            self.events.clear()
        if stat.st_size == self.offset and not self.partial:
            return self.events
        with path.open("rb") as stream:
            stream.seek(self.offset)
            chunk = stream.read()
        self.offset = stat.st_size
        data = self.partial + chunk
        lines = data.split(b"\n")
        self.partial = lines.pop()
        for raw_line in lines:
            if not raw_line.strip():
                continue
            try:
                item = json.loads(raw_line)
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if isinstance(item, dict):
                self.events.append(item)
        return self.events


def _read_json(path: Path) -> dict[str, Any] | None:
    """Read a complete JSON object, tolerating a file still being written."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (
        FileNotFoundError,
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
    ):
        return None
    return value if isinstance(value, dict) else None


def _run_activity(path: Path) -> float:
    """Return the most recent activity timestamp for a candidate run."""
    values = [path.stat().st_mtime]
    for name in ("evidence.jsonl", "run.json"):
        candidate = path / name
        try:
            values.append(candidate.stat().st_mtime)
        except FileNotFoundError:
            continue
    return max(values)


def list_runs(root: Path) -> list[dict[str, Any]]:
    """List complete or in-progress task runs, newest first."""
    resolved_root = root.expanduser().resolve()
    if not resolved_root.is_dir():
        return []
    items = []
    for path in resolved_root.iterdir():
        if not path.is_dir() or not _RUN_NAME_PATTERN.fullmatch(path.name):
            continue
        if (
            not (path / "evidence.jsonl").is_file()
            and not (path / "run.json").is_file()
        ):
            continue
        summary = _read_json(path / "run.json")
        status = "running"
        if summary is not None:
            if summary.get("interrupted") is True:
                status = "interrupted"
            elif summary.get("success") is True:
                status = "success"
            elif summary.get("success") is False:
                status = "failed"
        items.append(
            {
                "name": path.name,
                "modified_at_unix_s": _run_activity(path),
                "modified_at": _iso_time(_run_activity(path)),
                "status": status,
            }
        )
    items.sort(
        key=lambda item: (item["modified_at_unix_s"], item["name"]),
        reverse=True,
    )
    return items[:MAX_RUNS]


def latest_run(root: Path) -> Path | None:
    """Return the newest run directory containing monitor evidence."""
    runs = list_runs(root)
    if not runs:
        return None
    return root.expanduser().resolve() / runs[0]["name"]


def resolve_run(root: Path, name: str | None) -> Path | None:
    """Resolve a run name without allowing path traversal."""
    if name is None or not name:
        return latest_run(root)
    if not _RUN_NAME_PATTERN.fullmatch(name) or name in (".", ".."):
        raise MonitorError("Invalid run name")
    resolved_root = root.expanduser().resolve()
    candidate = (resolved_root / name).resolve()
    try:
        candidate.relative_to(resolved_root)
    except ValueError as error:
        raise MonitorError("Run path leaves the configured root") from error
    if not candidate.is_dir():
        raise MonitorError(f"Run does not exist: {name}")
    return candidate


def resolve_wrist_image(run_dir: Path, relative_path: str) -> Path:
    """Resolve an allowed camera RGB image inside one run."""
    decoded = urllib.parse.unquote(relative_path)
    path = Path(decoded)
    if path.is_absolute() or any(part == ".." for part in path.parts):
        raise MonitorError("Invalid image path")
    if len(path.parts) != 2 or path.parts[0] not in ALLOWED_RUN_IMAGE_FOLDERS:
        raise MonitorError("Unsupported image folder")
    image_root = (run_dir / path.parts[0]).resolve()
    candidate = (run_dir / path).resolve()
    try:
        relative = candidate.relative_to(image_root)
    except ValueError as error:
        raise MonitorError("Image path leaves wrist evidence") from error
    if not relative.parts or candidate.suffix.lower() not in {
        ".jpg",
        ".jpeg",
        ".png",
    }:
        raise MonitorError("Unsupported image path")
    if not candidate.is_file():
        raise MonitorError("Image does not exist")
    return candidate


def _iso_time(timestamp: float) -> str:
    """Format an epoch timestamp in the workcell's local timezone."""
    local = datetime.datetime.fromtimestamp(timestamp).astimezone()
    return local.isoformat(timespec="seconds")


def _finite_vector(value: object, length: int) -> list[float] | None:
    """Validate and normalize a finite numeric vector."""
    if not isinstance(value, (list, tuple)) or len(value) != length:
        return None
    result = []
    for item in value:
        if not isinstance(item, (int, float)) or not math.isfinite(float(item)):
            return None
        result.append(float(item))
    return result


def _finite_matrix(value: object, rows: int, columns: int) -> np.ndarray | None:
    """Validate and normalize a finite numeric matrix."""
    if not isinstance(value, list) or len(value) != rows:
        return None
    try:
        matrix = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if matrix.shape != (rows, columns) or not np.isfinite(matrix).all():
        return None
    return matrix


def project_world_point(
    world_camera: np.ndarray,
    intrinsics: dict[str, float],
    point_world_m: list[float],
) -> list[float] | None:
    """Project a world point into an undistorted OpenCV RGB image."""
    camera_from_world = np.linalg.inv(world_camera)
    point_world = np.asarray([*point_world_m, 1.0], dtype=np.float64)
    point_camera = (camera_from_world @ point_world)[:3]
    depth_m = float(point_camera[2])
    if depth_m <= 1e-6 or not math.isfinite(depth_m):
        return None
    fx = float(intrinsics["fx"])
    fy = float(intrinsics["fy"])
    cx = float(intrinsics["cx"])
    cy = float(intrinsics["cy"])
    u = fx * float(point_camera[0]) / depth_m + cx
    v = fy * float(point_camera[1]) / depth_m + cy
    if not math.isfinite(u) or not math.isfinite(v):
        return None
    return [u, v]


def project_hole_quad(
    world_camera: np.ndarray,
    intrinsics: dict[str, float],
    world_hole: np.ndarray,
    opening_long_m: float,
    opening_short_m: float,
) -> list[list[float]] | None:
    """Project a rectangular hole opening into the undistorted RGB image."""
    half_long = float(opening_long_m) * 0.5
    half_short = float(opening_short_m) * 0.5
    local_corners = (
        (-half_long, -half_short, 0.0),
        (half_long, -half_short, 0.0),
        (half_long, half_short, 0.0),
        (-half_long, half_short, 0.0),
    )
    corners = []
    for local in local_corners:
        world = (world_hole @ np.asarray([*local, 1.0]))[:3].tolist()
        pixel = project_world_point(world_camera, intrinsics, world)
        if pixel is None:
            return None
        corners.append(pixel)
    return corners


def load_wrist_intrinsics(
    config_path: Path,
    camera_evidence_path: Path,
) -> dict[str, dict[str, float]]:
    """Load per-role wrist intrinsics from an accepted camera snapshot."""
    evidence = _read_json(camera_evidence_path)
    if evidence is None:
        return {}
    cameras = evidence.get("cameras")
    if not isinstance(cameras, dict):
        return {}
    config = _read_json(config_path) or {}
    perception = config.get("perception", {})
    role_mapping = perception.get("camera_role_mapping", {})
    camera_configs = perception.get("cameras", {})
    result: dict[str, dict[str, float]] = {}
    for role in ROLE_LABELS:
        camera_name = role_mapping.get(role)
        camera_config = camera_configs.get(camera_name, {})
        position = camera_config.get("position")
        candidate = cameras.get(position)
        if not isinstance(candidate, dict):
            serial = camera_config.get("serial")
            candidate = next(
                (
                    item
                    for item in cameras.values()
                    if isinstance(item, dict) and item.get("serial") == serial
                ),
                None,
            )
        if not isinstance(candidate, dict):
            continue
        raw = candidate.get("color_intrinsics")
        if not isinstance(raw, dict):
            continue
        try:
            intrinsics = {
                key: float(raw[key]) for key in ("fx", "fy", "cx", "cy")
            }
        except (KeyError, TypeError, ValueError):
            continue
        if all(math.isfinite(value) for value in intrinsics.values()):
            result[role] = intrinsics
    return result


def load_camera_intrinsics(
    config_path: Path,
    camera_evidence_path: Path,
) -> dict[str, dict[str, float]]:
    """Load head and both wrist camera intrinsics for overlays."""
    result = load_wrist_intrinsics(config_path, camera_evidence_path)
    config = _read_json(config_path) or {}
    raw = (
        config.get("perception", {})
        .get("head_camera_intrinsics", {})
        .get("color")
    )
    if isinstance(raw, dict):
        try:
            intrinsics = {
                key: float(raw[key]) for key in ("fx", "fy", "cx", "cy")
            }
        except (KeyError, TypeError, ValueError):
            intrinsics = {}
        if intrinsics and all(
            math.isfinite(value) for value in intrinsics.values()
        ):
            result["head"] = intrinsics
    return result


def load_camera_positions(config_path: Path) -> dict[str, str]:
    """Map logical camera roles to configured RealSense positions."""
    result = dict(DEFAULT_CAMERA_POSITIONS)
    config = _read_json(config_path) or {}
    perception = config.get("perception", {})
    role_mapping = perception.get("camera_role_mapping", {})
    cameras = perception.get("cameras", {})
    for role in CAMERA_ROLE_ORDER:
        camera_name = role_mapping.get(role)
        camera_config = cameras.get(camera_name)
        if not isinstance(camera_config, dict):
            continue
        position = camera_config.get("position")
        if isinstance(position, str) and position:
            result[role] = position
    return result


def load_reference_cameras(
    config_path: Path,
    camera_evidence_path: Path,
) -> dict[str, dict[str, Any]]:
    """Load accepted RGB snapshots used before a live run starts."""
    evidence = _read_json(camera_evidence_path)
    if evidence is None:
        return {}
    cameras = evidence.get("cameras")
    if not isinstance(cameras, dict):
        return {}
    positions = load_camera_positions(config_path)
    result = {}
    for role in CAMERA_ROLE_ORDER:
        item = cameras.get(positions[role])
        if not isinstance(item, dict):
            continue
        files = item.get("files")
        color = files.get("color") if isinstance(files, dict) else None
        if not isinstance(color, str):
            continue
        path = Path(color).expanduser().resolve()
        if not path.is_file():
            continue
        result[role] = {
            "path": path,
            "captured_at_unix_s": item.get("timestamp"),
        }
    return result


def _target_annotation(
    run_name: str,
    run_dir: Path,
    events: list[dict[str, Any]],
    intrinsics_by_role: dict[str, dict[str, float]],
) -> dict[str, Any] | None:
    """Build the newest detector-hole overlay from wrist evidence."""
    for event in reversed(events):
        if (
            event.get("event") != "wrist_fixture_refinement"
            or event.get("fixture") != "detector"
        ):
            continue
        hole = event.get("hole")
        if not isinstance(hole, dict):
            continue
        mouth_uv = _finite_vector(hole.get("mouth_uv"), 2)
        mouth_world = _finite_vector(hole.get("mouth_center_world_m"), 3)
        if mouth_uv is None:
            continue
        role = str(event.get("role", "source_arm"))
        attempt = event.get("attempt")
        if not isinstance(attempt, int) or attempt < 1:
            continue
        image_name = f"{role}.fixture_detector.{attempt}.color.jpg"
        image_path = run_dir / "wrist_grasp" / image_name
        if not image_path.is_file():
            continue
        world_hole = _finite_matrix(hole.get("T_world_hole"), 4, 4)
        world_camera_value = event.get("T_world_camera")
        if world_camera_value is None:
            world_camera_value = next(
                (
                    value
                    for key, value in event.items()
                    if key.endswith("_camera")
                ),
                None,
            )
        world_camera = _finite_matrix(world_camera_value, 4, 4)
        quad = None
        opening = None
        if (
            world_hole is not None
            and world_camera is not None
            and role in intrinsics_by_role
        ):
            opening_long = event.get("hole", {}).get("opening_long_m")
            opening_short = event.get("hole", {}).get("opening_short_m")
            if isinstance(opening_long, (int, float)) and isinstance(
                opening_short, (int, float)
            ):
                quad = project_hole_quad(
                    world_camera,
                    intrinsics_by_role[role],
                    world_hole,
                    float(opening_long),
                    float(opening_short),
                )
                opening = {
                    "long_mm": float(opening_long) * 1000.0,
                    "short_mm": float(opening_short) * 1000.0,
                }
        return {
            "fixture": "detector",
            "fixture_label": "检测台",
            "hole_id": str(hole.get("id", "DETECTOR_S01")),
            "role": role,
            "role_label": ROLE_LABELS.get(role, role),
            "attempt": attempt,
            "frame_id": str(event.get("frame_id", "")),
            "captured_at_unix_s": event.get("captured_at_unix_s"),
            "image_url": (
                f"/runs/{urllib.parse.quote(run_name)}/wrist_grasp/"
                f"{urllib.parse.quote(image_name)}"
            ),
            "pixel_uv": mouth_uv,
            "world_m": mouth_world,
            "world_hole_m": (
                None if world_hole is None else world_hole.tolist()
            ),
            "quad_uv": quad,
            "opening": opening,
        }
    return None


def _latest_role_image(
    run_name: str, run_dir: Path, role: str
) -> tuple[str, Path, float] | None:
    """Find the newest wrist evidence image for one logical role."""
    directory = run_dir / "wrist_grasp"
    if not directory.is_dir():
        return None
    images = [
        path for path in directory.glob(f"{role}.*.color.jpg") if path.is_file()
    ]
    if not images:
        return None
    latest = max(images, key=lambda path: path.stat().st_mtime)
    url = (
        f"/runs/{urllib.parse.quote(run_name)}/wrist_grasp/"
        f"{urllib.parse.quote(latest.name)}"
    )
    return url, latest, latest.stat().st_mtime


def _camera_streams(
    run_name: str,
    run_dir: Path,
    target: dict[str, Any] | None,
    camera_positions: dict[str, str],
    intrinsics_by_role: dict[str, dict[str, float]],
    reference_cameras: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Describe the latest image and target overlay for every camera."""
    live_path = run_dir / "live_cameras" / "camera_state.json"
    live = _read_json(live_path) or {}
    live_cameras = live.get("cameras", {})
    if not isinstance(live_cameras, dict):
        live_cameras = {}
    result = []
    for role in CAMERA_ROLE_ORDER:
        position = camera_positions.get(role, DEFAULT_CAMERA_POSITIONS[role])
        raw = live_cameras.get(position)
        meta = raw if isinstance(raw, dict) else {}
        image_url = None
        captured_at = meta.get("captured_at_unix_s")
        frame_id = meta.get("frame_id")
        mode = "snapshot"
        color_name = meta.get("color")
        if isinstance(color_name, str):
            candidate = run_dir / "live_cameras" / color_name
            if candidate.is_file():
                image_url = (
                    f"/runs/{urllib.parse.quote(run_name)}/live_cameras/"
                    f"{urllib.parse.quote(color_name)}"
                )
                age_s = time.time() - candidate.stat().st_mtime
                mode = "live" if age_s <= 2.0 else "snapshot"
        fallback = _latest_role_image(run_name, run_dir, role)
        if image_url is None and fallback is not None:
            image_url, _, modified = fallback
            captured_at = modified
        if image_url is None and role in reference_cameras:
            reference = reference_cameras[role]
            image_url = f"/reference-cameras/{role}"
            captured_at = reference.get("captured_at_unix_s")
            mode = "reference"
        target_pixel = None
        target_quad = None
        if target is not None:
            target_world = target.get("world_m")
            world_camera = _finite_matrix(meta.get("T_world_camera"), 4, 4)
            intrinsics = intrinsics_by_role.get(role)
            if (
                isinstance(target_world, list)
                and world_camera is not None
                and intrinsics is not None
            ):
                target_pixel = project_world_point(
                    world_camera, intrinsics, target_world
                )
                world_hole = _finite_matrix(target.get("world_hole_m"), 4, 4)
                opening = target.get("opening")
                if (
                    world_hole is not None
                    and isinstance(opening, dict)
                    and target_pixel is not None
                ):
                    target_quad = project_hole_quad(
                        world_camera,
                        intrinsics,
                        world_hole,
                        float(opening["long_mm"]) / 1000.0,
                        float(opening["short_mm"]) / 1000.0,
                    )
        if target_pixel is None and target is not None:
            if (
                target.get("role") == role
                and target.get("image_url") == image_url
            ):
                target_pixel = target.get("pixel_uv")
                target_quad = target.get("quad_uv")
        result.append(
            {
                "role": role,
                "label": CAMERA_ROLE_LABELS[role],
                "position": position,
                "image_url": image_url,
                "frame_id": frame_id,
                "captured_at_unix_s": captured_at,
                "mode": mode if image_url is not None else "waiting",
                "target_pixel_uv": target_pixel,
                "target_quad_uv": target_quad,
            }
        )
    return result


def _latest_wrist_image(run_name: str, run_dir: Path) -> dict[str, Any] | None:
    """Return the newest wrist RGB image when no target event is available."""
    directory = run_dir / "wrist_grasp"
    if not directory.is_dir():
        return None
    images = [path for path in directory.glob("*.color.jpg") if path.is_file()]
    if not images:
        return None
    latest = max(images, key=lambda path: path.stat().st_mtime)
    return {
        "image_url": (
            f"/runs/{urllib.parse.quote(run_name)}/wrist_grasp/"
            f"{urllib.parse.quote(latest.name)}"
        ),
        "modified_at_unix_s": latest.stat().st_mtime,
    }


def _event_summary(event: dict[str, Any]) -> dict[str, Any]:
    """Reduce one raw evidence event to fields useful to the operator."""
    event_type = str(event.get("event", "unknown"))
    label = EVENT_LABELS.get(event_type, event_type)
    role = event.get("role")
    fixture = event.get("fixture")
    stage = event.get("stage")
    parts = []
    if stage in STAGE_BY_KEY:
        parts.append(STAGE_BY_KEY[str(stage)].label)
    if role in ROLE_LABELS:
        parts.append(ROLE_LABELS[str(role)])
    if fixture in FIXTURE_LABELS:
        parts.append(FIXTURE_LABELS[str(fixture)])
    for key, prefix in (
        ("attempt", "尝试"),
        ("checkpoint", "检查点"),
        ("position_step_m", "位移步长"),
        ("rotation_step_rad", "姿态步长"),
        ("measured_distance_m", "距目标"),
        ("target_shift_m", "目标修正"),
        ("correction_norm_m", "XY 修正"),
        ("inlier_fraction", "内点率"),
        ("inlier_rmse_m", "拟合 RMSE"),
    ):
        value = event.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(
            float(value)
        ):
            continue
        unit = ""
        if key.endswith("_m"):
            unit = " mm"
        elif key.endswith("_rad"):
            unit = " rad"
        elif key == "inlier_fraction":
            value = float(value) * 100.0
            unit = "%"
        elif key == "attempt" or key == "checkpoint":
            value = int(value)
        else:
            value = float(value)
        if isinstance(value, float):
            parts.append(f"{prefix} {value:.3g}{unit}")
        else:
            parts.append(f"{prefix} {value}")
    error = event.get("error") or event.get("reason")
    if isinstance(error, str) and error:
        parts.append(error)
    return {
        "type": event_type,
        "label": label,
        "elapsed_s": event.get("elapsed_s"),
        "detail": " · ".join(parts),
    }


def _failure_stage(failure: str | None) -> str | None:
    """Extract a workflow stage key from a runtime failure message."""
    if not failure:
        return None
    match = _FAILURE_NODE_PATTERN.search(failure)
    if match is None:
        return None
    name = match.group(1)
    if name.endswith("_skill"):
        name = name[: -len("_skill")]
    if name.endswith("_act"):
        name = name[: -len("_act")]
    for suffix in ("_skill", "_act"):
        name = name.replace(suffix, "")
    return name if name in STAGE_BY_KEY else None


def _placement_action_evidence(
    events: list[dict[str, Any]], failure: str | None
) -> dict[str, Any] | None:
    """Separate measured insertion from independent pose acceptance."""
    insertion_index = None
    insertion = None
    for index in range(len(events) - 1, -1, -1):
        event = events[index]
        if event.get("event") == "skill_started":
            break
        stopped = event.get("event") == "bundle_insertion_force_stopped"
        if stopped or (
            event.get("event") == "bundle_force_insertion"
            and event.get("outcome") == "force_retracted"
            and failure
            and "Insertion force limit was reached" in failure
        ):
            depth = event.get("trigger_nominal_depth_m")
            force = event.get("vertical_force_delta_N")
            if not all(
                isinstance(value, (int, float)) and math.isfinite(value)
                for value in (depth, force)
            ):
                return None
            action = "停止" if stopped else "抬升"
            return {
                "action": "force_stopped" if stopped else "force_retracted",
                "action_label": f"{action}时距孔口深度 {depth * 1000:.2f} mm",
                "verification": "not_released",
                "verification_label": f"竖直力变化 {force:.2f} N，未松爪",
                "nominal_depth_mm": depth * 1000,
            }
        if (
            event.get("event") == "bundle_force_insertion"
            and event.get("outcome") == "reached"
        ):
            insertion_index = index
            insertion = event
            break
    if insertion_index is None or insertion is None:
        return None
    released = False
    verified = False
    detector_release = None
    retreated = False
    for event in events[insertion_index + 1 :]:
        event_type = event.get("event")
        if event_type == "placement_release_confirmed":
            released = True
            if (
                insertion.get("fixture") == event.get("location") == "detector"
                and insertion.get("role") == event.get("role") == "source_arm"
            ):
                detector_release = event.get("id")
        elif event_type == "placement_retreat_confirmed":
            retreated = bool(
                detector_release
                and event.get("identity") == detector_release
                and event.get("location") == "detector"
                and event.get("role") == "source_arm"
            )
        elif (
            event_type == "gripper"
            and event.get("opening") is True
        ):
            released = True
        elif event_type in (
            "seating_verified",
            "seating_verified_physical_insertion",
        ):
            verified = True
    timed_out = (
        isinstance(failure, str)
        and "independent seating verification timed out" in failure
    )
    if verified:
        verification = "passed"
    elif timed_out:
        verification = "timed_out"
    elif (
        retreated
        and isinstance(failure, str)
        and _failure_stage(failure) == "place_detector"
        and "Scene capture is " in failure
    ):
        verification = "capture_failed"
    else:
        verification = "pending" if released else "not_released"
    verification_labels = {
        "capture_failed": "检测台复核未取得有效相机帧",
        "timed_out": "独立精定位验收超时",
        "passed": "就座验收通过",
        "pending": "等待就座验收",
        "not_released": "尚未确认夹爪释放",
    }
    measured = insertion.get("measured_insertion_m")
    target = insertion.get("target_depth_m")
    return {
        "action": "inserted_released" if released else "inserted",
        "action_label": (
            "USB 已插入并释放" if released else "USB 已插入，释放待确认"
        ),
        "verification": verification,
        "verification_label": verification_labels[verification],
        "measured_insertion_mm": (
            float(measured) * 1000.0
            if isinstance(measured, (int, float))
            and math.isfinite(float(measured))
            else None
        ),
        "target_depth_mm": (
            float(target) * 1000.0
            if isinstance(target, (int, float))
            and math.isfinite(float(target))
            else None
        ),
        "frame_id": insertion.get("frame_id"),
    }


def build_state(
    runs_root: Path,
    run_dir: Path | None,
    events: list[dict[str, Any]],
    summary: dict[str, Any] | None,
    intrinsics_by_role: dict[str, dict[str, float]],
    camera_positions: dict[str, str] | None = None,
    reference_cameras: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a compact real-time state document for the browser."""
    if run_dir is None:
        return {
            "run": None,
            "status": "waiting",
            "status_label": "等待任务",
            "message": "尚未找到包含 evidence.jsonl 的任务目录",
            "stages": [],
            "events": [],
            "target": None,
            "image": None,
            "cameras": [],
            "metrics": {},
        }
    started_stages: list[str] = []
    for event in events:
        if event.get("event") != "skill_started":
            continue
        stage = event.get("stage")
        if isinstance(stage, str) and stage in STAGE_BY_KEY:
            started_stages.append(stage)
    completed_skills = []
    if summary is not None and isinstance(
        summary.get("completed_skills"), list
    ):
        completed_skills = [
            item
            for item in summary["completed_skills"]
            if isinstance(item, dict)
        ]
    completed_stages = {
        str(item.get("stage"))
        for item in completed_skills
        if isinstance(item.get("stage"), str)
    }
    current_stage = started_stages[-1] if started_stages else None
    status = "running"
    failure = None
    if summary is not None:
        failure = summary.get("failure")
        if summary.get("interrupted") is True:
            status = "interrupted"
        elif summary.get("success") is True:
            status = "success"
        elif summary.get("success") is False:
            status = "failed"
    elif events:
        status = "running"
    else:
        status = "waiting"
    failed_stage = _failure_stage(failure if isinstance(failure, str) else None)
    placement_action = _placement_action_evidence(
        events, failure if isinstance(failure, str) else None
    )
    seen_stages = set(started_stages)
    current_index = STAGE_INDEX.get(current_stage, -1)
    timeline = []
    for index, spec in enumerate(STAGES):
        stage_status = "pending"
        if spec.key in completed_stages:
            stage_status = "completed"
        elif status == "success" and spec.key in seen_stages:
            stage_status = "completed"
        elif spec.key == failed_stage:
            stage_status = (
                "warning"
                if spec.key == "place_detector"
                and placement_action is not None
                and placement_action["verification"]
                in ("timed_out", "capture_failed")
                else "failed"
            )
        elif spec.key == current_stage and status in (
            "running",
            "interrupted",
        ):
            stage_status = "running"
        elif (
            status != "success"
            and index < current_index
            and spec.key in seen_stages
        ):
            stage_status = "completed"
        timeline.append(
            {
                "key": spec.key,
                "label": spec.label,
                "short_label": spec.short_label,
                "status": stage_status,
                "number": index + 1,
            }
        )
    completed_count = sum(item["status"] == "completed" for item in timeline)
    progress_percent = (
        100.0
        if status == "success"
        else (100.0 * completed_count / len(STAGES))
    )
    latest_elapsed = 0.0
    for event in reversed(events):
        value = event.get("elapsed_s")
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            latest_elapsed = float(value)
            break
    status_labels = {
        "waiting": "等待任务",
        "running": "执行中",
        "success": "全部完成",
        "failed": "执行失败",
        "interrupted": "已中断",
    }
    run_name = run_dir.name
    target = _target_annotation(run_name, run_dir, events, intrinsics_by_role)
    image = (
        {
            "image_url": target["image_url"],
            "modified_at_unix_s": target.get("captured_at_unix_s"),
        }
        if target is not None
        else _latest_wrist_image(run_name, run_dir)
    )
    cameras = _camera_streams(
        run_name,
        run_dir,
        target,
        camera_positions or DEFAULT_CAMERA_POSITIONS,
        intrinsics_by_role,
        reference_cameras or {},
    )
    latest_held_sample = next(
        (
            event
            for event in reversed(events)
            if event.get("event") == "wrist_held_xy_sample"
        ),
        None,
    )
    usb_center = (
        _finite_vector(
            latest_held_sample.get("predicted_usb_center_world_m"), 3
        )
        if latest_held_sample is not None
        else None
    )
    target_world = target.get("world_m") if target is not None else None
    xy_error_mm = None
    if usb_center is not None and target_world is not None:
        xy_error_mm = 1000.0 * math.hypot(
            usb_center[0] - target_world[0],
            usb_center[1] - target_world[1],
        )
    usb_id = ""
    source_slot = None
    for item in reversed(completed_skills):
        if item.get("usb_id"):
            usb_id = str(item["usb_id"])
            break
    for item in reversed(completed_skills):
        if item.get("source_row") is not None:
            source_slot = [
                int(item.get("source_row", 0)),
                int(item.get("source_column", 0)),
            ]
            break
    recent = []
    for event in events[-MAX_RECENT_EVENTS:]:
        item = _event_summary(event)
        if isinstance(item["elapsed_s"], (int, float)):
            item["elapsed_s"] = float(item["elapsed_s"])
        recent.append(item)
    detail_event = _event_summary(events[-1]) if events else None
    active_label = (
        STAGE_BY_KEY[current_stage].label
        if current_stage in STAGE_BY_KEY
        else ("未开始" if not events else "工作流运行中")
    )
    result_status_label = status_labels[status]
    if status == "failed" and placement_action is not None:
        if placement_action["verification"] == "timed_out":
            result_status_label = "插入成功 · 验收超时"
        elif placement_action["verification"] == "capture_failed":
            result_status_label = "已释放 · 等待视觉复核"
        elif placement_action["action"] == "force_retracted":
            result_status_label = "力超限抬升 · 未松爪"
        elif placement_action["action"] == "force_stopped":
            result_status_label = "力超限停止 · 未松爪"
    return {
        "run": {
            "name": run_name,
            "modified_at_unix_s": _run_activity(run_dir),
            "modified_at": _iso_time(_run_activity(run_dir)),
        },
        "status": status,
        "status_label": result_status_label,
        "failure": failure,
        "placement_action": placement_action,
        "active_stage": current_stage,
        "active_stage_label": active_label,
        "active_detail": detail_event,
        "progress_percent": progress_percent,
        "completed_stage_count": completed_count,
        "total_stage_count": len(STAGES),
        "elapsed_s": latest_elapsed,
        "usb_id": usb_id,
        "source_slot": source_slot,
        "stages": timeline,
        "events": recent,
        "target": target,
        "image": image,
        "cameras": cameras,
        "metrics": {
            "visual_xy_error_mm": xy_error_mm,
            "usb_center_world_m": usb_center,
        },
    }


class RunMonitor:
    """Thread-safe bridge from append-only run evidence to browser state."""

    def __init__(
        self,
        runs_root: Path,
        *,
        fixed_run: str | None,
        intrinsics_by_role: dict[str, dict[str, float]],
        camera_positions: dict[str, str],
        reference_cameras: dict[str, dict[str, Any]],
    ) -> None:
        """Configure the run root and optional frozen run selection."""
        self.runs_root = runs_root.expanduser().resolve()
        self.fixed_run = fixed_run
        self.intrinsics_by_role = intrinsics_by_role
        self.camera_positions = camera_positions
        self.reference_cameras = reference_cameras
        self._lock = threading.Lock()
        self._caches: dict[str, EvidenceCache] = {}

    def runs(self) -> list[dict[str, Any]]:
        """Return available runs newest first."""
        return list_runs(self.runs_root)

    def state(self, run_name: str | None = None) -> dict[str, Any]:
        """Return state for a selected or automatically chosen run."""
        selected_name = self.fixed_run or run_name
        with self._lock:
            try:
                run_dir = resolve_run(self.runs_root, selected_name)
            except MonitorError as error:
                raise error
            events: list[dict[str, Any]] = []
            summary = None
            if run_dir is not None:
                evidence_path = run_dir / "evidence.jsonl"
                cache = self._caches.setdefault(run_dir.name, EvidenceCache())
                events = cache.read(evidence_path)
                summary = _read_json(run_dir / "run.json")
            return build_state(
                self.runs_root,
                run_dir,
                events,
                summary,
                self.intrinsics_by_role,
                self.camera_positions,
                self.reference_cameras,
            )

    def image(self, run_name: str, relative_path: str) -> Path:
        """Resolve an image for a selected run under the read-only policy."""
        run_dir = resolve_run(self.runs_root, run_name)
        if run_dir is None:
            raise MonitorError("No run is available")
        return resolve_wrist_image(run_dir, relative_path)

    def reference_camera(self, role: str) -> Path:
        """Resolve a validated accepted camera snapshot by logical role."""
        if role not in CAMERA_ROLE_ORDER or role not in self.reference_cameras:
            raise MonitorError("Reference camera does not exist")
        return self.reference_cameras[role]["path"]


class MonitorHandler(http.server.BaseHTTPRequestHandler):
    """Serve the read-only monitor UI and JSON endpoints."""

    server_version = "USBMonitor/1.0"
    monitor: RunMonitor
    ui_path: Path

    def do_HEAD(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        """Handle a HEAD request through the GET route without a body."""
        self._dispatch(head=True)

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        """Handle a GET request."""
        self._dispatch(head=False)

    def _dispatch(self, *, head: bool) -> None:
        """Route one read-only request."""
        parsed = urllib.parse.urlsplit(self.path)
        try:
            if parsed.path in ("/", "/index.html"):
                self._send_file(
                    self.ui_path,
                    "text/html; charset=utf-8",
                    head=head,
                )
                return
            if parsed.path == "/api/state":
                query = urllib.parse.parse_qs(parsed.query)
                run_name = query.get("run", [None])[0]
                self._send_json(
                    self.monitor.state(run_name),
                    head=head,
                )
                return
            if parsed.path == "/api/runs":
                self._send_json(
                    {"runs": self.monitor.runs()},
                    head=head,
                )
                return
            if parsed.path == "/api/health":
                self._send_json(
                    {
                        "ok": True,
                        "schema": "usb_task_monitor_v1",
                        "read_only": True,
                    },
                    head=head,
                )
                return
            if parsed.path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
                return
            if parsed.path.startswith("/reference-cameras/"):
                role = parsed.path.removeprefix("/reference-cameras/")
                image_path = self.monitor.reference_camera(role)
                content_type = (
                    mimetypes.guess_type(image_path.name)[0]
                    or "application/octet-stream"
                )
                self._send_file(image_path, content_type, head=head)
                return
            if parsed.path.startswith("/runs/"):
                pieces = parsed.path.split("/")
                if len(pieces) != 5:
                    raise MonitorError("Invalid image route")
                _, _, run_name, evidence_folder, filename = pieces
                if evidence_folder not in ALLOWED_RUN_IMAGE_FOLDERS:
                    raise MonitorError("Unsupported run asset")
                image_path = self.monitor.image(
                    urllib.parse.unquote(run_name),
                    (f"{evidence_folder}/{urllib.parse.unquote(filename)}"),
                )
                content_type = (
                    mimetypes.guess_type(image_path.name)[0]
                    or "application/octet-stream"
                )
                self._send_file(image_path, content_type, head=head)
                return
            self._send_json(
                {"error": "Not found"},
                status=http.server.HTTPStatus.NOT_FOUND,
                head=head,
            )
        except MonitorError as error:
            status = (
                http.server.HTTPStatus.NOT_FOUND
                if "does not exist" in str(error)
                else http.server.HTTPStatus.BAD_REQUEST
            )
            self._send_json(
                {"error": str(error)},
                status=status,
                head=head,
            )
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as error:  # noqa: BLE001 - keep monitor available
            self.log_error("monitor request failed: %s", error)
            self._send_json(
                {"error": f"{type(error).__name__}: {error}"},
                status=http.server.HTTPStatus.INTERNAL_SERVER_ERROR,
                head=head,
            )

    def _send_json(
        self,
        value: dict[str, Any],
        *,
        status: int = http.server.HTTPStatus.OK,
        head: bool,
    ) -> None:
        """Send a non-finite-safe JSON response."""
        payload = json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if not head:
            self.wfile.write(payload)

    def _send_file(
        self,
        path: Path,
        content_type: str,
        *,
        head: bool,
    ) -> None:
        """Send a local read-only asset with no caching for live images."""
        try:
            stat = path.stat()
            payload = path.read_bytes()
        except FileNotFoundError as error:
            raise MonitorError(f"Asset does not exist: {path}") from error
        self.send_response(http.server.HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Last-Modified",
            self.date_time_string(stat.st_mtime),
        )
        self.end_headers()
        if not head:
            self.wfile.write(payload)

    def log_message(self, format: str, *args: object) -> None:
        """Suppress routine half-second polling from the terminal."""
        del format, args


def start_console(
    supervisor: usb_supervisor.Supervisor, config: Path, port: int
) -> http.server.ThreadingHTTPServer:
    """Serve a single in-process job only on this machine's loopback."""
    directory = supervisor.directory

    class Handler(MonitorHandler):
        """Keep control endpoints out of the standalone read-only monitor."""

        def end_headers(self) -> None:
            """Prevent cross-site framing of the local control panel."""
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            super().end_headers()

        def _local(self) -> bool:
            return self.headers.get("Host") in {
                f"127.0.0.1:{self.server.server_port}",
                f"localhost:{self.server.server_port}",
            }

        def _dispatch(self, *, head: bool) -> None:
            if not self._local():
                self.send_error(403)
                return
            url = urllib.parse.urlsplit(self.path)
            if url.path == "/operator.js":
                self._send_file(
                    self.ui_path.with_name("operator.js"),
                    "text/javascript; charset=utf-8",
                    head=head,
                )
            elif url.path == "/api/operator":
                query = urllib.parse.parse_qs(url.query)
                revision = query.get("revision", [""])[0]
                view = supervisor.status(revision)
                if view["phase"] in ("finished", "stopped"):
                    view["terminal"] = self.monitor.state()
                self._send_json(view, head=head)
                if "terminal" in view and not head:
                    supervisor.reported.set()
            elif url.path == "/api/health":
                self._send_json(
                    {
                        "ok": True,
                        "schema": "usb_console_v1",
                        "read_only": False,
                    },
                    head=head,
                )
            elif url.path == "/api/runs":
                self._send_json(
                    {
                        "runs": [
                            item
                            for item in self.monitor.runs()
                            if item["name"] == directory.name
                        ]
                    },
                    head=head,
                )
            else:
                super()._dispatch(head=head)

        def do_POST(self) -> None:
            """Require a local same-origin JSON request and a live revision."""
            if (
                not self._local()
                or self.path != "/api/operator"
                or self.headers.get("Origin")
                != f"http://{self.headers['Host']}"
                or self.headers.get_content_type() != "application/json"
            ):
                self.send_error(403)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 8192:
                    raise ValueError("请求长度无效")
                data = json.loads(self.rfile.read(size))
                if not isinstance(data, dict):
                    raise ValueError("请求格式无效")
                result = supervisor.request(data)
            except (ValueError, TypeError, KeyError) as error:
                self._send_json(
                    {"error": str(error)},
                    status=http.HTTPStatus.BAD_REQUEST,
                    head=False,
                )
                return
            self._send_json(result, head=False)

    Handler.monitor = RunMonitor(
        directory.parent,
        fixed_run=directory.name,
        intrinsics_by_role=load_camera_intrinsics(
            config, DEFAULT_CAMERA_EVIDENCE
        ),
        camera_positions=load_camera_positions(config),
        reference_cameras={},
    )
    Handler.ui_path = Path(__file__).with_name("monitor_ui.html")
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"USB 交互调度 http://127.0.0.1:{server.server_port}/", flush=True)
    return server


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse command-line options for the monitor."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_RUNS_ROOT,
        help=f"Run directory root (default: {DEFAULT_RUNS_ROOT})",
    )
    parser.add_argument(
        "--run",
        help="Freeze the monitor on one run name; default follows newest",
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help=f"Listen address (default: {DEFAULT_HOST})",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"Listen port (default: {DEFAULT_PORT})",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Hardware config used only to map wrist camera roles",
    )
    parser.add_argument(
        "--camera-evidence",
        type=Path,
        default=DEFAULT_CAMERA_EVIDENCE,
        help="Accepted camera snapshot containing wrist intrinsics",
    )
    return parser.parse_args(argv)


def _monitor_running(host: str, port: int) -> bool:
    """Identify a read-only USB monitor without following redirects."""
    connection = http.client.HTTPConnection(host, port, timeout=1.0)
    try:
        connection.request("GET", "/api/health")
        response = connection.getresponse()
        if response.status != 200:
            return False
        data = json.loads(response.read(4096))
        return (
            isinstance(data, dict)
            and data.get("schema") == "usb_task_monitor_v1"
            and data.get("ok") is True
            and data.get("read_only") is True
        )
    except (OSError, http.client.HTTPException, ValueError):
        return False
    finally:
        connection.close()


def main(argv: list[str] | None = None) -> int:
    """Run the read-only monitor HTTP server."""
    args = _parse_args(argv)
    if not args.root.expanduser().is_dir():
        print(f"任务目录不存在：{args.root}", flush=True)
        return 2
    ui_path = Path(__file__).with_name("monitor_ui.html")
    if not ui_path.is_file():
        print(f"监控界面文件不存在：{ui_path}", flush=True)
        return 2
    intrinsics = load_camera_intrinsics(args.config, args.camera_evidence)
    camera_positions = load_camera_positions(args.config)
    reference_cameras = load_reference_cameras(
        args.config, args.camera_evidence
    )
    monitor = RunMonitor(
        args.root,
        fixed_run=args.run,
        intrinsics_by_role=intrinsics,
        camera_positions=camera_positions,
        reference_cameras=reference_cameras,
    )
    MonitorHandler.monitor = monitor
    MonitorHandler.ui_path = ui_path
    host = "127.0.0.1" if args.host in ("", "0.0.0.0") else args.host
    url = f"http://{host}:{args.port}/"
    try:
        server = http.server.ThreadingHTTPServer(
            (args.host, args.port), MonitorHandler
        )
    except OSError as error:
        if error.errno != errno.EADDRINUSE:
            raise
        if _monitor_running(host, args.port):
            print(
                f"监控已在运行，请打开 {url}（沿用已有服务的设置）", flush=True
            )
            return 0
        print(f"端口 {args.port} 已占用，请用 --port 指定其他端口", flush=True)
        return 2
    server.daemon_threads = True
    print(
        f"USB task monitor: {url}",
        flush=True,
    )
    print(f"Runs root: {args.root}", flush=True)
    print(
        "Read-only: no robot SDK, motion, gripper, or tool commands",
        flush=True,
    )
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
