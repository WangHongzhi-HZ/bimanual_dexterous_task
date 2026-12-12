#!/home/ym-gpu-3/miniforge3/bin/python
"""Run contact control in image registered raw capture layouts."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.spatial import transform as spatial_transform

from assets import viewer as assets_viewer
from replay import fit_capture_replay
from replay import prepare_raw_captures
from simulation import usb_cycle
from simulation import visual_cycle

OUT = prepare_raw_captures.ROOT / "simulation/usb_cycle/raw_layouts"


class RawLayoutEnv(visual_cycle.VisualCycleEnv):
    """Reset dynamics into an image registered raw capture layout."""

    def __init__(
        self,
        capture: str,
        directory: Path,
        record_video: bool = True,
    ) -> None:
        """Initialize the configured task state.

        Args:
            capture: Capture for this operation.
            directory: Directory containing the scene, trace, and acceptance
                report.
            record_video: Whether to export the virtual head camera video.
        """
        self.raw_profile = next(
            p
            for p in json.loads(prepare_raw_captures.PROFILES.read_text())[
                "captures"
            ]
            if p["name"] == capture
        )
        self.raw_report = json.loads(
            (prepare_raw_captures.OUT / capture / "report.json").read_text()
        )
        super().__init__(
            0,
            "raw_layout",
            tuple(self.raw_profile["active_slot"]),
            directory,
            "none",
            record_video,
        )

    def reset(self) -> None:
        """Reset all physical state and task confirmation history.

        Raises:
            ValueError: Input values violate the required conventions.
            usb_cycle.TaskFailure: The required task or environment
                condition is unavailable.
        """
        super().reset()
        for fixture in ("source", "output"):
            old = self.trays[fixture]
            new = np.array(self.raw_report["trays"][fixture]["T_world_tray"])
            delta = new @ np.linalg.inv(old)
            b = self.id("body", fixture)
            self.model.body_pos[b] = new[:3, 3]
            self.model.body_quat[b] = spatial_transform.Rotation.from_matrix(
                new[:3, :3]
            ).as_quat()[[3, 0, 1, 2]]
            for g in self.visual_poses:
                name = mujoco.mj_id2name(
                    self.model, mujoco.mjtObj.mjOBJ_GEOM, g
                )
                if name.startswith("visual_" + fixture):
                    current = usb_cycle.pose(
                        self.model.geom_pos[g].copy(),
                        spatial_transform.Rotation.from_quat(
                            self.model.geom_quat[g][[1, 2, 3, 0]]
                        ).as_matrix(),
                    )
                    moved = delta @ current
                    self.model.geom_pos[g] = moved[:3, 3]
                    self.model.geom_quat[g] = (
                        spatial_transform.Rotation.from_matrix(
                            moved[:3, :3]
                        ).as_quat()[[3, 0, 1, 2]]
                    )
            self.layout_changes[fixture] = [
                float(new[0, 3] - old[0, 3]),
                float(new[1, 3] - old[1, 3]),
                float(
                    spatial_transform.Rotation.from_matrix(
                        delta[:3, :3]
                    ).as_euler("xyz")[2]
                ),
            ]
            self.trays[fixture] = new
        placements = [{"fixture": "source", "slot": list(self.slot)}]
        for fixture, slots in self.raw_profile["initial_slots"].items():
            for slot in slots:
                if fixture == "source" and tuple(slot) == self.slot:
                    continue
                placements.append({"fixture": fixture, "slot": slot})
        # In the extraction recording usb_0 starts in the detector. For this
        # fresh full-cycle experiment it is explicitly restored to source slot.
        if len(placements) != 12:
            raise ValueError(("Raw layout occupancy does not define 12 USBs."))
        mujoco.mj_resetData(self.model, self.data)
        self.placements = []
        for i, item in enumerate(placements):
            target = self.slot_pose(item["fixture"], item["slot"])
            target[2, 3] += 0.0001
            j = self.id("joint", f"usb_{i}_free")
            adr = self.model.jnt_qposadr[j]
            self.data.qpos[adr : adr + 3] = target[:3, 3]
            self.data.qpos[adr + 3 : adr + 7] = (
                spatial_transform.Rotation.from_matrix(
                    target[:3, :3]
                ).as_quat()[[3, 0, 1, 2]]
            )
            self.placements.append({"body": f"usb_{i}", **item})
        with np.load(
            prepare_raw_captures.OUT
            / self.raw_profile["name"]
            / "reference.npz"
        ) as a:
            q = a["qpos_head_aligned"][0]
        fit_capture_replay.set_robot(self.model, self.data, q, [0.79, 0.79])
        self.qcmd = self.data.qpos[self.aq].copy()
        self.jawcmd = np.array([0.79, 0.79])
        self.data.ctrl[self.aa] = self.qcmd
        self.data.ctrl[self.ja] = np.repeat(self.jawcmd, 2)
        self.events, self.samples, self.phase_metrics = [], [], []
        self.last_logged = -1.0
        self.max_ncon = 0
        self.minimum_distance = 0.0
        self.max_forbidden_force = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.indicator.set(0)
        self.observe()
        if self.data.ncon > 2000:
            raise usb_cycle.TaskFailure(
                "Raw layout reset has excessive initial contacts."
            )


def run(capture: str) -> dict[str, Any]:
    """Run and audit a new physical trial in one registered layout.

    Args:
        capture: Capture for this operation.

    Returns:
        Computed coordinates or samples in the established frame convention.
    """
    executed_source = Path(__file__).read_bytes()
    base = OUT / capture
    directory = base
    attempt = 1
    while directory.exists() and any(directory.iterdir()):
        attempt += 1
        directory = OUT / f"{capture}_attempt{attempt:02d}"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "executed_raw_layout_controller.py").write_bytes(
        executed_source
    )
    calibration_source = prepare_raw_captures.OUT / capture / "report.json"
    (directory / "raw_capture_calibration.json").write_bytes(
        calibration_source.read_bytes()
    )
    assets_viewer.configure_renderer("gpu")
    env = RawLayoutEnv(capture, directory)
    start = time.perf_counter()
    failure = None
    try:
        env.run_cycle()
    except usb_cycle.TaskFailure as error:
        failure = str(error)
        print("FAILED:", failure, flush=True)
    report = env.finish(failure, time.perf_counter() - start)
    report.update(
        raw_capture=capture,
        experiment_kind=(
            "New full contact task in image-registered "
            "raw-capture tray layout, not recorded joint "
            "replay and not a held-out benchmark."
        ),
        raw_calibration_report_sha256=hashlib.sha256(
            (prepare_raw_captures.OUT / capture / "report.json").read_bytes()
        ).hexdigest(),
        raw_layout_controller_sha256=hashlib.sha256(
            executed_source
        ).hexdigest(),
        initial_occupancy_assumptions=env.raw_profile["occluded_occupancy"],
        extraction_recording_reset=(
            "For extraction-stage capture, restore active USB "
            "from detector to its source slot before a fresh "
            "full-cycle trial."
        ),
        virtual_camera_scope=(
            "Retain validated virtual head-camera profile. "
            "Independently fitted dated RGB poses differ by "
            "less than 0.6 mm; no current-host physical "
            "cameras used."
        ),
        remaining_oracle=(
            "Planning still uses known registered fixture and "
            "simulated payload poses. This is not full "
            "image-only grasp/USB localization."
        ),
        scene_sha256=hashlib.sha256(
            (directory / "scene.xml").read_bytes()
        ).hexdigest(),
        directory=str(directory),
    )
    usb_cycle.save(directory / "report.json", report)
    from evaluation import audit_visual_cycle

    audit_visual_cycle.audit(directory)
    visual = json.loads(
        (directory / "independent_visual_audit.json").read_text()
    )
    physical = json.loads(
        (directory / "independent_physical_window_audit.json").read_text()
    )
    accepted = bool(report["success"] and visual["pass"] and physical["pass"])
    summary = {
        "capture": capture,
        "directory": str(directory),
        "success": accepted,
        "controller_success": report["success"],
        "failure": failure,
        "independent_visual_audit": visual,
        "independent_physical_audit": physical,
        "real_hardware_trial": False,
    }
    usb_cycle.save(directory / "raw_layout_summary.json", summary)
    print(
        json.dumps(
            {
                "capture": capture,
                "success": accepted,
                "failure": failure,
                "output": str(directory),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """Run the module command line interface.

    Args:
        argv: Command arguments; None reads the process command line.

    Returns:
        Process exit status; zero indicates success.
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action", choices=("run", "view", "audit"), default="run", nargs="?"
    )
    p.add_argument(
        "--capture",
        choices=("20261109_143442", "20261116_214943", "both"),
        default="both",
    )
    p.add_argument("--directory", type=Path)
    p.add_argument(
        "--camera",
        choices=("head", "free", "source-wrist", "destination-wrist"),
        default="head",
    )
    p.add_argument("--speed", type=float, default=1.0)
    a = p.parse_args()
    captures = (
        ["20261109_143442", "20261116_214943"]
        if a.capture == "both"
        else [a.capture]
    )
    if a.speed <= 0:
        p.error("--speed must be positive.")
    if a.action == "view":
        if len(captures) != 1:
            p.error("view requires --capture.")
        directory = a.directory or OUT / captures[0]
        usb_cycle.playback(directory, "gpu", a.camera, a.speed, True)
    elif a.action == "audit":
        from evaluation import audit_visual_cycle

        results = [
            audit_visual_cycle.audit(a.directory or OUT / capture)
            for capture in captures
        ]
        print(
            json.dumps(
                {
                    "passes": sum(r["pass"] for r in results),
                    "trials": len(results),
                    "results": results,
                },
                ensure_ascii=False,
                indent=2,
            ),
            flush=True,
        )
        raise SystemExit(0 if all(r["pass"] for r in results) else 1)
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        results = [run(c) for c in captures]
        usb_cycle.save(OUT / "summary.json", results)
        from replay import prepare_raw_captures

        profiles = json.loads(prepare_raw_captures.PROFILES.read_text())[
            "captures"
        ]
        prepare_raw_captures.write_summary(
            [
                json.loads(
                    (
                        prepare_raw_captures.OUT / p["name"] / "report.json"
                    ).read_text()
                )
                for p in profiles
                if (
                    prepare_raw_captures.OUT / p["name"] / "report.json"
                ).exists()
            ]
        )
        from urllib import parse as url_parse

        lines = [
            "# 原始记录布局的全物理转运试验",
            "",
            (
                "基于原始图像拟合的料盘位置重新执行接触任务；"
                "不是原始关节轨迹回放。抓取规划仍使用仿真物体位姿。"
            ),
            "",
        ]
        for result in results:
            path = Path(result["directory"]) / "visual_feedback.mp4"
            lines.append(
                (
                    ("[")
                    + format(result["capture"], "")
                    + (
                        " GPU 物理转运视频](vscode://"
                        "gordon-vidal.video-preview-enhanced/"
                        "open?frame=1&file="
                    )
                    + format(url_parse.quote(str(path), safe=""), "")
                    + (")")
                )
            )
            lines += [
                "",
                (
                    ("控制器报告 success=")
                    + format(result["success"], "")
                    + ("，failure=")
                    + format(result["failure"], "")
                    + ("。详见同目录独立审计。")
                ),
                "",
            ]
        (OUT / "视频检查入口.md").write_text("\n".join(lines))
        raise SystemExit(0 if all(r["success"] for r in results) else 1)

    return 0


if __name__ == "__main__":
    sys.exit(main())
