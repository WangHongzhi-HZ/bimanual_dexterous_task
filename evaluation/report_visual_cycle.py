"""Summarize the current task run with figures and video preview links."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from urllib import parse as url_parse

import cv2
import numpy as np

from simulation import usb_cycle
from simulation import visual_cycle


def preview_url(
    paths: Sequence[Path], frame: int, compare: bool = False
) -> str:
    """Build a video preview URL for one video or a synced comparison.

    Args:
        paths: Paths for this operation.
        frame: Frame for this operation.
        compare: Compare for this operation.

    Returns:
        Formatted value in the existing external representation.
    """
    authority = os.environ.get("VSCODE_REMOTE_AUTHORITY")
    base = "vscode://gordon-vidal.video-preview-enhanced/"
    url = base + ("compare" if compare else "open") + f"?frame={frame}"
    if compare:
        url += "&mode=grid"
    for path in paths:
        resource = (
            f"vscode-remote://{authority}{path.resolve()}"
            if authority
            else str(path.resolve())
        )
        url += ("&uri=" if authority else "&file=") + url_parse.quote(
            resource, safe=""
        )
    return url


def main(argv: Sequence[str] | None = None) -> int:
    """Run the module command line interface.

    Args:
        argv: Command arguments; None reads the process command line.

    Returns:
        Process exit status; zero indicates success.

    Raises:
        RuntimeError: The required task or environment condition is
            unavailable.
    """
    development = visual_cycle.OUT / "development_0000"
    report = json.loads((development / "report.json").read_text())
    dev_audit = json.loads(
        (development / "independent_visual_audit.json").read_text()
    )
    raw_path = usb_cycle.OUT / "raw_layouts/summary.json"
    raw_layouts = json.loads(raw_path.read_text()) if raw_path.exists() else []
    summary = {
        "development_pass": dev_audit["pass"],
        "raw_layout_runs": len(raw_layouts),
        "raw_layout_passes": sum(
            bool(r["independent_visual_audit"]["pass"])
            and bool(r["independent_physical_audit"]["pass"])
            for r in raw_layouts
        ),
        "first_visual_green_s": dev_audit[
            ("first_visual_green_confirmation_s")
        ],
        "handoff_s": report["visual_handoff_authorized"]["time_s"],
        "simulation_duration_s": report["simulation_seconds"],
        "development_final_position_error_mm": dev_audit[
            "final_position_error_mm"
        ],
        "all_matching_slots": bool(dev_audit["same_output_slot"])
        and all(
            r["independent_visual_audit"]["same_output_slot"]
            for r in raw_layouts
        ),
        "scope": "Current task runs only; historical test files removed.",
        "input": "MuJoCo virtual head camera, GPU RGB",
        "physical_host_cameras_used": False,
        "real_trial_completed": False,
        "planning_pose_source": "Exact simulator object/fixture poses",
        "support_observation": ("Every-step contact impulse, 100 ms window"),
    }
    usb_cycle.save(visual_cycle.OUT / "acceptance_summary.json", summary)
    if not dev_audit["pass"]:
        raise SystemExit("Current visual task audit did not pass")

    cap = cv2.VideoCapture(str(development / "visual_feedback.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    images = []
    for timestamp in [
        0,
        13.6,
        summary["first_visual_green_s"],
        summary["handoff_s"],
        40.4,
        57.5,
    ]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, round(timestamp * fps))
        ok, image = cap.read()
        if not ok:
            raise RuntimeError(f"Missing video frame at {timestamp}")
        images.append(cv2.resize(image, (640, 360)))
    cap.release()
    cv2.imwrite(
        str(visual_cycle.OUT / "visual_cycle_montage.jpg"),
        np.vstack([np.hstack(images[:3]), np.hstack(images[3:])]),
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    case = development
    with np.load(case / "trace.npz") as a:
        trace = {k: a[k] for k in a.files}
    with np.load(case / "support_impulses.npz") as a:
        support = {k: a[k] for k in a.files}
    records = json.loads((case / "vision_records.json").read_text())
    fig, axs = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    t = trace["time"]
    axs[0].plot(t, trace["usb_pose"][:, 2, 3] * 1000)
    axs[0].set_ylabel("USB centre Z (mm)")
    axs[1].plot(
        t,
        trace["supports_N"][:, 1],
        alpha=0.45,
        label="Instant detector support",
    )
    axs[1].plot(
        support["time"],
        support["support_mean_N"][:, 1],
        label="100 ms impulse mean",
    )
    axs[1].set_ylim(-0.005, 0.13)
    axs[1].set_ylabel("Support force (N)")
    axs[1].legend()
    vt = np.array([r["time_s"] for r in records])
    codes = {"off": 0, "green": 1, "blue": 2, "unknown": 3}
    axs[2].step(
        vt, [codes[r["observation"]["state"]] for r in records], where="post"
    )
    axs[2].set_yticks([0, 1, 2, 3], ["Off", "Green", "Blue", "Unknown"])
    axs[2].set_ylabel("RGB observation")
    axs[3].step(vt, [r["gate"]["handoff_ready"] for r in records], where="post")
    axs[3].set_yticks([0, 1], ["Wait", "Ready"])
    axs[3].set_ylabel("Visual gate")
    axs[3].set_xlabel("Simulation time (s)")
    for ax in axs:
        ax.grid(alpha=0.25)
    fig.suptitle(
        (
            "Current task: contact support, rendered RGB "
            "and handoff feedback"
        )
    )
    fig.tight_layout()
    fig.savefig(visual_cycle.OUT / "visual_feedback_diagnostics.png", dpi=160)
    plt.close(fig)

    frame = round(summary["handoff_s"] * fps) + 1
    videos = [development / "visual_feedback.mp4"]
    preview = [
        "# 视觉闭环视频检查",
        "",
        f"正常试验的交接时刻约 {summary['handoff_s']:.1f} 秒，第 {frame} 帧。",
        "",
        f"[打开正常试验交接帧]({preview_url(videos[:1], frame)})",
        "",
        (
            "以上深链接使用 Video Preview Enhanced 扩展。在 "
            "Markdown Preview 中点击。"
        ),
        "",
        "[正常视频](development_0000/visual_feedback.mp4)",
        "",
        (
            "当前任务在 RGB 绿灯及机械臂退出条件满足后放行。"
            "两套原始布局的任务视频见 ../../raw_layouts/视频检查入口.md。"
            "当前使用虚拟相机，"
            "未完成真机验收。"
        ),
    ]
    (visual_cycle.OUT / "视频检查入口.md").write_text("\n".join(preview) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    return 0


if __name__ == "__main__":
    sys.exit(main())
