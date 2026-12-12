#!/home/ym/.local/share/bimanual-dexterous-tasks/gap-venv/bin/python
"""Interactive read-only head camera realignment helper.

Streams live frames from the head Intel RealSense camera and compares them
against a pre-collision reference frame, highlighting pixel and edge
differences so an operator can physically adjust the camera mount back into
alignment. Never connects to robot arms or sends motion commands.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import http.server
import json
import os
import socket
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from PIL import ImageDraw
from PIL import ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim2real import camera as realsense_camera  # noqa: E402

DEFAULT_CONFIG = Path("/home/ym/usb_cycle_real/hardware.run.json")
DEFAULT_REFERENCE = Path(
    "/home/ym/usb_cycle_real/camera.before-rerun.20261211.v2/head_color.jpg"
)
ALT_REFERENCE = Path(
    "/home/ym/usb_cycle_real/capture.scene.v2/head_color.png"
)
DEFAULT_SNAPSHOT_DIR = Path("/home/ym/usb_cycle_real/align_snapshots")
CHINESE_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
)

VIEW_MODES = ("diff_highlight", "redcyan", "heatmap", "edge", "quad")
VIEW_MODE_LABELS = {
    "diff_highlight": "差异高亮叠加",
    "redcyan": "红青双色叠图",
    "heatmap": "差异热力图",
    "edge": "双色轮廓对齐",
    "quad": "四分屏综合",
}

# Static tabletop + fixtures ROI (x0, y0, x1, y1) that excludes the upper-left
# and upper-right arm corners in the 14:59 reference frame.
STATIC_ROI = (210, 120, 1080, 700)
REFERENCE_LINES = (
    (36, (0, 235, 255), "y=36 铝型材参考线"),
    (243, (255, 229, 0), "y=243 NG盒上沿"),
    (424, (82, 82, 255), "y=424 托盘上沿"),
)


@dataclasses.dataclass
class AlignMetrics:
    """Real-time alignment measurements for one live frame."""

    du_px: float
    dv_px: float
    phase_response: float
    mae_gray: float
    edge_overlap: float
    table_tilt_deg: float | None
    table_z0_mm: float | None
    status: str
    hint: str
    fps: float
    updated_at: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize metrics for JSON status responses and snapshots."""
        return dataclasses.asdict(self)


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a Chinese-capable TrueType font with fallback to Pillow default."""
    for candidate in CHINESE_FONT_CANDIDATES:
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _load_reference_bgr(path: Path) -> np.ndarray:
    """Load a BGR reference image from an image file or capture directory."""
    resolved = path.expanduser()
    if resolved.is_dir():
        for name in ("head_color.png", "head_color.jpg"):
            candidate = resolved / name
            if candidate.is_file():
                resolved = candidate
                break
    image = cv2.imread(str(resolved), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Cannot read reference image: {resolved}")
    return image


def _load_reference_arm_mask(
    reference_path: Path,
    shape: tuple[int, int],
    intrinsics: tuple[float, float, float, float] | None,
    world_camera: np.ndarray | None,
) -> np.ndarray:
    """Build a mask of above-table arm pixels in the reference frame."""
    height, width = shape
    empty = np.zeros((height, width), dtype=bool)
    if intrinsics is None or world_camera is None:
        return empty
    ref_dir = (
        reference_path.expanduser()
        if reference_path.expanduser().is_dir()
        else reference_path.expanduser().parent
    )
    depth_m: np.ndarray | None = None
    depth_png = ref_dir / "head_depth_mm.png"
    depth_npz = ref_dir / "head_rgbd.npz"
    if depth_png.is_file():
        raw = cv2.imread(str(depth_png), cv2.IMREAD_UNCHANGED)
        if raw is not None and raw.shape[:2] == (height, width):
            depth_m = raw.astype(np.float32) * 0.001
    elif depth_npz.is_file():
        with np.load(depth_npz, allow_pickle=False) as packet:
            raw = packet["depth"]
            meta = json.loads(str(packet["metadata"].item()))
            scale = float(meta.get("depth_scale_m", 0.001))
            if raw.shape[:2] == (height, width):
                depth_m = raw.astype(np.float32) * scale
    if depth_m is None:
        return empty
    fx, fy, cx, cy = intrinsics
    ys, xs = np.mgrid[0:height, 0:width]
    valid = np.isfinite(depth_m) & (depth_m > 0.12) & (depth_m < 1.30)
    xc = (xs - cx) * depth_m / fx
    yc = (ys - cy) * depth_m / fy
    z_world = (
        world_camera[2, 0] * xc
        + world_camera[2, 1] * yc
        + world_camera[2, 2] * depth_m
        + world_camera[2, 3]
    )
    # Mask objects higher than 55 mm above the tabletop (e.g. arms, not trays).
    arm = valid & (z_world > 0.055)
    # Restrict arm masking to the left/right edges so tabletop USBs/NG box stay.
    edge_zone = (xs < int(width * 0.30)) | (xs > int(width * 0.72))
    arm &= edge_zone
    if not np.any(arm):
        return empty
    dilated = cv2.dilate(
        arm.astype(np.uint8) * 255, np.ones((23, 23), dtype=np.uint8)
    )
    return dilated > 0


def _load_head_config(
    config_path: Path,
) -> tuple[dict[str, Any], np.ndarray | None, tuple[float, float, float, float] | None]:
    """Load head camera stream settings and calibrated world transform."""
    data = json.loads(config_path.expanduser().read_text(encoding="utf-8"))
    head_cfg = data["perception"]["cameras"]["head"]
    transform = data["perception"].get("T_world_head_camera")
    world_camera = (
        np.asarray(transform, dtype=np.float64)
        if transform is not None
        else None
    )
    intr_cfg = data["perception"].get("head_camera_intrinsics", {}).get("color")
    intrinsics = (
        (
            float(intr_cfg["fx"]),
            float(intr_cfg["fy"]),
            float(intr_cfg["cx"]),
            float(intr_cfg["cy"]),
        )
        if isinstance(intr_cfg, dict)
        else None
    )
    return head_cfg, world_camera, intrinsics


def _gradient_magnitude(gray: np.ndarray) -> np.ndarray:
    """Compute Sobel gradient magnitude for illumination-robust alignment."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def _estimate_table_plane(
    depth_m: np.ndarray | None,
    intrinsics: tuple[float, float, float, float] | None,
    world_camera: np.ndarray | None,
) -> tuple[float | None, float | None]:
    """Estimate tabletop tilt (deg) and origin height z0 (mm) in world frame."""
    if depth_m is None or intrinsics is None or world_camera is None:
        return None, None
    fx, fy, cx, cy = intrinsics
    height, width = depth_m.shape
    ys, xs = np.mgrid[180 : min(680, height) : 12, 150 : min(1130, width) : 12]
    zs = depth_m[ys, xs]
    valid = np.isfinite(zs) & (zs > 0.35) & (zs < 1.15)
    if int(valid.sum()) < 80:
        return None, None
    xc = (xs[valid] - cx) * zs[valid] / fx
    yc = (ys[valid] - cy) * zs[valid] / fy
    pts_cam = np.column_stack([xc, yc, zs[valid], np.ones(int(valid.sum()))])
    pts_world = (world_camera @ pts_cam.T).T[:, :3]
    table_pts = pts_world[
        (pts_world[:, 2] > -0.045) & (pts_world[:, 2] < 0.020)
    ]
    if len(table_pts) < 60:
        return None, None
    design = np.column_stack(
        [table_pts[:, 0], table_pts[:, 1], np.ones(len(table_pts))]
    )
    coef, _, _, _ = np.linalg.lstsq(design, table_pts[:, 2], rcond=None)
    tilt_deg = float(np.degrees(np.arctan(np.hypot(coef[0], coef[1]))))
    z0_mm = float(coef[2] * 1000.0)
    return tilt_deg, z0_mm


def _build_status_and_hint(
    du_px: float,
    dv_px: float,
    tilt_deg: float | None,
) -> tuple[str, str]:
    """Produce human-readable alignment status and physical nudge directions."""
    tilt_ok = tilt_deg is None or tilt_deg <= 1.0
    tilt_close = tilt_deg is None or tilt_deg <= 1.8
    if abs(du_px) <= 2.0 and abs(dv_px) <= 2.0 and tilt_ok:
        return "ALIGNED", "已基本对齐！可锁紧支架并复测观测"
    if abs(du_px) <= 5.0 and abs(dv_px) <= 5.0 and tilt_close:
        status = "CLOSE"
    else:
        status = "ADJUST"

    actions: list[str] = []
    if dv_px > 2.0:
        actions.append(f"镜头向下压 (Δv={dv_px:+.1f}px)")
    elif dv_px < -2.0:
        actions.append(f"镜头向上抬 (Δv={dv_px:+.1f}px)")
    if du_px > 2.0:
        actions.append(f"镜头向右转 (Δu={du_px:+.1f}px)")
    elif du_px < -2.0:
        actions.append(f"镜头向左转 (Δu={du_px:+.1f}px)")
    if not actions and tilt_deg is not None and tilt_deg > 1.0:
        actions.append(f"微调俯仰使桌面倾角≤1.0° (当前{tilt_deg:.2f}°)")
    return status, "，".join(actions) if actions else "保持微调"


class AlignmentEngine:
    """Computes live vs reference visual overlays and alignment metrics."""

    def __init__(
        self,
        reference_path: Path,
        world_camera: np.ndarray | None,
        ref_intrinsics: tuple[float, float, float, float] | None = None,
    ) -> None:
        """Initialize reference buffers and precomputed edge/gradient maps."""
        self.world_camera = world_camera
        self._ref_intrinsics = ref_intrinsics
        self._lock = threading.Lock()
        self.mode = "diff_highlight"
        self.diff_gain = 3.0
        self.diff_threshold = 22
        self.show_ref_lines = True
        self.show_hud = True
        self.reference_path = reference_path
        self._font_title = _load_font(22)
        self._font_body = _load_font(18)
        self._font_small = _load_font(15)
        self._hanning: np.ndarray | None = None
        self._frame_count = 0
        self._last_tilt: float | None = None
        self._last_z0: float | None = None
        self._last_fps_ts = time.monotonic()
        self._fps = 0.0
        self.set_reference(reference_path)

    def set_reference(self, reference_path: Path) -> None:
        """Load and precompute reference features for a new baseline image."""
        ref_bgr = _load_reference_bgr(reference_path)
        ref_gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
        ref_arm_mask = _load_reference_arm_mask(
            reference_path,
            ref_gray.shape,
            self._ref_intrinsics,
            self.world_camera,
        )
        ref_blur = cv2.GaussianBlur(ref_gray, (3, 3), 0.8)
        ref_edges = cv2.Canny(ref_blur, 45, 130)
        ref_edges[ref_arm_mask] = 0
        ref_edges_dilated = cv2.dilate(
            ref_edges, np.ones((2, 2), dtype=np.uint8)
        )
        x0, y0, x1, y1 = self._clamped_roi(ref_gray.shape)
        ref_grad_roi = _gradient_magnitude(ref_gray[y0:y1, x0:x1])
        hanning = cv2.createHanningWindow(
            (x1 - x0, y1 - y0), cv2.CV_32F
        )
        with self._lock:
            self.reference_path = reference_path
            self._ref_bgr = ref_bgr
            self._ref_gray = ref_gray
            self._ref_arm_mask = ref_arm_mask
            self._ref_edges = ref_edges
            self._ref_edges_dilated = ref_edges_dilated
            self._ref_grad_roi = ref_grad_roi
            self._hanning = hanning
            self._roi = (x0, y0, x1, y1)

    @staticmethod
    def _clamped_roi(shape: tuple[int, int]) -> tuple[int, int, int, int]:
        """Clamp static ROI coordinates to the actual image dimensions."""
        height, width = shape
        x0 = min(max(0, STATIC_ROI[0]), width - 16)
        y0 = min(max(0, STATIC_ROI[1]), height - 16)
        x1 = min(max(x0 + 16, STATIC_ROI[2]), width)
        y1 = min(max(y0 + 16, STATIC_ROI[3]), height)
        return x0, y0, x1, y1

    def render(
        self,
        live_bgr: np.ndarray,
        depth_m: np.ndarray | None = None,
        intrinsics: tuple[float, float, float, float] | None = None,
    ) -> tuple[np.ndarray, AlignMetrics]:
        """Compare one live BGR-D frame against reference and render view."""
        now = time.monotonic()
        with self._lock:
            ref_bgr = self._ref_bgr
            ref_gray = self._ref_gray
            ref_arm_mask = self._ref_arm_mask
            ref_edges = self._ref_edges
            ref_edges_dilated = self._ref_edges_dilated
            ref_grad_roi = self._ref_grad_roi
            hanning = self._hanning
            x0, y0, x1, y1 = self._roi
            mode = self.mode
            gain = float(self.diff_gain)
            threshold = int(self.diff_threshold)
            show_lines = self.show_ref_lines
            show_hud = self.show_hud

        if live_bgr.shape[:2] != ref_bgr.shape[:2]:
            live_bgr = cv2.resize(
                live_bgr, (ref_bgr.shape[1], ref_bgr.shape[0])
            )

        live_gray = cv2.cvtColor(live_bgr, cv2.COLOR_BGR2GRAY)
        live_blur = cv2.GaussianBlur(live_gray, (3, 3), 0.8)
        live_edges = cv2.Canny(live_blur, 45, 130)

        # Illumination-invariant shift on static tabletop ROI.
        live_grad_roi = _gradient_magnitude(live_gray[y0:y1, x0:x1])
        (du_px, dv_px), response = cv2.phaseCorrelate(
            ref_grad_roi, live_grad_roi, hanning
        )

        abs_diff = cv2.absdiff(live_gray, ref_gray)
        abs_diff_clean = abs_diff.copy()
        abs_diff_clean[ref_arm_mask] = 0
        mae_gray = float(abs_diff_clean[y0:y1, x0:x1].mean())

        ref_e_roi = ref_edges_dilated[y0:y1, x0:x1] > 0
        live_e_roi = live_edges[y0:y1, x0:x1] > 0
        union_count = int(np.count_nonzero(ref_e_roi | live_e_roi))
        inter_count = int(np.count_nonzero(ref_e_roi & live_e_roi))
        edge_overlap = float(inter_count / max(1, union_count))

        self._frame_count += 1
        if self._frame_count == 1 or self._frame_count % 5 == 0:
            tilt_deg, z0_mm = _estimate_table_plane(
                depth_m, intrinsics, self.world_camera
            )
            if tilt_deg is not None:
                self._last_tilt = tilt_deg
                self._last_z0 = z0_mm

        dt = max(1e-3, now - self._last_fps_ts)
        self._last_fps_ts = now
        inst_fps = 1.0 / dt
        self._fps = (
            inst_fps if self._fps == 0.0 else 0.8 * self._fps + 0.2 * inst_fps
        )

        status, hint = _build_status_and_hint(
            float(du_px), float(dv_px), self._last_tilt
        )
        metrics = AlignMetrics(
            du_px=round(float(du_px), 2),
            dv_px=round(float(dv_px), 2),
            phase_response=round(float(response), 3),
            mae_gray=round(mae_gray, 2),
            edge_overlap=round(edge_overlap, 3),
            table_tilt_deg=(
                round(self._last_tilt, 2)
                if self._last_tilt is not None
                else None
            ),
            table_z0_mm=(
                round(self._last_z0, 2)
                if self._last_z0 is not None
                else None
            ),
            status=status,
            hint=hint,
            fps=round(self._fps, 1),
            updated_at=time.time(),
        )

        if mode == "diff_highlight":
            canvas = self._render_diff_highlight(
                live_bgr, abs_diff_clean, ref_edges, gain, threshold
            )
        elif mode == "redcyan":
            canvas = self._render_redcyan(ref_gray, live_gray)
        elif mode == "heatmap":
            canvas = self._render_heatmap(abs_diff_clean, gain)
        elif mode == "edge":
            canvas = self._render_edge(ref_edges, live_edges, live_gray)
        else:
            canvas = self._render_quad(
                live_bgr, ref_gray, live_gray, abs_diff_clean, ref_edges,
                live_edges, gain, threshold
            )

        if show_lines and mode != "quad":
            self._draw_reference_guides(canvas, (x0, y0, x1, y1))
        if show_hud:
            canvas = self._draw_hud(canvas, metrics, mode)
        return canvas, metrics

    @staticmethod
    def _render_diff_highlight(
        live_bgr: np.ndarray,
        abs_diff: np.ndarray,
        ref_edges: np.ndarray,
        gain: float,
        threshold: int,
    ) -> np.ndarray:
        """Overlay bright hot-colored diff pixels and cyan ref edges."""
        base = (live_bgr.astype(np.float32) * 0.65).astype(np.uint8)
        strong = np.clip(
            (abs_diff.astype(np.float32) - float(threshold)) * gain, 0, 255
        ).astype(np.uint8)
        diff_mask = strong > 0
        if np.any(diff_mask):
            heat = cv2.applyColorMap(strong, cv2.COLORMAP_HOT)
            alpha = np.clip(strong.astype(np.float32) / 180.0, 0.25, 0.92)
            alpha3 = alpha[:, :, None]
            blended = (
                base.astype(np.float32) * (1.0 - alpha3)
                + heat.astype(np.float32) * alpha3
            ).astype(np.uint8)
            base[diff_mask] = blended[diff_mask]
        ref_edge_mask = cv2.dilate(
            ref_edges, np.ones((2, 2), dtype=np.uint8)
        ) > 0
        base[ref_edge_mask] = (255, 235, 0)
        return base

    @staticmethod
    def _render_redcyan(
        ref_gray: np.ndarray, live_gray: np.ndarray
    ) -> np.ndarray:
        """Render classic Red (reference) + Cyan (live) overlay in BGR."""
        out = np.zeros((*ref_gray.shape, 3), dtype=np.uint8)
        out[:, :, 2] = ref_gray
        out[:, :, 1] = live_gray
        out[:, :, 0] = live_gray
        return out

    @staticmethod
    def _render_heatmap(abs_diff: np.ndarray, gain: float) -> np.ndarray:
        """Render amplified absolute pixel difference heatmap."""
        amplified = np.clip(
            abs_diff.astype(np.float32) * gain, 0, 255
        ).astype(np.uint8)
        return cv2.applyColorMap(amplified, cv2.COLORMAP_INFERNO)

    @staticmethod
    def _render_edge(
        ref_edges: np.ndarray,
        live_edges: np.ndarray,
        live_gray: np.ndarray,
    ) -> np.ndarray:
        """Render ref edges in red, live edges in green, overlap in yellow."""
        bg = (live_gray.astype(np.float32) * 0.22).astype(np.uint8)
        out = cv2.cvtColor(bg, cv2.COLOR_GRAY2BGR)
        kernel = np.ones((2, 2), dtype=np.uint8)
        ref_d = cv2.dilate(ref_edges, kernel) > 0
        live_d = cv2.dilate(live_edges, kernel) > 0
        out[ref_d & ~live_d] = (40, 40, 255)
        out[live_d & ~ref_d] = (60, 255, 60)
        out[ref_d & live_d] = (0, 255, 255)
        return out

    def _render_quad(
        self,
        live_bgr: np.ndarray,
        ref_gray: np.ndarray,
        live_gray: np.ndarray,
        abs_diff: np.ndarray,
        ref_edges: np.ndarray,
        live_edges: np.ndarray,
        gain: float,
        threshold: int,
    ) -> np.ndarray:
        """Render 2x2 split view combining all four visual cues."""
        height, width = live_bgr.shape[:2]
        half_w, half_h = width // 2, height // 2
        p1 = cv2.resize(
            self._render_diff_highlight(
                live_bgr, abs_diff, ref_edges, gain, threshold
            ),
            (half_w, half_h),
        )
        p2 = cv2.resize(
            self._render_redcyan(ref_gray, live_gray), (half_w, half_h)
        )
        p3 = cv2.resize(
            self._render_heatmap(abs_diff, gain), (half_w, half_h)
        )
        p4 = cv2.resize(
            self._render_edge(ref_edges, live_edges, live_gray),
            (half_w, half_h),
        )
        top = np.hstack([p1, p2])
        bottom = np.hstack([p3, p4])
        quad = np.vstack([top, bottom])
        cv2.line(quad, (half_w, 0), (half_w, height), (90, 90, 90), 2)
        cv2.line(quad, (0, half_h), (width, half_h), (90, 90, 90), 2)
        return quad

    @staticmethod
    def _draw_reference_guides(
        canvas: np.ndarray, roi: tuple[int, int, int, int]
    ) -> None:
        """Draw pre-collision reference horizontal guides and static ROI."""
        width = canvas.shape[1]
        for y_pos, bgr, _ in REFERENCE_LINES:
            if 0 <= y_pos < canvas.shape[0]:
                for x_seg in range(0, width, 24):
                    cv2.line(
                        canvas,
                        (x_seg, y_pos),
                        (min(width - 1, x_seg + 12), y_pos),
                        bgr,
                        1,
                        cv2.LINE_AA,
                    )
        x0, y0, x1, y1 = roi
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (110, 170, 110), 1)

    def _draw_hud(
        self, canvas: np.ndarray, metrics: AlignMetrics, mode: str
    ) -> np.ndarray:
        """Draw crisp Chinese HUD status bar at the top of the frame."""
        bar_h = 68
        overlay = canvas.copy()
        cv2.rectangle(
            overlay, (0, 0), (canvas.shape[1], bar_h), (16, 20, 24), -1
        )
        canvas = cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0.0)

        status_rgb = {
            "ALIGNED": (72, 230, 120),
            "CLOSE": (255, 210, 60),
            "ADJUST": (255, 92, 92),
        }[metrics.status]
        status_bgr = (status_rgb[2], status_rgb[1], status_rgb[0])
        cv2.rectangle(canvas, (0, 0), (10, bar_h), status_bgr, -1)

        pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        tilt_str = (
            f"{metrics.table_tilt_deg:.2f}° (参考0.5°)"
            if metrics.table_tilt_deg is not None
            else "--"
        )
        z0_str = (
            f"{metrics.table_z0_mm:+.1f}mm (参考+6.8mm)"
            if metrics.table_z0_mm is not None
            else "--"
        )
        line1 = f"[{VIEW_MODE_LABELS.get(mode, mode)}]  {metrics.hint}"
        line2 = (
            f"Δu={metrics.du_px:+.1f}px  Δv={metrics.dv_px:+.1f}px  |  "
            f"差异MAE={metrics.mae_gray:.1f}  边缘重合={metrics.edge_overlap*100:.1f}%  |  "
            f"桌面倾角={tilt_str}  Z0={z0_str}  |  {metrics.fps:.0f}fps"
        )
        draw.text((20, 8), line1, fill=status_rgb, font=self._font_title)
        draw.text((20, 39), line2, fill=(230, 236, 242), font=self._font_small)
        return cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)


class LiveAlignState:
    """Thread-safe holder for the latest JPEG frame, raw capture, and metrics."""

    def __init__(
        self,
        engine: AlignmentEngine,
        snapshot_dir: Path,
        presets: dict[str, Path],
    ) -> None:
        """Initialize shared streaming state."""
        self.engine = engine
        self.snapshot_dir = snapshot_dir
        self.presets = presets
        self._lock = threading.Lock()
        self._jpeg: bytes | None = None
        self._last_canvas: np.ndarray | None = None
        self._last_live: np.ndarray | None = None
        self._metrics: AlignMetrics | None = None
        self.stop_event = threading.Event()

    def update(
        self,
        live_bgr: np.ndarray,
        canvas: np.ndarray,
        metrics: AlignMetrics,
    ) -> None:
        """Encode the rendered frame to JPEG and update shared telemetry."""
        ok, encoded = cv2.imencode(
            ".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 82]
        )
        jpeg_bytes = encoded.tobytes() if ok else None
        with self._lock:
            self._last_live = live_bgr
            self._last_canvas = canvas
            self._metrics = metrics
            if jpeg_bytes is not None:
                self._jpeg = jpeg_bytes

    def latest_jpeg(self) -> bytes | None:
        """Return the most recent encoded JPEG frame."""
        with self._lock:
            return self._jpeg

    def status_payload(self) -> dict[str, Any]:
        """Return full JSON telemetry and current control parameters."""
        with self._lock:
            metrics = (
                self._metrics.to_dict() if self._metrics is not None else None
            )
        return {
            "mode": self.engine.mode,
            "mode_label": VIEW_MODE_LABELS.get(self.engine.mode, ""),
            "diff_gain": self.engine.diff_gain,
            "diff_threshold": self.engine.diff_threshold,
            "show_ref_lines": self.engine.show_ref_lines,
            "reference": str(self.engine.reference_path),
            "presets": {k: str(v) for k, v in self.presets.items()},
            "metrics": metrics,
        }

    def save_snapshot(self) -> dict[str, str]:
        """Save live image, rendered diff view, and metrics to disk."""
        with self._lock:
            live = None if self._last_live is None else self._last_live.copy()
            canvas = (
                None if self._last_canvas is None else self._last_canvas.copy()
            )
            metrics = self._metrics
        if live is None or canvas is None or metrics is None:
            raise RuntimeError("No frame available to save yet")
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        live_path = self.snapshot_dir / f"align_{stamp}_live.png"
        diff_path = self.snapshot_dir / f"align_{stamp}_diff.png"
        meta_path = self.snapshot_dir / f"align_{stamp}_metrics.json"
        cv2.imwrite(str(live_path), live)
        cv2.imwrite(str(diff_path), canvas)
        meta_path.write_text(
            json.dumps(
                {
                    "reference": str(self.engine.reference_path),
                    "mode": self.engine.mode,
                    "metrics": metrics.to_dict(),
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        return {
            "live": str(live_path),
            "diff": str(diff_path),
            "metrics": str(meta_path),
        }


INDEX_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>头部相机实时对齐工具</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; background: #0f1318; color: #e8eef4; font-family: system-ui, -apple-system, sans-serif; }
  .wrap { max-width: 1400px; margin: 0 auto; padding: 12px 16px; }
  .header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 10px; }
  .title { font-size: 19px; font-weight: 700; }
  .badge { padding: 6px 14px; border-radius: 999px; font-weight: 700; font-size: 15px; }
  .ALIGNED { background: #164b2c; color: #7af0a3; border: 1px solid #35c46c; }
  .CLOSE { background: #4d3c11; color: #ffe066; border: 1px solid #e6b800; }
  .ADJUST { background: #521a1a; color: #ff8a8a; border: 1px solid #e04848; }
  .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; background: #181e26; padding: 10px 12px; border-radius: 10px; margin-bottom: 10px; }
  button { background: #263140; color: #e8eef4; border: 1px solid #3a4a5e; border-radius: 7px; padding: 7px 12px; cursor: pointer; font-size: 14px; }
  button.active { background: #1f6feb; border-color: #58a6ff; font-weight: 600; }
  button.save { background: #1e5c3a; border-color: #35c46c; }
  label { font-size: 13px; color: #b7c4d0; display: inline-flex; align-items: center; gap: 6px; margin-left: 6px; }
  .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 8px; margin-bottom: 10px; }
  .card { background: #181e26; border: 1px solid #283340; border-radius: 8px; padding: 8px 12px; }
  .card .k { font-size: 12px; color: #8fa3b5; }
  .card .v { font-size: 20px; font-weight: 700; margin-top: 2px; }
  .stream-box { background: #000; border-radius: 10px; overflow: hidden; border: 1px solid #283340; }
  .stream-box img { width: 100%; height: auto; display: block; }
  .msg { font-size: 13px; color: #7af0a3; margin-left: 8px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div class="title">头部相机实时对齐校准（只读，不控制机械臂）</div>
    <div id="statusBadge" class="badge ADJUST">连接中...</div>
  </div>
  <div class="controls">
    <button data-mode="diff_highlight" onclick="setMode('diff_highlight')">1 差异高亮</button>
    <button data-mode="redcyan" onclick="setMode('redcyan')">2 红青叠图</button>
    <button data-mode="heatmap" onclick="setMode('heatmap')">3 差异热力图</button>
    <button data-mode="edge" onclick="setMode('edge')">4 双色轮廓</button>
    <button data-mode="quad" onclick="setMode('quad')">5 四分屏</button>
    <label>差异增益 <input id="gain" type="range" min="1" max="6" step="0.5" value="3" oninput="setParam('diff_gain', this.value)"><span id="gainVal">3.0</span>x</label>
    <label>高亮阈值 <input id="thr" type="range" min="8" max="55" step="2" value="22" oninput="setParam('diff_threshold', this.value)"><span id="thrVal">22</span></label>
    <label><input id="lines" type="checkbox" checked onchange="setParam('show_ref_lines', this.checked ? 1 : 0)">参考虚线</label>
    <label>基准图 <select id="preset" onchange="setPreset(this.value)"></select></label>
    <button class="save" onclick="saveSnap()">保存快照</button>
    <span id="snapMsg" class="msg"></span>
  </div>
  <div class="cards">
    <div class="card"><div class="k">左右偏移 Δu (目标 0)</div><div class="v" id="mDu">--</div></div>
    <div class="card"><div class="k">上下偏移 Δv (目标 0)</div><div class="v" id="mDv">--</div></div>
    <div class="card"><div class="k">静态区差异 MAE (越小越准)</div><div class="v" id="mMae">--</div></div>
    <div class="card"><div class="k">边缘重合度 (越大越准)</div><div class="v" id="mEdge">--</div></div>
    <div class="card"><div class="k">桌面倾角 (碰撞前 ~0.5°)</div><div class="v" id="mTilt">--</div></div>
    <div class="card"><div class="k">桌面高度 Z0 (碰撞前 +6.8mm)</div><div class="v" id="mZ0">--</div></div>
  </div>
  <div class="stream-box"><img src="/stream.mjpg" alt="live stream"></div>
</div>
<script>
let presetsLoaded = false;
async function setMode(m) { await fetch('/api/config?mode=' + encodeURIComponent(m)); poll(); }
async function setParam(k, v) {
  if (k === 'diff_gain') document.getElementById('gainVal').textContent = Number(v).toFixed(1);
  if (k === 'diff_threshold') document.getElementById('thrVal').textContent = v;
  await fetch('/api/config?' + encodeURIComponent(k) + '=' + encodeURIComponent(v));
}
async function setPreset(name) { await fetch('/api/config?preset=' + encodeURIComponent(name)); poll(); }
async function saveSnap() {
  const r = await fetch('/api/snapshot', {method: 'POST'});
  const d = await r.json();
  document.getElementById('snapMsg').textContent = d.diff ? ('已保存: ' + d.diff.split('/').pop()) : (d.error || '失败');
}
async function poll() {
  try {
    const r = await fetch('/api/status');
    const d = await r.json();
    document.querySelectorAll('button[data-mode]').forEach(b => b.classList.toggle('active', b.dataset.mode === d.mode));
    if (!presetsLoaded && d.presets) {
      const sel = document.getElementById('preset');
      sel.innerHTML = '';
      for (const [k, v] of Object.entries(d.presets)) {
        const opt = document.createElement('option');
        opt.value = k; opt.textContent = k;
        if (v === d.reference) opt.selected = true;
        sel.appendChild(opt);
      }
      presetsLoaded = true;
    }
    if (d.metrics) {
      const m = d.metrics;
      const badge = document.getElementById('statusBadge');
      badge.className = 'badge ' + m.status;
      badge.textContent = m.hint;
      document.getElementById('mDu').textContent = (m.du_px >= 0 ? '+' : '') + m.du_px.toFixed(1) + ' px';
      document.getElementById('mDv').textContent = (m.dv_px >= 0 ? '+' : '') + m.dv_px.toFixed(1) + ' px';
      document.getElementById('mMae').textContent = m.mae_gray.toFixed(1);
      document.getElementById('mEdge').textContent = (m.edge_overlap * 100).toFixed(1) + '%';
      document.getElementById('mTilt').textContent = m.table_tilt_deg !== null ? m.table_tilt_deg.toFixed(2) + '°' : '--';
      document.getElementById('mZ0').textContent = m.table_z0_mm !== null ? (m.table_z0_mm >= 0 ? '+' : '') + m.table_z0_mm.toFixed(1) + ' mm' : '--';
    }
  } catch (e) {}
}
poll();
setInterval(poll, 300);
</script>
</body>
</html>
"""


def _make_handler(
    state: LiveAlignState,
) -> type[http.server.BaseHTTPRequestHandler]:
    """Create a quiet HTTP request handler bound to one LiveAlignState."""

    class AlignHandler(http.server.BaseHTTPRequestHandler):
        """Serves the interactive HTML page, JSON API, and MJPEG stream."""

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            del format, args

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                body = INDEX_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/api/status":
                body = json.dumps(
                    state.status_payload(), ensure_ascii=False
                ).encode("utf-8")
                self.send_response(200)
                self.send_header(
                    "Content-Type", "application/json; charset=utf-8"
                )
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/api/config":
                params = urllib.parse.parse_qs(parsed.query)
                if "mode" in params and params["mode"][0] in VIEW_MODES:
                    state.engine.mode = params["mode"][0]
                if "diff_gain" in params:
                    state.engine.diff_gain = float(
                        np.clip(float(params["diff_gain"][0]), 1.0, 8.0)
                    )
                if "diff_threshold" in params:
                    state.engine.diff_threshold = int(
                        np.clip(int(float(params["diff_threshold"][0])), 4, 80)
                    )
                if "show_ref_lines" in params:
                    state.engine.show_ref_lines = params["show_ref_lines"][
                        0
                    ] in ("1", "true", "True")
                if "preset" in params:
                    key = params["preset"][0]
                    if key in state.presets and state.presets[key].exists():
                        state.engine.set_reference(state.presets[key])
                body = json.dumps(
                    state.status_payload(), ensure_ascii=False
                ).encode("utf-8")
                self.send_response(200)
                self.send_header(
                    "Content-Type", "application/json; charset=utf-8"
                )
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/stream.mjpg":
                self.send_response(200)
                self.send_header(
                    "Content-Type",
                    "multipart/x-mixed-replace; boundary=frame",
                )
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                try:
                    while not state.stop_event.is_set():
                        jpeg = state.latest_jpeg()
                        if jpeg is None:
                            time.sleep(0.03)
                            continue
                        header = (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpeg)}\r\n\r\n".encode()
                        )
                        self.wfile.write(header + jpeg + b"\r\n")
                        self.wfile.flush()
                        time.sleep(0.05)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
                return
            self.send_error(404)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/api/snapshot":
                try:
                    saved = state.save_snapshot()
                    body = json.dumps(saved, ensure_ascii=False).encode("utf-8")
                    code = 200
                except Exception as error:  # noqa: BLE001
                    body = json.dumps(
                        {"error": str(error)}, ensure_ascii=False
                    ).encode("utf-8")
                    code = 500
                self.send_response(code)
                self.send_header(
                    "Content-Type", "application/json; charset=utf-8"
                )
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_error(404)

    return AlignHandler


def _local_ip() -> str:
    """Return a best-effort LAN IPv4 address for display in startup logs."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("192.168.0.1", 80))
            return str(sock.getsockname()[0])
    except OSError:
        return "127.0.0.1"


def _build_presets(primary_ref: Path) -> dict[str, Path]:
    """Collect available reference images for quick switching in the UI."""
    presets: dict[str, Path] = {"碰撞前 14:59 (推荐)": primary_ref}
    if ALT_REFERENCE.is_file() and ALT_REFERENCE != primary_ref:
        presets["无机械臂基准 12-10"] = ALT_REFERENCE
    return presets


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "头部相机实时对齐工具：实时画面与碰撞前参考图对比并高亮差异"
            "（只读相机，不连接机械臂）。"
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"硬件配置文件路径 (默认: {DEFAULT_CONFIG})",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=DEFAULT_REFERENCE,
        help=f"碰撞前参考图像或目录 (默认: {DEFAULT_REFERENCE})",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "web", "gui", "both"),
        default="auto",
        help="显示方式：auto(有桌面开窗口+网页，无桌面仅网页) / web / gui / both",
    )
    parser.add_argument(
        "--view",
        choices=VIEW_MODES,
        default="diff_highlight",
        help="初始对比视图模式 (默认: diff_highlight 差异高亮叠加)",
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="网页服务监听地址 (默认: 0.0.0.0)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="网页服务端口 (默认: 8765)",
    )
    parser.add_argument(
        "--snapshot-dir",
        type=Path,
        default=DEFAULT_SNAPSHOT_DIR,
        help=f"快照保存目录 (默认: {DEFAULT_SNAPSHOT_DIR})",
    )
    parser.add_argument(
        "--offline-image",
        type=Path,
        default=None,
        help="离线自检：读取单张图像文件渲染一次并保存到 --save-preview 后退出",
    )
    parser.add_argument(
        "--save-preview",
        type=Path,
        default=None,
        help="配合 --offline-image 保存渲染结果",
    )
    return parser.parse_args()


def main() -> int:
    """Run the interactive head camera alignment tool."""
    args = _parse_args()
    head_cfg, world_camera, ref_intrinsics = _load_head_config(args.config)
    engine = AlignmentEngine(args.reference, world_camera, ref_intrinsics)
    engine.mode = args.view

    if args.offline_image is not None:
        live_bgr = _load_reference_bgr(args.offline_image)
        canvas, metrics = engine.render(live_bgr)
        if args.save_preview is not None:
            args.save_preview.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(args.save_preview), canvas)
        print(json.dumps(metrics.to_dict(), ensure_ascii=False, indent=2))
        return 0

    has_display = bool(
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    )
    use_gui = args.mode == "gui" or (
        args.mode in ("auto", "both") and has_display
    )
    use_web = args.mode in ("web", "both", "auto")

    presets = _build_presets(args.reference.expanduser())
    state = LiveAlignState(engine, args.snapshot_dir, presets)

    server: http.server.ThreadingHTTPServer | None = None
    server_thread: threading.Thread | None = None
    if use_web:
        server = http.server.ThreadingHTTPServer(
            (args.host, args.port), _make_handler(state)
        )
        server.daemon_threads = True
        server_thread = threading.Thread(
            target=server.serve_forever, daemon=True
        )
        server_thread.start()
        lan_ip = _local_ip()
        print("[对齐工具] 网页实时预览已启动:")
        print(f"  本机浏览器: http://127.0.0.1:{args.port}")
        print(f"  局域网手机/电脑: http://{lan_ip}:{args.port}")

    if use_gui:
        print(
            "[对齐工具] 桌面窗口快捷键: 1=差异高亮 2=红青叠图 3=热力图 "
            "4=双色轮廓 5=四分屏  +/-=调节增益  l=参考线  s=保存快照  q=退出"
        )
    else:
        print("[对齐工具] 按 Ctrl+C 退出。")

    cam = realsense_camera.RealSenseCamera(
        position="head",
        serial=str(head_cfg["serial"]),
        width=int(head_cfg.get("width", 1280)),
        height=int(head_cfg.get("height", 720)),
        fps=int(head_cfg.get("fps", 30)),
        enable_depth=True,
        align_to_color=True,
    )
    window_name = "Head Camera Alignment (Read-Only)"
    try:
        cam.connect()
        for _ in range(8):
            cam.read(timeout_ms=5000)

        while not state.stop_event.is_set():
            frame = cam.read(timeout_ms=5000)
            depth_m = (
                frame.depth.astype(np.float32) * float(frame.depth_scale_m)
                if frame.depth is not None and frame.depth_scale_m is not None
                else None
            )
            canvas, metrics = engine.render(
                frame.color, depth_m=depth_m, intrinsics=frame.color_intrinsics
            )
            state.update(frame.color, canvas, metrics)

            if use_gui:
                cv2.imshow(window_name, canvas)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("1"):
                    engine.mode = "diff_highlight"
                elif key == ord("2"):
                    engine.mode = "redcyan"
                elif key == ord("3"):
                    engine.mode = "heatmap"
                elif key == ord("4"):
                    engine.mode = "edge"
                elif key == ord("5"):
                    engine.mode = "quad"
                elif key in (ord("+"), ord("=")):
                    engine.diff_gain = min(8.0, engine.diff_gain + 0.5)
                elif key == ord("-"):
                    engine.diff_gain = max(1.0, engine.diff_gain - 0.5)
                elif key == ord("l"):
                    engine.show_ref_lines = not engine.show_ref_lines
                elif key == ord("s"):
                    saved = state.save_snapshot()
                    print(f"[对齐工具] 已保存快照: {saved['diff']}")
    except KeyboardInterrupt:
        pass
    finally:
        state.stop_event.set()
        cam.disconnect()
        if use_gui:
            cv2.destroyAllWindows()
        if server is not None:
            server.shutdown()
            server.server_close()
        if server_thread is not None:
            server_thread.join(timeout=2.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
