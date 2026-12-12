#!/home/ym-gpu-3/.local/share/usb-tray-viewer/venv/bin/python
"""View the USB tray assembly with optional collision geometry."""

from __future__ import annotations

import argparse
import csv
import math
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco

from common import paths


def configure_renderer(mode: str) -> None:
    """Configure GLFW rendering and verify the requested GPU backend.

    Args:
        mode: Mode for this operation.
    """
    os.environ["MUJOCO_GL"] = "glfw"
    if mode != "software":
        environment = os.environ.copy()
        environment.pop("LIBGL_ALWAYS_SOFTWARE", None)
        environment["__GLX_VENDOR_LIBRARY_NAME"] = "nvidia"
        probe = (
            "\nimport glfw\nfrom OpenGL import GL\nif not "
            "glfw.init():\n    raise SystemExit(2)\nglfw.window_h"
            "int(glfw.VISIBLE, False)\nwindow = "
            'glfw.create_window(64, 64, "renderer probe", '
            "None, None)\nif not window:\n    raise "
            "SystemExit(3)\nglfw.make_context_current(window)\nre"
            "nderer = GL.glGetString(GL.GL_RENDERER).decode()\np"
            "rint(renderer, flush=True)\nglfw.destroy_window(win"
            "dow)\nglfw.terminate()\nif any(name in "
            'renderer.lower() for name in ("llvmpipe", '
            '"softpipe", "software")):\n    raise SystemExit(4)\n'
        )
        try:
            # Analysis tools append the viewer packages to their own sys.path.
            # A fresh base-Python subprocess does not inherit that path.
            viewer_python = Path.home() / (
                ".local/share/usb-tray-viewer/venv/bin/python"
            )
            probe_python = (
                str(viewer_python) if viewer_python.exists() else sys.executable
            )
            result = subprocess.run(
                [probe_python, "-c", probe],
                env=environment,
                capture_output=True,
                text=True,
                timeout=15,
            )
            if result.returncode == 0:
                os.environ.pop("LIBGL_ALWAYS_SOFTWARE", None)
                os.environ["__GLX_VENDOR_LIBRARY_NAME"] = "nvidia"
                print(f"GPU renderer: {result.stdout.strip()}", flush=True)
                return
        except subprocess.TimeoutExpired:
            pass
        if mode == "gpu":
            raise SystemExit(
                (
                    "NVIDIA GPU 图形上下文创建失败。请先检查 "
                    "nvidia-smi 和驱动版本；可使用 --renderer software "
                    "临时查看。"
                )
            )
        print("GPU 图形上下文不可用，自动使用软件渲染。", flush=True)
    os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
    os.environ["__GLX_VENDOR_LIBRARY_NAME"] = "mesa"


def load_preview(path: Path, show_collisions: bool) -> mujoco.MjModel:
    """Load a visual MuJoCo model with optional collision geometry.

    Args:
        path: Input or output path for this operation.
        show_collisions: Whether collision meshes are retained in the
            preview.

    Returns:
        Computed result with the existing schema and coordinate conventions.
    """
    import mujoco

    if show_collisions:
        return mujoco.MjModel.from_xml_path(str(path))
    root = ET.parse(path).getroot()
    removed = 0
    for parent in root.iter():
        for child in list(parent):
            if child.tag == "geom" and child.get("group", "0") == "3":
                parent.remove(child)
                removed += 1
    used_meshes = {
        element.get("mesh") for element in root.iter() if element.get("mesh")
    }
    assets = root.find("asset")
    if assets is not None:
        for asset in list(assets):
            if asset.tag == "mesh" and asset.get("name") not in used_meshes:
                assets.remove(asset)
                continue
            if asset.get("file"):
                asset.set(
                    "file", str((path.parent / asset.get("file")).resolve())
                )
    print(
        f"Static visual preview: omitted {removed} collision geoms.", flush=True
    )
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def resize_own_window(width: int, height: int) -> None:
    """Resize only this process's GLFW window on the current X11.

    desktop.

    Args:
        width: Width for this operation.
        height: Height for this operation.
    """
    import ctypes
    import ctypes.util
    import re
    import shutil

    if not all(shutil.which(tool) for tool in ("xwininfo", "xprop")):
        return
    windows = subprocess.run(
        ["xwininfo", "-root", "-tree"],
        capture_output=True,
        text=True,
        timeout=5,
    )
    for line in windows.stdout.splitlines():
        match = re.search(r'(0x[0-9a-f]+) "MuJoCo', line)
        if not match:
            continue
        window_id = match.group(1)
        prop = subprocess.run(
            ["xprop", "-id", window_id, "_NET_WM_PID"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if not re.search(rf"=\s*{os.getpid()}\s*$", prop.stdout):
            continue
        library = ctypes.util.find_library("X11")
        if not library:
            return
        x11 = ctypes.CDLL(library)
        x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
        x11.XOpenDisplay.restype = ctypes.c_void_p
        x11.XResizeWindow.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.c_uint,
            ctypes.c_uint,
        ]
        x11.XFlush.argtypes = [ctypes.c_void_p]
        x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
        display = x11.XOpenDisplay(None)
        if display:
            x11.XResizeWindow(display, int(window_id, 16), width, height)
            x11.XFlush(display)
            x11.XCloseDisplay(display)
        return


def main(argv: Sequence[str] | None = None) -> int:
    """Run the module command line interface.

    Args:
        argv: Command arguments; None reads the process command line.

    Returns:
        Process exit status; zero indicates success.

    Raises:
        ValueError: Input values violate the required conventions.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--camera",
        choices=("free", "head"),
        default="free",
        help="自由视角或标定后的头部相机视角",
    )
    parser.add_argument(
        "--original-camera",
        action="store_true",
        help="打开原始相机版本",
    )
    parser.add_argument(
        "--capture-frame",
        type=int,
        help="使用采集数据指定帧的双臂关节角（不重放物体状态）",
    )
    parser.add_argument(
        "--renderer",
        choices=("auto", "gpu", "software"),
        default="gpu",
        help="默认 NVIDIA GPU；可显式选择 auto 或 software",
    )
    parser.add_argument(
        "--show-collisions",
        action="store_true",
        help="加载并显示碰撞几何；完整模型加载较慢",
    )
    parser.add_argument(
        "--shadows",
        action="store_true",
        help="启用阴影和反射（增加渲染开销）",
    )
    parser.add_argument(
        "--show-cameras",
        action="store_true",
        help="显示场景中的相机位置和方向",
    )
    parser.add_argument(
        "--window-size",
        nargs=2,
        type=int,
        default=[1280, 800],
        metavar=("WIDTH", "HEIGHT"),
        help="初始窗口尺寸，默认 1280 800",
    )
    args = parser.parse_args(argv)
    if min(args.window_size) < 320:
        parser.error("窗口宽高必须至少为 320 像素")
    configure_renderer(args.renderer)
    import mujoco
    import mujoco.viewer

    root = paths.REPO_ROOT
    filename = (
        "training.xml" if args.original_camera else "training_head_20261118.xml"
    )
    path = (
        root
        / "inputs/core_assets_candidate001_20261026"
        / "source/usb_core_assets/model"
        / filename
    )
    print(f"Loading full assembly: {path}", flush=True)
    started = time.perf_counter()
    model = load_preview(path, args.show_collisions)
    data = mujoco.MjData(model)
    if args.capture_frame is not None:
        import json

        calibration = json.loads(
            (
                root
                / ("calibration/head_20261118_143128/camera_calibration.json")
            ).read_text()
        )
        episode = Path(calibration["source_dataset"]) / "episode_data.csv"
        with episode.open() as stream:
            row = next(
                (
                    row
                    for row in csv.DictReader(stream)
                    if int(row["frame_id"]) == args.capture_frame
                ),
                None,
            )
        if row is None:
            raise ValueError(f"Frame {args.capture_frame} is not in {episode}")
        for side in ("left", "right"):
            for index in range(7):
                joint = mujoco.mj_name2id(
                    model,
                    mujoco.mjtObj.mjOBJ_JOINT,
                    f"{side}_joint_{index + 1}",
                )
                data.qpos[model.jnt_qposadr[joint]] = math.radians(
                    float(row[f"{side}_arm_qpos_{index}"])
                )
    mujoco.mj_forward(model, data)
    print(
        (
            ("Loaded: ")
            + format(model.nbody, "")
            + (" bodies, ")
            + format(model.ngeom, "")
            + (" geoms, ")
            + format(model.ncam, "")
            + (" cameras in ")
            + format(time.perf_counter() - started, ".2f")
            + ("s. Static preview; no physics stepping.")
        ),
        flush=True,
    )
    with mujoco.viewer.launch_passive(model, data) as viewer:
        with viewer.lock():
            viewer.opt.geomgroup[:] = (
                [1] * 6 if args.show_collisions else [1, 1, 1, 0, 0, 0]
            )
            if args.show_cameras:
                viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CAMERA] = True
                viewer.opt.label = mujoco.mjtLabel.mjLABEL_CAMERA
            if viewer.user_scn is not None:
                viewer.user_scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = (
                    args.shadows
                )
                viewer.user_scn.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = (
                    args.shadows
                )
            viewer.cam.lookat[:] = [0, 0.1, 0.4]
            viewer.cam.distance = 3.6
            viewer.cam.azimuth = 115
            viewer.cam.elevation = -30
            if args.camera == "head":
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                viewer.cam.fixedcamid = mujoco.mj_name2id(
                    model, mujoco.mjtObj.mjOBJ_CAMERA, "head_d435"
                )
        viewer.sync()
        print(f"READY: {args.camera} view; model {filename}.", flush=True)
        resize_at = time.monotonic() + 0.5
        resized = False
        while viewer.is_running():
            viewer.sync()
            if not resized and time.monotonic() >= resize_at:
                resize_own_window(*args.window_size)
                resized = True
            time.sleep(1 / 30)

    return 0


if __name__ == "__main__":
    sys.exit(main())
