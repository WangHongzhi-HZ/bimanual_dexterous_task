"""Live Intel RealSense capture for the real-machine task backend.

The camera rig is described by ``perception.cameras`` in the hardware
configuration. This module only captures images and metadata; it never connects
to an arm or sends a motion command. The RealSense implementation follows the
camera manager used by the SLA RealMan workcell.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import functools
import json
import threading
import time
from collections import abc
from pathlib import Path
from typing import Any

import numpy as np

from common import paths
from sim2real import tool_frames

RETRY_DELAY_S = 0.1


class FrameUnavailable(RuntimeError):
    """The camera could not deliver a fresh frame within its read budget."""


@functools.cache
def _realsense() -> object:
    """Import the vendor runtime only when a camera is opened."""
    import pyrealsense2 as realsense  # noqa: PLC0415 - lazy vendor import

    return realsense


@dataclasses.dataclass(frozen=True)
class Frame:
    """One camera capture in the vendor's BGR color layout."""

    color: np.ndarray
    depth: np.ndarray | None
    timestamp: float
    color_intrinsics: tuple[float, float, float, float] | None = None
    depth_scale_m: float | None = None
    color_distortion: dict[str, Any] | None = None
    frame_id: str | None = None
    depth_aligned_to_color: bool = False


class RealSenseCamera:
    """One RealSense color/depth pipeline addressed by serial number."""

    def __init__(
        self,
        position: str,
        serial: str,
        *,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        enable_depth: bool = True,
        align_to_color: bool = False,
    ) -> None:
        """Describe one camera without opening the device.

        Args:
            position: Rig position such as ``head`` or ``left_wrist``.
            serial: RealSense serial number.
            width: Requested color and depth width in pixels.
            height: Requested color and depth height in pixels.
            fps: Requested stream rate.
            enable_depth: Whether to request a depth stream.
            align_to_color: Whether to align depth to the color stream.

        Raises:
            ValueError: A stream dimension or frame rate is not positive.
        """
        if min(int(width), int(height), int(fps)) <= 0:
            raise ValueError("width, height and fps must be positive")
        self.position = str(position)
        self.serial = str(serial)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.enable_depth = bool(enable_depth)
        self.align_to_color = bool(align_to_color)
        self._pipeline: Any | None = None
        self._align: Any | None = None
        self._color_intrinsics: tuple[float, float, float, float] | None = None
        self._color_distortion: dict[str, Any] | None = None
        self._depth_scale_m: float | None = None
        self._last_frame_number: int | None = None
        self._timestamp_offset_s: float | None = None
        self._capture_thread: threading.Thread | None = None
        self._capture_stop = threading.Event()
        self._capture_wakeup = threading.Event()
        self._capture_condition = threading.Condition()
        self._read_waiters = 0
        self._idle_interval_s = 0.1
        self._latest_frame: Frame | None = None
        self._latest_sequence = 0
        self._read_sequence = 0
        self._latest_error: str | None = None

    @property
    def name(self) -> str:
        """Stable camera key used by the manager."""
        return f"RealSense_{self.position}"

    @property
    def connected(self) -> bool:
        """Whether the stream pipeline is open."""
        return self._pipeline is not None

    def connect(self) -> None:
        """Open the configured streams.

        Raises:
            ConnectionError: The device cannot be opened or configured.
        """
        if self._pipeline is not None:
            return
        realsense = _realsense()
        pipeline = realsense.pipeline()
        config = realsense.config()
        try:
            config.enable_device(self.serial)
            config.enable_stream(
                realsense.stream.color,
                self.width,
                self.height,
                realsense.format.bgr8,
                self.fps,
            )
            if self.enable_depth:
                config.enable_stream(
                    realsense.stream.depth,
                    self.width,
                    self.height,
                    realsense.format.z16,
                    self.fps,
                )
            profile = pipeline.start(config)
            color = profile.get_stream(
                realsense.stream.color
            ).as_video_stream_profile()
            intrinsics = color.get_intrinsics()
            self._color_intrinsics = (
                float(intrinsics.fx),
                float(intrinsics.fy),
                float(intrinsics.ppx),
                float(intrinsics.ppy),
            )
            self._color_distortion = {
                "model": str(intrinsics.model),
                "coeffs": [float(value) for value in intrinsics.coeffs],
            }
            self._depth_scale_m = float(
                profile.get_device().first_depth_sensor().get_depth_scale()
            )
            if self.align_to_color:
                self._align = realsense.align(realsense.stream.color)
        except Exception as error:
            with contextlib.suppress(Exception):
                pipeline.stop()
            raise ConnectionError(
                f"[{self.name}] cannot start RealSense: {error}"
            ) from error
        self._pipeline = pipeline
        self._capture_stop.clear()
        self._capture_thread = threading.Thread(
            target=self._capture_loop,
            name=f"camera-{self.position}",
            daemon=True,
        )
        self._capture_thread.start()

    def disconnect(self) -> None:
        """Stop continuous capture and close the stream."""
        self._capture_stop.set()
        self._capture_wakeup.set()
        with self._capture_condition:
            self._capture_condition.notify_all()
        capture_thread, self._capture_thread = self._capture_thread, None
        if (
            capture_thread is not None
            and capture_thread is not threading.current_thread()
        ):
            capture_thread.join(timeout=2.0)
        pipeline, self._pipeline = self._pipeline, None
        self._align = None
        if pipeline is not None:
            with contextlib.suppress(Exception):
                pipeline.stop()

    def read(self, *, timeout_ms: int = 5000) -> Frame | None:
        """Return the next background-captured frame.

        The continuous capture thread owns the vendor pipeline after
        ``connect``. Consumers wait for a frame newer than their previous read
        instead of competing with that thread for stream packets.
        """
        if self._pipeline is None:
            return None
        if self._capture_thread is None:
            return self._capture_once(timeout_ms)
        deadline = time.monotonic() + max(1, int(timeout_ms)) / 1000.0
        with self._capture_condition:
            self._read_waiters += 1
            self._capture_wakeup.set()
            try:
                while (
                    self._latest_sequence <= self._read_sequence
                    and not self._capture_stop.is_set()
                ):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return None
                    self._capture_condition.wait(remaining)
                if self._latest_sequence <= self._read_sequence:
                    return None
                self._read_sequence = self._latest_sequence
                return self._latest_frame
            finally:
                self._read_waiters -= 1

    def latest(self) -> tuple[Frame | None, int]:
        """Return the newest cached frame and its monotonic sequence."""
        with self._capture_condition:
            return self._latest_frame, self._latest_sequence

    def _capture_loop(self) -> None:
        """Capture continuously without blocking robot workflow consumers."""
        while not self._capture_stop.is_set():
            frame = self._capture_once(250)
            if frame is None:
                self._capture_stop.wait(0.01)
                continue
            with self._capture_condition:
                self._latest_frame = frame
                self._latest_sequence += 1
                self._latest_error = None
                self._capture_condition.notify_all()
                idle = self._read_waiters == 0
            if idle and not self._capture_stop.is_set():
                self._capture_wakeup.wait(self._idle_interval_s)
                self._capture_wakeup.clear()

    def _capture_once(self, timeout_ms: int) -> Frame | None:
        """Read one packet pair from the active pipeline."""
        try:
            frames = self._pipeline.wait_for_frames(int(timeout_ms))
            for _ in range(8):
                pending = self._pipeline.poll_for_frames()
                if not pending:
                    break
                frames = pending
            if self._align is not None:
                frames = self._align.process(frames)
        except Exception as error:
            self._latest_error = str(error)
            return None
        color = frames.get_color_frame()
        depth = frames.get_depth_frame() if self.enable_depth else None
        if not color or (self.enable_depth and not depth):
            return None
        number = int(color.get_frame_number())
        if (
            self._last_frame_number is not None
            and number <= self._last_frame_number
        ):
            return None
        self._last_frame_number = number
        received = time.time()
        sensor_time = float(color.get_timestamp()) / 1000
        domain = str(color.get_frame_timestamp_domain()).rsplit(".", 1)[-1]
        if domain in ("system_time", "global_time"):
            captured = sensor_time
        else:
            if self._timestamp_offset_s is None:
                self._timestamp_offset_s = received - sensor_time
            captured = sensor_time + self._timestamp_offset_s
        return Frame(
            color=np.asanyarray(color.get_data()),
            depth=None if depth is None else np.asanyarray(depth.get_data()),
            timestamp=captured,
            color_intrinsics=self._color_intrinsics,
            depth_scale_m=self._depth_scale_m,
            color_distortion=self._color_distortion,
            frame_id=f"{self.serial}:{number}",
            depth_aligned_to_color=self.align_to_color,
        )

    def info(self) -> dict[str, Any]:
        """Describe the configured camera without opening it."""
        return {
            "name": self.name,
            "position": self.position,
            "serial": self.serial,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "enable_depth": self.enable_depth,
            "align_to_color": self.align_to_color,
        }


class CameraManager:
    """The cameras of one rig, all opened together or not at all."""

    def __init__(
        self,
        configs: abc.Iterable[abc.Mapping[str, Any]],
        *,
        publish_hz: float = 10.0,
    ) -> None:
        """Build and connect every configured camera.

        Args:
            configs: Camera descriptions with ``position`` and ``serial`` keys.
            publish_hz: Maximum monitor publication rate in frames per second.

        Raises:
            ValueError: A description is malformed or duplicated.
            ConnectionError: Any camera cannot stream.
        """
        self._cameras: dict[str, RealSenseCamera] = {}
        self._snapshot_observer: (
            abc.Callable[[dict[str, Frame]], None] | None
        ) = None
        if not isinstance(publish_hz, (int, float)) or publish_hz <= 0:
            raise ValueError("publish_hz must be positive")
        self._publisher_interval_s = 1.0 / float(publish_hz)
        self._publisher_stop = threading.Event()
        self._publisher_wakeup = threading.Event()
        self._publisher_thread: threading.Thread | None = None
        self._published_sequences: dict[str, int] = {}
        try:
            for config in configs:
                camera = self._build(config)
                if camera.name in self._cameras:
                    raise ValueError(f"Duplicate camera {camera.name}")
                camera.connect()
                self._cameras[camera.name] = camera
        except Exception:
            self.close()
            raise
        self._publisher_thread = threading.Thread(
            target=self._publish_loop,
            name="camera-monitor-publisher",
            daemon=True,
        )
        self._publisher_thread.start()

    @staticmethod
    def _build(config: abc.Mapping[str, Any]) -> RealSenseCamera:
        """Build one camera from its configuration."""
        options = dict(config)
        try:
            position = str(options.pop("position"))
            serial = str(options.pop("serial"))
        except KeyError as error:
            raise ValueError(
                f"Camera config needs position and serial: {config}"
            ) from error
        options.pop("type", None)
        return RealSenseCamera(position, serial, **options)

    @property
    def cameras(self) -> dict[str, RealSenseCamera]:
        """Connected cameras keyed by name."""
        return dict(self._cameras)

    def snapshot(
        self, *, retries: int = 3, timeout_ms: int = 5000
    ) -> dict[str, Frame]:
        """Read one frame from every camera.

        Args:
            retries: Attempts per camera before failing.
            timeout_ms: Per-attempt wait for a complete frame.

        Returns:
            Frames keyed by camera name.

        Raises:
            RuntimeError: A camera produced no frame.
        """
        frames = {}
        for name, camera in self._cameras.items():
            frame = None
            for attempt in range(max(1, int(retries))):
                frame = camera.read(timeout_ms=int(timeout_ms))
                if frame is not None:
                    break
                if attempt + 1 < max(1, int(retries)):
                    time.sleep(RETRY_DELAY_S)
            if frame is None:
                raise FrameUnavailable(f"[{name}] produced no frame")
            frames[name] = frame
        return frames

    def set_snapshot_observer(
        self,
        observer: abc.Callable[[dict[str, Frame]], None] | None,
    ) -> None:
        """Install a non-critical callback for the latest multi-camera frame."""
        self._snapshot_observer = observer
        self._publisher_wakeup.set()

    def _publish_loop(self) -> None:
        """Publish the latest complete camera set at a bounded rate."""
        while not self._publisher_stop.is_set():
            self._publisher_wakeup.wait(self._publisher_interval_s)
            self._publisher_wakeup.clear()
            observer = self._snapshot_observer
            if observer is None:
                continue
            frames = {}
            sequences = {}
            for name, camera in self._cameras.items():
                frame, sequence = camera.latest()
                if frame is None:
                    frames = {}
                    break
                frames[name] = frame
                sequences[name] = sequence
            if not frames or sequences == self._published_sequences:
                continue
            try:
                observer(frames)
            except Exception:
                # Monitoring evidence must never interrupt robot execution.
                continue
            self._published_sequences = sequences

    def snapshot_by_position(
        self, *, retries: int = 3, timeout_ms: int = 5000
    ) -> dict[str, Frame]:
        """Read frames keyed by configured position rather than device name."""
        frames = self.snapshot(retries=retries, timeout_ms=timeout_ms)
        return {
            self._cameras[name].position: frame
            for name, frame in frames.items()
        }

    def warmup(self, frames: int = 30) -> None:
        """Discard frames so auto-exposure and white balance settle."""
        for _ in range(max(0, int(frames))):
            for camera in self._cameras.values():
                camera.read()

    def close(self) -> None:
        """Disconnect every camera."""
        self._publisher_stop.set()
        self._publisher_wakeup.set()
        publisher, self._publisher_thread = self._publisher_thread, None
        if (
            publisher is not None
            and publisher is not threading.current_thread()
        ):
            publisher.join(timeout=2.0)
        for camera in self._cameras.values():
            camera.disconnect()
        self._cameras.clear()

    def __enter__(self) -> CameraManager:
        """Return this connected manager as a context manager."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Disconnect every camera when leaving the context."""
        self.close()


def configured_cameras(config: abc.Mapping[str, Any]) -> list[dict[str, Any]]:
    """Validate and return ``perception.cameras`` entries.

    Args:
        config: Hardware configuration.

    Returns:
        Camera configurations accepted by ``CameraManager``.

    Raises:
        ValueError: The camera block is missing or malformed.
    """
    cameras = config.get("perception", {}).get("cameras")
    if not isinstance(cameras, abc.Mapping) or not cameras:
        raise ValueError("perception.cameras must describe at least one camera")
    entries = []
    positions = set()
    for role, value in cameras.items():
        if not isinstance(value, abc.Mapping):
            raise ValueError(f"Camera {role} must be an object")
        entry = dict(value)
        entry["type"] = entry.get("type", "RealSense")
        if entry["type"] != "RealSense":
            raise ValueError(f"Unsupported camera type for {role}")
        for key in ("position", "serial"):
            if not isinstance(entry.get(key), str) or not entry[key]:
                raise ValueError(f"Camera {role} needs a non-empty {key}")
        if entry["position"] in positions:
            raise ValueError(f"Duplicate camera position {entry['position']}")
        positions.add(entry["position"])
        entries.append(entry)
    return entries


def _intrinsics_dict(
    intrinsics: tuple[float, float, float, float] | None,
) -> dict[str, float] | None:
    """Describe pinhole color intrinsics."""
    if intrinsics is None:
        return None
    fx, fy, cx, cy = intrinsics
    return {"fx": fx, "fy": fy, "cx": cx, "cy": cy}


def _save_frame(frame: Frame, directory: Path, position: str) -> dict[str, Any]:
    """Save color and depth evidence and return relative file names."""
    import cv2  # noqa: PLC0415 - analysis-only dependency

    directory.mkdir(parents=True, exist_ok=True)
    color_path = directory / f"{position}_color.jpg"
    if not cv2.imwrite(str(color_path), frame.color):
        raise RuntimeError(f"Cannot write {color_path}")
    result = {"color": str(color_path)}
    if frame.depth is not None:
        depth_path = directory / f"{position}_depth_mm.png"
        if not cv2.imwrite(str(depth_path), frame.depth):
            raise RuntimeError(f"Cannot write {depth_path}")
        result["depth"] = str(depth_path)
    return result


def check_camera_rig(
    config_path: Path,
    output: Path,
    *,
    timeout_ms: int = 5000,
    warmup_frames: int = 30,
    save_dir: Path | None = None,
) -> dict[str, Any]:
    """Open the configured cameras, capture one frame each, and record evidence.

    Args:
        config_path: Hardware configuration with ``perception.cameras``.
        output: JSON evidence destination.
        timeout_ms: Per-frame wait.
        warmup_frames: Frames discarded before the reported capture.
        save_dir: Optional directory for color and depth images.

    Returns:
        Camera evidence without any arm or gripper command.

    Raises:
        ValueError: The camera configuration is invalid.
        RuntimeError: A configured camera does not stream.
    """
    config = json.loads(config_path.read_text())
    entries = configured_cameras(config)
    with CameraManager(entries) as manager:
        manager.warmup(warmup_frames)
        frames = manager.snapshot(timeout_ms=timeout_ms)
        now = time.time()
        result = {
            "schema": "real_camera_check_v1",
            "kind": "read_only_live_capture",
            "config": str(config_path.resolve()),
            "hardware_control_commands_sent": 0,
            "cameras": {},
        }
        for name, frame in frames.items():
            camera = manager.cameras[name]
            depth = None
            if frame.depth is not None:
                valid = frame.depth > 0
                depth = {
                    "valid_fraction": float(valid.mean()),
                    "scale_m": frame.depth_scale_m,
                    "shape": list(frame.depth.shape),
                }
            entry = {
                **camera.info(),
                "timestamp": frame.timestamp,
                "age_s": max(0.0, now - frame.timestamp),
                "color_shape": list(frame.color.shape),
                "color_mean_bgr": np.asarray(frame.color)
                .mean(axis=(0, 1))
                .tolist(),
                "color_intrinsics": _intrinsics_dict(frame.color_intrinsics),
                "color_distortion": frame.color_distortion,
                "depth": depth,
            }
            if save_dir is not None:
                entry["files"] = _save_frame(frame, save_dir, camera.position)
            result["cameras"][camera.position] = entry
        result["live"] = True
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    return result


def main(argv: abc.Sequence[str] | None = None) -> int:
    """Capture live camera evidence without moving the robot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check",))
    parser.add_argument("--config", type=Path, default=tool_frames.HARDWARE)
    parser.add_argument(
        "--output",
        type=Path,
        default=paths.SIMULATION_DIR / "usb_cycle/real_camera_check.json",
    )
    parser.add_argument("--timeout-ms", type=int, default=5000)
    parser.add_argument("--warmup-frames", type=int, default=30)
    parser.add_argument("--save-dir", type=Path)
    args = parser.parse_args(argv)
    try:
        result = check_camera_rig(
            args.config.resolve(),
            args.output.resolve(),
            timeout_ms=args.timeout_ms,
            warmup_frames=args.warmup_frames,
            save_dir=args.save_dir.resolve() if args.save_dir else None,
        )
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Camera check failed: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
