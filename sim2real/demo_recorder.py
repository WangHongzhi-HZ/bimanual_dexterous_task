"""Record a head camera demo from the existing capture cache."""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from sim2real import camera

_FPS = 10
_DISK_RESERVE_BYTES = 1024**3


def _encoder(path: Path, width: int, height: int) -> subprocess.Popen[bytes]:
    """Start a low-priority encoder independently of terminal interrupts."""
    # The workstation's PATH also contains a build without libx264.
    ffmpeg = shutil.which("ffmpeg", path=os.defpath) or shutil.which("ffmpeg")
    if not ffmpeg:
        raise FileNotFoundError("Head demo needs FFmpeg with libx264")
    return subprocess.Popen(
        [
            "nice",
            "-n",
            "15",
            ffmpeg,
            "-nostdin",
            "-n",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "bgr24",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            str(_FPS),
            "-use_wallclock_as_timestamps",
            "1",
            "-i",
            "pipe:0",
            "-filter_threads",
            "1",
            "-vcodec",
            "libx264",
            "-threads",
            "1",
            "-preset",
            "veryfast",
            "-crf",
            "22",
            "-pix_fmt",
            "yuv420p",
            "-vsync",
            "vfr",
            "-g",
            str(_FPS * 2),
            "-tune",
            "zerolatency",
            "-movflags",
            "+frag_keyframe+empty_moov+default_base_moof",
            str(path),
        ],
        stdin=subprocess.PIPE,
        start_new_session=True,
    )


class HeadDemo:
    """Sample cached color frames independently of workflow RGB-D reads."""

    def __init__(self, path: Path) -> None:
        """Prepare one recording without accessing the output filesystem."""
        self.path = path
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._process: subprocess.Popen[bytes] | None = None
        self._error: str | None = None
        self._frames = 0
        self._first_capture: float | None = None
        self._last_capture: float | None = None

    def start(self, manager: camera.CameraManager) -> None:
        """Launch the optional recorder without waiting for a camera frame."""
        try:
            head = next(
                (c for c in manager.cameras.values() if c.position == "head"),
                None,
            )
            if head is None:
                raise ValueError("Head camera unavailable")
            worker = threading.Thread(
                target=self._record, args=(head,), name="head-demo", daemon=True
            )
            worker.start()
            self._thread = worker
        except Exception as error:
            self._error = str(error)

    def _record(self, head: camera.RealSenseCamera) -> None:
        """Isolate pipe backpressure and filesystem errors from the workflow."""
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            sequence = -1
            next_check = 0.0
            next_frame = time.monotonic()
            while not self._stop.is_set():
                now = time.monotonic()
                if now >= next_check:
                    free = shutil.disk_usage(self.path.parent).free
                    if free < _DISK_RESERVE_BYTES:
                        raise OSError("Less than 1 GiB free for run evidence")
                    next_check = now + 1.0
                frame, latest = head.latest()
                if frame is not None and latest != sequence:
                    sequence = latest
                    captured = float(frame.timestamp)
                    if not np.isfinite(captured):
                        raise ValueError("Invalid head camera timestamp")
                    color = frame.color
                    if color.shape != (head.height, head.width, 3) or (
                        color.dtype != np.uint8
                    ):
                        raise ValueError("Unexpected head camera frame format")
                    # Release vendor buffers before a potentially slow write.
                    payload = color.tobytes()
                    del color, frame
                    if self._process is None:
                        self._process = _encoder(
                            self.path, head.width, head.height
                        )
                    stream = self._process.stdin
                    if stream is None or stream.write(payload) != len(payload):
                        raise OSError("Incomplete demo frame")
                    stream.flush()
                    if not self._frames:
                        self._first_capture = captured
                    self._last_capture = captured
                    self._frames += 1
                next_frame = max(next_frame + 1 / _FPS, time.monotonic())
                self._stop.wait(max(0.0, next_frame - time.monotonic()))
        except Exception as error:
            self._error = str(error)
        finally:
            process = self._process
            if process is not None:
                try:
                    if process.stdin is not None:
                        process.stdin.close()
                    if process.wait(timeout=2) != 0:
                        self._error = self._error or "Demo encoder failed"
                except (OSError, subprocess.TimeoutExpired) as error:
                    self._error = self._error or str(error)
                    process.kill()
                    process.wait()

    def close(self) -> dict[str, object]:
        """Finalize after hardware cleanup and report any recording error."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)
            if self._thread.is_alive():
                self._error = "Demo encoder shutdown timed out"
                if self._process is not None:
                    self._process.kill()
                    self._thread.join(timeout=0.5)
        if not self._frames:
            self._error = self._error or "No head frames received"
        return {
            "path": str(self.path),
            "frames_sent": self._frames,
            "first_capture_unix_s": self._first_capture,
            "last_capture_unix_s": self._last_capture,
            "error": self._error,
        }
