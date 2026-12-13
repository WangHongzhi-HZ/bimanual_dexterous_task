"""Check that optional head video recording stays off the execution path."""

from __future__ import annotations

import json
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from sim2real import camera
from sim2real import demo_recorder
from sim2real import real_runtime


class DemoRecorderTest(unittest.TestCase):
    """Exercise recording with cached frames and simulated device cleanup."""

    def setUp(self) -> None:
        """Prepare a head camera and an unrelated wrist stream."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.head = mock.Mock(position="head", width=8, height=6)
        self.wrist = mock.Mock(position="left_wrist")
        self.manager = types.SimpleNamespace(
            cameras={"wrist": self.wrist, "top": self.head}
        )
        self.head.latest.return_value = (
            camera.Frame(np.zeros((6, 8, 3), np.uint8), None, 10.0),
            1,
        )
        self.encoder = mock.Mock()
        self.encoder.wait.return_value = 0
        self.encoder.stdin.write.side_effect = len
        patcher = mock.patch.object(
            demo_recorder, "_encoder", return_value=self.encoder
        )
        self.encode = patcher.start()
        self.addCleanup(patcher.stop)

    def test_slow_encoder_drops_intermediate_frames(self) -> None:
        """Block a write while newer cached frames replace each other."""
        blocked = threading.Event()
        release = threading.Event()
        resumed = threading.Event()
        sent = []

        def write(payload: bytes) -> int:
            sent.append(payload[0])
            if len(sent) == 1:
                blocked.set()
                release.wait(2)
            else:
                resumed.set()
            return len(payload)

        self.encoder.stdin.write.side_effect = write
        recorder = demo_recorder.HeadDemo(self.root / "demo.mp4")
        recorder.start(self.manager)
        try:
            self.assertTrue(blocked.wait(1))
            for i in range(2, 20):
                image = np.full((6, 8, 3), i, np.uint8)
                self.head.latest.return_value = (
                    camera.Frame(image, None, float(i)),
                    i,
                )
            release.set()
            self.assertTrue(resumed.wait(1))
        finally:
            release.set()
            result = recorder.close()
        self.assertEqual(sent, [0, 19])
        self.assertIsNone(result["error"])
        self.assertEqual(result["frames_sent"], 2)
        self.head.read.assert_not_called()
        self.wrist.latest.assert_not_called()
        self.encoder.stdin.close.assert_called_once()

    def test_low_disk_space_leaves_room_for_evidence(self) -> None:
        """Refuse video writes when available storage is scarce."""
        checked = threading.Event()

        def low_space(_path: Path) -> types.SimpleNamespace:
            checked.set()
            return types.SimpleNamespace(free=100)

        with mock.patch.object(
            demo_recorder.shutil, "disk_usage", side_effect=low_space
        ):
            recorder = demo_recorder.HeadDemo(self.root / "demo.mp4")
            recorder.start(self.manager)
            self.assertTrue(checked.wait(1))
            result = recorder.close()
        self.assertIn("1 GiB", result["error"])
        self.encode.assert_not_called()

    def test_record_demo_uses_project_folder_only_on_execution(self) -> None:
        """Match the run stamp without creating files during preflight."""
        with (
            mock.patch.object(real_runtime.paths, "REPO_ROOT", self.root),
            mock.patch.object(
                real_runtime, "check", return_value={"ready_to_execute": True}
            ),
            mock.patch.object(
                real_runtime, "run", return_value={"success": True}
            ) as run,
            mock.patch("builtins.print"),
        ):
            args = ["run", "--config", str(self.root / "config.json")]
            real_runtime.main([*args, "--record-demo"])
            run.assert_not_called()
            self.assertFalse((self.root / "demos").exists())
            real_runtime.main([*args, "--execute"])
            self.assertIsNone(run.call_args.kwargs["demo_path"])
            real_runtime.main([*args, "--execute", "--record-demo"])
            stamp = run.call_args.args[2].name
            self.assertEqual(
                run.call_args.kwargs["demo_path"],
                self.root / "demos" / f"head_demo_{stamp}.mp4",
            )

    def test_recording_failure_does_not_change_task_outcome(self) -> None:
        """Preserve task success and interruption independently of FFmpeg."""
        config = self.root / "config.json"
        config.write_text("{}")
        for interrupted in (False, True):
            backend = mock.Mock(
                cameras=self.manager, complete=set(), cleanup_errors=[]
            )
            connector = mock.Mock(
                episode_complete=True, failure=None, completed=[]
            )
            attempted = threading.Event()

            def fail_encoder(*_args: object) -> None:
                attempted.set()
                raise OSError("Codec unavailable")

            def execute(*_args: object) -> bool:
                self.assertTrue(attempted.wait(1))
                if interrupted:
                    raise KeyboardInterrupt
                return True

            self.encode.side_effect = fail_encoder
            output = self.root / str(interrupted)
            with (
                self.subTest(interrupted=interrupted),
                mock.patch.object(
                    real_runtime,
                    "check",
                    return_value={"ready_to_execute": True},
                ),
                mock.patch.object(
                    real_runtime.online_backend,
                    "OnlineBackend",
                    return_value=backend,
                ),
                mock.patch.object(
                    real_runtime.task_graph,
                    "TaskConnector",
                    return_value=connector,
                ),
                mock.patch.object(
                    real_runtime.task_graph,
                    "execute_graph",
                    side_effect=execute,
                ),
            ):
                result = real_runtime.run(
                    real_runtime.PACKAGE,
                    config,
                    output,
                    commissioning=True,
                    demo_path=self.root / "demos" / "demo.mp4",
                )
                backend.close.assert_called_once()
                self.assertEqual(result["success"], not interrupted)
                self.assertEqual(result["interrupted"], interrupted)
                saved = json.loads((output / "run.json").read_text())
                self.assertEqual(
                    saved["head_demo"]["error"], "Codec unavailable"
                )
