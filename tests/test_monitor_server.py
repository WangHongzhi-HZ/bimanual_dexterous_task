"""Regression tests for the read-only real-task monitor."""

from __future__ import annotations

import json
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from sim2real import camera
from sim2real import monitor_server
from sim2real import online_backend


def _write_run(
    root: Path,
    name: str,
    events: list[dict[str, object]],
    summary: dict[str, object] | None = None,
) -> Path:
    """Create one run fixture with JSONL evidence."""
    run_dir = root / name
    run_dir.mkdir()
    evidence = "".join(json.dumps(event) + "\n" for event in events)
    (run_dir / "evidence.jsonl").write_text(evidence, encoding="utf-8")
    if summary is not None:
        (run_dir / "run.json").write_text(json.dumps(summary), encoding="utf-8")
    return run_dir


class MonitorServerTest(unittest.TestCase):
    """Validate run selection, progress, overlays, and path safety."""

    def test_incremental_evidence_reader(self) -> None:
        """Append only complete JSONL records across repeated reads."""
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "evidence.jsonl"
            cache = monitor_server.EvidenceCache()
            path.write_text('{"event":"a"}\n', encoding="utf-8")
            self.assertEqual(cache.read(path)[-1]["event"], "a")
            with path.open("a", encoding="utf-8") as stream:
                stream.write('{"event":"b"}\n')
            self.assertEqual(
                [event["event"] for event in cache.read(path)],
                ["a", "b"],
            )

    def test_newest_run_and_failure_progress(self) -> None:
        """Select the newest run and retain its failed workflow stage."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _write_run(
                root,
                "20261210T000000000000Z",
                [{"event": "skill_started", "stage": "prepare"}],
            )
            latest = _write_run(
                root,
                "20261211T000000000000Z",
                [
                    {"event": "skill_started", "stage": "prepare"},
                    {"event": "skill_started", "stage": "pick_source"},
                    {
                        "event": "skill_started",
                        "stage": "place_detector",
                    },
                ],
                {
                    "success": False,
                    "failure": (
                        "first node error -- place_detector_skill.act: "
                        "TimeoutError"
                    ),
                    "completed_skills": [
                        {"stage": "prepare", "usb_id": ""},
                        {"stage": "pick_source", "usb_id": "usb_0"},
                    ],
                },
            )
            selected = monitor_server.latest_run(root)
            self.assertEqual(selected, latest.resolve())
            events = monitor_server.EvidenceCache().read(
                selected / "evidence.jsonl"
            )
            summary = json.loads(
                (selected / "run.json").read_text(encoding="utf-8")
            )
            state = monitor_server.build_state(
                root, selected, events, summary, {}
            )
            stages = {stage["key"]: stage for stage in state["stages"]}
            self.assertEqual(state["status"], "failed")
            self.assertEqual(stages["pick_source"]["status"], "completed")
            self.assertEqual(stages["place_detector"]["status"], "failed")

    def test_force_stop_does_not_report_lift_or_release(self) -> None:
        """Display the signed trip force and depth before release."""
        events = [
            {"event": "skill_started", "stage": "place_output"},
            {
                "event": "bundle_insertion_force_stopped",
                "trigger_nominal_depth_m": 0.008574,
                "vertical_force_delta_N": -25.579,
            },
        ]
        summary = {"success": False, "failure": "InsertionForceLimit"}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = _write_run(root, "stopped", events, summary)
            state = monitor_server.build_state(root, run, events, summary, {})
        self.assertEqual(state["status_label"], "力超限停止 · 未松爪")
        action = state["placement_action"]
        self.assertIn("8.57 mm", action["action_label"])
        self.assertIn("-25.58 N", action["verification_label"])

    def test_retracted_near_target_does_not_report_release(self) -> None:
        """Distinguish the last lift from a completed USB placement."""
        events = [
            {"event": "skill_started", "stage": "place_output"},
            {
                "event": "bundle_force_insertion",
                "outcome": "force_retracted",
                "trigger_nominal_depth_m": 0.009034,
                "vertical_force_delta_N": 25.598,
            },
        ]
        summary = {
            "success": False,
            "failure": (
                "Insertion force limit was reached after 3 recovery lifts"
            ),
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = _write_run(root, "retracted", events, summary)
            state = monitor_server.build_state(root, run, events, summary, {})
        self.assertEqual(state["status_label"], "力超限抬升 · 未松爪")
        self.assertIn("9.03 mm", state["placement_action"]["action_label"])

    def test_successful_insertion_reports_pose_verification_timeout(
        self,
    ) -> None:
        """Show physical insertion success separately from strict seating."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_dir = _write_run(
                root,
                "inserted",
                [
                    {"event": "skill_started", "stage": "prepare"},
                    {"event": "skill_started", "stage": "pick_source"},
                    {
                        "event": "skill_started",
                        "stage": "place_detector",
                    },
                    {
                        "event": "bundle_force_insertion",
                        "outcome": "reached",
                        "measured_insertion_m": 0.0108,
                        "target_depth_m": 0.0105,
                    },
                    {
                        "event": "gripper",
                        "role": "source_arm",
                        "opening": True,
                    },
                ],
                {
                    "success": False,
                    "failure": (
                        "subgraph 'place_detector_skill' raised "
                        "RuntimeError: detector independent seating "
                        "verification timed out"
                    ),
                    "completed_skills": [],
                },
            )
            events = monitor_server.EvidenceCache().read(
                run_dir / "evidence.jsonl"
            )
            summary = json.loads(
                (run_dir / "run.json").read_text(encoding="utf-8")
            )
            state = monitor_server.build_state(
                root, run_dir, events, summary, {}
            )
            stages = {stage["key"]: stage for stage in state["stages"]}
            self.assertEqual(state["status"], "failed")
            self.assertEqual(state["status_label"], "插入成功 · 验收超时")
            self.assertEqual(
                state["placement_action"]["action"],
                "inserted_released",
            )
            self.assertEqual(stages["place_detector"]["status"], "warning")

    def test_stale_detector_review_requires_current_release(self) -> None:
        """Distinguish missing review frames from a new failed placement."""
        events = [
            {"event": "skill_started", "stage": "place_detector"},
            {
                "event": "bundle_force_insertion",
                "outcome": "reached",
                "fixture": "detector",
                "role": "source_arm",
            },
            {
                "event": "placement_release_confirmed",
                "id": "usb_3",
                "location": "detector",
                "role": "source_arm",
            },
            {
                "event": "placement_retreat_confirmed",
                "identity": "usb_3",
                "location": "detector",
                "role": "source_arm",
            },
        ]
        summary = {
            "success": False,
            "failure": (
                "first node error -- place_detector_skill.act: "
                "Scene capture is stale (frame=123, age=2.1s)"
            ),
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = _write_run(root, "review", events, summary)
            state = monitor_server.build_state(root, run, events, summary, {})
            self.assertEqual(state["status"], "failed")
            self.assertEqual(state["status_label"], "已释放 · 等待视觉复核")
            stages = {item["key"]: item["status"] for item in state["stages"]}
            self.assertEqual(stages["place_detector"], "warning")
            events.append({"event": "skill_started", "stage": "place_detector"})
            state = monitor_server.build_state(root, run, events, summary, {})
            self.assertIsNone(state["placement_action"])
            self.assertEqual(state["status_label"], "执行失败")

    def test_detector_overlay_binds_matching_wrist_image(self) -> None:
        """Use the exact attempt image and event mouth pixel."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            world_hole = np.eye(4)
            world_hole[:3, 3] = [0.01, -0.05, 0.5]
            events = [
                {
                    "event": "wrist_fixture_refinement",
                    "fixture": "detector",
                    "role": "source_arm",
                    "attempt": 2,
                    "frame_id": "serial:42",
                    "hole": {
                        "id": "DETECTOR_S01",
                        "mouth_uv": [320.0, 240.0],
                        "mouth_center_world_m": [0.01, -0.05, 0.5],
                        "T_world_hole": world_hole.tolist(),
                        "opening_long_m": 0.0133,
                        "opening_short_m": 0.0058,
                    },
                    "T_world_camera": np.eye(4).tolist(),
                }
            ]
            run_dir = _write_run(root, "run", events)
            image_dir = run_dir / "wrist_grasp"
            image_dir.mkdir()
            image = image_dir / "source_arm.fixture_detector.2.color.jpg"
            image.write_bytes(b"jpeg")
            intrinsics = {
                "source_arm": {
                    "fx": 400.0,
                    "fy": 400.0,
                    "cx": 320.0,
                    "cy": 240.0,
                }
            }
            state = monitor_server.build_state(
                root, run_dir, events, None, intrinsics
            )
            self.assertEqual(state["target"]["pixel_uv"], [320.0, 240.0])
            self.assertEqual(len(state["target"]["quad_uv"]), 4)
            self.assertIn(image.name, state["image"]["image_url"])

    def test_all_three_live_camera_tiles_and_target_projection(self) -> None:
        """Expose head and both wrists with current target projections."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            world_hole = np.eye(4)
            world_hole[:3, 3] = [0.01, -0.05, 0.5]
            events = [
                {
                    "event": "wrist_fixture_refinement",
                    "fixture": "detector",
                    "role": "source_arm",
                    "attempt": 1,
                    "frame_id": "source:1",
                    "hole": {
                        "id": "DETECTOR_S01",
                        "mouth_uv": [320.0, 240.0],
                        "mouth_center_world_m": [0.01, -0.05, 0.5],
                        "T_world_hole": world_hole.tolist(),
                        "opening_long_m": 0.0133,
                        "opening_short_m": 0.0058,
                    },
                    "T_world_camera": np.eye(4).tolist(),
                }
            ]
            run_dir = _write_run(root, "live-run", events)
            wrist_dir = run_dir / "wrist_grasp"
            wrist_dir.mkdir()
            (wrist_dir / "source_arm.fixture_detector.1.color.jpg").write_bytes(
                b"jpeg"
            )
            live_dir = run_dir / "live_cameras"
            live_dir.mkdir()
            now = time.time()
            cameras = {}
            for position, role in (
                ("head", "head"),
                ("left_wrist", "source_arm"),
                ("right_wrist", "destination_arm"),
            ):
                file_name = f"{position}.color.jpg"
                (live_dir / file_name).write_bytes(b"jpeg")
                cameras[position] = {
                    "role": role,
                    "color": file_name,
                    "frame_id": f"{position}:1",
                    "captured_at_unix_s": now,
                    "T_world_camera": np.eye(4).tolist(),
                }
            (live_dir / "camera_state.json").write_text(
                json.dumps(
                    {
                        "schema": "usb_live_camera_state_v1",
                        "cameras": cameras,
                    }
                ),
                encoding="utf-8",
            )
            intrinsics = {
                role: {
                    "fx": 400.0,
                    "fy": 400.0,
                    "cx": 320.0,
                    "cy": 240.0,
                }
                for role in ("head", "source_arm", "destination_arm")
            }
            state = monitor_server.build_state(
                root, run_dir, events, None, intrinsics
            )
            self.assertEqual(
                [camera["role"] for camera in state["cameras"]],
                ["head", "source_arm", "destination_arm"],
            )
            self.assertTrue(
                all(camera["image_url"] for camera in state["cameras"])
            )
            self.assertAlmostEqual(
                state["cameras"][0]["target_pixel_uv"][0], 328.0
            )
            self.assertAlmostEqual(
                state["cameras"][1]["target_pixel_uv"][1], 200.0
            )

    def test_image_path_traversal_is_rejected(self) -> None:
        """Refuse assets outside the selected run's wrist folder."""
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "run"
            (run_dir / "wrist_grasp").mkdir(parents=True)
            with self.assertRaises(monitor_server.MonitorError):
                monitor_server.resolve_wrist_image(
                    run_dir, "wrist_grasp/../../secret.jpg"
                )

    def test_world_projection(self) -> None:
        """Project identity-camera points through a pinhole model."""
        intrinsics = {
            "fx": 400.0,
            "fy": 400.0,
            "cx": 320.0,
            "cy": 240.0,
        }
        pixel = monitor_server.project_world_point(
            np.eye(4), intrinsics, [0.01, -0.005, 0.5]
        )
        self.assertEqual(pixel, [328.0, 236.0])

    def test_online_backend_publishes_all_camera_frames(self) -> None:
        """Atomically publish RGB and frame metadata for three cameras."""
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            backend = online_backend.OnlineBackend.__new__(
                online_backend.OnlineBackend
            )
            backend.output = output
            backend.config = {
                "perception": {"T_world_head_camera": np.eye(4).tolist()}
            }
            backend.motion = None
            backend.wrist = None
            backend._camera_publish_last = -100.0
            backend.cameras = types.SimpleNamespace(
                cameras={
                    "RealSense_head": types.SimpleNamespace(position="head"),
                    "RealSense_left": types.SimpleNamespace(
                        position="left_wrist"
                    ),
                    "RealSense_right": types.SimpleNamespace(
                        position="right_wrist"
                    ),
                }
            )
            color = np.zeros((6, 8, 3), dtype=np.uint8)
            frames = {
                "RealSense_head": camera.Frame(
                    color=color,
                    depth=None,
                    timestamp=time.time(),
                    color_intrinsics=(400.0, 400.0, 320.0, 240.0),
                    frame_id="head:1",
                ),
                "RealSense_left": camera.Frame(
                    color=color,
                    depth=None,
                    timestamp=time.time(),
                    color_intrinsics=(400.0, 400.0, 320.0, 240.0),
                    frame_id="left:1",
                ),
                "RealSense_right": camera.Frame(
                    color=color,
                    depth=None,
                    timestamp=time.time(),
                    color_intrinsics=(400.0, 400.0, 320.0, 240.0),
                    frame_id="right:1",
                ),
            }
            backend._publish_camera_frames(frames)
            camera_dir = output / "live_cameras"
            self.assertTrue((camera_dir / "head.color.jpg").is_file())
            self.assertTrue((camera_dir / "left_wrist.color.jpg").is_file())
            self.assertTrue((camera_dir / "right_wrist.color.jpg").is_file())
            state = json.loads(
                (camera_dir / "camera_state.json").read_text(encoding="utf-8")
            )
            self.assertEqual(len(state["cameras"]), 3)

    def test_camera_manager_publishes_latest_frames_in_background(
        self,
    ) -> None:
        """Publish cached frames without waiting for a workflow snapshot."""

        class FakeCamera:
            """Deterministic always-current camera used by CameraManager."""

            def __init__(
                self,
                position: str,
                serial: str,
                **options: object,
            ) -> None:
                del options
                self.position = position
                self.serial = serial
                self.name = f"RealSense_{position}"
                self._sequence = 0

            def connect(self) -> None:
                """Meet the camera lifecycle contract."""

            def disconnect(self) -> None:
                """Meet the camera lifecycle contract."""

            def latest(self) -> tuple[camera.Frame, int]:
                """Return a new frame on every publisher poll."""
                self._sequence += 1
                return (
                    camera.Frame(
                        color=np.zeros((4, 6, 3), dtype=np.uint8),
                        depth=None,
                        timestamp=time.time(),
                        frame_id=f"{self.position}:{self._sequence}",
                    ),
                    self._sequence,
                )

        published = threading.Event()
        payload: list[dict[str, camera.Frame]] = []

        def observer(frames: dict[str, camera.Frame]) -> None:
            payload.append(frames)
            published.set()

        with mock.patch.object(camera, "RealSenseCamera", FakeCamera):
            manager = camera.CameraManager(
                [{"position": "head", "serial": "test"}],
                publish_hz=50,
            )
            try:
                manager.set_snapshot_observer(observer)
                self.assertTrue(published.wait(1.0))
            finally:
                manager.close()
        self.assertEqual(set(payload[0]), {"RealSense_head"})


if __name__ == "__main__":
    unittest.main()
