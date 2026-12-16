"""Regress observed-state execution and its hardware refusal paths."""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import signal
import tempfile
import threading
import time
import unittest
import urllib.error
from collections import abc
from pathlib import Path
from typing import Any
from unittest import mock

import cv2
import numpy as np

from common import paths
from common import task_graph
from sim2real import bundle_slide
from sim2real import camera
from sim2real import live_motion
from sim2real import live_scene
from sim2real import online_backend
from sim2real import real_backend
from sim2real import real_runtime
from sim2real import realman
from sim2real import registered_motion
from sim2real import scene_calibrated
from sim2real import scene_rgbd
from sim2real import tool_frames
from sim2real import usb_plan
from sim2real import usb_supervisor
from sim2real import wrist_visual_servo
from simulation import skill_policy


def pose(x: float, y: float, z: float) -> np.ndarray:
    """Construct a simple pose for deterministic physical-device fakes."""
    result = np.eye(4)
    result[:3, 3] = [x, y, z]
    return result


def observation_document() -> dict[str, Any]:
    """Build twelve paired USBs and explicit empty output/detector evidence."""
    evidence = {"observed": True, "confidence": 1.0}
    fixtures = {}
    objects = []
    for name in live_scene.FIXTURES:
        fixture: dict[str, Any] = {
            **evidence,
            "T_world_fixture": np.eye(4).tolist(),
        }
        if name == "detector":
            fixture["occupant"] = None
        else:
            fixture["slots"] = []
            for row in range(3):
                for column in range(4):
                    identity = f"usb_{row * 4 + column}"
                    location = pose(column * 0.03, row * 0.03, 0.02)
                    fixture["slots"].append(
                        {
                            **evidence,
                            "slot": [row, column],
                            "T_world_usb_target": location.tolist(),
                            "occupant": identity if name == "source" else None,
                        }
                    )
                    if name == "source":
                        objects.append(
                            {
                                **evidence,
                                "id": identity,
                                "slot": [row, column],
                                "location": "source",
                                "T_world_usb": location.tolist(),
                                "pose_measured": True,
                            }
                        )
        fixtures[name] = fixture
    return {
        "schema": live_scene.SCHEMA,
        "frame": "world",
        "frame_id": "camera:1",
        "captured_at_unix_s": time.time(),
        "fixtures": fixtures,
        "objects": objects,
        "lamp": {"visible": True, "state": "off"},
    }


class SceneValidationTest(unittest.TestCase):
    """Check inventory conservation, visibility and observation freshness."""

    def test_complete_inventory(self) -> None:
        """Accept twelve identities and explicitly observed empty slots."""
        observation = live_scene.SceneSource().parse(observation_document())
        self.assertEqual(len(observation.objects), 12)
        self.assertIsNone(observation.occupant("detector"))

    def test_registered_pose_fallback_source_is_preserved(self) -> None:
        """Keep the explicit non-measured pose provenance in observations."""
        document = observation_document()
        document["objects"][0].update(
            pose_measured=False,
            pose_source="registered_slot_after_bundle_occupancy",
        )
        observation = live_scene.SceneSource().parse(document)
        usb = observation.objects["usb_0"]
        self.assertFalse(usb.pose_measured)
        self.assertEqual(
            usb.pose_source, "registered_slot_after_bundle_occupancy"
        )

    def test_stale_duplicate_and_future_frames(self) -> None:
        """Refuse cached evidence even if it declares a full inventory."""
        source = live_scene.SceneSource()
        document = observation_document()
        source.parse(document)
        with self.assertRaisesRegex(ValueError, "duplicated"):
            source.parse(document)
        document["frame_id"] = "camera:2"
        with self.assertRaisesRegex(ValueError, "out of order"):
            source.parse(document)
        for stamp, reason in (
            (time.time() - 10, "stale .*age=.*limit="),
            (time.time() + 1, "future dated"),
            (float("nan"), "invalid timestamp"),
        ):
            document = observation_document()
            document["captured_at_unix_s"] = stamp
            with self.subTest(stamp=stamp), self.assertRaisesRegex(
                ValueError, reason
            ):
                live_scene.SceneSource().parse(document)

    def test_unknown_empty_slot_is_not_empty_evidence(self) -> None:
        """Refuse an occluded output slot."""
        document = observation_document()
        document["fixtures"]["output"]["slots"][0]["observed"] = False
        with self.assertRaises(ValueError):
            live_scene.SceneSource().parse(document)

    def test_missing_duplicate_and_wrong_identity(self) -> None:
        """Reject loss, duplication and a source/output paired-slot mismatch."""
        for change in ("missing", "duplicate", "wrong_slot", "ghost"):
            document = observation_document()
            if change == "missing":
                document["objects"].pop()
            elif change == "duplicate":
                document["objects"][-1] = document["objects"][0]
            elif change == "wrong_slot":
                document["objects"][0]["slot"] = [0, 1]
            else:
                document["fixtures"]["output"]["slots"][0]["occupant"] = "usb_0"
            with self.subTest(change=change), self.assertRaises(ValueError):
                live_scene.SceneSource().parse(document)

    def test_invalid_rigid_transform(self) -> None:
        """Refuse reflection, scaling and nonfinite pose matrices."""
        for value in (-1, 2, float("nan")):
            matrix = np.eye(4)
            matrix[0, 0] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                live_scene.rigid(matrix)


class Clock:
    """Advance deterministic graph and sensor time without wall-clock sleeps."""

    def __init__(self) -> None:
        """Start at a positive monotonic time and a current wall-clock epoch."""
        self.value = 100.0
        self.epoch = time.time() - self.value

    def monotonic(self) -> float:
        """Return elapsed controller time."""
        return self.value

    def time(self) -> float:
        """Return the matching sensor timestamp epoch."""
        return self.epoch + self.value

    def advance(self, duration: float = 0.05) -> None:
        """Advance time by one command or camera interval."""
        self.value += duration


class Plant:
    """A fake physical workcell with independently held and released objects."""

    def __init__(self, *, initial_detector: bool = False) -> None:
        """Place all paired USBs in sources or one initial detector occupant."""
        self.clock = Clock()
        self.poses = {
            "source_arm": pose(-0.3, 0, 0.2),
            "destination_arm": pose(0.3, 0, 0.2),
        }
        self.feedback = {role: 85 for role in live_motion.ROLES}
        self.locations = {f"usb_{i}": "source" for i in range(12)}
        self.targets = {
            "source": {
                (row, column): pose(-0.2 + column * 0.03, row * 0.03, 0.02)
                for row in range(3)
                for column in range(4)
            },
            "output": {
                (row, column): pose(0.1 + column * 0.03, row * 0.03, 0.02)
                for row in range(3)
                for column in range(4)
            },
        }
        self.detector = pose(0, -0.1, 0.02)
        self.usb_poses = {
            f"usb_{i}": self.targets["source"][(i // 4, i % 4)].copy()
            for i in range(12)
        }
        if initial_detector:
            self.locations["usb_0"] = "detector"
            self.usb_poses["usb_0"] = self.detector.copy()
        self.pickups: list[tuple[str, str]] = []
        self.closed = []
        self.frame = 0
        self.bad_output = False
        self.classifier = mock.Mock()
        self.classifier.classify.side_effect = self._classify_lamp

    def _classify_lamp(self, image: np.ndarray) -> dict[str, Any]:
        """Return the plant's current lamp state for a fresh camera frame."""
        del image
        return {
            "visible": True,
            "state": (
                "green" if "detector" in self.locations.values() else "off"
            ),
        }

    def observe(
        self, frames: abc.Mapping[str, object], context: dict[str, Any]
    ) -> live_scene.Observation:
        """Return observed plant state, independently of expected_locations."""
        del frames, context
        self.clock.advance()
        self.frame += 1
        objects = {
            identity: live_scene.Usb(
                identity,
                (int(identity[4:]) // 4, int(identity[4:]) % 4),
                location,
                self.usb_poses[identity].copy(),
            )
            for identity, location in self.locations.items()
        }
        return live_scene.Observation(
            str(self.frame),
            self.clock.time(),
            {name: np.eye(4) for name in live_scene.FIXTURES},
            self.targets,
            objects,
            {
                "visible": True,
                "state": "green"
                if "detector" in self.locations.values()
                else "off",
            },
        )


class TransientObservationPlant(Plant):
    """Fail initial observations before returning the physical state."""

    def __init__(self, failures: int = 1) -> None:
        """Arm registration failures before the first success."""
        super().__init__()
        self.observation_failures = failures

    def observe(
        self, frames: abc.Mapping[str, object], context: dict[str, Any]
    ) -> live_scene.Observation:
        """Raise once, as an intermittent camera registration can."""
        if self.observation_failures:
            self.observation_failures -= 1
            raise OSError("transient tray registration service failure")
        return super().observe(frames, context)


class TransientDriftPlant(Plant):
    """Return one rejected fixture hypothesis before a stable observation."""

    def __init__(self) -> None:
        """Start at the first observation."""
        super().__init__()
        self.observations = 0

    def observe(
        self, frames: abc.Mapping[str, object], context: dict[str, Any]
    ) -> live_scene.Observation:
        """Shift the second fixture frame beyond the configured drift bound."""
        observation = super().observe(frames, context)
        self.observations += 1
        if self.observations != 2:
            return observation
        fixtures = {
            name: pose.copy() for name, pose in observation.fixtures.items()
        }
        fixtures["source"][0, 3] += 0.005
        return live_scene.Observation(
            observation.frame_id,
            observation.captured_at,
            fixtures,
            observation.slots,
            observation.objects,
            observation.lamp,
            observation.fixture_pose_source,
        )


class FakeArm:
    """Expose connection/frame reads without loading a vendor SDK."""

    def __init__(self, plant: Plant, role: str) -> None:
        """Bind one physical role to the test plant."""
        self.plant = plant
        self.role = role

    def frame_transforms(self) -> dict[str, Any]:
        """Return the measured active controller frames."""
        return {
            "tool": {"name": "zhixin", "pose": [0.0] * 6},
            "work": {"name": "World", "pose": [0.0] * 6},
        }

    def state(
        self, *, allow_current_protection: bool = False
    ) -> realman.ArmState:
        """Read measured TCP and gripper feedback from the fake plant."""
        del allow_current_protection
        return realman.ArmState(
            live_scene.pose_values(self.plant.poses[self.role]),
            (0.0,) * 7,
            self.plant.feedback[self.role],
            self.plant.clock.time(),
        )

    def close(self) -> None:
        """Record disconnecting both roles after success or failure."""
        self.plant.closed.append(self.role)


class FakeCameras:
    """Return captures without opening host-connected devices."""

    def __init__(self, configs: object, plant: Plant) -> None:
        """Accept the same construction boundary as the hardware manager."""
        del configs
        self._head = mock.Mock()
        self._head.position = "head"
        self._head.read.side_effect = self._read_head
        self._plant = plant
        self._frame = 0

    @property
    def cameras(self) -> dict[str, object]:
        """Expose the same connected-camera view as CameraManager."""
        return {"RealSense_head": self._head}

    def _read_head(self, *, timeout_ms: int) -> camera.Frame:
        """Return a current lamp frame from the simulated head camera."""
        del timeout_ms
        self._frame += 1
        return camera.Frame(
            color=np.zeros((1, 1, 3), dtype=np.uint8),
            depth=None,
            timestamp=self._plant.clock.time(),
            frame_id=f"head:{self._frame}",
        )

    def snapshot_by_position(self, **kwargs: object) -> dict[str, object]:
        """Let the independent plant supply the sensor observation."""
        del kwargs
        return {}

    def close(self) -> None:
        """Release the fake capture manager."""

    def warmup(self, *, frames: int) -> None:
        """Accept exposure warmup without opening a camera."""
        del frames


class LampEvidenceTest(unittest.TestCase):
    """Use a new head frame after slow scene registration finishes."""

    def test_stale_scene_reuses_only_its_occupancy(self) -> None:
        """Refresh the lamp independently while retaining registered poses."""
        clock = Clock()
        head = mock.Mock()
        head.position = "head"
        frame = camera.Frame(
            color=np.zeros((8, 8, 3), dtype=np.uint8),
            depth=None,
            timestamp=clock.time(),
            frame_id="head:2",
        )
        head.read.return_value = frame
        cameras = mock.Mock()
        cameras.cameras = {"RealSense_head": head}
        backend = object.__new__(online_backend.OnlineBackend)
        backend.cameras = cameras
        backend.source = mock.Mock()
        backend.source.classifier.classify.return_value = {
            "visible": True,
            "state": "off",
        }
        backend.settings = {"scene": {"timeout_s": 1.0}}
        backend.started = clock.monotonic()
        backend.events = []
        stale = live_scene.Observation(
            "scene:1",
            clock.time() - 1.0,
            {},
            {},
            {},
            {"visible": True, "state": "green"},
        )
        with tempfile.TemporaryDirectory() as temporary:
            backend.output = Path(temporary)
            with mock.patch.object(online_backend, "time", clock):
                frame_id, lamp = backend._lamp_evidence(stale)
        self.assertEqual(frame_id, "head:2")
        self.assertEqual(lamp["state"], "off")
        head.read.assert_called_once()

    def test_lamp_recovers_on_last_frame_without_resetting_gate(self) -> None:
        """Discard stale frames and use only the newly observed lamp."""
        backend = object.__new__(online_backend.OnlineBackend)
        backend.cameras = mock.Mock()
        backend.settings = {"scene": {"timeout_s": 1}}
        backend._motion = mock.Mock()
        backend._record = mock.Mock()
        backend.source = mock.Mock()
        backend.source.classifier.classify.return_value = {
            "visible": True, "state": "green"
        }
        stale = mock.Mock(timestamp=1.0)
        fresh = mock.Mock(timestamp=10.0, frame_id="head:11")
        backend._read_head = mock.Mock(side_effect=[stale] * 10 + [fresh])
        with mock.patch.object(online_backend.time, "time", return_value=10.0):
            frame_id, _ = backend._lamp_evidence(mock.Mock(captured_at=1.0))
        self.assertEqual(frame_id, "head:11")
        backend.source.classifier.classify.assert_called_once_with(fresh.color)
        self.assertEqual(backend._motion.return_value.wait.call_count, 10)


class PartialCadPoseFitTest(unittest.TestCase):
    """Measure the exposed part of an inserted USB from current depth."""

    def test_visible_cad_icp_returns_a_pose_instead_of_prior(self) -> None:
        """Apply bounded depth alignment while retaining an explicit method."""
        source = object.__new__(scene_calibrated.CalibratedSceneSource)
        source.world_camera = np.eye(4)
        source._world_rays = np.zeros((2, 2, 3))
        source._world_rays[0, 0, 2] = 1.0
        source.settings = {
            "occupancy_usb_bounds_m": [[-0.01, 0, -0.01], [0.01, 0.02, 0.01]]
        }
        source.occupancy_evidence = {(0, 0, 2, 2): {"selected_pixels": 4}}
        source._occupancy_matcher = mock.Mock()
        source._occupancy_matcher.match.return_value = mock.Mock(
            evidence={
                "local_alignment_translation_m": [0.001, 0.002, 0.003],
                "local_alignment_rotation_rad": [0.0, 0.0, 0.01],
            }
        )
        mask = np.zeros((2, 2), dtype=bool)
        mask[0, 0] = True
        fitted = source._fit(
            camera.Frame(
                np.zeros((2, 2, 3), dtype=np.uint8),
                np.ones((2, 2), dtype=np.uint16),
                time.time(),
            ),
            np.ones((2, 2)),
            mask,
            np.eye(4),
            np.eye(3),
            selected_pixels=4,
            roi=[0, 0, 2, 2],
        )
        np.testing.assert_allclose(fitted[:3, 3], [0.001, 0.002, 0.003])
        self.assertAlmostEqual(fitted[0, 1], -0.01, places=6)
        self.assertEqual(
            source.occupancy_evidence[(0, 0, 2, 2)]["pose_measurement_method"],
            "visible_cad_icp",
        )


class FakeMotion:
    """Track rigidly held objects, rather than mirroring graph state changes."""

    def __init__(self, arms: dict[str, FakeArm], config: object) -> None:
        """Connect motion to the shared physical plant."""
        del config
        self.plant = arms["source_arm"].plant

    def check(self) -> None:
        """Model a healthy controller monitor."""

    def world_tcp(self, role: str) -> np.ndarray:
        """Return the plant's current measured TCP."""
        return self.plant.poses[role].copy()

    def move(
        self, role: str, target: np.ndarray, *, time_scale: float = 1
    ) -> None:
        """Move held payloads with the physical gripper."""
        del time_scale
        self.plant.poses[role] = target.copy()
        for identity, location in self.plant.locations.items():
            if location == role:
                self.plant.usb_poses[identity] = target.copy()
        self.plant.clock.advance()

    def gripper(self, role: str, command: int, *, opening: bool) -> None:
        """Attach the nearest USB or release the currently held one."""
        del command
        self.plant.feedback[role] = 85 if opening else 20
        if not opening:
            identity = min(
                self.plant.usb_poses,
                key=lambda key: np.linalg.norm(
                    self.plant.usb_poses[key][:3, 3]
                    - self.plant.poses[role][:3, 3]
                ),
            )
            if (
                np.linalg.norm(
                    self.plant.usb_poses[identity][:3, 3]
                    - self.plant.poses[role][:3, 3]
                )
                > 0.001
            ):
                raise RuntimeError("Gripper closed without an object")
            self.plant.locations[identity] = role
            self.plant.pickups.append((role, identity))
        else:
            for identity, location in self.plant.locations.items():
                if location != role:
                    continue
                near_detector = (
                    np.linalg.norm(
                        self.plant.poses[role][:3, 3]
                        - self.plant.detector[:3, 3]
                    )
                    < 0.001
                )
                self.plant.locations[identity] = (
                    "detector" if near_detector else "output"
                )
                if self.plant.bad_output and not near_detector:
                    self.plant.usb_poses[identity][0, 3] += 0.003
        self.plant.clock.advance()

    def begin_grasp_motion(self, role: str) -> None:
        """Model entry into a bounded held-object movement."""
        del role

    def end_grasp_motion(self, role: str) -> None:
        """Model restoring the ordinary collision envelope."""
        del role

    def end_startup_motion(self) -> None:
        """Model restoring ordinary limits after startup recovery."""

    def rebase_force(self, role: str) -> np.ndarray:
        """Model a fresh orientation-specific unloaded force baseline."""
        del role
        return np.zeros(6)

    def begin_local_recovery(self, role: str, error: Exception) -> bool:
        """Model an ordinary error that does not latch the force monitor."""
        del role, error
        return False

    def end_local_recovery(self, role: str) -> None:
        """Model restoring ordinary limits after a local retreat."""
        del role

    def external_wrench(self, role: str) -> np.ndarray:
        """Report an unloaded fake sensor during contact probing."""
        del role
        return np.zeros(6)

    def wait(self, duration_s: float) -> None:
        """Advance physical time during handoff and verification dwells."""
        self.plant.clock.advance(duration_s)

    def close(self) -> None:
        """Release fake monitoring."""


def plant_config(plant: Plant) -> dict[str, Any]:
    """Create configuration values solely for fake-device regression."""
    hardware = json.loads(
        (paths.CONFIGS_DIR / "usb_cycle_hardware.json").read_text()
    )
    config = real_runtime.template(hardware)
    config["hardware_control_authorized"] = True
    settings = config["online_backend"]
    settings["T_detector_usb_target"] = plant.detector.tolist()
    settings["scene"] = {
        "kind": "http",
        "url": "http://127.0.0.1:1",
        "maximum_age_s": 1.0,
        "minimum_confidence": 0.9,
        "timeout_s": 0.1,
    }
    for role in live_motion.ROLES:
        config["arms"][role].update(
            ip=role,
            port=8080,
            T_world_real_base=np.eye(4).tolist(),
            T_real_flange_controller_tcp=np.eye(4).tolist(),
        )
        settings["arms"][role].update(
            park_world_tcp=plant.poses[role].tolist(),
            transit_world_tcp=[plant.poses[role].tolist()],
            T_usb_controller_tcp=np.eye(4).tolist(),
            approach_height_offset_m=0,
            tcp_bounds_world_m=[[-1, -1, -1], [1, 1, 1]],
            joint_limits_deg=[[-180, 180]] * 7,
            open_feedback_range=[80, 90],
            grasp_feedback_range=[15, 25],
        )
    return config


class OnlineEvidenceTest(unittest.TestCase):
    """Check evidence logging without opening devices."""

    def test_nested_measurements_keep_json_types(self) -> None:
        """Keep true and false distinct and reject invalid measurements."""
        backend = object.__new__(online_backend.OnlineBackend)
        backend.started = time.monotonic()
        backend.events = []
        with tempfile.TemporaryDirectory() as directory:
            backend.output = Path(directory)
            backend._record(
                "bundle_force_insertion",
                direct_tray_entry=np.bool_(True),
                samples=[{
                    "confirmed": np.bool_(False),
                    "count": np.int64(3),
                    "depth_mm": np.float32(8.5),
                }],
            )
            for invalid in (np.float32("nan"), np.float32("inf")):
                with self.assertRaises(ValueError):
                    backend._record("invalid", value=invalid)
            with self.assertRaises(TypeError):
                backend._record("invalid", value=object())
            path = backend.output / "evidence.jsonl"
            recorded = json.loads(path.read_text())
        self.assertEqual(len(backend.events), 1)
        self.assertIs(recorded["direct_tray_entry"], True)
        sample = recorded["samples"][0]
        self.assertIs(sample["confirmed"], False)
        self.assertEqual(sample["count"], 3)
        self.assertEqual(sample["depth_mm"], 8.5)


class OnlineGraphTest(unittest.TestCase):
    """Run the actual exported graph against independent fake devices."""

    def run_plant(
        self,
        plant: Plant,
        *,
        commissioning: bool = False,
        plan: usb_plan.Plan | None = None,
    ) -> tuple[bool, list[dict[str, Any]]]:
        """Exercise the official graph executor and collect skill evidence."""
        config = plant_config(plant)
        with (
            tempfile.TemporaryDirectory(prefix="usb-online-test-") as temporary,
            mock.patch.object(online_backend, "time", plant.clock),
            mock.patch.object(
                online_backend.live_motion, "MotionController", FakeMotion
            ),
        ):
            backend = online_backend.OnlineBackend(
                config,
                skill_policy.SkillPolicy(),
                Path(temporary),
                commissioning=commissioning,
                source=plant,
                arm_factory=lambda role, port, **kwargs: FakeArm(plant, role),
                camera_factory=lambda configs: FakeCameras(configs, plant),
            )
            if plan is not None:
                supervisor = usb_supervisor.Supervisor(Path(temporary))
                self.addCleanup(supervisor.close)
                supervisor.pending = False
                backend.operator = supervisor
                backend.plan = plan
                backend.output_mapping = plan.mapping
            connector = task_graph.TaskConnector(backend)
            try:
                try:
                    success = task_graph.execute_graph(
                        real_runtime.PACKAGE / "workflow.json",
                        connector,
                        Path(temporary),
                    )
                except Exception as error:
                    success = False
                    self.graph_failure = f"{connector.failure}: {error}"
                return (
                    success and connector.episode_complete,
                    connector.completed,
                )
            finally:
                backend.close()

    def test_all_twelve_slots_complete_once(self) -> None:
        """Transfer twelve identities and terminate after the last one."""
        plant = Plant()
        success, skills = self.run_plant(plant)
        self.assertTrue(success, getattr(self, "graph_failure", ""))
        self.assertEqual(set(plant.locations.values()), {"output"})
        self.assertEqual(len(plant.pickups), 24)
        self.assertEqual(len(set(plant.pickups)), 24)
        self.assertEqual(skills[-1]["route"], "complete")
        self.assertCountEqual(plant.closed, live_motion.ROLES)

    def test_operator_order_recovers_after_detector_release(self) -> None:
        """Retry the failed verification without a second pickup or release."""

        class ShiftedPlant(Plant):
            """Simulate failed vision immediately after a detector deposit."""

            misses = online_backend.SCENE_OBSERVATION_ATTEMPTS

            def observe(
                self, frames: abc.Mapping[str, object], context: dict[str, Any]
            ) -> live_scene.Observation:
                """Return the physical output geometry in USB identity order."""
                if self.locations["usb_7"] == "detector" and self.misses:
                    self.misses -= 1
                    raise ValueError("Tray CAD footprint is insufficient")
                scene = super().observe(frames, context)
                mapping = context["output_mapping"]
                output = {
                    divmod(index, 4): self.targets["output"][divmod(hole, 4)]
                    for hole, index in enumerate(mapping)
                }
                return dataclasses.replace(
                    scene, slots={**scene.slots, "output": output}
                )

        plant = ShiftedPlant(initial_detector=True)
        inventory = usb_plan.Inventory(
            tuple(range(1, 12)), 0, (), usb_plan.SLOTS
        )
        plan = inventory.plan(
            {"source": [7, 3], "output": [8, 2, 6], "remaining": False}
        )
        success, skills = self.run_plant(plant, plan=plan)
        self.assertTrue(success, getattr(self, "graph_failure", ""))
        self.assertEqual(plant.misses, 0)
        self.assertEqual(
            plant.pickups,
            [
                ("destination_arm", "usb_0"),
                ("source_arm", "usb_7"),
                ("destination_arm", "usb_7"),
                ("source_arm", "usb_3"),
                ("destination_arm", "usb_3"),
            ],
        )
        self.assertEqual(
            [
                item["usb_id"]
                for item in skills
                if item["stage"] == "verify_output"
            ],
            ["usb_0", "usb_7", "usb_3"],
        )
        for index, hole in plan.pairs():
            np.testing.assert_allclose(
                plant.usb_poses[f"usb_{index}"],
                plant.targets["output"][divmod(hole, 4)],
            )

    def test_closing_can_drag_the_tray_through_the_full_batch(self) -> None:
        """Continue all slots when each confirmed close shifts the tray."""

        class DraggedTrayPlant(Plant):
            """Expose a new source fixture pose after each source close."""

            def __init__(self) -> None:
                """Start with a stationary source tray."""
                super().__init__()
                self.source_shift_m = 0.0

            def observe(
                self,
                frames: abc.Mapping[str, object],
                context: dict[str, Any],
            ) -> live_scene.Observation:
                """Observe the tray's actual position after gripper contact."""
                observation = super().observe(frames, context)
                fixtures = {
                    name: value.copy()
                    for name, value in observation.fixtures.items()
                }
                fixtures["source"][1, 3] = self.source_shift_m
                return dataclasses.replace(observation, fixtures=fixtures)

        plant = DraggedTrayPlant()
        original_gripper = FakeMotion.gripper

        def close_with_tray_contact(
            motion: FakeMotion,
            role: str,
            command: int,
            *,
            opening: bool,
        ) -> None:
            original_gripper(motion, role, command, opening=opening)
            if role != "source_arm" or opening:
                return
            plant.source_shift_m += 0.005
            for target in plant.targets["source"].values():
                target[1, 3] += 0.005
            for identity, location in plant.locations.items():
                if location == "source":
                    plant.usb_poses[identity][1, 3] += 0.005

        with mock.patch.object(
            FakeMotion, "gripper", new=close_with_tray_contact
        ):
            success, _ = self.run_plant(plant)

        self.assertTrue(success, getattr(self, "graph_failure", ""))
        self.assertEqual(set(plant.locations.values()), {"output"})
        self.assertEqual(len(plant.pickups), 24)
        self.assertAlmostEqual(plant.source_shift_m, 0.06)

    def test_initial_detector_is_processed_first(self) -> None:
        """Resume a verified detector occupant before picking a source USB."""
        plant = Plant(initial_detector=True)
        success, _ = self.run_plant(plant)
        self.assertTrue(success, getattr(self, "graph_failure", ""))
        self.assertEqual(plant.pickups[0], ("destination_arm", "usb_0"))
        self.assertEqual(len(plant.pickups), 23)

    def test_transient_scene_failure_is_retried(self) -> None:
        """Use a fresh capture after one intermittent registration failure."""
        plant = TransientObservationPlant()
        success, _ = self.run_plant(plant)
        self.assertTrue(success, getattr(self, "graph_failure", ""))
        self.assertEqual(plant.observation_failures, 0)
        self.assertEqual(set(plant.locations.values()), {"output"})

    def test_scene_observation_recovers_after_ten_failures(self) -> None:
        """Use the last permitted attempt for a short depth-data outage."""
        plant = TransientObservationPlant(failures=10)
        success, _ = self.run_plant(plant)
        self.assertTrue(success, getattr(self, "graph_failure", ""))
        self.assertEqual(plant.observation_failures, 0)
        self.assertEqual(set(plant.locations.values()), {"output"})

    def test_transient_fixture_drift_is_retried(self) -> None:
        """Reject one bad pose and continue from the next stable capture."""
        plant = TransientDriftPlant()
        success, _ = self.run_plant(plant)
        self.assertTrue(success, getattr(self, "graph_failure", ""))
        self.assertGreaterEqual(plant.observations, 3)
        self.assertEqual(set(plant.locations.values()), {"output"})

    def test_detector_uses_a_specific_fixture_drift_gate(self) -> None:
        """Allow detector fit jitter without loosening tray drift checks."""
        config = plant_config(Plant())
        settings = config["online_backend"]
        settings["detector_fixture_drift_m"] = 0.01
        settings["detector_fixture_drift_rad"] = 0.25
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = settings

        self.assertFalse(
            backend._fixture_drift_exceeded("detector", 0.0047, 0.185)
        )
        self.assertTrue(
            backend._fixture_drift_exceeded("source", 0.0047, 0.185)
        )

    def test_bad_output_aborts_before_next_source(self) -> None:
        """Refuse success when a released USB misses its output by 3 mm."""
        plant = Plant()
        plant.bad_output = True
        success, skills = self.run_plant(plant)
        self.assertFalse(success)
        self.assertEqual(len(plant.pickups), 2)
        self.assertNotIn("verify_output", [item["stage"] for item in skills])
        self.assertCountEqual(plant.closed, live_motion.ROLES)

    def test_no_authorization_opens_no_devices(self) -> None:
        """Keep the hardware constructor behind an explicit control grant."""
        config = plant_config(Plant())
        config["hardware_control_authorized"] = False
        factory = mock.Mock(side_effect=AssertionError("Device opened"))
        with self.assertRaises(PermissionError):
            online_backend.OnlineBackend(
                config,
                skill_policy.SkillPolicy(),
                Path("/unused"),
                arm_factory=factory,
            )
        factory.assert_not_called()

    def test_existing_outputs_are_verified_without_new_pickups(self) -> None:
        """Verify existing outputs before declaring the batch complete."""
        plant = Plant()
        for identity in plant.locations:
            index = int(identity[4:])
            plant.locations[identity] = "output"
            plant.usb_poses[identity] = plant.targets["output"][
                (index // 4, index % 4)
            ].copy()
        success, skills = self.run_plant(plant)
        self.assertTrue(success, getattr(self, "graph_failure", ""))
        self.assertEqual(plant.pickups, [])
        self.assertEqual(
            [item["stage"] for item in skills], ["prepare", "observe"]
        )

    def test_bad_existing_output_is_not_silently_counted_complete(self) -> None:
        """Check seating even for objects present before startup."""
        plant = Plant()
        plant.locations["usb_0"] = "output"
        plant.usb_poses["usb_0"] = plant.targets["output"][(0, 0)].copy()
        plant.usb_poses["usb_0"][0, 3] += 0.003
        success, _ = self.run_plant(plant)
        self.assertFalse(success)
        self.assertEqual(plant.pickups, [])

    def test_commissioning_inventory_accepts_preexisting_outputs(self) -> None:
        """Treat an initial partial batch as inventory during commissioning."""
        plant = Plant()
        for identity in plant.locations:
            index = int(identity[4:])
            plant.locations[identity] = "output"
            plant.usb_poses[identity] = plant.targets["output"][
                (index // 4, index % 4)
            ].copy()
        plant.usb_poses["usb_0"][0, 3] += 0.003
        success, skills = self.run_plant(plant, commissioning=True)
        self.assertTrue(success, getattr(self, "graph_failure", ""))
        self.assertEqual(plant.pickups, [])
        self.assertEqual(
            [item["stage"] for item in skills], ["prepare", "observe"]
        )


class PickupFixtureMotionTest(unittest.TestCase):
    """Accept tray movement caused by closing while retaining other checks."""

    def backend(
        self, *, after_close: bool
    ) -> online_backend.OnlineBackend:
        """Build an observer with one moved source tray and no hardware."""
        plant = Plant()
        observation = plant.observe({}, {})
        fixtures = {
            name: value.copy() for name, value in observation.fixtures.items()
        }
        fixtures["source"][1, 3] = 0.015
        backend = object.__new__(online_backend.OnlineBackend)
        backend.config = plant_config(plant)
        backend.settings = backend.config["online_backend"]
        backend._fixtures = observation.fixtures
        backend._pickup_motion_pending = {"source"} if after_close else set()
        backend.expected = {}
        backend.selected = None
        backend.relative = None
        backend.source = mock.Mock()
        backend.source.observe.return_value = dataclasses.replace(
            observation, fixtures=fixtures
        )
        backend.cameras = mock.Mock()
        backend.cameras.snapshot_by_position.return_value = {}
        backend._motion = mock.Mock(return_value=mock.Mock())
        backend.planner = mock.Mock()
        backend._record = mock.Mock()
        backend._parked = mock.Mock(return_value=True)
        return backend

    def _released_output(self) -> online_backend.OnlineBackend:
        """Reproduce a moved source after the destination arm has parked."""
        backend = self.backend(after_close=False)
        original = backend.source.observe.return_value
        source = pose(0.042, 0, 0)
        angle = np.deg2rad(44)
        source[:2, :2] = [
            [np.cos(angle), -np.sin(angle)],
            [np.sin(angle), np.cos(angle)],
        ]
        original.fixtures["source"] = source
        for identity, usb in original.objects.items():
            original.objects[identity] = dataclasses.replace(
                usb, world_pose=source @ usb.world_pose
            )
        original.slots["source"] = {
            slot: source @ target
            for slot, target in original.slots["source"].items()
        }
        backend.selected = original.objects["usb_0"]
        original.objects["usb_0"] = dataclasses.replace(
            backend.selected,
            location="output",
            world_pose=original.slots["output"][(0, 0)],
            pose_measured=False,
            pose_source="registered_slot_after_bundle_occupancy",
        )
        backend.expected = {
            key: usb.location for key, usb in original.objects.items()
        }
        backend.source.observe.side_effect = (
            dataclasses.replace(
                original, frame_id=f"head:{i}", captured_at=10 + 1.4 * i
            )
            for i in range(20)
        )
        backend.settings.update(
            allow_registered_pose_fallback=True,
            insertion={"tray_target_depth_m": 0.0095},
            verification_timeout_s=15,
            output_dwell_s=1.5,
        )
        backend.settings["scene"]["maximum_age_s"] = 2.0
        backend._last_release_evidence = {
            "identity": "usb_0",
            "slot": (0, 0),
            "role": "destination_arm",
            "location": "output",
            "parked_at_unix_s": 9.0,
        }
        backend._last_insertion_evidence = dict(
            backend._last_release_evidence,
            fixture="output",
            outcome="reached",
            target_depth_m=0.0095,
            measured_insertion_m=0.009901,
        )
        backend.started = time.monotonic()
        backend.complete = set()
        backend.verified_seating = None
        backend.policy = skill_policy.SkillPolicy()
        backend.arms = {role: mock.Mock() for role in live_motion.ROLES}
        backend._parked = mock.Mock(return_value=True)
        return backend

    def test_pickup_rechecks_only_completed_output_conflicts(self) -> None:
        """Require two fresh matching views after an apparent tray swap."""
        for case in ("fresh", "persistent", "duplicate", "gap", "unparked"):
            with self.subTest(case=case):
                backend = self._released_output()
                backend.perform("verify_output")
                backend.perform("observe")
                backend.planner.update.reset_mock()
                scene = backend.observation
                moved = dataclasses.replace(
                    scene.objects["usb_0"], location="source"
                )
                frames = []
                for index in range(online_backend.SCENE_OBSERVATION_ATTEMPTS):
                    frame = dataclasses.replace(
                        scene,
                        frame_id=f"recheck:{index}",
                        captured_at=scene.captured_at + index + 1,
                    )
                    if not index or case == "persistent":
                        frame = dataclasses.replace(
                            frame, objects={**frame.objects, "usb_0": moved}
                        )
                    elif case == "duplicate":
                        frame = dataclasses.replace(frame, frame_id="duplicate")
                    elif case == "gap":
                        frame = dataclasses.replace(
                            frame, captured_at=scene.captured_at + index * 3
                        )
                    frames.append(frame)
                if case == "unparked":
                    backend._parked.return_value = False
                backend.source.observe.side_effect = frames
                if case == "fresh":
                    result = backend._observe(
                        fit_active=False, recheck_output=True
                    )
                    self.assertIs(result, frames[2])
                    backend.planner.update.assert_called_once()
                else:
                    with self.assertRaisesRegex(RuntimeError, "inventory|left"):
                        backend._observe(fit_active=False, recheck_output=True)
                    backend.planner.update.assert_not_called()
                self.assertEqual(backend.complete, {"usb_0"})
                self.assertEqual(backend.expected["usb_0"], "output")

    def test_moved_source_is_rechecked_after_output_verification(self) -> None:
        """Count the release, then plan the next pickup from fresh geometry."""
        backend = self._released_output()
        backend.perform("verify_output")
        self.assertEqual(backend.complete, {"usb_0"})
        backend.planner.update.assert_not_called()
        np.testing.assert_allclose(backend._fixtures["source"], np.eye(4))
        with self.assertRaisesRegex(RuntimeError, "requires registration"):
            backend._move("source_arm", np.eye(4))
        step = backend.perform("observe")
        self.assertEqual(step["usb_id"], "usb_1")
        self.assertFalse(backend._source_refresh_pending)
        self.assertAlmostEqual(backend._fixtures["source"][0, 3], 0.042)
        backend.planner.check_layout.assert_not_called()
        np.testing.assert_allclose(
            backend.source_pickup_pose["world_pose"],
            backend.observation.slots["source"][(0, 1)],
        )

    def test_new_source_uses_per_move_path_checks(self) -> None:
        """Do not reject a valid scene from a separate whole-batch solve."""
        backend = self._released_output()
        backend.perform("verify_output")
        backend.planner.check_layout.side_effect = ValueError("unreachable")
        step = backend.perform("observe")
        self.assertEqual(step["usb_id"], "usb_1")
        self.assertFalse(backend._source_refresh_pending)
        self.assertEqual(backend.complete, {"usb_0"})
        self.assertAlmostEqual(backend._fixtures["source"][0, 3], 0.042)
        backend.planner.check_layout.assert_not_called()
        backend.planner.plan.assert_not_called()

    def _unstable_source_views(
        self, scene: live_scene.Observation
    ) -> list[live_scene.Observation]:
        """Supply competing fresh poses throughout ten registration retries."""
        frames = []
        for index in range(60):
            fixture = scene.fixtures["source"].copy()
            fixture[0, 3] += 0.008 * (index % 2)
            frames.append(dataclasses.replace(
                scene,
                frame_id=f"retry:{index}",
                captured_at=scene.captured_at + 0.6 * (index + 1),
                fixtures={**scene.fixtures, "source": fixture},
            ))
        return frames

    def test_source_refresh_retries_after_disagreeing_final_views(self) -> None:
        """Replay the USB 1 refresh ending with a 4.24 mm position jump."""
        positions_mm = (
            (-259.189, 1.347), (-260.091, 1.747), (-258.474, 0.329),
            (-262.039, 3.251), (-261.771, 3.514), (-259.347, 1.361),
            (-263.503, 4.438), (-262.176, 3.581), (-259.057, 1.269),
            (-261.779, 3.062), (-264.894, 5.936),
        )
        for case in ("first", "last", "duplicate", "old", "gap", "rotation"):
            with self.subTest(case=case):
                backend = self._released_output()
                backend.perform("verify_output")
                backend.settings.update(
                    fixture_drift_m=0.002, fixture_drift_rad=0.05
                )
                scene = backend.observation
                frames = []
                for index, (x_mm, y_mm) in enumerate(positions_mm):
                    fixture = pose(x_mm / 1000, y_mm / 1000, 0)
                    frames.append(dataclasses.replace(
                        scene,
                        frame_id=f"fit:{index}",
                        captured_at=scene.captured_at + 0.6 * (index + 1),
                        fixtures={**scene.fixtures, "source": fixture},
                    ))
                extra = self._unstable_source_views(frames[-1])
                if case == "first":
                    extra = extra[:6]
                for view in extra[-5:]:
                    view.fixtures["source"][0, 3] = -0.210
                if case == "duplicate":
                    extra[-1] = dataclasses.replace(
                        extra[-1], frame_id=frames[0].frame_id
                    )
                elif case in ("old", "gap"):
                    extra[-1] = dataclasses.replace(
                        extra[-1],
                        captured_at=extra[-2].captured_at
                        + (0 if case == "old" else 3),
                    )
                elif case == "rotation":
                    extra[-1].fixtures["source"][:2, :2] = [[0, -1], [1, 0]]
                backend.source.observe.reset_mock()
                backend.source.observe.side_effect = frames + extra
                if case in ("first", "last"):
                    refreshed = backend._refresh_source()
                    self.assertFalse(backend._source_refresh_pending)
                    backend.planner.update.assert_called_once_with(
                        refreshed, active=None, held_role=None, relative=None
                    )
                    self.assertIs(refreshed, extra[-1])
                    np.testing.assert_allclose(
                        backend._fixtures["source"],
                        refreshed.fixtures["source"],
                    )
                else:
                    with self.assertRaisesRegex(
                        RuntimeError, "10 registration"
                    ):
                        backend._refresh_source()
                    self.assertTrue(backend._source_refresh_pending)
                    backend.planner.update.assert_not_called()
                self.assertEqual(backend.complete, {"usb_0"})
                backend.planner.plan.assert_not_called()
                self.assertEqual(
                    backend.source.observe.call_count, 11 + len(extra)
                )
                retries = [
                    call.kwargs["retry"]
                    for call in backend._record.call_args_list
                    if call.args[0] == "source_registration_retry"
                ]
                self.assertEqual(
                    retries, [1] if case == "first" else list(range(1, 11))
                )

    def test_source_must_settle_before_registration(self) -> None:
        """Reject continuous motion even when the output already passed."""
        backend = self._released_output()
        backend.perform("verify_output")
        scene = backend.observation
        frames = []
        for index in range(online_backend.SCENE_OBSERVATION_ATTEMPTS + 60):
            fixtures = dict(scene.fixtures)
            fixtures["source"] = fixtures["source"].copy()
            fixtures["source"][0, 3] += 0.01 * index
            frames.append(
                dataclasses.replace(
                    scene,
                    fixtures=fixtures,
                    frame_id=f"moving:{index}",
                    captured_at=scene.captured_at + index + 1,
                )
            )
        backend.source.observe.side_effect = frames
        with self.assertRaisesRegex(RuntimeError, "did not settle"):
            backend.perform("observe")
        self.assertTrue(backend._source_refresh_pending)
        backend.planner.update.assert_not_called()
        self.assertEqual(backend.complete, {"usb_0"})

    def test_refresh_rejects_a_jump_inside_a_stable_cluster(self) -> None:
        """Recover the rotated source after the third head fit jumps."""
        backend = self._released_output()
        backend.perform("verify_output")
        scene = backend.observation
        frames = []
        for i, (x, y, yaw) in enumerate((
            (-262.048, -16.042, -0.83760),
            (-262.056, -15.915, -0.84243),
            (-259.939, -17.870, -0.83759),
            (-261.952, -16.050, -0.84371),
            (-259.800, -17.994, -0.84038),
            (-264.375, -13.213, -0.84145),
        )):
            fixture = pose(x / 1000, y / 1000, 0)
            fixture[:2, :2] = [
                [np.cos(yaw), -np.sin(yaw)],
                [np.sin(yaw), np.cos(yaw)],
            ]
            frames.append(dataclasses.replace(
                scene,
                fixtures={**scene.fixtures, "source": fixture},
                frame_id=f"head-fit:{i}",
                captured_at=scene.captured_at + i + 1,
            ))
        backend.settings["fixture_drift_m"] = 0.002
        backend.source.observe.side_effect = frames
        refreshed = backend._refresh_source()
        self.assertIs(refreshed, frames[3])
        self.assertFalse(backend._source_refresh_pending)
        backend.planner.update.assert_called_once_with(
            frames[3], active=None, held_role=None, relative=None
        )
        backend._record.assert_any_call(
            "source_registration_refreshed",
            frame_ids=["head-fit:0", "head-fit:1", "head-fit:3"],
            rejected_frame_ids=["head-fit:2"],
            T_world_source=frames[3].fixtures["source"].tolist(),
        )

    def test_source_refresh_confirms_late_consensus_with_fresh_frames(
        self,
    ) -> None:
        """Replay the two source fits after USB 0 and confirm the newer one."""
        positions_mm = (
            (-268.115, 11.340),
            (-272.589, 16.404),
            (-269.491, 12.134),
            (-272.082, 15.868),
            (-272.069, 15.920),
            (-269.248, 12.059),
            (-268.320, 11.644),
            (-269.548, 12.149),
            (-271.320, 14.774),
            (-268.071, 11.168),
            (-269.169, 12.043),
            (-269.100, 12.000),
            (-269.020, 11.990),
            (-269.050, 12.010),
        )
        for case in ("stable", "jump", "duplicate", "old", "gap", "rotation"):
            with self.subTest(case=case):
                backend = self._released_output()
                backend.perform("verify_output")
                backend.settings["fixture_drift_m"] = 0.002
                backend.settings["fixture_drift_rad"] = 0.05
                scene = backend.observation
                frames = []
                for index, (x_mm, y_mm) in enumerate(positions_mm):
                    fixture = pose(x_mm / 1000, y_mm / 1000, 0)
                    frames.append(dataclasses.replace(
                        scene,
                        frame_id=f"fit:{index}",
                        captured_at=scene.captured_at + 0.6 * (index + 1),
                        fixtures={**scene.fixtures, "source": fixture},
                    ))
                if case == "jump":
                    frames[-1] = dataclasses.replace(
                        frames[-1], fixtures=frames[1].fixtures
                    )
                elif case == "duplicate":
                    frames[-1] = dataclasses.replace(
                        frames[-1], frame_id=frames[0].frame_id
                    )
                elif case in ("old", "gap"):
                    frames[-1] = dataclasses.replace(
                        frames[-1],
                        captured_at=frames[-2].captured_at
                        + (0 if case == "old" else 3),
                    )
                elif case == "rotation":
                    frames[-1].fixtures["source"][:2, :2] = [[0, -1], [1, 0]]
                if case != "stable":
                    frames.extend(self._unstable_source_views(frames[-1]))
                backend.source.observe.side_effect = frames
                if case != "stable":
                    with self.assertRaisesRegex(RuntimeError, "did not settle"):
                        backend._refresh_source()
                    backend.planner.update.assert_not_called()
                    self.assertTrue(backend._source_refresh_pending)
                    continue
                self.assertIs(backend._refresh_source(), frames[-1])
                backend.planner.update.assert_called_once_with(
                    frames[-1], active=None, held_role=None, relative=None
                )
                np.testing.assert_allclose(
                    backend._fixtures["source"], frames[-1].fixtures["source"]
                )
                self.assertFalse(backend._source_refresh_pending)

    def test_source_refresh_resamples_after_two_consistent_views(self) -> None:
        """Replay the 11 noisy views after USB 0 and vary fresh feedback."""
        observations = (
            (-274.494, 5.451, -0.79977),
            (-268.570, -0.545, -0.79894),
            (-273.615, 4.380, -0.79812),
            (-269.933, 0.710, -0.79838),
            (-274.686, 5.514, -0.79326),
            (-275.609, 6.420, -0.79395),
            (-274.669, 5.647, -0.79908),
            (-274.478, 5.284, -0.79919),
            (-269.677, 0.657, -0.79496),
            (-273.159, 3.711, -0.80007),
            (-273.276, 3.896, -0.79446),
        )
        for case in ("stable", "oscillating", "duplicate", "gap", "jump"):
            with self.subTest(case=case):
                backend = self._released_output()
                backend.perform("verify_output")
                backend.settings.update(
                    fixture_drift_m=0.002, fixture_drift_rad=0.05
                )
                scene = backend.observation
                extra = observations[-2:] * 3
                if case == "oscillating":
                    extra = observations[:2] * 3
                frames = []
                for index, (x_mm, y_mm, yaw) in enumerate(observations + extra):
                    fixture = pose(x_mm / 1000, y_mm / 1000, 0)
                    fixture[:2, :2] = [
                        [np.cos(yaw), -np.sin(yaw)],
                        [np.sin(yaw), np.cos(yaw)],
                    ]
                    frames.append(dataclasses.replace(
                        scene,
                        frame_id=f"fit:{index}",
                        captured_at=scene.captured_at + 0.6 * (index + 1),
                        fixtures={**scene.fixtures, "source": fixture},
                    ))
                if case == "duplicate":
                    frames[11] = dataclasses.replace(
                        frames[11], frame_id=frames[0].frame_id
                    )
                elif case == "gap":
                    frames[11] = dataclasses.replace(
                        frames[11], captured_at=frames[10].captured_at + 3
                    )
                elif case == "jump":
                    frames[-1] = dataclasses.replace(
                        frames[-1], fixtures=frames[1].fixtures
                    )
                if case in ("duplicate", "gap"):
                    frames = frames[:12]
                if case != "stable":
                    frames.extend(self._unstable_source_views(frames[-1]))
                backend.source.observe.reset_mock()
                backend.source.observe.side_effect = frames
                if case == "stable":
                    self.assertIs(backend._refresh_source(), frames[-1])
                    self.assertFalse(backend._source_refresh_pending)
                    backend.planner.update.assert_called_once_with(
                        frames[-1], active=None, held_role=None, relative=None
                    )
                    self.assertEqual(
                        backend._record.call_args.kwargs["frame_ids"],
                        [item.frame_id for item in frames[9:]],
                    )
                else:
                    with self.assertRaisesRegex(RuntimeError, "did not settle"):
                        backend._refresh_source()
                    backend.planner.update.assert_not_called()
                    self.assertTrue(backend._source_refresh_pending)
                self.assertEqual(backend.source.observe.call_count, len(frames))

    def test_source_refresh_restarts_after_last_frame_gap(self) -> None:
        """Replay USB 4's interrupted window, then move the tray again."""
        views = (
            (-268.422, 5.269, 1.0),
            (-263.026, 0.404, 1.5344),
            (-264.550, 1.808, 1.3677),
            (-266.679, 3.931, 1.4677),
            (-268.826, 5.589, 1.6345),
            (-262.775, 0.172, 1.1008),
            (-267.050, 3.856, 1.2009),
            (-268.700, 5.579, 1.5011),
            (-267.503, 4.601, 1.2342),
            (-266.838, 3.653, 0.9007),
            (-262.686, -0.118, 2.1683),
        )
        for case in ("settled", "repeated_gaps", "moving", "duplicate"):
            with self.subTest(case=case):
                backend = self._released_output()
                backend.perform("verify_output")
                backend.settings.update(
                    fixture_drift_m=0.002, fixture_drift_rad=0.05
                )
                scene = backend.observation
                captured_at = scene.captured_at
                frames = []
                extra = ((-210.0, 17.0, 1.0),) * 3
                if case == "repeated_gaps":
                    extra = ((-210.0, 17.0, 2.2),) * 11
                elif case == "moving":
                    extra = tuple(
                        (-210.0 + 5 * index, 17.0, 1.0)
                        for index in range(10)
                    )
                for index, (x_mm, y_mm, gap) in enumerate(views + extra):
                    captured_at += gap
                    fixture = pose(x_mm / 1000, y_mm / 1000, 0)
                    frames.append(dataclasses.replace(
                        scene,
                        frame_id=f"fit:{index}",
                        captured_at=captured_at,
                        fixtures={**scene.fixtures, "source": fixture},
                    ))
                if case == "duplicate":
                    frames.insert(11, dataclasses.replace(
                        frames[11], frame_id=frames[0].frame_id
                    ))
                if case in ("repeated_gaps", "moving"):
                    frames.extend(self._unstable_source_views(frames[-1]))
                backend.source.observe.reset_mock()
                backend.source.observe.side_effect = frames
                if case in ("settled", "duplicate"):
                    self.assertIs(backend._refresh_source(), frames[-1])
                    self.assertEqual(
                        backend._record.call_args.kwargs["frame_ids"],
                        [item.frame_id for item in frames[-3:]],
                    )
                    self.assertFalse(backend._source_refresh_pending)
                else:
                    with self.assertRaisesRegex(RuntimeError, "did not settle"):
                        backend._refresh_source()
                    backend.planner.update.assert_not_called()
                    self.assertTrue(backend._source_refresh_pending)
                self.assertEqual(backend.source.observe.call_count, len(frames))

    def test_source_recovery_requires_a_tight_final_pose(self) -> None:
        """Allow wider scatter only in the earlier registration views."""
        for offset, tail, accepted in (
            (2.8, (2.8, 2.7, 2.9), True),
            (3.2, (3.2, 3.1, 3.3), False),
            (2.8, (2.8, 0.1, 2.9), False),
        ):
            with self.subTest(tail=tail):
                backend = self._released_output()
                backend.perform("verify_output")
                backend.settings.update(
                    fixture_drift_m=0.002, fixture_drift_rad=0.05
                )
                scene = backend.observation
                offsets = (-40, -30, -20, -10, 12, 0, 0, 8, *tail)
                frames = []
                for index, position in enumerate(offsets):
                    fixture = pose(0.1 + position / 1000, 0, 0)
                    frames.append(dataclasses.replace(
                        scene,
                        frame_id=f"fit:{index}",
                        captured_at=scene.captured_at + index + 1,
                        fixtures={**scene.fixtures, "source": fixture},
                    ))
                if not accepted:
                    frames.extend(self._unstable_source_views(frames[-1]))
                backend.source.observe.side_effect = frames
                if accepted:
                    self.assertIs(backend._refresh_source(), frames[-1])
                    self.assertEqual(
                        backend._record.call_args.kwargs["frame_ids"],
                        ["fit:5", "fit:6", "fit:8", "fit:9", "fit:10"],
                    )
                else:
                    with self.assertRaisesRegex(RuntimeError, "did not settle"):
                        backend._refresh_source()
                    backend.planner.update.assert_not_called()
                self.assertTrue(
                    backend._fixture_drift_exceeded("source", offset / 1000, 0)
                )

    def test_source_refresh_rejects_ties_repeats_and_old_majorities(
        self,
    ) -> None:
        """Never authorize motion on a stale, ambiguous or duplicate fit."""
        for offsets, ids in (
            ([0, 0, 8, 8, 0, 8, 0, 8, 0, 8, 0], range(11)),
            ([0] * 11, [0, 1] * 5 + [0]),
            ([0, 0, *range(8, 17)], range(11)),
        ):
            with self.subTest(offsets=offsets):
                backend = self._released_output()
                backend.perform("verify_output")
                backend.settings["fixture_drift_m"] = 0.002
                scene = backend.observation
                frames = []
                for i, offset in enumerate(offsets):
                    fixture = scene.fixtures["source"].copy()
                    fixture[0, 3] += offset / 1000
                    frames.append(dataclasses.replace(
                        scene, frame_id=f"fit:{ids[i]}",
                        fixtures={**scene.fixtures, "source": fixture},
                        captured_at=scene.captured_at + i + 1,
                    ))
                frames.extend(self._unstable_source_views(frames[-1]))
                backend.source.observe.reset_mock()
                backend.source.observe.side_effect = frames
                with self.assertRaisesRegex(RuntimeError, "did not settle"):
                    backend._refresh_source()
                self.assertEqual(backend.source.observe.call_count, 71)
                self.assertTrue(backend._source_refresh_pending)
                backend.planner.update.assert_not_called()

    def test_output_review_still_rejects_other_drift_or_unparked_arm(
        self,
    ) -> None:
        """Still reject fixed detector drift or an unparked arm on verify."""
        for name in ("detector", "arm"):
            backend = self._released_output()
            if name == "arm":
                backend._parked.return_value = False
            else:
                backend.source.observe.return_value.fixtures[name][0, 3] = 0.05
            with self.subTest(name=name), self.assertRaisesRegex(
                RuntimeError, "Registered fixture moved"
            ):
                backend.perform("verify_output")
            self.assertFalse(backend.complete)

    def test_output_review_reanchors_moved_output_when_usb_is_seated(
        self,
    ) -> None:
        """Verify USB insertion without failing on output tray movement."""
        for shift_m, yaw_deg, also_move_source in (
            (0.0029, 0.9, False),
            (0.065, 42.0, True),
        ):
            with self.subTest(
                shift_m=shift_m,
                yaw_deg=yaw_deg,
                also_move_source=also_move_source,
            ):
                backend = self._released_output()
                original = backend.source.observe.return_value
                moved_output = pose(shift_m, -0.012, 0.0)
                yaw = np.deg2rad(yaw_deg)
                moved_output[:2, :2] = [
                    [np.cos(yaw), -np.sin(yaw)],
                    [np.sin(yaw), np.cos(yaw)],
                ]
                original.fixtures["output"] = moved_output
                if not also_move_source:
                    original.fixtures["source"] = np.eye(4)
                moved_slot = moved_output @ original.slots["output"][(0, 0)]
                original.slots["output"] = {
                    slot: moved_output @ target
                    for slot, target in original.slots["output"].items()
                }
                original.objects["usb_0"] = dataclasses.replace(
                    original.objects["usb_0"],
                    location="output",
                    world_pose=moved_slot,
                )
                backend.perform("verify_output")
                self.assertEqual(backend.complete, {"usb_0"})
                np.testing.assert_allclose(
                    backend._fixtures["output"], moved_output
                )
                self.assertEqual(
                    getattr(backend, "_source_refresh_pending", False),
                    also_move_source,
                )

    def test_output_review_passes_while_output_tray_moves_with_usb(
        self,
    ) -> None:
        """Accept seated USB even if the output tray moves between frames."""
        backend = self._released_output()
        original = backend.source.observe.return_value
        original.fixtures["source"] = np.eye(4)
        frames = []
        for step in range(4):
            shift = 0.015 * (step + 1)
            yaw = np.deg2rad(12.0 * (step + 1))
            moved_output = pose(shift, -0.01 * step, 0.0)
            moved_output[:2, :2] = [
                [np.cos(yaw), -np.sin(yaw)],
                [np.sin(yaw), np.cos(yaw)],
            ]
            moved_slots = {
                slot: moved_output @ target
                for slot, target in original.slots["output"].items()
            }
            moved_usb = dataclasses.replace(
                original.objects["usb_0"],
                location="output",
                world_pose=moved_slots[(0, 0)],
            )
            frames.append(
                dataclasses.replace(
                    original,
                    frame_id=f"moving:{step}",
                    captured_at=10.0 + 1.0 * step,
                    fixtures={**original.fixtures, "output": moved_output},
                    slots={**original.slots, "output": moved_slots},
                    objects={**original.objects, "usb_0": moved_usb},
                )
            )
        backend.source.observe.side_effect = frames
        backend.perform("verify_output")
        self.assertEqual(backend.complete, {"usb_0"})

    def test_output_review_rejects_moved_output_when_usb_missing(self) -> None:
        """Keep rejecting output verification if the USB is not in output."""
        backend = self._released_output()
        original = backend.source.observe.return_value
        original.fixtures["output"][0, 3] = 0.05
        original.objects["usb_0"] = dataclasses.replace(
            original.objects["usb_0"], location="source"
        )
        with self.assertRaisesRegex(RuntimeError, "left its expected output"):
            backend.perform("verify_output")
        self.assertFalse(backend.complete)

    def test_tray_yaw_unwraps_continuously_across_ninety_degrees(self) -> None:
        """Avoid 180-deg slot flips when a tray crosses +-90 deg."""
        from sim2real import bundle_perception

        prev = bundle_perception._se3_xy_yaw_z(
            0.2, 0.05, 0.0, np.deg2rad(89.5)
        )
        wrapped = bundle_perception._se3_xy_yaw_z(
            0.2, 0.05, 0.0, np.deg2rad(-89.5)
        )
        result = {
            "T_world_fixture": wrapped.tolist(),
            "alignment_score": 2.0,
            "plate_extent": None,
        }
        captured: list[np.ndarray] = []

        def fake_tray_result(fixture, *_args, **_kwargs):
            captured.append(fixture.copy())
            return {"T_world_fixture": fixture.tolist()}

        with (
            mock.patch.object(
                bundle_perception, "_tray_templates", return_value={}
            ),
            mock.patch.object(
                bundle_perception, "_tray_result", side_effect=fake_tray_result
            ),
        ):
            aligned = bundle_perception._align_tray_yaw_to_reference(
                result,
                prev,
                cad={},
                features={},
                arm_mask=np.zeros((2, 2)),
                image=np.zeros((2, 2, 3), dtype=np.uint8),
                depth_m=np.zeros((2, 2)),
                intrinsics=np.eye(3),
                world_camera=np.eye(4),
            )

        self.assertEqual(len(captured), 1)
        aligned_pose = np.asarray(aligned["T_world_fixture"], dtype=float)
        aligned_yaw = np.rad2deg(
            np.arctan2(aligned_pose[1, 0], aligned_pose[0, 0])
        )
        self.assertAlmostEqual(aligned_yaw, 90.5, places=4)

    def test_close_induced_source_motion_updates_the_next_scene(self) -> None:
        """Record the moved tray once and update the collision scene."""
        backend = self.backend(after_close=True)

        observed = backend._observe()

        self.assertAlmostEqual(backend._fixtures["source"][1, 3], 0.015)
        self.assertFalse(backend._pickup_motion_pending)
        backend.source.observe.assert_called_once()
        backend.planner.update.assert_called_once_with(
            observed, active=None, held_role=None, relative=None
        )
        backend._record.assert_any_call(
            "pickup_fixture_motion_accepted",
            fixture="source",
            cause="gripper_close",
            frame_id=observed.frame_id,
            distance_m=0.015,
            angle_rad=0.0,
        )

    def test_source_motion_before_close_is_not_exempted(self) -> None:
        """Keep the ordinary observation drift gate outside closing."""
        backend = self.backend(after_close=False)

        with self.assertRaisesRegex(RuntimeError, "Registered fixture moved"):
            backend._observe()

        backend.planner.update.assert_not_called()

    def test_detector_motion_is_not_exempted_by_source_closure(self) -> None:
        """Retain independent checks on the fixed detector station."""
        backend = self.backend(after_close=True)
        observed = backend.source.observe.return_value
        observed.fixtures["detector"][0, 3] = 0.02

        with self.assertRaisesRegex(RuntimeError, "Registered fixture moved"):
            backend._observe()

        self.assertEqual(backend._pickup_motion_pending, {"source"})
        np.testing.assert_allclose(backend._fixtures["source"], np.eye(4))
        backend.planner.update.assert_not_called()

    def test_failed_grasp_identity_is_not_accepted_as_tray_motion(self) -> None:
        """Require the expected USB location before updating tray references."""
        backend = self.backend(after_close=True)
        backend.expected = {"usb_0": "source_arm"}

        with self.assertRaisesRegex(RuntimeError, "left its expected"):
            backend._observe()

        self.assertEqual(backend._pickup_motion_pending, {"source"})
        np.testing.assert_allclose(backend._fixtures["source"], np.eye(4))
        backend.planner.update.assert_not_called()

    def test_contact_motion_allowance_is_consumed_after_one_observation(
        self,
    ) -> None:
        """Do not turn the closing window into a permanent drift exemption."""
        backend = self.backend(after_close=True)
        backend._observe()
        observed = backend.source.observe.return_value
        fixtures = {
            name: value.copy() for name, value in observed.fixtures.items()
        }
        fixtures["source"][1, 3] += 0.015
        backend.source.observe.return_value = dataclasses.replace(
            observed, fixtures=fixtures, frame_id="next"
        )

        with self.assertRaisesRegex(RuntimeError, "Registered fixture moved"):
            backend._observe()

    def test_parked_small_source_shift_is_reanchored_after_two_frames(
        self,
    ) -> None:
        """Use settled relative-depth corrections instead of failing at 3 mm."""
        backend = self.backend(after_close=False)
        observation = Plant().observe({}, {})
        fixtures = {
            name: value.copy() for name, value in observation.fixtures.items()
        }
        fixtures["source"][1, 3] = 0.003
        frames = [
            dataclasses.replace(
                observation,
                fixtures=fixtures,
                frame_id=f"source-reanchor:{index}",
            )
            for index in range(2)
        ]
        backend.source.observe.side_effect = frames
        backend.source_pickup_pose = {"identity": "stale"}

        observed = backend._observe(fit_active=False)

        self.assertAlmostEqual(
            backend._fixtures["source"][1, 3], 0.003
        )
        self.assertIsNone(backend.source_pickup_pose)
        self.assertEqual(backend.source.observe.call_count, 2)
        backend.planner.update.assert_called_once_with(
            observed, active=None, held_role=None, relative=None
        )
        backend._record.assert_any_call(
            "source_registration_reanchored",
            frame_ids=["source-reanchor:0", "source-reanchor:1"],
            distance_from_previous_m=mock.ANY,
            angle_from_previous_rad=mock.ANY,
            stability_m=mock.ANY,
            stability_rad=mock.ANY,
            T_world_source=mock.ANY,
            rebound_T_world_source=mock.ANY,
        )

    def test_parked_output_and_source_relocations_reanchor_after_two_frames(
        self,
    ) -> None:
        """Accept settled large source/output tray moves while arms park."""
        for moved in (("output",), ("source", "output")):
            with self.subTest(moved=moved):
                backend = self.backend(after_close=False)
                observation = Plant().observe({}, {})
                fixtures = {
                    name: value.copy()
                    for name, value in observation.fixtures.items()
                }
                for name in moved:
                    yaw = np.deg2rad(18.0 if name == "source" else 2.7)
                    fixtures[name][:2, :2] = [
                        [np.cos(yaw), -np.sin(yaw)],
                        [np.sin(yaw), np.cos(yaw)],
                    ]
                    fixtures[name][0, 3] = 0.048
                    fixtures[name][1, 3] = -0.025
                frames = [
                    dataclasses.replace(
                        observation,
                        fixtures=fixtures,
                        frame_id=f"tray-reanchor:{index}",
                    )
                    for index in range(2)
                ]
                backend.source.observe.side_effect = frames
                backend.source_pickup_pose = {"identity": "stale"}

                observed = backend._observe(fit_active=False)

                self.assertEqual(backend.source.observe.call_count, 2)
                backend.planner.update.assert_called_once_with(
                    observed, active=None, held_role=None, relative=None
                )
                for name in moved:
                    np.testing.assert_allclose(
                        backend._fixtures[name], fixtures[name]
                    )
                    backend._record.assert_any_call(
                        f"{name}_registration_reanchored",
                        frame_ids=["tray-reanchor:0", "tray-reanchor:1"],
                        distance_from_previous_m=mock.ANY,
                        angle_from_previous_rad=mock.ANY,
                        stability_m=mock.ANY,
                        stability_rad=mock.ANY,
                        **{
                            f"T_world_{name}": mock.ANY,
                            f"rebound_T_world_{name}": mock.ANY,
                        },
                    )
                if "source" in moved:
                    self.assertIsNone(backend.source_pickup_pose)
                else:
                    self.assertIsNotNone(backend.source_pickup_pose)

    def test_tray_reanchor_waits_for_settled_frames_and_blocks_unsafe_cases(
        self,
    ) -> None:
        """Wait for settling and still reject detector drift or active arms."""
        backend = self.backend(after_close=False)
        observation = Plant().observe({}, {})
        frames = []
        for index, offset_x in enumerate((0.020, 0.035, 0.048, 0.0485)):
            fixtures = {
                name: value.copy()
                for name, value in observation.fixtures.items()
            }
            fixtures["output"][0, 3] = offset_x
            frames.append(
                dataclasses.replace(
                    observation,
                    fixtures=fixtures,
                    frame_id=f"moving:{index}",
                )
            )
        backend.source.observe.side_effect = frames

        observed = backend._observe(fit_active=False)

        self.assertIs(observed, frames[-1])
        self.assertAlmostEqual(backend._fixtures["output"][0, 3], 0.0485)

        for case in ("detector", "unparked", "holding"):
            with self.subTest(case=case):
                unsafe = self.backend(after_close=False)
                base = Plant().observe({}, {})
                fixtures = {
                    name: value.copy()
                    for name, value in base.fixtures.items()
                }
                fixtures["output"][0, 3] = 0.048
                if case == "detector":
                    fixtures["detector"][0, 3] = 0.03
                elif case == "unparked":
                    unsafe._parked.return_value = False
                elif case == "holding":
                    unsafe.relative = np.eye(4)
                unsafe.source.observe.side_effect = [
                    dataclasses.replace(
                        base, fixtures=fixtures, frame_id=f"{case}:{index}"
                    )
                    for index in range(
                        online_backend.SCENE_OBSERVATION_ATTEMPTS
                    )
                ]
                with self.assertRaisesRegex(
                    RuntimeError, "Registered fixture moved"
                ):
                    unsafe._observe(fit_active=False)
                unsafe.planner.update.assert_not_called()

    def test_pick_reobserves_active_pose_if_source_reanchored(self) -> None:
        """Invalidate reused source pickup pose when _observe reanchors."""
        backend = self.backend(after_close=False)
        observation = Plant().observe({}, {})
        selected = observation.objects["usb_0"]
        backend.selected = selected
        backend.source_pickup_pose = {
            "identity": selected.identity,
            "world_pose": selected.world_pose.copy(),
            "captured_at": observation.captured_at,
            "frame_id": "old",
        }
        backend._fresh_source_pickup = mock.Mock(
            return_value=(backend.source_pickup_pose, 0.5)
        )
        backend._fixed_detector_pick_tcp_target = mock.Mock(return_value=None)
        reanchored = dataclasses.replace(
            observation,
            objects={
                **observation.objects,
                selected.identity: dataclasses.replace(
                    selected, location="detector"
                ),
            },
        )
        calls: list[bool] = []

        def fake_observe(*, fit_active: bool = True) -> live_scene.Observation:
            calls.append(fit_active)
            if len(calls) == 1:
                backend.source_pickup_pose = None
                return observation
            return reanchored

        backend._observe = mock.Mock(side_effect=fake_observe)

        with self.assertRaisesRegex(
            RuntimeError, "Selected USB is no longer at the pickup"
        ):
            backend._pick("source_arm", "source")

        self.assertEqual(calls, [False, True])


class SourcePickupPoseTest(unittest.TestCase):
    """Keep the pre-handoff source fit when the final fit is occluded."""

    def test_source_permission_restarts_visual_gate_after_observation(
        self,
    ) -> None:
        """Do not spend the pre-insertion OFF window on scene registration."""
        config = plant_config(Plant())
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = config["online_backend"]
        backend.settings["handoff_timeout_s"] = 1.0
        backend.gate = online_backend.detector_vision.VisualHandoffGate(
            0.25,
            0.3,
            0.25,
            1.0,
        )
        backend.gate.arm("usb_0", (2, 1), "usb_0", 0.0)
        backend.selected = None
        backend.authorized = False
        backend.started = 0.0
        backend._parked = mock.Mock(return_value=True)
        observation = mock.Mock()
        observation.occupant.return_value = None
        backend._observe = mock.Mock(return_value=observation)
        backend._lamp_evidence = mock.Mock(
            side_effect=[
                (f"head:{index}", {"visible": True, "state": "off"})
                for index in range(4)
            ]
        )
        backend._record = mock.Mock()
        motion = mock.Mock()
        backend._motion = mock.Mock(return_value=motion)
        clock = mock.Mock()
        current = [10.0]

        def monotonic() -> float:
            value = current[0]
            current[0] += 0.1
            return value

        clock.monotonic.side_effect = monotonic

        with mock.patch.object(online_backend, "time", clock):
            result = backend.perform("wait_source_permission")

        self.assertEqual(result["stage"], "wait_source_permission")
        self.assertTrue(backend.gate.off_seen)
        self.assertIsNone(backend.gate.fault)
        self.assertEqual(backend.gate.started, 10.0)

    def test_wrist_verification_uses_the_physical_camera_position(self) -> None:
        """Read by device position, not by configuration role name."""
        config = plant_config(Plant())
        config["perception"]["camera_role_mapping"]["source_arm"] = (
            "source_wrist"
        )
        config["perception"]["cameras"]["source_wrist"] = {
            "position": "left_wrist",
            "serial": "source",
        }
        backend = object.__new__(online_backend.OnlineBackend)
        backend.config = config
        backend.settings = config["online_backend"]
        backend.settings["wrist_grasp_verification"] = {
            "enabled": True,
            "minimum_consecutive_matches": 1,
            "maximum_tcp_drift_m": 0.001,
            "maximum_tcp_drift_rad": 0.01,
        }
        backend.wrist = mock.Mock()
        backend.wrist.verify.return_value = {"frame_id": "left:1"}
        backend.relative = np.eye(4)
        backend.cameras = mock.Mock()
        frame = mock.Mock()
        backend.cameras.snapshot_by_position.return_value = {
            "left_wrist": frame
        }
        motion = mock.Mock()
        motion.world_tcp.return_value = np.eye(4)
        backend._motion = mock.Mock(return_value=motion)
        backend._save_wrist_evidence = mock.Mock()
        backend._record = mock.Mock()

        backend._verify_wrist_grasp("source_arm", "closed")

        backend.wrist.verify.assert_called_once()
        self.assertIs(
            backend.wrist.verify.call_args.args[0],
            frame,
        )

    def test_observe_cache_uses_the_fresh_active_fit_frame(self) -> None:
        """Timestamp the cached pose from the frame that measured it."""
        source_pose = pose(-0.2, 0.04, 0.02)
        fitted_pose = source_pose.copy()
        first = mock.Mock(
            objects={
                "usb_0": live_scene.Usb(
                    "usb_0",
                    (2, 1),
                    "source",
                    source_pose,
                    pose_measured=False,
                )
            },
            captured_at=100.0,
            frame_id="inventory-frame",
        )
        first.occupant.return_value = None
        second = mock.Mock(
            objects={
                "usb_0": live_scene.Usb("usb_0", (2, 1), "source", fitted_pose)
            },
            captured_at=101.0,
            frame_id="active-fit-frame",
        )
        config = plant_config(Plant())
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = config["online_backend"]
        backend.started = 0.0
        backend.selected = None
        backend.source_pickup_pose = None
        backend._observe = mock.Mock(side_effect=[first, second])
        backend._record = mock.Mock()
        motion = mock.Mock()
        backend._motion = mock.Mock(return_value=motion)

        backend.perform("observe")

        self.assertEqual(backend.source_pickup_pose["captured_at"], 101.0)
        self.assertEqual(
            backend.source_pickup_pose["frame_id"], "active-fit-frame"
        )

    def test_pick_source_reuses_fresh_pre_handoff_pose(self) -> None:
        """Use the stable source pose while still checking occupancy."""
        selected_pose = pose(-0.2, 0.04, 0.02)
        selected = live_scene.Usb("usb_0", (2, 1), "source", selected_pose)
        current = live_scene.Usb(
            "usb_0",
            (2, 1),
            "source",
            pose(-0.2, 0.04, 0.017),
            pose_measured=False,
        )
        lifted_pose = selected_pose.copy()
        lifted_pose[2, 3] += 0.04
        lifted = live_scene.Usb("usb_0", (2, 1), "source_arm", lifted_pose)
        config = plant_config(Plant())
        backend = object.__new__(online_backend.OnlineBackend)
        backend.config = config
        backend.settings = config["online_backend"]
        backend.selected = selected
        backend.source_pickup_pose = {
            "identity": "usb_0",
            "world_pose": selected_pose.copy(),
            "captured_at": time.time(),
            "frame_id": "source-frame",
        }
        backend.verified_seating = None
        backend.relative = None
        backend.expected = {}
        backend.planner = None
        backend._observe = mock.Mock(
            side_effect=[
                mock.Mock(
                    objects={"usb_0": current},
                    frame_id="current-frame",
                    slots={"source": {(2, 1): selected_pose.copy()}},
                ),
                mock.Mock(
                    objects={"usb_0": lifted},
                    frame_id="lifted-frame",
                ),
            ]
        )
        backend._record = mock.Mock()
        backend._above = mock.Mock(
            side_effect=lambda role, target, location: target
            + np.diag([0.0, 0.0, 0.1, 0.0])
        )
        backend._transit = mock.Mock()
        backend._move = mock.Mock()
        backend._move.side_effect = lambda role, target, **kwargs: target
        backend._probe_grasp_contact = mock.Mock(
            side_effect=lambda role, target: target
        )
        backend._gripper = mock.Mock()
        motion = mock.Mock()
        motion.world_tcp.return_value = lifted_pose
        backend._motion = mock.Mock(return_value=motion)

        backend._pick("source_arm", "source")

        backend._observe.assert_any_call(fit_active=False)
        np.testing.assert_allclose(
            backend._move.call_args_list[1].args[1],
            selected_pose,
        )
        backend._record.assert_any_call(
            "source_pickup_pose_reused",
            id="usb_0",
            frame_id="source-frame",
            age_s=mock.ANY,
        )

    def test_full_lift_uses_wrist_camera_when_head_is_occluded(self) -> None:
        """Confirm the raised grasp without a self-occluded scene capture."""
        config = plant_config(Plant())
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = config["online_backend"]
        backend.wrist = mock.Mock()
        backend.relative = np.eye(4)
        backend._require_selected = mock.Mock()
        backend._verify_wrist_grasp = mock.Mock()
        backend._observe = mock.Mock()
        backend._record = mock.Mock()
        target = pose(0.0, 0.0, 0.02)
        current = target.copy()
        current[2, 3] += 0.12
        motion = mock.Mock()
        motion.world_tcp.return_value = current
        backend._motion = mock.Mock(return_value=motion)

        backend._verify_grasp_lift(
            "source_arm",
            target=target,
            pickup_pose=pose(0.0, 0.0, 0.02),
        )

        backend._verify_wrist_grasp.assert_called_once_with(
            "source_arm", "full_lift"
        )
        backend._observe.assert_not_called()
        backend._record.assert_called_once_with(
            "grasp_lift_verified",
            role="source_arm",
            method="wrist_rgbd",
            commanded_lift_m=mock.ANY,
        )

    def test_full_lift_can_use_measured_gripper_after_visual_rejection(
        self,
    ) -> None:
        """Use the accepted grasp endpoint only after earlier visual stages."""
        config = plant_config(Plant())
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = config["online_backend"]
        backend.wrist = mock.Mock()
        backend.relative = np.eye(4)
        backend.arms = {
            role: mock.Mock() for role in live_motion.ROLES
        }
        backend.arms["source_arm"].state.return_value = realman.ArmState(
            (0.0, 0.0, 0.12, 0.0, 0.0, 0.0),
            (0.0,) * 7,
            19,
            time.time(),
        )
        backend._require_selected = mock.Mock()
        backend._verify_wrist_grasp = mock.Mock(
            side_effect=RuntimeError("insufficient CAD coverage")
        )
        backend._observe = mock.Mock()
        backend._record = mock.Mock()
        target = pose(0.0, 0.0, 0.02)
        current = target.copy()
        current[2, 3] += 0.12
        motion = mock.Mock()
        motion.world_tcp.return_value = current
        backend._motion = mock.Mock(return_value=motion)

        backend._verify_grasp_lift(
            "source_arm",
            target=target,
            pickup_pose=pose(0.0, 0.0, 0.02),
        )

        backend._verify_wrist_grasp.assert_called_once_with(
            "source_arm", "full_lift"
        )
        backend._observe.assert_not_called()
        backend._record.assert_any_call(
            "grasp_lift_gripper_fallback",
            role="source_arm",
            gripper=19,
            grasp_feedback_range=[15, 25],
            visual_error="insufficient CAD coverage",
        )
        backend._record.assert_any_call(
            "grasp_lift_verified",
            role="source_arm",
            method="gripper_feedback_after_wrist_insufficient",
            commanded_lift_m=mock.ANY,
        )

    def test_held_placement_reuses_static_scene_registration(self) -> None:
        """Plan from the pre-grasp scene while the arm blocks the head."""
        config = plant_config(Plant())
        backend = object.__new__(online_backend.OnlineBackend)
        backend.config = config
        backend.settings = config["online_backend"]
        selected = live_scene.Usb(
            "usb_0", (0, 0), "source_arm", pose(-0.2, 0.0, 0.02)
        )
        backend.selected = selected
        backend.relative = np.eye(4)
        backend.wrist = mock.Mock()
        observation = mock.Mock(
            frame_id="pre-grasp",
            captured_at=time.time(),
            fixtures={"detector": np.eye(4)},
        )
        observation.occupant.return_value = None
        backend.observation = observation
        backend.planner = mock.Mock()
        backend.expected = {"usb_0": "detector"}
        backend._observe = mock.Mock()
        backend._record = mock.Mock()
        backend.motion = mock.Mock()
        target = pose(0.0, -0.1, 0.02)
        backend._target = mock.Mock(return_value=target)
        backend._above = mock.Mock(return_value=pose(0.0, -0.1, 0.12))
        backend._transit = mock.Mock()
        backend._move = mock.Mock()
        backend._gripper = mock.Mock()
        backend._park = mock.Mock()
        backend._stable = mock.Mock()
        backend.motion.world_tcp.return_value = target

        backend._place("source_arm", "detector")

        backend._observe.assert_not_called()
        backend.planner.update.assert_called_once()
        update = backend.planner.update.call_args
        self.assertIs(update.args[0], observation)
        self.assertEqual(update.kwargs["active"], "usb_0")
        self.assertEqual(update.kwargs["held_role"], "source_arm")
        np.testing.assert_allclose(update.kwargs["relative"], np.eye(4))
        backend.planner.released.assert_called_once()
        backend.motion.begin_grasp_motion.assert_called_once_with("source_arm")
        backend.motion.end_grasp_motion.assert_called_once_with("source_arm")
        backend._record.assert_any_call(
            "held_placement_registration_reused",
            role="source_arm",
            frame_id="pre-grasp",
            age_s=mock.ANY,
        )

    def test_large_placement_yaw_is_prealigned_at_pickup(self) -> None:
        """Rotate a carried tool locally before the long transport route."""
        backend = object.__new__(online_backend.OnlineBackend)
        backend.planner = mock.Mock()
        backend._record = mock.Mock()
        backend._move = mock.Mock()
        current = pose(0.1, 0.2, 0.18)
        target = current.copy()
        target[:3, :3] = np.diag([-1.0, -1.0, 1.0])
        motion = mock.Mock()
        motion.world_tcp.return_value = current
        backend._motion = mock.Mock(return_value=motion)

        backend._prealign_placement("source_arm", target)

        aligned = backend._move.call_args.args[1]
        np.testing.assert_allclose(aligned[:3, 3], current[:3, 3])
        np.testing.assert_allclose(aligned[:3, :3], target[:3, :3])
        self.assertTrue(backend._move.call_args.kwargs["insertion"])
        self.assertTrue(backend._move.call_args.kwargs["smooth_direct"])
        backend._record.assert_called_once_with(
            "placement_prealign",
            role="source_arm",
            measured_rotation_rad=mock.ANY,
            T_world_tcp=mock.ANY,
        )

    def test_placement_prealign_preserves_tool_z_and_falls_back_on_ik_error(
        self,
    ) -> None:
        """Rotate only tool yaw so J6-limited lifts stay reachable."""
        backend = object.__new__(online_backend.OnlineBackend)
        backend.planner = mock.Mock()
        backend._record = mock.Mock()
        backend._move = mock.Mock()
        current = np.array(
            [
                [0.67324763, -0.73941255, -0.00259030, -0.2538],
                [-0.73941641, -0.67324762, -0.00100608, 0.1060],
                [-0.00100000, 0.00259265, -0.99999614, 0.1614],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        target = np.array(
            [
                [0.99999192, -0.00400167, 0.00038333, 0.0085],
                [-0.00399815, -0.99995339, -0.00878786, -0.04855],
                [0.00041848, 0.00878625, -0.99996131, 0.0535],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        motion = mock.Mock()
        motion.world_tcp.return_value = current
        backend._motion = mock.Mock(return_value=motion)

        backend._prealign_placement("source_arm", target)

        aligned = backend._move.call_args.args[1]
        np.testing.assert_allclose(aligned[:3, 3], current[:3, 3])
        np.testing.assert_allclose(aligned[:3, 2], current[:3, 2], atol=1e-9)
        self.assertLess(
            live_scene.errors(aligned, target)[1], np.deg2rad(1.0)
        )

        backend._move.side_effect = ValueError("registered target is unreachable")
        backend._prealign_placement("source_arm", target)
        backend._record.assert_any_call(
            "placement_prealign_skipped",
            role="source_arm",
            error="registered target is unreachable",
        )

    def _detector_placement_backend(self) -> online_backend.OnlineBackend:
        """Prepare a held USB with a checked approach to the detector."""
        config = plant_config(Plant())
        settings = config["online_backend"]
        settings["insertion"]["mode"] = "bundle_force_position"
        settings["slide"] = dataclasses.asdict(bundle_slide.Settings())
        backend = object.__new__(online_backend.OnlineBackend)
        backend.config = config
        backend.settings = settings
        selected = live_scene.Usb(
            "usb_0", (0, 0), "source_arm", pose(-0.2, 0.0, 0.02)
        )
        backend.selected = selected
        backend.relative = np.eye(4)
        backend.wrist = mock.Mock()
        backend.observation = mock.Mock(
            frame_id="pre-grasp",
            captured_at=time.time(),
            fixtures={"detector": np.eye(4)},
        )
        backend.observation.occupant.return_value = None
        backend.planner = None
        backend.expected = {"usb_0": "detector"}
        backend._record = mock.Mock()
        target = pose(0.0, 0.0, 0.1)
        backend._target = mock.Mock(return_value=target)
        backend._above = mock.Mock(return_value=pose(0.0, 0.0, 0.15))
        backend._prealign_placement = mock.Mock()
        backend._transit = mock.Mock()
        backend._move = mock.Mock()
        backend._gripper = mock.Mock()
        backend._park = mock.Mock()
        backend._stable = mock.Mock()
        motion = mock.Mock()
        motion.world_tcp.return_value = target
        motion.bundle_insert.return_value = {"outcome": "reached"}
        backend._motion = mock.Mock(return_value=motion)
        return backend

    def test_bundle_insert_starts_at_the_checked_clear_pose(self) -> None:
        """Move to the exact clearance pose before firmware force control."""
        backend = self._detector_placement_backend()
        motion = backend._motion()
        backend._place("source_arm", "detector")

        clear = backend._move.call_args_list[1].args[1]
        expected_z = 0.1 + 0.0105 + 0.006
        self.assertAlmostEqual(clear[2, 3], expected_z)
        self.assertTrue(
            backend._move.call_args_list[1].kwargs["insertion"]
        )
        self.assertTrue(
            backend._move.call_args_list[1].kwargs["smooth_direct"]
        )
        self.assertTrue(
            backend._move.call_args_list[2].kwargs["insertion"]
        )
        self.assertTrue(
            backend._move.call_args_list[2].kwargs["smooth_direct"]
        )
        motion.bundle_insert.assert_called_once()
        self.assertAlmostEqual(
            motion.bundle_insert.call_args.args[3], 0.0105
        )

    def test_detector_insertion_passes_no_timeout(self) -> None:
        """Detector insertion keeps unlimited search with no timeout_s."""
        backend = self._detector_placement_backend()
        motion = backend._motion()
        backend._place("source_arm", "detector")
        motion.bundle_insert.assert_called_once()
        self.assertNotIn("timeout_s", motion.bundle_insert.call_args.kwargs)

    def test_unconfirmed_stop_records_depth_and_keeps_grasp(self) -> None:
        """Record an unconfirmed stop, retreat to clear, and retry insertion."""
        backend = self._detector_placement_backend()
        motion = backend._motion()
        samples = [{"inserted_depth_m": 0.006}]
        motion.bundle_insert.side_effect = [
            live_motion.InsertionDepthError(
                "unstable depth", {"samples": samples}
            ),
            {"outcome": "reached", "target_depth_m": 0.0105},
        ]
        backend._place("source_arm", "detector")

        self.assertEqual(motion.bundle_insert.call_count, 2)
        backend._record.assert_any_call(
            "bundle_insertion_depth_unconfirmed",
            id="usb_0",
            slot=(0, 0),
            role="source_arm",
            fixture="detector",
            reason="unstable depth",
            stall_retries=0,
            samples=samples,
        )

    def test_non_insertion_safety_error_aborts_without_releasing(self) -> None:
        """Abort immediately without retrying or releasing on lost grip."""
        backend = self._detector_placement_backend()
        motion = backend._motion()
        motion.bundle_insert.side_effect = RuntimeError(
            "Held jaw width changed during insertion"
        )
        with self.assertRaisesRegex(RuntimeError, "Held jaw width changed"):
            backend._place("source_arm", "detector")
        motion.bundle_insert.assert_called_once()
        backend._gripper.assert_not_called()
        backend._park.assert_not_called()
        self.assertIsNone(backend._last_insertion_evidence)
        self.assertIsNone(backend._last_release_evidence)

    def test_force_stop_retreats_to_clear_and_retries(self) -> None:
        """Retreat to clear and continue searching after a force stop."""
        for role, location in (
            ("source_arm", "detector"), ("destination_arm", "output")
        ):
            with self.subTest(role=role):
                backend = self._detector_placement_backend()
                backend.observation.fixtures[location] = np.eye(4)
                backend.observation.objects = {}
                backend._refine_fixture_with_wrist = mock.Mock(
                    return_value=False
                )
                motion = backend._motion()
                error = live_motion.InsertionForceLimit(
                    "limit exceeded", {"vertical_force_delta_N": 25.579}
                )
                motion.bundle_insert.side_effect = [
                    error,
                    {"outcome": "reached", "target_depth_m": 0.0105},
                ]
                backend._place(role, location)
                self.assertEqual(motion.bundle_insert.call_count, 2)
                motion.end_grasp_motion.assert_called_once_with(role)
                self.assertGreaterEqual(backend._move.call_count, 3)
                backend._record.assert_any_call(
                    "bundle_insertion_force_stopped",
                    id="usb_0",
                    slot=(0, 0),
                    role=role,
                    fixture=location,
                    reason=str(error),
                    stall_retries=0,
                    **error.evidence,
                )

    def test_small_refined_target_is_clamped_to_the_tcp_envelope(self) -> None:
        """Keep a sub-millimetre refined hole correction physically reachable."""
        backend = object.__new__(online_backend.OnlineBackend)
        backend.planner = mock.Mock()
        backend.settings = {
            "arms": {
                "source_arm": {
                    "tcp_bounds_world_m": [
                        [-0.32, -0.12, 0.01],
                        [0.020215, 0.04, 0.26],
                    ]
                }
            },
            "insertion": {"maximum_envelope_clamp_m": 0.05},
        }
        backend._record = mock.Mock()
        target = pose(0.020588, -0.059318, 0.180622)

        fitted = backend._fit_placement_tcp_to_envelope(
            "source_arm", target
        )

        self.assertAlmostEqual(
            fitted[0, 3],
            0.020215 - registered_motion.IK_POSITION_TOLERANCE_M - 1e-6,
        )
        self.assertAlmostEqual(fitted[1, 3], target[1, 3])
        self.assertAlmostEqual(fitted[2, 3], target[2, 3])
        np.testing.assert_allclose(fitted[:3, :3], target[:3, :3])
        backend._record.assert_called_once_with(
            "placement_target_envelope_clamped",
            role="source_arm",
            original_T_world_tcp=target.tolist(),
            applied_T_world_tcp=fitted.tolist(),
            correction_m=mock.ANY,
            maximum_correction_m=0.05,
            safety_margin_m=mock.ANY,
        )

    def test_detector_placement_uses_measured_release_tcp(self) -> None:
        """Use the logged zhixin release pose instead of a fresh hole fit."""
        backend = object.__new__(online_backend.OnlineBackend)
        backend.planner = None
        release = np.array(
            [
                [0.999991920, -0.004001673, 0.000383329, 0.011287904],
                [-0.003998151, -0.999953393, -0.008787857, -0.051230522],
                [0.000418477, 0.008786253, -0.999961313, 0.059894256],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        relative = np.eye(4)
        relative[0, 3] = -0.001
        backend.relative = relative
        backend.settings = {
            "insertion": {
                "detector_tcp_target": {
                    "enabled": True,
                    "role": "source_arm",
                    "source": "20261109_163317:919",
                    "T_world_controller_tcp": release.tolist(),
                }
            }
        }
        backend._record = mock.Mock()

        target_usb, target_tcp = backend._select_placement_target(
            "source_arm", pose(0.0, 0.0, 0.0), location="detector"
        )

        np.testing.assert_allclose(target_tcp, release)
        np.testing.assert_allclose(target_usb, release @ relative)
        backend._record.assert_called_once_with(
            "placement_fixed_release_tcp_selected",
            role="source_arm",
            location="detector",
            T_world_controller_tcp=release.tolist(),
            source="20261109_163317:919",
        )

    def test_fixed_release_tcp_starts_blind_descent_at_ten_centimetres(
        self,
    ) -> None:
        """Refine once above the taught pose and descend to force handoff."""
        config = plant_config(Plant())
        settings = config["online_backend"]
        release = np.array(
            [
                [0.999991920, -0.004001673, 0.000383329, 0.011287904],
                [-0.003998151, -0.999953393, -0.008787857, -0.051230522],
                [0.000418477, 0.008786253, -0.999961313, 0.059894256],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        settings["insertion"].update(
            mode="bundle_force_position",
            detector_target_depth_m=0.0105,
            clearance_m=0.006,
            detector_tcp_target={
                "enabled": True,
                "role": "source_arm",
                "source": "20261109_163317:919",
                "T_world_controller_tcp": release.tolist(),
            },
        )
        backend = object.__new__(online_backend.OnlineBackend)
        backend.config = config
        backend.settings = settings
        backend.selected = live_scene.Usb(
            "usb_0", (0, 0), "source_arm", pose(-0.2, 0.0, 0.02)
        )
        backend.relative = np.eye(4)
        backend.wrist = mock.Mock()
        backend.observation = mock.Mock(
            frame_id="pre-grasp",
            captured_at=time.time(),
            fixtures={"detector": np.eye(4)},
        )
        backend.observation.occupant.return_value = None
        backend.planner = None
        backend.expected = {"usb_0": "detector"}
        backend._record = mock.Mock()
        backend._target = mock.Mock(return_value=pose(0.0, 0.0, 0.02))
        backend.source = mock.Mock()
        settings["wrist_fixture_refinement"]["enabled"] = True
        backend._refine_fixture_with_wrist = mock.Mock(return_value=True)
        backend._refine_held_xy_with_wrist = mock.Mock(return_value=True)
        backend._above = mock.Mock()
        backend._prealign_placement = mock.Mock()
        backend._transit = mock.Mock()
        backend._move = mock.Mock()
        backend._gripper = mock.Mock()
        backend._park = mock.Mock()
        backend._stable = mock.Mock()
        motion = mock.Mock()
        motion.world_tcp.return_value = release
        motion.bundle_insert.return_value = {"outcome": "reached"}
        backend._motion = mock.Mock(return_value=motion)

        backend._place("source_arm", "detector")

        backend._above.assert_not_called()
        first_approach = backend._move.call_args_list[0].args[1]
        self.assertAlmostEqual(
            first_approach[2, 3], release[2, 3] + 0.10, places=6
        )
        np.testing.assert_allclose(
            first_approach[:3, 3],
            [0.011287904, -0.051230522, 0.159894256],
        )
        backend._refine_fixture_with_wrist.assert_called_once()
        backend._refine_held_xy_with_wrist.assert_called_once()
        heights = [
            call.args[1][2, 3] - release[2, 3]
            for call in backend._move.call_args_list
        ]
        np.testing.assert_allclose(heights, [0.100, 0.0165, 0.100])
        motion.bundle_insert.assert_called_once()

    def test_placement_refreshes_target_every_three_centimetres(self) -> None:
        """Use the wrist camera at 10, 7 and 4 cm before final insertion."""
        config = plant_config(Plant())
        settings = config["online_backend"]
        settings["insertion"].update(
            mode="bundle_force_position",
            detector_target_depth_m=0.0105,
            clearance_m=0.006,
        )
        settings["wrist_fixture_refinement"]["enabled"] = True
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = settings
        backend.source = mock.Mock()
        backend.observation = mock.Mock(fixtures={"detector": np.eye(4)})
        backend._record = mock.Mock()
        initial_usb = pose(0.0, 0.0, 0.0405)
        refined_usb = [
            pose(0.001, 0.0, 0.0405),
            pose(0.002, 0.0, 0.0405),
            pose(0.003, 0.0, 0.0405),
        ]
        backend._target = mock.Mock(side_effect=refined_usb)
        backend._select_placement_target = mock.Mock(
            side_effect=lambda role, usb, location: (usb, usb)
        )
        backend._refine_fixture_with_wrist = mock.Mock(return_value=True)
        backend._refine_held_xy_with_wrist = mock.Mock(return_value=True)
        backend._move = mock.Mock()

        target_usb, target, axis, clear = (
            backend._closed_loop_placement_descent(
                "source_arm", "detector", initial_usb, initial_usb.copy()
            )
        )

        np.testing.assert_allclose(axis, [0.0, 0.0, 1.0])
        np.testing.assert_allclose(target_usb, refined_usb[-1])
        np.testing.assert_allclose(target, refined_usb[-1])
        self.assertAlmostEqual(clear[2, 3], 0.0405 + 0.0165)
        self.assertEqual(
            backend._refine_fixture_with_wrist.call_count, 3
        )
        self.assertEqual(
            backend._refine_held_xy_with_wrist.call_count, 3
        )
        self.assertEqual(len(backend._move.call_args_list), 4)
        distances = [
            call.args[1][2, 3] - refined_usb[-1][2, 3]
            for call in backend._move.call_args_list
        ]
        np.testing.assert_allclose(
            distances,
            [0.100, 0.070, 0.040, 0.0165],
            atol=3e-3,
        )
        backend._record.assert_any_call(
            "placement_wrist_checkpoint",
            role="source_arm",
            location="detector",
            checkpoint=1,
            measured_distance_m=0.10,
            next_distance_m=0.07,
            fixture_refined=True,
            grasp_refined=True,
            reused_previous=False,
            target_shift_m=mock.ANY,
            target_usb_center_world_m=mock.ANY,
            T_world_tcp=mock.ANY,
        )

    def test_placement_descent_reuses_ten_centimetre_refinement(self) -> None:
        """Start staged descent directly at 7 cm after the approach fit."""
        config = plant_config(Plant())
        settings = config["online_backend"]
        settings["insertion"].update(
            mode="bundle_force_position",
            detector_target_depth_m=0.0105,
            clearance_m=0.006,
        )
        settings["wrist_fixture_refinement"]["enabled"] = True
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = settings
        backend.source = mock.Mock()
        backend.observation = mock.Mock(fixtures={"detector": np.eye(4)})
        backend._record = mock.Mock()
        initial_usb = pose(0.0, 0.0, 0.0405)
        refined_usb = [
            pose(0.001, 0.0, 0.0405),
            pose(0.002, 0.0, 0.0405),
            pose(0.003, 0.0, 0.0405),
        ]
        backend._target = mock.Mock(side_effect=refined_usb)
        backend._select_placement_target = mock.Mock(
            side_effect=lambda role, usb, location: (usb, usb)
        )
        backend._refine_fixture_with_wrist = mock.Mock(return_value=True)
        backend._refine_held_xy_with_wrist = mock.Mock(return_value=True)
        backend._move = mock.Mock()

        backend._closed_loop_placement_descent(
            "source_arm",
            "detector",
            initial_usb,
            initial_usb.copy(),
            start_refined=True,
        )

        self.assertEqual(
            backend._refine_fixture_with_wrist.call_count, 2
        )
        self.assertEqual(
            backend._refine_held_xy_with_wrist.call_count, 2
        )
        self.assertEqual(len(backend._move.call_args_list), 3)
        distances = [
            call.args[1][2, 3] - refined_usb[-1][2, 3]
            for call in backend._move.call_args_list
        ]
        np.testing.assert_allclose(
            distances,
            [0.070, 0.040, 0.0165],
            atol=3e-3,
        )
        backend._record.assert_any_call(
            "placement_wrist_checkpoint",
            role="source_arm",
            location="detector",
            checkpoint=1,
            measured_distance_m=0.10,
            next_distance_m=0.07,
            fixture_refined=True,
            grasp_refined=True,
            reused_previous=True,
            target_shift_m=mock.ANY,
            target_usb_center_world_m=mock.ANY,
            T_world_tcp=mock.ANY,
        )

    def test_placement_selects_180_usb_symmetry_to_avoid_detector_spin(
        self,
    ) -> None:
        """Choose 180-deg USB symmetry when detector yaw opposes source."""
        config = plant_config(Plant())
        settings = config["online_backend"]
        backend = object.__new__(online_backend.OnlineBackend)
        backend.config = config
        backend.settings = settings
        selected = live_scene.Usb(
            "usb_0", (0, 0), "source_arm", pose(-0.22, 0.0, 0.02)
        )
        backend.selected = selected
        # USB CAD frame: +X width, +Y upward vertical axis, +Z thickness.
        source_usb = np.array(
            [
                [1.0, 0.0, 0.0, -0.225],
                [0.0, 0.0, -1.0, 0.0],
                [0.0, 1.0, 0.0, 0.021],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        # Detector fixture rotated 180 deg around world Z.
        detector_usb = np.array(
            [
                [-1.0, 0.0, 0.0, 0.015],
                [0.0, 0.0, 1.0, -0.05],
                [0.0, 1.0, 0.0, 0.040],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        grasp_tcp = np.array(
            [
                [1.0, 0.0, 0.0, -0.225],
                [0.0, -1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 0.032],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        lifted_tcp = grasp_tcp.copy()
        lifted_tcp[2, 3] = 0.16
        relative = np.linalg.inv(grasp_tcp) @ source_usb
        backend.relative = relative
        backend.wrist = mock.Mock()
        backend.observation = mock.Mock(
            frame_id="pre-grasp",
            captured_at=time.time(),
            fixtures={"detector": np.diag([-1.0, -1.0, 1.0, 1.0])},
        )
        backend.observation.occupant.return_value = None
        backend.planner = mock.Mock()
        backend.expected = {"usb_0": "source_arm"}
        backend._record = mock.Mock()
        backend._target = mock.Mock(return_value=detector_usb)
        backend._above = mock.Mock(
            side_effect=lambda role, target, location=None: target + np.array(
                [
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.12],
                    [0.0, 0.0, 0.0, 0.0],
                ]
            )
        )
        backend._refine_fixture_with_wrist = mock.Mock(return_value=False)
        backend._transit = mock.Mock()
        backend._move = mock.Mock()
        backend._gripper = mock.Mock()
        backend._park = mock.Mock()
        backend._stable = mock.Mock()
        motion = mock.Mock()
        motion.world_tcp.return_value = lifted_tcp
        backend._motion = mock.Mock(return_value=motion)

        backend._place("source_arm", "detector")

        # Rotation stays at 0 deg; no placement_prealign is triggered.
        recorded_events = [
            call.args[0] for call in backend._record.call_args_list
        ]
        self.assertNotIn("placement_prealign", recorded_events)
        backend._record.assert_any_call(
            "placement_symmetry_selected",
            role="source_arm",
            location="detector",
            symmetry_deg=180,
            rotation_rad=mock.ANY,
            alternative_rotation_rad=mock.ANY,
        )
        placed_tcp = backend._move.call_args_list[1].args[1]
        _, tcp_rot = live_scene.errors(lifted_tcp, placed_tcp)
        self.assertLess(tcp_rot, 1e-6)
        # Held USB centre lands on the exact detector slot centre.
        placed_usb = placed_tcp @ relative
        np.testing.assert_allclose(
            placed_usb[:3, 3], detector_usb[:3, 3], atol=1e-9
        )
        _, sym_err = live_scene.symmetric_usb_errors(placed_usb, detector_usb)
        self.assertLess(sym_err, 1e-6)
        released_usb = backend.planner.released.call_args.args[1]
        np.testing.assert_allclose(released_usb, placed_usb, atol=1e-9)

    def test_symmetric_usb_errors_accepts_only_vertical_180_flip(
        self,
    ) -> None:
        """Accept 0/180 deg around USB +Y and reject 90-deg or inverted."""
        usb = np.array(
            [
                [1.0, 0.0, 0.0, 0.015],
                [0.0, 0.0, -1.0, -0.05],
                [0.0, 1.0, 0.0, 0.04],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        flipped_y = usb @ live_scene.USB_SYMMETRY_FLIP
        dist, ang = live_scene.symmetric_usb_errors(usb, flipped_y)
        self.assertAlmostEqual(dist, 0.0, places=9)
        self.assertAlmostEqual(ang, 0.0, places=9)

        # 90 deg around USB +Y must remain ~pi/2.
        rot90_y = np.array(
            [
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        _, ang90 = live_scene.symmetric_usb_errors(usb, usb @ rot90_y)
        self.assertAlmostEqual(ang90, np.pi / 2, places=6)

        # Upside down (180 deg around USB +X) must remain ~pi.
        upside_down = usb @ np.diag([1.0, -1.0, -1.0, 1.0])
        _, ang_inv = live_scene.symmetric_usb_errors(usb, upside_down)
        self.assertAlmostEqual(ang_inv, np.pi, places=6)

    def test_stale_source_pose_is_not_reused(self) -> None:
        """Require a fresh active fit when the cached pose is too old."""
        backend = object.__new__(online_backend.OnlineBackend)
        backend.source_pickup_pose = {
            "identity": "usb_0",
            "world_pose": np.eye(4),
            "captured_at": time.time() - 11.0,
            "frame_id": "old-frame",
        }
        cached, age = backend._fresh_source_pickup("usb_0")
        self.assertIsNone(cached)
        self.assertGreater(age, 10.0)

    def test_pick_uses_explicit_registered_pose_fallback(self) -> None:
        """Use the registered pose only with bundle fallback evidence."""
        backend = object.__new__(online_backend.OnlineBackend)
        selected = live_scene.Usb(
            "usb_0",
            (0, 0),
            "source",
            pose(-0.2, 0.0, 0.02),
            pose_measured=False,
            pose_source="registered_slot_after_bundle_occupancy",
        )
        backend.selected = selected
        backend.source_pickup_pose = None
        backend.verified_seating = None
        backend._require_selected = mock.Mock(return_value=selected)
        backend._record = mock.Mock()
        registered = pose(-0.19, 0.01, 0.02)
        observation = live_scene.Observation(
            "fallback-frame",
            time.time(),
            {
                "source": np.eye(4),
                "output": np.eye(4),
                "detector": np.eye(4),
            },
            {
                "source": {(0, 0): registered},
                "output": {},
            },
            {"usb_0": selected},
            {"visible": True, "state": "off"},
        )
        backend._observe = mock.Mock(return_value=observation)
        backend._stabilized_pickup_pose = mock.Mock(
            side_effect=lambda value, **kwargs: value
        )
        backend._grasp_target = mock.Mock(
            side_effect=RuntimeError("stop after pose selection")
        )

        with self.assertRaisesRegex(RuntimeError, "stop after pose"):
            backend._pick("source_arm", "source")

        backend._record.assert_called_once_with(
            "registered_pickup_pose_fallback",
            role="source_arm",
            id="usb_0",
            location="source",
            pose_source="registered_slot_after_bundle_occupancy",
        )
        np.testing.assert_allclose(
            backend._stabilized_pickup_pose.call_args.args[0], registered
        )

    def test_configured_grasp_clearance_raises_tcp_target(self) -> None:
        """Lift the grasp TCP away from the measured tray contact plane."""
        config = plant_config(Plant())
        grasp = np.eye(4)
        grasp[2, 3] = 0.002
        config["online_backend"]["grasp_contact_clearance_m"] = 0.005
        config["online_backend"]["arms"]["source_arm"][
            "T_usb_controller_tcp"
        ] = grasp.tolist()
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = config["online_backend"]
        backend._record = mock.Mock()
        pickup_pose = pose(-0.2, 0.04, 0.02)

        target = backend._grasp_target("source_arm", pickup_pose)

        self.assertAlmostEqual(target[2, 3], 0.027)
        backend._record.assert_called_once_with(
            "grasp_contact_clearance",
            role="source_arm",
            clearance_m=0.005,
        )


class StartupParkingTest(unittest.TestCase):
    """Move arms to parking before the first scene and gripper checks."""

    def test_startup_parking_moves_each_missing_arm_once(self) -> None:
        """Support a startup where both arms are away from their parks."""
        config = plant_config(Plant())
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = config["online_backend"]
        backend.planner = mock.Mock()
        backend.arms = {role: mock.Mock() for role in live_motion.ROLES}
        for role in live_motion.ROLES:
            backend.arms[role].state.return_value = realman.ArmState(
                (0.0, 0.0, 0.2, 0.0, 0.0, 0.0),
                (0.0,) * 7,
                84,
                time.time(),
            )
        backend._parked = mock.Mock(
            side_effect=[False, False, True, True]
        )
        backend._park = mock.Mock()
        backend._record = mock.Mock()
        observation = mock.Mock(frame_id="configured_startup_parking")
        backend._startup_observation = mock.Mock(return_value=observation)

        backend._ensure_startup_parking()

        self.assertEqual(
            backend._park.call_args_list,
            [
                mock.call("source_arm", startup=True),
                mock.call("destination_arm", startup=True),
            ],
        )
        backend.planner.update.assert_called_once_with(
            observation,
            active=None,
            held_role=None,
            relative=None,
        )
        self.assertIs(backend.observation, observation)
        backend._record.assert_any_call(
            "startup_parking_started",
            roles=["source_arm", "destination_arm"],
            frame_id="configured_startup_parking",
        )
        backend._record.assert_called_with("startup_parking_complete")

    def test_startup_parking_skips_arms_already_in_tolerance(self) -> None:
        """Validate startup state when both arms already satisfy their parks."""
        config = plant_config(Plant())
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = config["online_backend"]
        backend.planner = mock.Mock()
        backend.arms = {role: mock.Mock() for role in live_motion.ROLES}
        for role in live_motion.ROLES:
            backend.arms[role].state.return_value = realman.ArmState(
                (0.0, 0.0, 0.2, 0.0, 0.0, 0.0),
                (0.0,) * 7,
                84,
                time.time(),
            )
        backend._parked = mock.Mock(return_value=True)
        backend._park = mock.Mock()
        backend._record = mock.Mock()
        backend._startup_observation = mock.Mock()

        backend._ensure_startup_parking()

        backend._park.assert_not_called()
        backend.planner.update.assert_not_called()
        backend._startup_observation.assert_not_called()
        backend._record.assert_called_once_with("startup_parking_complete")

    def test_startup_parking_requires_empty_open_grippers(self) -> None:
        """Refuse an unhealthy jaw after it reaches its accepted park."""
        config = plant_config(Plant())
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = config["online_backend"]
        backend.planner = mock.Mock()
        backend.arms = {role: mock.Mock() for role in live_motion.ROLES}
        for role in live_motion.ROLES:
            backend.arms[role].state.return_value = realman.ArmState(
                (0.0, 0.0, 0.2, 0.0, 0.0, 0.0),
                (0.0,) * 7,
                84,
                time.time(),
            )
        backend.arms["source_arm"].state.return_value = realman.ArmState(
            (0.0, 0.0, 0.2, 0.0, 0.0, 0.0),
            (0.0,) * 7,
            299,
            time.time(),
        )
        backend._motion = mock.Mock()
        backend._gripper = mock.Mock()
        backend._parked = mock.Mock(
            side_effect=[False, True, True, True]
        )
        backend._park = mock.Mock()
        backend._record = mock.Mock()
        backend._startup_observation = mock.Mock(
            return_value=mock.Mock(frame_id="configured_startup_parking")
        )

        with self.assertRaisesRegex(RuntimeError, "after startup parking"):
            backend._ensure_startup_parking()

        self.assertEqual(backend.arms["source_arm"].state.call_count, 11)
        backend._gripper.assert_not_called()
        backend._park.assert_called_once_with(
            "source_arm", startup=True
        )

    def test_startup_parking_initializes_rm_plus_after_restart(self) -> None:
        """Wake unavailable RM Plus feedback with the open command."""
        config = plant_config(Plant())
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = config["online_backend"]
        backend.planner = mock.Mock()
        backend.arms = {
            "source_arm": mock.Mock(),
            "destination_arm": mock.Mock(),
        }
        backend.arms["destination_arm"].state.return_value = realman.ArmState(
            (0.0, 0.0, 0.2, 0.0, 0.0, 0.0),
            (0.0,) * 7,
            84,
            time.time(),
        )
        backend.arms["source_arm"].state.side_effect = [
            realman.ArmState(
                (0.0, 0.0, 0.2, 0.0, 0.0, 0.0),
                (0.0,) * 7,
                0,
                time.time(),
                gripper_source="gripper_state.actpos",
            ),
            realman.ArmState(
                (0.0, 0.0, 0.2, 0.0, 0.0, 0.0),
                (0.0,) * 7,
                84,
                time.time(),
                gripper_source="rm_plus_state_info.pos[0]",
            ),
        ]
        backend._parked = mock.Mock(
            side_effect=[False, True, True, True]
        )
        backend._park = mock.Mock()
        backend._gripper = mock.Mock()
        backend._record = mock.Mock()
        backend._startup_observation = mock.Mock(
            return_value=mock.Mock(frame_id="configured_startup_parking")
        )

        backend._ensure_startup_parking()

        backend.arms["source_arm"].enable_rm_plus.assert_called_once_with()
        backend._gripper.assert_called_once_with(
            "source_arm", opening=True
        )
        backend._record.assert_any_call(
            "startup_gripper_initialization",
            role="source_arm",
            before_feedback=0,
            reason="RM Plus feedback is unavailable after restart",
        )
        backend._park.assert_called_once_with(
            "source_arm", startup=True
        )

    def test_startup_reopens_a_closed_empty_rm_plus_jaw(self) -> None:
        """Recover after a no-object close without treating it as a hold."""
        config = plant_config(Plant())
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = config["online_backend"]
        backend.planner = mock.Mock()
        backend.arms = {role: mock.Mock() for role in live_motion.ROLES}
        backend.arms["destination_arm"].state.return_value = realman.ArmState(
            (0.0, 0.0, 0.2, 0.0, 0.0, 0.0),
            (0.0,) * 7,
            84,
            time.time(),
        )
        backend.arms["source_arm"].state.side_effect = [
            realman.ArmState(
                (0.0, 0.0, 0.2, 0.0, 0.0, 0.0),
                (0.0,) * 7,
                0,
                time.time(),
                gripper_source="rm_plus_state_info.pos[0]",
            ),
            realman.ArmState(
                (0.0, 0.0, 0.2, 0.0, 0.0, 0.0),
                (0.0,) * 7,
                84,
                time.time(),
                gripper_source="rm_plus_state_info.pos[0]",
            ),
        ]
        backend._parked = mock.Mock(
            side_effect=[False, True, True, True]
        )
        backend._park = mock.Mock()
        backend._gripper = mock.Mock()
        backend._record = mock.Mock()
        backend._startup_observation = mock.Mock(
            return_value=mock.Mock(frame_id="configured_startup_parking")
        )

        backend._ensure_startup_parking()

        backend.arms["source_arm"].enable_rm_plus.assert_not_called()
        backend._gripper.assert_called_once_with(
            "source_arm", opening=True
        )
        backend._record.assert_any_call(
            "startup_gripper_initialization",
            role="source_arm",
            before_feedback=0,
            reason="closed empty jaw after startup parking",
        )

    def test_startup_accepts_rm_plus_open_motion_state(self) -> None:
        """Accept RM Plus' explicit open state outside the learned endpoint."""
        config = plant_config(Plant())
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = config["online_backend"]
        backend.planner = mock.Mock()
        backend.arms = {role: mock.Mock() for role in live_motion.ROLES}
        backend.arms["source_arm"].state.return_value = realman.ArmState(
            (0.0, 0.0, 0.2, 0.0, 0.0, 0.0),
            (0.0,) * 7,
            256,
            time.time(),
            gripper_source="rm_plus_state_info.pos[0]",
            gripper_motion_state=2,
        )
        backend.arms["destination_arm"].state.return_value = realman.ArmState(
            (0.0, 0.0, 0.2, 0.0, 0.0, 0.0),
            (0.0,) * 7,
            84,
            time.time(),
            gripper_source="rm_plus_state_info.pos[0]",
            gripper_motion_state=2,
        )
        backend._parked = mock.Mock(return_value=True)
        backend._park = mock.Mock()
        backend._gripper = mock.Mock()
        backend._record = mock.Mock()

        backend._ensure_startup_parking()

        backend._gripper.assert_not_called()
        backend._record.assert_any_call(
            "startup_gripper_open_state_accepted",
            role="source_arm",
            feedback=256,
            motion_state=2,
            configured_feedback_range=[80, 90],
        )

    def test_startup_parks_both_arms_before_reading_grippers(self) -> None:
        """Reach the original park before deciding whether startup may run."""
        config = plant_config(Plant())
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = config["online_backend"]
        backend.planner = mock.Mock()
        backend.arms = {role: mock.Mock() for role in live_motion.ROLES}
        events = []
        for role in live_motion.ROLES:
            state = realman.ArmState(
                (0.0, 0.0, 0.2, 0.0, 0.0, 0.0),
                (0.0,) * 7,
                84,
                time.time(),
                gripper_source="rm_plus_state_info.pos[0]",
                gripper_motion_state=2,
            )
            backend.arms[role].state.side_effect = (
                lambda role=role, state=state: (
                    events.append(f"state:{role}") or state
                )
            )
        backend._parked = mock.Mock(side_effect=[False, False, True, True])
        backend._park = mock.Mock(
            side_effect=lambda role, **_: events.append(f"park:{role}")
        )
        backend._record = mock.Mock()
        backend._startup_observation = mock.Mock(
            return_value=mock.Mock(frame_id="configured_startup_parking")
        )

        backend._ensure_startup_parking()

        self.assertEqual(
            events,
            [
                "park:source_arm",
                "park:destination_arm",
                "state:source_arm",
                "state:destination_arm",
            ],
        )

    def test_startup_move_can_leave_the_inactive_arm_unparked(self) -> None:
        """Bootstrap parking when neither arm is initially parked."""
        config = plant_config(Plant())
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = config["online_backend"]
        backend.policy = skill_policy.SkillPolicy()
        backend.planner = None
        backend._parked = mock.Mock(return_value=False)
        backend._record = mock.Mock()
        motion = mock.Mock()
        backend._motion = mock.Mock(return_value=motion)
        target = pose(0.0, 0.0, 0.2)

        effective = backend._move(
            "source_arm", target, allow_unparked_inactive=True
        )

        np.testing.assert_allclose(effective, target)
        motion.move.assert_called_once_with(
            "source_arm",
            target,
            time_scale=backend.policy.motion_time_scale,
        )

    def test_startup_move_enables_rm_plus_before_planning(self) -> None:
        """Enable RM Plus telemetry when restart leaves legacy actpos zero."""
        config = plant_config(Plant())
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = config["online_backend"]
        backend.policy = skill_policy.SkillPolicy()
        backend.planner = mock.Mock()
        backend.planner.plan.return_value = mock.Mock()
        backend.arms = {role: mock.Mock() for role in live_motion.ROLES}
        legacy_zero = realman.ArmState(
            (0.0, 0.0, 0.2, 0.0, 0.0, 0.0),
            (0.0,) * 7,
            0,
            time.time(),
            gripper_source="gripper_state.actpos",
        )
        rm_plus_open = realman.ArmState(
            (0.0, 0.0, 0.2, 0.0, 0.0, 0.0),
            (0.0,) * 7,
            84,
            time.time(),
            gripper_source="rm_plus_state_info.pos[0]",
            gripper_motion_state=2,
        )
        backend.arms["source_arm"].state.side_effect = [
            legacy_zero,
            rm_plus_open,
        ]
        backend.arms["destination_arm"].state.return_value = rm_plus_open
        backend._parked = mock.Mock(return_value=False)
        backend._record = mock.Mock()
        backend._motion = mock.Mock(return_value=mock.Mock())
        backend._execute_route = mock.Mock()
        target = pose(0.0, 0.0, 0.2)

        backend._move("source_arm", target, allow_unparked_inactive=True)

        backend.arms["source_arm"].enable_rm_plus.assert_called_once_with()
        backend.arms["destination_arm"].enable_rm_plus.assert_not_called()
        planned_states = backend.planner.plan.call_args.args[2]
        self.assertEqual(planned_states["source_arm"], rm_plus_open)
        backend._record.assert_any_call(
            "startup_gripper_rm_plus_enabled",
            role="source_arm",
            before_feedback=0,
        )


class GraspThicknessOffsetTest(unittest.TestCase):
    """Select a bounded off-center grasp only for required collision checks."""

    def test_checked_path_retries_usb_thickness_offset(self) -> None:
        """Use the first collision-free target inside the USB half thickness."""
        config = plant_config(Plant())
        backend = object.__new__(online_backend.OnlineBackend)
        backend.config = config
        backend.settings = config["online_backend"]
        backend.policy = skill_policy.SkillPolicy()
        backend.planner = mock.Mock()
        backend.arms = {role: mock.Mock() for role in live_motion.ROLES}
        plan = mock.Mock(
            joints_rad=np.zeros((2, 7)),
            command_indices=(1,),
            method="direct",
            collision_checks=2,
            role="source_arm",
        )
        backend.planner.plan.side_effect = [
            ValueError("collision"),
            plan,
        ]
        backend.observation = mock.Mock(fixtures={})
        backend._record = mock.Mock()
        backend._parked = mock.Mock(return_value=True)
        motion = mock.Mock()
        backend._motion = mock.Mock(return_value=motion)
        target = pose(-0.2, 0.0, 0.03)

        effective = backend._move(
            "source_arm",
            target,
            insertion=True,
            thickness_offsets_m=(0.0, -0.001),
        )

        expected = target.copy()
        expected[:3, 3] += target[:3, :3] @ np.array([0.0, 0.0, -0.001])
        np.testing.assert_allclose(effective, expected)
        self.assertEqual(backend.planner.plan.call_count, 2)
        np.testing.assert_allclose(
            backend.planner.plan.call_args_list[1].args[1], expected
        )
        motion.execute_plan.assert_called_once_with(
            plan, time_scale=backend.policy.insertion_time_scale
        )


@unittest.skip("Grasp descent no longer reads force")
class GraspContactProbeTest(unittest.TestCase):
    """Abort a blocked open-jaw descent before the jaws close."""

    def test_probe_aborts_immediately_on_the_first_contact(self) -> None:
        """Do not drive deeper after the open jaws touch an obstruction."""
        config = plant_config(Plant())
        settings = config["online_backend"]
        settings["grasp_contact_clearance_m"] = 0.01
        settings["grasp_contact_probe_force_n"] = 2.0
        settings["grasp_contact_probe_step_m"] = 0.001
        settings["grasp_contact_probe_position_tolerance_m"] = 0.0003
        settings["grasp_contact_probe_time_scale"] = 4.0
        settings["grasp_contact_final_window_m"] = 0.001
        settings["grasp_contact_final_force_n"] = 5.0
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = settings
        backend._record = mock.Mock()
        state = {"T": pose(-0.2, 0.0, 0.05)}
        motion = mock.Mock()
        motion.world_tcp.side_effect = lambda role: state["T"].copy()

        def move(
            role: str,
            target: np.ndarray,
            *,
            time_scale: float,
            position_tolerance_m: float,
        ) -> None:
            del role, time_scale, position_tolerance_m
            state["T"] = target.copy()

        motion.move.side_effect = move
        motion.external_wrench.side_effect = [
            np.array([0.0, 0.0, 0.5, 0.0, 0.0, 0.0]),
            np.array([0.0, 0.0, 2.1, 0.0, 0.0, 0.0]),
        ]
        backend._motion = mock.Mock(return_value=motion)
        safe_target = pose(-0.2, 0.0, 0.056)

        with self.assertRaisesRegex(
            online_backend._GraspContactError,
            "open-jaw contact before grasp depth",
        ):
            backend._probe_grasp_contact(
                "source_arm", safe_target
            )

        self.assertEqual(motion.move.call_count, 2)
        backend._record.assert_any_call(
            "grasp_contact_detected",
            role="source_arm",
            T_world_tcp=mock.ANY,
            force_norm_n=mock.ANY,
            protection_force_n=mock.ANY,
            threshold_n=2.0,
            height_above_floor_m=mock.ANY,
        )
        self.assertNotIn(
            "grasp_contact_probe_completed",
            [call.args[0] for call in backend._record.call_args_list],
        )

    def test_probe_reaches_grasp_depth_without_contact(self) -> None:
        """Declare the descent complete only when the path remains clear."""
        config = plant_config(Plant())
        settings = config["online_backend"]
        settings["grasp_contact_clearance_m"] = 0.01
        settings["grasp_contact_probe_force_n"] = 2.0
        settings["grasp_contact_probe_step_m"] = 0.001
        settings["grasp_contact_probe_position_tolerance_m"] = 0.0003
        settings["grasp_contact_probe_time_scale"] = 4.0
        settings["grasp_contact_final_window_m"] = 0.003
        settings["grasp_contact_final_force_n"] = 5.0
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = settings
        backend._record = mock.Mock()
        state = {"T": pose(-0.2, 0.0, 0.05)}
        motion = mock.Mock()
        motion.world_tcp.side_effect = lambda role: state["T"].copy()

        def move(
            role: str,
            target: np.ndarray,
            *,
            time_scale: float,
            position_tolerance_m: float,
        ) -> None:
            del role, time_scale, position_tolerance_m
            state["T"] = target.copy()

        motion.move.side_effect = move
        motion.external_wrench.return_value = np.zeros(6)
        backend._motion = mock.Mock(return_value=motion)
        safe_target = pose(-0.2, 0.0, 0.056)

        contact = backend._probe_grasp_contact(
            "source_arm", safe_target
        )

        self.assertAlmostEqual(contact[2, 3], 0.046)
        self.assertEqual(motion.move.call_count, 4)
        backend._record.assert_called_with(
            "grasp_contact_probe_completed",
            role="source_arm",
            contact_detected=False,
            final_contact_descent=False,
            T_world_tcp=mock.ANY,
            force_norm_n=0.0,
            protection_force_n=0.0,
            torque_norm_nm=0.0,
            target_z_m=0.046,
        )

    def test_probe_allows_a_bounded_final_contact_descent(self) -> None:
        """Finish a centered final approach without pushing past grasp depth."""
        config = plant_config(Plant())
        settings = config["online_backend"]
        settings["grasp_contact_clearance_m"] = 0.01
        settings["grasp_contact_probe_force_n"] = 2.0
        settings["grasp_contact_probe_step_m"] = 0.001
        settings["grasp_contact_probe_position_tolerance_m"] = 0.0003
        settings["grasp_contact_probe_time_scale"] = 4.0
        settings["grasp_contact_final_window_m"] = 0.003
        settings["grasp_contact_final_force_n"] = 5.0
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = settings
        backend._record = mock.Mock()
        state = {"T": pose(-0.2, 0.0, 0.05)}
        motion = mock.Mock()
        motion.world_tcp.side_effect = lambda role: state["T"].copy()

        def move(
            role: str,
            target: np.ndarray,
            *,
            time_scale: float,
            position_tolerance_m: float,
        ) -> None:
            del role, time_scale, position_tolerance_m
            state["T"] = target.copy()

        motion.move.side_effect = move
        motion.external_wrench.side_effect = [
            np.array([0.0, 0.0, 0.5, 0.0, 0.0, 0.0]),
            np.array([0.0, 0.0, 2.1, 0.0, 0.0, 0.0]),
            np.array([0.0, 0.0, 2.3, 0.0, 0.0, 0.0]),
            np.array([0.0, 0.0, 2.4, 0.0, 0.0, 0.0]),
            np.array([0.0, 0.0, 2.5, 0.0, 0.0, 0.0]),
            np.array([0.0, 0.0, 2.5, 0.0, 0.0, 0.0]),
        ]
        backend._motion = mock.Mock(return_value=motion)
        safe_target = pose(-0.2, 0.0, 0.056)

        contact = backend._probe_grasp_contact(
            "source_arm", safe_target
        )

        self.assertAlmostEqual(contact[2, 3], 0.046)
        backend._record.assert_any_call(
            "grasp_contact_final_descent",
            role="source_arm",
            T_world_tcp=mock.ANY,
            force_norm_n=2.1,
            protection_force_n=2.1,
            threshold_n=2.0,
            final_force_limit_n=5.0,
            height_above_floor_m=mock.ANY,
        )
        backend._record.assert_called_with(
            "grasp_contact_probe_completed",
            role="source_arm",
            contact_detected=True,
            final_contact_descent=True,
            T_world_tcp=mock.ANY,
            force_norm_n=2.5,
            protection_force_n=2.5,
            torque_norm_nm=0.0,
            target_z_m=0.046,
        )

    def test_vertical_probe_ignores_horizontal_contact(self) -> None:
        """Reach grasp depth when only the horizontal force is excessive."""
        config = plant_config(Plant())
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = config["online_backend"]
        backend.settings["motion"]["force_protection_axis"] = "world_z"
        backend._record = mock.Mock()
        motion = mock.Mock()
        state = {"T": pose(0.0, 0.0, 0.051)}
        motion.world_tcp.side_effect = lambda role: state["T"].copy()

        def move(role: str, target: np.ndarray, **kwargs: Any) -> None:
            del role, kwargs
            state["T"] = target.copy()

        motion.move.side_effect = move
        motion.external_wrench.return_value = np.array(
            [20.0, -20.0, 0.5, 0.0, 0.0, 0.0]
        )
        backend._motion = mock.Mock(return_value=motion)

        result = backend._probe_grasp_contact(
            "source_arm", pose(0.0, 0.0, 0.05)
        )

        self.assertAlmostEqual(result[2, 3], 0.05)
        record = backend._record.call_args
        self.assertEqual(record.args[0], "grasp_contact_probe_completed")
        self.assertFalse(record.kwargs["contact_detected"])
        self.assertEqual(record.kwargs["protection_force_n"], 0.5)
        self.assertGreater(record.kwargs["force_norm_n"], 20.0)


class PositionalGraspDescentTest(unittest.TestCase):
    """Keep the bounded open-jaw descent free of force input."""

    def test_descent_reaches_depth_without_reading_force(self) -> None:
        """Finish the positional descent and ignore unavailable force."""
        config = plant_config(Plant())
        settings = config["online_backend"]
        settings["grasp_contact_clearance_m"] = 0.01
        settings["grasp_contact_probe_step_m"] = 0.001
        settings["grasp_contact_probe_position_tolerance_m"] = 0.0003
        settings["grasp_contact_probe_time_scale"] = 4.0
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = settings
        backend._record = mock.Mock()
        state = {"T": pose(-0.2, 0.0, 0.05)}
        motion = mock.Mock()
        motion.world_tcp.side_effect = lambda role: state["T"].copy()

        def move(role: str, target: np.ndarray, **kwargs: Any) -> None:
            del role, kwargs
            state["T"] = target.copy()

        motion.move.side_effect = move
        backend._motion = mock.Mock(return_value=motion)

        contact = backend._probe_grasp_contact(
            "source_arm", pose(-0.2, 0.0, 0.056)
        )

        self.assertAlmostEqual(contact[2, 3], 0.046)
        self.assertEqual(motion.move.call_count, 1)
        self.assertEqual(
            motion.move.call_args.kwargs,
            {
                "time_scale": 1.0,
                "position_tolerance_m": 0.0003,
                "continuous": True,
            },
        )
        motion.external_wrench.assert_not_called()
        backend._record.assert_called_with(
            "grasp_contact_probe_completed",
            role="source_arm",
            T_world_tcp=mock.ANY,
            target_z_m=0.046,
        )

    def test_smooth_direct_move_uses_motion_time_scale(self) -> None:
        """Use normal speed and forward smooth_direct for free-air moves."""
        config = plant_config(Plant())
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = config["online_backend"]
        backend.policy = mock.Mock(
            motion_time_scale=1.0, insertion_time_scale=4.0
        )
        backend.arms = {role: mock.Mock() for role in live_motion.ROLES}
        plan = mock.Mock(
            role="source_arm",
            joints_rad=np.zeros((2, 7)),
            command_indices=(1,),
            original_command_count=6,
            method="direct",
            collision_checks=2,
        )
        backend.planner = mock.Mock()
        backend.planner.plan.return_value = plan
        backend.observation = mock.Mock(fixtures={})
        backend._record = mock.Mock()
        backend._parked = mock.Mock(return_value=True)
        motion = mock.Mock()
        backend._motion = mock.Mock(return_value=motion)
        target = pose(-0.2, 0.0, 0.03)

        backend._move(
            "source_arm", target, insertion=True, smooth_direct=True
        )

        self.assertTrue(backend.planner.plan.call_args.kwargs["smooth_direct"])
        self.assertFalse(
            backend.planner.plan.call_args.kwargs["smooth_approach"]
        )
        motion.execute_plan.assert_called_once_with(
            plan, time_scale=backend.policy.motion_time_scale
        )

    def test_continuous_cartesian_move_uses_single_linear_command(
        self,
    ) -> None:
        """Use one continuous linear command while keeping safety checks."""
        arms = {role: MonitorArm() for role in live_motion.ROLES}
        config = plant_config(Plant())
        config["online_backend"]["motion"]["maximum_step_m"] = 0.005
        arms["source_arm"].pose = (-0.2, 0.0, 0.08, float(np.pi), 0.0, 0.0)
        motion = live_motion.MotionController(arms, config)
        try:
            target = motion.world_tcp("source_arm")
            target[2, 3] = 0.05
            motion.move("source_arm", target, continuous=True)
            self.assertEqual(arms["source_arm"].moves, 1)
            with self.assertRaises(RuntimeError):
                motion.move(
                    "source_arm", pose(2.0, 0.0, 0.05), continuous=True
                )
            self.assertEqual(arms["source_arm"].moves, 1)
            flipped = target.copy()
            flipped[:3, :3] = np.eye(3)
            with self.assertRaisesRegex(
                RuntimeError, "requires a collision-checked path"
            ):
                motion.move("source_arm", flipped, continuous=True)
            self.assertEqual(arms["source_arm"].moves, 1)
        finally:
            motion.close()


class PickContactRetryTest(unittest.TestCase):
    """Retry only the failed grip with a fresh USB pose."""

    def test_close_failure_reobserves_the_usb_after_tray_motion(self) -> None:
        """Refresh the moved tray after a close fails and retreat succeeds."""
        self._assert_retry_reobserves_usb(failures=1)

    def test_pick_recovers_on_tenth_retry(self) -> None:
        """Reobserve before each new grip and preserve the selected slot."""
        self._assert_retry_reobserves_usb(failures=10)

    def test_pick_stops_after_ten_retries(self) -> None:
        """Never send a twelfth closure after eleven unsuccessful attempts."""
        self._assert_retry_reobserves_usb(failures=11)

    def test_uncertain_grip_is_not_released_for_retry(self) -> None:
        """Do not open the jaw when feedback could represent a held USB."""
        self._assert_retry_reobserves_usb(failures=1, feedback=17)

    def _assert_retry_reobserves_usb(
        self, *, failures: int, feedback: int = 1
    ) -> None:
        """Exercise a failed pickup followed by a newly observed tray pose."""
        config = plant_config(Plant())
        initial_pose = pose(-0.2, 0.0, 0.02)
        refreshed_pose = pose(-0.2, 0.005, 0.02)
        selected = live_scene.Usb(
            "usb_0", (0, 0), "source", initial_pose
        )
        initial = live_scene.Usb(
            "usb_0", (0, 0), "source", initial_pose
        )
        refreshed = live_scene.Usb(
            "usb_0", (0, 0), "source", refreshed_pose
        )
        fixtures = {
            "source": np.eye(4),
            "output": np.eye(4),
            "detector": np.eye(4),
        }
        initial_observation = live_scene.Observation(
            "initial-frame",
            time.time(),
            fixtures,
            {
                "source": {(0, 0): initial_pose},
                "output": {},
            },
            {"usb_0": initial},
            {"visible": True, "state": "off"},
        )
        refreshed_observation = live_scene.Observation(
            "refreshed-frame",
            time.time(),
            fixtures,
            {
                "source": {(0, 0): refreshed_pose},
                "output": {},
            },
            {"usb_0": refreshed},
            {"visible": True, "state": "off"},
        )
        backend = object.__new__(online_backend.OnlineBackend)
        backend.config = config
        backend.settings = config["online_backend"]
        backend.policy = mock.Mock()
        backend.selected = selected
        backend.source_pickup_pose = None
        backend.verified_seating = None
        backend.relative = None
        backend.expected = {}
        backend.planner = None
        backend.arms = {"source_arm": mock.Mock()}
        backend.arms["source_arm"].state.return_value.gripper = feedback
        backend._observe = mock.Mock(
            side_effect=[initial_observation] + [refreshed_observation] * 10
        )
        backend._require_selected = mock.Mock(return_value=selected)
        backend._stabilized_pickup_pose = mock.Mock(
            side_effect=lambda value, **kwargs: value.copy()
        )
        backend._grasp_target = mock.Mock(
            side_effect=lambda role, value: value.copy()
        )
        backend._above = mock.Mock(
            side_effect=lambda role, target, location: (
                target
                + np.array(
                    [
                        [0.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 0.1],
                        [0.0, 0.0, 0.0, 0.0],
                    ]
                )
            )
        )
        backend._transit = mock.Mock()
        backend._move = mock.Mock(
            side_effect=lambda role, target, **kwargs: target.copy()
        )
        backend._gripper = mock.Mock()
        backend._refine_fixture_with_wrist = mock.Mock(return_value=False)
        backend._recover_failed_pick = mock.Mock()
        backend._record = mock.Mock()
        backend._verify_wrist_grasp = mock.Mock()
        backend._verify_grasp_lift = mock.Mock()
        probe_targets = []

        def probe(
            role: str, safe_target: np.ndarray
        ) -> np.ndarray:
            del role
            probe_targets.append(safe_target.copy())
            return safe_target

        backend._probe_grasp_contact = mock.Mock(side_effect=probe)
        close_attempts = []

        def gripper(role: str, *, opening: bool) -> None:
            del role
            if opening:
                return
            close_attempts.append(True)
            if len(close_attempts) <= failures:
                raise live_motion.GripperConfirmationError(
                    "source_arm gripper feedback did not confirm the action"
                )

        backend._gripper.side_effect = gripper
        motion = mock.Mock()
        backend._motion = mock.Mock(return_value=motion)

        if failures == 11 or feedback == 17:
            with self.assertRaises(live_motion.GripperConfirmationError):
                backend._pick("source_arm", "source")
            backend._verify_grasp_lift.assert_not_called()
            if feedback == 17:
                backend._recover_failed_pick.assert_not_called()
                self.assertEqual(len(close_attempts), 1)
                return
        else:
            backend._pick("source_arm", "source")
        attempts = min(11, failures + 1)
        self.assertEqual(len(close_attempts), attempts)
        self.assertEqual(len(probe_targets), attempts)
        self.assertAlmostEqual(probe_targets[0][1, 3], 0.0)
        self.assertAlmostEqual(probe_targets[1][1, 3], 0.005)
        backend._observe.assert_has_calls(
            [
                mock.call(fit_active=True),
                mock.call(fit_active=True),
            ]
        )
        self.assertEqual(backend._recover_failed_pick.call_count, failures)
        self.assertEqual(backend._observe.call_count, attempts)
        backend._record.assert_any_call(
            "pick_pose_refreshed_after_failure",
            role="source_arm",
            id="usb_0",
            location="source",
            frame_id="refreshed-frame",
            pose_source="independent_fit",
            pose_measured=True,
            translation_change_m=mock.ANY,
            rotation_change_rad=mock.ANY,
        )
        backend._record.assert_any_call(
            "pick_substage_retry",
            role="source_arm",
            failed_attempt=1,
            retained_stage="pick_approach",
            pose_refreshed=True,
            error=mock.ANY,
        )


class PickupPoseFusionTest(unittest.TestCase):
    """Keep source pickup XY fixed until the gripper has closed."""

    def _source_wrist_backend(self) -> online_backend.OnlineBackend:
        """Prepare a stationary wrist above a registered source tray."""
        config = plant_config(Plant())
        settings = config["online_backend"]
        settings["fixture_drift_m"] = 0.002
        settings["wrist_fixture_refinement"].update(
            enabled=True, allow_head_registration_fallback=True
        )
        backend = object.__new__(online_backend.OnlineBackend)
        backend.config = config
        backend.settings = settings
        original = live_scene.Usb(
            "usb_0", (0, 0), "source", pose(-0.225, 0, 0.021),
            pose_measured=False,
            pose_source="registered_slot_after_bundle_occupancy",
        )
        settings["scene"]["fixtures"] = {"source": {"slots": []}}
        observation = live_scene.Observation(
            "head", time.time(), {"source": np.eye(4)}, {},
            {"usb_0": original}, {},
        )
        backend.observation = observation
        backend.source = mock.Mock()
        backend.source.refine_wrist.return_value = {
            "T_world_fixture": pose(-0.003, -0.0145, 0).tolist(),
            "frame_id": "wrist",
        }
        backend.wrist = mock.Mock(settings={
            "maximum_tcp_drift_m": 0.001,
            "maximum_tcp_drift_rad": 0.01,
        })
        backend.selected = original
        backend.relative = None
        backend.expected = {}
        backend.planner = mock.Mock()
        backend.cameras = mock.Mock()
        camera_name = config["perception"]["camera_role_mapping"][
            "source_arm"
        ]
        position = config["perception"]["cameras"][camera_name]["position"]
        backend.cameras.snapshot_by_position.return_value = {
            position: mock.Mock()
        }
        backend._motion = mock.Mock(return_value=mock.Mock())
        backend._motion.return_value.world_tcp.return_value = np.eye(4)
        backend._wait_wrist_stable = mock.Mock()
        backend._save_wrist_evidence = mock.Mock()
        backend._record = mock.Mock()
        return backend

    def test_source_wrist_retries_a_disputed_fit_in_place(self) -> None:
        """A transient 6.4 mm jump needs a new consistent pair of frames."""
        backend = self._source_wrist_backend()
        backend.source.refine_wrist.side_effect = [
            {"frame_id": frame, "T_world_fixture": pose(x, y, 0).tolist()}
            for frame, x, y in (
                ("a", -0.005, -0.0025),
                ("b", -0.001, -0.0075),
                ("c", -0.001, -0.0075),
            )
        ]
        self.assertTrue(
            backend._refine_fixture_with_wrist("source_arm", "source")
        )
        backend._record.assert_any_call(
            "wrist_fixture_refined",
            role="source_arm",
            fixture="source",
            matches=2,
            T_world_fixture=mock.ANY,
            frame_ids=["b", "c"],
        )
        backend._motion.return_value.move.assert_not_called()
        backend._motion.return_value.gripper.assert_not_called()
        np.testing.assert_allclose(
            backend.observation.fixtures["source"], np.eye(4)
        )

    def test_persistent_wrist_conflict_cannot_authorize_pickup(self) -> None:
        """Reject alternating fits even if head registration is available."""
        backend = self._source_wrist_backend()
        original = backend.observation
        backend.source.refine_wrist.side_effect = [
            {
                "frame_id": str(i),
                "T_world_fixture": pose(0.007 * (i % 2), 0, 0).tolist(),
            }
            for i in range(online_backend.WRIST_VERIFICATION_ATTEMPTS)
        ]
        with self.assertRaisesRegex(RuntimeError, "disagree .*7.00 mm"):
            backend._refine_fixture_with_wrist("source_arm", "source")
        self.assertIs(backend.observation, original)
        self.assertEqual(
            backend.source.refine_wrist.call_count,
            online_backend.WRIST_VERIFICATION_ATTEMPTS,
        )
        backend.planner.update.assert_not_called()

    @staticmethod
    def _pad_frame(frame: str, offset_mm: float) -> dict[str, Any]:
        """Build a stationary wrist measurement with a known pad offset."""
        return {
            "frame_id": frame,
            "T_world_fixture": np.eye(4).tolist(),
            "source_pad": {
                "pad_center_x_m": 0.006,
                "usb_center_x_m": 0.006 + offset_mm / 1000,
                "tcp_x_m": 0.0,
                "tcp_y_m": 0.0,
            },
        }

    def test_source_pad_resamples_until_one_cluster_agrees(self) -> None:
        """Resolve a 1.19 mm disagreement without an extra approach move."""
        for offsets, expected in (
            ([3.59869, 2.40905, 3.50, 3.55], 3.55),
            ([3.4, 3.6], 3.5),
        ):
            with self.subTest(offsets=offsets):
                backend = self._source_wrist_backend()
                backend.source.refine_wrist.side_effect = [
                    self._pad_frame(str(i), x) for i, x in enumerate(offsets)
                ]
                matches = backend._refine_fixture_with_wrist(
                    "source_arm", "source", source_approach=np.eye(4)
                )
                self.assertEqual(len(matches), len(offsets))
                result = backend._center_source_pickup(
                    np.eye(4), np.eye(4), matches
                )
                np.testing.assert_allclose(result, pose(expected / 1000, 0, 0))
                backend._motion.return_value.move.assert_not_called()
                backend._motion.return_value.gripper.assert_not_called()

    def test_source_pad_rejects_ambiguous_or_invalid_votes(self) -> None:
        """Reject duplicate depth, tied clusters, and out-of-range offsets."""
        backend = self._source_wrist_backend()
        for votes in (
            [("a", 3), ("a", 3), ("b", 10), ("c", float("nan"))],
            [("a", 3), ("b", 3.1), ("c", -3), ("d", -3.1)],
            [("a", 2), ("b", 2.45), ("c", 2.9), ("d", 3.35)],
        ):
            with self.subTest(votes=votes):
                frames = [self._pad_frame(key, x) for key, x in votes]
                self.assertFalse(
                    backend._source_pad_consensus(np.eye(4), frames)
                )

    def test_wrist_corrects_two_axes_only_after_jaw_consensus(self) -> None:
        """Resolve a Y disagreement, rotate into world XY, and keep Z fixed."""
        backend = self._source_wrist_backend()
        frames = []
        for i, y in enumerate([-0.0016, 0.002, -0.0015, -0.0014]):
            frame = self._pad_frame(str(i), 3)
            frame["source_pad"].update(pad_center_y_m=0.0, usb_center_y_m=y)
            frames.append(frame)
        backend.source.refine_wrist.side_effect = frames
        approach = np.eye(4)
        approach[:2, :2] = [[0, -1], [1, 0]]
        matches = backend._refine_fixture_with_wrist(
            "source_arm", "source", source_approach=approach
        )
        self.assertEqual(len(matches), 4)
        pickup = pose(0, 0, 0.022)
        centered = backend._center_source_pickup(pickup, approach, matches)
        np.testing.assert_allclose(centered, pose(0.0015, 0.003, 0.022))
        for frame in frames:
            frame["source_pad"]["usb_center_x_m"] = 0.012
        limited = backend._center_source_pickup(pickup, approach, matches)
        self.assertAlmostEqual(np.linalg.norm(limited[:2, 3]), 0.004)
        backend._motion.return_value.move.assert_not_called()

    def test_source_pad_missing_depth_retains_fixture_only(self) -> None:
        """Stop resampling at the limit and keep the checked pickup pose."""
        backend = self._source_wrist_backend()
        backend.source.refine_wrist.side_effect = [
            {"frame_id": str(i), "T_world_fixture": np.eye(4).tolist()}
            for i in range(online_backend.WRIST_VERIFICATION_ATTEMPTS)
        ]
        matches = backend._refine_fixture_with_wrist(
            "source_arm", "source", source_approach=np.eye(4)
        )
        self.assertEqual(
            len(matches), online_backend.WRIST_VERIFICATION_ATTEMPTS
        )
        pickup = backend.selected.world_pose
        self.assertIs(
            backend._center_source_pickup(pickup, np.eye(4), matches), pickup
        )

    def test_source_pad_dropouts_do_not_hide_a_moved_tray(self) -> None:
        """Discard earlier centering frames across a tray displacement."""
        backend = self._source_wrist_backend()
        moved = self._pad_frame("c", 3.5)
        moved["T_world_fixture"] = pose(0.007, 0, 0).tolist()
        backend.source.refine_wrist.side_effect = [
            self._pad_frame("a", 3.6),
            self._pad_frame("b", 2.4),
            ValueError("occluded"),
            moved,
        ] + [ValueError("occluded")] * 7
        with self.assertRaisesRegex(RuntimeError, "disagree"):
            backend._refine_fixture_with_wrist(
                "source_arm", "source", source_approach=np.eye(4)
            )
        backend.planner.update.assert_not_called()

    def test_rotated_source_centering_requires_independent_depth(self) -> None:
        """Limit the depth correction along the rotated tool, never tray XY."""
        backend = self._source_wrist_backend()
        pickup = backend.selected.world_pose
        approach = pose(-0.225, 0, 0.19)
        approach[:2, :2] = [[0, -1], [1, 0]]
        pair = [
            {
                "frame_id": frame,
                "source_pad": {
                    "pad_center_x_m": 0.0065,
                    "usb_center_x_m": x,
                    "tcp_x_m": -0.225,
                    "tcp_y_m": 0.0,
                },
            }
            for frame, x in (("a", 0.012), ("b", 0.0122))
        ]
        result = backend._center_source_pickup(pickup, approach, pair)
        np.testing.assert_allclose(result, pose(-0.225, 0.004, 0.021))
        np.testing.assert_allclose(pickup, pose(-0.225, 0, 0.021))
        for missing in ([], pair[:1], pair[:1] * 2):
            self.assertIs(
                backend._center_source_pickup(pickup, approach, missing),
                pickup,
            )
        pair[1]["source_pad"]["usb_center_x_m"] = 0.002
        self.assertIs(
            backend._center_source_pickup(pickup, approach, pair), pickup
        )
        pair[0]["source_pad"]["usb_center_x_m"] = 0.002
        result = backend._center_source_pickup(pickup, approach, pair)
        np.testing.assert_allclose(result, pose(-0.225, -0.004, 0.021))

    def test_wrist_template_shift_keeps_the_planned_source_xy(self) -> None:
        """Keep the planned grasp XY when a wrist template shifts."""
        backend = self._source_wrist_backend()
        observation = backend.observation
        original = observation.objects["usb_0"]

        self.assertTrue(
            backend._refine_fixture_with_wrist("source_arm", "source")
        )

        self.assertIsNot(backend.observation, observation)
        self.assertEqual(
            backend.source.refine_wrist.call_count,
            2,
        )
        backend._record.assert_any_call(
            "wrist_fixture_refined",
            role="source_arm",
            fixture="source",
            matches=2,
            T_world_fixture=mock.ANY,
            frame_ids=["wrist", "wrist"],
        )
        updated = backend.observation.objects["usb_0"]
        np.testing.assert_allclose(
            updated.world_pose,
            original.world_pose,
        )
        backend.planner.update.assert_called_once_with(
            backend.observation, active="usb_0", held_role=None, relative=None
        )
        target = backend._fuse_wrist_pickup_pose(
            original.world_pose, updated.world_pose,
            role="source_arm", location="source", anchor_measured=False,
        )
        np.testing.assert_allclose(target, updated.world_pose)
        self.assertEqual(updated.pose_source, original.pose_source)

    def test_detector_accepts_two_consistent_frames_with_dropouts(self) -> None:
        """Retain stable close-range matches separated by rejected frames."""
        config = plant_config(Plant())
        settings = config["online_backend"]
        settings["fixture_drift_m"] = 0.002
        settings["fixture_drift_rad"] = 0.05
        settings["wrist_fixture_refinement"].update(
            enabled=True, allow_head_registration_fallback=True
        )
        backend = object.__new__(online_backend.OnlineBackend)
        backend.config = config
        backend.settings = settings
        backend.observation = live_scene.Observation(
            "head",
            time.time(),
            {"detector": np.eye(4)},
            {"source": {}, "output": {}},
            {},
            {},
        )
        backend.source = mock.Mock()
        matched = {
            "T_world_fixture": pose(0.0, 0.003, 0.0).tolist(),
            "frame_id": "wrist-match",
        }
        missing = ValueError("Insufficient wrist detector aperture fit")
        backend.source.refine_wrist.side_effect = [
            matched, missing, matched, *([missing] * 8)
        ]
        backend.wrist = mock.Mock(
            settings={
                "maximum_tcp_drift_m": 0.001,
                "maximum_tcp_drift_rad": 0.01,
            }
        )
        backend.cameras = mock.Mock()
        camera_name = config["perception"]["camera_role_mapping"][
            "source_arm"
        ]
        position = config["perception"]["cameras"][camera_name]["position"]
        backend.cameras.snapshot_by_position.return_value = {
            position: mock.Mock()
        }
        backend._motion = mock.Mock(return_value=mock.Mock())
        backend._motion.return_value.world_tcp.return_value = np.eye(4)
        backend._wait_wrist_stable = mock.Mock()
        backend._save_wrist_evidence = mock.Mock()
        backend._record = mock.Mock()
        backend.planner = None
        backend.selected = None

        self.assertTrue(
            backend._refine_fixture_with_wrist("source_arm", "detector")
        )

        self.assertEqual(backend.source.refine_wrist.call_count, 11)
        backend._record.assert_any_call(
            "wrist_fixture_refinement_intermittent_accepted",
            role="source_arm",
            fixture="detector",
            matches=2,
            attempts=online_backend.WRIST_VERIFICATION_ATTEMPTS,
            maximum_stability_m=0.002,
            maximum_stability_rad=0.05,
        )
        self.assertGreater(
            backend.observation.fixtures["detector"][1, 3], 0.0
        )

    def test_fixture_motion_preserves_usb_offset_and_pose_provenance(
        self,
    ) -> None:
        """Move the USBs with the tray and preserve their measured offsets."""
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = {
            "scene": {"fixtures": {"source": {"slots": []}}}
        }
        measured = live_scene.Usb(
            "usb_0", (0, 0), "source", pose(-0.225, 0, 0.021)
        )
        predicted = live_scene.Usb(
            "usb_1", (0, 1), "source", pose(-0.191, 0, 0.021),
            pose_measured=False,
            pose_source="registered_slot_after_bundle_occupancy",
        )
        observation = live_scene.Observation(
            "head", time.time(), {"source": np.eye(4)}, {},
            {"usb_0": measured, "usb_1": predicted}, {},
        )
        correction = pose(0.001, 0, 0)

        refined = backend._with_refined_fixture(
            observation, "source", correction
        )

        np.testing.assert_allclose(
            refined.objects["usb_0"].world_pose,
            correction @ measured.world_pose,
        )
        np.testing.assert_allclose(
            refined.objects["usb_1"].world_pose,
            correction @ predicted.world_pose,
        )
        self.assertFalse(refined.objects["usb_1"].pose_measured)
        self.assertEqual(
            refined.objects["usb_1"].pose_source, predicted.pose_source
        )

    def test_wrist_depth_retains_the_measured_source_xy(self) -> None:
        """Refine depth without changing the lateral pickup already planned."""
        backend = object.__new__(online_backend.OnlineBackend)
        backend._record = mock.Mock()
        measured = pose(-0.225, 0.001, 0.021)
        refined = pose(-0.227, -0.011, 0.022)

        fused = backend._fuse_wrist_pickup_pose(
            measured,
            refined,
            role="source_arm",
            location="source",
            anchor_measured=True,
        )

        np.testing.assert_allclose(fused[:2, 3], measured[:2, 3])
        self.assertAlmostEqual(fused[2, 3], refined[2, 3])
        np.testing.assert_allclose(
            fused[:3, :3], measured[:3, :3]
        )
        backend._record.assert_called_once_with(
            "wrist_pickup_pose_updated",
            role="source_arm",
            location="source",
            anchor_xy_m=measured[:2, 3].tolist(),
            refined_xy_m=refined[:2, 3].tolist(),
            correction_xy_m=mock.ANY,
            anchor_measured=True,
        )

    def test_registered_source_xy_is_retained_until_closure(
        self,
    ) -> None:
        """Avoid lateral correction when the source USB uses a slot prior."""
        backend = object.__new__(online_backend.OnlineBackend)
        backend._record = mock.Mock()
        bundle_slot = pose(-0.2258, 0.0012, 0.0213)
        refined_tray_shift = pose(-0.2273, -0.0118, 0.0215)

        fused = backend._fuse_wrist_pickup_pose(
            bundle_slot,
            refined_tray_shift,
            role="source_arm",
            location="source",
            anchor_measured=False,
        )

        np.testing.assert_allclose(fused[:2, 3], bundle_slot[:2, 3])
        self.assertAlmostEqual(fused[2, 3], refined_tray_shift[2, 3])
        np.testing.assert_allclose(
            fused[:3, :3], refined_tray_shift[:3, :3]
        )
        backend._record.assert_called_once_with(
            "wrist_pickup_pose_updated",
            role="source_arm",
            location="source",
            anchor_xy_m=bundle_slot[:2, 3].tolist(),
            refined_xy_m=refined_tray_shift[:2, 3].tolist(),
            correction_xy_m=mock.ANY,
            anchor_measured=False,
        )


class PickFailureRecoveryTest(unittest.TestCase):
    """Restore only the failed pick approach instead of parking."""

    def test_failed_approach_never_opens_or_retries_an_unreached_pose(
        self,
    ) -> None:
        """Replay the failure on the first checked move toward usb_3."""
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = plant_config(Plant())["online_backend"]
        backend.source_pickup_pose = None
        backend.selected = live_scene.Usb("usb_3", (0, 3), "source", np.eye(4))
        backend._observe = mock.Mock(
            return_value=mock.Mock(objects={"usb_3": backend.selected})
        )
        backend._stabilized_pickup_pose = mock.Mock(return_value=np.eye(4))
        backend._grasp_target = mock.Mock(return_value=np.eye(4))
        backend._pick_above = mock.Mock(return_value=pose(-0.186, -0.02, 0.189))
        backend._transit = mock.Mock()
        backend._record = mock.Mock()
        backend._gripper = mock.Mock()
        backend._recover_failed_pick = mock.Mock()
        backend._move = mock.Mock(
            side_effect=RuntimeError("source_arm checked joint move timed out")
        )
        with self.assertRaisesRegex(RuntimeError, "joint move timed out"):
            backend._pick("source_arm", "source")
        backend._move.assert_called_once()
        backend._gripper.assert_not_called()
        backend._recover_failed_pick.assert_not_called()

    def test_slow_retreat_executes_the_checked_plan(self) -> None:
        """Keep the checked joint path for a large wrist rotation."""
        backend = object.__new__(online_backend.OnlineBackend)
        backend.arms = {role: mock.Mock() for role in live_motion.ROLES}
        backend.planner = mock.Mock()
        plan = backend.planner.plan.return_value
        plan.joints_rad = np.zeros((67, 7))
        plan.command_indices = (1, 2)
        backend.observation = mock.Mock(fixtures={})
        backend._parked = mock.Mock(return_value=True)
        backend._record = mock.Mock()
        backend._gripper = mock.Mock()
        backend.motion = mock.Mock()
        target = live_scene.pose_matrix((-0.186, -0.02, 0.189, 3.14, 0, -0.901))
        backend._recover_failed_pick(
            "source_arm",
            recovery_pose=target,
            original_error=live_motion.GripperConfirmationError("empty"),
        )
        self.assertFalse(
            backend.planner.plan.call_args.kwargs["smooth_transit"]
        )
        backend.motion.execute_plan.assert_called_once_with(
            plan, time_scale=4.0
        )
        backend.motion.move.assert_not_called()

    def test_failed_retreat_preserves_the_initial_gripper_error(self) -> None:
        """Abort a failed local recovery instead of retrying from contact."""
        backend = object.__new__(online_backend.OnlineBackend)
        backend._record = mock.Mock()
        backend._gripper = mock.Mock()
        backend._move = mock.Mock(
            side_effect=ValueError("collision online_usb_0 / carrier")
        )
        backend.motion = mock.Mock()
        original = RuntimeError("gripper feedback did not confirm the action")

        with self.assertRaisesRegex(
            RuntimeError,
            "original error: gripper feedback.*recovery errors: retreat:",
        ) as captured:
            backend._recover_failed_pick(
                "source_arm",
                recovery_pose=pose(-0.225, 0, 0.16),
                original_error=original,
            )

        self.assertIs(captured.exception.__cause__, original)
        self.assertEqual(backend._move.call_count, 1)
        backend.motion.end_grasp_motion.assert_called_once_with("source_arm")
        self.assertEqual(
            backend._record.call_args.kwargs["original_error"], str(original)
        )

    def test_failure_opens_jaw_and_retreats_to_current_approach(self) -> None:
        """Keep the completed upstream work and recover locally."""
        backend = object.__new__(online_backend.OnlineBackend)
        backend._record = mock.Mock()
        backend._gripper = mock.Mock()
        backend._move = mock.Mock()
        motion = mock.Mock()
        backend.motion = motion
        recovery = pose(-0.225, 0.0, 0.06)

        backend._recover_failed_pick(
            "source_arm",
            recovery_pose=recovery,
            original_error=RuntimeError("feedback did not confirm"),
        )

        backend._gripper.assert_called_once_with(
            "source_arm", opening=True
        )
        backend._move.assert_called_once_with(
            "source_arm",
            recovery,
            time_scale=4.0,
        )
        motion.begin_grasp_motion.assert_called_once_with("source_arm")
        motion.end_grasp_motion.assert_called_once_with("source_arm")
        backend._record.assert_called_once_with(
            "pick_failure_local_recovery",
            role="source_arm",
            retained_stage="pick_approach",
            original_error="feedback did not confirm",
            recovery_errors=[],
            T_world_tcp=recovery.tolist(),
        )


class DiscreteGripperTest(unittest.TestCase):
    """Exercise endpoint commands without simulation angle interpolation."""

    def test_failed_gripper_feedback_is_recorded_before_recovery(self) -> None:
        """Keep the initial action failure in the run's evidence stream."""
        backend = object.__new__(online_backend.OnlineBackend)
        backend.config = plant_config(Plant())
        backend._record = mock.Mock()
        motion = mock.Mock()
        motion.gripper.side_effect = RuntimeError("last_feedback=0")
        backend._motion = mock.Mock(return_value=motion)

        with self.assertRaisesRegex(RuntimeError, "last_feedback=0"):
            backend._gripper("source_arm", opening=False)

        backend._record.assert_called_with(
            "gripper_feedback_failure",
            role="source_arm",
            action="close",
            command=backend.config["arms"]["source_arm"][
                "gripper_close_command"
            ],
            error="last_feedback=0",
        )

    def test_backend_uses_each_arms_endpoints_for_every_policy_angle(
        self,
    ) -> None:
        """Keep action commands fixed across the full simulation angle range."""
        config = plant_config(Plant())
        config["arms"]["destination_arm"].update(
            gripper_open_command=86, gripper_close_command=2
        )
        backend = object.__new__(online_backend.OnlineBackend)
        backend.config = config
        backend._record = mock.Mock()
        motion = mock.Mock()
        backend._motion = mock.Mock(return_value=motion)
        for angle in skill_policy.BOUNDS["gripper_close_rad"]:
            backend.policy = skill_policy.SkillPolicy(gripper_close_rad=angle)
            for role in live_motion.ROLES:
                self.assertNotIn(
                    "gripper_policy_map", config["online_backend"]["arms"][role]
                )
                for opening in (True, False):
                    with self.subTest(angle=angle, role=role, opening=opening):
                        backend._gripper(role, opening=opening)
                        command = config["arms"][role][
                            "gripper_open_command"
                            if opening
                            else "gripper_close_command"
                        ]
                        motion.gripper.assert_called_with(
                            role, command, opening=opening
                        )
                        backend._record.assert_called_with(
                            "gripper",
                            role=role,
                            mode="open_close",
                            action="open" if opening else "close",
                            command=command,
                            opening=opening,
                        )
        self.assertEqual(motion.gripper.call_count, 8)

    def test_invalid_endpoints_or_mode_open_no_devices(self) -> None:
        """Reject malformed commands and equal endpoints before connecting."""
        for field, value in (
            ("gripper_open_command", True),
            ("gripper_close_command", 1.5),
            ("gripper_close_command", 0),
            ("gripper_open_command", 1001),
            ("gripper_close_command", 85),
            ("gripper_mode", "angle"),
            ("gripper_mode", None),
        ):
            with self.subTest(field=field, value=value):
                config = plant_config(Plant())
                target = (
                    config["online_backend"]["arms"]
                    if field == "gripper_mode"
                    else config["arms"]
                )
                target["source_arm"][field] = value
                gaps = real_runtime.validate_hardware(
                    config, commissioning=True
                )
                self.assertTrue(any(field in gap for gap in gaps), gaps)
                factory = mock.Mock(side_effect=AssertionError("Device opened"))
                with self.assertRaises(ValueError):
                    online_backend.OnlineBackend(
                        config,
                        skill_policy.SkillPolicy(),
                        Path("/unused"),
                        arm_factory=factory,
                        camera_factory=factory,
                    )
                factory.assert_not_called()

    def test_feedback_confirmation_and_timeout_remain_required(self) -> None:
        """Require stable measured feedback for both discrete endpoints."""
        for opening in (True, False):
            for confirmed in (True, False):
                with self.subTest(opening=opening, confirmed=confirmed):
                    clock = Clock()
                    config = plant_config(Plant())
                    motion = object.__new__(live_motion.MotionController)
                    motion.config = config
                    motion.settings = config["online_backend"]["motion"]
                    motion.settings["gripper_timeout_s"] = 0.5
                    arm = mock.Mock()
                    arm.set_gripper.return_value = 0
                    arm.force.return_value = realman.ArmForce(
                        None,
                        None,
                        (0.0,) * 6,
                        None,
                    )
                    feedback = (85 if opening else 20) if confirmed else 50
                    arm.state.return_value.gripper = feedback
                    motion.arms = {"source_arm": arm}
                    motion._bias = {"source_arm": np.zeros(6)}
                    motion._load_lock = mock.MagicMock()
                    motion._load_action_role = None
                    motion._load_reference = {
                        "source_arm": np.zeros(6),
                        "destination_arm": np.zeros(6),
                    }
                    motion.check = mock.Mock()
                    motion.stop = mock.Mock()
                    motion.wait = clock.advance
                    command = live_motion.gripper_command(
                        config, "source_arm", opening=opening
                    )
                    with mock.patch.object(live_motion, "time", clock):
                        if confirmed:
                            motion.gripper(
                                "source_arm", command, opening=opening
                            )
                            self.assertGreaterEqual(
                                clock.monotonic() - 100, 0.2
                            )
                            motion.stop.assert_not_called()
                        else:
                            with self.assertRaisesRegex(
                                RuntimeError,
                                r"feedback did not confirm.*"
                                r"last_feedback=50, observed=50\.\.50",
                            ):
                                motion.gripper(
                                    "source_arm", command, opening=opening
                                )
                            motion.stop.assert_called_once()
                    arm.set_gripper.assert_called_once_with(
                        command, block=False, timeout=1.0
                    )

    def test_rm_plus_open_state_confirms_the_open_endpoint(self) -> None:
        """Accept semantic RM Plus open feedback during startup recovery."""
        clock = Clock()
        config = plant_config(Plant())
        motion = object.__new__(live_motion.MotionController)
        motion.config = config
        motion.settings = config["online_backend"]["motion"]
        motion.settings["gripper_timeout_s"] = 0.5
        arm = mock.Mock()
        arm.set_gripper.return_value = 0
        arm.state.return_value.gripper = 256
        arm.state.return_value.gripper_source = (
            "rm_plus_state_info.pos[0]"
        )
        arm.state.return_value.gripper_motion_state = 2
        motion.arms = {"source_arm": arm}
        motion._bias = {"source_arm": np.zeros(6)}
        motion._load_lock = mock.MagicMock()
        motion._load_action_role = None
        motion._load_reference = {
            "source_arm": np.zeros(6),
            "destination_arm": np.zeros(6),
        }
        motion.check = mock.Mock()
        motion.stop = mock.Mock()
        motion.wait = clock.advance
        command = live_motion.gripper_command(
            config, "source_arm", opening=True
        )

        with mock.patch.object(live_motion, "time", clock):
            motion.gripper("source_arm", command, opening=True)

        motion.stop.assert_not_called()
        self.assertFalse(
            live_motion.gripper_endpoint_matches(
                arm.state.return_value,
                80,
                90,
                opening=False,
            )
        )
        for reading, expected in (
            (0, False),
            (1, False),
            (2, True),
            (20, True),
            (39, True),
            (40, False),
        ):
            state = realman.ArmState(
                (0.0, 0.0, 0.2, 0.0, 0.0, 0.0),
                (0.0,) * 7,
                reading,
                time.time(),
                gripper_source="rm_plus_state_info.pos[0]",
                gripper_motion_state=3,
            )
            with self.subTest(reading=reading):
                self.assertEqual(
                    live_motion.gripper_endpoint_matches(
                        state, 17, 19, opening=False
                    ),
                    expected,
                )

    def test_measured_endpoint_overrides_transient_vendor_false(self) -> None:
        """Accept a completed action when asynchronous SDK reporting lags."""
        clock = Clock()
        config = plant_config(Plant())
        motion = object.__new__(live_motion.MotionController)
        motion.config = config
        motion.settings = config["online_backend"]["motion"]
        motion.settings["gripper_timeout_s"] = 0.5
        arm = mock.Mock()
        arm.set_gripper.return_value = -1
        arm.force.return_value = realman.ArmForce(
            None,
            None,
            (0.0,) * 6,
            None,
        )
        arm.state.return_value.gripper = 83
        motion.arms = {"source_arm": arm}
        motion._bias = {"source_arm": np.zeros(6)}
        motion._load_lock = mock.MagicMock()
        motion._load_action_role = None
        motion._load_reference = {
            "source_arm": np.zeros(6),
            "destination_arm": np.zeros(6),
        }
        motion.check = mock.Mock()
        motion.stop = mock.Mock()
        motion.wait = clock.advance
        command = live_motion.gripper_command(
            config, "source_arm", opening=True
        )

        with mock.patch.object(live_motion, "time", clock):
            motion.gripper("source_arm", command, opening=True)

        motion.stop.assert_not_called()
        arm.set_gripper.assert_called_once_with(
            command, block=False, timeout=1.0
        )

    def test_grasp_envelope_survives_endpoint_confirmation(self) -> None:
        """Keep the lift envelope active after closing the carried object."""
        clock = Clock()
        config = plant_config(Plant())
        motion = object.__new__(live_motion.MotionController)
        motion.config = config
        motion.settings = config["online_backend"]["motion"]
        motion.settings["gripper_timeout_s"] = 0.5
        arm = mock.Mock()
        arm.set_gripper.return_value = 0
        arm.force.return_value = realman.ArmForce(
            None,
            None,
            (0.0,) * 6,
            None,
        )
        arm.state.return_value.gripper = 20
        motion.arms = {"source_arm": arm}
        motion._bias = {"source_arm": np.zeros(6)}
        motion._load_lock = threading.RLock()
        motion._load_action_role = "source_arm"
        motion._protection_role = None
        motion._protection_until = 0.0
        motion._load_reference = {
            "source_arm": np.zeros(6),
            "destination_arm": np.zeros(6),
        }
        motion.check = mock.Mock()
        motion.stop = mock.Mock()
        motion.wait = clock.advance
        command = live_motion.gripper_command(
            config, "source_arm", opening=False
        )

        with mock.patch.object(live_motion, "time", clock):
            motion.gripper("source_arm", command, opening=False)

        self.assertEqual(motion._load_action_role, "source_arm")
        motion.end_grasp_motion("source_arm")
        self.assertIsNone(motion._load_action_role)


class MonitorArm:
    """Provide actual monitor-thread feedback without a hardware SDK."""

    def __init__(self) -> None:
        """Start with an unloaded force sensor and an identity TCP."""
        self.wrench: tuple[float, ...] | None = (0.0,) * 6
        self.stops = 0
        self.moves = 0
        self.pose = (0.0,) * 6

    def force(self) -> realman.ArmForce:
        """Expose a work-frame sensor that tests can disconnect or overload."""
        return realman.ArmForce(None, None, self.wrench, None)

    def frame_transforms(self) -> dict[str, Any]:
        """Keep the actual active frame under the force monitor."""
        return {
            "tool": {"name": "zhixin", "pose": [0.0] * 6},
            "work": {"name": "World", "pose": [0.0] * 6},
        }

    def state(
        self, *, allow_current_protection: bool = False
    ) -> realman.ArmState:
        """Return a finite measured robot state."""
        del allow_current_protection
        return realman.ArmState(self.pose, (0.0,) * 7, 85, time.time())

    def stop(self) -> int:
        """Count independent stop requests to each physical arm."""
        self.stops += 1
        return 0

    def move_linear(self, target: tuple[float, ...], *, speed: int) -> int:
        """Record accepted line segments and immediate measured arrival."""
        del speed
        self.moves += 1
        self.pose = target
        return 0


class GripperMotionArm(MonitorArm):
    """Expose a configurable RM Plus gripper motion state."""

    def __init__(self, motion_state: int = 3) -> None:
        """Start with a normal gripper state."""
        super().__init__()
        self.motion_state = motion_state
        self.current_protection_allowed: bool | None = None

    def state(
        self, *, allow_current_protection: bool = False
    ) -> realman.ArmState:
        """Record whether the monitor permitted a transient state."""
        self.current_protection_allowed = allow_current_protection
        return realman.ArmState(
            self.pose,
            (0.0,) * 7,
            85,
            time.time(),
            gripper_motion_state=self.motion_state,
        )


@unittest.skip("General force protection was removed from the runtime")
class ForceMonitorTest(unittest.TestCase):
    """Exercise force failures during idle waits as well as bounded motion."""

    def vertical_motion(
        self,
    ) -> tuple[live_motion.MotionController, dict[str, MonitorArm]]:
        """Build a deterministic vertical monitor without a worker thread."""
        motion, arms, source = self.state_six_motion(confirming=False)
        source.motion_state = 3
        motion.settings["force_protection_axis"] = "world_z"
        motion.check = mock.Mock()
        return motion, arms

    def test_vertical_monitor_ignores_horizontal_force(self) -> None:
        """Ignore horizontal force while keeping both vertical signs bounded."""
        motion, arms = self.vertical_motion()
        for vertical in (9.0, -9.0):
            arms["source_arm"].wrench = (30, -40, vertical, 0, 0, 0)
            motion._poll()
        for vertical in (10.1, -10.1):
            with self.subTest(vertical=vertical):
                arms["source_arm"].wrench = (0, 0, vertical, 0, 0, 0)
                with self.assertRaisesRegex(RuntimeError, "exceeds limits"):
                    motion._poll()

    def test_vertical_monitor_accepts_25_n_delta_boundary(self) -> None:
        """Stop only outside the configured +/-25 N vertical delta band."""
        motion, arms = self.vertical_motion()
        motion.settings["force_limit_n"] = 25.0
        motion.settings["grasp_transient_force_limit_n"] = 25.0
        for vertical in (25.0, -25.0):
            arms["source_arm"].wrench = (40, -40, vertical, 0, 0, 0)
            motion._poll()
        for vertical in (25.001, -25.001):
            with self.subTest(vertical=vertical):
                arms["source_arm"].wrench = (0, 0, vertical, 0, 0, 0)
                with self.assertRaisesRegex(RuntimeError, "exceeds limits"):
                    motion._poll()

    def test_vertical_monitor_keeps_independent_torque_stop(self) -> None:
        """Retain the torque limit with no vertical force."""
        motion, arms = self.vertical_motion()
        arms["source_arm"].wrench = (20, 0, 0, 0, 1.1, 0)
        with self.assertRaisesRegex(RuntimeError, "exceeds limits"):
            motion._poll()

    def test_vertical_delta_removes_bias_and_held_load(self) -> None:
        """Apply the vertical limit after subtracting both load references."""
        motion, arms = self.vertical_motion()
        motion._bias["source_arm"] = np.array([0, 0, 30, 0, 0, 0])
        motion._load_reference["source_arm"] = np.array([0, 0, 5, 0, 0, 0])
        arms["source_arm"].wrench = (50, 0, 35.5, 0, 0, 0)
        motion._poll()
        np.testing.assert_allclose(
            motion.external_wrench("source_arm"), [50, 0, 0.5, 0, 0, 0]
        )
        arms["source_arm"].wrench = (0, 0, 24, 0, 0, 0)
        with self.assertRaisesRegex(RuntimeError, "exceeds limits"):
            motion._poll()

    def test_vertical_monitor_projects_a_tilted_base(self) -> None:
        """Use world vertical even when controller Z is horizontal."""
        motion, arms = self.vertical_motion()
        base = np.eye(4)
        base[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        motion.config["arms"]["source_arm"]["T_world_real_base"] = base.tolist()
        arms["source_arm"].wrench = (0, 0, 40, 0, 0, 0)
        motion._poll()
        np.testing.assert_allclose(
            motion.external_wrench("source_arm"), [40, 0, 0, 0, 0, 0]
        )
        arms["source_arm"].wrench = (11, 0, 0, 0, 0, 0)
        with self.assertRaisesRegex(RuntimeError, "exceeds limits"):
            motion._poll()

    def test_vertical_startup_and_rebase_ignore_horizontal_spread(self) -> None:
        """Allow lateral noise at startup and while measuring a fresh bias."""
        config = plant_config(Plant())
        config["online_backend"]["motion"]["force_protection_axis"] = "world_z"
        arms = {role: MonitorArm() for role in live_motion.ROLES}
        source = arms["source_arm"]
        readings = iter(
            [
                (0, 0, 30, 0, 0, 0),
                (20, 0, 30.1, 0, 0, 0),
                (-20, 0, 29.9, 0, 0, 0),
            ]
        )
        source.force = lambda: realman.ArmForce(
            None, None, next(readings, (0, 0, 30, 0, 0, 0)), None
        )
        with (
            mock.patch.object(live_motion.threading, "Thread"),
            mock.patch.object(live_motion.time, "sleep"),
        ):
            motion = live_motion.MotionController(arms, config)
        try:
            readings = iter(
                [
                    (20, 0, 30, 0, 0, 0),
                    (-20, 0, 30, 0, 0, 0),
                    (10, 0, 30, 0, 0, 0),
                    (-10, 0, 30, 0, 0, 0),
                ]
            )
            source.force = lambda: realman.ArmForce(
                None, None, next(readings), None
            )
            motion.wait = mock.Mock()
            motion.rebase_force("source_arm")
            np.testing.assert_allclose(
                motion._bias["source_arm"], [0, 0, 30, 0, 0, 0]
            )
        finally:
            motion.close()

    def test_vertical_startup_rejects_both_vertical_signs(self) -> None:
        """Reject startup vertical changes even with a nonzero sensor bias."""
        for vertical in (36.0, 24.0):
            with self.subTest(vertical=vertical):
                config = plant_config(Plant())
                settings = config["online_backend"]["motion"]
                settings["force_protection_axis"] = "world_z"
                arms = {role: MonitorArm() for role in live_motion.ROLES}
                readings = iter(
                    [
                        (0, 0, 30, 0, 0, 0),
                        (0, 0, vertical, 0, 0, 0),
                    ]
                )
                arms["source_arm"].force = lambda: realman.ArmForce(
                    None, None, next(readings), None
                )
                with mock.patch.object(live_motion.time, "sleep"):
                    with self.assertRaisesRegex(RuntimeError, "bias changed"):
                        live_motion.MotionController(arms, config)
                self.assertTrue(all(arm.stops for arm in arms.values()))

    def test_bundle_insertion_receives_world_force_and_vertical_limit(
        self,
    ) -> None:
        """Forward the selected force policy and rotate insertion feedback."""
        motion, _ = self.vertical_motion()
        base = np.eye(4)
        base[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        motion.config["arms"]["source_arm"]["T_world_real_base"] = base.tolist()
        motion.world_tcp = mock.Mock(return_value=pose(0, 0, 0.006))
        motion._inside = mock.Mock()
        motion._force = mock.Mock(
            return_value=np.array([2, 0, 20, 0, 0, 0], dtype=float)
        )
        controller = mock.Mock()
        controller.observe.side_effect = RuntimeError("offline insertion probe")
        with mock.patch.object(
            live_motion.bundle_slide, "Controller", return_value=controller
        ) as factory:
            with self.assertRaisesRegex(
                RuntimeError, "offline insertion probe"
            ):
                motion.bundle_insert(
                    "source_arm",
                    pose(0, 0, -0.01),
                    np.array([0.0, 0.0, 1.0]),
                    0.01,
                    bundle_slide.Settings(),
                    0.006,
                )
        self.assertEqual(factory.call_args.kwargs["vertical_force_limit_n"], 10)
        np.testing.assert_allclose(
            controller.observe.call_args.args[1], [20, 0, -2, 0, 0, 0]
        )

    def test_vertical_watchdog_stops_both_arms(self) -> None:
        """Exercise the real monitor thread after a vertical delta overload."""
        config = plant_config(Plant())
        config["online_backend"]["motion"]["force_protection_axis"] = "world_z"
        arms = {role: MonitorArm() for role in live_motion.ROLES}
        motion = live_motion.MotionController(arms, config)
        try:
            motion.end_startup_motion()
            arms["source_arm"].wrench = (30, -40, -11, 0, 0, 0)
            deadline = time.monotonic() + 1.0
            while not all(arm.stops for arm in arms.values()):
                if time.monotonic() >= deadline:
                    self.fail("Vertical force watchdog did not stop both arms")
                time.sleep(0.01)
            with self.assertRaisesRegex(RuntimeError, "exceeds limits"):
                motion.check()
        finally:
            motion.close()

    def test_unknown_force_axis_is_rejected_offline(self) -> None:
        """Reject misspelled force policies before opening a controller."""
        config = plant_config(Plant())
        config["online_backend"]["motion"]["force_protection_axis"] = "z"
        self.assertIn(
            "online_backend.motion.force_protection_axis is invalid",
            live_motion.validate_settings(config),
        )

    def test_25_n_force_limit_is_only_valid_for_world_z(self) -> None:
        """Keep the larger force envelope scoped to vertical deltas."""
        config = plant_config(Plant())
        settings = config["online_backend"]["motion"]
        settings["force_limit_n"] = 25.0
        settings["grasp_transient_force_limit_n"] = 25.0
        settings["force_protection_axis"] = "resultant"
        self.assertIn(
            "online_backend.motion.force_limit_n is invalid",
            live_motion.validate_settings(config),
        )
        settings["force_protection_axis"] = "world_z"
        self.assertNotIn(
            "online_backend.motion.force_limit_n is invalid",
            live_motion.validate_settings(config),
        )

    def test_vertical_recovery_uses_the_same_compensated_load(self) -> None:
        """Ignore lateral changes but reject increased vertical retreat load."""
        motion, arms = self.vertical_motion()
        motion._fault = "source_arm external wrench exceeds limits"
        motion._fault_lock = threading.Lock()
        motion._thread = None
        motion._recovery_load = {}
        motion._bias["source_arm"] = np.array([0, 0, 30, 0, 0, 0])
        motion._load_reference["source_arm"] = np.array([0, 0, 5, 0, 0, 0])
        arms["source_arm"].wrench = (20, 0, 47, 0, 0, 0)
        with mock.patch.object(live_motion.threading, "Thread"):
            motion.begin_local_recovery("source_arm", RuntimeError("contact"))
        self.assertEqual(motion._recovery_load["source_arm"], (12.0, 0.0))
        arms["source_arm"].wrench = (40, 0, 47, 0, 0, 0)
        motion._poll()
        arms["source_arm"].wrench = (0, 0, 48.1, 0, 0, 0)
        with self.assertRaisesRegex(RuntimeError, "recovery"):
            motion._poll()

    def state_six_motion(
        self, *, confirming: bool
    ) -> tuple[
        live_motion.MotionController,
        dict[str, MonitorArm],
        GripperMotionArm,
    ]:
        """Create one source-arm gripper state without opening hardware."""
        config = plant_config(Plant())
        source = GripperMotionArm(6)
        arms = {"source_arm": source, "destination_arm": MonitorArm()}
        motion = object.__new__(live_motion.MotionController)
        motion.arms = arms
        motion.config = config
        motion.settings = config["online_backend"]["motion"]
        motion._bias = {role: np.zeros(6) for role in live_motion.ROLES}
        motion._load_lock = __import__("threading").RLock()
        motion._load_action_role = "source_arm" if confirming else None
        motion._protection_role = (
            "source_arm" if confirming else None
        )
        motion._protection_until = 0.0
        motion._load_reference = {
            role: np.zeros(6) for role in live_motion.ROLES
        }
        motion._last_poll = 0.0
        return motion, arms, source

    def test_grasp_reaction_is_rebased_after_endpoint_confirmation(
        self,
    ) -> None:
        """Keep normal collision limits while removing confirmed jaw load."""
        config = plant_config(Plant())
        config["online_backend"]["motion"].update(
            grasp_transient_force_limit_n=15.0,
            grasp_transient_torque_limit_nm=3.0,
        )
        arms = {role: MonitorArm() for role in live_motion.ROLES}
        motion = object.__new__(live_motion.MotionController)
        motion.arms = arms
        motion.config = config
        motion.settings = config["online_backend"]["motion"]
        motion._bias = {role: np.zeros(6) for role in live_motion.ROLES}
        motion._load_lock = mock.MagicMock()
        motion._load_action_role = "source_arm"
        motion._protection_role = None
        motion._protection_until = 0.0
        motion._load_reference = {
            role: np.zeros(6) for role in live_motion.ROLES
        }
        motion._last_poll = 0.0
        arms["source_arm"].wrench = (8.5, 0, 0, 0, 1.5, 0)

        motion._poll()

        motion._load_reference["source_arm"] = np.asarray(
            arms["source_arm"].wrench
        )
        motion._load_action_role = None
        motion._poll()

        motion._load_action_role = "source_arm"
        motion._load_reference["source_arm"] = np.zeros(6)
        arms["source_arm"].wrench = (16.0, 0, 0, 0, 0, 0)
        with self.assertRaisesRegex(RuntimeError, "exceeds limits"):
            motion._poll()

    def test_grasp_motion_window_restores_normal_limits(self) -> None:
        """Use the grasp envelope only while a bounded lift is active."""
        config = plant_config(Plant())
        config["online_backend"]["motion"].update(
            grasp_transient_force_limit_n=15.0,
            grasp_transient_torque_limit_nm=3.0,
        )
        arms = {role: MonitorArm() for role in live_motion.ROLES}
        motion = object.__new__(live_motion.MotionController)
        motion.arms = arms
        motion.config = config
        motion.settings = config["online_backend"]["motion"]
        motion._bias = {role: np.zeros(6) for role in live_motion.ROLES}
        motion._load_lock = mock.MagicMock()
        motion._load_action_role = None
        motion._protection_role = None
        motion._protection_until = 0.0
        motion._load_reference = {
            role: np.zeros(6) for role in live_motion.ROLES
        }
        motion._last_poll = 0.0
        motion.check = mock.Mock()
        arms["source_arm"].wrench = (8.5, 0, 0, 0, 1.5, 0)

        motion.begin_grasp_motion("source_arm")
        motion._poll()
        motion.end_grasp_motion("source_arm")
        with self.assertRaisesRegex(RuntimeError, "exceeds limits"):
            motion._poll()

    def test_startup_window_covers_contact_before_local_retreat(self) -> None:
        """Allow a measured startup contact until recovery is complete."""
        config = plant_config(Plant())
        config["online_backend"]["motion"].update(
            grasp_transient_force_limit_n=15.0,
            grasp_transient_torque_limit_nm=3.0,
        )
        arms = {role: MonitorArm() for role in live_motion.ROLES}
        motion = object.__new__(live_motion.MotionController)
        motion.arms = arms
        motion.config = config
        motion.settings = config["online_backend"]["motion"]
        motion._bias = {role: np.zeros(6) for role in live_motion.ROLES}
        motion._fault = None
        motion._fault_lock = threading.Lock()
        motion._closed = threading.Event()
        motion._load_lock = mock.MagicMock()
        motion._load_action_role = None
        motion._startup_transient = True
        motion._protection_role = None
        motion._protection_until = 0.0
        motion._load_reference = {
            role: np.zeros(6) for role in live_motion.ROLES
        }
        motion._last_poll = time.monotonic()
        arms["source_arm"].wrench = (7.4, 0, 0, 0, 1.36, 0)

        motion._poll()
        motion.end_startup_motion()
        with self.assertRaisesRegex(RuntimeError, "exceeds limits"):
            motion._poll()

    def test_wrench_stop_arms_a_bounded_recovery_monitor(self) -> None:
        """Permit local retreat while rejecting a further contact increase."""
        config = plant_config(Plant())
        arms = {role: MonitorArm() for role in live_motion.ROLES}
        motion = object.__new__(live_motion.MotionController)
        motion.arms = arms
        motion.config = config
        motion.settings = config["online_backend"]["motion"]
        motion._bias = {role: np.zeros(6) for role in live_motion.ROLES}
        motion._fault = (
            "RuntimeError: source_arm external wrench exceeds limits"
        )
        motion._fault_lock = threading.Lock()
        motion._thread = mock.Mock()
        motion._load_lock = threading.RLock()
        motion._recovery_load = {}
        motion._load_action_role = "source_arm"
        motion._load_reference = {
            role: np.zeros(6) for role in live_motion.ROLES
        }
        motion._protection_role = None
        motion._protection_until = 0.0
        motion._last_poll = time.monotonic()
        monitor = mock.Mock()
        arms["source_arm"].wrench = (20.0, 0, 0, 0, 0, 0)

        with mock.patch.object(
            live_motion.threading, "Thread", return_value=monitor
        ):
            recovery = motion.begin_local_recovery(
                "source_arm", RuntimeError("contact")
            )

        self.assertTrue(recovery)
        self.assertIsNone(motion._fault)
        self.assertEqual(
            motion._recovery_load["source_arm"], (20.0, 0.0)
        )
        monitor.start.assert_called_once_with()
        motion._poll()
        arms["source_arm"].wrench = (22.0, 0, 0, 0, 0, 0)
        with self.assertRaisesRegex(RuntimeError, "recovery"):
            motion._poll()

    def test_transient_missing_force_sample_is_retried(self) -> None:
        """Ignore one vendor read failure only after a fresh valid sample."""
        motion = object.__new__(live_motion.MotionController)
        arm = mock.Mock()
        arm.force.side_effect = [
            realman.ArmForce(None, None, None, None),
            realman.ArmForce(
                None, None, (1.0, 2.0, 3.0, 0.1, 0.2, 0.3), None
            ),
        ]
        motion.arms = {"source_arm": arm}

        with mock.patch.object(live_motion.time, "sleep") as sleep:
            result = motion._force("source_arm")

        np.testing.assert_allclose(
            result, (1.0, 2.0, 3.0, 0.1, 0.2, 0.3)
        )
        self.assertEqual(arm.force.call_count, 2)
        sleep.assert_called_once_with(live_motion.FORCE_READ_RETRY_S)

    def test_sensor_loss_recovery_allows_only_the_positional_retreat(
        self,
    ) -> None:
        """Keep state monitoring active while force data is temporarily lost."""
        config = plant_config(Plant())
        arms = {role: MonitorArm() for role in live_motion.ROLES}
        motion = object.__new__(live_motion.MotionController)
        motion.arms = arms
        motion.config = config
        motion.settings = config["online_backend"]["motion"]
        motion._bias = {role: np.zeros(6) for role in live_motion.ROLES}
        motion._fault = (
            "RuntimeError: source_arm compensated force data is unavailable"
        )
        motion._fault_lock = threading.Lock()
        motion._thread = mock.Mock()
        motion._load_lock = threading.RLock()
        motion._recovery_load = {}
        motion._sensor_loss_recovery = set()
        motion._load_action_role = "source_arm"
        motion._startup_transient = False
        motion._load_reference = {
            role: np.zeros(6) for role in live_motion.ROLES
        }
        motion._protection_role = None
        motion._protection_until = 0.0
        motion._last_poll = time.monotonic()
        monitor = mock.Mock()
        arms["source_arm"].wrench = None

        with (
            mock.patch.object(
                live_motion.threading, "Thread", return_value=monitor
            ),
            mock.patch.object(live_motion, "FORCE_READ_ATTEMPTS", 1),
        ):
            recovery = motion.begin_local_recovery(
                "source_arm",
                RuntimeError("compensated force data is unavailable"),
            )
            motion._poll()

        self.assertTrue(recovery)
        self.assertIsNone(motion._fault)
        self.assertIn("source_arm", motion._sensor_loss_recovery)
        monitor.start.assert_called_once_with()

    def test_gripper_protection_has_a_bounded_post_action_grace(self) -> None:
        """Allow settling without hiding a persistent gripper fault."""
        config = plant_config(Plant())
        arms = {role: MonitorArm() for role in live_motion.ROLES}
        motion = object.__new__(live_motion.MotionController)
        motion.arms = arms
        motion.config = config
        motion.settings = config["online_backend"]["motion"]
        motion._bias = {role: np.zeros(6) for role in live_motion.ROLES}
        motion._load_lock = mock.MagicMock()
        motion._load_action_role = None
        motion._protection_role = "source_arm"
        motion._protection_until = time.monotonic() + 0.5
        motion._load_reference = {
            role: np.zeros(6) for role in live_motion.ROLES
        }
        motion._last_poll = 0.0

        def state(*, allow_current_protection: bool) -> realman.ArmState:
            if not allow_current_protection:
                raise RuntimeError("device fault")
            return realman.ArmState(
                (0.0,) * 6, (0.0,) * 7, 85, time.time()
            )

        arms["source_arm"].state = state
        motion._poll()
        motion._protection_until = 0.0
        with self.assertRaisesRegex(RuntimeError, "device fault"):
            motion._poll()

    def test_clean_gripper_state_six_recovers_during_confirmation(
        self,
    ) -> None:
        """Tolerate a short action state and reset after a normal sample."""
        motion, _, source = self.state_six_motion(confirming=True)
        with mock.patch.object(live_motion.time, "monotonic", return_value=1.0):
            motion._poll()
            with mock.patch.object(
                live_motion.time, "monotonic", return_value=1.9
            ):
                motion._poll()
            source.motion_state = 3
            with mock.patch.object(
                live_motion.time, "monotonic", return_value=2.0
            ):
                motion._poll()
            source.motion_state = 6
            with mock.patch.object(
                live_motion.time, "monotonic", return_value=3.0
            ):
                motion._poll()
            with mock.patch.object(
                live_motion.time, "monotonic", return_value=3.9
            ):
                motion._poll()

        self.assertTrue(source.current_protection_allowed)
        self.assertEqual(motion._gripper_transient_since["source_arm"], 3.0)

    def test_persistent_gripper_state_six_stops_both_arms(self) -> None:
        """Reject a clean-looking action state after the bounded interval."""
        motion, arms, _ = self.state_six_motion(confirming=True)
        motion._gripper_transient_since = {
            "source_arm": 1.0,
            "destination_arm": None,
        }
        with mock.patch.object(
            live_motion.time, "monotonic", return_value=2.01
        ):
            with self.assertRaisesRegex(RuntimeError, "persisted for 1.010 s"):
                motion._poll()
        motion.stop()

        self.assertEqual(arms["source_arm"].stops, 1)
        self.assertEqual(arms["destination_arm"].stops, 1)

    def test_gripper_state_six_outside_confirmation_is_rejected(
        self,
    ) -> None:
        """Never accept a gripper action fault without an active command."""
        motion, _, source = self.state_six_motion(confirming=False)
        with mock.patch.object(live_motion.time, "monotonic", return_value=1.0):
            with self.assertRaisesRegex(RuntimeError, "outside"):
                motion._poll()

        self.assertFalse(source.current_protection_allowed)

    def test_disconnect_nan_and_overload_stop_both_arms(self) -> None:
        """Keep stopping independently of graph or vision progress."""
        for wrench in (None, (float("nan"),) * 6, (11.0, 0, 0, 0, 0, 0)):
            arms = {role: MonitorArm() for role in live_motion.ROLES}
            motion = live_motion.MotionController(arms, plant_config(Plant()))
            try:
                arms["source_arm"].wrench = wrench
                deadline = time.monotonic() + 1
                while not all(arm.stops for arm in arms.values()):
                    if time.monotonic() >= deadline:
                        self.fail("The force monitor did not stop both arms")
                    time.sleep(0.01)
                with self.assertRaises(RuntimeError):
                    motion.check()
            finally:
                motion.close()

    def test_constant_startup_load_is_removed_by_force_bias(self) -> None:
        """Treat a stable startup load as bias instead of an absolute fault."""
        arms = {role: MonitorArm() for role in live_motion.ROLES}
        arms["source_arm"].wrench = (5.0, 0, 0, 0, 0, 0)
        motion = live_motion.MotionController(arms, plant_config(Plant()))
        try:
            np.testing.assert_allclose(
                motion._bias["source_arm"],
                [5.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            )
        finally:
            motion.close()

    def test_force_rebase_removes_orientation_dependent_offset(self) -> None:
        """Use the settled approach pose as the new relative-force zero."""
        arms = {role: MonitorArm() for role in live_motion.ROLES}
        motion = object.__new__(live_motion.MotionController)
        motion.arms = arms
        motion.config = plant_config(Plant())
        motion.settings = motion.config["online_backend"]["motion"]
        motion._bias = {role: np.zeros(6) for role in live_motion.ROLES}
        motion._load_lock = mock.MagicMock()
        motion._load_action_role = None
        motion._load_reference = {
            role: np.zeros(6) for role in live_motion.ROLES
        }
        motion._protection_role = None
        motion._protection_until = 0.0
        motion._last_poll = 0.0
        motion.check = mock.Mock()
        motion.stop = mock.Mock()
        motion.wait = mock.Mock()
        arms["source_arm"].wrench = (
            0.0,
            0.0,
            40.0,
            0.0,
            0.0,
            0.0,
        )

        bias = motion.rebase_force("source_arm")

        np.testing.assert_allclose(bias, arms["source_arm"].wrench)
        np.testing.assert_allclose(
            motion._bias["source_arm"], arms["source_arm"].wrench
        )
        arms["source_arm"].wrench = (
            0.0,
            0.0,
            40.1,
            0.0,
            0.0,
            0.0,
        )
        motion._poll()
        motion.stop.assert_not_called()

    def test_force_rebase_waits_for_a_stable_window(self) -> None:
        """Ignore oscillation while retaining the bounded spread gate."""
        arms = {role: MonitorArm() for role in live_motion.ROLES}
        motion = object.__new__(live_motion.MotionController)
        motion.arms = arms
        motion.config = plant_config(Plant())
        motion.settings = motion.config["online_backend"]["motion"]
        motion._bias = {role: np.zeros(6) for role in live_motion.ROLES}
        motion._load_lock = mock.MagicMock()
        motion._load_action_role = None
        motion._load_reference = {
            role: np.zeros(6) for role in live_motion.ROLES
        }
        motion._protection_role = None
        motion._protection_until = 0.0
        motion._last_poll = 0.0
        motion.check = mock.Mock()
        motion.stop = mock.Mock()
        motion.wait = mock.Mock()
        motion._force = mock.Mock(
            side_effect=[
                (40.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                (41.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                (40.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                (39.9, 0.0, 0.0, 0.0, 0.0, 0.0),
                (40.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                (40.1, 0.0, 0.0, 0.0, 0.0, 0.0),
            ]
        )

        bias = motion.rebase_force("source_arm")

        np.testing.assert_allclose(
            bias, (40.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        )
        self.assertEqual(motion._force.call_count, 6)
        motion.stop.assert_not_called()

    def test_startup_force_delta_exceeding_limit_is_rejected(self) -> None:
        """Refuse a startup force change beyond the relative threshold."""

        class StartupChangeArm(MonitorArm):
            """Return a changing startup wrench, then a stable final value."""

            def force(self) -> realman.ArmForce:
                if self.wrench_values:
                    self.wrench = self.wrench_values.pop(0)
                return super().force()

        arms = {role: MonitorArm() for role in live_motion.ROLES}
        source = StartupChangeArm()
        source.wrench = (0.0,) * 6
        source.wrench_values = [
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            (6.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        ]
        arms["source_arm"] = source
        with self.assertRaisesRegex(RuntimeError, "bias changed"):
            live_motion.MotionController(arms, plant_config(Plant()))
        self.assertTrue(all(arm.stops for arm in arms.values()))

    def test_target_outside_bounds_sends_no_motion(self) -> None:
        """Check accepted workspace bounds before commanding a trajectory."""
        arms = {role: MonitorArm() for role in live_motion.ROLES}
        motion = live_motion.MotionController(arms, plant_config(Plant()))
        try:
            with self.assertRaises(RuntimeError):
                motion.move("source_arm", pose(2, 0, 0))
            self.assertEqual(arms["source_arm"].moves, 0)
        finally:
            motion.close()

    def test_unchecked_large_cartesian_rotation_is_rejected(self) -> None:
        """Refuse an unreviewed recovery move that flips the TCP upside down."""
        arms = {role: MonitorArm() for role in live_motion.ROLES}
        motion = live_motion.MotionController(arms, plant_config(Plant()))
        target = np.diag([-1.0, -1.0, 1.0, 1.0])
        try:
            with self.assertRaisesRegex(
                RuntimeError, "requires a collision-checked path"
            ):
                motion.move("source_arm", target)
            self.assertEqual(arms["source_arm"].moves, 0)
        finally:
            motion.close()


class ForceUsageScopeTest(unittest.TestCase):
    """Keep force reads out of every stage except bundle insertion."""

    def test_output_withdrawal_requires_unloaded_grip(self) -> None:
        """Block motion if the USB remains wedged after force control stops."""
        role = "destination_arm"
        motion = object.__new__(live_motion.MotionController)
        motion.config = plant_config(Plant())
        motion.settings = motion.config["online_backend"]["motion"]
        motion.config["online_backend"]["slide"] = {}
        motion.arms = {role: mock.Mock()}
        motion.plan_start_states = mock.Mock(
            return_value={role: mock.Mock(joints=np.zeros(7))}
        )
        motion._joint_tolerance_rad = mock.Mock(return_value=0.01)
        motion.wait = mock.Mock()
        motion.check = mock.Mock()
        motion.world_tcp = mock.Mock(return_value=np.eye(4))
        motion._insertion_wrench = mock.Mock()
        motion._inside = mock.Mock()
        motion._check_stationary_arm = mock.Mock()
        motion._tracking_pose = mock.Mock(
            return_value=(live_scene.pose_values(np.eye(4)), np.zeros(7))
        )
        motion.arms[role].move_joint.return_value = 0
        plan = registered_motion.Plan(
            role,
            np.zeros((2, 7)),
            (np.eye(4), np.eye(4)),
            {"source_arm": np.zeros(7)},
            2,
            "output_withdrawal",
        )
        for case in ("side", "normal", "moment", "grip", "drift"):
            with self.subTest(case=case):
                arm = motion.arms[role]
                arm.state.return_value.gripper = 85 if case == "grip" else 20
                wrench = np.zeros(6)
                if case == "side":
                    wrench[:2] = [-4.18, 2.36]
                elif case == "normal":
                    wrench[2] = 2.16
                elif case == "moment":
                    wrench[3:5] = [0.53, 0.86]
                elif case == "drift":
                    motion.world_tcp.return_value = pose(0.001, 0, 0)
                motion._insertion_wrench.return_value = wrench
                with self.assertRaisesRegex(
                    live_motion.CheckedMotionError, "Output withdrawal"
                ):
                    motion.execute_plan(plan)
                arm.move_joint.assert_not_called()
        motion.world_tcp.return_value = np.eye(4)
        motion.execute_plan(plan)
        motion.arms[role].move_joint.assert_called_once()
        lift = dataclasses.replace(
            plan, tcp_targets=(np.eye(4), pose(0, 0, 0.0005))
        )
        motion._tracking_pose.return_value = (
            live_scene.pose_values(pose(0.0003, 0, 0.0002)), np.zeros(7)
        )
        with self.assertRaisesRegex(
            live_motion.CheckedMotionError, "left checked path"
        ):
            motion.execute_plan(lift)
        motion._insertion_wrench.side_effect = [
            *[np.zeros(6) for _ in range(4)],
            np.array([1.0, 0, 0, 0, 0, 0]),
        ]
        with self.assertRaisesRegex(
            live_motion.CheckedMotionError, "still under load"
        ):
            motion.execute_plan(lift)

    def test_monitor_reports_j6_at_the_original_limit(self) -> None:
        """Accept a legal start near J6's limit but reject an overrun."""
        config = plant_config(Plant())
        role = "source_arm"
        limit = 127.99877143222591
        config["online_backend"]["arms"][role]["joint_limits_deg"] = [
            [-limit, limit] for _ in range(7)
        ]
        arms = {name: MonitorArm() for name in live_motion.ROLES}
        state = arms[role].state()
        arms[role].state = mock.Mock(
            side_effect=[
                dataclasses.replace(
                    state, joints=(0.0, 0.0, 0.0, 0.0, 0.0, angle, 0.0)
                )
                for angle in (127.996, limit, 128.0, -128.0, np.nan)
            ]
        )
        with mock.patch.object(live_motion.threading, "Thread"):
            motion = live_motion.MotionController(arms, config)
        try:
            motion._poll()
            for reading in ("128.000000", "-128.000000", "nan"):
                with self.assertRaisesRegex(
                    RuntimeError, f"source_arm.*J6={reading}.*127.998771"
                ):
                    motion._poll()
        finally:
            motion.close()

    def test_motion_controller_never_reads_force(self) -> None:
        """Start and poll arms without touching either force sensor."""
        config = plant_config(Plant())
        arms = {role: MonitorArm() for role in live_motion.ROLES}
        for arm in arms.values():
            arm.force = mock.Mock(side_effect=AssertionError("force read"))
        with mock.patch.object(live_motion.threading, "Thread"):
            motion = live_motion.MotionController(arms, config)
        try:
            motion._poll()
        finally:
            motion.close()
        for arm in arms.values():
            arm.force.assert_not_called()

    def test_bundle_force_baseline_is_an_explicit_bundle_entry(self) -> None:
        """Read force only when the bundle insertion entry is invoked."""
        config = plant_config(Plant())
        arms = {role: MonitorArm() for role in live_motion.ROLES}
        arms["source_arm"].wrench = (1.0, 2.0, 30.0, 4.0, 5.0, 6.0)
        with mock.patch.object(live_motion.threading, "Thread"):
            motion = live_motion.MotionController(arms, config)
        try:
            motion._begin_bundle_force("source_arm")
        finally:
            motion.close()
        np.testing.assert_allclose(
            motion._bias["source_arm"], [1.0, 2.0, 30.0, 4.0, 5.0, 6.0]
        )

    def test_bundle_requires_complete_force_feedback(self) -> None:
        """Reject bundle entry when the six-axis sensor has no complete frame."""
        config = plant_config(Plant())
        arms = {role: MonitorArm() for role in live_motion.ROLES}
        arms["source_arm"].wrench = None
        with mock.patch.object(live_motion.threading, "Thread"):
            motion = live_motion.MotionController(arms, config)
        try:
            with mock.patch.object(live_motion, "FORCE_READ_ATTEMPTS", 1):
                with self.assertRaisesRegex(
                    RuntimeError, "compensated force data is unavailable"
                ):
                    motion._begin_bundle_force("source_arm")
        finally:
            motion.close()

    def test_monitor_poll_throttles_frame_definition_queries(self) -> None:
        """Verify frames at startup and periodically instead of every poll."""
        config = plant_config(Plant())
        arms = {role: MonitorArm() for role in live_motion.ROLES}
        for arm in arms.values():
            arm.frame_transforms = mock.Mock(
                wraps=arm.frame_transforms
            )
        clock = [100.0]
        with (
            mock.patch.object(live_motion.threading, "Thread"),
            mock.patch.object(
                live_motion.time, "monotonic", side_effect=lambda: clock[0]
            ),
        ):
            motion = live_motion.MotionController(arms, config)
            try:
                for arm in arms.values():
                    self.assertEqual(arm.frame_transforms.call_count, 1)
                clock[0] += 0.1
                motion._poll()
                for arm in arms.values():
                    self.assertEqual(arm.frame_transforms.call_count, 1)
                clock[0] += live_motion.FRAME_VERIFY_PERIOD_S
                motion._poll()
                for arm in arms.values():
                    self.assertEqual(arm.frame_transforms.call_count, 2)
            finally:
                motion.close()


class ReadOnlyAndReplayTest(unittest.TestCase):
    """Protect read-only startup and legacy replay failure behavior."""

    def test_readonly_close_never_stops_and_commands_are_refused(self) -> None:
        """Disconnect a read connection without actuator calls."""
        arm = object.__new__(realman.RealManArm)
        arm.read_only = True
        arm._arm = mock.Mock()
        arm._lock = __import__("threading").RLock()
        for command in (
            lambda: arm.move_pose([0] * 6),
            lambda: arm.move_joint([0] * 7),
            lambda: arm.move_linear((0.0,) * 6, speed=10),
            lambda: arm.set_gripper(85),
            arm.stop,
        ):
            with self.assertRaises(PermissionError):
                command()
        arm.close()
        self.assertEqual(
            [call[0] for call in arm._arm.method_calls],
            ["rm_delete_robot_arm"],
        )

    def test_frame_transforms_retries_transient_sdk_errors(self) -> None:
        """Retry transient frame read timeouts and report final codes."""
        arm = object.__new__(realman.RealManArm)
        arm.ip = "192.168.0.18"
        arm._lock = __import__("threading").RLock()
        arm._arm = mock.Mock()
        tool = {"name": "zhixin", "pose": [0, 0, 0.21, 0, 0, 0]}
        work = {"name": "World", "pose": [0, 0, 0, 0, 0, 0]}
        arm._arm.rm_get_current_tool_frame.side_effect = [
            (-2, {}),
            (0, tool),
        ]
        arm._arm.rm_get_current_work_frame.return_value = (0, work)
        with mock.patch.object(realman.time, "sleep"):
            result = arm.frame_transforms()
        self.assertEqual(result, {"tool": tool, "work": work})
        self.assertEqual(arm._arm.rm_get_current_tool_frame.call_count, 2)
        arm._arm.rm_get_current_work_frame.assert_called_once_with()

        arm._arm.rm_get_current_tool_frame.side_effect = None
        arm._arm.rm_get_current_tool_frame.return_value = (0, tool)
        arm._arm.rm_get_current_work_frame.return_value = (-2, {})
        with (
            mock.patch.object(realman.time, "sleep"),
            self.assertRaisesRegex(
                RuntimeError,
                r"cannot read frame definitions \(tool=0, work=-2\)",
            ),
        ):
            arm.frame_transforms()

    def test_force_position_uses_bundle_sdk_parameters(self) -> None:
        """Send one bounded tool-axis force-position point."""
        arm = object.__new__(realman.RealManArm)
        arm.read_only = False
        arm._arm = mock.Mock()
        arm._arm.rm_force_position_move.return_value = 0
        arm._lock = __import__("threading").RLock()
        sdk = mock.Mock()
        params = {"flag": 1}
        sdk.rm_force_position_move_t.return_value = params

        with mock.patch.object(realman, "_sdk", return_value=sdk):
            code = arm.force_position_move(
                (0.1, 0.2, 0.3, 0.0, 1.2, -0.4),
                tool_z_force_n=8.0,
                z_speed_m_s=0.005,
                xy_control_mode=1,
                xy_speed_m_s=0.006,
            )

        self.assertEqual(code, 0)
        sdk.rm_force_position_move_t.assert_called_once_with(
            flag=1,
            pose=[0.1, 0.2, 0.3, 0.0, 1.2, -0.4],
            sensor=1,
            mode=1,
            follow=False,
            control_mode=[1, 1, 4, 3, 3, 3],
            desired_force=[0.0, 0.0, 8.0, 0.0, 0.0, 0.0],
            limit_vel=[0.006, 0.006, 0.005, 0.0, 0.0, 0.0],
        )
        arm._arm.rm_force_position_move.assert_called_once_with(params)

    def test_replay_completion_does_not_read_force(self) -> None:
        """Finish a completed replay without touching force sensors."""
        backend = object.__new__(real_backend.RealManBackend)
        backend.execute = True
        backend._single_complete = True
        backend._result = mock.Mock(return_value={"route": "complete"})
        arm = mock.Mock()
        arm.force.side_effect = AssertionError("force read")
        backend._arms = {"source_arm": arm}
        self.assertEqual(backend.perform("observe")["route"], "complete")
        arm.force.assert_not_called()

    def test_linear_move_uses_no_blending_or_queued_motion(self) -> None:
        """Use a nonblocking Cartesian primitive without queued commands."""
        arm = object.__new__(realman.RealManArm)
        arm.read_only = False
        arm._arm = mock.Mock()
        arm._lock = __import__("threading").RLock()
        arm._arm.rm_movel.return_value = 0
        self.assertEqual(arm.move_linear((0.0,) * 6, speed=10), 0)
        arm._arm.rm_movel.assert_called_once_with([0.0] * 6, 10, 0, 0, 0)

    def test_camera_rejects_duplicate_and_preserves_sensor_time(self) -> None:
        """Keep delayed or repeated captures from being relabeled fresh."""
        sensor = mock.Mock()
        sensor.get_frame_number.return_value = 1
        sensor.get_timestamp.return_value = 1000.0
        sensor.get_frame_timestamp_domain.return_value = "hardware_clock"
        sensor.get_data.return_value = np.zeros((8, 8, 3), dtype=np.uint8)
        depth = mock.Mock()
        depth.get_data.return_value = np.ones((8, 8), dtype=np.uint16)
        packet = mock.Mock()
        packet.get_color_frame.return_value = sensor
        packet.get_depth_frame.return_value = depth
        device = camera.RealSenseCamera("head", "test", align_to_color=True)
        device._pipeline = mock.Mock()
        device._pipeline.wait_for_frames.return_value = packet
        device._pipeline.poll_for_frames.return_value = None
        clock = mock.Mock()
        clock.time.return_value = 1000.0
        with mock.patch.object(camera, "time", clock):
            first = device.read()
            self.assertIsNotNone(first)
            self.assertIsNone(device.read())
            sensor.get_frame_number.return_value = 2
            sensor.get_timestamp.return_value = 1010.0
            clock.time.return_value = 1010.0
            second = device.read()
        self.assertAlmostEqual(second.timestamp - first.timestamp, 0.01)
        self.assertNotEqual(second.frame_id, first.frame_id)


class NativeDepthTest(unittest.TestCase):
    """Distinguish physical empty evidence from ambiguous or missing depth."""

    def test_occupancy_unknown_is_refused(self) -> None:
        """Require enough independent RGB-D foreground or known empty pixels."""
        source = object.__new__(scene_rgbd.RgbdSceneSource)
        source.settings = {
            "minimum_depth_fraction": 0.9,
            "empty_depth_tolerance_m": 0.003,
            "occupied_depth_threshold_m": 0.003,
            "empty_maximum_changed_pixels": 8,
            "occupied_minimum_pixels": 64,
        }
        source.empty_depth = np.ones((20, 20))
        empty, _ = source._occupancy(np.ones((20, 20)), [0, 0, 20, 20])
        self.assertFalse(empty)
        occupied = np.ones((20, 20))
        occupied[:10, :10] -= 0.01
        self.assertTrue(source._occupancy(occupied, [0, 0, 20, 20])[0])
        for count in (20, 0):
            depth = np.ones((20, 20))
            if count:
                depth.ravel()[:count] -= 0.01
            else:
                depth[:] = np.nan
            with self.subTest(count=count), self.assertRaises(ValueError):
                source._occupancy(depth, [0, 0, 20, 20])

    def test_native_inventory_measures_only_the_active_pose(self) -> None:
        """Build real scene records from depth masks and a checked CAD fit."""
        source = object.__new__(scene_rgbd.RgbdSceneSource)
        live_scene.SceneSource.__init__(source)
        source.settings = {
            "minimum_depth_fraction": 0.9,
            "empty_depth_tolerance_m": 0.003,
            "occupied_depth_threshold_m": 0.003,
            "empty_maximum_changed_pixels": 8,
            "occupied_minimum_pixels": 64,
            "reference_fixture_tolerance_m": 0.0005,
            "reference_fixture_tolerance_rad": 0.005,
            "initial_detector_usb_id": None,
            "fixtures": {},
        }
        source.config = {
            "online_backend": {"T_detector_usb_target": np.eye(4).tolist()}
        }
        source.reference_fixtures = {
            name: np.eye(4) for name in live_scene.FIXTURES
        }
        source._fixtures = mock.Mock(return_value=source.reference_fixtures)
        source._service_checked = True
        source.classifier = mock.Mock()
        source.classifier.classify.return_value = {
            "visible": True,
            "state": "off",
        }
        source._fit = mock.Mock(
            side_effect=lambda frame, depth, mask, expected, intrinsics: (
                expected
            )
        )
        source.empty_depth = np.ones((160, 300))
        depth = np.ones((160, 300), dtype=np.uint16) * 1000
        for name in ("source", "output"):
            entries = []
            for row in range(3):
                for column in range(4):
                    left = (20 if name == "source" else 160) + column * 20
                    top = 20 + row * 20
                    roi = [left, top, left + 10, top + 10]
                    entries.append(
                        {
                            "slot": [row, column],
                            "roi_xyxy": roi,
                            "T_fixture_usb_target": pose(
                                column * 0.03, row * 0.03, 1
                            ).tolist(),
                        }
                    )
                    if name == "source":
                        depth[top : top + 10, left : left + 10] = 990
            source.settings["fixtures"][name] = {"slots": entries}
        source.settings["fixtures"]["detector"] = {
            "roi_xyxy": [20, 110, 30, 120]
        }
        frame = camera.Frame(
            np.zeros((160, 300, 3), dtype=np.uint8),
            depth,
            time.time(),
            (100, 100, 150, 80),
            0.001,
            frame_id="head:1",
            depth_aligned_to_color=True,
        )
        intrinsics, distortion = source._intrinsics(frame)
        source.reference_intrinsics = intrinsics
        source.reference_distortion = distortion
        observation = source.observe(
            {"head": frame}, {"active_usb_id": "usb_5"}
        )
        self.assertEqual(len(observation.objects), 12)
        self.assertTrue(observation.objects["usb_5"].pose_measured)
        self.assertFalse(observation.objects["usb_0"].pose_measured)
        source._fit.assert_called_once()
        self.assertIsNone(observation.occupant("detector"))

    def test_marker_registration_requires_every_fixture(self) -> None:
        """Use actual OpenCV detection and reject a missing fixture marker."""
        import cv2  # noqa: PLC0415

        source = object.__new__(scene_rgbd.RgbdSceneSource)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        source.detector = cv2.aruco.ArucoDetector(dictionary)
        source.world_camera = np.eye(4)
        source.settings = {
            "marker_reprojection_limit_px": 1.0,
            "fixtures": {
                name: {
                    "marker_id": index,
                    "marker_size_m": 0.05,
                    "T_marker_fixture": np.eye(4).tolist(),
                }
                for index, name in enumerate(live_scene.FIXTURES)
            },
        }
        image = np.ones((200, 600), dtype=np.uint8) * 255
        for index in range(3):
            left = 30 + index * 190
            image[50:150, left : left + 100] = cv2.aruco.generateImageMarker(
                dictionary, index, 100
            )
        intrinsics = np.array([[500.0, 0, 300], [0, 500, 100], [0, 0, 1]])
        fixtures = source._fixtures(image, intrinsics, np.zeros(5))
        self.assertEqual(set(fixtures), set(live_scene.FIXTURES))
        for value in fixtures.values():
            live_scene.rigid(value)
        image[:, 400:] = 255
        with self.assertRaises(ValueError):
            source._fixtures(image, intrinsics, np.zeros(5))


class PerceptionTransportTest(unittest.TestCase):
    """Verify real perception packets and model/pose refusal behavior."""

    def frame(self) -> camera.Frame:
        """Build a current aligned capture without accessing a camera."""
        return camera.Frame(
            color=np.full((8, 8, 3), [1, 2, 3], dtype=np.uint8),
            depth=np.ones((8, 8), dtype=np.uint16) * 1000,
            timestamp=time.time(),
            color_intrinsics=(100, 100, 4, 4),
            depth_scale_m=0.001,
            frame_id="head:1",
            depth_aligned_to_color=True,
        )

    def test_http_observation_is_bound_to_supplied_capture(self) -> None:
        """Reject services that relabel the timestamp or camera frame."""
        for relabel in (False, True):
            source = live_scene.HttpSceneSource(
                {
                    "url": "http://127.0.0.1:1",
                    "maximum_age_s": 1,
                    "minimum_confidence": 0.9,
                    "timeout_s": 0.1,
                }
            )
            frame = self.frame()

            def reply(request: object, **kwargs: object) -> io.BytesIO:
                del kwargs
                with np.load(
                    io.BytesIO(request.data), allow_pickle=False
                ) as packet:
                    document = observation_document()
                    document["capture_id"] = str(packet["capture_id"].item())
                    document["frame_id"] = frame.frame_id
                    document["captured_at_unix_s"] = frame.timestamp - (
                        0.1 if relabel else 0
                    )
                return io.BytesIO(json.dumps(document).encode())

            with mock.patch.object(
                live_scene, "open_service", side_effect=reply
            ):
                if relabel:
                    with self.assertRaises(ValueError):
                        source.observe({"head": frame}, {})
                else:
                    result = source.observe({"head": frame}, {})
                    self.assertEqual(result.frame_id, frame.frame_id)

    def test_foundationpose_http_error_reports_service_detail(self) -> None:
        """Preserve the reason when an active pose request is refused."""
        source = object.__new__(scene_rgbd.RgbdSceneSource)
        source.settings = {
            "foundationpose_url": "http://127.0.0.1:1",
            "timeout_s": 0.1,
        }
        source.world_camera = np.eye(4)
        source._check_service = mock.Mock()
        refusal = urllib.error.HTTPError(
            source.settings["foundationpose_url"] + "/estimate",
            422,
            "Unprocessable Entity",
            {},
            io.BytesIO(b'{"error":"mask too small"}'),
        )
        with (
            mock.patch.object(live_scene, "open_service", side_effect=refusal),
            self.assertRaisesRegex(ValueError, "mask too small"),
        ):
            source._fit(
                self.frame(),
                np.ones((8, 8), dtype=float),
                np.ones((8, 8), dtype=bool),
                np.eye(4),
                np.eye(3),
            )

    def test_foundationpose_uses_rgb_and_rejects_bad_evidence(self) -> None:
        """Validate model hashes, finite quality and ambiguous CAD solutions."""
        models = {"schema": "test_models", "objects": ["usb", "tray"]}
        signature = hashlib.sha256(
            json.dumps(
                models, sort_keys=True, allow_nan=False, separators=(",", ":")
            ).encode()
        ).hexdigest()
        for failure in (None, "models", "nan", "ambiguous"):
            source = object.__new__(scene_rgbd.RgbdSceneSource)
            source.settings = {
                "foundationpose_url": "http://127.0.0.1:1",
                "timeout_s": 0.1,
                "foundationpose_models_sha256": (
                    "f" * 64 if failure == "models" else signature
                ),
                "pose_prior_translation_m": 0.01,
                "pose_prior_rotation_rad": 0.15,
            }
            source.world_camera = np.eye(4)
            expected = pose(0, 0, 1)
            quality = {
                "depth_support": 64,
                "mask_coverage": float("nan") if failure == "nan" else 1,
                "median_depth_error_m": 0,
                "p90_depth_error_m": 0,
            }
            candidates = [
                {"T_camera_object": expected.tolist(), "quality": quality}
            ]
            if failure == "ambiguous":
                candidates.append(
                    {
                        "T_camera_object": pose(0.003, 0, 1).tolist(),
                        "quality": quality,
                    }
                )

            def reply(request: object, **kwargs: object) -> io.BytesIO:
                del kwargs
                if isinstance(request, str):
                    result = {
                        "status": "ok",
                        "backend": "sam3_foundationpose",
                        "objects": ["usb", "tray"],
                        "models": models,
                    }
                else:
                    with np.load(
                        io.BytesIO(request.data), allow_pickle=False
                    ) as packet:
                        np.testing.assert_array_equal(
                            packet["rgb"][0, 0], [3, 2, 1]
                        )
                    result = {
                        "backend": "sam3_foundationpose",
                        "object": "usb",
                        "candidates": candidates,
                    }
                return io.BytesIO(json.dumps(result).encode())

            with (
                self.subTest(failure=failure),
                mock.patch.object(
                    live_scene, "open_service", side_effect=reply
                ),
            ):
                if failure:
                    with self.assertRaises(ValueError):
                        source._fit(
                            self.frame(),
                            np.ones((8, 8)),
                            np.ones((8, 8), dtype=bool),
                            expected,
                            np.eye(3),
                        )
                else:
                    fitted = source._fit(
                        self.frame(),
                        np.ones((8, 8)),
                        np.ones((8, 8), dtype=bool),
                        expected,
                        np.eye(3),
                    )
                    np.testing.assert_allclose(fitted, expected)


class DeploymentTest(unittest.TestCase):
    """Verify refusal and provenance without mutating the frozen policy."""

    def test_only_resume_verified_output_from_same_batch(self) -> None:
        """Skip failed attempts but never cross a tray or config change."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "usb_real_runs"
            prior = root / "20261212T000000000000Z"
            failed = root / "20261212T010000000000Z"
            current = root / "20261212T020000000000Z"
            prior.mkdir(parents=True)
            failed.mkdir()
            package = Path(temporary) / "policy"
            prepare = {"stage": "prepare"}
            summary = {
                "schema": "usb_online_run_v1",
                "config_sha256": "hash",
                "package": str(package),
                "completed_usb_ids": ["usb_0", "usb_1"],
                "completed_skills": [
                    prepare,
                    {"stage": "verify_output", "usb_id": "usb_1"},
                ],
            }
            (prior / "run.json").write_text(json.dumps(summary))
            events = [
                {
                    "event": "observation",
                    "frame_id": "frame",
                    "inventory": {"usb_0": "output", "usb_1": "output"},
                    "fixtures": {"output": np.eye(4).tolist()},
                },
                {
                    "event": "seating_verified_physical_insertion",
                    "location": "output",
                    "frame_id": "frame",
                    "id": "usb_1",
                },
                {
                    "event": "learned_insertion_residual_updated",
                    "fixture": "output",
                    "residual_local_xy_m": [-0.002, 0.003],
                    "samples": 2,
                },
            ]
            evidence = prior / "evidence.jsonl"
            evidence.write_text("\n".join(map(json.dumps, events)))
            summary["completed_skills"] = [prepare]
            (failed / "run.json").write_text(json.dumps(summary))
            history = real_runtime._previous_output_residual
            result = history(current, package, "hash")
            self.assertEqual(result["local_xy_m"], [-0.002, 0.003])
            self.assertEqual(result["run"], prior.name)
            self.assertIsNone(history(current, package, "other"))
            self.assertIsNone(history(current, package / "other", "hash"))
            summary["completed_usb_ids"] = []
            (failed / "run.json").write_text(json.dumps(summary))
            self.assertIsNone(history(current, package, "hash"))
            summary["completed_skills"] = []
            (failed / "run.json").write_text(json.dumps(summary))
            events.pop(1)
            evidence.write_text("\n".join(map(json.dumps, events)))
            self.assertIsNone(history(current, package, "hash"))
            evidence.write_text("{")
            self.assertIsNone(history(current, package, "hash"))

    def test_external_tool_snapshot_aligns_and_round_trips(self) -> None:
        """Align an external snapshot while retaining unaccepted calibration."""
        hardware = json.loads(
            (paths.CONFIGS_DIR / "usb_cycle_hardware.json").read_text()
        )
        snapshot = json.loads(tool_frames.SNAPSHOT.read_text())
        for role in live_motion.ROLES:
            observed = snapshot["arms"][role]
            observed["current_tool"]["frame"] = observed["named_tools"][
                "zhixin"
            ]
        with tempfile.TemporaryDirectory(prefix="usb-tools-test-") as temporary:
            directory = Path(temporary)
            config_path = directory / "run.json"
            snapshot_path = directory / "tool_frames.json"
            config_path.write_text(json.dumps(real_runtime.template(hardware)))
            snapshot_path.write_text(json.dumps(snapshot))
            result = tool_frames.align_tools(config_path, snapshot_path)
            self.assertEqual(
                result["tool_alignment"]["snapshot"], str(snapshot_path)
            )
            loaded, matrices = tool_frames.controller_transforms(config_path)
            for role in live_motion.ROLES:
                self.assertTrue(
                    loaded["arms"][role]["active_tool_matches_expected"]
                )
                np.testing.assert_allclose(
                    matrices[role],
                    loaded["arms"][role]["T_real_flange_controller_tcp"],
                )
            self.assertFalse(loaded["hardware_control_authorized"])
            self.assertFalse(
                loaded["calibration_sources"]["source_acceptance"][
                    "physical_real2sim_acceptance"
                ]
            )
            self.assertFalse(
                loaded["online_backend"]["acceptance"]["calibration"][
                    "accepted"
                ]
            )

    def test_template_reports_all_missing_measurements(self) -> None:
        """Keep later scene and arm diagnostics after the first null pose."""
        config = real_runtime.template(
            json.loads(
                (paths.CONFIGS_DIR / "usb_cycle_hardware.json").read_text()
            )
        )
        with (
            mock.patch.object(realman, "RealManArm") as arm,
            mock.patch.object(camera, "CameraManager") as cameras,
            mock.patch.object(live_scene, "open_service") as service,
        ):
            gaps = real_runtime.validate_hardware(config, commissioning=True)
            arm.assert_not_called()
            cameras.assert_not_called()
            service.assert_not_called()
        report = "\n".join(gaps)
        for role in live_motion.ROLES:
            for name in (
                "park_world_tcp",
                "transit_world_tcp",
                "T_usb_controller_tcp",
                "approach_height_offset_m",
                "tcp_bounds_world_m",
                "joint_limits_deg",
                "open_feedback_range",
                "grasp_feedback_range",
            ):
                self.assertIn(f"online_backend.arms.{role}.{name}", report)
        for name in live_scene.FIXTURES:
            prefix = f"online_backend.scene.fixtures.{name}"
            self.assertIn(f"{prefix}.marker_size_m", report)
            self.assertIn(f"{prefix}.T_marker_fixture", report)
            if name == "detector":
                self.assertIn(f"{prefix}.roi_xyxy", report)
            else:
                for index in range(12):
                    for field in ("roi_xyxy", "T_fixture_usb_target"):
                        self.assertIn(
                            f"{prefix}.slots[{index}].{field}", report
                        )
        for field in (
            "online_backend.T_detector_usb_target",
            "online_backend.scene.empty_reference",
            "online_backend.scene.empty_reference_sha256",
            "online_backend.scene.foundationpose_models_sha256",
        ):
            self.assertIn(field, report)
        for removed in (
            "scene_observation requires",
            "motion_envelope requires",
            "detector.event_config: live_ROI_validated",
        ):
            self.assertNotIn(removed, report)
        self.assertNotIn("backend_trial", report)

    def test_malformed_measurements_do_not_hide_other_failures(self) -> None:
        """Report malformed data in both arms and late scene entries."""
        config = plant_config(Plant())
        online = config["online_backend"]
        online["arms"]["source_arm"].update(
            gripper_mode="angle",
            transit_world_tcp=[None, [[1]]],
            tcp_bounds_world_m=[[1, 1, 1], [-1, -1, -1]],
        )
        online["arms"]["destination_arm"]["grasp_feedback_range"] = None
        online["T_detector_usb_target"] = None
        online["scene"] = real_runtime.template(config)["online_backend"][
            "scene"
        ]
        online["scene"]["fixtures"]["output"]["slots"][0] = None
        online["scene"]["fixtures"]["source"]["slots"][0]["slot"] = [False, 0]
        report = "\n".join(real_runtime.validate_hardware(config))
        for field in (
            "source_arm.gripper_mode",
            "source_arm.transit_world_tcp[0]",
            "source_arm.transit_world_tcp[1]",
            "source_arm.tcp_bounds_world_m",
            "destination_arm.grasp_feedback_range",
            "scene.fixtures.output.slots[0]",
            "scene.fixtures.output.slots[11].roi_xyxy",
            "scene.fixtures.source.slots[0].slot",
            "scene.fixtures.detector.roi_xyxy",
        ):
            self.assertIn(field, report)

    def test_failed_preflight_can_be_saved_without_opening_devices(
        self,
    ) -> None:
        """Persist a reviewable failure report and retain the input bytes."""
        with (
            tempfile.TemporaryDirectory(prefix="usb-check-test-") as temporary,
            mock.patch.object(realman, "RealManArm") as arm,
            mock.patch.object(camera, "CameraManager") as cameras,
            mock.patch("sys.stdout", new_callable=io.StringIO),
        ):
            directory = Path(temporary)
            config = directory / "run.json"
            config.write_text(json.dumps(plant_config(Plant())))
            original = config.read_bytes()
            saved = directory / "preflight.json"
            status = real_runtime.main(
                [
                    "check",
                    "--config",
                    str(config),
                    "--commissioning",
                    "--save",
                    str(saved),
                ]
            )
            report = json.loads(saved.read_text())
            self.assertEqual(status, 1)
            self.assertFalse(report["ready_to_execute"])
            self.assertEqual(report["devices_opened"], 0)
            self.assertEqual(report["hardware_commands_sent"], 0)
            self.assertEqual(config.read_bytes(), original)
            arm.assert_not_called()
            cameras.assert_not_called()

    def test_teach_requires_matching_actual_controller_frames(self) -> None:
        """Refuse pose measurements with a different tool or work frame."""
        with tempfile.TemporaryDirectory(prefix="usb-teach-test-") as temporary:
            directory = Path(temporary)
            config = directory / "run.json"
            config.write_text(json.dumps(plant_config(Plant())))
            for failure in (None, "tool", "work", "changed_during_read"):
                frames = {
                    "tool": {"name": "zhixin", "pose": [0.0] * 6},
                    "work": {"name": "World", "pose": [0.0] * 6},
                }
                changed = json.loads(json.dumps(frames))
                changed["tool"]["name"] = "gripper"
                if failure in ("tool", "work"):
                    frames[failure]["name"] = "other_frame"
                arm = mock.MagicMock()
                arm.__enter__.return_value = arm
                arm.state.return_value = realman.ArmState(
                    (0.0,) * 6, (0.0,) * 7, 85, time.time()
                )
                arm.frame_transforms.side_effect = [
                    frames,
                    changed if failure == "changed_during_read" else frames,
                ]
                saved = directory / f"{failure}.json"
                with (
                    self.subTest(failure=failure),
                    mock.patch.object(
                        realman, "RealManArm", return_value=arm
                    ) as constructor,
                    mock.patch("sys.stdout", new_callable=io.StringIO),
                    mock.patch("sys.stderr", new_callable=io.StringIO),
                ):
                    status = real_runtime.main(
                        [
                            "teach",
                            "--config",
                            str(config),
                            "--role",
                            "source_arm",
                            "--save",
                            str(saved),
                        ]
                    )
                    self.assertEqual(status, 1 if failure else 0)
                    self.assertEqual(saved.exists(), failure is None)
                    self.assertTrue(constructor.call_args.kwargs["read_only"])
                    if not failure:
                        result = json.loads(saved.read_text())
                        self.assertEqual(result["controller_frames"], frames)
                        self.assertFalse(result["physical_acceptance_updated"])

    def test_binding_detects_config_or_code_changes(self) -> None:
        """Bind exact bytes while retaining the original simulation manifest."""
        package = real_runtime.PACKAGE
        manifest_before = (package / "manifest.json").read_bytes()
        with tempfile.TemporaryDirectory(
            prefix="usb-deployment-test-"
        ) as directory:
            config = Path(directory) / "run.json"
            receipt = Path(directory) / "deployment.json"
            config.write_text(json.dumps(plant_config(Plant())))
            binding = real_runtime.bind(package, config, receipt)
            self.assertEqual(binding["backend"], real_runtime.ENTRYPOINT)
            self.assertEqual(
                (package / "manifest.json").read_bytes(), manifest_before
            )
            config.write_text(config.read_text() + "\n")
            checked = real_runtime.check(package, config, receipt)
            self.assertFalse(checked["ready_to_execute"])
            self.assertTrue(
                any("binding changed" in item for item in checked["blockers"])
            )

    def test_execute_refused_before_any_hardware_constructor(self) -> None:
        """Refuse device creation without accepted evidence."""
        with (
            tempfile.TemporaryDirectory(
                prefix="usb-refusal-test-"
            ) as directory,
            mock.patch.object(online_backend, "OnlineBackend") as constructor,
        ):
            config = Path(directory) / "run.json"
            config.write_text(json.dumps(plant_config(Plant())))
            with self.assertRaises(PermissionError):
                real_runtime.run(
                    real_runtime.PACKAGE,
                    config,
                    Path(directory) / "run",
                    commissioning=False,
                )
            constructor.assert_not_called()

    def test_commissioning_only_waives_backend_trial(self) -> None:
        """Keep every other physical acceptance check during the first trial."""
        with tempfile.TemporaryDirectory(
            prefix="usb-acceptance-test-"
        ) as temporary:
            directory = Path(temporary)
            config = plant_config(Plant())
            config["calibration_sources"]["source_acceptance"][
                "physical_real2sim_acceptance"
            ] = True
            config["calibration_sources"][
                "physical_grasp_point_independently_measured"
            ] = True
            for role in live_motion.ROLES:
                arm = config["arms"][role]
                arm["active_tool_frame_name"] = arm["tool_frame_name"]
                arm["active_tool_matches_expected"] = True
                arm["gripper_command_provenance"][
                    "measured_on_this_workcell"
                ] = True
            profile = json.loads(
                (paths.CONFIGS_DIR / "detector_vision.json").read_text()
            )
            profile_path = directory / "lamp.json"
            profile_path.write_text(json.dumps(profile))
            config["detector"]["event_config"] = str(profile_path)
            evidence = {
                "schema": "usb_physical_acceptance_v1",
                "physical": True,
                "measurement_scope_sha256": real_runtime.measurement_scope(
                    config
                ),
                "arm_endpoints": {
                    role: config["arms"][role]["ip"]
                    for role in live_motion.ROLES
                },
                "camera_serials": {
                    key: value["serial"]
                    for key, value in config["perception"]["cameras"].items()
                },
                "checks": {
                    name: {"passed": True, "measurements": {"fake_test": True}}
                    for name in real_runtime.ACCEPTANCES
                    if name != "backend_trial"
                },
            }
            evidence_path = directory / "fake_physical_evidence.json"
            evidence_path.write_text(json.dumps(evidence))
            for name in real_runtime.ACCEPTANCES:
                if name != "backend_trial":
                    config["online_backend"]["acceptance"][name] = {
                        "accepted": True,
                        "evidence": str(evidence_path),
                        "sha256": real_runtime.digest(evidence_path),
                    }
            config_path = directory / "config.json"
            config_path.write_text(json.dumps(config))
            receipt = directory / "deployment.json"
            real_runtime.bind(real_runtime.PACKAGE, config_path, receipt)
            with mock.patch.object(tool_frames, "controller_transforms"):
                commissioning = real_runtime.check(
                    real_runtime.PACKAGE,
                    config_path,
                    receipt,
                    commissioning=True,
                )
                normal = real_runtime.check(
                    real_runtime.PACKAGE,
                    config_path,
                    receipt,
                )
            self.assertTrue(
                commissioning["ready_to_execute"], commissioning["blockers"]
            )
            self.assertFalse(normal["ready_to_execute"])
            self.assertTrue(
                any("backend_trial" in item for item in normal["blockers"])
            )
            park = config["online_backend"]["arms"]["source_arm"][
                "park_world_tcp"
            ]
            park[0][3] += 0.01
            stale = real_runtime.validate_hardware(config, commissioning=True)
            self.assertTrue(any("scope" in item for item in stale))
            park[0][3] -= 0.01
            config["online_backend"]["acceptance"]["calibration"][
                "accepted"
            ] = False
            gaps = real_runtime.validate_hardware(config, commissioning=True)
            self.assertTrue(any("calibration" in item for item in gaps))

    def test_interrupt_stops_backend_and_saves_failed_run(self) -> None:
        """Retain a result and restore signal handlers after interruption."""
        backend = mock.Mock()
        backend.complete = set()
        backend.cleanup_errors = []
        previous = signal.getsignal(signal.SIGTERM)
        with (
            tempfile.TemporaryDirectory(
                prefix="usb-interrupt-test-"
            ) as temporary,
            mock.patch.object(
                real_runtime, "check", return_value={"ready_to_execute": True}
            ),
            mock.patch.object(
                online_backend, "OnlineBackend", return_value=backend
            ),
            mock.patch.object(
                task_graph, "execute_graph", side_effect=KeyboardInterrupt
            ),
        ):
            config = Path(temporary) / "config.json"
            config.write_text("{}")
            output = Path(temporary) / "run"
            result = real_runtime.run(
                real_runtime.PACKAGE, config, output, commissioning=True
            )
            self.assertFalse(result["success"])
            self.assertTrue(result["interrupted"])
            self.assertFalse(result["hardware_acceptance_updated"])
            self.assertTrue((output / "run.json").is_file())
            backend.close.assert_called_once()
            self.assertEqual(signal.getsignal(signal.SIGTERM), previous)


def _verify_placement_frames(
    backend: online_backend.OnlineBackend,
    location: str,
    frames: list[tuple[str, float, live_scene.Usb]],
) -> None:
    """Replay a finite sequence and expire verification after its last frame."""
    observations = [
        live_scene.Observation(name, stamp, {}, {}, {usb.identity: usb}, {})
        for name, stamp, usb in frames
    ]
    backend._observe = mock.Mock(side_effect=observations)
    with mock.patch.object(
        online_backend.time,
        "monotonic",
        side_effect=[0.0] * (len(frames) + 1) + [16.0],
    ):
        backend._verify_seating_once(location)


class OutputOccupancyTest(unittest.TestCase):
    """Verify the combined output evidence without opening any devices."""

    def setUp(self) -> None:
        """Set up a completed placement in a nonzero paired slot."""
        self.backend = object.__new__(online_backend.OnlineBackend)
        backend = self.backend
        backend.settings = {
            "output_dwell_s": 1.5,
            "verification_timeout_s": 15.0,
            "stability_max_gap_s": 0.5,
            "allow_registered_pose_fallback": True,
            "insertion": {"tray_target_depth_m": 0.0095},
        }
        self.usb = live_scene.Usb(
            "usb_7",
            (1, 3),
            "output",
            np.eye(4),
            False,
            "registered_slot_after_bundle_occupancy",
        )
        backend.selected = self.usb
        backend.verified_seating = None
        backend._target = mock.Mock(return_value=np.eye(4))
        backend._record = mock.Mock()
        backend._motion = mock.Mock()
        evidence = {
            "identity": "usb_7",
            "slot": (1, 3),
            "location": "output",
            "role": "destination_arm",
        }
        backend._last_insertion_evidence = dict(
            evidence,
            fixture="output",
            outcome="reached",
            target_depth_m=0.0095,
            measured_insertion_m=0.009638,
        )
        backend._last_release_evidence = dict(evidence, parked_at_unix_s=1.0)

    def _verify(self, frames: list[tuple[str, float, live_scene.Usb]]) -> None:
        _verify_placement_frames(self.backend, "output", frames)

    def test_seating_retries_only_the_confirmation(self) -> None:
        """Retry verification timeouts while preserving physical placement."""
        for failures in (10, 11):
            with self.subTest(failures=failures):
                backend = self.backend
                backend._record.reset_mock()
                timeout = online_backend._SeatingTimeout("no stable fit")
                backend._verify_seating_once = mock.Mock(
                    side_effect=[timeout] * failures + [None]
                )
                backend._place = mock.Mock()
                if failures == 11:
                    with self.assertRaises(online_backend._SeatingTimeout):
                        backend._stable("output")
                else:
                    backend._stable("output")
                self.assertEqual(backend._verify_seating_once.call_count, 11)
                self.assertEqual(backend._record.call_count, 10)
                backend._place.assert_not_called()

    def test_three_stable_frames_can_include_a_measured_fit(self) -> None:
        """Allow an in-tolerance fit between two occupied frames."""
        measured = dataclasses.replace(
            self.usb,
            pose_source="independent_fit",
            pose_measured=True,
            world_pose=pose(0.00282, 0.00129, 0.00214),
        )
        self._verify(
            [("a", 2.0, self.usb), ("b", 3.3, measured), ("c", 4.6, self.usb)]
        )
        self.assertEqual(self.backend.verified_seating, ("usb_7", "output"))
        event = self.backend._record.call_args.kwargs
        self.assertEqual(event["frame_sources"]["b"], "independent_fit")
        json.dumps(event, allow_nan=False)

    def test_off_center_entry_does_not_bias_the_next_slot(self) -> None:
        """Verify the occupied slot without learning the tilted TCP offset."""
        backend = self.backend
        backend.settings["slide"] = {"search_mode": "heuristic"}
        backend.observation = mock.Mock(fixtures={"output": np.eye(4)})
        backend._learned_insertion_residual = {}
        motion = mock.Mock()
        motion.bundle_insert.return_value = {
            "outcome": "reached",
            "target_depth_m": 0.0095,
            "measured_insertion_m": 0.00751,
            "offset_xy_m": [-0.007062, 0.00157, 0.0],
            "stop_confirmation": {
                "target_z_confirmed": True,
                "outside_search_radius": True,
            },
        }
        backend._bundle_insert(
            motion,
            "destination_arm",
            "output",
            "output",
            np.eye(4),
            np.array([0, 0, 1]),
            pose(0, 0, 0.006),
            0.0095,
            bundle_slide.Settings(),
            0.006,
        )
        self._verify([(str(i), 2 + 1.3 * i, self.usb) for i in range(3)])
        self.assertEqual(backend.verified_seating, ("usb_7", "output"))
        backend._update_learned_insertion_residual(
            "output", backend._last_insertion_evidence
        )
        self.assertEqual(backend._learned_insertion_residual, {})

    def test_partial_insertion_stall_retreats_and_retries(self) -> None:
        """Recover a side-loaded partial insert from the checked clear pose."""
        backend = self.backend
        clear = pose(0, 0, 0.006)
        backend.observation = mock.Mock(fixtures={"output": np.eye(4)})
        backend._move = mock.Mock()
        motion = mock.Mock()
        stall = bundle_slide.InsertionStall(
            {
                "phase": "insert",
                "inserted_depth_m": 0.004504,
                "remaining_m": 0.004996,
                "normal_N": -1.092,
                "lateral_N": 4.151,
                "moment_Nm": 0.877,
                "stalled_s": 6.066,
            }
        )
        motion.bundle_insert.side_effect = [
            stall,
            {"outcome": "reached", "target_depth_m": 0.0095},
        ]
        backend._bundle_insert(
            motion,
            "destination_arm",
            "output",
            "output",
            np.eye(4),
            np.array([0, 0, 1]),
            clear,
            0.0095,
            bundle_slide.Settings(),
            0.006,
        )
        self.assertEqual(motion.bundle_insert.call_count, 2)
        backend._move.assert_called_once_with(
            "destination_arm",
            clear,
            insertion=True,
            smooth_approach=True,
        )
        backend._record.assert_any_call(
            "bundle_insertion_stall_retry",
            role="destination_arm",
            fixture="output",
            retry=1,
            inserted_depth_m=0.004504,
            normal_N=-1.092,
            lateral_N=4.151,
            moment_Nm=0.877,
            clear_tcp_world_m=[0.0, 0.0, 0.006],
        )
        success = [
            call
            for call in backend._record.call_args_list
            if call.args[0] == "bundle_force_insertion"
        ][0]
        self.assertEqual(success.kwargs["stall_retries"], 1)

    def test_only_stopped_output_retry_requests_withdrawal(self) -> None:
        """Keep ordinary and detector movements outside slot recovery."""
        backend = self.backend
        backend.planner = mock.Mock()
        backend._move = mock.Mock()
        clear = pose(0, 0, 0.006)
        for role, fixture, stopped, allowed in (
            ("destination_arm", "output", True, True),
            ("destination_arm", "output", False, False),
            ("source_arm", "detector", True, False),
        ):
            with self.subTest(role=role, stopped=stopped):
                stall = bundle_slide.InsertionStall({
                    "phase": "insert",
                    "inserted_depth_m": 0.005505,
                    "remaining_m": 0.003995,
                    "normal_N": 2.16,
                    "stalled_s": 6.08,
                    "output_retry_stopped": stopped,
                })
                backend._retry_stalled_insertion(
                    mock.Mock(),
                    stall,
                    role=role,
                    fixture=fixture,
                    axis=np.array([0, 0, 1]),
                    clear=clear,
                    retries=0,
                    maximum_retries=3,
                    slide=bundle_slide.Settings(),
                )
                self.assertEqual(
                    backend._move.call_args.kwargs.get("output_retry", False),
                    allowed,
                )
                self.assertEqual(
                    backend._move.call_args.kwargs.get("detector_retry", False),
                    role == "source_arm" and fixture == "detector",
                )

    def test_partial_insertion_stall_retries_without_count_limit(self) -> None:
        """Continue retreating and retrying past the old 10-retry cap."""
        backend = self.backend
        backend.observation = None
        clear = pose(0, 0, 0.006)
        backend._move = mock.Mock()
        stall = bundle_slide.InsertionStall(
            {
                "phase": "insert",
                "inserted_depth_m": 0.004504,
                "remaining_m": 0.004996,
                "normal_N": -1.092,
                "lateral_N": 4.151,
                "moment_Nm": 0.877,
                "stalled_s": 6.066,
            }
        )
        motion = mock.Mock()
        motion.bundle_insert.side_effect = [stall] * 15 + [
            {"outcome": "reached", "target_depth_m": 0.0095}
        ]
        backend._bundle_insert(
            motion,
            "destination_arm",
            "output",
            "output",
            np.eye(4),
            np.array([0, 0, 1]),
            clear,
            0.0095,
            bundle_slide.Settings(),
            0.006,
        )
        self.assertEqual(motion.bundle_insert.call_count, 16)
        self.assertEqual(backend._move.call_count, 15)
        self.assertEqual(backend._record.call_args.kwargs["stall_retries"], 15)

    def test_detector_partial_stall_can_succeed_on_last_retry(self) -> None:
        """Succeed after arbitrary retries even beyond configured counts."""
        backend = self.backend
        backend.observation = None
        stall = bundle_slide.InsertionStall({
            "phase": "insert",
            "inserted_depth_m": 0.0045,
            "remaining_m": 0.006,
            "normal_N": 2.1,
            "stalled_s": 6.1,
        })
        for limit in (3, 10, 15):
            with self.subTest(limit=limit):
                backend.settings["insertion"]["maximum_force_retractions"] = (
                    min(limit, 10)
                )
                backend._move = mock.Mock()
                motion = mock.Mock()
                motion.bundle_insert.side_effect = [stall] * limit + [
                    {"outcome": "reached", "target_depth_m": 0.0105}
                ]
                backend._bundle_insert(
                    motion, "source_arm", "detector", "detector",
                    pose(0, 0, -0.0105), np.array([0, 0, 1]),
                    pose(0, 0, 0.006), 0.0105, bundle_slide.Settings(), 0.006,
                )
                self.assertEqual(motion.bundle_insert.call_count, limit + 1)
                self.assertEqual(backend._move.call_count, limit)
                self.assertEqual(motion.check.call_count, limit)
                self.assertEqual(
                    backend._record.call_args.kwargs["stall_retries"], limit
                )

    def test_settle_stall_retreats_and_retries(self) -> None:
        """Retreat safely to clear and retry if a settle stall is raised."""
        backend = self.backend
        backend.observation = None
        backend._move = mock.Mock()
        motion = mock.Mock()
        clear = pose(0, 0, 0.006)
        motion.bundle_insert.side_effect = [
            bundle_slide.InsertionStall(
                {
                    "phase": "settle",
                    "inserted_depth_m": -0.001,
                    "remaining_m": 0.0105,
                    "normal_N": 0.4,
                    "stalled_s": 0.7,
                }
            ),
            {"outcome": "reached", "target_depth_m": 0.0095},
        ]
        backend._bundle_insert(
            motion,
            "destination_arm",
            "output",
            "output",
            np.eye(4),
            np.array([0, 0, 1]),
            clear,
            0.0095,
            bundle_slide.Settings(),
            0.006,
        )
        self.assertEqual(motion.bundle_insert.call_count, 2)
        backend._move.assert_called_once_with(
            "destination_arm",
            clear,
            insertion=True,
            smooth_approach=True,
        )

    def test_tray_rim_stall_resumes_search_and_completes(self) -> None:
        """Replay USB 8's shallow rim dip and verify search resumes to seat."""
        role = "destination_arm"
        for case in ("clear", "loaded", "drift", "deep", "stale"):
            with self.subTest(case=case):
                motion = object.__new__(live_motion.MotionController)
                arm = mock.Mock()
                motion.arms = {role: arm}
                arm.state.return_value.gripper = 20
                arm.start_force_position_move.return_value = 0
                arm.force_position_move.return_value = 0
                arm.stop_force_position_move.return_value = 0
                arm.stop.return_value = arm.clear_trajectory.return_value = 0
                motion.config = {
                    "arms": {role: {"T_world_real_base": np.eye(4)}},
                    "online_backend": {
                        "arms": {role: {"grasp_feedback_range": [10, 30]}}
                    },
                }
                motion.settings = {
                    "position_tolerance_m": 0.005,
                    "rotation_tolerance_rad": 0.1,
                }
                motion.check = mock.Mock()
                motion._inside = mock.Mock()
                motion._tracking_pose = mock.Mock(return_value=((), ()))
                motion._joint_tolerance_rad = mock.Mock(return_value=0.01)
                motion._check_stationary_arm = mock.Mock()
                motion._begin_bundle_force = mock.Mock()
                motion.wait = mock.Mock()
                frames = iter([
                    (0.00, -6.0, 0.0),
                    (0.05, -1.066, 7.03),
                    (0.15, -1.066, 3.0),
                    (0.25, -0.570, 0.30),
                    (0.35, 0.35 if case == "deep" else 0.131, 17.08),
                    (0.46, 0.121, 13.64),
                    (0.53, 0.074, 8.67),
                    (0.59, -0.033, 2.67),
                    (0.71, -0.332, 0.27),
                    (0.80, -0.482, 0.24),
                    (0.91, -0.637, 0.18),
                    (1.00, -0.660, 0.22),
                    (1.05 if case == "stale" else 1.07, -0.645, 0.24),
                    (1.21, -0.551, 0.28),
                    (1.26, -0.600, 0.25),
                    (1.31, -0.800 if case == "drift" else -0.610, 0.23),
                    (1.36, -0.590, 2.0 if case == "loaded" else 0.20),
                    (1.45, 9.5, 1.0),
                    (1.50, 9.5, 1.0),
                    (1.55, 9.5, 1.0),
                    (1.60, 9.5, 1.0),
                    (1.65, 9.5, 1.0),
                ])
                now = 0.0

                def read_pose(name: str) -> np.ndarray:
                    nonlocal now
                    self.assertEqual(name, role)
                    now, depth, normal = next(frames)
                    motion._insertion_wrench.return_value = np.array(
                        [0.1, 0, normal, 0.003, 0, 0]
                    )
                    return pose(0, 0, -depth / 1000)

                motion._insertion_wrench = mock.Mock()
                motion.world_tcp = read_pose
                with mock.patch.object(
                    live_motion.time, "monotonic", side_effect=lambda: now
                ):
                    result = motion.bundle_insert(
                        role,
                        pose(0, 0, -0.0095),
                        np.array([0.0, 0.0, 1.0]),
                        0.0095,
                        bundle_slide.Settings(
                            search_mode="heuristic",
                            entry_hold_s=0.1,
                            entry_timeout_s=0.7,
                        ),
                        0.006,
                    )
                self.assertEqual(result["outcome"], "reached")
                self.assertTrue(
                    any(
                        event.get("rebound_kind") == "settle_stalled"
                        for event in result["events"]
                    )
                )

    def test_stopped_tray_rebound_lifts_before_each_retry(self) -> None:
        """Perform a checked axial lift when verified, and retry without cap."""
        role = "destination_arm"
        stopped = pose(-0.0011, 0.00016, 0.00055)
        lifted = pose(-0.0011, 0.00016, 0.006)
        clear = pose(0, 0, 0.006)
        stall = bundle_slide.InsertionStall({
            "phase": "settle",
            "inserted_depth_m": -0.00055,
            "remaining_m": 0.01005,
            "normal_N": 0.28,
            "stalled_s": 0.75,
            "tray_lift_start_tcp": stopped.tolist(),
        })
        backend = self.backend
        backend.observation = None
        for case in (
            "success", "no_planner", "drift",
            "missing_second_stop",
        ):
            with self.subTest(case=case):
                backend.planner = None if case == "no_planner" else mock.Mock()
                backend._move = mock.Mock()
                motion = mock.Mock()
                if case == "success":
                    motion.bundle_insert.side_effect = [stall] * 12 + [
                        {"outcome": "reached", "target_depth_m": 0.0095}
                    ]
                elif case == "missing_second_stop":
                    evidence = stall.evidence.copy()
                    del evidence["tray_lift_start_tcp"]
                    motion.bundle_insert.side_effect = [
                        stall,
                        bundle_slide.InsertionStall(evidence),
                        {"outcome": "reached", "target_depth_m": 0.0095},
                    ]
                else:
                    motion.bundle_insert.side_effect = [
                        stall,
                        {"outcome": "reached", "target_depth_m": 0.0095},
                    ]
                motion.world_tcp.side_effect = [
                    clear if case == "drift" else stopped,
                    lifted,
                ] * 12
                arguments = (
                    motion, role, "output", "output",
                    pose(0, 0, -0.0095), np.array([0.0, 0.0, 1.0]),
                    clear, 0.0095, bundle_slide.Settings(), 0.006,
                )
                backend._bundle_insert(*arguments)
                moves = backend._move.call_args_list
                if case in ("no_planner", "drift"):
                    self.assertEqual(len(moves), 1)
                    np.testing.assert_allclose(moves[0].args[1], clear)
                    continue
                if case == "missing_second_stop":
                    self.assertEqual(len(moves), 3)
                    np.testing.assert_allclose(moves[0].args[1], lifted)
                    np.testing.assert_allclose(moves[1].args[1], clear)
                    np.testing.assert_allclose(moves[2].args[1], clear)
                    continue
                retries = 12
                self.assertEqual(len(moves), 2 * retries)
                self.assertEqual(motion.world_tcp.call_count, 2 * retries)
                self.assertEqual(motion.bundle_insert.call_count, 1 + retries)
                for lift, approach in zip(moves[::2], moves[1::2]):
                    np.testing.assert_allclose(lift.args[1], lifted)
                    self.assertEqual(lift.kwargs, {"insertion": True})
                    np.testing.assert_allclose(approach.args[1], clear)

    def test_occupancy_requires_matching_action_and_retreat(self) -> None:
        """Require full depth and a retreat for this USB before counting."""
        frames = [(str(i), 2 + 1.3 * i, self.usb) for i in range(3)]
        for evidence, change in (
            (self.backend._last_insertion_evidence, {"role": "source_arm"}),
            (self.backend._last_insertion_evidence, {"outcome": "failed"}),
            (self.backend._last_insertion_evidence, {"slot": (1, 2)}),
            (
                self.backend._last_insertion_evidence,
                {"measured_insertion_m": 0.008},
            ),
            (self.backend._last_release_evidence, {"identity": "usb_0"}),
            (self.backend._last_release_evidence, {"parked_at_unix_s": None}),
            (self.backend._last_release_evidence, {"parked_at_unix_s": 2.1}),
        ):
            with self.subTest(change=change), mock.patch.dict(evidence, change):
                with self.assertRaisesRegex(RuntimeError, "timed out"):
                    self._verify(frames)
        self._verify(frames)
        self.assertEqual(
            self.backend._verified_seating_basis, "output_occupancy"
        )

    def test_short_depth_requires_confirmed_stop_within_two_mm(self) -> None:
        """Respect the stop band without treating a shallow lift as seated."""
        frames = [(str(i), 2 + i, self.usb) for i in range(3)]
        insertion = self.backend._last_insertion_evidence
        insertion["target_z_confirmed"] = True
        for measured in (0.007499, 0.011501):
            insertion["measured_insertion_m"] = measured
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                self._verify(frames)
        insertion["measured_insertion_m"] = 0.0075
        with mock.patch.dict(insertion, target_z_confirmed=False):
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                self._verify(frames)
        self._verify(frames)
        self.assertEqual(self.backend.verified_seating, ("usb_7", "output"))

    def test_missing_or_contradictory_visual_evidence_cannot_pass(self) -> None:
        """Reject missing dwell, reused frames and contradictory fits."""
        usb = self.usb
        unknown = dataclasses.replace(
            usb, pose_source="registered_slot_unrequested"
        )
        wrong = dataclasses.replace(
            usb,
            pose_source="independent_fit",
            pose_measured=True,
            world_pose=pose(0.009, 0, 0),
        )
        for frames in (
            [("a", 2, usb), ("b", 4, usb)],
            [("a", 2, usb), ("b", 3, usb), ("a", 4, usb)],
            [("a", 2, usb), ("b", 2.5, usb), ("c", 3, usb)],
            [("a", 2, usb), ("b", 8, usb), ("c", 9, usb)],
            [("a", 2, usb), ("b", 3, unknown), ("c", 4, usb)],
            [("a", 2, wrong), ("b", 3, usb), ("c", 4, usb), ("d", 5, usb)],
        ):
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                self._verify(frames)
        self.backend._record.assert_not_called()


class DetectorOccupancyTest(unittest.TestCase):
    """Check mixed occupancy and measured evidence after detector release."""

    def setUp(self) -> None:
        """Model a completed detector placement with intermittent CAD fits."""
        self.backend = object.__new__(online_backend.OnlineBackend)
        backend = self.backend
        backend.settings = {
            "detector_dwell_s": 0.8,
            "verification_timeout_s": 15.0,
            "stability_max_gap_s": 0.5,
            "allow_registered_pose_fallback": True,
            "insertion": {"detector_target_depth_m": 0.0105},
        }
        self.occupied = live_scene.Usb(
            "usb_3",
            (0, 3),
            "detector",
            np.eye(4),
            False,
            "registered_slot_after_bundle_occupancy",
        )
        self.fitted = dataclasses.replace(
            self.occupied,
            world_pose=pose(0.00104, 0, 0.00256),
            pose_measured=True,
            pose_source="independent_fit",
        )
        backend.selected = self.occupied
        backend.verified_seating = None
        backend._target = mock.Mock(return_value=np.eye(4))
        backend._record = mock.Mock()
        backend._motion = mock.Mock()
        evidence = {
            "identity": "usb_3",
            "slot": (0, 3),
            "location": "detector",
            "role": "source_arm",
        }
        backend._last_insertion_evidence = dict(
            evidence,
            fixture="detector",
            outcome="reached",
            target_depth_m=0.0105,
            measured_insertion_m=0.010786,
        )
        backend._last_release_evidence = dict(evidence, parked_at_unix_s=1.0)

    def test_fresh_occupancy_then_fit_after_capture_gap(self) -> None:
        """Count only the final pair after dropped frames in a placement."""
        frames = [
            ("19208", 0.971, self.occupied),
            ("19267", 2.939, self.occupied),
            ("19578", 13.315, self.occupied),
            ("19635", 15.216, self.fitted),
        ]
        _verify_placement_frames(self.backend, "detector", frames)
        self.assertEqual(self.backend.verified_seating, ("usb_3", "detector"))
        self.assertEqual(
            self.backend._verified_seating_basis, "detector_occupancy"
        )
        event = self.backend._record.call_args.kwargs
        self.assertEqual(list(event["frame_sources"]), ["19578", "19635"])
        self.assertAlmostEqual(event["dwell_s"], 1.901)

    def test_fit_height_bias_is_not_usb_velocity(self) -> None:
        """Replay the change of pose source between frames 5104 and 5129."""
        fitted = dataclasses.replace(
            self.fitted, world_pose=pose(0.000406, 0.000894, -0.003799)
        )
        frames = [("5104", 2.0, self.occupied), ("5129", 2.834, fitted)]
        _verify_placement_frames(self.backend, "detector", frames)
        self.assertEqual(
            self.backend._verified_seating_basis, "detector_occupancy"
        )
        event = self.backend._record.call_args.kwargs
        self.assertEqual(event["frame_id"], "5129")
        self.assertAlmostEqual(event["strict_pose_error"]["z_m"], 0.003799)

    def test_reject_moving_fit_across_occupancy_or_moving_slot(self) -> None:
        """Preserve both motion limits when the estimator changes."""
        left = dataclasses.replace(
            self.fitted, world_pose=pose(-0.003, 0.0, 0.0)
        )
        right = dataclasses.replace(
            self.fitted, world_pose=pose(0.003, 0.0, 0.0)
        )
        frames = [
            ("a", 2.0, left),
            ("b", 2.5, self.occupied),
            ("c", 3.0, right),
        ]
        with self.assertRaisesRegex(RuntimeError, "timed out .*measured=2"):
            _verify_placement_frames(self.backend, "detector", frames)

        # The USB fit is stationary in world coordinates, but the slot
        # registration moved 5 mm in one second.
        self.backend._target.side_effect = [np.eye(4), pose(0.005, 0.0, 0.0)]
        fitted = dataclasses.replace(self.fitted, world_pose=np.eye(4))
        frames = [("d", 2.0, self.occupied), ("e", 3.0, fitted)]
        with self.assertRaisesRegex(RuntimeError, "timed out .*measured=1"):
            _verify_placement_frames(self.backend, "detector", frames)
        self.assertIsNone(self.backend.verified_seating)

    def test_requires_current_placement_and_independent_final_fit(self) -> None:
        """Exclude stale, conflicting and incomplete observations."""
        occupied = self.occupied
        fitted = self.fitted
        wrong = dataclasses.replace(fitted, world_pose=pose(0.009, 0, 0))
        unknown = dataclasses.replace(
            occupied, pose_source="registered_slot_unrequested"
        )
        for frames in (
            [("a", 2, occupied), ("b", 4, occupied), ("c", 6, occupied)],
            [("a", 2, fitted), ("b", 4, occupied)],
            [("a", 2, occupied), ("a", 4, fitted)],
            [("a", 2, occupied), ("b", 8, fitted)],
            [("a", 2, occupied), ("b", 2.7, fitted)],
            [("a", 0.9, occupied), ("b", 3, fitted)],
            [("a", 2, unknown), ("b", 4, fitted)],
            [("a", 2, wrong), ("b", 4, occupied), ("c", 6, fitted)],
        ):
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                _verify_placement_frames(self.backend, "detector", frames)
        frames = [("a", 2, occupied), ("b", 4, fitted)]
        insertion = self.backend._last_insertion_evidence
        for evidence, change in (
            (insertion, {"slot": (0, 2)}),
            (insertion, {"identity": "usb_2"}),
            (insertion, {"measured_insertion_m": 0.009}),
            (self.backend._last_release_evidence, {"parked_at_unix_s": None}),
            (self.backend.settings, {"allow_registered_pose_fallback": False}),
        ):
            with mock.patch.dict(evidence, change):
                with self.assertRaisesRegex(RuntimeError, "timed out"):
                    _verify_placement_frames(self.backend, "detector", frames)
        self.backend._record.assert_not_called()


class SeatingVerificationTest(unittest.TestCase):
    """Accept measured insertion when the strict pose window is unavailable."""

    def test_measured_insertion_and_release_complete_detector_verification(
        self,
    ) -> None:
        """Use two stable detector observations after measured insertion."""
        target = pose(0.010, -0.050, 0.040)
        observed = target.copy()
        observed[:3, 3] += [0.004, 0.000, -0.008]
        angle = np.deg2rad(5.0)
        observed[:3, :3] = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, np.cos(angle), -np.sin(angle)],
                [0.0, np.sin(angle), np.cos(angle)],
            ]
        )
        usb = live_scene.Usb("usb_0", (0, 0), "detector", observed)
        fixtures = {name: np.eye(4) for name in live_scene.FIXTURES}
        observations = [
            live_scene.Observation(
                f"head:{index}",
                float(index),
                fixtures,
                {},
                {"usb_0": usb},
                {},
            )
            for index in (1, 2)
        ]
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = {
            "detector_dwell_s": 0.8,
            "output_dwell_s": 1.5,
            "verification_timeout_s": 15.0,
            "stability_max_gap_s": 0.5,
        }
        backend.selected = usb
        backend.verified_seating = None
        backend._last_placement_target_usb = target
        backend._last_insertion_evidence = {
            "role": "source_arm",
            "fixture": "detector",
            "location": "detector",
            "outcome": "reached",
            "target_depth_m": 0.0105,
            "measured_insertion_m": 0.0108,
        }
        backend._last_release_evidence = {
            "identity": "usb_0",
            "role": "source_arm",
            "location": "detector",
        }
        backend._observe = mock.Mock(side_effect=observations)
        backend._record = mock.Mock()
        backend._motion = mock.Mock(
            return_value=mock.Mock(wait=mock.Mock())
        )

        backend._stable("detector")

        self.assertEqual(backend.verified_seating, ("usb_0", "detector"))
        backend._record.assert_called_once()
        self.assertEqual(
            backend._record.call_args.args[0],
            "seating_verified_physical_insertion",
        )

    def test_fixed_detector_tcp_target_verifies_against_camera_detector_slot(
        self,
    ) -> None:
        """Compare head-camera USB pose against head-camera detector slot."""
        detector_fixture = pose(0.0015, -0.0549, -0.00017)
        detector_fixture[:2, :2] = -np.eye(2)
        detector_usb_target = np.array(
            [
                [1.0, 0.0, 0.0, -0.015],
                [0.0, 0.0, -1.0, -0.008],
                [0.0, 1.0, 0.0, 0.0405],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        camera_slot_target = detector_fixture @ detector_usb_target
        observed = camera_slot_target.copy()
        observed[:3, 3] += [0.0006, -0.0004, 0.0015]
        robot_frame_target = camera_slot_target.copy()
        # Reproduce the ~8.4 mm robot-vs-head-camera XY frame offset.
        robot_frame_target[:3, 3] += [-0.0074, -0.0040, 0.0006]
        usb = live_scene.Usb("usb_0", (0, 0), "detector", observed)
        fixtures = {
            "source": np.eye(4),
            "output": np.eye(4),
            "detector": detector_fixture,
        }
        observations = [
            live_scene.Observation(
                f"head:{index}",
                float(index),
                fixtures,
                {},
                {"usb_0": usb},
                {"visible": True, "state": "green"},
            )
            for index in (1, 2)
        ]
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = {
            "detector_dwell_s": 0.8,
            "output_dwell_s": 1.5,
            "verification_timeout_s": 15.0,
            "stability_max_gap_s": 0.5,
            "handoff_timeout_s": 4.0,
            "T_detector_usb_target": detector_usb_target.tolist(),
            "arms": {"source_arm": {"open_feedback_range": [83, 85]}},
            "insertion": {
                "detector_tcp_target": {
                    "enabled": True,
                    "role": "source_arm",
                    "T_world_controller_tcp": pose(
                        0.0113, -0.0512, 0.0535
                    ).tolist(),
                }
            },
        }
        backend.selected = usb
        backend.observation = observations[-1]
        backend.verified_seating = None
        backend._verified_seating_basis = None
        backend._last_placement_target_usb = robot_frame_target
        backend._last_insertion_evidence = {
            "role": "source_arm",
            "fixture": "detector",
            "location": "detector",
            "outcome": "reached",
            "target_depth_m": 0.0105,
            "measured_insertion_m": 0.01045,
        }
        backend._last_release_evidence = {
            "identity": "usb_0",
            "role": "source_arm",
            "location": "detector",
        }
        backend.arms = {
            "source_arm": mock.Mock(
                state=mock.Mock(return_value=mock.Mock(gripper=84.0))
            )
        }
        backend.cameras = None
        backend._parked = mock.Mock(return_value=True)
        backend._observe = mock.Mock(
            side_effect=[*observations, observations[-1]]
        )
        backend._lamp_evidence = mock.Mock(
            return_value=("head:2", {"visible": True, "state": "green"})
        )
        backend._record = mock.Mock()
        backend._motion = mock.Mock(
            return_value=mock.Mock(wait=mock.Mock())
        )
        backend.gate = mock.Mock()
        backend.gate.update.return_value = {"handoff_ready": True}
        backend.handoff_started = 0.0

        backend._stable("detector")
        self.assertEqual(backend.verified_seating, ("usb_0", "detector"))
        self.assertEqual(backend._verified_seating_basis, "physical_insertion")
        self.assertEqual(
            backend._record.call_args.args[0],
            "seating_verified_physical_insertion",
        )

        route = backend._update_handoff()
        self.assertEqual(route, "ready")
        handoff_context = backend.gate.update.call_args.args[3]
        self.assertTrue(handoff_context["seated"])

    def test_fixed_detector_tcp_target_rejects_usb_outside_camera_slot(
        self,
    ) -> None:
        """Keep rejecting a detector pose that misses the camera slot."""
        detector_fixture = pose(0.0015, -0.0549, -0.00017)
        detector_fixture[:2, :2] = -np.eye(2)
        detector_usb_target = np.eye(4)
        detector_usb_target[:3, 3] = [-0.015, -0.008, 0.0405]
        camera_slot_target = detector_fixture @ detector_usb_target
        observed = camera_slot_target.copy()
        observed[:3, 3] += [0.009, 0.0, 0.0]
        usb = live_scene.Usb("usb_0", (0, 0), "detector", observed)
        observation = live_scene.Observation(
            "head:1",
            1.0,
            {"detector": detector_fixture},
            {},
            {"usb_0": usb},
            {},
        )
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = {
            "detector_dwell_s": 0.8,
            "output_dwell_s": 1.5,
            "verification_timeout_s": 0.05,
            "stability_max_gap_s": 0.5,
            "T_detector_usb_target": detector_usb_target.tolist(),
            "insertion": {
                "detector_tcp_target": {
                    "enabled": True,
                    "role": "source_arm",
                    "T_world_controller_tcp": pose(
                        0.0113, -0.0512, 0.0535
                    ).tolist(),
                }
            },
        }
        backend.selected = usb
        backend.verified_seating = None
        backend._last_placement_target_usb = observed.copy()
        backend._last_insertion_evidence = {
            "role": "source_arm",
            "fixture": "detector",
            "location": "detector",
            "outcome": "reached",
        }
        backend._last_release_evidence = {
            "identity": "usb_0",
            "role": "source_arm",
            "location": "detector",
        }
        backend._observe = mock.Mock(return_value=observation)
        backend._record = mock.Mock()
        backend._motion = mock.Mock(
            return_value=mock.Mock(wait=mock.Mock())
        )

        with self.assertRaisesRegex(
            RuntimeError, "detector independent seating verification timed out"
        ):
            backend._stable("detector")


class InitialDetectorResumeTest(unittest.TestCase):
    """Verify inventory-based detector resume, lamp hue split, and fast gate."""

    def _make_rgbd_source(
        self,
        *,
        occupied_source_slots: set[tuple[int, int]],
        occupied_output_slots: set[tuple[int, int]],
        detector_occupied: bool,
        initial_detector_usb_id: str | None = None,
    ) -> scene_rgbd.RgbdSceneSource:
        source = object.__new__(scene_rgbd.RgbdSceneSource)
        source_slots = [
            {
                "slot": [row, col],
                "roi_xyxy": [col, row, col + 1, row + 1],
                "T_fixture_usb_target": np.eye(4).tolist(),
            }
            for row in range(3)
            for col in range(4)
        ]
        output_slots = [
            {
                "slot": [row, col],
                "roi_xyxy": [10 + col, row, 11 + col, row + 1],
                "T_fixture_usb_target": np.eye(4).tolist(),
            }
            for row in range(3)
            for col in range(4)
        ]
        detector_roi = [30, 0, 31, 1]
        source.settings = {
            "initial_detector_usb_id": initial_detector_usb_id,
            "fixtures": {
                "source": {"slots": source_slots},
                "output": {"slots": output_slots},
                "detector": {"roi_xyxy": detector_roi},
            },
        }
        source.config = {
            "online_backend": {"T_detector_usb_target": np.eye(4).tolist()}
        }
        source.maximum_age_s = 10.0
        source.minimum_confidence = 0.9
        source._last_timestamp = float("-inf")
        source._last_frame = None
        source._service_checked = True
        source._prepare_capture = mock.Mock()
        source.classifier = mock.Mock()
        source.classifier.classify.return_value = {
            "visible": True,
            "state": "green",
        }
        fixtures = {
            "source": np.eye(4),
            "output": np.eye(4),
            "detector": np.eye(4),
        }
        source._fixtures = mock.Mock(return_value=fixtures)
        source._validate_fixture_reference = mock.Mock()

        def occupancy(_depth: np.ndarray, roi: list[int]) -> tuple[bool, Any]:
            mask = np.zeros((4, 4), dtype=bool)
            if roi == detector_roi:
                return detector_occupied, mask
            if roi[0] < 10:
                return (roi[1], roi[0]) in occupied_source_slots, mask
            return (roi[1], roi[0] - 10) in occupied_output_slots, mask

        source._occupancy = occupancy
        return source

    def test_capture_infers_unique_missing_detector_usb_id(self) -> None:
        """Infer the single missing USB ID when detector is occupied."""
        all_slots = {(r, c) for r in range(3) for c in range(4)}
        source = self._make_rgbd_source(
            occupied_source_slots=all_slots - {(0, 0)},
            occupied_output_slots=set(),
            detector_occupied=True,
        )
        frame = camera.Frame(
            color=np.zeros((4, 4, 3), dtype=np.uint8),
            depth=np.ones((4, 4), dtype=np.uint16),
            timestamp=time.time(),
            color_intrinsics=(500.0, 500.0, 2.0, 2.0),
            depth_scale_m=1e-3,
            color_distortion={"coeffs": [0.0, 0.0, 0.0, 0.0, 0.0]},
            frame_id="scene:1",
            depth_aligned_to_color=True,
        )
        observation = source.observe(
            {"head": frame}, context={"active_usb_id": None}
        )
        occupant = observation.occupant("detector")
        self.assertIsNotNone(occupant)
        self.assertEqual(occupant.identity, "usb_0")
        self.assertEqual(occupant.slot, (0, 0))

        for missing in (set(), {(0, 0), (0, 1)}):
            ambiguous = self._make_rgbd_source(
                occupied_source_slots=all_slots - missing,
                occupied_output_slots=set(),
                detector_occupied=True,
            )
            with self.assertRaisesRegex(
                ValueError, "Initial detector identity is not measured"
            ):
                ambiguous.observe(
                    {"head": frame}, context={"active_usb_id": None}
                )

    def test_initial_resume_seating_and_fast_lamp_handoff(self) -> None:
        """Start handoff timer after resume seating and poll head RGB fast."""
        clock = mock.Mock()
        now = [10.0]
        clock.monotonic.side_effect = lambda: now[0]
        clock.time.side_effect = lambda: 1000.0 + now[0]

        detector_target = pose(0.01, -0.05, 0.04)
        usb = live_scene.Usb(
            identity="usb_0",
            slot=(0, 0),
            location="detector",
            world_pose=detector_target.copy(),
            pose_measured=False,
            pose_source="registered_slot_after_bundle_occupancy",
        )
        fixtures = {"detector": np.eye(4)}
        observe_calls = [0]

        def fake_observe(*, fit_active: bool = True) -> live_scene.Observation:
            del fit_active
            observe_calls[0] += 1
            now[0] += 2.2
            obs = live_scene.Observation(
                f"scene:{observe_calls[0]}",
                clock.time(),
                fixtures,
                {},
                {"usb_0": usb},
                {"visible": True, "state": "green"},
            )
            backend.observation = obs
            return obs

        frame_counter = [0]

        def read_head(*, timeout_ms: int) -> camera.Frame:
            del timeout_ms
            frame_counter[0] += 1
            now[0] += 0.11
            return camera.Frame(
                color=np.zeros((4, 4, 3), dtype=np.uint8),
                depth=np.zeros((4, 4), dtype=np.uint16),
                timestamp=clock.time(),
                depth_scale_m=1e-3,
                frame_id=f"head:{frame_counter[0]}",
            )

        head = mock.Mock()
        head.position = "head"
        head.read.side_effect = read_head
        cameras = mock.Mock()
        cameras.cameras = {"RealSense_head": head}

        backend = object.__new__(online_backend.OnlineBackend)
        backend.cameras = cameras
        backend.source = mock.Mock()
        backend.source.classifier.classify.return_value = {
            "visible": True,
            "state": "green",
        }
        backend.settings = {
            "detector_dwell_s": 0.8,
            "output_dwell_s": 1.5,
            "verification_timeout_s": 15.0,
            "stability_max_gap_s": 0.5,
            "handoff_timeout_s": 4.0,
            "scene": {"timeout_s": 1.0},
            "arms": {"source_arm": {"open_feedback_range": [83, 85]}},
        }
        backend.selected = usb
        backend.observation = None
        backend.initial_resume = True
        backend.verified_seating = None
        backend._verified_seating_basis = None
        backend._last_placement_target_usb = None
        backend._last_insertion_evidence = None
        backend._last_release_evidence = None
        backend.handoff_started = None
        backend.authorized = False
        backend.started = 0.0
        backend.events = []
        backend.arms = {
            "source_arm": mock.Mock(
                state=mock.Mock(return_value=mock.Mock(gripper=84.0))
            )
        }
        backend._parked = mock.Mock(return_value=True)
        backend._target = mock.Mock(return_value=detector_target)
        backend._observe = mock.Mock(side_effect=fake_observe)
        backend._record = mock.Mock()
        backend._motion = mock.Mock(
            return_value=mock.Mock(
                check=mock.Mock(), wait=mock.Mock()
            )
        )
        backend.gate = online_backend.detector_vision.VisualHandoffGate(
            0.25, 0.3, 0.25, 4.0
        )
        backend.gate.arm(
            "usb_0", (0, 0), "usb_0", 0.0, initial_detector_resume=True
        )

        with mock.patch.object(online_backend, "time", clock):
            first = backend.perform("check_handoff")
            self.assertEqual(first["route"], "wait")
            self.assertEqual(backend.verified_seating, ("usb_0", "detector"))
            self.assertEqual(backend._verified_seating_basis, "initial_resume")
            self.assertFalse(backend.initial_resume)
            self.assertEqual(observe_calls[0], 2)
            for _ in range(3):
                step = backend.perform("check_handoff")
            self.assertEqual(step["route"], "ready")
            # Fast lamp polling did not repeat slow full-scene observations.
            self.assertEqual(observe_calls[0], 2)
            self.assertEqual(head.read.call_count, 4)
            backend.perform("authorize_handoff")
            self.assertTrue(backend.authorized)

    def test_real_lamp_classifier_accepts_cyan_green_and_references(
        self,
    ) -> None:
        """Classify cyan-shifted workcell green LEDs without breaking refs."""
        profile = json.loads(
            (paths.CONFIGS_DIR / "detector_vision.json").read_text()
        )
        classifier = scene_rgbd.RealLampClassifier(profile)
        expected_states = ["green", "off", "blue", "green", "off"]
        for ref_path, expected in zip(
            profile["reference_images"], expected_states, strict=True
        ):
            image = cv2.imread(ref_path)
            if image is None:
                continue
            result = classifier.classify(image)
            self.assertEqual(result["state"], expected)

        base = cv2.imread(profile["reference_images"][0])
        if base is not None:
            synthetic = base.copy()
            x0, y0, x1, y1 = classifier.roi
            hsv_patch = np.zeros((y1 - y0, x1 - x0, 3), dtype=np.uint8)
            hsv_patch[:, :, 0] = 92
            hsv_patch[:, :, 1] = 200
            hsv_patch[:, :, 2] = 200
            synthetic[y0:y1, x0:x1] = cv2.cvtColor(
                hsv_patch, cv2.COLOR_HSV2BGR
            )
            result = classifier.classify(synthetic)
            self.assertEqual(result["state"], "green")
            self.assertTrue(result["visible"])

    def test_fixed_detector_pick_tcp_uses_taught_pose_and_consistent_relative(
        self,
    ) -> None:
        """Use taught detector grasp TCP without corrupting self.relative."""
        config = plant_config(Plant())
        settings = config["online_backend"]
        taught_tcp = np.array(
            [
                [-0.99938041, -0.03519628, -0.00009125, 0.01245930],
                [-0.03519640, 0.99937706, 0.00259104, -0.05225886],
                [0.0, 0.00259265, -0.99999664, 0.06820500],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        u, _, vt = np.linalg.svd(taught_tcp[:3, :3])
        taught_tcp[:3, :3] = u @ vt
        if np.linalg.det(taught_tcp[:3, :3]) < 0:
            u[:, -1] *= -1
            taught_tcp[:3, :3] = u @ vt
        grasp_nominal = live_scene.rigid(
            settings["arms"]["destination_arm"]["T_usb_controller_tcp"]
        )
        expected_pickup = live_scene.rigid(
            taught_tcp @ np.linalg.inv(grasp_nominal)
        )
        expected_pickup[0, 3] = taught_tcp[0, 3]
        expected_pickup[1, 3] = taught_tcp[1, 3]
        expected_pickup[2, 3] = 0.04243
        expected_relative = np.linalg.inv(
            np.linalg.inv(expected_pickup) @ taught_tcp
        )
        settings["grasp_contact_clearance_m"] = 0.03
        settings["minimum_lift_m"] = 0.035
        settings["wrist_grasp_verification"] = {
            "enabled": True,
            "micro_lift_m": 0.008,
        }
        settings["detector_pick_tcp_target"] = {
            "enabled": True,
            "role": "destination_arm",
            "source": "operator_taught_20261212",
            "above_offset_m": 0.13,
            "seated_usb_z_world_m": 0.04243,
            "T_world_controller_tcp": taught_tcp.tolist(),
        }
        biased_usb = live_scene.Usb(
            "usb_0",
            (0, 0),
            "detector",
            pose(0.020, -0.044, 0.040),
            pose_measured=False,
            pose_source="registered_slot_after_bundle_occupancy",
        )
        observation = live_scene.Observation(
            "det-frame",
            1.0,
            {"detector": np.eye(4)},
            {"source": {}, "output": {}},
            {"usb_0": biased_usb},
            {"state": "green", "visible": True},
            "bundle_head_rgbd",
        )
        backend = object.__new__(online_backend.OnlineBackend)
        backend.config = config
        backend.settings = settings
        backend.selected = biased_usb
        backend.source_pickup_pose = None
        backend.observation = observation
        backend.relative = None
        backend.expected = {"usb_0": "detector"}
        backend.wrist = mock.Mock()
        backend.planner = mock.Mock()
        backend._record = mock.Mock()
        backend._observe = mock.Mock(return_value=observation)
        backend._transit = mock.Mock()
        backend._gripper = mock.Mock()
        backend._refine_fixture_with_wrist = mock.Mock(return_value=True)
        backend._verify_wrist_grasp = mock.Mock()
        backend._verify_grasp_lift = mock.Mock()
        moved_targets: list[np.ndarray] = []

        def fake_move(
            role: str,
            target: np.ndarray,
            *,
            insertion: bool = False,
            smooth_approach: bool = False,
            smooth_direct: bool = False,
            thickness_offsets_m: tuple[float, ...] = (0.0,),
        ) -> np.ndarray:
            del (
                role,
                insertion,
                smooth_approach,
                smooth_direct,
                thickness_offsets_m,
            )
            moved_targets.append(target.copy())
            return target.copy()

        backend._move = mock.Mock(side_effect=fake_move)
        backend._probe_grasp_contact = mock.Mock(return_value=taught_tcp.copy())
        motion = mock.Mock()
        backend._motion = mock.Mock(return_value=motion)

        backend._pick("destination_arm", "detector")

        backend._observe.assert_called_once_with(fit_active=False)
        backend._refine_fixture_with_wrist.assert_not_called()
        backend.planner._inside.assert_called_once()
        np.testing.assert_allclose(
            backend.planner._inside.call_args.args[1], taught_tcp
        )
        self.assertEqual(len(moved_targets), 4)
        # 0: approach (+0.13 m), 1: descent (+0.03 m),
        # 2: micro_lift (+0.008 m), 3: full lift (+0.13 m).
        self.assertAlmostEqual(
            moved_targets[0][2, 3], taught_tcp[2, 3] + 0.13, places=6
        )
        self.assertAlmostEqual(
            moved_targets[1][2, 3], taught_tcp[2, 3] + 0.03, places=6
        )
        self.assertAlmostEqual(
            moved_targets[2][2, 3], taught_tcp[2, 3] + 0.008, places=6
        )
        self.assertTrue(
            backend._move.call_args_list[1].kwargs["smooth_direct"]
        )
        self.assertFalse(
            backend._move.call_args_list[2].kwargs.get("smooth_direct", False)
        )
        self.assertTrue(
            backend._move.call_args_list[3].kwargs["smooth_direct"]
        )
        self.assertAlmostEqual(
            moved_targets[3][2, 3], taught_tcp[2, 3] + 0.13, places=6
        )
        np.testing.assert_allclose(
            moved_targets[1][:2, 3], taught_tcp[:2, 3], atol=1e-7
        )
        self.assertAlmostEqual(
            backend.relative[2, 3], 0.068205 - 0.04243, places=5
        )
        np.testing.assert_allclose(
            backend.observation.objects["usb_0"].world_pose,
            expected_pickup,
            atol=1e-7,
        )
        np.testing.assert_allclose(
            backend.relative, expected_relative, atol=1e-7
        )
        # Planner saw updated pickup pose before descent and exact relative
        # after closing the jaw.
        self.assertEqual(backend.planner.update.call_count, 2)
        first_obs = backend.planner.update.call_args_list[0].args[0]
        np.testing.assert_allclose(
            first_obs.objects["usb_0"].world_pose,
            expected_pickup,
            atol=1e-7,
        )
        np.testing.assert_allclose(
            backend.planner.update.call_args_list[1].kwargs["relative"],
            expected_relative,
            atol=1e-7,
        )

    def test_fixed_detector_pick_above_fallback_and_validation(self) -> None:
        """Validate detector_pick_tcp_target settings and above fallback."""
        config = plant_config(Plant())
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = {
            "minimum_lift_m": 0.035,
            "detector_pick_tcp_target": {
                "enabled": True,
                "role": "destination_arm",
                "T_world_controller_tcp": np.eye(4).tolist(),
            },
        }
        contact = pose(0.01, -0.05, 0.068)
        descent = pose(0.01, -0.05, 0.098)
        backend._above = mock.Mock(return_value=pose(0.01, -0.05, 0.197))

        result = backend._pick_above(
            "destination_arm", "detector", descent, fixed_contact=contact
        )
        self.assertAlmostEqual(result[2, 3], 0.197, places=6)
        np.testing.assert_allclose(backend._above.call_args.args[1], contact)

        config["online_backend"]["detector_pick_tcp_target"] = {
            "enabled": True,
            "role": "source_arm",
            "above_offset_m": 0.01,
            "seated_usb_z_world_m": 0.002,
            "T_world_controller_tcp": [[1.0, 0.0], [0.0, 1.0]],
        }
        report = "\n".join(
            real_runtime.validate_hardware(config, commissioning=True)
        )
        self.assertIn(
            "online_backend.detector_pick_tcp_target.role "
            "must be destination_arm",
            report,
        )
        self.assertIn(
            "online_backend.detector_pick_tcp_target.T_world_controller_tcp",
            report,
        )
        self.assertIn(
            "online_backend.detector_pick_tcp_target.above_offset_m "
            "must be in 0.035..0.25",
            report,
        )
        self.assertIn(
            "online_backend.detector_pick_tcp_target.seated_usb_z_world_m "
            "must be in 0.01..0.15",
            report,
        )

    def test_fixed_detector_pick_falls_back_to_registered_usb_z(self) -> None:
        """Use registered detector USB Z when seated_usb_z_world_m is unset."""
        config = plant_config(Plant())
        settings = config["online_backend"]
        taught_tcp = pose(0.012459, -0.052259, 0.068205)
        taught_tcp[:3, :3] = np.diag([-1.0, 1.0, -1.0])
        settings["detector_pick_tcp_target"] = {
            "enabled": True,
            "role": "destination_arm",
            "T_world_controller_tcp": taught_tcp.tolist(),
        }
        detector_fixture = pose(0.0012, -0.0555, -0.000169)
        observation = live_scene.Observation(
            "det-fallback",
            1.0,
            {"detector": detector_fixture},
            {"source": {}, "output": {}},
            {},
            {},
            "bundle_head_rgbd",
        )
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = settings
        pickup_pose, source = backend._fixed_detector_pick_usb_pose(
            "destination_arm", taught_tcp, observation
        )
        expected_z = (
            detector_fixture
            @ live_scene.rigid(settings["T_detector_usb_target"])
        )[2, 3]
        self.assertEqual(source, "registered_detector_usb_target")
        np.testing.assert_allclose(
            pickup_pose[:2, 3], taught_tcp[:2, 3], atol=1e-7
        )
        self.assertAlmostEqual(pickup_pose[2, 3], expected_z, places=6)

    def test_output_placement_compensates_head_anchor_and_skips_wrist_xy(
        self,
    ) -> None:
        """Compensate head-camera XY drift and keep right-wrist depth-only."""
        config = plant_config(Plant())
        settings = config["online_backend"]
        settings.setdefault("insertion", {})[
            "use_output_head_anchor_offset"
        ] = True
        taught_tcp = pose(0.012459, -0.052259, 0.068205)
        taught_tcp[:3, :3] = np.diag([-1.0, 1.0, -1.0])
        settings["detector_pick_tcp_target"] = {
            "enabled": True,
            "role": "destination_arm",
            "seated_usb_z_world_m": 0.04243,
            "T_world_controller_tcp": taught_tcp.tolist(),
        }
        settings["arms"]["destination_arm"]["T_usb_controller_tcp"] = [
            [1.0, 0.0, 0.0, 0.000598],
            [0.0, 0.0, -1.0, 0.011076],
            [0.0, 1.0, 0.0, 0.002677],
            [0.0, 0.0, 0.0, 1.0],
        ]
        settings["T_detector_usb_target"] = [
            [1.0, 0.0, 0.0, -0.015],
            [0.0, 0.0, -1.0, -0.008],
            [0.0, 1.0, 0.0, 0.0405],
            [0.0, 0.0, 0.0, 1.0],
        ]
        detector_fixture = np.array(
            [
                [-1.0, 0.0, 0.0, 0.0012],
                [0.0, -1.0, 0.0, -0.0555],
                [0.0, 0.0, 1.0, -0.000169],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        output_fixture = pose(0.177166, -0.047373, -0.000169)
        slot_usb = pose(0.126231, 0.002693, 0.021331)
        slot_usb[:3, :3] = np.array(
            [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]
        )
        selected = live_scene.Usb(
            "usb_0", (0, 0), "destination_arm", slot_usb.copy(), True
        )
        observation = live_scene.Observation(
            "out-frame",
            time.time(),
            {"detector": detector_fixture, "output": output_fixture},
            {"source": {}, "output": {(0, 0): slot_usb.copy()}},
            {"usb_0": selected},
            {},
            "bundle_head_rgbd",
        )
        backend = object.__new__(online_backend.OnlineBackend)
        backend.config = config
        backend.settings = settings
        backend.selected = selected
        backend.observation = observation
        backend.planner = None
        backend._record = mock.Mock()
        pickup_pose, _ = backend._fixed_detector_pick_usb_pose(
            "destination_arm", taught_tcp, observation
        )
        backend.relative = np.linalg.inv(
            np.linalg.inv(pickup_pose) @ taught_tcp
        )
        motion = mock.Mock()
        motion.world_tcp.return_value = taught_tcp.copy()
        backend._motion = mock.Mock(return_value=motion)

        chosen_usb, chosen_tcp = backend._select_placement_target(
            "destination_arm", slot_usb, location="output"
        )
        head_det_usb = detector_fixture @ live_scene.rigid(
            settings["T_detector_usb_target"]
        )
        expected_delta = taught_tcp[:2, 3] - head_det_usb[:2, 3]
        np.testing.assert_allclose(
            chosen_usb[:2, 3], slot_usb[:2, 3] + expected_delta, atol=1e-6
        )
        self.assertAlmostEqual(
            chosen_tcp[2, 3], 0.021331 + (0.068205 - 0.04243), places=4
        )
        backend._record.assert_any_call(
            "output_head_anchor_offset_applied",
            role="destination_arm",
            location="output",
            head_detector_usb_xy_m=mock.ANY,
            taught_detector_pick_xy_m=mock.ANY,
            raw_delta_xy_m=mock.ANY,
            applied_delta_xy_m=mock.ANY,
            clamped=False,
            original_target_usb_xy_m=mock.ANY,
            compensated_target_usb_xy_m=mock.ANY,
        )
        # Excess drift beyond 15 mm is clamped safely.
        far_detector = detector_fixture.copy()
        far_detector[0, 3] += 0.03
        backend.observation = dataclasses.replace(
            observation,
            fixtures={"detector": far_detector, "output": output_fixture},
        )
        clamped_usb, _ = backend._select_placement_target(
            "destination_arm", slot_usb, location="output"
        )
        shift = np.linalg.norm(clamped_usb[:2, 3] - slot_usb[:2, 3])
        self.assertAlmostEqual(
            shift, online_backend.OUTPUT_HEAD_ANCHOR_MAX_OFFSET_M, places=6
        )
        backend.observation = observation

        # Right-wrist output refinement must keep head XY (depth only).
        backend.settings.setdefault("scene", {})["fixtures"] = {
            "output": {"slots": []}
        }
        backend.settings["wrist_fixture_refinement"] = {
            "enabled": True,
            "minimum_consecutive_matches": 1,
            "allow_head_registration_fallback": True,
        }
        backend.wrist = mock.Mock(
            settings={
                "maximum_tcp_drift_m": 0.001,
                "maximum_tcp_drift_rad": 0.01,
            }
        )
        backend.source = mock.Mock()
        biased_wrist_output = pose(0.164, -0.041, 0.0005)
        backend.source.refine_wrist.return_value = {
            "T_world_fixture": biased_wrist_output.tolist(),
            "frame_id": "rw-1",
        }
        backend.cameras = mock.Mock()
        cam_name = config["perception"]["camera_role_mapping"][
            "destination_arm"
        ]
        cam_pos = config["perception"]["cameras"][cam_name]["position"]
        backend.cameras.snapshot_by_position.return_value = {
            cam_pos: mock.Mock()
        }
        backend._wait_wrist_stable = mock.Mock()
        backend._save_wrist_evidence = mock.Mock()
        backend.expected = {"usb_0": "destination_arm"}

        self.assertTrue(
            backend._refine_fixture_with_wrist("destination_arm", "output")
        )
        np.testing.assert_allclose(
            backend.observation.fixtures["output"][:2, 3],
            output_fixture[:2, 3],
            atol=1e-7,
        )
        self.assertAlmostEqual(
            backend.observation.fixtures["output"][2, 3], 0.0005, places=6
        )
        backend._record.assert_any_call(
            "wrist_fixture_depth_only",
            role="destination_arm",
            fixture="output",
            measured_T_world_fixture=mock.ANY,
            applied_T_world_fixture=mock.ANY,
        )

    def test_resume_residual_checks_live_tray_and_applies_once(self) -> None:
        """Accept only finite, bounded offsets from the same partial tray."""
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = {"slide": {"search_mode": "heuristic"}}
        backend._record = mock.Mock()
        backend.complete = {"usb_0", "usb_1"}
        backend._learned_insertion_residual = {}
        fixture = np.eye(4)
        scene = live_scene.Observation(
            "frame", time.time(), {"output": fixture}, {}, {}, {}, "test"
        )
        backend.observation = scene
        history = {
            "count": 2,
            "run": "prior",
            "inventory": sorted(backend.complete),
            "fixture_pose": fixture.tolist(),
            "local_xy_m": [-0.002, 0.003],
        }
        for invalid in (
            {"count": 1},
            {"inventory": ["usb_1", "usb_2"]},
            {"local_xy_m": [np.nan, 0.002]},
            {"local_xy_m": [0.005, 0.005]},
            {"fixture_pose": pose(0.02, 0, 0).tolist()},
            {"fixture_pose": np.diag([-1, -1, 1, 1]).tolist()},
        ):
            with self.subTest(invalid=invalid):
                backend._output_history = {**history, **invalid}
                backend._resume_output_residual(scene)
                self.assertFalse(backend._learned_insertion_residual)
        backend._output_history = history
        backend._resume_output_residual(scene)
        target = pose(0.1, 0.2, 0.3)
        apply = backend._apply_learned_insertion_residual
        for _ in range(2):
            adjusted = apply("destination_arm", target, location="output")
            np.testing.assert_allclose(adjusted, pose(0.098, 0.203, 0.3))
        np.testing.assert_allclose(
            apply("source_arm", target, location="detector"), target
        )

    def test_compensated_output_skips_anchor_and_learns_residual(
        self,
    ) -> None:
        """Avoid double compensation and learn a tray-local XY offset."""
        config = plant_config(Plant())
        config["perception"]["T_world_head_camera_compensated"] = (
            np.eye(4).tolist()
        )
        settings = config["online_backend"]
        settings["slide"] = {"search_mode": "heuristic"}
        taught_tcp = pose(0.012459, -0.052259, 0.068205)
        taught_tcp[:3, :3] = np.diag([-1.0, 1.0, -1.0])
        settings["detector_pick_tcp_target"] = {
            "enabled": True,
            "role": "destination_arm",
            "seated_usb_z_world_m": 0.04243,
            "T_world_controller_tcp": taught_tcp.tolist(),
        }
        settings["arms"]["destination_arm"]["T_usb_controller_tcp"] = [
            [1.0, 0.0, 0.0, 0.000598],
            [0.0, 0.0, -1.0, 0.011076],
            [0.0, 1.0, 0.0, 0.002677],
            [0.0, 0.0, 0.0, 1.0],
        ]
        settings["T_detector_usb_target"] = [
            [1.0, 0.0, 0.0, -0.015],
            [0.0, 0.0, -1.0, -0.008],
            [0.0, 1.0, 0.0, 0.0405],
            [0.0, 0.0, 0.0, 1.0],
        ]
        detector_fixture = np.array(
            [
                [-1.0, 0.0, 0.0, 0.0012],
                [0.0, -1.0, 0.0, -0.0555],
                [0.0, 0.0, 1.0, -0.000169],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        output_fixture = pose(0.177166, -0.047373, -0.000169)
        slot_usb = pose(0.126231, 0.002693, 0.021331)
        slot_usb[:3, :3] = np.array(
            [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]
        )
        selected = live_scene.Usb(
            "usb_0", (0, 0), "destination_arm", slot_usb.copy(), True
        )
        observation = live_scene.Observation(
            "out-frame",
            time.time(),
            {"detector": detector_fixture, "output": output_fixture},
            {"source": {}, "output": {(0, 0): slot_usb.copy()}},
            {"usb_0": selected},
            {},
            "bundle_head_rgbd",
        )
        backend = object.__new__(online_backend.OnlineBackend)
        backend.config = config
        backend.settings = settings
        backend.selected = selected
        backend.observation = observation
        backend.planner = None
        backend._record = mock.Mock()
        pickup_pose, _ = backend._fixed_detector_pick_usb_pose(
            "destination_arm", taught_tcp, observation
        )
        backend.relative = np.linalg.inv(
            np.linalg.inv(pickup_pose) @ taught_tcp
        )
        motion = mock.Mock()
        motion.world_tcp.return_value = taught_tcp.copy()
        backend._motion = mock.Mock(return_value=motion)

        chosen_usb, _ = backend._select_placement_target(
            "destination_arm", slot_usb, location="output"
        )
        np.testing.assert_allclose(
            chosen_usb[:2, 3], slot_usb[:2, 3], atol=1e-7
        )

        backend._update_learned_insertion_residual(
            "output",
            {
                "outcome": "reached",
                "role": "destination_arm",
                "fixture": "output",
                "fixture_at_insertion": output_fixture,
                "offset_xy_m": [0.0025, -0.001, 0.0],
            },
        )
        # Rotate output tray by 3 deg (within 5 deg continuity limit).
        theta = np.deg2rad(3.0)
        rot_fixture = output_fixture.copy()
        rot_fixture[:2, :2] = [
            [np.cos(theta), -np.sin(theta)],
            [np.sin(theta), np.cos(theta)],
        ]
        backend.observation = dataclasses.replace(
            observation,
            fixtures={"detector": detector_fixture, "output": rot_fixture},
        )
        learned_usb, _ = backend._select_placement_target(
            "destination_arm", slot_usb, location="output"
        )
        expected_local = 0.8 * np.array([0.0025, -0.001])
        expected_world = rot_fixture[:2, :2] @ expected_local
        np.testing.assert_allclose(
            learned_usb[:2, 3], slot_usb[:2, 3] + expected_world, atol=1e-6
        )

        # Moving the output tray by >10 mm resets the learned residual.
        moved_fixture = output_fixture.copy()
        moved_fixture[0, 3] += 0.02
        backend.observation = dataclasses.replace(
            observation,
            fixtures={"detector": detector_fixture, "output": moved_fixture},
        )
        reset_usb, _ = backend._select_placement_target(
            "destination_arm", slot_usb, location="output"
        )
        np.testing.assert_allclose(reset_usb[:2, 3], slot_usb[:2, 3], atol=1e-7)

    def test_detector_vertical_lift_allows_online_test_support_contact(
        self,
    ) -> None:
        """Map detector pickup location to online_test_* MuJoCo geoms."""
        planner = object.__new__(registered_motion.RegisteredPlanner)
        planner._checks = 0
        planner._active = "usb_0"
        planner._held_role = "destination_arm"
        planner._relative = None
        planner._arm_geoms = {"destination_arm": np.zeros(3, dtype=bool)}
        planner.online = {}
        planner.q = {"destination_arm": slice(0, 1)}
        planner.config = {"arms": {"destination_arm": {"model_arm": "right"}}}
        planner.settings = {"collision_margin_m": 0.001}
        planner._observation = live_scene.Observation(
            "det-lift",
            1.0,
            {"detector": np.eye(4)},
            {"source": {}, "output": {}},
            {
                "usb_0": live_scene.Usb(
                    "usb_0", (0, 0), "detector", np.eye(4), True
                )
            },
            {},
            "bundle_head_rgbd",
        )
        model = mock.Mock()
        usb = mock.Mock(id=1)
        usb.name = "online_usb_0"
        lid = mock.Mock(id=2)
        lid.name = "online_test_cad_lid_1"
        model.geom.side_effect = {1: usb, 2: lid, usb.name: usb}.__getitem__
        contact = mock.Mock(geom1=1, geom2=2, dist=-0.002)
        contacts = mock.MagicMock(
            geom=np.array([[1, 2]]), dist=np.array([contact.dist])
        )
        contacts.__getitem__.return_value = contact
        data = mock.Mock(qpos=np.zeros(1), contact=contacts)
        planner.model = model
        planner.data = data

        with (
            mock.patch.object(registered_motion.mujoco, "mj_kinematics"),
            mock.patch.object(registered_motion.mujoco, "mj_forward"),
        ):
            planner._valid(
                "destination_arm",
                np.zeros(1),
                allow_held_support_contact=True,
            )
            with self.assertRaisesRegex(
                ValueError, "collision online_usb_0 / online_test_cad_lid_1"
            ):
                planner._valid(
                    "destination_arm",
                    np.zeros(1),
                    allow_held_support_contact=False,
                )

    def test_detector_learned_residual_and_detector_slide_override(
        self,
    ) -> None:
        """Apply detector_slide overrides and bounded detector XY residuals."""
        config = plant_config(Plant())
        settings = config["online_backend"]
        settings["slide"] = {
            "search_mode": "heuristic",
            "radius_m": 0.006,
            "slide_speed_m_s": 0.014,
            "target_z_tolerance_m": 0.003,
        }
        settings["detector_slide"] = {
            "radius_m": 0.0045,
            "slide_speed_m_s": 0.010,
            "target_z_tolerance_m": 0.002,
        }
        fixed_tcp = pose(0.0085, -0.04855, 0.0535)
        fixed_tcp[:3, :3] = np.diag([1.0, -1.0, -1.0])
        settings["insertion"] = {
            "mode": "bundle_force_position",
            "tray_target_depth_m": 0.0095,
            "detector_target_depth_m": 0.0105,
            "clearance_m": 0.006,
            "detector_tcp_target": {
                "enabled": True,
                "role": "source_arm",
                "source": "calibrated_test",
                "T_world_controller_tcp": fixed_tcp.tolist(),
            },
        }
        detector_fixture = np.array(
            [
                [-1.0, 0.0, 0.0, 0.0],
                [0.0, -1.0, 0.0, -0.058],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        selected = live_scene.Usb(
            "usb_0", (0, 0), "source_arm", np.eye(4), True
        )
        observation = live_scene.Observation(
            "det-frame",
            time.time(),
            {"detector": detector_fixture, "output": np.eye(4)},
            {"source": {}, "output": {}},
            {"usb_0": selected},
            {},
            "bundle_head_rgbd",
        )
        backend = object.__new__(online_backend.OnlineBackend)
        backend.config = config
        backend.settings = settings
        backend.selected = selected
        backend.observation = observation
        backend.relative = np.eye(4)
        backend.planner = None
        backend._record = mock.Mock()
        backend._learned_insertion_residual = {}

        det_slide = bundle_slide.Settings.load(
            backend._slide_config("detector")
        )
        out_slide = bundle_slide.Settings.load(backend._slide_config("output"))
        self.assertAlmostEqual(det_slide.radius_m, 0.0045)
        self.assertAlmostEqual(det_slide.slide_speed_m_s, 0.010)
        self.assertAlmostEqual(det_slide.target_z_tolerance_m, 0.002)
        self.assertAlmostEqual(out_slide.radius_m, 0.006)
        self.assertAlmostEqual(out_slide.target_z_tolerance_m, 0.003)
        self.assertAlmostEqual(out_slide.slide_speed_m_s, 0.014)

        # Out-of-radius detector stop is recorded and ignored for learning.
        motion = mock.Mock()
        motion.bundle_insert.return_value = {
            "outcome": "reached",
            "target_depth_m": 0.0105,
            "measured_insertion_m": 0.0102,
            "offset_xy_m": [0.0052, 0.0, 0.0],
            "stop_confirmation": {"target_z_confirmed": True},
        }
        backend._bundle_insert(
            motion,
            "source_arm",
            "detector",
            "detector",
            fixed_tcp,
            np.array([0.0, 0.0, 1.0]),
            pose(0.0085, -0.04855, 0.070),
            0.0105,
            det_slide,
            0.006,
        )
        self.assertTrue(
            backend._last_insertion_evidence["outside_search_radius"]
        )
        backend._update_learned_insertion_residual(
            "detector", backend._last_insertion_evidence
        )
        self.assertEqual(backend._learned_insertion_residual, {})

        # In-radius verified detector insertion shifts subsequent fixed target.
        motion.bundle_insert.return_value = {
            "outcome": "reached",
            "target_depth_m": 0.0105,
            "measured_insertion_m": 0.0104,
            "offset_xy_m": [0.001, -0.0005, 0.0],
            "stop_confirmation": {"target_z_confirmed": True},
        }
        backend._bundle_insert(
            motion,
            "source_arm",
            "detector",
            "detector",
            fixed_tcp,
            np.array([0.0, 0.0, 1.0]),
            pose(0.0085, -0.04855, 0.070),
            0.0105,
            det_slide,
            0.006,
        )
        backend._update_learned_insertion_residual(
            "detector", backend._last_insertion_evidence
        )
        _, chosen_tcp = backend._select_placement_target(
            "source_arm", np.eye(4), location="detector"
        )
        np.testing.assert_allclose(
            chosen_tcp[:2, 3],
            [0.0085 + 0.0008, -0.04855 - 0.0004],
            atol=1e-7,
        )
        # Output placement remains unaffected by detector residual.
        target_out = pose(0.1, 0.2, 0.3)
        np.testing.assert_allclose(
            backend._apply_learned_insertion_residual(
                "destination_arm", target_out, location="output"
            ),
            target_out,
        )

        # real_runtime validates detector_slide overrides.
        self.assertFalse(
            any(
                "detector_slide" in gap
                for gap in real_runtime.validate_hardware(
                    config, commissioning=True
                )
            )
        )
        bad_config = json.loads(json.dumps(config))
        bad_config["online_backend"]["detector_slide"] = {"radius_m": -1.0}
        self.assertTrue(
            any(
                "online_backend.detector_slide" in gap
                for gap in real_runtime.validate_hardware(
                    bad_config, commissioning=True
                )
            )
        )

    def _visual_servo_backend(
        self,
        *,
        role: str,
        location: str,
        target_tcp: np.ndarray,
        closed_loop: bool = False,
    ) -> tuple[online_backend.OnlineBackend, mock.Mock, list[np.ndarray]]:
        """Build an OnlineBackend configured for placement visual servoing."""
        config = plant_config(Plant())
        settings = config["online_backend"]
        settings["slide"] = {
            "search_mode": "heuristic",
            "radius_m": 0.006,
            "slide_speed_m_s": 0.014,
            "target_z_tolerance_m": 0.003,
        }
        settings["insertion"].update(
            mode="bundle_force_position",
            detector_target_depth_m=0.0105,
            tray_target_depth_m=0.0095,
            clearance_m=0.006,
            wrist_visual_servo=True,
            wrist_visual_servo_clearance_m=0.040,
            wrist_visual_servo_max_correction_m=0.010,
            wrist_visual_servo_max_sample_spread_m=0.0015,
        )
        if location == "detector":
            settings["insertion"]["detector_tcp_target"] = {
                "enabled": True,
                "role": "source_arm",
                "source": "calibrated_test",
                "T_world_controller_tcp": target_tcp.tolist(),
            }
        settings["wrist_fixture_refinement"]["enabled"] = closed_loop
        backend = object.__new__(online_backend.OnlineBackend)
        backend.config = config
        backend.settings = settings
        backend.selected = live_scene.Usb(
            "usb_0", (0, 0), role, pose(-0.2, 0.0, 0.02), True
        )
        backend.relative = np.eye(4)
        backend.relative[2, 3] = 0.011
        backend.wrist = mock.Mock(
            enabled=True,
            transforms={
                "source_arm": np.eye(4),
                "destination_arm": np.eye(4),
            },
        )
        backend.observation = live_scene.Observation(
            "servo-scene",
            time.time(),
            {"detector": np.eye(4), "output": np.eye(4)},
            {"source": {}, "output": {}},
            {"usb_0": backend.selected},
            {},
            "bundle_head_rgbd",
        )
        backend.planner = None
        backend.policy = mock.Mock(approach_height_m=0.16)
        backend.expected = {"usb_0": location}
        backend._learned_insertion_residual = {}
        backend._record = mock.Mock()
        backend._target = mock.Mock(
            return_value=target_tcp @ backend.relative
        )
        backend._select_placement_target = mock.Mock(
            return_value=(target_tcp @ backend.relative, target_tcp.copy())
        )
        backend._fit_placement_tcp_to_envelope = mock.Mock(
            side_effect=lambda _role, candidate: candidate.copy()
        )
        backend._refine_fixture_with_wrist = mock.Mock(return_value=True)
        backend._refine_held_xy_with_wrist = mock.Mock(return_value=True)
        backend._prealign_placement = mock.Mock()
        backend._transit = mock.Mock()
        backend._wait_wrist_stable = mock.Mock()
        backend._save_wrist_evidence = mock.Mock()
        backend._gripper = mock.Mock()
        backend._park = mock.Mock()
        backend._stable = mock.Mock()
        backend._verify_placement_release = mock.Mock()

        current_tcp = [target_tcp.copy()]
        moved_poses: list[np.ndarray] = []

        def _record_move(_role: str, target_pose: np.ndarray, **_kw: Any):
            moved_poses.append(target_pose.copy())
            current_tcp[0] = target_pose.copy()

        backend._move = mock.Mock(side_effect=_record_move)
        motion = mock.Mock()
        motion.world_tcp.side_effect = lambda _role: current_tcp[0].copy()
        motion.bundle_insert.return_value = {
            "outcome": "reached",
            "target_depth_m": 0.0105 if location == "detector" else 0.0095,
            "measured_insertion_m": 0.0104,
            "offset_xy_m": [0.001, -0.0005, 0.0],
            "stop_confirmation": {"target_z_confirmed": True},
        }
        backend._motion = mock.Mock(return_value=motion)

        cam_name = config["perception"]["camera_role_mapping"][role]
        cam_pos = config["perception"]["cameras"][cam_name]["position"]
        fake_frame = camera.Frame(
            color=np.zeros((16, 16, 3), dtype=np.uint8),
            depth=np.ones((16, 16), dtype=np.uint16),
            timestamp=1.0,
            color_intrinsics=(600.0, 600.0, 8.0, 8.0),
            depth_scale_m=0.001,
            frame_id="wrist-servo-0",
            depth_aligned_to_color=True,
        )
        backend.cameras = mock.Mock()
        backend.cameras.snapshot_by_position.return_value = {
            cam_pos: fake_frame
        }
        return backend, motion, moved_poses

    def test_place_visual_servo_compensates_detector_and_output(
        self,
    ) -> None:
        """Compensate XY before insertion and include delta in residual."""
        # 1. Detector with closed-loop descent stopping directly at servo Z.
        det_tcp = pose(0.010, -0.050, 0.0535)
        det_tcp[:3, :3] = np.diag([1.0, -1.0, -1.0])
        backend, motion, moved = self._visual_servo_backend(
            role="source_arm",
            location="detector",
            target_tcp=det_tcp,
            closed_loop=True,
        )
        estimates = [
            wrist_visual_servo.VisualServoEstimate(
                delta_xy_world_m=np.array([0.0020, -0.0012]),
                usb_world_m=np.array([0.008, -0.0488, 0.09]),
                opening_world_m=np.array([0.010, -0.050, 0.034]),
                usb_scanlines=12,
                opening_uv=(320.0, 240.0),
                opening_bbox_wh=(16, 28),
                surface_z_world_m=0.034,
                frame_id="det-f1",
            ),
            wrist_visual_servo.VisualServoEstimate(
                delta_xy_world_m=np.array([0.0024, -0.0010]),
                usb_world_m=np.array([0.0076, -0.0490, 0.09]),
                opening_world_m=np.array([0.010, -0.050, 0.034]),
                usb_scanlines=12,
                opening_uv=(320.0, 240.0),
                opening_bbox_wh=(16, 28),
                surface_z_world_m=0.034,
                frame_id="det-f2",
            ),
        ]
        with mock.patch.object(
            wrist_visual_servo,
            "estimate_insertion_xy_error",
            side_effect=estimates,
        ):
            backend._place("source_arm", "detector")

        servo_z = 0.0535 + 0.0105 + 0.040
        servo_moves = [
            pose_m for pose_m in moved if abs(pose_m[2, 3] - servo_z) < 1e-4
        ]
        self.assertEqual(len(servo_moves), 1)
        insert_target = motion.bundle_insert.call_args.args[1]
        clear_z = 0.0535 + 0.0105 + 0.006
        clear_moves = [
            pose_m for pose_m in moved if abs(pose_m[2, 3] - clear_z) < 1e-4
        ]
        self.assertEqual(len(clear_moves), 1)
        expected_xy = np.array([0.010 + 0.0022, -0.050 - 0.0011])
        np.testing.assert_allclose(
            insert_target[:2, 3], expected_xy, atol=1e-6
        )
        np.testing.assert_allclose(
            clear_moves[0][:2, 3], expected_xy, atol=1e-6
        )
        events = [call.args[0] for call in backend._record.call_args_list]
        self.assertIn("placement_visual_servo_applied", events)

        # _place() updates the learned residual with servo delta + search XY.
        learned = backend._learned_insertion_residual["detector"]["local_xy_m"]
        np.testing.assert_allclose(
            learned,
            0.8 * np.array([0.0022 + 0.001, -0.0011 - 0.0005]),
            atol=1e-6,
        )

        # 2. Output tray moves smoothly to servo hover and compensates XY.
        out_tcp = pose(0.080, 0.120, 0.036)
        out_tcp[:3, :3] = np.diag([1.0, -1.0, -1.0])
        out_backend, out_motion, out_moved = self._visual_servo_backend(
            role="destination_arm",
            location="output",
            target_tcp=out_tcp,
            closed_loop=False,
        )
        out_est = wrist_visual_servo.VisualServoEstimate(
            delta_xy_world_m=np.array([-0.0018, 0.0026]),
            usb_world_m=np.array([0.0818, 0.1174, 0.075]),
            opening_world_m=np.array([0.080, 0.120, 0.012]),
            usb_scanlines=10,
            opening_uv=(310.0, 260.0),
            opening_bbox_wh=(14, 24),
            surface_z_world_m=0.012,
            frame_id="out-f1",
        )
        with mock.patch.object(
            wrist_visual_servo,
            "estimate_insertion_xy_error",
            side_effect=[out_est, out_est],
        ):
            out_backend._place("destination_arm", "output")

        out_servo_z = 0.036 + 0.0095 + 0.040
        self.assertTrue(
            any(abs(p[2, 3] - out_servo_z) < 1e-4 for p in out_moved)
        )
        out_insert_target = out_motion.bundle_insert.call_args.args[1]
        np.testing.assert_allclose(
            out_insert_target[:2, 3],
            [0.080 - 0.0018, 0.120 + 0.0026],
            atol=1e-6,
        )
        out_events = [
            call.args[0] for call in out_backend._record.call_args_list
        ]
        self.assertIn("placement_visual_servo_applied", out_events)

    def test_place_visual_servo_skips_cleanly_on_error_spread_or_limit(
        self,
    ) -> None:
        """Fall back to original target without failing when servo skips."""
        out_tcp = pose(0.080, 0.120, 0.036)
        out_tcp[:3, :3] = np.diag([1.0, -1.0, -1.0])

        def _make_est(dx: float, dy: float) -> Any:
            return wrist_visual_servo.VisualServoEstimate(
                delta_xy_world_m=np.array([dx, dy]),
                usb_world_m=np.array([0.080, 0.120, 0.075]),
                opening_world_m=np.array([0.080 + dx, 0.120 + dy, 0.012]),
                usb_scanlines=10,
                opening_uv=(310.0, 260.0),
                opening_bbox_wh=(14, 24),
                surface_z_world_m=0.012,
                frame_id="out-skip",
            )

        cases = [
            ("error", ValueError("feature missing")),
            (
                "spread",
                [
                    _make_est(0.003, 0.0),
                    _make_est(-0.003, 0.0),
                    _make_est(0.003, 0.0),
                    _make_est(-0.003, 0.0),
                ],
            ),
            (
                "limit",
                [_make_est(0.015, 0.0), _make_est(0.015, 0.0)],
            ),
        ]
        for name, side_effect in cases:
            with self.subTest(case=name):
                backend, motion, _ = self._visual_servo_backend(
                    role="destination_arm",
                    location="output",
                    target_tcp=out_tcp,
                    closed_loop=False,
                )
                backend._last_placement_visual_servo_world = {
                    "output": np.array([0.005, 0.005, 0.0])
                }
                with mock.patch.object(
                    wrist_visual_servo,
                    "estimate_insertion_xy_error",
                    side_effect=side_effect,
                ):
                    backend._place("destination_arm", "output")

                insert_target = motion.bundle_insert.call_args.args[1]
                np.testing.assert_allclose(
                    insert_target[:2, 3],
                    out_tcp[:2, 3],
                    atol=1e-7,
                )
                self.assertNotIn(
                    "output", backend._last_placement_visual_servo_world
                )
                events = [
                    call.args[0] for call in backend._record.call_args_list
                ]
                self.assertIn("placement_visual_servo_skipped", events)
                self.assertNotIn("placement_visual_servo_applied", events)

    def _pickup_servo_backend(
        self,
        *,
        role: str,
        location: str,
        usb_pose: np.ndarray,
        fixed_tcp: np.ndarray | None = None,
    ) -> tuple[online_backend.OnlineBackend, mock.Mock, list[np.ndarray]]:
        """Construct a minimal OnlineBackend wired for _pick() servo tests."""
        config = plant_config(Plant())
        settings = config["online_backend"]
        settings["grasp_contact_clearance_m"] = 0.03
        settings["minimum_lift_m"] = 0.035
        settings["wrist_grasp_verification"] = {
            "enabled": True,
            "micro_lift_m": 0.008,
        }
        if fixed_tcp is not None:
            settings["detector_pick_tcp_target"] = {
                "enabled": True,
                "role": "destination_arm",
                "source": "operator_taught_test",
                "above_offset_m": 0.13,
                "seated_usb_z_world_m": float(usb_pose[2, 3]),
                "T_world_controller_tcp": fixed_tcp.tolist(),
            }

        usb = live_scene.Usb(
            "usb_0",
            (0, 0),
            location,
            usb_pose.copy(),
            pose_measured=True,
            pose_source="bundle_head_rgbd",
        )
        observation = live_scene.Observation(
            "pickup-servo-scene",
            time.time(),
            {"source": np.eye(4), "detector": np.eye(4)},
            {"source": {(0, 0): usb_pose.copy()}, "output": {}},
            {"usb_0": usb},
            {"state": "green", "visible": True},
            "bundle_head_rgbd",
        )
        backend = object.__new__(online_backend.OnlineBackend)
        backend.config = config
        backend.settings = settings
        backend.selected = usb
        backend.source_pickup_pose = None
        backend.observation = observation
        backend.relative = None
        backend.expected = {"usb_0": location}
        backend.policy = mock.Mock(approach_height_m=0.14)
        backend.wrist = mock.Mock(
            enabled=True,
            settings={
                "maximum_tcp_drift_m": 0.003,
                "maximum_tcp_drift_rad": 0.03,
            },
            transforms={
                "source_arm": np.eye(4),
                "destination_arm": np.eye(4),
            },
        )
        backend.planner = mock.Mock()
        backend._record = mock.Mock()
        backend._observe = mock.Mock(return_value=observation)
        backend._transit = mock.Mock()
        backend._gripper = mock.Mock()
        backend._refine_fixture_with_wrist = mock.Mock(return_value=False)
        backend._verify_wrist_grasp = mock.Mock()
        backend._verify_grasp_lift = mock.Mock()
        backend._wait_wrist_stable = mock.Mock()
        backend._save_wrist_evidence = mock.Mock()

        def _lift_above(
            _role: str, target_pose: np.ndarray, **_kw: Any
        ) -> np.ndarray:
            lifted = target_pose.copy()
            lifted[2, 3] += 0.13
            return lifted

        backend._above = mock.Mock(side_effect=_lift_above)
        backend._fit_placement_tcp_to_envelope = mock.Mock(
            side_effect=lambda _role, cand: cand.copy()
        )
        backend._probe_grasp_contact = mock.Mock(
            side_effect=lambda _role, target: target.copy()
        )

        current_tcp = [
            fixed_tcp.copy()
            if fixed_tcp is not None
            else backend._grasp_target(role, usb_pose)
        ]
        moved: list[np.ndarray] = []

        def _record_move(
            _role: str, target_pose: np.ndarray, **_kw: Any
        ) -> np.ndarray:
            moved.append(target_pose.copy())
            current_tcp[0] = target_pose.copy()
            return target_pose.copy()

        backend._move = mock.Mock(side_effect=_record_move)
        motion = mock.Mock()
        motion.world_tcp.side_effect = lambda _role: current_tcp[0].copy()
        backend._motion = mock.Mock(return_value=motion)

        cam_name = config["perception"]["camera_role_mapping"][role]
        cam_pos = config["perception"]["cameras"][cam_name]["position"]
        fake_frame = camera.Frame(
            color=np.zeros((16, 16, 3), dtype=np.uint8),
            depth=np.ones((16, 16), dtype=np.uint16),
            timestamp=time.time(),
            color_intrinsics=(600.0, 600.0, 8.0, 8.0),
            depth_scale_m=0.001,
            frame_id="pickup-servo-0",
            depth_aligned_to_color=True,
        )
        backend.cameras = mock.Mock()
        backend.cameras.snapshot_by_position.return_value = {
            cam_pos: fake_frame
        }
        return backend, motion, moved

    def test_pick_visual_servo_compensates_source_and_detector(self) -> None:
        """Compensate pickup TCP XY on source tray and fixed detector pick."""
        # 1. Source tray pickup with 2 consistent frames.
        src_usb = pose(0.050, -0.020, 0.030)
        backend, _, moved = self._pickup_servo_backend(
            role="source_arm",
            location="source",
            usb_pose=src_usb,
        )
        orig_target = backend._grasp_target("source_arm", src_usb)
        src_ests = [
            wrist_visual_servo.PickupVisualServoEstimate(
                delta_xy_world_m=np.array([0.0020, -0.0014]),
                delta_xy_tcp_m=np.array([0.0020, 0.0014]),
                jaw_center_tcp_xy_m=np.array([0.0, 0.0]),
                usb_center_tcp_xy_m=np.array([0.0020, 0.0014]),
                jaw_gap_m=0.0136,
                usb_points=120,
                usb_span_tcp_xy_m=(0.010, 0.004),
                frame_id="src-p1",
            ),
            wrist_visual_servo.PickupVisualServoEstimate(
                delta_xy_world_m=np.array([0.0024, -0.0010]),
                delta_xy_tcp_m=np.array([0.0024, 0.0010]),
                jaw_center_tcp_xy_m=np.array([0.0, 0.0]),
                usb_center_tcp_xy_m=np.array([0.0024, 0.0010]),
                jaw_gap_m=0.0138,
                usb_points=125,
                usb_span_tcp_xy_m=(0.010, 0.004),
                frame_id="src-p2",
            ),
        ]
        with mock.patch.object(
            wrist_visual_servo,
            "estimate_pickup_xy_error",
            side_effect=src_ests,
        ):
            backend._pick("source_arm", "source")

        expected_xy = orig_target[:2, 3] + np.array([0.0022, -0.0012])
        descent_moves = [
            p for p in moved if abs(p[2, 3] - orig_target[2, 3]) < 1e-4
        ]
        self.assertEqual(len(descent_moves), 1)
        np.testing.assert_allclose(
            descent_moves[0][:2, 3], expected_xy, atol=1e-6
        )
        np.testing.assert_allclose(
            backend.observation.objects["usb_0"].world_pose[:2, 3],
            src_usb[:2, 3] + np.array([0.0022, -0.0012]),
            atol=1e-6,
        )
        events = [call.args[0] for call in backend._record.call_args_list]
        self.assertIn("pickup_visual_servo_applied", events)

        # 2. Destination arm fixed detector pick preserves fixed Z (0.057 m).
        det_tcp = pose(0.012, -0.052, 0.057)
        det_tcp[:3, :3] = np.diag([-1.0, 1.0, -1.0])
        det_usb = pose(0.012, -0.052, 0.04243)
        det_backend, _, det_moved = self._pickup_servo_backend(
            role="destination_arm",
            location="detector",
            usb_pose=det_usb,
            fixed_tcp=det_tcp,
        )
        det_est = wrist_visual_servo.PickupVisualServoEstimate(
            delta_xy_world_m=np.array([-0.0018, 0.0026]),
            delta_xy_tcp_m=np.array([0.0018, 0.0026]),
            jaw_center_tcp_xy_m=np.array([0.0, 0.0]),
            usb_center_tcp_xy_m=np.array([0.0018, 0.0026]),
            jaw_gap_m=0.0135,
            usb_points=140,
            usb_span_tcp_xy_m=(0.011, 0.004),
            frame_id="det-p1",
        )
        with mock.patch.object(
            wrist_visual_servo,
            "estimate_pickup_xy_error",
            side_effect=[det_est, det_est],
        ):
            det_backend._pick("destination_arm", "detector")

        det_expected_z = 0.057 + det_backend.settings[
            "grasp_contact_clearance_m"
        ]
        det_descents = [
            p for p in det_moved if abs(p[2, 3] - det_expected_z) < 1e-5
        ]
        self.assertEqual(len(det_descents), 1)
        np.testing.assert_allclose(
            det_descents[0][:2, 3],
            [0.012 - 0.0018, -0.052 + 0.0026],
            atol=1e-6,
        )
        # Lateral shift at above keeps fixed_pick Z + above_offset_m unchanged.
        det_aboves = [
            p for p in det_moved if abs(p[2, 3] - (0.057 + 0.13)) < 1e-5
        ]
        self.assertEqual(len(det_aboves), 2)
        np.testing.assert_allclose(
            det_aboves[1][:2, 3],
            [0.012 - 0.0018, -0.052 + 0.0026],
            atol=1e-6,
        )
        det_events = [
            call.args[0] for call in det_backend._record.call_args_list
        ]
        self.assertIn("pickup_visual_servo_applied", det_events)

    def test_pick_visual_servo_skips_cleanly_on_error_spread_or_limit(
        self,
    ) -> None:
        """Fall back to original pickup target when visual servo skips."""
        src_usb = pose(0.050, -0.020, 0.030)

        def _make_est(dx: float, dy: float) -> Any:
            return wrist_visual_servo.PickupVisualServoEstimate(
                delta_xy_world_m=np.array([dx, dy]),
                delta_xy_tcp_m=np.array([dx, -dy]),
                jaw_center_tcp_xy_m=np.array([0.0, 0.0]),
                usb_center_tcp_xy_m=np.array([dx, -dy]),
                jaw_gap_m=0.0136,
                usb_points=110,
                usb_span_tcp_xy_m=(0.010, 0.004),
                frame_id="src-skip",
            )

        cases = [
            ("error", ValueError("jaws hidden")),
            (
                "spread",
                [
                    _make_est(0.003, 0.0),
                    _make_est(-0.003, 0.0),
                    _make_est(0.003, 0.0),
                    _make_est(-0.003, 0.0),
                ],
            ),
            (
                "limit",
                [_make_est(0.015, 0.0), _make_est(0.015, 0.0)],
            ),
        ]
        for name, side_effect in cases:
            with self.subTest(case=name):
                backend, _, moved = self._pickup_servo_backend(
                    role="source_arm",
                    location="source",
                    usb_pose=src_usb,
                )
                orig_target = backend._grasp_target("source_arm", src_usb)
                with mock.patch.object(
                    wrist_visual_servo,
                    "estimate_pickup_xy_error",
                    side_effect=side_effect,
                ):
                    backend._pick("source_arm", "source")

                descents = [
                    p for p in moved if abs(p[2, 3] - orig_target[2, 3]) < 1e-4
                ]
                self.assertEqual(len(descents), 1)
                np.testing.assert_allclose(
                    descents[0][:2, 3], orig_target[:2, 3], atol=1e-7
                )
                events = [
                    call.args[0] for call in backend._record.call_args_list
                ]
                self.assertIn("pickup_visual_servo_skipped", events)
                self.assertNotIn("pickup_visual_servo_applied", events)

    def test_insertion_visual_guide_and_bundle_insert_integration(
        self,
    ) -> None:
        """Emit 2-frame visual hints in search and wire through insertion."""
        seq_counter = [0]

        class _FakeLiveCamera:
            position = "left_wrist"

            def latest(self) -> tuple[camera.Frame, int]:
                seq_counter[0] += 1
                frame = camera.Frame(
                    color=np.zeros((16, 16, 3), dtype=np.uint8),
                    depth=np.ones((16, 16), dtype=np.uint16),
                    timestamp=time.time(),
                    color_intrinsics=(600.0, 600.0, 8.0, 8.0),
                    depth_scale_m=0.001,
                    frame_id=f"live-{seq_counter[0]}",
                    depth_aligned_to_color=True,
                )
                return frame, seq_counter[0]

        recorded: list[tuple[str, dict[str, Any]]] = []
        tcp_pose = pose(0.010, -0.050, 0.065)
        tcp_pose[:3, :3] = np.diag([1.0, -1.0, -1.0])
        guide = online_backend._InsertionVisualGuide(
            camera_obj=_FakeLiveCamera(),
            role="source_arm",
            location="detector",
            fixture="detector",
            tcp_camera=np.eye(4),
            tcp_usb=np.eye(4),
            predicted_opening_world_m=np.array([0.010, -0.050, 0.034]),
            usb_half_extents_m=wrist_visual_servo.DEFAULT_USB_HALF_EXTENTS_M,
            max_correction_m=0.010,
            record_cb=lambda ev, **kw: recorded.append((ev, kw)),
        )
        est_seq = [0]

        def _fake_estimate(*_args: Any, **_kw: Any) -> Any:
            est_seq[0] += 1
            return wrist_visual_servo.VisualServoEstimate(
                delta_xy_world_m=np.array([0.0022, -0.0014]),
                usb_world_m=np.array([0.0078, -0.0486, 0.075]),
                opening_world_m=np.array([0.010, -0.050, 0.034]),
                usb_scanlines=12,
                opening_uv=(320.0, 240.0),
                opening_bbox_wh=(16, 26),
                surface_z_world_m=0.034,
                frame_id=f"est-{est_seq[0]}",
            )

        with mock.patch.object(
            wrist_visual_servo,
            "estimate_insertion_xy_error",
            side_effect=_fake_estimate,
        ):
            guide.start()
            try:
                # Approach phase never yields a hint.
                self.assertIsNone(
                    guide.poll(tcp_pose, "approach", time.monotonic())
                )
                time.sleep(0.10)
                self.assertIsNone(
                    guide.poll(tcp_pose, "approach", time.monotonic())
                )

                # Search phase yields hint after 2 consistent frames.
                hint = None
                deadline = time.monotonic() + 1.5
                while time.monotonic() < deadline and hint is None:
                    hint = guide.poll(tcp_pose, "search", time.monotonic())
                    if hint is None:
                        time.sleep(0.02)
                self.assertIsNotNone(hint)
                np.testing.assert_allclose(
                    hint, [0.0022, -0.0014], atol=1e-6
                )
                self.assertTrue(
                    any(
                        ev == "insertion_search_visual_hint"
                        for ev, _ in recorded
                    )
                )
            finally:
                guide.stop()
        self.assertIsNone(guide._thread)

        # Fast TCP motion during frame evaluation is rejected.
        fast_guide = online_backend._InsertionVisualGuide(
            camera_obj=_FakeLiveCamera(),
            role="source_arm",
            location="detector",
            fixture="detector",
            tcp_camera=np.eye(4),
            tcp_usb=np.eye(4),
            predicted_opening_world_m=np.array([0.010, -0.050, 0.034]),
            usb_half_extents_m=wrist_visual_servo.DEFAULT_USB_HALF_EXTENTS_M,
            max_correction_m=0.010,
        )

        def _moving_estimate(*_args: Any, **_kw: Any) -> Any:
            shifted = tcp_pose.copy()
            shifted[0, 3] += 0.005
            fast_guide.poll(shifted, "search", time.monotonic())
            return _fake_estimate()

        with mock.patch.object(
            wrist_visual_servo,
            "estimate_insertion_xy_error",
            side_effect=_moving_estimate,
        ):
            fast_guide.start()
            try:
                fast_guide.poll(tcp_pose, "search", time.monotonic())
                time.sleep(0.18)
                self.assertIsNone(
                    fast_guide.poll(tcp_pose, "search", time.monotonic())
                )
            finally:
                fast_guide.stop()

        # OnlineBackend._bundle_insert wires guide.poll and stops cleanly.
        det_tcp = pose(0.010, -0.050, 0.0535)
        det_tcp[:3, :3] = np.diag([1.0, -1.0, -1.0])
        backend, motion, _ = self._visual_servo_backend(
            role="source_arm",
            location="detector",
            target_tcp=det_tcp,
            closed_loop=False,
        )
        cam_name = backend.config["perception"]["camera_role_mapping"][
            "source_arm"
        ]
        cam_pos = backend.config["perception"]["cameras"][cam_name]["position"]
        live_cam = _FakeLiveCamera()
        live_cam.position = cam_pos
        backend.cameras.cameras = {cam_name: live_cam}
        captured_providers: list[Any] = []

        def _fake_bundle_insert(*_args: Any, **kwargs: Any) -> dict[str, Any]:
            captured_providers.append(kwargs.get("visual_hint_provider"))
            return {
                "outcome": "reached",
                "target_depth_m": 0.0105,
                "measured_insertion_m": 0.0104,
                "offset_xy_m": [0.0, 0.0, 0.0],
                "stop_confirmation": {"target_z_confirmed": True},
            }

        motion.bundle_insert.side_effect = _fake_bundle_insert
        backend._bundle_insert(
            motion,
            "source_arm",
            "detector",
            "detector",
            det_tcp,
            np.array([0.0, 0.0, 1.0]),
            pose(0.010, -0.050, 0.070),
            0.0105,
            bundle_slide.Settings(),
            0.006,
        )
        self.assertEqual(len(captured_providers), 1)
        self.assertTrue(callable(captured_providers[0]))

        # MotionController.bundle_insert forwards provider hints to controller.
        mc_config = plant_config(Plant())
        mc_config["online_backend"]["arms"]["source_arm"][
            "grasp_feedback_range"
        ] = [70, 100]
        mc = object.__new__(live_motion.MotionController)
        mc.config = mc_config
        mc.settings = mc_config["online_backend"]["motion"]
        mc.settings["force_protection_axis"] = "world_z"
        mc.arms = {
            "source_arm": GripperMotionArm(3),
            "destination_arm": MonitorArm(),
        }
        mc._bias = {role: np.zeros(6) for role in live_motion.ROLES}
        mc._load_lock = threading.RLock()
        mc._closed = threading.Event()
        mc._load_action_role = None
        mc._protection_role = None
        mc._protection_until = 0.0
        mc._load_reference = {role: np.zeros(6) for role in live_motion.ROLES}
        mc.check = mock.Mock()
        mc.wait = mock.Mock()
        mc.world_tcp = mock.Mock(return_value=pose(0, 0, 0.006))
        mc._inside = mock.Mock()
        mc._force = mock.Mock(return_value=np.zeros(6, dtype=float))
        mc._begin_bundle_force = mock.Mock()
        mc._insertion_wrench = mock.Mock(return_value=np.zeros(6, dtype=float))
        mc._joint_tolerance_rad = mock.Mock(return_value=0.05)
        mc._check_stationary_arm = mock.Mock()
        mc._tracking_pose = mock.Mock(
            return_value=((0.0,) * 6, np.zeros(7, dtype=float))
        )
        mc._base_tcp = mock.Mock(return_value=pose(0, 0, 0.005))
        mc.arms["source_arm"].start_force_position_move = mock.Mock(
            return_value=0
        )
        mc.arms["source_arm"].stop_force_position_move = mock.Mock(
            return_value=0
        )
        mc.arms["source_arm"].force_position_move = mock.Mock(return_value=0)
        mc.arms["source_arm"].clear_trajectory = mock.Mock(return_value=0)
        mc._confirm_stopped_insertion = mock.Mock(
            return_value=(pose(0, 0, -0.01), {"target_z_confirmed": True})
        )
        mc._load_action = mock.Mock()
        mc._load_action.return_value.__enter__ = mock.Mock(return_value=None)
        mc._load_action.return_value.__exit__ = mock.Mock(return_value=False)
        ctrl = mock.Mock()
        ctrl.phase = "search"
        ctrl.visual_hint_count = 0
        ctrl.done = False
        ctrl.direct_tray_entry = False
        ctrl.surface = 0.0
        ctrl.mouth = np.zeros(3)
        ctrl.events = []
        ctrl.output_tray = False
        ctrl.depth = 0.01
        ctrl.inserted_depth.return_value = 0.01
        ctrl.contact_travel.return_value = 0.01
        ctrl.lateral.return_value = np.zeros(3)
        ctrl.command.return_value = pose(0, 0, 0.005)
        ctrl.stop_confirmation.return_value = {"target_z_confirmed": True}
        calls = [0]

        def _observe_twice(*_args: Any) -> None:
            calls[0] += 1
            if calls[0] >= 2:
                ctrl.done = True

        def _record_hint(*_args: Any) -> dict[str, Any]:
            ctrl.visual_hint_count += 1
            return {"event": "visual_hint_applied"}

        ctrl.observe.side_effect = _observe_twice
        ctrl.apply_visual_hint.side_effect = _record_hint
        hint_provider = mock.Mock(return_value=np.array([0.002, -0.001]))
        with mock.patch.object(
            live_motion.bundle_slide, "Controller", return_value=ctrl
        ):
            res = mc.bundle_insert(
                "source_arm",
                pose(0, 0, -0.01),
                np.array([0.0, 0.0, 1.0]),
                0.01,
                bundle_slide.Settings(),
                0.006,
                visual_hint_provider=hint_provider,
            )
        ctrl.apply_visual_hint.assert_called_once()
        self.assertEqual(res["visual_hints_applied"], 1)

    def _output_reobserve_backend(
        self,
        *,
        localize_responses: list[dict[str, Any]],
        insertion_overrides: dict[str, Any] | None = None,
    ) -> tuple[online_backend.OnlineBackend, mock.Mock]:
        """Build an OnlineBackend configured for output bundle insertion."""
        backend = object.__new__(online_backend.OnlineBackend)
        insertion_cfg: dict[str, Any] = {
            "mode": "bundle_force_position",
            "tray_target_depth_m": 0.0095,
            "detector_target_depth_m": 0.0105,
            "clearance_m": 0.006,
        }
        if insertion_overrides:
            insertion_cfg.update(insertion_overrides)
        backend.settings = {
            "insertion": insertion_cfg,
            "slide": {},
            "scene": {"timeout_s": 1.0, "maximum_age_s": 2.0},
            "arms": {
                "destination_arm": {
                    "tcp_bounds_world_m": [
                        [-0.5, -0.5, 0.01],
                        [0.8, 0.5, 0.27],
                    ],
                }
            },
        }
        backend.config = {"online_backend": backend.settings}
        backend.selected = live_scene.Usb(
            "usb_0", (0, 0), "detector", pose(0.0, 0.0, 0.05)
        )
        backend.relative = np.eye(4)
        backend.wrist = object()
        initial_output = pose(0.30, 0.0, 0.04)
        initial_slot = initial_output @ pose(0.01, -0.02, 0.0)
        backend.observation = live_scene.Observation(
            "f0",
            time.time(),
            {"output": initial_output.copy()},
            {"output": {(0, 0): initial_slot.copy()}},
            {"usb_0": backend.selected},
            {},
        )
        backend._fixtures = {"output": initial_output.copy()}
        backend.expected = {"usb_0": "destination_arm"}
        backend.planner = mock.Mock()
        backend._record = mock.Mock()
        backend._prealign_placement = mock.Mock()
        backend._transit = mock.Mock()
        backend._refine_fixture_with_wrist = mock.Mock(return_value=[])
        backend._wrist_placement_closed_loop_enabled = mock.Mock(
            return_value=False
        )
        backend._wrist_visual_servo_enabled = mock.Mock(return_value=False)
        backend._build_insertion_visual_guide = mock.Mock(return_value=None)
        backend._gripper = mock.Mock()
        backend._park = mock.Mock()
        backend._stable = mock.Mock()
        backend._target = lambda location: (
            backend.observation.slots[location][backend.selected.slot].copy()
        )
        backend._select_placement_target = lambda role, target_usb, location: (
            target_usb.copy(),
            target_usb.copy(),
        )
        backend._placement_above = lambda role, location, target: (
            target @ pose(0.0, 0.0, 0.06)
        )
        current_tcp = [initial_slot.copy()]

        def _record_move(
            role: str, target_pose: np.ndarray, **_kwargs: Any
        ) -> np.ndarray:
            current_tcp[0] = target_pose.copy()
            return target_pose

        backend._move = mock.Mock(side_effect=_record_move)
        motion = mock.Mock()
        motion.world_tcp.side_effect = lambda _role: current_tcp[0].copy()
        backend._motion = mock.Mock(return_value=motion)
        backend.cameras = mock.Mock()
        backend.cameras.snapshot_by_position.return_value = {
            "head": mock.Mock()
        }
        backend.source = mock.Mock()
        backend.source.localize.side_effect = list(localize_responses)
        return backend, motion

    def test_output_insertion_timeout_lifts_10cm_reobserves_and_retries(
        self,
    ) -> None:
        """Output timeout lifts 10 cm, waits for 2 settled frames, retries."""
        angle = float(np.deg2rad(35.0))
        moved_output = pose(0.35, 0.04, 0.04)
        moved_output[:3, :3] = [
            [float(np.cos(angle)), -float(np.sin(angle)), 0.0],
            [float(np.sin(angle)), float(np.cos(angle)), 0.0],
            [0.0, 0.0, 1.0],
        ]
        moved_slot = moved_output @ pose(0.01, -0.02, 0.0)
        mid_output = pose(0.33, 0.02, 0.04)
        now = time.time()
        responses = [
            {
                "frame_id": "f1",
                "captured_at_unix_s": now + 0.1,
                "fixtures": {"output": mid_output.tolist()},
                "slots": {
                    "output": [
                        {
                            "slot": (0, 0),
                            "T_world_usb_target": (
                                mid_output @ pose(0.01, -0.02, 0.0)
                            ).tolist(),
                        }
                    ]
                },
            },
            {
                "frame_id": "f2",
                "captured_at_unix_s": now + 0.2,
                "fixtures": {"output": moved_output.tolist()},
                "slots": {
                    "output": [
                        {
                            "slot": (0, 0),
                            "T_world_usb_target": moved_slot.tolist(),
                        }
                    ]
                },
            },
            {
                "frame_id": "f3",
                "captured_at_unix_s": now + 0.3,
                "fixtures": {"output": moved_output.tolist()},
                "slots": {
                    "output": [
                        {
                            "slot": (0, 0),
                            "T_world_usb_target": moved_slot.tolist(),
                        }
                    ]
                },
            },
        ]
        backend, motion = self._output_reobserve_backend(
            localize_responses=responses
        )
        motion.bundle_insert.side_effect = [
            live_motion.InsertionTimeout(
                "timed out",
                {
                    "elapsed_s": 25.1,
                    "timeout_s": 25.0,
                    "output_retry_stopped": True,
                },
            ),
            {"outcome": "reached"},
        ]

        backend._place("destination_arm", "output")

        self.assertEqual(motion.bundle_insert.call_count, 2)
        first_kwargs = motion.bundle_insert.call_args_list[0].kwargs
        self.assertAlmostEqual(
            first_kwargs["timeout_s"],
            online_backend.OUTPUT_INSERTION_TIMEOUT_S,
            delta=0.5,
        )
        # Verify 10 cm vertical lift move with output_retry=True.
        lift_calls = [
            call
            for call in backend._move.call_args_list
            if call.kwargs.get("output_retry") is True
        ]
        self.assertEqual(len(lift_calls), 1)
        clear_before_lift = backend._move.call_args_list[1].args[1]
        lift_pose = lift_calls[0].args[1]
        self.assertAlmostEqual(
            lift_pose[2, 3] - clear_before_lift[2, 3], 0.10, places=5
        )
        np.testing.assert_allclose(
            lift_pose[:2, 3], clear_before_lift[:2, 3], atol=1e-7
        )
        # Verify 3 frames captured (1 moving + 2 settled) and pose updated.
        self.assertEqual(backend.source.localize.call_count, 3)
        np.testing.assert_allclose(
            backend._fixtures["output"], moved_output, atol=1e-7
        )
        np.testing.assert_allclose(
            backend.observation.slots["output"][(0, 0)], moved_slot, atol=1e-7
        )
        self.assertGreaterEqual(backend.planner.update.call_count, 2)
        # Second bundle_insert targets the moved output slot.
        second_target = motion.bundle_insert.call_args_list[1].args[1]
        np.testing.assert_allclose(second_target, moved_slot, atol=1e-7)
        events = [call.args[0] for call in backend._record.call_args_list]
        self.assertIn("bundle_insertion_timeout", events)
        self.assertIn("output_insertion_timeout_retry", events)
        self.assertIn("output_insertion_reobserved", events)

    def test_output_insertion_timeout_stops_after_5_retries(self) -> None:
        """Output timeout retries at most 5 times before failing cleanly."""
        moved_output = pose(0.32, 0.01, 0.04)
        moved_slot = moved_output @ pose(0.01, -0.02, 0.0)
        now = time.time()
        responses = [
            {
                "frame_id": f"f{index + 1}",
                "captured_at_unix_s": now + 0.1 * (index + 1),
                "fixtures": {"output": moved_output.tolist()},
                "slots": {
                    "output": [
                        {
                            "slot": (0, 0),
                            "T_world_usb_target": moved_slot.tolist(),
                        }
                    ]
                },
            }
            for index in range(12)
        ]
        backend, motion = self._output_reobserve_backend(
            localize_responses=responses
        )
        motion.bundle_insert.side_effect = live_motion.InsertionTimeout(
            "timed out",
            {
                "elapsed_s": 25.1,
                "timeout_s": 25.0,
                "output_retry_stopped": True,
            },
        )

        with self.assertRaisesRegex(RuntimeError, "5 re-observation retries"):
            backend._place("destination_arm", "output")

        # 1 initial attempt + 5 retries = 6 bundle_insert calls.
        self.assertEqual(motion.bundle_insert.call_count, 6)
        lift_calls = [
            call
            for call in backend._move.call_args_list
            if call.kwargs.get("output_retry") is True
        ]
        self.assertEqual(len(lift_calls), 5)
        events = [call.args[0] for call in backend._record.call_args_list]
        self.assertEqual(events.count("output_insertion_timeout_retry"), 5)
        self.assertEqual(events.count("output_insertion_reobserved"), 5)
        self.assertIn("output_insertion_reobserve_exhausted", events)

    def test_real_runtime_validates_output_reobserve_settings(self) -> None:
        """Optional output re-observation limits reject out-of-range values."""
        hardware_path = paths.REPO_ROOT / "configs/usb_cycle_hardware.json"
        base_config = real_runtime.template(
            json.loads(hardware_path.read_text(encoding="utf-8"))
        )
        valid_cfg = json.loads(json.dumps(base_config))
        valid_cfg["online_backend"]["insertion"].update(
            {
                "output_insertion_timeout_s": 25.0,
                "output_reobserve_lift_m": 0.10,
                "output_reobserve_max_retries": 5,
            }
        )
        valid_gaps = real_runtime.validate_hardware(valid_cfg)
        self.assertFalse(
            any("output_insertion_timeout_s" in gap for gap in valid_gaps)
        )
        self.assertFalse(
            any("output_reobserve_lift_m" in gap for gap in valid_gaps)
        )
        self.assertFalse(
            any("output_reobserve_max_retries" in gap for gap in valid_gaps)
        )
        bad_cfg = json.loads(json.dumps(base_config))
        bad_cfg["online_backend"]["insertion"].update(
            {
                "output_insertion_timeout_s": 0.5,
                "output_reobserve_lift_m": 0.5,
                "output_reobserve_max_retries": -1,
            }
        )
        bad_gaps = real_runtime.validate_hardware(bad_cfg)
        self.assertTrue(
            any("output_insertion_timeout_s" in gap for gap in bad_gaps)
        )
        self.assertTrue(
            any("output_reobserve_lift_m" in gap for gap in bad_gaps)
        )
        self.assertTrue(
            any("output_reobserve_max_retries" in gap for gap in bad_gaps)
        )


if __name__ == "__main__":
    unittest.main()
