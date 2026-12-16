"""Exercise physical hole accounting and supervised USB task checkpoints."""

from __future__ import annotations

import http.client
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from sim2real import camera
from sim2real import live_scene
from sim2real import monitor_server
from sim2real import online_backend
from sim2real import scene_rgbd
from sim2real import usb_agent
from sim2real import usb_plan
from sim2real import usb_supervisor


class PlanTest(unittest.TestCase):
    """Check queuing, partial batches and physical registration."""

    def setUp(self) -> None:
        """Start with two full, aligned index sets."""
        self.inventory = usb_plan.Inventory(
            usb_plan.SLOTS, None, (), usb_plan.SLOTS
        )

    def test_default_pairing_and_partial_override(self) -> None:
        """Preserve all unspecified matches except displaced holes."""
        self.assertEqual(self.inventory.plan({}).order, usb_plan.SLOTS)
        self.assertEqual(self.inventory.plan({}).mapping, usb_plan.SLOTS)
        plan = self.inventory.plan({"source": [3, 1], "output": [7, 2]})
        self.assertEqual(plan.pairs()[:2], [[3, 7], [1, 2]])
        self.assertEqual(plan.mapping[0], 0)
        self.assertCountEqual(plan.mapping, usb_plan.SLOTS)
        self.assertCountEqual(plan.order, usb_plan.SLOTS)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mapping.json"
            usb_plan.save_mapping(path, plan.mapping)
            self.assertEqual(usb_plan.load_mapping(path), plan.mapping)
            path.write_text("[0,0]")
            with self.assertRaises(ValueError):
                usb_plan.load_mapping(path)

    def test_detector_priority_and_occupied_holes(self) -> None:
        """Keep the already verified USB in its assigned physical hole."""
        mapping = self.inventory.plan({"source": [3], "output": [7]}).mapping
        inventory = usb_plan.Inventory(
            tuple(index for index in usb_plan.SLOTS if index not in (3, 5)),
            5,
            (7,),
            mapping,
        )
        plan = inventory.plan({"output": [0], "remaining": False})
        self.assertEqual(plan.pairs(), [[5, 0]])
        self.assertEqual(plan.mapping[7], 3)
        for request in (
            {"source": [3]},
            {"source": [5]},
            {"source": [False]},
            {"source": [12]},
            {"source": [-1]},
            {"output": [7]},
            {"output": [1, 1]},
            {"remaining": 0},
        ):
            with self.subTest(request=request), self.assertRaises(ValueError):
                inventory.plan(request)

    def test_rgbd_reads_physical_output_as_source_identity(self) -> None:
        """Use the assigned hole for geometry and object identity together."""
        plan = self.inventory.plan({"source": [3], "output": [7]})
        source = object.__new__(scene_rgbd.RgbdSceneSource)
        live_scene.SceneSource.__init__(source)
        source._service_checked = True
        source._prepare_capture = mock.Mock()
        source._validate_fixture_reference = mock.Mock()
        source._fixtures = mock.Mock(
            return_value={name: np.eye(4) for name in live_scene.FIXTURES}
        )
        detector = np.eye(4).tolist()
        source.config = {"online_backend": {"T_detector_usb_target": detector}}
        fixtures = {"detector": {"roi_xyxy": ["detector", 0]}}
        for name in ("source", "output"):
            entries = []
            for index in usb_plan.SLOTS:
                target = np.eye(4)
                target[0, 3] = index / 100
                entries.append(
                    {
                        "slot": list(divmod(index, 4)),
                        "roi_xyxy": [name, index],
                        "T_fixture_usb_target": target.tolist(),
                    }
                )
            fixtures[name] = {"slots": entries}
        source.settings = {
            "fixtures": fixtures,
            "initial_detector_usb_id": None,
        }
        source.classifier = mock.Mock()
        source.classifier.classify.return_value = {
            "visible": True,
            "state": "off",
        }

        def capture(hole: int) -> live_scene.Observation:
            source._occupancy = mock.Mock(
                side_effect=lambda depth, roi: (
                    roi[1] != 3
                    if roi[0] == "source"
                    else roi == ["output", hole],
                    np.ones((2, 2), dtype=bool),
                )
            )
            frame = camera.Frame(
                np.zeros((2, 2, 3)),
                np.ones((2, 2)),
                time.time(),
                (1, 1, 0, 0),
                0.001,
                depth_aligned_to_color=True,
            )
            return source.observe(
                {"head": frame}, {"output_mapping": plan.mapping}
            )

        scene = capture(7)
        self.assertEqual(scene.objects["usb_3"].location, "output")
        self.assertAlmostEqual(scene.slots["output"][(0, 3)][0, 3], 0.07)
        self.assertAlmostEqual(scene.slots["output"][(1, 3)][0, 3], 0.03)
        with self.assertRaises(ValueError):
            capture(6)
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = {"scene": source.settings}
        backend.output_mapping = plan.mapping
        shifted = np.eye(4)
        shifted[0, 3] = 0.2
        for updated in (
            backend._with_refined_fixture(scene, "output", shifted),
            backend._with_reobserved_output(
                scene, shifted, frame_id="moved", captured_at=time.time()
            ),
        ):
            self.assertAlmostEqual(updated.slots["output"][(0, 3)][0, 3], 0.27)


class SupervisorTest(unittest.TestCase):
    """Validate plan admission, model isolation and the sixth failure."""

    def setUp(self) -> None:
        """Use an isolated run directory without opening hardware."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.operator = usb_supervisor.Supervisor(self.root)
        self.addCleanup(self.operator.close)

    def test_confirm_once_for_bound_snapshot(self) -> None:
        """Reject stale confirmations and silent assignment changes."""
        inventory = usb_plan.Inventory(usb_plan.SLOTS, None, (), usb_plan.SLOTS)

        def confirm(_: float) -> None:
            session = self.operator
            view = session.status("")
            self.assertEqual(view["points"][0], ["source", 0, 0.5, 0.5])
            command = {
                "revision": view["revision"],
                "model": usb_agent.LOCAL,
                "action": "parse",
                "text": "3,1 → 7,2 仅选中",
            }
            preview = session.request(command)
            self.assertEqual(preview["pairs"], [[3, 7], [1, 2]])
            command.update(preview, action="confirm")
            with self.assertRaises(ValueError):
                session.request({**command, "pairs": []})
            with self.assertRaises(ValueError):
                session.request({**command, "revision": "old"})
            session.request(command)
            with self.assertRaises(ValueError):
                session.request(command)

        plan = self.operator.select(
            inventory,
            np.zeros((10, 20, 3), dtype=np.uint8),
            {
                "source": {
                    "holes": [{"row": 0, "col": 0, "mouth_uv": [10, 5]}]
                },
                "output": {"holes": []},
            },
            confirm,
        )
        self.assertEqual(plan.order, (3, 1))

    def test_model_output_cannot_inject_actions(self) -> None:
        """A model can propose a queue only through the plan schema."""
        with (
            mock.patch.object(
                usb_agent, "_generate", return_value='{"action":"confirm"}'
            ),
            self.assertRaises(ValueError),
        ):
            usb_agent.parse_order("test", "开始", {})

    def test_reconnect_retains_unfinished_assignments(self) -> None:
        """Skip completed USBs and retain the detector's reserved hole."""
        initial = usb_plan.Inventory(usb_plan.SLOTS, None, (), usb_plan.SLOTS)
        plan = initial.plan(
            {"source": [3, 7, 1], "output": [4, 2, 5], "remaining": False}
        )
        self.operator.plan = plan
        source = tuple(index for index in usb_plan.SLOTS if index not in (3, 7))
        current = usb_plan.Inventory(source, 7, (4,), plan.mapping)

        def inspect(_: float) -> None:
            view = self.operator.status("")
            self.assertEqual(view["pending"], [[7, 2], [1, 5]])
            revision = view["revision"]
            self.assertNotIn("image", self.operator.status(revision))
            self.assertIn("image", self.operator.status(""))
            request = {
                "action": "confirm",
                "revision": revision,
                "model": usb_agent.LOCAL,
                "source": [1],
                "output": [6, 5],
                "remaining": False,
                "pairs": [[7, 6], [1, 5]],
            }
            self.operator.request(request)

        updated = self.operator.select(
            current,
            np.zeros((10, 10, 3), dtype=np.uint8),
            {"source": {"holes": []}, "output": {"holes": []}},
            inspect,
        )
        self.assertEqual(updated.mapping[4], 3)
        self.assertEqual(updated.pairs(), [[7, 6], [1, 5]])

    def test_detector_hold_rechecks_seating_without_repeating_deposit(
        self,
    ) -> None:
        """Invalidate the cached result and permit after operator selection."""
        backend = object.__new__(online_backend.OnlineBackend)
        backend.operator = self.operator
        backend.operator.hold_detector = True
        backend.selected = live_scene.Usb("usb_3", (0, 3), "source", np.eye(4))
        backend.verified_seating = ("usb_3", "detector")
        backend.observation = mock.Mock()
        backend.motion = mock.Mock()
        backend.started = time.monotonic()
        backend.authorized = False
        backend._record = mock.Mock()
        backend._choose_plan = mock.Mock()
        backend._place = mock.Mock()
        backend._stable = mock.Mock()
        backend._restart_permit = mock.Mock()
        backend._perform_once("place_detector")
        backend._place.assert_called_once_with("source_arm", "detector")
        backend._choose_plan.assert_called_once_with(backend.observation)
        self.assertIsNone(backend.verified_seating)
        backend._stable.assert_called_once_with("detector")
        backend._restart_permit.assert_called_once_with("check_handoff")

    def test_monitor_coalesces_updates_while_model_is_busy(self) -> None:
        """A slow text model cannot hold the motion thread or build a queue."""
        started = threading.Event()
        release = threading.Event()
        completed = threading.Event()
        session = self.operator
        session.choice = "test"
        session.pending = False

        def report(choice: str, prompt: str) -> dict[str, str]:
            del choice
            started.set()
            release.wait(timeout=2)
            if "verify_output" in prompt:
                completed.set()
            return {"note": "观察中"}

        with mock.patch.object(usb_agent, "ask", side_effect=report) as ask:
            session.progress("observe", "usb_2", set())
            self.assertTrue(started.wait(timeout=1))
            session.progress("pick_source", "usb_2", set())
            session.progress("verify_output", "usb_2", set())
            self.assertFalse(completed.is_set())
            release.set()
            self.assertTrue(completed.wait(timeout=1))
            self.assertEqual(ask.call_count, 2)

    def test_handoff_timeout_count_spans_wait_nodes(self) -> None:
        """Keep the retry limit across successful wait edges of this cycle."""
        backend = object.__new__(online_backend.OnlineBackend)
        backend.operator = mock.Mock()
        backend.operator.recover.return_value = (0.5, 0)
        backend._checkpoint_failures = {}
        backend.complete = {"usb_3"}
        backend.selected = live_scene.Usb(
            "usb_7", (1, 3), "detector", np.eye(4)
        )
        backend._safe_checkpoint = mock.Mock(return_value=True)
        backend._record = mock.Mock()
        backend._restart_permit = mock.Mock()
        backend.motion = mock.Mock()
        backend._perform_once = mock.Mock(
            side_effect=[
                {"route": route}
                for route in ("timeout", "wait", "continue") * 6 + ("ready",)
            ]
        )
        for _ in range(6):
            backend.perform("check_handoff")
            backend.perform("wait_handoff")
        self.assertEqual(
            [call.args[1] for call in backend.operator.recover.call_args_list],
            [1, 2, 3, 4, 5, 6],
        )
        self.assertEqual(backend.complete, {"usb_3"})
        self.assertEqual(backend.perform("check_handoff")["route"], "ready")
        self.assertFalse(backend._checkpoint_failures)

    def test_sixth_failure_waits_and_scopes_patch(self) -> None:
        """Use the proposed observation timing only after operator approval."""
        session = self.operator
        session.choice = "test"
        fault = ("usb_7", "verify_output", "Tray CAD")
        decision = {"action": "retry", "delay_s": 1.5, "frames": 3}
        paused = []

        def wait(_: float) -> None:
            view = session.status("")
            if view["phase"] == "paused":
                paused.append(view["count"])
                patch = (self.root / view["patch"]).read_text()
                self.assertIn("count > MAX_RETRIES", patch)
                self.assertIn(repr(fault), patch)
                session.request(
                    {"action": "retry", "revision": view["revision"]}
                )
            time.sleep(0.001)

        with mock.patch.object(usb_agent, "ask", return_value=decision):
            for count in range(1, 6):
                self.assertEqual(session.recover(fault, count, wait), (0.5, 0))
            self.assertEqual(session.recover(fault, 6, wait), (1.5, 3))
        self.assertEqual(paused, [6])
        with self.assertRaises(ValueError):
            usb_supervisor.recovery_patch(fault, 0.1, 100)

    def test_no_replay_of_safety_fault_or_held_motion(self) -> None:
        """Keep controller and loaded-arm failures outside vision recovery."""
        backend = object.__new__(online_backend.OnlineBackend)
        backend.operator = mock.Mock()
        backend._checkpoint_failures = {}
        backend.complete = set()
        backend.selected = None
        backend.motion = mock.Mock()
        backend.relative = np.eye(4)
        for error in (
            RuntimeError("Motion monitor stopped the run"),
            camera.FrameUnavailable("no image"),
        ):
            backend._perform_once = mock.Mock(side_effect=error)
            with self.assertRaises(RuntimeError):
                backend.perform("place_output")
            backend._perform_once.assert_called_once()
            backend.operator.recover.assert_not_called()

    def test_console_rejects_cross_origin_requests(self) -> None:
        """Accept commands only from the local console origin."""
        server = monitor_server.start_console(
            self.operator, self.root / "config.json", 0
        )
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port)
        self.addCleanup(connection.close)
        connection.request(
            "POST",
            "/api/operator",
            json.dumps({"action": "models"}),
            {
                "Origin": "https://example.org",
                "Content-Type": "application/json",
            },
        )
        self.assertEqual(connection.getresponse().status, 403)
