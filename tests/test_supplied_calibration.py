"""Regress supplied-coordinate reuse and marker-free observation refusal."""

from __future__ import annotations

import copy
import dataclasses
import json
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import cv2
import numpy as np

from common import paths
from sim2real import camera
from sim2real import live_motion
from sim2real import live_scene
from sim2real import real_runtime
from sim2real import realman
from sim2real import scene_calibrated
from sim2real import supplied_calibration


def imported_config() -> dict[str, Any]:
    """Build source-bound candidates without touching a running config."""
    hardware = json.loads(
        (paths.CONFIGS_DIR / "usb_cycle_hardware.json").read_text()
    )
    return supplied_calibration.import_configuration(
        real_runtime.template(hardware)
    )


class SuppliedCalibrationTest(unittest.TestCase):
    """Protect calibration provenance and the physical/software distinction."""

    def test_import_reuses_layout_axes_and_controller_chain(self) -> None:
        """Map the supplied CAD frame and every paired slot consistently."""
        with (
            mock.patch.object(realman, "RealManArm") as arms,
            mock.patch.object(camera, "CameraManager") as cameras,
        ):
            config = imported_config()
            arms.assert_not_called()
            cameras.assert_not_called()
        online = config["online_backend"]
        self.assertEqual(online["scene"]["kind"], "calibrated_rgbd")
        source = online["scene"]["fixtures"]["source"]
        output = online["scene"]["fixtures"]["output"]
        self.assertEqual(len(source["slots"]), 12)
        self.assertEqual(len(output["slots"]), 12)
        first = np.asarray(source["slots"][0]["T_fixture_usb_target"])
        last = np.asarray(source["slots"][-1]["T_fixture_usb_target"])
        np.testing.assert_allclose(first[:2, 3], [-0.051, 0.05])
        np.testing.assert_allclose(last[:2, 3], [0.051, -0.05])
        # Original CAD -Y is the insertion tip. In the task it points down.
        np.testing.assert_allclose(first[:3, :3] @ [0, -1, 0], [0, 0, -1])
        np.testing.assert_allclose(
            config["perception"]["detector_pose"][0][3], 0, atol=1e-12
        )
        np.testing.assert_allclose(
            config["perception"]["detector_pose"][1][3], -0.058
        )
        detector_target = (
            np.asarray(online["scene"]["fixtures"]["detector"]["T_world_fixture"])
            @ np.asarray(online["T_detector_usb_target"])
        )
        np.testing.assert_allclose(
            detector_target[:3, 3],
            [0.015, -0.05, 0.04033131714685275],
            atol=1e-7,
        )
        for role in live_motion.ROLES:
            arm = config["arms"][role]
            grasp = np.asarray(online["arms"][role]["T_usb_controller_tcp"])
            actual_grasp = (
                first
                @ grasp
                @ np.linalg.inv(np.asarray(arm["T_real_flange_controller_tcp"]))
                @ np.asarray(arm["T_real_flange_grasp_tcp"])
            )
            np.testing.assert_allclose(
                actual_grasp[:3, 3], first[:3, 3] + [0, 0, 0.010], atol=1e-12
            )
            self.assertEqual(
                np.asarray(online["arms"][role]["joint_limits_deg"]).shape,
                (7, 2),
            )
        self.assertFalse(config["hardware_control_authorized"])
        self.assertLess(
            online["arms"]["source_arm"]["tcp_bounds_world_m"][1][0], 0.1
        )
        self.assertGreater(
            online["arms"]["destination_arm"]["tcp_bounds_world_m"][0][0], -0.1
        )
        self.assertFalse(
            config["calibration_sources"]["source_acceptance"][
                "physical_real2sim_acceptance"
            ]
        )
        self.assertTrue(
            all(
                item["accepted"] is False
                for item in online["acceptance"].values()
            )
        )

    def test_feedback_fits_never_become_command_tables(self) -> None:
        """Retain each feedback fit without inventing actuator commands."""
        config = imported_config()
        for role in live_motion.ROLES:
            arm = config["online_backend"]["arms"][role]
            side = config["arms"][role]["model_arm"]
            original = json.loads(
                (
                    paths.REPLAY_DIR / f"multi_episode/gripper_{side}.json"
                ).read_text()
            )
            self.assertEqual(
                arm["gripper_readback_calibration"]["reading_range"],
                original["reading_range"],
            )
            self.assertNotIn("gripper_policy_map", arm)
            self.assertEqual(arm["gripper_mode"], "open_close")
            low = original["reading_range"][0]
            self.assertEqual(
                arm["grasp_feedback_range"], [int(low), int(low) + 2]
            )

    def test_existing_operator_values_are_preserved(self) -> None:
        """Keep existing parking, feedback and endpoint commands on import."""
        hardware = json.loads(
            (paths.CONFIGS_DIR / "usb_cycle_hardware.json").read_text()
        )
        config = real_runtime.template(hardware)
        arm = config["online_backend"]["arms"]["source_arm"]
        arm["park_world_tcp"] = np.eye(4).tolist()
        arm["open_feedback_range"] = [83, 87]
        config["arms"]["source_arm"]["gripper_close_command"] = 2
        original = copy.deepcopy(config)
        result = supplied_calibration.import_configuration(config)
        self.assertEqual(config, original)
        for field in ("park_world_tcp", "open_feedback_range", "gripper_mode"):
            self.assertEqual(
                result["online_backend"]["arms"]["source_arm"][field],
                original["online_backend"]["arms"]["source_arm"][field],
            )
        self.assertEqual(result["arms"], original["arms"])

    def test_changed_sources_and_geometry_are_refused(self) -> None:
        """Bind actual file contents and generated coordinates independently."""
        config = imported_config()
        changed = copy.deepcopy(config)
        changed["online_backend"]["scene"]["fixtures"]["source"][
            "T_world_fixture"
        ][0][3] += 0.01
        with self.assertRaisesRegex(ValueError, "Imported field changed"):
            supplied_calibration.validate_import(changed)
        with tempfile.TemporaryDirectory(
            prefix="usb-source-test-"
        ) as temporary:
            source = Path(temporary) / "source.json"
            source.write_text("{}")
            receipt = config["online_backend"]["calibration_import"]
            receipt["sources_sha256"][str(source)] = (
                supplied_calibration.file_hash(source)
            )
            source.write_text('{"changed": true}')
            with self.assertRaisesRegex(ValueError, "source changed"):
                supplied_calibration.validate_import(config)

    def test_teaching_parking_does_not_invalidate_static_calibration(
        self,
    ) -> None:
        """Keep motion acceptance separate from static calibration."""
        config = imported_config()
        config["online_backend"]["arms"]["source_arm"]["park_world_tcp"][2][
            3
        ] += 0.01
        supplied_calibration.validate_import(config)
        report = "\n".join(
            real_runtime.validate_hardware(config, commissioning=True)
        )
        self.assertNotIn("motion_envelope requires", report)
        self.assertNotIn("calibration requires", report)

    def test_preflight_reuses_calibration_without_claiming_acceptance(
        self,
    ) -> None:
        """Reuse calibration and retain gripper, scene and force gates."""
        config = imported_config()
        report = "\n".join(
            real_runtime.validate_hardware(config, commissioning=True)
        )
        for obsolete in (
            "marker_size_m",
            "T_marker_fixture",
            "empty_reference",
            "roi_xyxy",
            "physical_real2sim_acceptance is not true",
            "physical grasp point has not been independently measured",
            "calibration requires accepted",
        ):
            self.assertNotIn(obsolete, report)
        for required in (
            "gripper_mapping requires",
            "hardware_control_authorized",
        ):
            self.assertIn(required, report)
        self.assertNotIn("force_stop requires", report)
        for removed in (
            "scene_observation requires",
            "motion_envelope requires",
        ):
            self.assertNotIn(removed, report)
        normal = "\n".join(real_runtime.validate_hardware(config))
        self.assertIn("calibration requires", normal)
        self.assertIn("backend_trial requires", normal)
        self.assertNotIn("physical_real2sim_acceptance is not true", normal)

    def test_deployment_binds_without_empty_capture(self) -> None:
        """Bind source resources while retaining the frozen policy."""
        config = imported_config()
        with tempfile.TemporaryDirectory(prefix="usb-bind-test-") as temporary:
            directory = Path(temporary)
            running = directory / "run.json"
            running.write_text(json.dumps(config))
            receipt = directory / "deployment.json"
            binding = real_runtime.bind(real_runtime.PACKAGE, running, receipt)
            self.assertIn(
                str(supplied_calibration.REFERENCE_IMAGE.resolve()),
                binding["resources_sha256"],
            )
            self.assertFalse(binding["hardware_validated"])


class CalibratedVisionTest(unittest.TestCase):
    """Exercise real projection, feature matching and depth evidence."""

    def source_and_frame(
        self,
    ) -> tuple[scene_calibrated.CalibratedSceneSource, camera.Frame]:
        """Use the supplied RGB image and synthetic depth for regression."""
        config = imported_config()
        source = scene_calibrated.CalibratedSceneSource(config)
        intrinsic = config["perception"]["head_camera_intrinsics"]["color"]
        frame = camera.Frame(
            source.reference.copy(),
            np.ones(source.reference.shape[:2], dtype=np.uint16) * 1000,
            time.time(),
            tuple(intrinsic[name] for name in ("fx", "fy", "cx", "cy")),
            0.001,
            frame_id="offline-test",
            depth_aligned_to_color=True,
        )
        # The recording moved the output tray by about 100 mm. Assemble its
        # known plane appearance at the supplied workcell placement.
        matrix, distortion = source._intrinsics(frame)
        source._prepare_capture(frame, frame.depth * 0.001, matrix, distortion)
        for name, mask in source._feature_masks.items():
            frame.color[mask > 0] = source._feature_references[name][mask > 0]
        return source, frame

    def test_projected_regions_and_original_fixture_features(self) -> None:
        """Generate all 25 regions and recognize the original fixture image."""
        source, frame = self.source_and_frame()
        matrix, distortion = source._intrinsics(frame)
        source._prepare_capture(frame, frame.depth * 0.001, matrix, distortion)
        self.assertEqual(len(source._volumes), 25)
        self.assertEqual(
            set(source._fixtures(frame.color, matrix, distortion)),
            set(live_scene.FIXTURES),
        )
        # Pose priors remain clearly distinguished from live registration.
        self.assertEqual(
            source.settings["fixture_pose_source"],
            "supplied_fixed_calibration_with_image_checks",
        )

    def test_moved_and_occluded_fixture_images_fail(self) -> None:
        """Refuse a real feature shift and an image without visible texture."""
        source, frame = self.source_and_frame()
        matrix, distortion = source._intrinsics(frame)
        source._prepare_capture(frame, frame.depth * 0.001, matrix, distortion)
        moved = cv2.warpAffine(
            frame.color,
            np.float32([[1, 0, 8], [0, 1, 0]]),
            (frame.color.shape[1], frame.color.shape[0]),
        )
        for image in (moved, np.zeros_like(frame.color)):
            with self.assertRaises(ValueError):
                source._fixtures(image, matrix, distortion)

    def test_intrinsics_change_is_not_silently_reprojected(self) -> None:
        """Refuse a camera change even though projection could still succeed."""
        source, frame = self.source_and_frame()
        matrix, distortion = source._intrinsics(frame)
        matrix[0, 0] += 1
        with self.assertRaisesRegex(ValueError, "intrinsics differ"):
            source._prepare_capture(
                frame, frame.depth * 0.001, matrix, distortion
            )

    def test_complete_inventory_keeps_cad_priors_distinct_from_fitted_pose(
        self,
    ) -> None:
        """Run native observation on projected synthetic depth surfaces."""
        source, frame = self.source_and_frame()
        depth = np.full(frame.color.shape[:2], 1.2)
        for entry in source.settings["fixtures"]["source"]["slots"]:
            roi = entry["roi_xyxy"]
            pose, bounds = source._volumes[tuple(roi)]
            x0, y0, x1, y1 = roi
            directions = source._world_rays[y0:y1, x0:x1] @ pose[:3, :3]
            origin = (source.world_camera[:3, 3] - pose[:3, 3]) @ pose[:3, :3]
            near, far = scene_calibrated.ray_box_intervals(
                origin, directions, bounds
            )
            valid = np.isfinite(near)
            region = depth[y0:y1, x0:x1]
            region[valid] = (near[valid] + far[valid]) / 2
        frame = dataclasses.replace(
            frame, depth=depth, depth_scale_m=1.0, timestamp=time.time()
        )
        source._service_checked = True
        source.classifier = mock.Mock()
        source.classifier.classify.return_value = {
            "visible": True,
            "state": "off",
        }

        def measured(
            frame: camera.Frame,
            depth: np.ndarray,
            mask: np.ndarray,
            expected: np.ndarray,
            intrinsics: np.ndarray,
            **kwargs: object,
        ) -> np.ndarray:
            del frame, depth, mask, intrinsics, kwargs
            result = expected.copy()
            result[0, 3] += 0.0001
            return result

        with mock.patch.object(source, "_fit", side_effect=measured) as fit:
            observation = source.observe(
                {"head": frame}, {"active_usb_id": "usb_5"}
            )
        self.assertEqual(len(observation.objects), 12)
        self.assertIsNone(observation.occupant("detector"))
        self.assertTrue(observation.objects["usb_5"].pose_measured)
        self.assertFalse(observation.objects["usb_0"].pose_measured)
        target = observation.slots["source"][(1, 1)]
        self.assertAlmostEqual(
            observation.objects["usb_5"].world_pose[0, 3],
            target[0, 3] + 0.0001,
        )
        fit.assert_called_once()

    def test_ray_box_parallel_hit_and_miss(self) -> None:
        """Handle camera-Z ray parameters and parallel directions."""
        entry, exit_ = scene_calibrated.ray_box_intervals(
            np.zeros(3),
            np.array([[0, 0, 1], [1, 0, 1], [0, 0, -1]]),
            np.array([[-0.1, -0.1, 1], [0.1, 0.1, 2]]),
        )
        np.testing.assert_allclose([entry[0], exit_[0]], [1, 2])
        self.assertTrue(np.isinf(entry[1:]).all())

    def test_occupancy_uses_current_depth_and_rejects_occlusion(self) -> None:
        """Distinguish surfaces inside, behind and in front of a CAD volume."""
        source = object.__new__(scene_calibrated.CalibratedSceneSource)
        source.settings = {
            "occupied_minimum_pixels": 64,
            "minimum_depth_fraction": 0.9,
            "empty_depth_tolerance_m": 0.003,
            "empty_maximum_changed_pixels": 8,
        }
        source.world_camera = np.eye(4)
        source._world_rays = np.zeros((20, 20, 3))
        source._world_rays[:, :, 2] = 1
        pose = np.eye(4)
        bounds = np.array([[-1, -1, 1], [1, 1, 1.1]])
        source._volumes = {(0, 0, 20, 20): (pose, bounds)}
        source.occupancy_evidence = {}
        source._occupancy_matcher = None
        roi = [0, 0, 20, 20]
        self.assertFalse(source._occupancy(np.full((20, 20), 1.2), roi)[0])
        self.assertTrue(source._occupancy(np.full((20, 20), 1.05), roi)[0])
        for value in (0.9, np.nan, 0):
            with self.subTest(value=value), self.assertRaises(ValueError):
                source._occupancy(np.full((20, 20), value), roi)
        ambiguous = np.full((20, 20), 1.2)
        ambiguous.ravel()[:20] = 1.05
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            source._occupancy(ambiguous, roi)


if __name__ == "__main__":
    unittest.main()
