"""Regress moved-tray registration and measured-state path refusal."""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import cv2
import mujoco
import numpy as np
from scipy.spatial import transform

from common import paths
from sim2real import camera
from sim2real import bundle_perception
from sim2real import bundle_slide
from sim2real import live_motion
from sim2real import live_scene
from sim2real import online_backend
from sim2real import real_runtime
from sim2real import realman
from sim2real import registered_motion
from sim2real import scene_calibrated
from sim2real import scene_registration
from sim2real import supplied_calibration


def configuration() -> dict[str, Any]:
    """Build test-only configuration from unchanged supplied calibration."""
    hardware = json.loads(
        (paths.CONFIGS_DIR / "usb_cycle_hardware.json").read_text()
    )
    config = supplied_calibration.import_configuration(
        real_runtime.template(hardware)
    )
    return scene_registration.configure(config)


def synthetic_capture(
    source: scene_registration.RegisteredSceneSource,
    poses: dict[str, np.ndarray],
    *,
    holes: bool = True,
    source_extension_m: float = 0.0,
    source_extension_half_y_m: float = 0.0,
) -> camera.Frame:
    """Render bundle-compatible tray, detector and slot RGB-D evidence."""
    color = np.empty_like(source.reference)
    color[:] = [70, 92, 118]
    specs = source.config["perception"]["head_camera_intrinsics"]["color"]
    intrinsics = np.array(
        [
            [specs["fx"], 0, specs["cx"]],
            [0, specs["fy"], specs["cy"]],
            [0, 0, 1],
        ]
    )
    distortion = np.asarray(specs["coeffs"])
    shape = color.shape[:2]
    depth = np.full(shape, 1.2)
    ys, xs = np.indices(shape)
    pixels = np.stack([xs, ys], axis=-1).astype(np.float64)
    normalized = cv2.undistortPoints(
        pixels.reshape(-1, 1, 2), intrinsics, distortion
    ).reshape(*shape, 2)
    world_rays = (
        np.dstack([normalized, np.ones(shape)])
        @ source.world_camera[:3, :3].T
    )

    def plane_depth(pose: np.ndarray, local_z: float) -> np.ndarray:
        normal = pose[:3, 2]
        plane = pose[:3, 3] + normal * local_z
        return np.dot(
            normal,
            plane - source.world_camera[:3, 3],
        ) / (world_rays @ normal)

    def project(points: np.ndarray, pose: np.ndarray) -> np.ndarray:
        world = points @ pose[:3, :3].T + pose[:3, 3]
        camera_points = (
            world - source.world_camera[:3, 3]
        ) @ source.world_camera[:3, :3]
        pixels, _ = cv2.projectPoints(
            camera_points,
            np.zeros(3),
            np.zeros(3),
            intrinsics,
            distortion,
        )
        return np.round(pixels.reshape(-1, 2)).astype(np.int32)

    def rectangle(
        pose: np.ndarray,
        low_x: float,
        low_y: float,
        high_x: float,
        high_y: float,
        z: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        corners = np.array(
            [
                [low_x, low_y, z],
                [high_x, low_y, z],
                [high_x, high_y, z],
                [low_x, high_y, z],
            ]
        )
        mask = np.zeros(shape, np.uint8)
        cv2.fillConvexPoly(mask, project(corners, pose), 255)
        return mask > 0, plane_depth(pose, z)

    all_poses = {
        name: pose.copy() for name, pose in source.reference_fixtures.items()
    }
    all_poses.update(poses)
    for name, pose in all_poses.items():
        fixture = source.settings["fixtures"][name]
        bounds = np.asarray(fixture["bounds_fixture_m"])
        top = bounds[1, 2]
        if name == "detector":
            lid, distance = rectangle(
                pose, -0.031, -0.025, 0.031, 0.025, 0.030
            )
            color[lid] = [18, 18, 18]
            depth[lid] = distance[lid]
            diffuser, _ = rectangle(
                pose, 0.000, -0.005, 0.024, 0.019, 0.0302
            )
            color[diffuser] = [220, 220, 220]
            guide, _ = rectangle(
                pose, -0.0215, -0.0109, -0.0085, -0.0051, 0.0334
            )
            color[guide] = [75, 75, 75]
            continue
        mask, distance = rectangle(
            pose,
            bounds[0, 0],
            bounds[0, 1],
            bounds[1, 0],
            bounds[1, 1],
            top,
        )
        color[mask] = [205, 205, 205]
        depth[mask] = distance[mask]
        if holes:
            for entry in fixture["slots"]:
                center = np.asarray(entry["T_fixture_usb_target"])[:2, 3]
                slot, _ = rectangle(
                    pose,
                    center[0] - 0.00665,
                    center[1] - 0.0029,
                    center[0] + 0.00665,
                    center[1] + 0.0029,
                    top + 0.00002,
                )
                color[slot] = [35, 35, 35]
            for screw in source._tray_cad["screw_holes_cad_m"]:
                screw_hole, _ = rectangle(
                    pose,
                    screw[0] - 0.003,
                    screw[1] - 0.003,
                    screw[0] + 0.003,
                    screw[1] + 0.003,
                    top + 0.00003,
                )
                color[screw_hole] = [25, 25, 25]
        if name == "source" and source_extension_m > 0:
            extension, distance = rectangle(
                pose,
                bounds[1, 0],
                -source_extension_half_y_m,
                bounds[1, 0] + source_extension_m,
                source_extension_half_y_m,
                top,
            )
            color[extension] = [205, 205, 205]
            depth[extension] = distance[extension]
    return camera.Frame(
        color,
        depth,
        time.time(),
        (specs["fx"], specs["fy"], specs["cx"], specs["cy"]),
        1.0,
        {"model": "none", "coeffs": specs["coeffs"]},
        f"synthetic:{time.monotonic_ns()}",
        True,
    )


class RegistrationTest(unittest.TestCase):
    """Measure moved CAD plates, without reusing old world poses."""

    def test_source_rim_and_remaining_plugs_constrain_rotated_fit(self) -> None:
        """Reject one displaced plug and refit holes in the corrected frame."""
        source = scene_registration.RegisteredSceneSource(configuration())
        cad = source._tray_cad
        truth = source.reference_fixtures["source"].copy()
        truth[:3, :3] = transform.Rotation.from_euler("z", -0.74).as_matrix()
        frame = synthetic_capture(source, {"source": truth})
        intrinsics, _ = source._intrinsics(frame)
        features = bundle_perception._image_features(frame.color)
        mask = np.zeros(frame.color.shape[:2], dtype=bool)
        # Only the last row remains. One USB leans away from its slot.
        x, y = np.mgrid[-0.006:0.0061:0.001, -0.002:0.0021:0.001]
        plug = np.c_[x.ravel(), y.ravel(), np.full(x.size, 0.025)]
        points = np.vstack([
            plug + hole["center_cad_m"] + [shift, 0, 0]
            for hole, shift in zip(
                cad["holes"][-4:], [0.001, 0.001, 0.001, -0.005], strict=True
            )
        ])
        seed = truth.copy()
        seed[:2, 3] += truth[:2, :2] @ [0.003, -0.002]
        initial = {
            "T_world_fixture": seed.tolist(),
            "alignment_score": 1.0,
            "plate_extent": None,
        }
        kwargs = dict(
            cad=cad, features=features, arm_mask=mask,
            world_points=points @ truth[:3, :3].T + truth[:3, 3],
            image=frame.color, depth_m=frame.depth,
            world_camera=source.world_camera, intrinsics=intrinsics,
        )
        result = bundle_perception._refine_source_tray(initial, **kwargs)
        fit = result["source_refinement"]
        self.assertEqual(
            fit["usb_inliers"], ["TRAY_S09", "TRAY_S10", "TRAY_S11"]
        )
        self.assertGreater(fit["usb_residual_xy_m"][0], 0)
        final = np.asarray(result["T_world_fixture"])
        self.assertLess(live_scene.errors(truth, final)[0], 0.001)
        for hole, target in zip(result["holes"], cad["holes"], strict=True):
            np.testing.assert_allclose(
                hole["T_world_hole"], final @ target["T_cad_hole_m"]
            )
        mask[:] = True
        self.assertIs(
            bundle_perception._refine_source_tray(initial, **kwargs), initial
        )

    def test_configuration_preserves_sources_and_acceptance(self) -> None:
        """Keep authorization and calibration provenance unchanged."""
        config = configuration()
        supplied_calibration.validate_import(config)
        self.assertFalse(config["hardware_control_authorized"])
        self.assertTrue(
            all(
                item["accepted"] is False
                for item in config["online_backend"]["acceptance"].values()
            )
        )
        with (
            mock.patch.object(realman, "RealManArm") as arms,
            mock.patch.object(camera, "CameraManager") as cameras,
            mock.patch.object(live_scene, "open_service") as service,
        ):
            source = scene_calibrated.create_source(config)
            self.assertIsInstance(
                source, scene_registration.RegisteredSceneSource
            )
        arms.assert_not_called()
        cameras.assert_not_called()
        service.assert_not_called()

    def test_user_camera_extrinsics_drive_bundle_registration(self) -> None:
        """Use the user transform for every head-camera backprojection."""
        config = configuration()
        expected = np.asarray(
            config["perception"]["T_world_head_camera"], dtype=float
        )
        source = scene_registration.RegisteredSceneSource(config)
        poses = {
            name: source.reference_fixtures[name].copy()
            for name in scene_registration.TRAYS
        }
        frame = synthetic_capture(source, poses)
        with (
            mock.patch.object(
                bundle_perception,
                "localize_tray",
                wraps=bundle_perception.localize_tray,
            ) as trays,
            mock.patch.object(
                bundle_perception,
                "localize_detector",
                wraps=bundle_perception.localize_detector,
            ) as detector,
        ):
            source.localize(frame)
        self.assertEqual(trays.call_count, 2)
        detector.assert_called_once()
        for call in (*trays.call_args_list, detector.call_args):
            np.testing.assert_allclose(
                call.kwargs["world_camera"], expected, atol=0, rtol=0
            )
        np.testing.assert_allclose(
            detector.call_args.kwargs["seed_pose"],
            source.reference_fixtures["detector"],
        )

    def test_deployment_binds_inline_and_external_collision_meshes(
        self,
    ) -> None:
        """Bind all collision resources without opening hardware."""
        with tempfile.TemporaryDirectory(
            prefix="usb-registered-deployment-"
        ) as temporary:
            directory = Path(temporary)
            config = directory / "run.json"
            receipt = directory / "deployment.json"
            config.write_text(json.dumps(configuration()))
            binding = real_runtime.bind(real_runtime.PACKAGE, config, receipt)
            self.assertIn(
                str(registered_motion.tcp_frames.PHYSICAL_MODEL),
                binding["resources_sha256"],
            )
            checked = real_runtime.check(
                real_runtime.PACKAGE, config, receipt, commissioning=True
            )
            self.assertFalse(
                any("binding changed" in gap for gap in checked["blockers"])
            )

    def test_moved_plates_update_slot_targets_on_every_capture(self) -> None:
        """Recover translation and yaw, preserving every row/column identity."""
        source = scene_registration.RegisteredSceneSource(configuration())
        for delta in ([-0.02, 0.03, 0], [-0.01, 0.045, 0]):
            poses = {
                name: source.reference_fixtures[name].copy()
                for name in scene_registration.TRAYS
            }
            poses["source"][:3, 3] += delta
            poses["source"][:3, :3] = transform.Rotation.from_euler(
                "z", 0.15
            ).as_matrix()
            poses["output"][:3, 3] += [0.01, 0.025, 0]
            frame = synthetic_capture(source, poses)
            report = source.localize(frame)
            self.assertFalse(report["inventory_verified"])
            for name in scene_registration.TRAYS:
                actual = np.asarray(report["fixtures"][name])
                distance, angle = live_scene.errors(actual, poses[name])
                self.assertLess(distance, 0.002)
                self.assertLess(angle, 0.02)
                self.assertEqual(len(report["slots"][name]), 12)
                slot = report["slots"][name][0]
                local = np.asarray(
                    source.settings["fixtures"][name]["slots"][0][
                        "T_fixture_usb_target"
                    ]
                )
                np.testing.assert_allclose(
                    slot["T_world_usb_target"], actual @ local
                )
            self.assertGreater(
                live_scene.errors(
                    np.asarray(report["fixtures"]["source"]),
                    source.reference_fixtures["source"],
                )[0],
                0.02,
            )

    def test_white_plate_without_slot_pattern_is_rejected(self) -> None:
        """Refuse a white plate that lacks the CAD slot evidence."""
        source = scene_registration.RegisteredSceneSource(configuration())
        poses = {
            name: source.reference_fixtures[name].copy()
            for name in scene_registration.TRAYS
        }
        frame = synthetic_capture(source, poses, holes=False)
        with self.assertRaisesRegex(ValueError, "CAD slot pattern"):
            source.localize(frame)

    def test_sparse_plate_extension_does_not_expand_the_cad_footprint(
        self,
    ) -> None:
        """Ignore a sparse attachment but reject a wider physical plate."""
        for extension, half_y, accepted in (
            (0.012, 0.001, True),
            (0.040, 0.050, False),
        ):
            source = scene_registration.RegisteredSceneSource(configuration())
            poses = {
                name: source.reference_fixtures[name].copy()
                for name in scene_registration.TRAYS
            }
            frame = synthetic_capture(
                source,
                poses,
                source_extension_m=extension,
                source_extension_half_y_m=half_y,
            )
            with self.subTest(extension=extension, accepted=accepted):
                if accepted:
                    report = source.localize(frame)
                    distance, angle = live_scene.errors(
                        np.asarray(report["fixtures"]["source"]),
                        poses["source"],
                    )
                    self.assertLess(distance, 0.002)
                    self.assertLess(angle, 0.02)
                    continue
                with self.assertRaisesRegex(ValueError, "CAD footprint"):
                    source.localize(frame)

    def test_stale_capture_and_overlapping_role_domains_are_rejected(
        self,
    ) -> None:
        """Reject cached observations and ambiguous identical-tray ownership."""
        config = configuration()
        source = scene_registration.RegisteredSceneSource(config)
        frame = synthetic_capture(
            source,
            {
                name: source.reference_fixtures[name].copy()
                for name in scene_registration.TRAYS
            },
        )
        with self.assertRaisesRegex(ValueError, "stale"):
            source.localize(
                dataclasses.replace(frame, timestamp=time.time() - 10)
            )
        bad = copy.deepcopy(config["online_backend"]["scene"]["registration"])
        bad["center_bounds_world_m"]["output"] = bad["center_bounds_world_m"][
            "source"
        ]
        with self.assertRaisesRegex(ValueError, "domains overlap"):
            scene_registration.validate_settings(bad)

    def test_fixture_overlap_is_rejected(self) -> None:
        """Keep a geometrically fitted tray away from the detector."""
        source = scene_registration.RegisteredSceneSource(configuration())
        fixtures = copy.deepcopy(source.reference_fixtures)
        fixtures["source"] = fixtures["detector"].copy()
        with self.assertRaisesRegex(ValueError, "clearance too small"):
            source._validate_layout(fixtures)

    def test_shared_domain_tracks_rotated_and_shifted_trays(self) -> None:
        """Allow full-FOV tray yaw/translation with cross-frame tracking."""
        config = configuration()
        reg = config["online_backend"]["scene"]["registration"]
        z_low, z_high = (
            reg["center_bounds_world_m"]["source"][0][2],
            reg["center_bounds_world_m"]["source"][1][2],
        )
        fov_box = [[-0.57, -0.15, z_low], [0.50, 0.43, z_high]]
        reg["allow_shared_tray_domain"] = True
        reg["maximum_yaw_change_rad"] = math.pi
        reg["maximum_translation_m"] = 0.9
        reg["center_bounds_world_m"]["source"] = copy.deepcopy(fov_box)
        reg["center_bounds_world_m"]["output"] = copy.deepcopy(fov_box)
        source = scene_registration.RegisteredSceneSource(config)
        table_z = float(source.reference_fixtures["source"][2, 3])

        def tray_pose(x: float, y: float, yaw_deg: float) -> np.ndarray:
            pose = np.eye(4)
            pose[:3, :3] = transform.Rotation.from_euler(
                "z", math.radians(yaw_deg)
            ).as_matrix()
            pose[:3, 3] = [x, y, table_z]
            return pose

        first_poses = {
            "source": tray_pose(-0.10, 0.12, 90.0),
            "output": tray_pose(0.16, 0.12, -90.0),
        }
        first_frame = synthetic_capture(source, first_poses)
        first_report = source.localize(first_frame)
        for name in scene_registration.TRAYS:
            actual = np.asarray(first_report["fixtures"][name])
            self.assertLess(
                float(np.linalg.norm(actual[:3, 3] - first_poses[name][:3, 3])),
                0.003,
            )
            yaw_actual = math.atan2(actual[1, 0], actual[0, 0])
            yaw_target = math.atan2(
                first_poses[name][1, 0], first_poses[name][0, 0]
            )
            yaw_diff = abs(
                ((yaw_actual - yaw_target + math.pi / 2) % math.pi)
                - math.pi / 2
            )
            self.assertLess(yaw_diff, 0.03)

        # Shift source tray across X=0 in the next frame; cross-frame tracking
        # must keep source/output identities consistent.
        second_poses = {
            "source": tray_pose(0.02, 0.18, 45.0),
            "output": tray_pose(0.24, 0.12, -45.0),
        }
        second_frame = dataclasses.replace(
            synthetic_capture(source, second_poses),
            frame_id="synthetic:shared-domain-frame-2",
        )
        second_report = source.localize(second_frame)
        for name in scene_registration.TRAYS:
            actual = np.asarray(second_report["fixtures"][name])
            self.assertLess(
                float(
                    np.linalg.norm(actual[:3, 3] - second_poses[name][:3, 3])
                ),
                0.003,
            )


class BundleOccupancyTest(unittest.TestCase):
    """Check bundle-confirmed partial depth without weakening empty slots."""

    def source(self) -> scene_registration.RegisteredSceneSource:
        """Build the minimal evidence required by the authorization hook."""
        source = object.__new__(scene_registration.RegisteredSceneSource)
        source.settings = {
            "occupied_minimum_pixels": 64,
            "fixtures": {
                "source": {
                    "slots": [
                        {
                            "slot": [0, 0],
                            "roi_xyxy": [10, 20, 30, 40],
                        }
                    ]
                },
                "output": {"slots": []},
                "detector": {"roi_xyxy": [50, 60, 70, 80]},
            },
        }
        source.registration_evidence = {
            "source": {
                "holes": [
                    {
                        "row": 0,
                        "col": 0,
                        "occupied": True,
                        "occluded": False,
                    }
                ]
            },
            "output": {"holes": []},
            "detector": {},
        }
        source.occupancy_evidence = {
            (10, 20, 30, 40): {
                "selected_pixels": 400,
                "foreground_pixels": 8,
            }
        }
        return source

    def test_complementary_depth_only_confirms_visible_output_background(
        self,
    ) -> None:
        """Require fresh, complementary depth and no conflicting foreground."""
        source = self.source()
        source.settings.update(
            minimum_depth_fraction=0.9,
            empty_depth_tolerance_m=0.003,
            empty_maximum_changed_pixels=8,
        )
        for items in (
            source.settings["fixtures"],
            source.registration_evidence,
        ):
            items["source"], items["output"] = items["output"], items["source"]
        hole = source.registration_evidence["output"]["holes"][0]
        hole.update(
            occupied=False,
            occupancy_score=0.0,
            arm_occlusion_ratio=0.0,
            protrusion_ratio=0.0,
            rgb_body_evidence=0.0,
        )
        source.output_depth_evidence = []
        source._previous_head = None
        source.world_camera = np.eye(4)
        source._world_rays = np.zeros((40, 30, 3))
        source._world_rays[:, :, 2] = 1
        roi = [10, 20, 30, 40]
        bounds = np.array([[-1, -1, 1], [1, 1, 1.1]])
        source._volumes = {tuple(roi): (np.eye(4), bounds)}
        source._occupancy_matcher = mock.Mock(
            settings={
                "maximum_translation_m": 0.012,
                "maximum_correspondence_m": 0.002,
                "maximum_rotation_rad": 0.12,
            }
        )
        source._occupancy_matcher.match.side_effect = ValueError("no fit")
        depth = np.full((40, 30), 1.2)
        depth[20:24] = 0
        prior = np.full_like(depth, 1.2)
        prior[36:] = 0
        current = camera.Frame(
            color=np.zeros((40, 30, 3), dtype=np.uint8),
            depth=depth,
            timestamp=10.0,
            depth_scale_m=1.0,
            depth_aligned_to_color=True,
            frame_id="head:2",
        )
        previous = dataclasses.replace(
            current, depth=prior, timestamp=9.96, frame_id="head:1"
        )
        with mock.patch.object(
            scene_calibrated.CalibratedSceneSource,
            "observe",
            side_effect=lambda *_: source._occupancy(depth, roi),
        ):

            def observe(frame: camera.Frame) -> None:
                source.observe({"head": current}, {}, previous_head=frame)

            observe(previous)
            self.assertTrue(source.output_depth_evidence[0]["confirmed_empty"])
            self.assertIsNone(source._previous_head)
            for changes in (
                {"depth": depth},
                {"timestamp": 9.0},
                {"frame_id": current.frame_id},
                {"depth_aligned_to_color": False},
                {"depth": np.zeros_like(depth)},
                {"depth": np.full_like(depth, 1.05)},
            ):
                with (
                    self.subTest(keys=list(changes)),
                    self.assertRaisesRegex(ValueError, "ambiguous"),
                ):
                    observe(dataclasses.replace(previous, **changes))
            for changes in (
                {"occluded": True},
                {"rgb_body_evidence": 0.5},
                {"protrusion_ratio": 0.1},
                {"arm_occlusion_ratio": 0.1},
            ):
                with (
                    mock.patch.dict(hole, changes),
                    self.assertRaisesRegex(ValueError, "ambiguous"),
                ):
                    observe(previous)
            depth[27, 15] = 1.05
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                observe(previous)
            depth[24:27] = 0.9
            with self.assertRaisesRegex(ValueError, "occluded"):
                observe(previous)

    def test_bundle_confirmed_slot_authorizes_sparse_front_depth(self) -> None:
        """Keep an occupied slot at the minimum score with sparse front pixels."""
        source = self.source()
        source.registration_evidence["source"]["holes"][0].update(
            occupancy_score=0.80,
            protrusion_ratio=0.378,
            rgb_body_evidence=0.80,
        )
        source.config = {
            "online_backend": {"allow_registered_pose_fallback": True}
        }
        depth = np.ones((100, 120), dtype=float)
        foreground = np.zeros((20, 20), dtype=bool)
        foreground[5:7, 6:10] = True

        result = source._authorize_bundle_occupancy(
            [10, 20, 30, 40],
            ValueError("Projected USB volume is occluded"),
            depth,
            foreground,
        )

        self.assertIsNotNone(result)
        occupied, mask = result
        self.assertTrue(occupied)
        self.assertEqual(np.count_nonzero(mask[20:40, 10:30]), 8)
        evidence = source.occupancy_evidence[(10, 20, 30, 40)]
        self.assertTrue(
            evidence["depth_front_occlusion_authorized_by_bundle_cad"]
        )
        self.assertTrue(evidence["partial_depth_authorized_by_bundle_cad"])
        self.assertTrue(source.allow_registered_pose_fallback([10, 20, 30, 40]))

    def test_uncertain_or_unconfirmed_bundle_slot_stays_rejected(self) -> None:
        """Do not turn missing or low-score bundle classifications into hits."""
        for updates in (
            {"occupied": False, "occupancy_score": 1.0},
            {"occupied": True, "occluded": True, "occupancy_score": 1.0},
            {"occupied": True, "occupancy_score": 0.799},
        ):
            source = self.source()
            source.registration_evidence["source"]["holes"][0].update(
                protrusion_ratio=0.55,
                rgb_body_evidence=0.5,
                **updates,
            )
            result = source._authorize_bundle_occupancy(
                [10, 20, 30, 40],
                ValueError("Projected USB volume is occluded"),
                np.ones((100, 120), dtype=float),
                np.ones((20, 20), dtype=bool),
            )
            self.assertIsNone(result)

    def test_bundle_confirmation_overrides_zero_foreground_depth(self) -> None:
        """Authorize a confirmed slot when the depth gate returns empty."""
        source = self.source()
        roi = [10, 20, 30, 40]
        mask = np.zeros((100, 120), dtype=bool)
        source.registration_evidence["source"]["holes"][0].update(
            occupancy_score=0.80,
            protrusion_ratio=0.30,
            rgb_body_evidence=0.80,
        )
        source.occupancy_evidence[tuple(roi)] = {
            "selected_pixels": 400,
            "foreground_pixels": 0,
        }
        with mock.patch.object(
            scene_calibrated.CalibratedSceneSource,
            "_occupancy",
            return_value=(False, mask),
        ):
            occupied, actual_mask = source._occupancy(
                np.ones((100, 120), dtype=float), roi
            )

        self.assertTrue(occupied)
        self.assertFalse(np.any(actual_mask))
        self.assertTrue(source.occupancy_evidence[tuple(roi)]["occupied"])

    def test_bundle_confirmed_detector_hole_authorizes_occupancy(self) -> None:
        """Resolve detector hole occupancy and pose fallback like tray slots."""
        source = self.source()
        detector_roi = [50, 60, 70, 80]
        source.settings["fixtures"]["detector"] = {"roi_xyxy": detector_roi}
        source.registration_evidence["detector"] = {
            "hole": {
                "occupied": True,
                "occluded": False,
                "occupancy_score": 0.90,
                "protrusion_ratio": 0.42,
                "rgb_body_evidence": 0.85,
            }
        }
        source.occupancy_evidence[tuple(detector_roi)] = {
            "selected_pixels": 400,
            "foreground_pixels": 0,
        }
        source.config = {
            "online_backend": {"allow_registered_pose_fallback": True}
        }
        depth = np.ones((100, 120), dtype=float)
        foreground = np.zeros((20, 20), dtype=bool)

        result = source._authorize_bundle_occupancy(
            detector_roi,
            ValueError("Projected USB volume is occluded"),
            depth,
            foreground,
        )

        self.assertIsNotNone(result)
        occupied, _ = result
        self.assertTrue(occupied)
        self.assertTrue(source.allow_registered_pose_fallback(detector_roi))

        for updates in (
            {"occupied": False, "occupancy_score": 1.0},
            {"occupied": True, "occluded": True, "occupancy_score": 1.0},
            {"occupied": True, "occupancy_score": 0.799},
        ):
            hole = {
                "occupied": True,
                "occluded": False,
                "occupancy_score": 0.90,
                "protrusion_ratio": 0.42,
                "rgb_body_evidence": 0.85,
                **updates,
            }
            source.registration_evidence["detector"]["hole"] = hole
            self.assertIsNone(
                source._authorize_bundle_occupancy(
                    detector_roi,
                    ValueError("Projected USB volume is occluded"),
                    depth,
                    foreground,
                )
            )

    def test_detector_arm_occlusion_clearance_preserves_seated_usb(
        self,
    ) -> None:
        """Do not mask a 68 mm seated USB when using detector clearance."""
        intrinsics = np.array(
            [[500.0, 0.0, 40.0], [0.0, 500.0, 40.0], [0.0, 0.0, 1.0]],
            dtype=float,
        )
        # Camera looks straight down from z = 0.50 m onto table_z = 0.0 m.
        world_camera = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 0.50],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        depth_m = np.full((80, 80), 0.50, dtype=float)
        depth_m[20, 20] = 0.50 - 0.068  # Seated USB top (~68 mm above table).
        depth_m[60, 60] = 0.50 - 0.120  # Robot arm (~120 mm above table).

        default_mask = bundle_perception._arm_occlusion_mask(
            depth_m, world_camera, intrinsics, 0.0
        )
        detector_mask = bundle_perception._arm_occlusion_mask(
            depth_m, world_camera, intrinsics, 0.0, clearance_m=0.095
        )

        self.assertTrue(default_mask[20, 20])
        self.assertFalse(detector_mask[20, 20])
        self.assertTrue(detector_mask[60, 60])

    def test_vectorized_detector_opening_grid_matches_scalar_score(
        self,
    ) -> None:
        """Match scalar _detector_opening_score across a (dx, dy, yaw) grid."""
        cad = {
            "holes": [
                {
                    "center_cad_m": [0.0, 0.0, 0.03],
                    "opening_long_m": 0.013,
                    "opening_short_m": 0.006,
                }
            ]
        }
        samples = bundle_perception._detector_opening_samples(cad)
        intrinsics = np.array(
            [[500.0, 0.0, 60.0], [0.0, 500.0, 50.0], [0.0, 0.0, 1.0]],
            dtype=float,
        )
        fixture = np.eye(4)
        camera_base = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 0.45],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        rng = np.random.default_rng(7)
        gradient = rng.random((100, 120), dtype=float)
        arm_mask = np.zeros((100, 120), dtype=bool)
        dx_values = np.array([-0.002, 0.0, 0.002])
        dy_values = np.array([-0.002, 0.0, 0.002])
        yaw_values = np.array([-2.0, 0.0, 2.0])

        scalar_best = -1e9
        scalar_delta = (0.0, 0.0, 0.0)
        for dx_m in dx_values:
            for dy_m in dy_values:
                for yaw_deg in yaw_values:
                    delta = bundle_perception._se3_xy_yaw_z(
                        float(dx_m),
                        float(dy_m),
                        0.0,
                        float(np.deg2rad(yaw_deg)),
                    )
                    score, _ = bundle_perception._detector_opening_score(
                        fixture @ delta,
                        samples,
                        gradient,
                        camera_base,
                        intrinsics,
                        arm_mask,
                    )
                    if score > scalar_best:
                        scalar_best = score
                        scalar_delta = (
                            float(dx_m),
                            float(dy_m),
                            float(yaw_deg),
                        )

        vec_best, vec_delta = bundle_perception._best_detector_opening_delta(
            fixture=fixture,
            samples=samples,
            gradient=gradient,
            camera_base=camera_base,
            intrinsics=intrinsics,
            arm_mask=arm_mask,
            dx_values=dx_values,
            dy_values=dy_values,
            yaw_deg_values=yaw_values,
            best_score=-1e9,
            best_delta=(0.0, 0.0, 0.0),
        )
        self.assertAlmostEqual(vec_best, scalar_best, places=12)
        self.assertEqual(vec_delta, scalar_delta)

    def test_localize_detector_skips_opening_refinement_when_occupied(
        self,
    ) -> None:
        """Do not let a protruding USB hijack empty-aperture edge fitting."""
        cad = {
            "lid_size_m": [0.062, 0.050, 0.030],
            "lid_bounds_cad_m": [
                [-0.031, -0.025, 0.0],
                [0.031, 0.025, 0.030],
            ],
            "diffuser_center_cad_m": [0.012, 0.007, 0.030],
            "diffuser_size_m": [0.024, 0.024],
            "holes": [
                {
                    "id": "DETECTOR_S01",
                    "center_cad_m": [-0.015, -0.008, 0.033],
                    "T_cad_hole_m": np.eye(4).tolist(),
                    "opening_long_m": 0.0133,
                    "opening_short_m": 0.0058,
                    "pocket_depth_m": 0.012,
                    "mouth_z_m": 0.033,
                }
            ],
        }
        image = np.zeros((80, 80, 3), dtype=np.uint8)
        depth_m = np.full((80, 80), 0.50, dtype=float)
        intrinsics = np.array(
            [[500.0, 0.0, 40.0], [0.0, 500.0, 40.0], [0.0, 0.0, 1.0]],
            dtype=float,
        )
        world_camera = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 0.50],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        seed = np.eye(4)
        bounds = np.array([[-0.1, -0.1, -0.01], [0.1, 0.1, 0.01]])

        with (
            mock.patch.object(
                bundle_perception, "_detector_score", return_value=2.0
            ),
            mock.patch.object(
                bundle_perception,
                "_slot_occupancy",
                return_value={
                    "occupied": True,
                    "occluded": False,
                    "occupancy_score": 0.95,
                    "protrusion_ratio": 0.95,
                },
            ),
            mock.patch.object(
                bundle_perception, "_refine_detector_opening"
            ) as refine_mock,
        ):
            result = bundle_perception.localize_detector(
                image=image,
                depth_m=depth_m,
                intrinsics=intrinsics,
                world_camera=world_camera,
                table_z=0.0,
                cad=cad,
                center_bounds=bounds,
                seed_pose=seed,
            )
        refine_mock.assert_not_called()
        self.assertFalse(result["opening_refinement_applied"])
        self.assertEqual(
            result["opening_refinement_skipped_reason"],
            "detector_slot_occupied",
        )
        self.assertTrue(result["hole"]["occupied"])

        with (
            mock.patch.object(
                bundle_perception, "_detector_score", return_value=2.0
            ),
            mock.patch.object(
                bundle_perception,
                "_slot_occupancy",
                return_value={
                    "occupied": False,
                    "occluded": False,
                    "occupancy_score": 0.0,
                    "protrusion_ratio": 0.0,
                },
            ),
            mock.patch.object(
                bundle_perception,
                "_refine_detector_opening",
                return_value=(seed, {"opening_refinement_applied": True}),
            ) as refine_empty_mock,
        ):
            empty_result = bundle_perception.localize_detector(
                image=image,
                depth_m=depth_m,
                intrinsics=intrinsics,
                world_camera=world_camera,
                table_z=0.0,
                cad=cad,
                center_bounds=bounds,
                seed_pose=seed,
            )
        refine_empty_mock.assert_called_once()
        self.assertTrue(empty_result["opening_refinement_applied"])


class BundleSlideTest(unittest.TestCase):
    """Validate the bounded bundle force-search settings."""

    def vertical_controller(self, **options: Any) -> bundle_slide.Controller:
        """Create a world-vertical insertion search without hardware."""
        start = np.eye(4)
        start[2, 3] = 0.006
        goal = np.eye(4)
        goal[2, 3] = -0.01
        return bundle_slide.Controller(
            start,
            goal,
            np.array([0.0, 0.0, 1.0]),
            0.01,
            bundle_slide.Settings.load(options),
            0.0,
        )

    def test_search_ignores_force_and_moment_stop_thresholds(self) -> None:
        """Use force for control without triggering any protection stop."""
        controller = self.vertical_controller()
        for now in (0.01, 0.02, 0.03):
            controller.observe(
                controller.start,
                np.array([20, -20, 0, 100, 100, 100]),
                now,
            )

    def test_vertical_force_still_drives_contact_detection(self) -> None:
        """Keep measured vertical force available for insertion control."""
        controller = self.vertical_controller()
        report = controller.observe(
            controller.start, np.array([0, 0, -2.0, 0, 0, 0]), 0.01
        )
        self.assertEqual(report["normal_N"], -2.0)

    def test_approach_resistance_past_mouth_uncertainty_enters_insert(
        self,
    ) -> None:
        """Transition to insert when contact occurs after passing mouth band."""
        controller = self.vertical_controller()
        past_mouth = controller.start.copy()
        past_mouth[2, 3] = -0.0085
        report = controller.observe(
            past_mouth, np.array([0.0, 0.0, 2.5, 0.0, 0.0, 0.0]), 0.01
        )
        self.assertEqual(report["phase"], "insert")
        self.assertEqual(controller.surface, 0.0)
        self.assertEqual(
            controller.events[-1]["entry_basis"],
            "CAD mouth, resistance past mouth uncertainty",
        )

    def test_approach_high_contact_above_mouth_uncertainty_still_fails(
        self,
    ) -> None:
        """Keep rejecting unexpected contact well above the hole mouth."""
        controller = self.vertical_controller()
        too_high = controller.start.copy()
        too_high[2, 3] = 0.009
        with self.assertRaisesRegex(
            RuntimeError, "Surface is outside expected mouth uncertainty"
        ):
            controller.observe(
                too_high, np.array([0.0, 0.0, 2.5, 0.0, 0.0, 0.0]), 0.01
            )

    def test_measured_nominal_depth_finishes_an_active_search(self) -> None:
        """Finish when feedback proves the TCP reached the nominal hole depth."""
        controller = self.vertical_controller()
        contact = np.eye(4)
        wrench = np.array([0.0, 0.0, 3.0, 0.0, 0.0, 0.0])
        controller.observe(contact, wrench, 0.01)
        self.assertEqual(controller.phase, "search")

        reached = contact.copy()
        reached[2, 3] = -controller.depth + controller.c.arrival_m
        report = controller.observe(reached, wrench, 0.02)
        self.assertEqual(report["phase"], "insert")
        self.assertTrue(controller.done)
        self.assertEqual(
            controller.events[-1]["entry_basis"],
            "measured nominal target depth",
        )
        self.assertEqual(controller.events[-1]["previous_phase"], "search")
        self.assertEqual(
            controller.events[-1]["nominal_target_depth_m"],
            controller.depth,
        )

    def test_search_continues_before_measured_nominal_depth(self) -> None:
        """Keep searching while feedback is outside the target tolerance."""
        controller = self.vertical_controller()
        contact = np.eye(4)
        wrench = np.array([0.0, 0.0, 3.0, 0.0, 0.0, 0.0])
        controller.observe(contact, wrench, 0.01)
        self.assertEqual(controller.phase, "search")

        not_reached = contact.copy()
        not_reached[2, 3] = (
            -controller.depth
            + controller.c.arrival_m
            + 0.0001
        )
        controller.observe(not_reached, wrench, 0.02)
        self.assertFalse(controller.done)
        self.assertFalse(
            any(
                event.get("entry_basis") == "measured nominal target depth"
                for event in controller.events
            )
        )

    def test_settings_accept_the_bundle_reference(self) -> None:
        """Load every force, speed and timeout field from the reference."""
        settings = bundle_slide.Settings.load({})
        self.assertEqual(settings.insertion_force_N, 8.0)
        self.assertEqual(settings.insert_xy_control_mode, 1)
        self.assertGreater(settings.timeout_s, 0)

    def test_settings_reject_nonpositive_and_unknown_control_mode(self) -> None:
        """Reject settings that could produce unbounded or invalid motion."""
        with self.assertRaisesRegex(ValueError, "must be positive"):
            bundle_slide.Settings.load({"radius_m": 0})
        with self.assertRaisesRegex(ValueError, "control_mode"):
            bundle_slide.Settings.load({"insert_xy_control_mode": 5})
        with self.assertRaisesRegex(ValueError, "search_mode"):
            bundle_slide.Settings.load({"search_mode": "random"})

    def test_adaptive_surface_tracking_prevents_false_shallow_dip(self) -> None:
        """Track slow surface creep instead of pausing on false shallow dips."""
        start = np.eye(4)
        start[2, 3] = 0.006
        goal = np.eye(4)
        goal[2, 3] = -0.01
        settings = bundle_slide.Settings.load(
            {
                "search_mode": "heuristic",
                "adaptive_surface_tracking": True,
                "surface_track_tau_s": 0.2,
                "surface_track_max_rate_m_s": 0.0012,
            }
        )
        controller = bundle_slide.Controller(
            start, goal, np.array([0.0, 0.0, 1.0]), 0.01, settings, 0.0
        )
        # Contact at Z=0.0 m.
        pose_now = start.copy()
        pose_now[2, 3] = 0.0
        controller.observe(
            pose_now, np.array([0.0, 0.0, 3.0, 0.0, 0.0, 0.0]), 0.02
        )
        self.assertEqual(controller.phase, "search")
        # Creep downward slowly at 0.0008 m/s (0.8 mm total over 1.0 s).
        for step in range(1, 51):
            now = 0.02 + step * 0.02
            cmd = controller.command(pose_now, 0.02)
            pose_now = cmd.copy()
            pose_now[2, 3] = -0.0008 * (step * 0.02)
            controller.observe(
                pose_now, np.array([0.0, 0.0, 3.0, 0.0, 0.0, 0.0]), now
            )
        self.assertEqual(controller.phase, "search")
        self.assertFalse(
            any(e.get("rejected_shallow_dip") for e in controller.events)
        )

    def test_heuristic_search_probes_partial_dip_into_hole(self) -> None:
        """Hill-climb a partial chamfer dip via probe into full entry/insert."""
        controller = self.vertical_controller(
            search_mode="heuristic",
            entry_stall_timeout_s=0.12,
        )
        pose_now = np.eye(4)
        flat = np.array([0.0, 0.0, 3.0, 0.0, 0.0, 0.0])
        controller.observe(pose_now, flat, 0.01)
        controller.observe(pose_now, flat, 0.02)
        self.assertEqual(controller.phase, "search")
        pose_now[2, 3] = -0.00045
        cue_wrench = np.array([0.0, 0.0, 3.0, 0.0, -0.006, 0.0])
        controller.observe(pose_now, cue_wrench, 0.04)
        self.assertEqual(controller.phase, "entry")
        now = 0.04
        for _ in range(8):
            now += 0.02
            controller.observe(pose_now, cue_wrench, now)
        self.assertEqual(controller.phase, "probe")
        first_delta = controller._probe_target - controller._probe_origin
        self.assertLess(float(first_delta @ controller.e1), 0.0)
        pose_now[:3, 3] = controller.mouth + controller._probe_target
        pose_now[2, 3] = -0.0012
        now += 0.02
        controller.observe(pose_now, cue_wrench, now)
        self.assertEqual(controller.phase, "entry")
        now += controller.c.entry_hold_s + 0.02
        controller.observe(pose_now, cue_wrench, now)
        self.assertEqual(controller.phase, "insert")

    def test_same_dip_requires_independent_edge_evidence(self) -> None:
        """Separate a shallow bump, friction, and persistent unloading."""
        for shear, normal, moment, expected in (
            (0.0, 3.0, 0.0, "search"),
            (1.0, 3.0, 0.006, "search"),
            (0.0, 2.5, 0.0, "probe"),
        ):
            with self.subTest(shear=shear, normal=normal):
                controller = self.vertical_controller(
                    search_mode="heuristic", entry_stall_timeout_s=0.12
                )
                actual = np.eye(4)
                flat = np.array([0, 0, 3, 0, 0, 0])
                controller.observe(actual, flat, 0.01)
                controller.observe(actual, flat, 0.02)
                actual[2, 3] = -0.00045
                for step in range(2, 10):
                    controller.observe(
                        actual,
                        np.array([shear, 0, normal, 0, moment, 0]),
                        step * 0.02,
                    )
                self.assertEqual(controller.phase, expected)

    @staticmethod
    def _contact_wrench(
        step: int,
        *,
        support_x: float = 0.0,
        normal: float = 3.0,
    ) -> np.ndarray:
        """Simulate sliding friction at a point 20 cm below the sensor."""
        force = np.array([1.1 * np.cos(step), 1.1 * np.sin(step), normal])
        moment = np.cross([support_x, 0.0, -0.20], force)
        return np.concatenate((force, moment))

    def test_friction_compensation_isolates_support_shift(self) -> None:
        """Separate a moving friction moment from a persistent rim contact."""
        for sign in (1.0, -1.0):
            with self.subTest(sign=sign):
                controller = self.vertical_controller(
                    search_mode="heuristic", reaction_sign=sign
                )
                actual = np.eye(4)
                for step in range(20):
                    actual = controller.command(actual, 0.03)
                    actual[2, 3] = 0.0
                    wrench = sign * self._contact_wrench(step)
                    controller.observe(actual, wrench, step * 0.03)
                    self.assertEqual(controller.phase, "search")
                for step in range(20, 26):
                    wrench = sign * self._contact_wrench(step, support_x=-0.002)
                    controller.observe(actual, wrench, step * 0.03)
                    if controller.phase == "probe":
                        break
                self.assertEqual(controller.phase, "probe")
                event = controller.events[-1]
                self.assertAlmostEqual(
                    event["contact_evidence"]["effective_lever_m"], 0.20
                )
                np.testing.assert_allclose(
                    controller._probe_target - controller._probe_origin,
                    [controller.c.probe_step_m, 0, 0],
                    atol=1e-10,
                )
                samples = controller.events[0]["wrench_samples"]
                self.assertEqual(
                    samples[-1]["delta_wrench_world"], wrench.tolist()
                )
                json.dumps(controller.events, allow_nan=False)

    def test_unreliable_contact_cannot_guide_probes(self) -> None:
        """Reject excess load, lost contact, and unseen shear magnitudes."""
        for pressure, shear in ((10.0, 1.1), (0.0, 1.1), (3.0, 2.0)):
            with self.subTest(pressure=pressure, shear=shear):
                controller = self.vertical_controller(search_mode="heuristic")
                actual = np.eye(4)
                for step in range(12):
                    controller.observe(
                        actual, self._contact_wrench(step), step * 0.03
                    )
                for step in range(12, 18):
                    force = np.array([shear, 0, pressure])
                    moment = np.cross([-0.002, 0, -0.20], force)
                    controller.observe(
                        actual, np.r_[force, moment], step * 0.03
                    )
                self.assertEqual(controller.phase, "search")
                self.assertFalse(controller.done)

    def test_probe_holds_on_early_dip_or_excess_pressure(self) -> None:
        """Hold XY immediately without counting a small dip as full entry."""
        for normal in (2.0, 10.0):
            with self.subTest(normal=normal):
                controller = self.vertical_controller(search_mode="heuristic")
                actual = np.eye(4)
                for step in range(12):
                    controller.observe(
                        actual, self._contact_wrench(step), step * 0.03
                    )
                for step in range(12, 18):
                    wrench = self._contact_wrench(step, support_x=0.002)
                    controller.observe(actual, wrench, step * 0.03)
                    if controller.phase == "probe":
                        break
                self.assertEqual(controller.phase, "probe")
                controller.command(actual, 0.03)
                actual[0, 3] = -0.0003
                actual[2, 3] = -0.00015
                controller.observe(
                    actual, self._contact_wrench(18, normal=normal), 0.54
                )
                self.assertEqual(controller.phase, "entry")
                np.testing.assert_allclose(
                    controller.command(actual, 0.03), actual
                )
                actual[2, 3] = -0.0009
                controller.observe(actual, self._contact_wrench(19), 0.73)
                self.assertEqual(controller.phase, "entry")
                self.assertFalse(controller.done)

    def test_loaded_dip_and_rebound_stall_without_insertion(self) -> None:
        """A millimetre of elastic deflection must not authorize insertion."""
        controller = self.vertical_controller(
            search_mode="heuristic", entry_hold_s=0.1, entry_timeout_s=0.7
        )
        controller.confirm_entry = True
        actual = np.eye(4)
        controller.observe(actual, self._contact_wrench(0), 0.0)
        actual[2, 3] = -0.00120
        controller.observe(actual, self._contact_wrench(1, normal=15.0), 0.07)
        controller.observe(actual, self._contact_wrench(2, normal=7.16), 0.19)
        self.assertEqual(controller.phase, "settle")
        actual[2, 3] = -0.00001
        controller.observe(actual, self._contact_wrench(3, normal=0.2), 0.3)
        with self.assertRaises(bundle_slide.InsertionStall) as stalled:
            controller.observe(
                actual, self._contact_wrench(4, normal=10.09), 0.91
            )
        evidence = stalled.exception.evidence
        self.assertEqual(evidence["phase"], "settle")
        self.assertFalse(controller.done)
        json.dumps(evidence, allow_nan=False)

    def test_unloaded_rebound_resumes_once_without_scraping(self) -> None:
        """Replay the detector lip rebound and require two unloaded readings."""
        controller = self.vertical_controller(
            search_mode="heuristic", entry_hold_s=0.1, entry_timeout_s=0.7
        )
        controller.confirm_entry = True
        actual = np.eye(4)

        def observe(now: float, depth_mm: float, normal: float) -> None:
            actual[2, 3] = -depth_mm / 1000
            wrench = np.array([0.3, 0, normal, 0, 0, 0])
            controller.observe(actual, wrench, now)

        observe(0, -1.314, 3.0)
        controller.search_surface = -0.000599
        controller.theta = 12.0
        for attempt in range(2):
            t = float(attempt)
            observe(t + 0.01, -0.263, 8.92)
            observe(t + 0.15, 0.593, 9.96)
            observe(t + 0.34, 0.349, 4.53)
            self.assertEqual(controller.phase, "settle")
            observe(t + 0.47, 0.100, 0.25)
            observe(t + 0.80, -0.721, 0.12)
            self.assertEqual(controller.phase, "settle")
            observe(t + 0.88, -0.627, 0.90)
            self.assertFalse(controller.done)
            if attempt == 0:
                self.assertEqual(controller.phase, "search")
                self.assertEqual(controller.theta, 12.0)
                np.testing.assert_allclose(
                    controller.command(actual, 0.02), actual
                )
            else:
                self.assertEqual(controller.phase, "settle")
                with self.assertRaises(bundle_slide.InsertionStall):
                    observe(t + 1.10, -0.238, 12.73)

    def test_support_shift_without_dip_probes_once_then_resumes(self) -> None:
        """Reject transient moments and bound an unsuccessful flat probe."""
        controller = self.vertical_controller(
            search_mode="heuristic", max_probe_steps=2
        )
        actual = np.eye(4)
        flat = np.array([0, 0, 3, 0, 0, 0])
        shifted = np.array([0, 0, 3, 0.006, 0, 0])
        controller.observe(actual, flat, 0.01)
        controller.observe(actual, flat, 0.02)
        actual[0, 3] = 0.0006
        controller.observe(actual, shifted, 0.04)
        controller.observe(actual, flat, 0.06)
        self.assertEqual(controller.phase, "search")
        for step in range(4, 9):
            controller.observe(actual, shifted, step * 0.02)
        self.assertEqual(controller.phase, "probe")
        self.assertLess(controller._probe_target[1], 0.0)
        for step in range(9, 50):
            actual = controller.command(actual, 0.02)
            controller.observe(actual, shifted, step * 0.02)
            if controller.phase == "search":
                break
        self.assertEqual(controller.phase, "search")
        self.assertTrue(controller.events[-1]["probe_exhausted"])
        self.assertEqual(controller.events[-1]["probe_steps_used"], 1)
        self.assertFalse(controller.done)

    def test_off_center_support_guides_search_without_early_entry(self) -> None:
        """Find a rectangular opening under ideal uniform support pressure."""
        controller = self.vertical_controller(
            search_mode="heuristic",
            pitch_m=0.0006,
            slide_speed_m_s=0.014,
            acceleration_m_s2=0.2,
        )
        actual = np.eye(4)
        hole = np.array([0.003, 0.0])
        tip_half = np.array([0.006, 0.00225])
        hole_half = np.array([0.00665, 0.0029])
        for step in range(1, 201):
            error = hole - actual[:2, 3]
            lower = np.maximum(-tip_half, error - hole_half)
            upper = np.minimum(tip_half, error + hole_half)
            if np.all(np.abs(error) + tip_half <= hole_half):
                actual[2, 3] -= 0.00018
                wrench = np.array([0, 0, 2, 0, 0, 0])
            else:
                area = np.prod(np.maximum(0, upper - lower))
                supported = np.prod(2 * tip_half) - area
                center = -0.5 * (lower + upper) * area / supported
                wrench = np.array([0, 0, 3, 3 * center[1], -3 * center[0], 0])
            controller.observe(actual, wrench, step * 0.02)
            if controller.phase == "insert":
                break
            actual = controller.command(actual, 0.02)
            self.assertLessEqual(np.linalg.norm(actual[:2, 3]), 0.006 + 1e-9)
        self.assertEqual(controller.phase, "insert")
        self.assertGreaterEqual(-actual[2, 3], controller.c.entry_drop_m)
        probes = [ev for ev in controller.events if ev["phase"] == "probe"]
        self.assertTrue(probes)
        samples = [sample for ev in probes for sample in ev["samples"]]
        self.assertGreater(len({sample["step"] for sample in samples}), 1)
        self.assertLessEqual(max(sample["step"] for sample in samples), 6)
        json.dumps(controller.events, allow_nan=False)

    def _insertion_motion(self, role: str) -> live_motion.MotionController:
        """Build a two-arm fixture with controller feedback in degrees."""
        motion = object.__new__(live_motion.MotionController)
        motion.settings = {
            "position_tolerance_m": 0.005,
            "rotation_tolerance_rad": 0.1,
        }
        motion.config = {
            "arms": {role: {"T_world_real_base": np.eye(4).tolist()}},
            "online_backend": {
                "arms": {role: {"grasp_feedback_range": [14, 16]}},
                "path_planning": {
                    "maximum_joint_step_rad": 0.01,
                    "maximum_joint_tracking_error_rad": 0.035,
                },
            },
        }
        arm = mock.Mock()
        arm.state.return_value.gripper = 15
        arm.start_force_position_move.return_value = 0
        arm.force_position_move.return_value = 0
        motion.arms = {name: mock.Mock() for name in live_motion.ROLES}
        motion.arms[role] = arm
        motion._inside = mock.Mock()
        motion._begin_bundle_force = mock.Mock()
        motion._load_lock = threading.Lock()
        motion._load_reference = {role: np.zeros(6)}
        motion._bias = {role: np.zeros(6)}
        wrench = np.array([0.3, 0.4, 3.0, 0.0, 0.01, 0.0])
        motion._force = mock.Mock(return_value=wrench)
        motion._world_wrench = mock.Mock(
            side_effect=[np.zeros(6)] + [wrench] * 5
        )
        motion.check = mock.Mock()
        motion.stop = mock.Mock()
        motion.wait = mock.Mock()
        return motion

    def test_detector_insertion_checks_cumulative_inactive_drift(self) -> None:
        """Allow small jitter but stop force control on real joint drift."""
        motion = self._insertion_motion("source_arm")
        start = np.eye(4)
        start[2, 3] = 0.006
        motion.world_tcp = mock.Mock(return_value=start)
        reference = np.array([11, 4, 2, 89, 1, 85, 106], dtype=float)
        readings = []
        for drift_deg in (0.0, 0.05, 0.35, 0.60):
            joints = reference.copy()
            joints[5] -= drift_deg
            readings.append(mock.Mock(joints=joints, tcp_pose=(0.0,) * 6))
        motion.arms["destination_arm"].state.side_effect = readings
        goal = np.eye(4)
        goal[2, 3] = -0.01
        with mock.patch.object(live_motion.time, "monotonic") as clock:
            clock.return_value = 0.0

            def next_frame(_duration: float) -> None:
                clock.return_value += 0.21

            motion.wait.side_effect = next_frame
            with self.assertRaisesRegex(
                RuntimeError,
                r"force insertion .*destination_arm J6, .*"
                r"drift=0\.010472 rad > 0\.010000 rad",
            ):
                motion.bundle_insert(
                    "source_arm",
                    goal,
                    np.array([0, 0, 1]),
                    0.01,
                    bundle_slide.Settings(),
                    0.006,
                )
        arm = motion.arms["source_arm"]
        self.assertEqual(arm.force_position_move.call_count, 2)
        arm.stop_force_position_move.assert_called_once()
        motion.stop.assert_called_once()
        arm.clear_trajectory.assert_called_once()

    def test_lip_stall_never_commands_insertion_force(self) -> None:
        """Both fixtures must confirm entry before loading the connector."""
        for role in live_motion.ROLES:
            with self.subTest(role=role):
                self._check_lip_stall(role)

    def _check_lip_stall(self, role: str) -> None:
        motion = self._insertion_motion(role)
        arm = motion.arms[role]
        motion._fast_arm_pose = mock.Mock(return_value=(None, np.zeros(7)))
        wrench = motion._force.return_value
        poses = []
        for z in (0.006, 0.006, 0, -0.001, -0.001, -0.001, -0.001):
            point = np.eye(4)
            point[2, 3] = z
            poses.append(point)
        poses[-2][0, 3] = 0.0004
        motion.world_tcp = mock.Mock(side_effect=poses)
        goal = np.eye(4)
        goal[2, 3] = -0.01
        settings = bundle_slide.Settings(entry_hold_s=0.1, entry_timeout_s=0.7)
        with mock.patch.object(live_motion.time, "monotonic") as clock:
            clock.return_value = 0.0
            ticks = iter([0.05, 0.1, 0.22, 0.4, 1.0])

            def next_frame(_duration: float) -> None:
                clock.return_value = next(ticks)

            motion.wait.side_effect = next_frame
            with self.assertRaises(bundle_slide.InsertionStall) as caught:
                motion.bundle_insert(
                    role, goal, np.array([0, 0, 1]), 0.01, settings, 0.006
                )
        evidence = caught.exception.evidence
        self.assertEqual(evidence["phase"], "settle")
        self.assertAlmostEqual(evidence["remaining_m"], 0.009)
        self.assertAlmostEqual(evidence["lateral_N"], 0.5)
        self.assertEqual(evidence["delta_wrench_world"], wrench.tolist())
        json.dumps(evidence, allow_nan=False)
        calls = arm.force_position_move.call_args_list
        self.assertEqual(
            [c.kwargs["xy_control_mode"] for c in calls], [3, 3, 3, 1, 1]
        )
        for call in calls:
            self.assertEqual(abs(call.kwargs["tool_z_force_n"]), 3.0)
            self.assertAlmostEqual(call.args[0][2], 0.006)
        self.assertAlmostEqual(calls[-1].args[0][0], 0.0004)
        arm.stop_force_position_move.assert_called_once()
        motion.stop.assert_called_once()

    def test_loaded_dip_does_not_confirm_detector_entry(self) -> None:
        """Elastic deflection under load is insufficient for insertion."""
        controller = self.vertical_controller(entry_hold_s=0.1)
        controller.confirm_entry = True
        point = np.eye(4)
        wrench = np.array([0, 0, 9.83, 0, 0, 0])
        for now, depth in (
            (0.0, 0.0),
            (0.1, 0.00093),
            (0.22, 0.00093),
            (0.25, 0.0013),
            (0.30, 0.0014),
        ):
            point[2, 3] = -depth
            controller.observe(point, wrench, now)
        self.assertEqual(controller.phase, "settle")
        wrench[2] = 3.0
        controller.observe(point, wrench, 0.35)
        self.assertEqual(controller.phase, "settle")
        controller.observe(point, wrench, 0.40)
        self.assertEqual(controller.phase, "insert")

    def test_slow_output_descent_is_not_a_stationary_lip(self) -> None:
        """Replay the 0.187 mm advance and distinguish progress from rebound."""
        for descends in (False, True):
            with self.subTest(descends=descends):
                controller = self.vertical_controller(
                    entry_hold_s=0.1, entry_timeout_s=0.7
                )
                controller.confirm_entry = True
                point = np.eye(4)
                wrench = np.array([-1.659, -1.395, 3.059, 0, 0, 0])
                controller.observe(point, wrench, 0.0)
                point[2, 3] = -0.000912
                controller.observe(point, wrench, 0.1)
                controller.observe(point, wrench, 0.21)
                point[2, 3] -= 0.000187
                controller.observe(point, wrench, 0.8)
                controller.observe(point, wrench, 1.0)
                self.assertEqual(controller.phase, "settle")
                self.assertFalse(controller.done)
                if descends:
                    point[2, 3] -= 0.00006
                    controller.observe(point, wrench, 1.05)
                    self.assertEqual(controller.phase, "settle")
                    controller.observe(point, wrench, 1.10)
                    self.assertEqual(controller.phase, "insert")
                else:
                    point[2, 3] += 0.00015
                    controller.observe(point, wrench, 1.15)
                    point[2, 3] -= 0.00015
                    with self.assertRaises(bundle_slide.InsertionStall) as err:
                        controller.observe(point, wrench, 1.51)
                    evidence = err.exception.evidence
                    self.assertAlmostEqual(evidence["stalled_s"], 0.71)
                    samples = evidence["events"][-1]["samples"]
                    self.assertAlmostEqual(samples[-1]["advance_m"], 0.000187)

    def test_output_needs_sustained_progress_after_floating(self) -> None:
        """Ignore a single depth spike and preserve normal jam detection."""
        controller = self.vertical_controller(entry_hold_s=0.1)
        controller.confirm_entry = True
        wrench = np.array([0, 0, 3, 0, 0, 0])
        point = np.eye(4)
        controller.observe(point, wrench, 0.0)
        for now, depth in (
            (0.1, 0.001),
            (0.22, 0.001),
            (0.24, 0.0013),
            (0.26, 0.001),
            (0.28, 0.0013),
        ):
            point[2, 3] = -depth
            controller.observe(point, wrench, now)
        self.assertEqual(controller.phase, "settle")
        point[2, 3] = -0.0015
        controller.observe(point, wrench, 0.30)
        self.assertEqual(controller.phase, "insert")
        with self.assertRaises(bundle_slide.InsertionStall) as caught:
            controller.observe(point, wrench, 6.31)
        self.assertEqual(caught.exception.evidence["phase"], "insert")
        self.assertAlmostEqual(
            caught.exception.evidence["inserted_depth_m"], 0.0015
        )

    def test_vertical_force_limit_retracts_five_centimetres(self) -> None:
        """Retract along world Z instead of stopping on excessive force."""
        motion = object.__new__(live_motion.MotionController)
        motion.settings = {
            "position_tolerance_m": 0.005,
            "rotation_tolerance_rad": 0.1,
        }
        motion.config = {
            "arms": {
                "source_arm": {"T_world_real_base": np.eye(4).tolist()},
                "destination_arm": {},
            },
            "online_backend": {
                "arms": {
                    "source_arm": {"grasp_feedback_range": [17, 19]}
                },
                "path_planning": {
                    "maximum_joint_step_rad": 0.01,
                    "maximum_joint_tracking_error_rad": 0.035,
                },
            },
        }
        start = np.eye(4)
        start[2, 3] = 0.006
        inactive_state = mock.Mock(joints=np.zeros(7))
        motion.arms = {
            "source_arm": mock.Mock(),
            "destination_arm": mock.Mock(),
        }
        motion.arms["destination_arm"].state.return_value = inactive_state
        motion._inside = mock.Mock()
        motion._begin_bundle_force = mock.Mock()
        motion._load_lock = threading.Lock()
        motion._load_reference = {
            role: np.zeros(6) for role in live_motion.ROLES
        }
        motion._bias = {role: np.zeros(6) for role in live_motion.ROLES}
        motion._force = mock.Mock(
            return_value=np.array([0.0, 0.0, 30.0, 0.0, 0.0, 0.0])
        )
        motion._world_wrench = mock.Mock(side_effect=lambda role, value: value)
        motion.world_tcp = mock.Mock(return_value=start)
        motion.check = mock.Mock()
        motion.wait = mock.Mock()
        motion.move = mock.Mock()
        motion.stop = mock.Mock()
        goal = np.eye(4)
        goal[2, 3] = -0.01

        result = motion.bundle_insert(
            "source_arm",
            goal,
            np.array([0.0, 0.0, 1.0]),
            0.01,
            bundle_slide.Settings(),
            0.006,
        )

        self.assertEqual(result["outcome"], "force_retracted")
        self.assertAlmostEqual(
            motion.move.call_args.args[1][2, 3], 0.056
        )
        motion.arms["source_arm"].clear_trajectory.assert_called_once()
        motion.stop.assert_not_called()

    def test_bundle_insert_uses_elapsed_dt_fast_pose_and_normal_speed(
        self,
    ) -> None:
        """Avoid redundant gripper I/O and advance spiral using real dt."""

        class FastArm:
            def __init__(self, z_values: list[float]) -> None:
                self._z_values = list(z_values)
                self.pose_calls = 0
                self.state_calls = 0
                self.force_calls: list[dict[str, object]] = []
                self.stopped = 0

            def arm_pose(
                self,
            ) -> tuple[tuple[float, ...], tuple[float, ...]]:
                self.pose_calls += 1
                z = self._z_values[
                    min(self.pose_calls - 1, len(self._z_values) - 1)
                ]
                jitter_deg = 0.05 if self.pose_calls > 1 else 0.0
                return (0.0, 0.0, z, 0.0, 0.0, 0.0), (jitter_deg,) * 7

            def state(
                self, *, allow_current_protection: bool = False
            ) -> object:
                del allow_current_protection
                self.state_calls += 1
                return mock.Mock(
                    tcp_pose=(0.0, 0.0, 0.006, 0.0, 0.0, 0.0),
                    joints=(0.0,) * 7,
                    gripper=18,
                    gripper_source="rm_plus_state_info.pos[0]",
                    gripper_motion_state=0,
                )

            def start_force_position_move(self) -> int:
                return 0

            def force_position_move(
                self, pose: tuple[float, ...], **kwargs: object
            ) -> int:
                self.force_calls.append({"pose": pose, **kwargs})
                return 0

            def stop_force_position_move(self) -> int:
                return 0

            def stop(self) -> int:
                self.stopped += 1
                return 0

            def clear_trajectory(self) -> None:
                return None

        source = FastArm([0.006, 0.006, 0.006, 0.006, -0.010, -0.010])
        destination = FastArm([0.006])
        motion = object.__new__(live_motion.MotionController)
        motion.settings = {
            "position_tolerance_m": 0.005,
            "rotation_tolerance_rad": 0.1,
        }
        motion.config = {
            "arms": {
                "source_arm": {"T_world_real_base": np.eye(4).tolist()},
                "destination_arm": {"T_world_real_base": np.eye(4).tolist()},
            },
            "online_backend": {
                "arms": {
                    "source_arm": {"grasp_feedback_range": [17, 19]},
                },
                "path_planning": {
                    "maximum_joint_step_rad": 0.01,
                    "maximum_joint_tracking_error_rad": 0.035,
                },
            },
        }
        motion.arms = {
            "source_arm": source,
            "destination_arm": destination,
        }
        motion._inside = mock.Mock()
        motion._begin_bundle_force = mock.Mock()
        motion._load_lock = threading.Lock()
        motion._load_reference = {
            role: np.zeros(6) for role in live_motion.ROLES
        }
        motion._bias = {role: np.zeros(6) for role in live_motion.ROLES}
        motion._force = mock.Mock(
            return_value=np.array([0.0, 0.0, 3.0, 0.0, 0.0, 0.0])
        )
        motion._world_wrench = mock.Mock(side_effect=lambda role, value: value)
        motion.check = mock.Mock()
        motion.wait = mock.Mock()
        motion.stop = mock.Mock()

        ticks = iter(
            [
                0.00,  # began
                0.00,  # while check 1
                0.00,  # loop_start 1
                0.00,  # now 1
                0.01,  # remaining 1
                0.06,  # while check 2
                0.06,  # loop_start 2
                0.06,  # now 2 (dt=0.06)
                0.07,  # remaining 2
                0.12,  # while check 3
                0.12,  # loop_start 3
                0.12,  # now 3 (done)
                0.13,  # elapsed_s
            ]
        )
        observed_dts: list[float] = []
        controller = mock.Mock()
        controller.phase = "search"
        controller.done = False
        controller.surface = 0.0
        controller.mouth = np.zeros(3)
        controller.events = []
        controller.inserted_depth.return_value = 0.010
        controller.lateral.return_value = np.zeros(3)
        goal = np.eye(4)
        goal[2, 3] = -0.01

        def observe_step(*_args: object) -> None:
            if len(observed_dts) >= 2:
                controller.phase = "insert"
                controller.done = True

        def command_step(actual: np.ndarray, dt: float) -> np.ndarray:
            observed_dts.append(dt)
            return actual.copy()

        controller.observe.side_effect = observe_step
        controller.command.side_effect = command_step
        settings = bundle_slide.Settings(
            approach_speed_m_s=0.010,
            normal_speed_m_s=0.012,
            insert_speed_m_s=0.010,
        )
        with (
            mock.patch.object(
                live_motion.time,
                "monotonic",
                side_effect=lambda: next(ticks),
            ),
            mock.patch.object(
                live_motion.bundle_slide, "Controller", return_value=controller
            ),
        ):
            result = motion.bundle_insert(
                "source_arm",
                goal,
                np.array([0.0, 0.0, 1.0]),
                0.01,
                settings,
                0.006,
            )

        self.assertEqual(result["outcome"], "reached")
        self.assertEqual(observed_dts, [0.02, 0.06])
        self.assertEqual(source.state_calls, 1)
        self.assertEqual(destination.state_calls, 0)
        self.assertGreaterEqual(source.pose_calls, 4)
        self.assertEqual(
            source.force_calls[0]["z_speed_m_s"], settings.normal_speed_m_s
        )
        self.assertIsNone(motion._bundle_active_role)


class RegisteredMotionTest(unittest.TestCase):
    """Check real model FK, scene geometry and complete route refusal."""

    @classmethod
    def setUpClass(cls) -> None:
        """Compile the immutable collision model once for regression tests."""
        cls.config = configuration()
        cls.planner = registered_motion.RegisteredPlanner(cls.config)

    def states(self, *, parked: bool = False) -> dict[str, realman.ArmState]:
        """Produce test telemetry with exact known-model FK and joint units."""
        planner = self.planner
        states = {}
        for role in live_motion.ROLES:
            # Joint values from the offline development clear posture.
            parks = {
                "source_arm": [
                    3.58633891,
                    15.62270785,
                    -6.11869188,
                    37.83025496,
                    2.25025492,
                    126.60250901,
                    -91.56343786,
                ],
                "destination_arm": [
                    8.69847601,
                    16.00149930,
                    -16.57340992,
                    37.73255312,
                    5.62638429,
                    126.84294291,
                    265.62079284,
                ],
            }
            planner.data.qpos[planner.q[role]] = (
                np.deg2rad(parks[role])
                if parked
                else np.array([0, 0.4, 0, 1.0, 0, 0.3, 0])
            )
        mujoco.mj_kinematics(planner.model, planner.data)
        for role in live_motion.ROLES:
            base = np.asarray(self.config["arms"][role]["T_world_real_base"])
            controller = np.linalg.inv(base) @ planner.tcp(role)
            states[role] = realman.ArmState(
                live_scene.pose_values(controller),
                tuple(np.rad2deg(planner.data.qpos[planner.q[role]])),
                85,
                time.time(),
            )
        return states

    def test_fixed_workcell_camera_is_a_collision_obstacle(self) -> None:
        """Keep the camera and its complete support in checked robot paths."""
        self.assertGreaterEqual(
            len(registered_motion.FIXED_WORKCELL_CAMERA_GEOMS), 5
        )
        for name in registered_motion.FIXED_WORKCELL_CAMERA_GEOMS.values():
            geom = self.planner.model.geom(name)
            self.assertEqual(geom.contype, 1)
            self.assertEqual(geom.conaffinity, 1)

    def test_complete_joint_route_is_checked_against_actual_model(self) -> None:
        """Solve a short reachable route using full robot collision proxies."""
        planner = self.planner
        fixtures = {
            name: np.asarray(spec["T_world_fixture"])
            for name, spec in self.config["online_backend"]["scene"][
                "fixtures"
            ].items()
        }
        planner.update(
            live_scene.Observation(
                "synthetic:planning", time.time(), fixtures, {}, {}, {}
            ),
            active=None,
            held_role=None,
            relative=None,
        )
        states = self.states(parked=True)
        planner.synchronize(states)
        target = planner.tcp("source_arm").copy()
        target[0, 3] += 0.003
        plan = planner.plan("source_arm", target, states, insertion=True)
        self.assertGreater(len(plan.joints_rad), 1)
        self.assertEqual(plan.collision_checks, len(plan.joints_rad))
        self.assertEqual(len(plan.tcp_targets), len(plan.joints_rad))
        np.testing.assert_allclose(
            plan.joints_rad[0], np.deg2rad(states["source_arm"].joints)
        )
        distance, angle = live_scene.errors(plan.tcp_targets[-1], target)
        self.assertLess(distance, 0.0005)
        self.assertLess(angle, 0.005)
        self.assertLessEqual(
            np.max(np.abs(np.diff(plan.joints_rad, axis=0))),
            self.config["online_backend"]["path_planning"][
                "maximum_joint_step_rad"
            ],
        )
        # Introducing a real collision into the same model must reject the
        # whole route, instead of returning its initially valid prefix.
        fixture = planner.model.body("online_fixture_source").id
        mocap = planner.model.body_mocapid[fixture]
        original = planner.data.mocap_pos[mocap].copy()
        planner.data.mocap_pos[mocap] = plan.tcp_targets[0][:3, 3]
        try:
            with self.assertRaisesRegex(ValueError, "collision"):
                planner.plan("source_arm", target, states, insertion=True)
        finally:
            planner.data.mocap_pos[mocap] = original

    def test_transit_rechecks_shortcuts_and_preserves_precision_moves(
        self,
    ) -> None:
        """Check both arms and reject a collision unique to a new joint line."""
        planner = self.planner
        fixtures = {
            name: np.asarray(spec["T_world_fixture"])
            for name, spec in planner.online["scene"]["fixtures"].items()
        }
        planner.update(
            live_scene.Observation(
                "synthetic:transit", time.time(), fixtures, {}, {}, {}
            ),
            active=None,
            held_role=None,
            relative=None,
        )
        states = self.states(parked=True)
        for role in live_motion.ROLES:
            with self.subTest(role=role):
                planner.synchronize(states)
                target = planner.tcp(role)
                target[2, 3] -= 0.064
                dense = planner.plan(
                    role, target, states, insertion=False, smooth_transit=False
                )
                precise = planner.plan(role, target, states, insertion=True)
                self.assertEqual(precise.command_indices, dense.command_indices)
                np.testing.assert_array_equal(
                    precise.joints_rad, dense.joints_rad
                )
                approach = planner.plan(
                    role, target, states, insertion=True, smooth_approach=True
                )
                self.assertEqual(
                    approach.original_command_count, len(dense.command_indices)
                )
                self.assertLess(
                    len(approach.command_indices), len(dense.command_indices)
                )
                np.testing.assert_array_equal(
                    approach.joints_rad[[0, -1]], dense.joints_rad[[0, -1]]
                )
                self.assertGreater(
                    approach.collision_checks, len(dense.joints_rad)
                )
                xy = np.asarray(approach.tcp_targets)[:, :2, 3]
                self.assertLess(
                    np.max(np.linalg.norm(xy - xy[0], axis=1)), 0.0002
                )
                plan = planner.plan(role, target, states, insertion=False)
                self.assertLess(
                    len(plan.command_indices), len(dense.command_indices)
                )
                np.testing.assert_array_equal(
                    plan.joints_rad[[0, -1]], dense.joints_rad[[0, -1]]
                )
                self.assertEqual(
                    plan.command_indices[-1], len(plan.joints_rad) - 1
                )
                start = 0
                for end in plan.command_indices:
                    pos, rot = live_scene.errors(
                        plan.tcp_targets[start], plan.tcp_targets[end]
                    )
                    motion = planner.online["motion"]
                    self.assertLessEqual(pos, motion["maximum_step_m"])
                    self.assertLessEqual(rot, motion["maximum_step_rad"])
                    start = end

                # Only the new interpolation passes through this joint state.
                obstacle = plan.joints_rad[1]
                validate = planner._valid

                def reject_shortcut(
                    arm: str, point: np.ndarray, **options: bool
                ) -> None:
                    if np.array_equal(point, obstacle):
                        raise ValueError("collision")
                    validate(arm, point, **options)

                with mock.patch.object(planner, "_valid", reject_shortcut):
                    fallback = planner.plan(
                        role, target, states, insertion=False
                    )
                    fallback_approach = planner.plan(
                        role,
                        target,
                        states,
                        insertion=True,
                        smooth_approach=True,
                    )
                np.testing.assert_array_equal(
                    fallback_approach.joints_rad, dense.joints_rad
                )
                self.assertEqual(
                    fallback.command_indices, dense.command_indices
                )
                np.testing.assert_array_equal(
                    fallback.joints_rad, dense.joints_rad
                )
                np.testing.assert_allclose(
                    planner.tcp(role), dense.tcp_targets[-1], atol=1e-12
                )

    def test_bent_joint_path_preserves_turn_with_minimum_stops(self) -> None:
        """A corner needs one more command than a straight three-unit leg."""
        travel = np.linspace(0.0, 3.0, 13)
        joints = np.column_stack(
            [np.minimum(travel, 1.5), np.maximum(travel - 1.5, 0)]
        ) * registered_motion.MAX_COMMAND_JOINT_DELTA_RAD
        xyz = np.column_stack([travel, np.zeros((len(travel), 2))])
        stops = registered_motion._command_stops(travel, joints, xyz)
        self.assertEqual(len(stops) - 1, 4)
        self.assertIn(1.5, stops)
        self.assertLessEqual(np.max(np.diff(stops)), 1.0)

    def test_held_usb_may_contact_its_support_during_vertical_lift(
        self,
    ) -> None:
        """Allow seated CAD overlap only for an explicitly checked lift."""
        planner = registered_motion.RegisteredPlanner(self.config)
        fixtures = {
            name: live_scene.rigid(spec["T_world_fixture"])
            for name, spec in self.config["online_backend"]["scene"][
                "fixtures"
            ].items()
        }
        slots = {"source": {}, "output": {}}
        for name in slots:
            for spec in self.config["online_backend"]["scene"]["fixtures"][
                name
            ]["slots"]:
                slots[name][tuple(spec["slot"])] = fixtures[name] @ (
                    live_scene.rigid(spec["T_fixture_usb_target"])
                )
        usb = live_scene.Usb(
            "usb_0",
            (0, 0),
            "source",
            slots["source"][(0, 0)],
            True,
        )
        observation = live_scene.Observation(
            "synthetic:held-support",
            time.time(),
            fixtures,
            slots,
            {"usb_0": usb},
            {},
        )
        states = self.states(parked=True)
        initial = planner.synchronize(states)
        relative = (
            np.linalg.inv(planner.tcp("source_arm"))
            @ usb.world_pose
        )
        planner.update(
            observation,
            active="usb_0",
            held_role="source_arm",
            relative=relative,
        )

        with self.assertRaisesRegex(ValueError, "collision"):
            planner._valid("source_arm", initial["source_arm"])
        planner._valid(
            "source_arm",
            initial["source_arm"],
            allow_held_support_contact=True,
        )

    def test_independent_controller_fk_mismatch_is_rejected(self) -> None:
        """Refuse planning with mismatched joint conventions or tool frames."""
        states = self.states()
        self.planner.synchronize(states)
        state = states["source_arm"]
        pose = list(state.tcp_pose)
        pose[0] += 0.02
        states["source_arm"] = dataclasses.replace(state, tcp_pose=tuple(pose))
        with self.assertRaisesRegex(ValueError, "FK disagrees"):
            self.planner.synchronize(states)

    def test_rm_plus_open_state_uses_the_calibrated_open_model(self) -> None:
        """Map vendor open-state readings onto the measured open endpoint."""
        states = self.states(parked=True)
        for role, reading in (
            ("source_arm", 256),
            ("destination_arm", 0),
        ):
            states[role] = dataclasses.replace(
                states[role],
                gripper=reading,
                gripper_source="rm_plus_state_info.pos[0]",
                gripper_motion_state=2,
            )

        self.planner.synchronize(states)

        for role in live_motion.ROLES:
            fit = self.planner.online["arms"][role][
                "gripper_readback_calibration"
            ]
            drive = fit["drive_at_reading_84_rad"] + fit[
                "slope_rad_per_reading"
            ] * (fit["reading_range"][1] - 84)
            side = self.config["arms"][role]["model_arm"]
            for part, sign in registered_motion.fit_capture_replay.SIGNS.items():
                joint = self.planner.model.joint(f"{side}_{part}").id
                address = self.planner.model.jnt_qposadr[joint]
                self.assertAlmostEqual(
                    self.planner.data.qpos[address], drive * sign
                )

    def test_rm_plus_nonopen_state_cannot_leave_calibration(self) -> None:
        """Reject an out-of-range reading unless RM Plus reports open idle."""
        states = self.states(parked=True)
        role = "destination_arm"
        states[role] = dataclasses.replace(
            states[role],
            gripper=256,
            gripper_source="rm_plus_state_info.pos[0]",
            gripper_motion_state=3,
        )
        with self.assertRaisesRegex(ValueError, "calibrated range"):
            self.planner.synchronize(states)

    def test_relative_approach_translates_with_target_height(self) -> None:
        """Preserve approach clearance when a registered fixture moves."""
        target = np.eye(4)
        target[:3, 3] = [-0.175, -0.05, 0.04]
        above = self.planner.above("source_arm", target, 0.16)
        moved = target.copy()
        moved[:3, 3] += [0.02, 0.03, 0.008]
        actual = self.planner.above("source_arm", moved, 0.16)
        np.testing.assert_allclose(
            actual[:3, 3] - above[:3, 3], [0.02, 0.03, 0.008]
        )

    def test_registered_target_cannot_expand_the_motion_envelope(self) -> None:
        """Refuse out-of-envelope geometry before any IK or hardware action."""
        target = np.eye(4)
        target[:3, 3] = [-0.4, 0, 0.1]
        with self.assertRaisesRegex(ValueError, "leaves TCP envelope"):
            self.planner._solve("source_arm", target, np.zeros(7))

    def test_redundant_ik_recovers_measured_detector_approach(self) -> None:
        """Try equivalent branches after the current IK solution fails."""
        planner = self.planner
        fixtures = {
            name: np.asarray(spec["T_world_fixture"])
            for name, spec in self.config["online_backend"]["scene"][
                "fixtures"
            ].items()
        }
        planner.update(
            live_scene.Observation(
                "synthetic:redundant-ik",
                time.time(),
                fixtures,
                {},
                {},
                {},
            ),
            active=None,
            held_role=None,
            relative=None,
        )
        role = "destination_arm"
        usb = fixtures["detector"] @ np.asarray(
            self.config["online_backend"]["T_detector_usb_target"]
        )
        grasp = np.asarray(
            self.config["online_backend"]["arms"][role][
                "T_usb_controller_tcp"
            ]
        )
        target = planner.above(
            role,
            usb @ grasp,
            self.config["online_backend"]["minimum_lift_m"] + 0.1,
            fixture="detector",
        )
        # These measured joints converge to a local minimum on this target.
        initial = np.deg2rad(
            [-0.458, 8.202, -16.261, 93.037, 2.786, 77.798, 69.513]
        )
        solution = planner._solve(role, target, initial)
        planner.data.qpos[planner.q[role]] = solution
        mujoco.mj_kinematics(planner.model, planner.data)
        distance, angle = live_scene.errors(planner.tcp(role), target)
        self.assertLessEqual(distance, 0.0005)
        self.assertLessEqual(angle, 0.005)

    def test_approach_follows_the_registered_fixture_normal(self) -> None:
        """Follow a tilted tray normal with sufficient vertical clearance."""
        original = self.planner._observation
        fixtures = {
            name: np.asarray(spec["T_world_fixture"])
            for name, spec in self.config["online_backend"]["scene"][
                "fixtures"
            ].items()
        }
        fixtures["source"] = fixtures["source"].copy()
        fixtures["source"][:3, :3] = transform.Rotation.from_euler(
            "y", 0.05
        ).as_matrix()
        self.planner._observation = live_scene.Observation(
            "synthetic:tilted", time.time(), fixtures, {}, {}, {}
        )
        try:
            target = np.eye(4)
            result = self.planner.above(
                "source_arm", target, 0.16, fixture="source"
            )
            direction = result[:3, 3] - target[:3, 3]
            np.testing.assert_allclose(
                direction / np.linalg.norm(direction),
                fixtures["source"][:3, 2],
            )
            self.assertGreaterEqual(
                direction[2], self.config["online_backend"]["minimum_lift_m"]
            )
        finally:
            self.planner._observation = original

    def test_observed_fixtures_replace_old_collision_positions(self) -> None:
        """Move the collision geometry with the independently measured tray."""
        document = self.config["online_backend"]["scene"]["fixtures"]
        fixtures = {
            name: np.asarray(spec["T_world_fixture"])
            for name, spec in document.items()
        }
        fixtures["source"] = fixtures["source"].copy()
        fixtures["source"][:3, 3] += [-0.02, 0.04, 0]
        observation = live_scene.Observation(
            "synthetic:layout",
            time.time(),
            fixtures,
            {},
            {},
            {"visible": True, "state": "off"},
        )
        self.planner.update(
            observation, active=None, held_role=None, relative=None
        )
        body = self.planner.model.body("online_fixture_source").id
        mocap = self.planner.model.body_mocapid[body]
        np.testing.assert_allclose(
            self.planner.data.mocap_pos[mocap], fixtures["source"][:3, 3]
        )
        mujoco.mj_forward(self.planner.model, self.planner.data)
        np.testing.assert_allclose(
            self.planner.data.xpos[body], fixtures["source"][:3, 3]
        )

    def test_disabled_source_guides_do_not_become_colliders(self) -> None:
        """Honor supplied collision masks when importing fixture geometry."""
        names = {
            self.planner.model.geom(index).name
            for index in range(self.planner.model.ngeom)
        }
        self.assertIn("online_test_floor", names)
        self.assertNotIn("online_test_cad_guide_44", names)

    def test_changed_start_state_sends_no_joint_commands(self) -> None:
        """Keep actual commands behind the checked route's exact start state."""
        states = self.states()
        initial = self.planner.synchronize(states)
        motion = object.__new__(live_motion.MotionController)
        motion.config = self.config
        motion.settings = self.config["online_backend"]["motion"]
        motion.check = mock.Mock()
        motion.stop = mock.Mock()
        motion.arms = {role: mock.Mock() for role in live_motion.ROLES}
        for role, state in states.items():
            motion.arms[role].state.return_value = state
        changed = list(states["source_arm"].joints)
        changed[0] += 1
        motion.arms["source_arm"].state.return_value = dataclasses.replace(
            states["source_arm"], joints=tuple(changed)
        )
        plan = registered_motion.Plan(
            "source_arm",
            np.array([initial["source_arm"], initial["source_arm"]]),
            (np.eye(4), np.eye(4)),
            initial,
            2,
            "synthetic",
        )
        with self.assertRaisesRegex(RuntimeError, "changed after planning"):
            motion.execute_plan(plan)
        for arm in motion.arms.values():
            arm.move_joint.assert_not_called()
        motion.stop.assert_called_once()

    def test_bounded_servo_settle_starts_the_checked_route(self) -> None:
        """Allow only a sub-step servo settling difference before execution."""
        states = self.states()
        initial = self.planner.synchronize(states)
        motion = object.__new__(live_motion.MotionController)
        motion.config = self.config
        motion.settings = self.config["online_backend"]["motion"]
        motion.check = mock.Mock()
        motion.stop = mock.Mock()
        motion._inside = mock.Mock()
        motion._closed = threading.Event()
        motion.arms = {role: mock.Mock() for role in live_motion.ROLES}
        changed = list(states["source_arm"].joints)
        changed[0] += 0.35
        motion.arms["source_arm"].state.return_value = dataclasses.replace(
            states["source_arm"], joints=tuple(changed)
        )
        motion.arms["source_arm"].move_joint.return_value = 0
        motion.arms["destination_arm"].state.return_value = states[
            "destination_arm"
        ]
        source_target = (
            live_scene.rigid(
                self.config["arms"]["source_arm"]["T_world_real_base"]
            )
            @ live_scene.pose_matrix(states["source_arm"].tcp_pose)
        )
        plan = registered_motion.Plan(
            "source_arm",
            np.array([initial["source_arm"], initial["source_arm"]]),
            (source_target, source_target),
            initial,
            2,
            "synthetic",
        )

        motion.execute_plan(plan)

        motion.arms["source_arm"].move_joint.assert_called_once()
        motion.stop.assert_not_called()

    def test_timeout_reports_the_stalled_command_and_stops(self) -> None:
        """Identify an accepted command whose joint feedback never advances."""
        states = self.states(parked=True)
        initial = self.planner.synchronize(states)
        role = "source_arm"
        samples = np.tile(initial[role], (4, 1))
        samples[:, 2] += np.arange(4) * 0.009
        target = self.planner.tcp(role).copy()
        plan = registered_motion.Plan(
            role, samples, (target,) * 4, initial, 4, "direct", (2, 3)
        )
        motion = object.__new__(live_motion.MotionController)
        motion.settings = self.config["online_backend"]["motion"]
        motion.config = self.config
        motion._inside = mock.Mock()
        motion.check = mock.Mock()
        motion.stop = mock.Mock()
        motion.arms = {}
        for name, state in states.items():
            arm = mock.Mock()
            arm.state.return_value = state
            arm.move_joint.return_value = 0
            motion.arms[name] = arm
        with mock.patch.object(
            live_motion.time, "monotonic", side_effect=[0.0, 100.0]
        ):
            with self.assertRaisesRegex(
                live_motion.CheckedMotionError,
                r"command=1/2.*max_travel=0\.000000rad.*J3=.*joint_error=0\.018",
            ):
                motion.execute_plan(plan)
        motion.arms[role].move_joint.assert_called_once()
        motion.stop.assert_called_once()

    def test_checked_line_tracks_intermediate_feedback_and_stops_on_drift(
        self,
    ) -> None:
        """Reject a sideways joint excursion before issuing the next move."""
        states = self.states(parked=True)
        initial = self.planner.synchronize(states)
        role = "source_arm"
        samples = np.tile(initial[role], (5, 1))
        samples[:, 0] += np.arange(5) * 0.009
        target = self.planner.tcp(role).copy()
        plan = registered_motion.Plan(
            role, samples, (target,) * 5, initial, 5, "direct", (3, 4)
        )
        motion = object.__new__(live_motion.MotionController)
        motion.config = self.config
        motion.settings = self.config["online_backend"]["motion"]
        motion.check = mock.Mock()
        motion.wait = mock.Mock()
        motion.stop = mock.Mock()
        motion._inside = mock.Mock()
        motion.arms = {}
        for name, state in states.items():
            arm = mock.Mock()
            arm.state.return_value = state
            arm.move_joint.return_value = 0
            motion.arms[name] = arm

        def feedback(name: str) -> tuple[tuple[float, ...], np.ndarray]:
            if name == role:
                return states[name].tcp_pose, next(readings)
            return states[name].tcp_pose, initial[name]

        motion._tracking_pose = feedback
        readings = iter([samples[1], samples[3], samples[4]])
        motion.execute_plan(plan)
        move = motion.arms[role].move_joint
        np.testing.assert_allclose(
            [call.args[0] for call in move.call_args_list],
            np.rad2deg(samples[[3, 4]]),
        )
        self.assertEqual(motion._inside.call_count, 4)
        motion.stop.assert_not_called()
        move.reset_mock()
        deviation = samples[1].copy()
        deviation[2] += 0.05
        readings = iter([deviation])
        with self.assertRaisesRegex(RuntimeError, "left checked joint path"):
            motion.execute_plan(plan)
        move.assert_called_once()
        motion.stop.assert_called_once()

    def test_planner_tracks_detector_symmetrically_without_branch_jumps(
        self,
    ) -> None:
        """Plan a smooth, continuous path from source to detector without spin."""
        planner = registered_motion.RegisteredPlanner(self.config)
        fixtures = {
            name: live_scene.rigid(spec["T_world_fixture"])
            for name, spec in self.config["online_backend"]["scene"][
                "fixtures"
            ].items()
        }
        slots = {"source": {}, "output": {}}
        for name in slots:
            for spec in self.config["online_backend"]["scene"]["fixtures"][
                name
            ]["slots"]:
                slots[name][tuple(spec["slot"])] = fixtures[name] @ (
                    live_scene.rigid(spec["T_fixture_usb_target"])
                )
        usb = live_scene.Usb(
            "usb_0", (0, 0), "source", slots["source"][(0, 0)], True
        )
        observation = live_scene.Observation(
            "synthetic:symmetric-detector",
            time.time(),
            fixtures,
            slots,
            {"usb_0": usb},
            {},
        )
        states = self.states(parked=True)
        planner.update(
            observation, active=None, held_role=None, relative=None
        )
        planner.synchronize(states)
        planner.check_layout(0.16)
        source_usb = observation.slots["source"][(0, 0)]
        grasp = live_scene.rigid(
            self.config["online_backend"]["arms"]["source_arm"][
                "T_usb_controller_tcp"
            ]
        )
        relative = np.linalg.inv(grasp)
        above_source = planner.above(
            "source_arm", source_usb @ grasp, 0.16, fixture="source"
        )
        planner.update(
            observation,
            active="usb_0",
            held_role="source_arm",
            relative=relative,
        )
        to_source = planner.plan(
            "source_arm", above_source, states, insertion=False
        )
        lifted_state = dataclasses.replace(
            states["source_arm"],
            joints=tuple(np.rad2deg(to_source.joints_rad[-1]).tolist()),
            tcp_pose=live_scene.pose_values(
                np.linalg.inv(
                    live_scene.rigid(
                        self.config["arms"]["source_arm"]["T_world_real_base"]
                    )
                )
                @ to_source.tcp_targets[-1]
            ),
        )
        lifted_states = {
            "source_arm": lifted_state,
            "destination_arm": states["destination_arm"],
        }
        detector_usb = observation.fixtures["detector"] @ live_scene.rigid(
            self.config["online_backend"]["T_detector_usb_target"]
        )
        chosen_usb, detector_tcp, symmetry_deg, rot_rad, _ = (
            live_scene.closest_symmetric_usb_pose(
                detector_usb, relative, to_source.tcp_targets[-1]
            )
        )
        self.assertEqual(symmetry_deg, 180)
        self.assertLess(rot_rad, np.deg2rad(5.0))
        above_detector = planner.above(
            "source_arm", detector_tcp, 0.16, fixture="detector"
        )
        to_detector = planner.plan(
            "source_arm", above_detector, lifted_states, insertion=False
        )
        self.assertEqual(to_detector.method, "direct")
        self.assertLess(
            len(to_detector.command_indices), len(to_detector.joints_rad) - 1
        )
        first = 0
        for end in to_detector.command_indices:
            self.assertGreater(end, first)
            line = to_detector.joints_rad[first : end + 1]
            np.testing.assert_allclose(
                line, np.linspace(line[0], line[-1], len(line)), atol=1e-12
            )
            self.assertLessEqual(
                np.max(np.abs(line[-1] - line[0])),
                registered_motion.MAX_COMMAND_JOINT_DELTA_RAD,
            )
            first = end
        self.assertEqual(first, len(to_detector.joints_rad) - 1)
        max_step = float(
            np.max(np.abs(np.diff(to_detector.joints_rad, axis=0)))
        )
        self.assertLessEqual(
            max_step,
            self.config["online_backend"]["path_planning"][
                "maximum_joint_step_rad"
            ]
            + 1e-6,
        )
        j7_span = float(
            np.ptp(to_detector.joints_rad[:, 6])
        )
        self.assertLess(j7_span, np.deg2rad(90.0))
        # Seated contact at the 180-deg symmetric detector pose is valid.
        seated_joints = planner._solve(
            "source_arm",
            detector_tcp,
            to_detector.joints_rad[-1],
        )
        planner._valid("source_arm", seated_joints)
        np.testing.assert_allclose(
            (planner.tcp("source_arm") @ relative)[:3, 3],
            chosen_usb[:3, 3],
            atol=1e-3,
        )

    def test_adaptive_approach_and_partial_tray_reachability(self) -> None:
        """Lower approach clearance at far reach and ignore unused far slots."""
        config = copy.deepcopy(self.config)
        src_z = config["online_backend"]["arms"]["source_arm"][
            "tcp_bounds_world_m"
        ][0][2]
        dst_z = config["online_backend"]["arms"]["destination_arm"][
            "tcp_bounds_world_m"
        ][0][2]
        config["online_backend"]["arms"]["source_arm"]["tcp_bounds_world_m"] = [
            [-0.58, -0.15, src_z],
            [0.16, 0.20, 0.27],
        ]
        config["online_backend"]["arms"]["destination_arm"][
            "tcp_bounds_world_m"
        ] = [
            [-0.16, -0.15, dst_z],
            [0.58, 0.20, 0.27],
        ]
        config["online_backend"]["path_planning"][
            "adaptive_approach_clearance"
        ] = True
        config["online_backend"]["path_planning"][
            "allow_partial_tray_reachability"
        ] = True
        planner = registered_motion.RegisteredPlanner(config)
        table_z = float(
            live_scene.rigid(
                config["online_backend"]["scene"]["fixtures"]["source"][
                    "T_world_fixture"
                ]
            )[2, 3]
        )
        detector_pose = live_scene.rigid(
            config["online_backend"]["scene"]["fixtures"]["detector"][
                "T_world_fixture"
            ]
        )

        def make_observation(
            tray_y: float, occupied_slot: tuple[int, int]
        ) -> live_scene.Observation:
            src_pose = np.eye(4)
            src_pose[:3, 3] = [-0.22, tray_y, table_z]
            out_pose = np.eye(4)
            out_pose[:3, 3] = [0.22, tray_y, table_z]
            fixtures = {
                "source": src_pose,
                "output": out_pose,
                "detector": detector_pose,
            }
            slots = {"source": {}, "output": {}}
            for name in slots:
                for spec in config["online_backend"]["scene"]["fixtures"][name][
                    "slots"
                ]:
                    slots[name][tuple(spec["slot"])] = fixtures[name] @ (
                        live_scene.rigid(spec["T_fixture_usb_target"])
                    )
            usb = live_scene.Usb(
                "usb_0",
                occupied_slot,
                "source",
                slots["source"][occupied_slot],
                True,
            )
            return live_scene.Observation(
                "synthetic:adaptive-far",
                time.time(),
                fixtures,
                slots,
                {"usb_0": usb},
                {},
            )

        states = self.states(parked=True)
        # Far-reach slot at Y≈+0.15 m needs adaptive approach clearance (< 0.16).
        far_obs = make_observation(0.10, (0, 1))
        planner.update(far_obs, active=None, held_role=None, relative=None)
        planner.synchronize(states)
        planner.check_layout(0.16)
        grasp = live_scene.rigid(
            config["online_backend"]["arms"]["source_arm"][
                "T_usb_controller_tcp"
            ]
        )
        _, target, _, _, _ = live_scene.closest_symmetric_usb_pose(
            far_obs.slots["source"][(0, 1)],
            np.linalg.inv(grasp),
            planner.tcp("source_arm"),
        )
        above = planner.above("source_arm", target, 0.16, fixture="source")
        clearance = float(above[2, 3] - target[2, 3])
        self.assertGreaterEqual(clearance, 0.059)
        self.assertLess(above[2, 3], 0.16)
        plan = planner.plan("source_arm", above, states, insertion=False)
        self.assertGreater(len(plan.joints_rad), 1)

        # Partial tray: row 0 is outside TCP bounds (Y≈+0.22 m), row 2 is inside.
        partial_ok = make_observation(0.17, (2, 1))
        planner.update(partial_ok, active=None, held_role=None, relative=None)
        planner.synchronize(states)
        planner.check_layout(0.16)

        partial_bad = make_observation(0.17, (0, 1))
        planner.update(partial_bad, active=None, held_role=None, relative=None)
        planner.synchronize(states)
        with self.assertRaisesRegex(ValueError, "TCP envelope|unreachable"):
            planner.check_layout(0.16)

    def test_grasp_target_selects_closest_symmetric_orientation(self) -> None:
        """Choose 0/180-deg USB symmetry to avoid an unnecessary wrist flip."""
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = copy.deepcopy(self.config["online_backend"])
        backend._record = mock.Mock()
        grasp = live_scene.rigid(
            backend.settings["arms"]["source_arm"]["T_usb_controller_tcp"]
        )
        pickup_pose = live_scene.rigid(
            backend.settings["scene"]["fixtures"]["source"]["T_world_fixture"]
        ) @ live_scene.rigid(
            backend.settings["scene"]["fixtures"]["source"]["slots"][0][
                "T_fixture_usb_target"
            ]
        )
        flipped_tcp = (pickup_pose @ live_scene.USB_SYMMETRY_FLIP) @ grasp
        backend.motion = mock.Mock()
        backend.motion.world_tcp.return_value = flipped_tcp

        chosen = backend._grasp_target("source_arm", pickup_pose)
        _, angle = live_scene.errors(chosen, flipped_tcp)
        self.assertLess(angle, np.deg2rad(1.0))

    def test_refine_detector_opening_accepts_already_aligned(self) -> None:
        """Accept high-scoring wrist detector alignment without forced shift."""
        cad = bundle_perception.detector_cad_features(
            self.config["online_backend"]["scene"]
        )
        fixture = np.eye(4)
        world_camera = np.eye(4)
        world_camera[:3, :3] = np.array(
            [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]
        )
        world_camera[:3, 3] = [0.0, 0.0, 0.25]
        camera_base = np.linalg.inv(world_camera)
        intrinsics = np.array(
            [[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]]
        )
        image = np.full((480, 640, 3), 210, dtype=np.uint8)
        hole = cad["holes"][0]
        ox, oy, mouth_z = hole["center_cad_m"]
        sx, sy = hole["opening_long_m"], hole["opening_short_m"]
        corners_local = np.array(
            [
                [ox - 0.5 * sx, oy - 0.5 * sy, mouth_z],
                [ox + 0.5 * sx, oy - 0.5 * sy, mouth_z],
                [ox + 0.5 * sx, oy + 0.5 * sy, mouth_z],
                [ox - 0.5 * sx, oy + 0.5 * sy, mouth_z],
            ]
        )
        pts_cam = corners_local @ camera_base[:3, :3].T + camera_base[:3, 3]
        uv = (pts_cam @ intrinsics.T)[:, :2] / pts_cam[:, 2:3]
        cv2.fillConvexPoly(image, np.round(uv).astype(np.int32), (25, 25, 25))
        features = bundle_perception._image_features(image)
        arm_mask = np.zeros((480, 640), dtype=bool)
        _, info = bundle_perception._refine_detector_opening(
            fixture=fixture,
            cad=cad,
            features=features,
            camera_base=camera_base,
            intrinsics=intrinsics,
            arm_mask=arm_mask,
        )
        self.assertTrue(info["opening_verified"])
        self.assertTrue(info["opening_already_aligned"])
        self.assertTrue(info["opening_refinement_applied"])

    def test_refine_head_camera_p50_recovers_pose_and_rejects_blank(
        self,
    ) -> None:
        """Recover head pose from P50 holes and reject a blank image."""
        true_pose = live_scene.rigid(
            self.config["perception"]["T_world_head_camera"]
        )
        specs = self.config["perception"]["head_camera_intrinsics"]["color"]
        intrinsics = np.array([
            [specs["fx"], 0.0, specs["cx"]],
            [0.0, specs["fy"], specs["cy"]],
            [0.0, 0.0, 1.0],
        ])
        table_top_z = 0.0002
        height, width = 720, 1280
        image = np.full((height, width, 3), 185, dtype=np.uint8)
        cw = np.linalg.inv(true_pose)
        xs = np.arange(-10, 11, dtype=float) * 0.05 + 0.025
        ys = np.arange(-6, 12, dtype=float) * 0.05 + 0.025
        for x in xs:
            for y in ys:
                pt_c = cw[:3, :3] @ np.array([x, y, table_top_z]) + cw[:3, 3]
                if pt_c[2] <= 0.2:
                    continue
                u = intrinsics[0, 0] * pt_c[0] / pt_c[2] + intrinsics[0, 2]
                v = intrinsics[1, 1] * pt_c[1] / pt_c[2] + intrinsics[1, 2]
                if 20 <= u < width - 20 and 20 <= v < height - 20:
                    cv2.circle(
                        image,
                        (int(round(u)), int(round(v))),
                        4,
                        (35, 35, 35),
                        -1,
                    )
        image = cv2.GaussianBlur(image, (3, 3), 0.7)
        # Perturb prior by 5 mm and 0.8 deg.
        prior = true_pose.copy()
        prior[:3, 3] += np.array([0.004, -0.003, 0.002])
        prior[:3, :3] = (
            transform.Rotation.from_euler("xyz", [0.4, -0.5, 0.4], degrees=True)
            .as_matrix()
            @ prior[:3, :3]
        )
        refined, evidence = scene_registration.refine_head_camera_p50(
            image, intrinsics, prior, table_top_z
        )
        self.assertTrue(evidence["applied"])
        self.assertGreaterEqual(evidence["inliers"], 12)
        self.assertLess(evidence["refined_rmse_px"], 1.0)
        pos_err, rot_err = live_scene.errors(refined, true_pose)
        self.assertLess(pos_err, 0.002)
        self.assertLess(np.rad2deg(rot_err), 0.3)

        # Blank image returns prior unchanged.
        blank = np.full((height, width, 3), 185, dtype=np.uint8)
        fallback, fb_ev = scene_registration.refine_head_camera_p50(
            blank, intrinsics, prior, table_top_z
        )
        self.assertFalse(fb_ev["applied"])
        np.testing.assert_allclose(fallback, prior, atol=1e-12)

    def test_compensated_head_camera_override_loaded(self) -> None:
        """Require a matching calibration digest for the corrected head pose."""
        cfg = copy.deepcopy(self.config)
        comp = live_scene.rigid(cfg["perception"]["T_world_head_camera"]).copy()
        comp[0, 3] -= 0.003
        comp[1, 3] += 0.008
        cfg["perception"]["T_world_head_camera_compensated"] = comp.tolist()
        with self.assertRaisesRegex(ValueError, "Missing compensated"):
            scene_calibrated.create_source(cfg)
        fields = cfg["online_backend"]["calibration_import"]["fields"]
        fields["perception.T_world_head_camera_compensated"] = {
            "kind": "calibration",
            "sha256": supplied_calibration.value_hash(comp.tolist()),
        }
        supplied_calibration.validate_import(cfg)
        src = scene_calibrated.create_source(cfg)
        np.testing.assert_allclose(src.world_camera, comp, atol=1e-12)
        cfg["perception"]["T_world_head_camera_compensated"][0][3] += 0.005
        with self.assertRaisesRegex(ValueError, "Imported field changed"):
            scene_calibrated.create_source(cfg)


if __name__ == "__main__":
    unittest.main()
