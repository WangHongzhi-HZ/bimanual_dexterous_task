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
from sim2real import wrist_grasp
from sim2real import wrist_visual_servo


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

    def test_bright_empty_tray_accepts_strong_slot_edges_with_low_nonwhite(
        self,
    ) -> None:
        """Accept bright empty slots with strong edges while rejecting blank."""
        source = scene_registration.RegisteredSceneSource(configuration())
        poses = {
            name: source.reference_fixtures[name].copy()
            for name in scene_registration.TRAYS
        }
        frame = synthetic_capture(source, poses)
        intrinsics, _ = source._intrinsics(frame)
        depth = frame.depth.astype(float) * frame.depth_scale_m
        features = bundle_perception._image_features(frame.color)
        # Simulate bright auto-exposure where empty white slots have low
        # nonwhite (0.14 < 0.20) while slot edges and grayscale contrast stay.
        bright_features = dict(features)
        bright_features["nonwhite"] = np.minimum(features["nonwhite"], 0.14)
        arm_mask = np.zeros(frame.color.shape[:2], dtype=bool)
        templates = bundle_perception._tray_templates(source._tray_cad)
        result = bundle_perception._tray_result(
            poses["output"],
            3.0,
            templates,
            bright_features,
            arm_mask,
            source._tray_cad,
            frame.color,
            depth,
            intrinsics,
            source.world_camera,
            None,
        )
        self.assertGreaterEqual(result["alignment_score"], 3.0)

    def test_select_tray_cluster_keeps_rotated_single_tray_intact(
        self,
    ) -> None:
        """Do not split a 45-deg tray with a sparse outlier, split merged."""
        grid = np.linspace(-0.075, 0.075, 31)
        xx, yy = np.meshgrid(grid, grid)
        square = np.c_[xx.ravel(), yy.ravel()]
        angle = math.radians(45.0)
        rot = np.array(
            [
                [math.cos(angle), -math.sin(angle)],
                [math.sin(angle), math.cos(angle)],
            ]
        )
        rotated = square @ rot.T + np.array([0.18, 0.02])
        # Add a single sparse outlier so raw axis-aligned max-min > 0.232 m.
        outlier = np.array([[0.18 + 0.13, 0.02]])
        single_with_outlier = np.vstack([rotated, outlier])
        max_span = math.hypot(0.15, 0.15) + 0.02
        cluster, _ = bundle_perception._select_tray_cluster_xy(
            single_with_outlier, max_span
        )
        self.assertGreaterEqual(len(cluster), int(0.95 * len(rotated)))
        # Two touching trays side-by-side (~300 mm wide) still split cleanly.
        merged = np.vstack(
            [square + np.array([-0.075, 0.0]), square + np.array([0.075, 0.0])]
        )
        split_cluster, _ = bundle_perception._select_tray_cluster_xy(
            merged, max_span
        )
        self.assertLess(len(split_cluster), int(0.75 * len(merged)))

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
        controller = self.vertical_controller(target_z_tolerance_m=0.001)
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
        reached[2, 3] = -controller.depth + 0.001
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
            + controller.c.target_z_tolerance_m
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

    def test_late_contact_holds_xy_until_relative_depth(self) -> None:
        """Reproduce early nominal completion with a 3.46 mm surface shift."""
        for descends in (False, True):
            with self.subTest(descends=descends):
                controller = self.vertical_controller()
                controller.confirm_entry = True
                point = np.eye(4)
                wrench = np.array([0, 0, 3, 0, 0, 0])
                point[2, 3] = -0.00346
                controller.observe(point, wrench, 0.0)
                point[0, 3] = 0.001
                for i, depth in enumerate((0.0096, 0.0099, 0.0102), 1):
                    point[2, 3] = -depth
                    controller.observe(point, wrench, i * 0.02)
                    self.assertEqual(controller.phase, "settle")
                    self.assertFalse(controller.done)
                    np.testing.assert_allclose(
                        controller.command(point, 0.02), point
                    )
                if descends:
                    point[2, 3] = -0.013
                    controller.observe(point, wrench, 0.10)
                    self.assertTrue(controller.done)
                    self.assertAlmostEqual(
                        controller.inserted_depth(point[:3, 3]), 0.00954
                    )
                else:
                    with self.assertRaises(bundle_slide.InsertionStall):
                        controller.observe(point, wrench, 2.0)
                    self.assertFalse(controller.done)

    def test_late_contact_reduces_force_during_detector_insertion(self) -> None:
        """A late contact must not extend the high-force insertion phase."""
        for completes in (False, True):
            with self.subTest(completes=completes):
                goal = np.eye(4)
                goal[2, 3] = -0.0095
                point = np.eye(4)
                point[2, 3] = 0.006
                controller = bundle_slide.Controller(
                    point.copy(),
                    goal,
                    np.array([0.0, 0.0, 1.0]),
                    0.0095,
                    bundle_slide.Settings(
                        entry_hold_s=0.1, entry_timeout_s=0.7
                    ),
                    0.0,
                    native_force=True,
                    confirm_entry=True,
                )
                wrench = np.array([0.0, 0.0, 3.0, 0.0, 0.0, 0.0])
                for now, depth_mm in (
                    (0.0, 4.575),
                    (0.09, 4.801),
                    (0.20, 5.5),
                    (0.36, 6.224),
                    (0.50, 6.7),
                    (0.74, 7.125),
                ):
                    point[2, 3] = -depth_mm / 1000
                    controller.observe(point, wrench, now)
                self.assertEqual(controller.phase, "insert")
                for now, depth_mm in ((0.8, 9.1), (0.9, 9.5), (1.1, 9.5)):
                    point[2, 3] = -depth_mm / 1000
                    controller.observe(point, wrench, now)
                    self.assertEqual(controller.phase, "settle")
                    self.assertFalse(controller.done)
                    self.assertEqual(controller.events[-1]["time_s"], 0.8)
                if completes:
                    point[2, 3] = -0.014
                    controller.observe(point, wrench, 1.2)
                    self.assertTrue(controller.done)
                else:
                    with self.assertRaises(bundle_slide.InsertionStall):
                        controller.observe(point, wrench, 1.65)
                    self.assertFalse(controller.done)

    def test_fixed_detector_needs_direct_low_load_progress(self) -> None:
        """Keep the contact target for ambiguous late entries."""
        for case in (
            "ordinary",
            "touching_bands",
            "search",
            "probe",
            "loaded",
            "shear",
            "moment",
            "stale",
            "stationary",
            "short_travel",
        ):
            with self.subTest(case=case):
                controller = self.vertical_controller(entry_timeout_s=0.7)
                controller.confirm_entry = True
                controller.fixed_detector_target = case != "ordinary"
                controller.surface = (
                    0.004 if case == "touching_bands" else 0.0042
                )
                if case == "short_travel":
                    controller.surface = 0.005
                controller.search_surface = controller.surface
                controller.theta = 1.0 if case == "search" else 0.0
                controller._probe_steps_used = int(case == "probe")
                controller.transition("insert", 0.1)
                point = np.eye(4)
                wrench = np.array([0, 0, 0.4, 0, 0, 0])
                for now, depth in ((0.2, 0.0085), (0.7, 0.009), (1.2, 0.0103)):
                    point[2, 3] = -depth
                    controller.observe(point, wrench, now)
                if case == "loaded":
                    wrench[2] = 5
                elif case == "shear":
                    wrench[0] = 3.5
                elif case == "moment":
                    wrench[3] = 0.5
                if case != "stationary":
                    point[2, 3] = -0.0105
                now = 1.4 if case == "stale" else 1.3
                controller.observe(point, wrench, now)
                self.assertFalse(controller.done)
                self.assertFalse(controller.fixed_detector_stop)
                self.assertEqual(controller.phase, "settle")
                point[2, 3] = -0.0108
                controller.observe(point, wrench, 1.61)
                self.assertEqual(controller.phase, "settle")
                self.assertFalse(controller.done)
                with self.assertRaises(bundle_slide.InsertionStall):
                    controller.observe(point, wrench, 2.35)

    def test_fixed_detector_deep_direct_approach_uses_nominal_mouth(
        self,
    ) -> None:
        """Use nominal mouth once fixed-detector approach passes 3*tolerance."""
        goal = np.eye(4)
        goal[2, 3] = -0.0105
        start = np.eye(4)
        start[2, 3] = 0.006
        controller = bundle_slide.Controller(
            start,
            goal,
            np.array([0.0, 0.0, 1.0]),
            0.0105,
            bundle_slide.Settings(search_mode="heuristic"),
            0.0,
            native_force=True,
            confirm_entry=True,
            fixed_detector_target=True,
        )
        point = start.copy()
        free = np.array([0.0, 0.0, 0.3, 0.0, 0.0, 0.0])
        for now, depth in ((0.1, 0.004), (0.2, 0.0061)):
            point[2, 3] = -depth
            controller.observe(point, free, now)
        self.assertEqual(controller.phase, "insert")
        self.assertEqual(controller.surface, 0.0)
        self.assertAlmostEqual(controller.effective_target_depth(), 0.0105)
        point[2, 3] = -0.0073
        controller.observe(
            point, np.array([0.0, 0.0, 1.42, 0.0, 0.0, 0.0]), 0.3
        )
        self.assertEqual(controller.phase, "insert")
        point[2, 3] = -0.0087
        controller.observe(
            point, np.array([0.0, 0.0, 1.19, 0.0, 0.0, 0.0]), 0.4
        )
        self.assertTrue(controller.done)
        self.assertAlmostEqual(
            controller.inserted_depth(point[:3, 3]), 0.0087
        )

    def test_nominal_depth_mismatch_cannot_restart_search(self) -> None:
        """Reject a full rebound after reaching nominal depth."""
        controller = self.vertical_controller(search_mode="heuristic")
        controller.confirm_entry = True
        point = np.eye(4)
        point[2, 3] = -0.00346
        controller.observe(point, np.array([0, 0, 3, 0, 0, 0]), 0.0)
        for i, depth in enumerate((0.0097, 0.0, 0.0), 1):
            point[2, 3] = -depth
            controller.observe(point, np.zeros(6), i * 0.02)
            self.assertEqual(controller.phase, "settle")
            self.assertFalse(controller.done)

    def test_tray_search_keeps_one_endpoint_across_contacts(self) -> None:
        """Use the registered mouth on both sides of the former cutoff."""
        for contact in (-0.001, 0.004749, 0.00475, 0.004751, 0.006):
            with self.subTest(contact=contact):
                start = np.eye(4)
                start[2, 3] = 0.006
                goal = np.eye(4)
                goal[2, 3] = -0.0095
                controller = bundle_slide.Controller(
                    start,
                    goal,
                    np.array([0, 0, 1]),
                    0.0095,
                    bundle_slide.Settings(),
                    0.0,
                    confirm_entry=True,
                    output_tray=True,
                )
                wrench = np.array([0, 0, 3, 0, 0, 0])
                point = np.eye(4)
                point[2, 3] = -contact
                controller.observe(point, wrench, 0.02)
                controller.command(point, 0.02)
                controller.observe(point, wrench, 0.04)
                controller.command(point, 0.02)
                self.assertGreater(controller.theta, 0)
                point[2, 3] = -0.007499
                controller.observe(point, wrench, 0.06)
                self.assertFalse(controller.done)
                point[2, 3] = -0.0075
                report = controller.observe(point, wrench, 0.08)
                self.assertTrue(controller.done)
                self.assertAlmostEqual(report["target_depth_m"], 0.0095)
                self.assertAlmostEqual(report["inserted_depth_m"], 0.0075)
                self.assertAlmostEqual(
                    controller.contact_travel(point[:3, 3]), 0.0075 - contact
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

    def test_slow_feedback_samples_near_previous_detector_entries(self) -> None:
        """Cover recent detector entry regions with a lagging TCP."""
        controller = self.vertical_controller(
            search_mode="heuristic",
            pitch_m=0.0006,
            slide_speed_m_s=0.014,
            acceleration_m_s2=0.2,
            max_lead_m=0.005,
        )
        actual = np.eye(4)
        flat = np.array([0, 0, 3, 0, 0, 0])
        entries = np.array([
            [-1.417, 1.015],
            [-1.498, 1.128],
            [-2.782, 1.802],
            [-2.360, 2.334],
        ]) * 0.001
        nearest = np.full(len(entries), np.inf)
        for step in range(160):
            controller.observe(actual, flat, step * 0.09)
            target = controller.command(actual, 0.09)
            difference = target[:2, 3] - actual[:2, 3]
            self.assertLessEqual(np.linalg.norm(difference), 0.0012 + 1e-9)
            actual[:2, 3] += 0.5 * difference
            nearest = np.minimum(
                nearest, np.linalg.norm(entries - actual[:2, 3], axis=1)
            )
            if np.all(nearest < 0.0004):
                break
        self.assertTrue(np.all(nearest < 0.0004), nearest)
        self.assertFalse(controller.done)

    def test_final_search_point_allows_late_sink_or_logs_failure(self) -> None:
        """Require feedback at the outer edge and keep evidence on failure."""
        for sink in (True, False):
            with self.subTest(sink=sink):
                controller = self.vertical_controller(
                    search_mode="heuristic",
                    radius_m=0.0012,
                    pitch_m=0.0006,
                    entry_hold_s=0.10,
                )
                actual = np.eye(4)
                flat = np.array([0, 0, 3, 0, 0, 0])
                for step in range(100):
                    now = step * 0.09
                    controller.observe(actual, flat, now)
                    actual = controller.command(actual, 0.09)
                    if np.linalg.norm(actual[:2, 3]) >= 0.0012 - 1e-9:
                        break
                else:
                    self.fail("Spiral did not reach its last point")
                controller.observe(actual, flat, now + 0.09)
                if sink:
                    actual[2, 3] = -0.001
                    controller.observe(actual, flat, now + 0.18)
                    self.assertEqual(controller.phase, "entry")
                else:
                    controller.observe(actual, flat, now + 0.21)
                    self.assertEqual(controller.phase, "search")
                    self.assertEqual(controller.theta, 0.0)
                    event = controller.events[-1]
                    self.assertTrue(event["search_cycle_restarted"])
                    self.assertAlmostEqual(event["sink_m"], 0.0)
                    json.dumps(controller.events, allow_nan=False)
                self.assertFalse(controller.done)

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
        controller.observe(
            actual, self._contact_wrench(4, normal=10.09), 0.91
        )
        self.assertEqual(controller.phase, "search")
        self.assertEqual(controller.events[-1]["rebound_kind"], "settle_stalled")
        self.assertFalse(any(e["phase"] == "insert" for e in controller.events))
        self.assertFalse(controller.done)
        json.dumps(controller.events, allow_nan=False)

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
                observe(t + 1.10, -0.238, 12.73)
                self.assertEqual(controller.phase, "search")
                self.assertEqual(
                    controller.events[-1]["rebound_kind"], "settle_stalled"
                )

    def test_stalled_tray_dip_above_mouth_requires_stopped_recheck(
        self,
    ) -> None:
        """Replay USB 0's rim dip after the tracked surface shifted 1 mm."""
        for case in (
            "clear", "lateral", "moment", "stale", "untracked", "deep",
            "detector", "near_mouth", "residual",
        ):
            with self.subTest(case=case):
                controller = self.vertical_controller(
                    search_mode="heuristic",
                    adaptive_surface_tracking=case != "untracked",
                    entry_hold_s=0.1,
                    entry_timeout_s=0.7,
                )
                controller.confirm_entry = True
                controller.output_tray = case != "detector"
                actual = np.eye(4)

                def observe(
                    now: float,
                    depth_mm: float,
                    normal: float,
                    lateral: float = 0.0,
                    moment: float = 0.0,
                ) -> None:
                    actual[2, 3] = -depth_mm / 1000
                    wrench = np.array([lateral, 0, normal, moment, 0, 0])
                    controller.observe(actual, wrench, now)

                observe(1.45, -2.621, 7.0)
                controller.theta = 13.212
                controller.search_surface = -0.001613
                observe(17.919, -1.328, 0.32)
                observe(17.990, -1.182, 4.54)
                observe(18.113, -0.953, 14.93)
                observe(18.189, -0.862, 18.42)
                observe(18.262, 0.35 if case == "deep" else -0.748, 16.64)
                observe(18.374, -0.706, 14.82)
                self.assertEqual(controller.phase, "settle")
                observe(18.446, -0.772, 11.58, 2.07, 0.446)
                observe(18.529, -0.865, 6.57, 1.51, 0.316)
                observe(18.637, -1.029, 0.88, 0.38, 0.059)
                observe(18.719, -1.182, 0.21, 0.32, 0.034)
                observe(18.791, -1.400, 0.29, 0.39, 0.034)
                observe(18.936, -1.517, 0.28, 0.28, 0.032)
                observe(19.015, -1.522, 0.33, 0.27, 0.028)
                observe(
                    19.50 if case == "stale" else 19.167,
                    -1.447,
                    0.22,
                    0.9 if case == "lateral" else 0.30,
                    0.1 if case == "moment" else 0.031,
                )
                self.assertFalse(controller.done)
                self.assertEqual(controller.phase, "search")
                self.assertEqual(
                    controller.events[-1]["rebound_kind"], "settle_stalled"
                )

    def test_shallow_tray_rebound_resumes_without_repeating_dip(self) -> None:
        """Replay USB 1's loaded dip, then vary the last feedback sample."""
        for case in (
            "unloaded", "side_load", "moment", "axial", "drift",
            "still_sinking", "below_mouth", "detector", "stale", "repeated",
        ):
            with self.subTest(case=case):
                controller = self.vertical_controller(
                    search_mode="heuristic",
                    entry_hold_s=0.1,
                    entry_timeout_s=0.7,
                    pitch_m=0.0006,
                )
                controller.confirm_entry = True
                controller.output_tray = case != "detector"
                controller._rebound_recovered = case == "repeated"
                if case == "repeated":
                    controller._last_rebound_xy = np.zeros(3)
                    controller._last_rebound_theta = 12.0
                shift_mm = 2.0 if case == "below_mouth" else 0.0
                actual = np.eye(4)

                def sample(
                    now: float,
                    depth_mm: float,
                    normal: float,
                    shear: float = 0.0,
                    moment: float = 0.0,
                ) -> None:
                    actual[2, 3] = -(depth_mm + shift_mm) / 1000
                    wrench = np.array([shear, 0, normal, moment, 0, 0])
                    controller.observe(actual, wrench, now)

                sample(0, -2.457, 3.0)
                controller.search_surface = -0.002269 + shift_mm / 1000
                controller.theta = 12.0
                sample(0.1, -1.369, 13.23)
                sample(0.22, -1.323, 12.66)
                self.assertEqual(controller.phase, "settle")
                sample(0.295, -1.350, 11.0, 1.307, 0.221)
                sample(0.640, -1.727, 0.359, 0.205, 0.019)
                sample(0.768, -1.855, 0.424, 0.102, 0.017)
                self.assertEqual(controller.phase, "settle")
                if case == "drift":
                    actual[0, 3] += 0.0003
                sample(
                    0.768 if case == "stale" else 0.834,
                    -1.2 if case == "still_sinking" else -1.861,
                    1.5 if case == "axial" else 0.446,
                    1.7 if case == "side_load" else 0.083,
                    0.39 if case == "moment" else 0.014,
                )
                self.assertFalse(controller.done)
                if case != "unloaded":
                    self.assertEqual(controller.phase, "settle")
                    continue
                self.assertEqual(controller.phase, "search")
                self.assertEqual(controller.theta, 12.0)
                self.assertEqual(
                    controller.events[-1]["rebound_kind"], "shallow_tray"
                )
                np.testing.assert_allclose(
                    controller.command(actual, 0.02), actual
                )
                sample(0.932, -1.857, 0.398, 0.089, 0.013)
                self.assertEqual(controller.phase, "search")
                self.assertAlmostEqual(controller.surface, -0.002457)
                json.dumps(controller.events, allow_nan=False)

    def test_detector_full_rebound_keeps_contact_relative_search(self) -> None:
        """Keep the detector recovery observed with 0.12 mm of lateral drift."""
        controller = self.vertical_controller(
            search_mode="heuristic", entry_hold_s=0.1, entry_timeout_s=0.7
        )
        controller.confirm_entry = True
        pose = np.eye(4)
        for now, depth, x_mm, y_mm, normal in (
            (0.0, -0.124, 0.0, 0.0, 3.0),
            (0.1, 0.810, -0.10, 0.30, 15.0),
            (0.22, 0.822, -0.10, 0.30, 17.25),
            (0.50, -0.171, -0.148, 0.400, 0.395),
            (0.62, -0.256, -0.119, 0.516, 0.425),
        ):
            pose[:3, 3] = np.array([x_mm, y_mm, -depth]) / 1000
            controller.observe(pose, np.array([0.45, 0, normal, 0, 0, 0]), now)
        self.assertEqual(controller.phase, "search")
        self.assertEqual(controller.events[-1]["rebound_kind"], "full")
        self.assertAlmostEqual(controller.search_surface, -0.000124)
        np.testing.assert_allclose(controller.command(pose, 0.1), pose)

    def test_full_tray_rebound_requires_stable_unloaded_clearance(self) -> None:
        """A return past the search surface still needs a safe release."""
        for case in (
            "clear",
            "crossed_mouth",
            "side_load",
            "moment",
            "drift",
            "stale",
            "expired",
        ):
            with self.subTest(case=case):
                controller = self.vertical_controller(
                    search_mode="heuristic",
                    entry_hold_s=0.1,
                    entry_timeout_s=0.7,
                    jam_timeout_s=0.6 if case == "expired" else 6.0,
                )
                controller.confirm_entry = True
                controller.output_tray = True
                pose = np.eye(4)
                pose[2, 3] = 0.0018
                controller.observe(pose, np.array([0, 0, 3, 0, 0, 0]), 0.0)
                pose[2, 3] = -0.0001 if case == "crossed_mouth" else 0.0004
                loaded = np.array([0, 0, 12, 0, 0, 0])
                for now in (0.1, 0.22):
                    controller.observe(pose, loaded, now)
                self.assertEqual(controller.phase, "settle")
                controller.observe(pose, np.array([0, 0, 9, 0, 0, 0]), 0.30)
                pose[2, 3] = 0.0014
                controller.observe(pose, np.zeros(6), 0.60)
                pose[2, 3] = 0.0019
                controller.observe(pose, np.zeros(6), 0.71)
                self.assertEqual(controller.phase, "settle")
                if case == "drift":
                    pose[0, 3] = 0.0003
                wrench = np.zeros(6)
                if case == "side_load":
                    wrench[0] = 0.85
                if case == "moment":
                    wrench[3] = 0.12
                if case == "expired":
                    controller.observe(pose, wrench, 0.84)
                    self.assertEqual(controller.phase, "search")
                    self.assertEqual(
                        controller.events[-1]["rebound_kind"], "full"
                    )
                    self.assertEqual(controller.events[-1]["rebound_count"], 1)
                    self.assertFalse(controller.done)
                    json.dumps(controller.events, allow_nan=False)
                    continue
                now = 0.89 if case == "stale" else 0.84
                controller.observe(pose, wrench, now)
                if case == "clear":
                    self.assertEqual(controller.phase, "search")
                    event = controller.events[-1]
                    self.assertEqual(event["rebound_kind"], "full")
                    held = controller.command(pose, 0.1)
                    np.testing.assert_allclose(held, pose)
                else:
                    self.assertEqual(controller.phase, "settle")
                self.assertFalse(controller.done)

    def test_tray_rebound_uses_unloaded_mouth_clearance(self) -> None:
        """Replay USB 4 and require two clear poses before resuming search."""
        for shift_mm, crossed, delay_s, resume in (
            (0.0, False, 0.0, True),
            (0.0, False, 0.04, True),
            (0.48, False, 0.0, False),
            (0.55, False, 0.0, False),
            (0.0, True, 0.0, False),
        ):
            with self.subTest(shift=shift_mm, crossed=crossed, delay=delay_s):
                controller = self.vertical_controller(
                    search_mode="heuristic",
                    entry_hold_s=0.1,
                    entry_timeout_s=0.7,
                    pitch_m=0.0006,
                )
                controller.confirm_entry = True
                controller.output_tray = True
                pose = np.eye(4)

                def observe(
                    now: float,
                    depth_mm: float,
                    x_mm: float,
                    y_mm: float,
                    normal: float,
                    lateral: float,
                    moment: float,
                ) -> None:
                    pose[:3, 3] = (
                        np.array([x_mm, y_mm, -depth_mm - shift_mm]) / 1000
                    )
                    wrench = np.array([lateral, 0, normal, moment, 0, 0])
                    controller.observe(pose, wrench, now)

                observe(0.0, -1.912, 0, 0, 3, 0, 0)
                controller.command(pose, 0.02)
                observe(0.1, -1.912, 0, 0, 3, 0, 0)
                controller.command(pose, 0.1)
                angle = controller.theta
                self.assertGreater(angle, 0)
                controller.search_surface = (-1.763 + shift_mm) / 1000
                observe(0.2, -0.951, 0.766, 1.119, 19.90, 1.25, 0.233)
                trigger = -0.036 if crossed else -0.736
                observe(0.312, trigger, 0.790, 1.082, 14.49, 0.63, 0.094)
                self.assertEqual(controller.phase, "settle")
                peak = 0.010 if crossed else -0.737
                observe(0.384, peak, 0.790, 1.073, 13.81, 0.49, 0.080)
                observe(0.454, -0.786, 0.823, 1.075, 10.81, 0.22, 0.059)
                observe(0.578, -0.928, 0.880, 0.983, 2.43, 0.91, 0.178)
                observe(0.649, -0.989, 1.043, 0.762, 0.20, 0.27, 0.029)
                observe(0.753, -1.097, 1.072, 0.669, 0.26, 0.26, 0.027)
                observe(0.870, -1.274, 1.024, 0.733, 0.30, 0.06, 0.016)
                self.assertEqual(controller.phase, "settle")
                observe(
                    0.977 + delay_s, -1.317, 0.985, 0.783, 0.23, 0.22, 0.028
                )
                self.assertFalse(controller.done)
                if not resume:
                    self.assertEqual(controller.phase, "settle")
                    observe(1.091, -1.305, 0.812, 1.080, 0.26, 0.08, 0.021)
                    self.assertEqual(controller.phase, "search")
                    self.assertEqual(
                        controller.events[-1]["rebound_kind"], "settle_stalled"
                    )
                    continue
                self.assertEqual(controller.phase, "search")
                self.assertEqual(controller.theta, angle)
                recovery = controller.events[-1]
                self.assertEqual(recovery["spiral_theta_rad"], angle)
                np.testing.assert_allclose(controller.command(pose, 0.1), pose)
                observe(1.091, -1.305, 0.812, 1.080, 0.26, 0.08, 0.021)
                self.assertEqual(controller.phase, "search")
                for step in range(5):
                    pose[:] = controller.command(pose, 0.1)
                    controller.observe(
                        pose, np.array([0, 0, 0.26, 0, 0, 0]), 1.191 + step / 10
                    )
                    self.assertEqual(controller.phase, "search")
                self.assertGreater(controller.theta, angle)

    def test_tray_rebound_allows_spiral_to_catch_up(self) -> None:
        """Replay the USB 0 rebound with the actual search command loop."""
        controller = self.vertical_controller(
            search_mode="heuristic",
            adaptive_surface_tracking=True,
            entry_hold_s=0.1,
            entry_timeout_s=0.7,
            pitch_m=0.0006,
            slide_speed_m_s=0.014,
            acceleration_m_s2=0.2,
        )
        controller.confirm_entry = True
        controller.output_tray = True
        pose = np.eye(4)
        previous = 0.0

        def step(
            now: float,
            depth_mm: float,
            normal: float,
            x_mm: float,
            y_mm: float,
            lateral: float,
            moment: float,
        ) -> np.ndarray:
            nonlocal previous
            pose[:3, 3] = np.array([x_mm, y_mm, -depth_mm]) / 1000
            wrench = np.array([lateral, 0, normal, moment, 0, 0])
            controller.observe(pose, wrench, now)
            target = controller.command(pose, min(0.1, now - previous))
            previous = now
            return target

        step(1.624, -2.353, 6.98, 0, 0, 0, 0)
        step(4.489, -1.500, 11.79, -0.003, 1.024, 1.0, 0.2)
        step(4.598, -1.529, 9.72, 0.190, 0.975, 1.0, 0.2)
        self.assertEqual(controller.phase, "settle")
        step(4.693, -1.599, 5.03, 0.330, 0.984, 0.784, 0.167)
        step(4.799, -1.745, 1.11, 0.655, 0.669, 0.318, 0.084)
        step(4.882, -1.909, 0.22, 0.696, 0.566, 0.056, 0.002)
        step(4.951, -2.034, 0.20, 0.632, 0.615, 0.093, 0.004)
        step(5.054, -2.172, 0.18, 0.601, 0.716, 0.084, 0.005)
        held = step(5.149, -2.225, 0.15, 0.514, 0.747, 0.046, 0.007)
        np.testing.assert_allclose(held, pose)
        self.assertEqual(controller.events[-1]["rebound_kind"], "shallow_tray")
        angle = controller.theta
        step(5.234, -2.225, 0.18, 0.513, 0.775, 0.10, 0.01)
        for depth, normal, offset, lateral, moment in (
            (-1.80, 0.26, 0.459, 0.10, 0.01),
            (-2.097, 0.26, 1.10, 0.10, 0.01),
            (-2.097, 0.80, 0.459, 0.10, 0.01),
            (-2.097, 0.26, 0.459, 0.70, 0.01),
            (-2.097, 0.26, 0.459, 0.10, 0.06),
        ):
            with self.subTest(depth=depth, offset=offset, lateral=lateral):
                candidate = copy.deepcopy(controller)
                pose[:3, 3] = np.array([offset, 0.941, -depth]) / 1000
                wrench = np.array([lateral, 0, normal, moment, 0, 0])
                candidate.observe(pose, wrench, 5.366)
                self.assertEqual(candidate.phase, "entry")
                np.testing.assert_allclose(candidate.command(pose, 0.1), pose)

        step(5.366, -2.097, 0.26, 0.459, 0.941, 0.10, 0.01)
        self.assertEqual(controller.phase, "search")
        self.assertGreater(controller.theta, angle)
        resumed = copy.deepcopy(controller)
        resumed.observe(pose, np.array([0.1, 0, 0.26, 0.01, 0, 0]), 5.432)
        self.assertEqual(resumed.phase, "entry")
        held = step(5.614, -1.670, 5.39, 0.351, 0.974, 0.9, 0.2)
        np.testing.assert_allclose(held, pose)
        self.assertEqual(controller.phase, "entry")
        step(6.035, -1.425, 10.79, 0.375, 1.09, 1.0, 0.2)
        self.assertEqual(controller.phase, "entry")
        step(6.233, -1.619, 0.85, 0.678, 0.804, 0.2, 0.01)
        self.assertEqual(controller.phase, "search")
        self.assertFalse(controller.done)
        step(6.33, -0.70, 0.35, 0.721, 0.825, 0.2, 0.01)
        step(6.45, -0.50, 0.35, 0.721, 0.825, 0.2, 0.01)
        self.assertEqual(controller.phase, "settle")
        step(6.55, -0.25, 0.35, 0.721, 0.825, 0.2, 0.01)
        step(6.65, -0.01, 0.35, 0.721, 0.825, 0.2, 0.01)
        self.assertEqual(controller.phase, "insert")

    def test_loaded_deflection_does_not_trigger_entry_or_ratchet_surface(
        self,
    ) -> None:
        """Ignore shallow elastic compression under heavy load during search."""
        controller = self.vertical_controller(
            search_mode="heuristic",
            adaptive_surface_tracking=True,
            entry_hold_s=0.1,
            entry_timeout_s=0.7,
            entry_stall_timeout_s=0.35,
        )
        actual = np.eye(4)
        # Initial contact at 2.25 mm depth.
        actual[2, 3] = -0.00225
        controller.observe(actual, np.array([0, 0, 2.2, 0, 0, 0]), 0.0)
        self.assertEqual(controller.phase, "search")
        # Loaded spikes (6-16 N) deflect 0.15-0.36 mm into the lid.
        for step, (depth_mm, force_n) in enumerate(
            ((2.40, 8.5), (2.58, 12.4), (2.61, 16.0), (2.55, 9.8)), start=1
        ):
            actual[2, 3] = -depth_mm / 1000.0
            controller.observe(
                actual, np.array([0, 0, force_n, 0, 0, 0]), step * 0.1
            )
            self.assertEqual(controller.phase, "search")
            self.assertAlmostEqual(controller.search_surface, 0.00225)
        # Real hole pass unloads to 0.4 N at 2.39 mm (0.14 mm sink).
        actual[2, 3] = -0.00239
        controller.observe(actual, np.array([0, 0, 0.4, 0, 0, 0]), 0.5)
        self.assertEqual(controller.phase, "entry")
        self.assertEqual(
            controller.events[-1]["candidate_basis"], "sink_and_force_drop"
        )
        # Rejecting a loaded entry must not ratchet search_surface deeper.
        actual[2, 3] = -0.00265
        controller.observe(actual, np.array([0, 0, 8.3, 0, 0, 0]), 0.9)
        self.assertEqual(controller.phase, "search")
        self.assertAlmostEqual(controller.search_surface, 0.00225)

    def test_search_upward_rebound_under_contact_skips_false_entry(
        self,
    ) -> None:
        """Do not pause into entry while rebounding upward under contact."""
        controller = self.vertical_controller(
            search_mode="heuristic",
            adaptive_surface_tracking=True,
            entry_hold_s=0.1,
            entry_timeout_s=0.7,
        )
        actual = np.eye(4)
        actual[2, 3] = 0.000596
        controller.observe(actual, np.array([0, 0, 1.59, 0, 0, 0]), 0.0)
        self.assertEqual(controller.phase, "search")
        # Elastic compression under a force spike, then upward rebound.
        for now, depth_mm, normal in (
            (0.10, 0.16, 11.42),
            (0.20, 0.19, 8.84),
            (0.30, 0.13, 6.93),
            (0.40, -0.05, 3.45),
        ):
            actual[2, 3] = -depth_mm / 1000.0
            controller.observe(actual, np.array([0, 0, normal, 0, 0, 0]), now)
            self.assertEqual(controller.phase, "search")
        # A subsequent downward sink under normal force enters entry.
        actual[2, 3] = -0.00010
        controller.observe(actual, np.array([0, 0, 2.2, 0, 0, 0]), 0.50)
        self.assertEqual(controller.phase, "entry")

    def test_detector_rebound_can_resume_before_another_shallow_dip(
        self,
    ) -> None:
        """Replay USB 3 at the first feedback after the detector hold."""
        controller = self.vertical_controller(
            search_mode="heuristic",
            adaptive_surface_tracking=True,
            entry_hold_s=0.1,
            entry_timeout_s=0.7,
            pitch_m=0.0006,
            slide_speed_m_s=0.010,
            acceleration_m_s2=0.2,
        )
        controller.confirm_entry = True
        pose = np.eye(4)
        previous = 0.0

        def step(
            now: float,
            depth_mm: float,
            x_mm: float,
            y_mm: float,
            normal: float,
            lateral: float,
            moment: float,
        ) -> np.ndarray:
            nonlocal previous
            pose[:3, 3] = np.array([x_mm, y_mm, -depth_mm]) / 1000
            wrench = np.array([lateral, 0, normal, moment, 0, 0])
            controller.observe(pose, wrench, now)
            target = controller.command(pose, min(0.1, now - previous))
            previous = now
            return target

        step(2.164, -0.719, 0, 0, 1.51, 0, 0)
        controller.search_surface = -0.000249
        controller.theta = 4 * np.pi
        controller.offset = 2 * controller.c.pitch_m * controller.e1
        step(11.363, 0.625, 0.219, -0.983, 11.93, 1.19, 0.21)
        step(11.437, 0.717, 0.230, -0.941, 10.73, 1.42, 0.35)
        step(11.497, 0.701, 0.272, -0.804, 8.94, 1.32, 0.33)
        self.assertEqual(controller.phase, "settle")
        step(11.614, 0.665, 0.296, -0.777, 5.81, 1.29, 0.27)
        step(11.700, 0.253, 0.654, -0.243, 0.92, 0.36, 0.02)
        step(11.813, 0.019, 0.694, -0.228, 0.24, 0.29, 0.01)
        step(11.899, -0.123, 0.769, -0.256, 0.29, 0.32, 0.01)
        held = step(11.994, -0.172, 0.741, -0.335, 0.26, 0.23, 0.01)
        np.testing.assert_allclose(held, pose)
        self.assertEqual(
            controller.events[-1]["rebound_kind"], "loaded_detector"
        )
        angle = controller.theta
        for now, depth, offset, normal, lateral, moment in (
            (12.160, -0.041, 0.512, 0.23, 0.32, 0.01),
            (12.108, -0.041, 0.110, 0.23, 0.32, 0.01),
            (12.108, -0.041, 0.512, 0.80, 0.32, 0.01),
            (12.108, -0.041, 0.512, 0.23, 0.70, 0.01),
            (12.108, -0.041, 0.512, 0.23, 0.32, 0.06),
            (12.108, 0.010, 0.512, 0.23, 0.32, 0.01),
            (12.108, 0.900, 0.512, 0.23, 0.32, 0.01),
        ):
            with self.subTest(
                now=now,
                depth=depth,
                offset=offset,
                normal=normal,
                lateral=lateral,
                moment=moment,
            ):
                candidate = copy.deepcopy(controller)
                pose[:3, 3] = np.array([offset, -0.645, -depth]) / 1000
                wrench = np.array([lateral, 0, normal, moment, 0, 0])
                candidate.observe(pose, wrench, now)
                self.assertEqual(candidate.phase, "entry")
                np.testing.assert_allclose(candidate.command(pose, 0.1), pose)

        target = step(12.108, -0.041, 0.512, -0.645, 0.23, 0.32, 0.01)
        self.assertEqual(controller.phase, "search")
        self.assertAlmostEqual(
            controller.events[-1]["skipped_residual_dip_m"], 0.000131
        )
        self.assertGreater(controller.theta, angle)
        shift = np.linalg.norm(target[:2, 3] - held[:2, 3])
        self.assertGreater(shift, 0)
        self.assertLessEqual(shift, controller.c.pitch_m + 1e-12)
        self.assertAlmostEqual(controller.surface, -0.000719)
        self.assertAlmostEqual(controller.search_surface, -0.000172)
        held = step(12.188, -0.036, 0.506, -0.621, 0.26, 0.26, 0.01)
        self.assertEqual(controller.phase, "entry")
        np.testing.assert_allclose(held, pose)

    def test_detector_rebound_returns_to_stable_sliding_contact(self) -> None:
        """Replay a shallow dip that stalled with 0.202 mm of contact travel."""
        controller = self.vertical_controller(
            search_mode="heuristic",
            adaptive_surface_tracking=True,
            entry_hold_s=0.1,
            entry_timeout_s=0.7,
            pitch_m=0.0006,
            radius_m=0.0045,
        )
        controller.confirm_entry = True
        controller.fixed_detector_target = True
        actual = np.eye(4)
        actual[2, 3] = -0.002317
        contact = np.array([0.0, 0.0, 3.0, 0.0, 0.0, 0.0])
        controller.observe(actual, contact, 0.0)
        controller.command(actual, 0.08)
        controller.search_surface = 0.002438138
        theta = 20.564766
        controller.theta = theta
        controller.offset = 0.00196379 * (
            math.cos(theta) * controller.e1 + math.sin(theta) * controller.e2
        )
        for elapsed, depth, normal in (
            (0.10, 3.323, 5.141),
            (0.29, 3.277, 2.240),
        ):
            actual[2, 3] = -depth / 1000
            controller.observe(
                actual, np.array([2.5, 0, normal, 0.56, 0, 0]), elapsed
            )
        self.assertEqual(controller.phase, "settle")
        for elapsed, depth, normal, lateral, moment, x_mm, y_mm in (
            (0.067, 3.205, 1.574, 2.196, 0.468, 0.051, 0.987),
            (0.418, 3.425, 6.934, 2.518, 0.545, -0.067, 0.896),
            (0.590, 3.475, 9.224, 2.550, 0.531, -0.060, 0.862),
            (0.914, 2.813, 1.989, 1.760, 0.351, 0.604, 1.372),
            (1.033, 2.570, 2.119, 0.869, 0.141, 0.890, 1.812),
            (1.099, 2.548, 1.794, 0.704, 0.110, 0.938, 1.814),
        ):
            actual[:3, 3] = np.array([x_mm, y_mm, -depth]) / 1000
            wrench = np.array([lateral, 0, normal, moment, 0, 0])
            controller.observe(actual, wrench, 0.29 + elapsed)
            controller.command(actual, 0.08)

        actual[:3, 3] = [0.001022, 0.001845, -0.002519]
        wrench = np.array([0.644, 0, 2.457, 0.116, 0, 0])
        now = 0.29 + 1.181
        for case in (
            "loaded", "lateral", "moment", "depth", "drift", "stale",
            "tray", "deeper_dip", "same_spot", "limit",
        ):
            with self.subTest(case=case):
                blocked = copy.deepcopy(controller)
                measured = actual.copy()
                force = wrench.copy()
                if case == "loaded":
                    force[2] = 4.5
                elif case == "lateral":
                    force[0] = 1.5
                elif case == "moment":
                    force[3] = 0.5
                elif case == "depth":
                    measured[2, 3] = -0.00261
                elif case == "drift":
                    measured[0, 3] += 0.0002
                elif case == "tray":
                    blocked.output_tray = True
                elif case == "deeper_dip":
                    blocked._settle_samples[2]["advance_m"] = 0.0003
                elif case in ("same_spot", "limit"):
                    blocked._rebound_recovered = True
                    blocked._last_rebound_theta = theta - 1
                    blocked._last_rebound_xy = measured[:3, 3].copy()
                    blocked._last_rebound_xy[2] = 0
                    if case == "limit":
                        blocked._last_rebound_xy.fill(0)
                        blocked._rebound_count = 10
                blocked.observe(
                    measured, force, now + (0.1 if case == "stale" else 0)
                )
                self.assertEqual(blocked.phase, "search")
                self.assertFalse(blocked.done)
                expected_kind = (
                    "detector_surface"
                    if case == "limit"
                    else "settle_stalled"
                )
                self.assertEqual(
                    blocked.events[-1]["rebound_kind"], expected_kind
                )

        goal = controller.effective_target_depth()
        controller.observe(actual, wrench, now)
        self.assertEqual(controller.phase, "search")
        self.assertFalse(controller.done)
        event = controller.events[-1]
        self.assertEqual(event["rebound_kind"], "detector_surface")
        self.assertFalse(event["recovered_unloaded_rebound"])
        self.assertEqual(event["rebound_count"], 1)
        self.assertNotIn("maximum_rebounds", event)
        self.assertEqual(controller.theta, theta)
        self.assertEqual(controller.effective_target_depth(), goal)
        np.testing.assert_allclose(controller.command(actual, 0.08), actual)
        for _ in range(8):
            now += 0.08
            controller.observe(actual, contact, now)
            command = controller.command(actual, 0.08)
            step = np.linalg.norm(command[:3, 3] - actual[:3, 3])
            self.assertGreater(step, 0)
            self.assertLessEqual(step, controller.c.pitch_m + 1e-12)
            actual = command
        self.assertGreater(controller.theta, theta)

    def test_loaded_detector_rebound_resumes_and_bounds_repeats(self) -> None:
        """Replay USB 5's detector rim rebound and verify safety bounds."""
        for case in (
            "unloaded",
            "side_load",
            "moment",
            "positive_surface",
            "same_spot_repeat",
        ):
            with self.subTest(case=case):
                controller = self.vertical_controller(
                    search_mode="heuristic",
                    entry_hold_s=0.1,
                    entry_timeout_s=0.7,
                    pitch_m=0.0006,
                )
                controller.confirm_entry = True
                controller.output_tray = False
                shift_mm = 1.6 if case == "positive_surface" else 0.0
                actual = np.eye(4)

                def observe(
                    now: float,
                    depth_mm: float,
                    normal: float,
                    xy_mm: tuple[float, float] = (-0.53, 1.33),
                    lateral: float = 0.93,
                    moment: float = 0.20,
                ) -> None:
                    actual[0, 3] = xy_mm[0] / 1000.0
                    actual[1, 3] = xy_mm[1] / 1000.0
                    actual[2, 3] = -(depth_mm + shift_mm) / 1000.0
                    wrench = np.array([lateral, 0.0, normal, moment, 0.0, 0.0])
                    controller.observe(actual, wrench, now)

                observe(0.0, -0.596, 1.59, xy_mm=(0.0, 0.0), lateral=0.2)
                controller.search_surface = (-0.182 + shift_mm) / 1000.0
                controller.theta = 5.0
                observe(0.10, 0.634, 12.46, xy_mm=(-0.50, 1.11), lateral=1.25)
                observe(0.18, 0.786, 12.69, xy_mm=(-0.77, 0.94), lateral=1.45)
                observe(0.25, 0.794, 11.32, xy_mm=(-0.87, 0.95), lateral=1.58)
                self.assertEqual(controller.phase, "settle")
                observe(0.36, 0.720, 9.52, xy_mm=(-0.81, 0.99), lateral=1.86)
                observe(0.44, 0.664, 6.72, xy_mm=(-0.81, 1.01), lateral=1.81)
                observe(0.51, 0.546, 3.22, xy_mm=(-0.80, 1.07), lateral=1.67)
                observe(0.64, 0.209, 0.30, xy_mm=(-0.72, 1.25), lateral=1.12)
                observe(0.72, 0.039, 0.48, xy_mm=(-0.56, 1.33), lateral=1.07)
                self.assertEqual(controller.phase, "settle")
                observe(
                    0.83,
                    0.034,
                    0.89,
                    xy_mm=(-0.53, 1.33),
                    lateral=1.5 if case == "side_load" else 0.93,
                    moment=0.45 if case == "moment" else 0.20,
                )
                if case in ("side_load", "moment"):
                    self.assertEqual(controller.phase, "settle")
                    continue
                self.assertEqual(controller.phase, "search")
                self.assertEqual(
                    controller.events[-1]["rebound_kind"], "loaded_detector"
                )
                self.assertEqual(controller.events[-1]["rebound_count"], 1)
                self.assertAlmostEqual(
                    controller.surface, (-0.596 + shift_mm) / 1000.0
                )
                self.assertAlmostEqual(
                    controller.search_surface, (0.034 + shift_mm) / 1000.0
                )
                np.testing.assert_allclose(
                    controller.command(actual, 0.02), actual
                )
                if case == "same_spot_repeat":
                    # Repeating at the same theta/XY must not recover again.
                    observe(1.00, 0.90, 12.0, xy_mm=(-0.53, 1.33))
                    observe(1.12, 0.95, 11.5, xy_mm=(-0.53, 1.33))
                    self.assertEqual(controller.phase, "settle")
                    observe(1.22, 0.90, 9.0, xy_mm=(-0.53, 1.33))
                    observe(1.32, 0.10, 0.4, xy_mm=(-0.53, 1.33))
                    observe(1.42, 0.08, 0.5, xy_mm=(-0.53, 1.33))
                    self.assertEqual(controller.phase, "settle")
                    observe(1.90, 0.08, 0.5, xy_mm=(-0.53, 1.33))
                    self.assertEqual(controller.phase, "search")
                    self.assertEqual(
                        controller.events[-1]["rebound_kind"], "settle_stalled"
                    )

        # Distinct spiral locations recover without an arbitrary count cap.
        controller = self.vertical_controller(
            search_mode="heuristic",
            entry_hold_s=0.1,
            entry_timeout_s=0.7,
            pitch_m=0.0006,
        )
        controller.confirm_entry = True
        controller.output_tray = False
        actual = np.eye(4)
        controller.observe(
            actual, np.array([0.0, 0.0, 2.0, 0.0, 0.0, 0.0]), 0.0
        )
        for attempt in range(11):
            base_t = attempt * 2.0 + 0.1
            controller.theta = 5.0 + attempt * 2.0
            controller.search_surface = 0.0
            xy_mm = (attempt * 0.55, 0.0)
            for dt_s, depth_mm, normal in (
                (0.0, 0.95, 12.0),
                (0.12, 0.98, 11.0),
                (0.22, 0.90, 9.0),
                (0.32, 0.10, 0.4),
                (0.42, 0.08, 0.5),
            ):
                actual[0, 3] = xy_mm[0] / 1000.0
                actual[1, 3] = xy_mm[1] / 1000.0
                actual[2, 3] = -depth_mm / 1000.0
                controller.observe(
                    actual,
                    np.array([0.8, 0.0, normal, 0.15, 0.0, 0.0]),
                    base_t + dt_s,
                )
            self.assertEqual(controller.phase, "search")
            self.assertEqual(
                controller.events[-1]["rebound_count"], attempt + 1
            )

    def test_shallow_tray_rebound_resumes_at_distinct_spots_and_caps(
        self,
    ) -> None:
        """Replay dual tray rim rebounds, block same-spot repeat, and cap."""
        controller = self.vertical_controller(
            search_mode="heuristic",
            entry_hold_s=0.1,
            entry_timeout_s=0.7,
            pitch_m=0.0006,
        )
        controller.confirm_entry = True
        controller.output_tray = True
        actual = np.eye(4)

        def observe(
            now: float,
            depth_mm: float,
            normal: float,
            xy_mm: tuple[float, float],
            lateral: float = 0.25,
            moment: float = 0.02,
        ) -> None:
            actual[0, 3] = xy_mm[0] / 1000.0
            actual[1, 3] = xy_mm[1] / 1000.0
            actual[2, 3] = -depth_mm / 1000.0
            wrench = np.array([lateral, 0.0, normal, moment, 0.0, 0.0])
            controller.observe(actual, wrench, now)

        observe(0.0, -2.488, 2.5, (0.0, 0.0))
        controller.search_surface = -0.002061
        controller.theta = 17.5

        observe(0.10, -1.22, 15.0, (-0.82, 0.68), lateral=1.3, moment=0.25)
        observe(0.22, -1.212, 15.44, (-0.835, 0.687), lateral=1.4, moment=0.27)
        self.assertEqual(controller.phase, "settle")
        for dt_s, depth_mm, normal, xy_mm, lateral, moment in (
            (0.081, -1.213, 13.84, (-0.830, 0.682), 1.38, 0.277),
            (0.365, -1.566, 0.10, (-0.232, 0.109), 0.32, 0.029),
            (0.435, -1.769, 0.14, (-0.324, 0.104), 0.30, 0.019),
            (0.546, -1.938, 0.09, (-0.426, 0.146), 0.36, 0.023),
            (0.643, -1.979, 0.09, (-0.434, 0.206), 0.27, 0.020),
        ):
            observe(0.22 + dt_s, depth_mm, normal, xy_mm, lateral, moment)
        self.assertEqual(controller.phase, "search")
        self.assertEqual(controller.events[-1]["rebound_kind"], "shallow_tray")
        self.assertEqual(controller.events[-1]["rebound_count"], 1)

        controller.theta = 18.6
        observe(2.00, -1.014, 14.27, (-1.376, 0.780), lateral=1.5, moment=0.35)
        observe(2.12, -0.989, 13.83, (-1.350, 0.843), lateral=1.7, moment=0.40)
        self.assertEqual(controller.phase, "settle")
        for dt_s, depth_mm, normal, xy_mm, lateral, moment in (
            (0.101, -1.067, 9.70, (-1.246, 0.856), 1.92, 0.390),
            (0.389, -1.475, 0.18, (-0.505, 0.605), 0.35, 0.020),
            (0.468, -1.657, 0.14, (-0.536, 0.647), 0.431, 0.029),
            (0.593, -1.850, 0.15, (-0.700, 0.666), 0.32, 0.017),
            (0.651, -1.872, 0.11, (-0.751, 0.693), 0.27, 0.017),
        ):
            observe(2.12 + dt_s, depth_mm, normal, xy_mm, lateral, moment)
        self.assertEqual(controller.phase, "search")
        self.assertEqual(controller.events[-1]["rebound_kind"], "shallow_tray")
        self.assertEqual(controller.events[-1]["rebound_count"], 2)
        self.assertAlmostEqual(controller.surface, -0.002488)
        self.assertAlmostEqual(controller.search_surface, -0.001872)

        observe(3.50, -0.95, 13.5, (-0.751, 0.693), lateral=1.2, moment=0.25)
        observe(3.62, -0.95, 13.0, (-0.751, 0.693), lateral=1.1, moment=0.20)
        self.assertEqual(controller.phase, "settle")
        for dt_s, depth_mm, normal in (
            (0.10, -1.00, 10.0),
            (0.35, -1.70, 0.15),
            (0.45, -1.82, 0.12),
            (0.55, -1.83, 0.10),
        ):
            observe(3.62 + dt_s, depth_mm, normal, (-0.751, 0.693))
        self.assertEqual(controller.phase, "settle")
        observe(4.40, -1.83, 0.10, (-0.751, 0.693))
        self.assertEqual(controller.phase, "search")
        self.assertEqual(
            controller.events[-1]["rebound_kind"], "settle_stalled"
        )

        capped = self.vertical_controller(
            search_mode="heuristic",
            entry_hold_s=0.1,
            entry_timeout_s=0.7,
            pitch_m=0.0006,
        )
        capped.confirm_entry = True
        capped.output_tray = True
        pose = np.eye(4)
        pose[2, 3] = 0.0025
        capped.observe(pose, np.array([0.0, 0.0, 2.5, 0.0, 0.0, 0.0]), 0.0)
        for attempt in range(11):
            base_t = attempt * 2.0 + 0.1
            capped.theta = 5.0 + attempt * 2.0
            capped.search_surface = -0.0021
            xy_mm = (attempt * 0.55, 0.0)
            for dt_s, depth_mm, normal, lateral, moment in (
                (0.0, -1.10, 13.0, 1.3, 0.25),
                (0.12, -1.05, 12.5, 1.2, 0.22),
                (0.22, -1.10, 10.0, 1.0, 0.20),
                (0.42, -1.75, 0.15, 0.30, 0.02),
                (0.52, -1.92, 0.12, 0.25, 0.02),
                (0.60, -1.94, 0.10, 0.22, 0.02),
            ):
                pose[0, 3] = xy_mm[0] / 1000.0
                pose[1, 3] = xy_mm[1] / 1000.0
                pose[2, 3] = -depth_mm / 1000.0
                capped.observe(
                    pose,
                    np.array([lateral, 0.0, normal, moment, 0.0, 0.0]),
                    base_t + dt_s,
                )
            self.assertEqual(capped.phase, "search")
            self.assertEqual(capped.events[-1]["rebound_count"], attempt + 1)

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

    def test_fixed_detector_late_contact_requires_stopped_confirmation(
        self,
    ) -> None:
        """Replay USB 5 through the stop, then vary stationary feedback."""
        role = "source_arm"
        goal = np.eye(4)
        goal[2, 3] = -0.0105
        samples = (
            (0.000, -6.000, 0.000),
            (3.891, 4.483, 1.378),
            (3.956, 4.714, 1.576),
            (4.068, 5.167, 1.724),
            (4.169, 5.380, 1.782),
            (4.268, 5.851, 2.048),
            (4.366, 6.051, 1.976),
            (4.440, 6.317, 1.964),
            (4.558, 6.543, 2.185),
            (5.178, 8.586, 1.016),
            (5.263, 8.832, 0.711),
            (5.393, 9.134, 0.620),
            (5.475, 9.566, 0.564),
            (5.594, 9.978, 0.612),
            (5.674, 10.321, 0.615),
            (5.749, 10.572, 0.470),
            (5.852, 10.909, 0.458),
            (5.927, 11.100, 0.423),
        )
        for case in (
            "stable",
            "rebound",
            "too_deep",
            "outside_radius",
            "xy_drift",
            "force_limit",
        ):
            with self.subTest(case=case):
                motion = self._insertion_motion(role)
                motion.config["online_backend"]["insertion"] = {
                    "detector_tcp_target": {
                        "role": role,
                        "enabled": True,
                        "T_world_controller_tcp": goal.tolist(),
                    }
                }
                motion._fast_arm_pose = mock.Mock(
                    return_value=(None, np.zeros(7))
                )
                arm = motion.arms[role]
                arm.stop_force_position_move.return_value = 0
                arm.stop.return_value = 0
                readings = []
                for depth in [-6, *[sample[1] for sample in samples]]:
                    point = np.eye(4)
                    point[2, 3] = -depth / 1000
                    readings.append(point)
                for index in range(live_motion.ONLINE_ATTEMPTS):
                    point = np.eye(4)
                    point[2, 3] = -0.0117
                    if case == "rebound":
                        point[2, 3] = -0.0108
                    elif case == "too_deep":
                        point[2, 3] = -0.0126
                    elif case == "outside_radius":
                        point[0, 3] = 0.0046
                    elif case == "xy_drift":
                        point[0, 3] = 0.0006 * (index % 2)
                    readings.append(point)
                motion.world_tcp = mock.Mock(side_effect=readings)
                wrenches = [
                    np.array([0, 0, normal, 0, 0, 0])
                    for _, _, normal in samples
                ]
                wrenches[-2] = np.array([1.38, -0.97, 0.458, 0, -0.41, 0])
                wrenches[-1] = np.array([1.38, -0.93, 0.423, 0, -0.415, 0])
                if case == "force_limit":
                    wrenches[-1][2] = 25.1
                motion._world_wrench.side_effect = wrenches
                ticks = iter(sample[0] for sample in samples[1:])
                args = (
                    role,
                    goal,
                    np.array([0, 0, 1]),
                    0.0105,
                    bundle_slide.Settings(
                        radius_m=0.0045,
                        search_mode="heuristic",
                        entry_hold_s=0.1,
                        entry_timeout_s=0.7,
                    ),
                    0.006,
                )
                with mock.patch.object(live_motion.time, "monotonic") as clock:
                    clock.return_value = 0.0

                    def advance(duration: float) -> None:
                        clock.return_value = next(
                            ticks, clock.return_value + duration
                        )

                    motion.wait.side_effect = advance
                    if case == "stable":
                        result = motion.bundle_insert(*args)
                        stop = result["stop_confirmation"]
                        self.assertEqual(
                            stop["depth_reference"],
                            "fixed_detector_late_contact",
                        )
                        self.assertTrue(stop["target_z_confirmed"])
                        self.assertEqual(len(stop["samples"]), 3)
                        self.assertAlmostEqual(stop["target_z_m"], -0.0105)
                        self.assertAlmostEqual(
                            result["measured_insertion_m"], 0.0117
                        )
                        self.assertAlmostEqual(
                            result["surface_depth_m"], 0.004483
                        )
                        self.assertAlmostEqual(
                            result["contact_travel_m"], 0.007217
                        )
                    elif case == "force_limit":
                        with self.assertRaises(live_motion.InsertionForceLimit):
                            motion.bundle_insert(*args)
                    else:
                        with self.assertRaises(live_motion.InsertionDepthError):
                            motion.bundle_insert(*args)
                arm.stop_force_position_move.assert_called_once()
                self.assertEqual(
                    arm.force_position_move.call_count, len(samples) - 1
                )

    def test_tray_stops_after_contact_at_four_mm(self) -> None:
        """Replay USB 0 up to the stop, then simulate stable feedback."""
        role = "destination_arm"
        motion = self._insertion_motion(role)
        motion._fast_arm_pose = mock.Mock(return_value=(None, np.zeros(7)))
        arm = motion.arms[role]
        arm.stop_force_position_move.return_value = 0
        arm.stop.return_value = 0
        # Time, nominal depth in mm and vertical force delta in N.
        samples = [
            (0.000, -6.000, 0.000),
            (4.005, 4.051, 1.405),
            (4.089, 4.327, 1.625),
            (4.150, 4.567, 1.935),
            (4.239, 4.803, 2.207),
            (4.298, 4.992, 2.453),
            (4.394, 5.237, 2.601),
            (4.539, 5.702, 2.671),
            (4.620, 5.940, 2.848),
            (4.763, 6.404, 3.026),
            (5.115, 7.709, 12.124),
        ]
        poses = []
        for depth in [-6, *[s[1] for s in samples], 7.8, 7.7, 7.6]:
            pose = np.eye(4)
            pose[2, 3] = -depth / 1000
            poses.append(pose)
        motion.world_tcp = mock.Mock(side_effect=poses)
        motion._world_wrench.side_effect = [
            np.array([0, 0, force, 0, 0, 0]) for _, _, force in samples
        ]
        ticks = iter(s[0] for s in samples[1:])
        with mock.patch.object(live_motion.time, "monotonic") as clock:
            clock.return_value = 0.0

            def advance(duration: float) -> None:
                clock.return_value = next(ticks, clock.return_value + duration)

            motion.wait.side_effect = advance
            result = self._run_stopped_motion(motion, role)

        self.assertEqual(arm.force_position_move.call_count, len(samples) - 1)
        last = arm.force_position_move.call_args
        self.assertEqual(abs(last.kwargs["tool_z_force_n"]), 3.0)
        self.assertEqual(last.kwargs["z_speed_m_s"], 0.0025)
        stop = result["stop_confirmation"]
        self.assertAlmostEqual(stop["before_stop_inserted_m"], 0.007709)
        self.assertAlmostEqual(stop["target_z_m"], -0.0095)
        self.assertAlmostEqual(result["measured_insertion_m"], 0.0076)
        self.assertAlmostEqual(result["contact_travel_m"], 0.003549)
        self.assertTrue(stop["target_z_confirmed"])

    def test_tray_stops_on_first_contact_inside_z_band(self) -> None:
        """Stop at 7.529 mm and reject rebound or no contact travel."""
        role = "destination_arm"
        for final_mm, accepted in (
            (8.6, True),
            (8.0, True),
            (7.529, False),
            (7.49, False),
        ):
            with self.subTest(final_mm=final_mm):
                motion = self._insertion_motion(role)
                motion._fast_arm_pose = mock.Mock(
                    return_value=(None, np.zeros(7))
                )
                arm = motion.arms[role]
                arm.stop_force_position_move.return_value = 0
                arm.stop.return_value = 0
                poses = []
                for depth in (-6, -6, 7.529, *([final_mm] * 11)):
                    pose = np.eye(4)
                    pose[2, 3] = -depth / 1000
                    if depth >= 7.87:
                        pose[:2, 3] = [-0.001124, 0.002067]
                    poses.append(pose)
                motion.world_tcp = mock.Mock(side_effect=poses)
                motion._world_wrench.side_effect = [
                    np.array([0, 0, z, 0, 0, 0]) for z in (0, 2.312)
                ]
                if accepted:
                    result = self._run_stopped_motion(motion, role)
                    stop = result["stop_confirmation"]
                    self.assertTrue(stop["target_z_confirmed"])
                    self.assertAlmostEqual(
                        result["measured_insertion_m"], final_mm / 1000
                    )
                else:
                    with self.assertRaises(
                        live_motion.InsertionDepthError
                    ) as err:
                        self._run_stopped_motion(motion, role)
                    stop = err.exception.evidence
                    self.assertEqual(len(stop["samples"]), 11)
                self.assertAlmostEqual(stop["target_z_m"], -0.0095)
                self.assertAlmostEqual(stop["before_stop_inserted_m"], 0.007529)
                self.assertFalse(stop["direct_tray_entry"])
                self.assertEqual(stop["depth_reference"], "registered_mouth")
                self.assertEqual(arm.force_position_move.call_count, 1)
                arm.stop_force_position_move.assert_called_once()

    def test_tray_insert_buffers_past_lower_z_tolerance(self) -> None:
        """Keep descending under low load until arrival or physical bottom."""
        goal = np.eye(4)
        goal[2, 3] = -0.0095
        settings = bundle_slide.Settings(
            insertion_force_N=8.0,
            target_z_tolerance_m=0.003,
            arrival_m=0.0005,
            entry_stall_timeout_s=0.35,
            jam_timeout_s=6.0,
            progress_m=0.0001,
        )

        def make_controller(
            *, output_tray: bool = True, phase: str = "insert"
        ) -> bundle_slide.Controller:
            controller = bundle_slide.Controller(
                np.eye(4),
                goal,
                np.array([0.0, 0.0, 1.0]),
                0.0095,
                settings,
                0.0,
                native_force=True,
                confirm_entry=True,
                output_tray=output_tray,
            )
            controller.surface = 0.0
            controller.search_surface = 0.0
            controller.phase = phase
            controller.progress_depth = 0.0064
            controller.progress_at = 0.0
            return controller

        def pose_at(depth_mm: float) -> np.ndarray:
            pose = np.eye(4)
            pose[2, 3] = -depth_mm / 1000.0
            return pose

        def wrench_z(force_n: float) -> np.ndarray:
            return np.array([0.0, 0.0, force_n, 0.0, 0.0, 0.0])

        with self.subTest("low_load_descends_to_margin"):
            controller = make_controller()
            controller.observe(pose_at(6.502), wrench_z(3.0), 0.05)
            self.assertFalse(controller.done)
            controller.observe(pose_at(7.502), wrench_z(3.2), 0.15)
            self.assertFalse(controller.done)
            controller.observe(pose_at(8.000), wrench_z(3.3), 0.25)
            self.assertTrue(controller.done)

        with self.subTest("high_load_stops_immediately"):
            controller = make_controller()
            controller.observe(pose_at(6.502), wrench_z(3.0), 0.05)
            self.assertFalse(controller.done)
            controller.observe(pose_at(7.600), wrench_z(8.5), 0.10)
            self.assertTrue(controller.done)

        with self.subTest("low_load_stall_completes_cleanly"):
            controller = make_controller()
            controller.observe(pose_at(7.509), wrench_z(3.0), 0.05)
            self.assertFalse(controller.done)
            controller.observe(pose_at(7.509), wrench_z(3.0), 0.30)
            self.assertFalse(controller.done)
            controller.observe(pose_at(7.509), wrench_z(3.0), 0.41)
            self.assertTrue(controller.done)

        with self.subTest("detector_and_non_insert_unchanged"):
            detector = make_controller(output_tray=False, phase="insert")
            detector.observe(pose_at(6.502), wrench_z(3.0), 0.05)
            self.assertTrue(detector.done)
            tray_search = make_controller(output_tray=True, phase="search")
            tray_search.observe(pose_at(6.502), wrench_z(3.0), 0.05)
            self.assertTrue(tray_search.done)

        with self.subTest("rebound_after_margin_passes_stop_confirmation"):
            role = "destination_arm"
            motion = self._insertion_motion(role)
            motion._fast_arm_pose = mock.Mock(return_value=(None, np.zeros(7)))
            arm = motion.arms[role]
            arm.stop_force_position_move.return_value = 0
            arm.stop.return_value = 0
            samples = [
                (0.00, -6.0, 0.0),
                (0.50, 4.05, 1.5),
                (0.56, 4.35, 1.7),
                (0.62, 4.95, 1.9),
                (0.74, 5.20, 2.1),
                (0.80, 5.45, 2.3),
                (0.86, 5.70, 2.5),
                (1.00, 7.20, 2.8),
                (1.06, 7.509, 3.0),
                (1.25, 7.509, 3.0),
                (1.42, 7.509, 3.0),
            ]
            depths = [-6.0, *[s[1] for s in samples], 7.44, 7.44, 7.44]
            motion.world_tcp = mock.Mock(
                side_effect=[pose_at(d) for d in depths]
            )
            motion._world_wrench.side_effect = [
                wrench_z(force) for _, _, force in samples
            ]
            ticks = iter(s[0] for s in samples[1:])
            with mock.patch.object(live_motion.time, "monotonic") as clock:
                clock.return_value = 0.0

                def advance(duration: float) -> None:
                    clock.return_value = next(
                        ticks, clock.return_value + duration
                    )

                motion.wait.side_effect = advance
                result = motion.bundle_insert(
                    role,
                    goal,
                    np.array([0, 0, 1]),
                    0.0095,
                    settings,
                    0.006,
                )

            stop = result["stop_confirmation"]
            self.assertTrue(stop["target_z_confirmed"])
            self.assertAlmostEqual(stop["before_stop_inserted_m"], 0.007509)
            self.assertAlmostEqual(result["measured_insertion_m"], 0.00744)
            self.assertAlmostEqual(stop["trigger_normal_N"], 3.0)
            self.assertEqual(
                arm.force_position_move.call_count, len(samples) - 1
            )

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

    def _stopped_motion(
        self, role: str, readings_mm: list[float]
    ) -> live_motion.MotionController:
        """Replay an insertion with a 1 mm surface shift and stopped poses."""
        motion = self._insertion_motion(role)
        arm = motion.arms[role]
        arm.stop_force_position_move.return_value = 0
        arm.stop.return_value = 0
        motion._fast_arm_pose = mock.Mock(return_value=(None, np.zeros(7)))
        poses = []
        target_mm = 9.5 if role == "destination_arm" else 10.5
        for depth in (-6.0, -6.0, 1.0, target_mm, *readings_mm):
            pose = np.eye(4)
            pose[2, 3] = -depth * 0.001
            poses.append(pose)
        motion.world_tcp = mock.Mock(side_effect=poses)
        motion._world_wrench.side_effect = [np.zeros(6)] + [
            motion._force.return_value
        ] * 2
        return motion

    def _run_stopped_motion(
        self, motion: live_motion.MotionController, role: str
    ) -> dict[str, Any]:
        goal = np.eye(4)
        goal[2, 3] = -0.0095
        return motion.bundle_insert(
            role,
            goal,
            np.array([0, 0, 1]),
            0.0095,
            bundle_slide.Settings(),
            0.006,
        )

    def test_stop_recovers_transient_depth_without_more_moves(self) -> None:
        """Ignore a low first sample only after stable consecutive readings."""
        for role in live_motion.ROLES:
            with self.subTest(role=role):
                goal = 9.5 if role == "destination_arm" else 10.5
                readings = [goal - d for d in (2.1, 0.3, 0.4, 0.2)]
                motion = self._stopped_motion(role, readings)
                result = self._run_stopped_motion(motion, role)
                self.assertAlmostEqual(result["measured_insertion_m"], 0.0093)
                evidence = result["stop_confirmation"]
                self.assertAlmostEqual(
                    evidence["before_stop_inserted_m"], 0.0095
                )
                self.assertEqual(len(evidence["samples"]), 4)
                arm = motion.arms[role]
                self.assertEqual(arm.force_position_move.call_count, 2)
                arm.stop_force_position_move.assert_called_once()
                motion.stop.assert_not_called()
                json.dumps(result, allow_nan=False)

    def test_stopped_tray_uses_pose_without_reading_force(self) -> None:
        """Replay the stable tray depths recorded with 7–8 N residual load."""
        role = "destination_arm"
        motion = self._insertion_motion(role)
        arm = motion.arms[role]
        arm.stop_force_position_move.return_value = 0
        arm.stop.return_value = 0
        motion._fast_arm_pose = mock.Mock(return_value=(None, np.zeros(7)))
        poses = []
        for depth in (-6, -6, -2.551, 7.530, 7.557, 7.568, 7.555):
            pose = np.eye(4)
            pose[2, 3] = -depth / 1000
            poses.append(pose)
        motion.world_tcp = mock.Mock(side_effect=poses)
        motion._insertion_wrench = mock.Mock(
            side_effect=[
                np.zeros(6),
                motion._force.return_value,
                motion._force.return_value,
                AssertionError("Unexpected force read after stopping"),
            ]
        )
        result = self._run_stopped_motion(motion, role)
        self.assertEqual(result["outcome"], "reached")
        self.assertAlmostEqual(result["measured_insertion_m"], 0.007555)
        self.assertAlmostEqual(result["contact_travel_m"], 0.010106)
        self.assertTrue(result["stop_confirmation"]["target_z_confirmed"])
        arm.stop_force_position_move.assert_called_once()

    def test_stop_rejects_shallow_unstable_and_invalid_samples(self) -> None:
        """Keep the grasp when a reliable stopped depth is unavailable."""
        role = "destination_arm"
        for readings in (
            [7.49] * 11,
            [11.51] * 11,
            [9.6, 10.2] * 5 + [9.6],
            [10.0, math.nan],
        ):
            with self.subTest(readings=readings):
                motion = self._stopped_motion(role, readings)
                with self.assertRaises(live_motion.InsertionDepthError) as err:
                    self._run_stopped_motion(motion, role)
                evidence = err.exception.evidence
                self.assertAlmostEqual(evidence["required_insertion_m"], 0.0075)
                self.assertEqual(
                    len(evidence["samples"]), sum(map(math.isfinite, readings))
                )
                json.dumps(evidence, allow_nan=False)
                motion.stop.assert_called_once()
                motion.arms[role].stop_force_position_move.assert_called_once()

    def test_both_fixtures_accept_two_mm_stopped_z_error(self) -> None:
        """Use the same inclusive Z band independently of the XY tolerance."""
        for role in live_motion.ROLES:
            goal = 9.5 if role == "destination_arm" else 10.5
            for depth in (goal - 2, goal + 2):
                with self.subTest(role=role, depth=depth):
                    motion = self._stopped_motion(role, [depth] * 3)
                    result = self._run_stopped_motion(motion, role)
                    stop = result["stop_confirmation"]
                    self.assertTrue(stop["target_z_confirmed"])
                    self.assertAlmostEqual(stop["target_z_m"], -goal / 1000)
                    self.assertAlmostEqual(stop["target_z_tolerance_m"], 0.002)
                    self.assertAlmostEqual(stop["maximum_spread_m"], 0.0005)

    def test_tray_stop_beyond_spiral_requires_stable_entry(self) -> None:
        """Replay USB 0's last TCP and simulate the missing stopped samples."""
        role = "destination_arm"
        motion = self._insertion_motion(role)
        goal = np.eye(4)
        goal[2, 3] = -0.0095
        controller = bundle_slide.Controller(
            np.eye(4),
            goal,
            np.array([0, 0, 1]),
            0.0095,
            bundle_slide.Settings(),
            0.0,
            output_tray=True,
        )
        controller.phase = "insert"
        controller.surface = -0.001693
        controller.theta = 2 * math.pi
        before = np.eye(4)
        before[:3, 3] = [-0.007062, 0.001570, -0.007510]
        motion.world_tcp = mock.Mock(return_value=before)
        _, stop = motion._confirm_stopped_insertion(role, controller, before)
        self.assertTrue(stop["outside_search_radius"])
        self.assertTrue(stop["target_z_confirmed"])
        self.assertEqual(stop["search_radius_m"], 0.006)
        self.assertEqual(stop["stop_radius_m"], 0.008)
        self.assertEqual(len(stop["samples"]), 3)
        json.dumps(stop, allow_nan=False)

        with mock.patch.dict(vars(controller), {"direct_tray_entry": True}):
            direct_pose = np.eye(4)
            direct_pose[:3, 3] = [0.0, 0.00203, -0.00751]
            motion.world_tcp = mock.Mock(return_value=direct_pose)
            _, direct_stop = motion._confirm_stopped_insertion(
                role, controller, direct_pose
            )
            self.assertTrue(direct_stop["target_z_confirmed"])
            self.assertEqual(direct_stop["stop_radius_m"], 0.003)
            self.assertAlmostEqual(
                direct_stop["samples"][-1]["xy_radius_m"], 0.00203
            )

        for reason, x_mm, depth_mm, changes in (
            ("too far", [-8.1], 7.51, {}),
            ("drifting", [-7.06, -6.3], 7.51, {}),
            ("shallow", [-7.06], 7.49, {}),
            ("late contact", [-7.06], 7.51, {"surface": 0.007}),
            ("no search", [-7.06], 7.51, {"theta": 0.0}),
            ("direct", [-3.1], 7.51, {"direct_tray_entry": True}),
        ):
            with self.subTest(reason=reason), mock.patch.dict(
                vars(controller), changes
            ):
                readings = []
                for x in x_mm * 11:
                    sample = before.copy()
                    sample[0, 3] = x / 1000
                    sample[2, 3] = -depth_mm / 1000
                    readings.append(sample)
                motion.world_tcp = mock.Mock(side_effect=readings)
                with self.assertRaises(live_motion.InsertionDepthError) as err:
                    motion._confirm_stopped_insertion(role, controller, before)
                samples = err.exception.evidence["samples"]
                self.assertIn("xy_radius_m", samples[0])
        motion.arms[role].force_position_move.assert_not_called()

    def test_direct_output_entry_keeps_force_limit_priority(self) -> None:
        """Replay a late contact with low load and with the recorded trip."""
        role = "destination_arm"
        for force in (2.8, 25.579):
            with self.subTest(force=force):
                motion = self._insertion_motion(role)
                arm = motion.arms[role]
                arm.stop_force_position_move.return_value = 0
                arm.stop.return_value = 0
                motion._fast_arm_pose = mock.Mock(
                    return_value=(None, np.zeros(7))
                )
                motion.move = mock.Mock()
                samples = [
                    (-6.0, 0.0),
                    (5.321, 1.556),
                    (5.697, 1.753),
                    (6.036, 1.771),
                    (6.299, 1.856),
                    (6.762, 2.170),
                    (7.011, 2.097),
                    (7.294, 2.270),
                    (8.574, force),
                ]
                poses = []
                for depth in [-6.0, *[s[0] for s in samples], *([8.6] * 8)]:
                    pose = np.eye(4)
                    pose[2, 3] = -depth / 1000
                    poses.append(pose)
                motion.world_tcp = mock.Mock(side_effect=poses)
                motion._world_wrench.side_effect = [
                    np.array([0, 0, z, 0, 0, 0]) for _, z in samples
                ]
                with mock.patch.object(live_motion.time, "monotonic") as clock:
                    clock.return_value = 0.0
                    ticks = iter([
                        4.093, 4.168, 4.274, 4.378, 4.509, 4.577, 4.654, 4.90
                    ])

                    def next_frame(_duration: float) -> None:
                        clock.return_value = next(
                            ticks, clock.return_value + 0.1
                        )

                    motion.wait.side_effect = next_frame
                    goal = np.eye(4)
                    goal[2, 3] = -0.0095
                    args = (
                        role,
                        goal,
                        np.array([0, 0, 1]),
                        0.0095,
                        bundle_slide.Settings(
                            entry_hold_s=0.1, search_mode="heuristic"
                        ),
                        0.006,
                    )
                    if force > 25:
                        with self.assertRaises(
                            live_motion.InsertionForceLimit
                        ) as err:
                            motion.bundle_insert(*args)
                        result = err.exception.evidence
                    else:
                        result = motion.bundle_insert(*args)
                motion.move.assert_not_called()
                recorded = json.loads(json.dumps(result, allow_nan=False))
                self.assertIs(recorded["direct_tray_entry"], True)
                for call in arm.force_position_move.call_args_list:
                    self.assertEqual(abs(call.kwargs["tool_z_force_n"]), 3.0)
                if force > 25:
                    self.assertEqual(result["vertical_force_delta_N"], force)
                    arm.stop_force_position_move.assert_called_once()
                    motion.stop.assert_called_once()
                    arm.clear_trajectory.assert_called_once()
                    self.assertAlmostEqual(
                        result["trigger_contact_travel_m"], 0.003253
                    )
                else:
                    self.assertEqual(result["outcome"], "reached")
                    self.assertAlmostEqual(
                        result["measured_insertion_m"], 0.0086
                    )
                    self.assertAlmostEqual(result["contact_travel_m"], 0.003279)

    def test_stop_requires_grip_after_depth_confirmation(self) -> None:
        """A stable TCP cannot confirm placement if the gripper let go."""
        role = "destination_arm"
        motion = self._stopped_motion(role, [10.5] * 3)
        motion.arms[role].state.side_effect = [
            mock.Mock(gripper=15),
            mock.Mock(gripper=84),
        ]
        with self.assertRaisesRegex(
            RuntimeError, "Held jaw width changed"
        ) as err:
            self._run_stopped_motion(motion, role)
        self.assertNotIsInstance(err.exception, live_motion.InsertionError)
        motion.stop.assert_called_once()

    def _check_lip_stall(self, role: str) -> None:
        motion = self._insertion_motion(role)
        arm = motion.arms[role]
        arm.stop_force_position_move.return_value = 0
        arm.stop.return_value = 0
        arm.clear_trajectory.return_value = 0
        motion._fast_arm_pose = mock.Mock(return_value=(None, np.zeros(7)))
        wrench = motion._force.return_value
        motion._world_wrench = mock.Mock(
            side_effect=[np.zeros(6)] + [wrench] * 20
        )
        poses = []
        for z in (
            0.006,
            0.006,
            0.0,
            -0.001,
            -0.001,
            -0.001,
            -0.001,
            -0.001,
            -0.01,
            -0.01,
            -0.01,
            -0.01,
            -0.01,
        ):
            point = np.eye(4)
            point[2, 3] = z
            poses.append(point)
        poses[5][0, 3] = 0.0004
        motion.world_tcp = mock.Mock(side_effect=poses)
        goal = np.eye(4)
        goal[2, 3] = -0.01
        settings = bundle_slide.Settings(entry_hold_s=0.1, entry_timeout_s=0.7)
        with mock.patch.object(live_motion.time, "monotonic") as clock:
            clock.return_value = 0.0
            ticks = iter([0.05, 0.1, 0.22, 0.4, 1.0, 1.05, 1.1, 1.15, 1.2, 1.25])

            def next_frame(_duration: float) -> None:
                clock.return_value = next(ticks)

            motion.wait.side_effect = next_frame
            result = motion.bundle_insert(
                role, goal, np.array([0, 0, 1]), 0.01, settings, 0.006
            )
        self.assertEqual(result["outcome"], "reached")
        self.assertTrue(
            any(
                event.get("rebound_kind") == "settle_stalled"
                for event in result["events"]
            )
        )
        calls = arm.force_position_move.call_args_list
        self.assertEqual(
            [c.kwargs["xy_control_mode"] for c in calls[:6]],
            [3, 3, 3, 1, 1, 3],
        )
        for call in calls:
            self.assertEqual(abs(call.kwargs["tool_z_force_n"]), 3.0)
            self.assertAlmostEqual(call.args[0][2], 0.006)
        arm.stop_force_position_move.assert_called_once()
        arm.stop.assert_called_once()
        arm.clear_trajectory.assert_called_once()

    def test_spiral_restart_resets_probe_and_rebound_state(self) -> None:
        """Restarting the spiral restores probing and rebound recovery."""
        controller = self.vertical_controller(
            search_mode="heuristic",
            radius_m=0.0012,
            pitch_m=0.0006,
            entry_hold_s=0.10,
        )
        controller.confirm_entry = True
        controller.output_tray = True
        actual = np.eye(4)
        flat = np.array([0.0, 0.0, 3.0, 0.0, 0.0, 0.0])
        now = 0.0
        for step in range(100):
            now = step * 0.09
            controller.observe(actual, flat, now)
            actual = controller.command(actual, 0.09)
            if np.linalg.norm(actual[:2, 3]) >= 0.0012 - 1e-9:
                break
        else:
            self.fail("Spiral did not reach its outer radius")
        controller._probe_steps_used = controller.c.max_probe_steps
        controller._rebound_recovered = True
        controller._last_rebound_xy = np.array([0.001, 0.0, 0.0])
        controller._last_rebound_theta = controller.theta
        controller.observe(actual, flat, now + 0.09)
        controller.observe(actual, flat, now + 0.21)
        self.assertEqual(controller.phase, "search")
        self.assertEqual(controller.theta, 0.0)
        self.assertTrue(controller.events[-1]["search_cycle_restarted"])
        self.assertEqual(controller._probe_steps_used, 0)
        self.assertTrue(controller._can_recover_rebound(np.zeros(3)))
        self.assertTrue(controller._new_probe_region(np.zeros(3)))

    def test_bundle_insert_has_no_total_timeout(self) -> None:
        """Insertion continues past settings.timeout_s until seated."""
        role = "source_arm"
        motion = self._insertion_motion(role)
        arm = motion.arms[role]
        arm.stop_force_position_move.return_value = 0
        arm.stop.return_value = 0
        arm.clear_trajectory.return_value = 0
        motion._fast_arm_pose = mock.Mock(return_value=(None, np.zeros(7)))
        wrench = motion._force.return_value
        motion._world_wrench = mock.Mock(
            side_effect=[np.zeros(6)] + [wrench] * 20
        )
        poses = []
        for z in (0.006, 0.006, 0.0, 0.0, -0.01, -0.01, -0.01, -0.01, -0.01):
            point = np.eye(4)
            point[2, 3] = z
            poses.append(point)
        motion.world_tcp = mock.Mock(side_effect=poses)
        goal = np.eye(4)
        goal[2, 3] = -0.01
        settings = bundle_slide.Settings(timeout_s=1.0, entry_hold_s=0.1)
        with mock.patch.object(live_motion.time, "monotonic") as clock:
            clock.return_value = 0.0
            ticks = iter([5.0, 50.0, 250.0, 250.05, 250.1, 250.15, 250.2])

            def next_frame(_duration: float) -> None:
                clock.return_value = next(ticks)

            motion.wait.side_effect = next_frame
            result = motion.bundle_insert(
                role, goal, np.array([0, 0, 1]), 0.01, settings, 0.006
            )
        self.assertEqual(result["outcome"], "reached")
        self.assertGreater(result["elapsed_s"], settings.timeout_s)

    def test_bundle_insert_times_out_and_stops_force_mode(self) -> None:
        """Explicit timeout_s stops force control and raises timeout error."""
        role = "destination_arm"
        motion = self._insertion_motion(role)
        arm = motion.arms[role]
        arm.stop_force_position_move.return_value = 0
        arm.stop.return_value = 0
        arm.clear_trajectory.return_value = 0
        motion._fast_arm_pose = mock.Mock(return_value=(None, np.zeros(7)))
        wrench = motion._force.return_value
        motion._world_wrench = mock.Mock(
            side_effect=[np.zeros(6)] + [wrench] * 10
        )
        poses = []
        for z in (0.006, 0.006, 0.0, 0.0, 0.0):
            point = np.eye(4)
            point[2, 3] = z
            poses.append(point)
        motion.world_tcp = mock.Mock(side_effect=poses)
        goal = np.eye(4)
        goal[2, 3] = -0.01
        settings = bundle_slide.Settings(timeout_s=180.0, entry_hold_s=0.1)
        with self.assertRaisesRegex(ValueError, "timeout"):
            motion.bundle_insert(
                role,
                goal,
                np.array([0, 0, 1]),
                0.01,
                settings,
                0.006,
                timeout_s=0.0,
            )
        with self.assertRaisesRegex(ValueError, "timeout"):
            motion.bundle_insert(
                role,
                goal,
                np.array([0, 0, 1]),
                0.01,
                settings,
                0.006,
                timeout_s=True,
            )
        with mock.patch.object(live_motion.time, "monotonic") as clock:
            clock.return_value = 10.0
            ticks = iter([10.5, 36.0, 36.5])

            def next_frame(_duration: float) -> None:
                clock.return_value = next(ticks)

            motion.wait.side_effect = next_frame
            with self.assertRaises(live_motion.InsertionTimeout) as raised:
                motion.bundle_insert(
                    role,
                    goal,
                    np.array([0, 0, 1]),
                    0.01,
                    settings,
                    0.006,
                    timeout_s=25.0,
                )
        arm.stop_force_position_move.assert_called_once()
        self.assertGreaterEqual(arm.stop.call_count, 1)
        self.assertGreaterEqual(arm.clear_trajectory.call_count, 1)
        evidence = raised.exception.evidence
        self.assertTrue(evidence["output_retry_stopped"])
        self.assertAlmostEqual(evidence["timeout_s"], 25.0)
        self.assertGreaterEqual(evidence["elapsed_s"], 25.0)

    def test_execute_checked_plan_batches_blended_smoothed_waypoints(
        self,
    ) -> None:
        """Smoothed multi-waypoint plans queue blended move_joint calls."""
        motion = object.__new__(live_motion.MotionController)
        motion.settings = {
            "speed_percent": 10,
            "position_tolerance_m": 0.005,
            "rotation_tolerance_rad": 0.1,
            "settle_timeout_s": 5.0,
        }
        motion.config = {
            "arms": {
                role: {"T_world_real_base": np.eye(4).tolist()}
                for role in live_motion.ROLES
            },
            "online_backend": {
                "path_planning": {
                    "maximum_joint_step_rad": 0.01,
                    "maximum_joint_tracking_error_rad": 0.035,
                }
            },
        }
        source_arm = mock.Mock()
        source_arm.move_joint.return_value = 0
        dest_arm = mock.Mock()
        motion.arms = {
            "source_arm": source_arm,
            "destination_arm": dest_arm,
        }
        motion.check = mock.Mock()
        motion._inside = mock.Mock()
        motion.wait = mock.Mock()

        q0 = np.zeros(7)
        q1 = np.array([0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        q2 = np.array([0.10, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        joints = np.vstack([
            np.linspace(q0, q1, 6),
            np.linspace(q1, q2, 6)[1:],
        ])
        tcps = tuple(np.eye(4) for _ in range(len(joints)))
        plan = registered_motion.Plan(
            role="source_arm",
            method="direct",
            joints_rad=joints,
            tcp_targets=tcps,
            initial_joints_rad={"source_arm": q0, "destination_arm": q0},
            command_indices=(5, 10),
            original_command_count=10,
            collision_checks=11,
            smoothed=True,
        )
        motion.plan_start_states = mock.Mock(
            return_value={
                "source_arm": mock.Mock(joints=tuple(np.rad2deg(q0))),
                "destination_arm": mock.Mock(joints=tuple(np.rad2deg(q0))),
            }
        )
        motion._tracking_pose = mock.Mock(
            side_effect=lambda arm_role: (
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                q2 if arm_role == "source_arm" else q0,
            )
        )

        motion._execute_checked_plan(plan, time_scale=1.0)
        self.assertEqual(source_arm.move_joint.call_count, 2)
        first_call, second_call = source_arm.move_joint.call_args_list
        self.assertEqual(first_call.kwargs["connect"], 1)
        self.assertGreaterEqual(first_call.kwargs["blend_radius"], 5)
        self.assertEqual(second_call.kwargs["connect"], 0)
        self.assertEqual(second_call.kwargs["blend_radius"], 0)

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
                    controller.observe(point, wrench, 1.51)
                    self.assertEqual(controller.phase, "search")
                    self.assertEqual(
                        controller.events[-1]["rebound_kind"], "settle_stalled"
                    )
                    self.assertFalse(controller.done)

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

    def test_vertical_force_limit_before_control_never_lifts(self) -> None:
        """Stop without starting force control or issuing any motion."""
        role = "source_arm"
        for force in (-25.01, 25.01):
            with self.subTest(force=force):
                motion = self._insertion_motion(role)
                motion._fast_arm_pose = mock.Mock(
                    return_value=(None, np.zeros(7))
                )
                motion.move = mock.Mock()
                start = np.eye(4)
                start[2, 3] = 0.006
                motion.world_tcp = mock.Mock(return_value=start)
                motion._world_wrench.side_effect = [
                    np.array([0, 0, force, 0, 0, 0])
                ]
                with self.assertRaises(live_motion.InsertionForceLimit) as err:
                    self._run_stopped_motion(motion, role)
                evidence = err.exception.evidence
                self.assertEqual(evidence["vertical_force_delta_N"], force)
                self.assertAlmostEqual(
                    evidence["trigger_nominal_depth_m"], -0.006
                )
                self.assertEqual(evidence["sent_points"], 0)
                motion.arms[role].start_force_position_move.assert_not_called()
                motion.arms[role].force_position_move.assert_not_called()
                motion.arms[role].clear_trajectory.assert_called_once()
                motion.move.assert_not_called()
                motion.stop.assert_called_once()

    def test_legacy_lift_settings_only_supply_the_force_limit(self) -> None:
        """Preserve the configured force limit on existing workcells."""
        values = {"force_retract_threshold_N": 20, "force_retract_lift_m": 0.05}
        self.assertEqual(bundle_slide.Settings.load(values).force_limit_N, 20)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            bundle_slide.Settings.load(dict(values, force_limit_N=25))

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
                0.13,  # stopped
                0.18,  # first stopped pose
                0.20,
                0.22,
                0.23,  # elapsed_s
            ]
        )
        observed_dts: list[float] = []
        controller = mock.Mock()
        controller.phase = "search"
        controller.direct_tray_entry = False
        controller.fixed_detector_stop = False
        controller.output_tray = False
        controller.goal = np.eye(4)
        controller.goal[2, 3] = -0.010
        controller.axis = np.array([0, 0, 1])
        controller.effective_target_depth.return_value = 0.010
        controller.contact_travel.return_value = 0.010
        controller.done = False
        controller.surface = 0.0
        controller.depth = 0.010
        controller.c = bundle_slide.Settings()
        controller.inward.return_value = 0.010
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
        self.assertEqual(source.state_calls, 2)
        self.assertEqual(destination.state_calls, 0)
        self.assertGreaterEqual(source.pose_calls, 4)
        self.assertEqual(
            source.force_calls[0]["z_speed_m_s"], settings.normal_speed_m_s
        )
        self.assertIsNone(motion._bundle_active_role)

    def test_heuristic_spiral_advances_under_friction_lag_and_repeated_dips(
        self,
    ) -> None:
        """Keep sweeping under high lag, ripples, and stalled settles."""
        controller = self.vertical_controller(
            search_mode="heuristic",
            adaptive_surface_tracking=True,
            pitch_m=0.0006,
            radius_m=0.0045,
            slide_speed_m_s=0.014,
            acceleration_m_s2=0.2,
            max_lead_m=0.004,
            entry_drop_m=0.0008,
            pause_drop_m=0.0002,
            entry_hold_s=0.1,
            entry_timeout_s=0.7,
        )
        controller.confirm_entry = True
        pose = np.eye(4)
        pose[2, 3] = 0.002
        now = 0.0
        dt = 0.09
        controller.observe(pose, np.array([0.0, 0.0, 3.5, 0.0, 0.0, 0.0]), now)
        controller.command(pose, dt)

        # Lag > 2 * pitch_m (1.8 mm) plus periodic 0.3 mm ripples must still
        # sweep outward instead of freezing at 2 * pitch_m or chattering.
        lag_m = 0.0018
        for step in range(80):
            now += dt
            delta = controller.target[:2, 3] - pose[:2, 3]
            dist = float(np.linalg.norm(delta))
            if dist > lag_m:
                pose[:2, 3] = pose[:2, 3] + delta * ((dist - lag_m) / dist)
            pose[2, 3] = 0.002 - (0.0003 if step % 3 == 0 else 0.0)
            controller.observe(
                pose, np.array([0.5, 0.0, 3.2, 0.02, 0.0, 0.0]), now
            )
            controller.command(pose, dt)
        self.assertGreater(float(np.linalg.norm(controller.offset)), 0.002)

        # After rejecting a shallow dip, a genuine deep drop at the same spot
        # still triggers entry immediately.
        deep_check = copy.deepcopy(controller)
        deep_check._rejected_dip_xy = pose[:3, 3].copy()
        deep_check._rejected_dip_xy[2] = 0.0
        deep_pose = pose.copy()
        deep_pose[2, 3] = 0.002 - 0.0010
        deep_check.observe(
            deep_pose, np.array([0.5, 0.0, 3.2, 0.02, 0.0, 0.0]), now + dt
        )
        self.assertEqual(deep_check.phase, "entry")

        # After settle_stalled at an output tray (even while loaded), the same
        # XY and depth must not re-enter entry via sink or load_hold.
        for output_tray in (False, True):
            with self.subTest(output_tray=output_tray):
                stalled = self.vertical_controller(
                    search_mode="heuristic",
                    adaptive_surface_tracking=True,
                    pitch_m=0.0006,
                    radius_m=0.0045,
                    slide_speed_m_s=0.014,
                    acceleration_m_s2=0.2,
                    max_lead_m=0.004,
                    entry_drop_m=0.0008,
                    pause_drop_m=0.0002,
                    entry_hold_s=0.1,
                    entry_timeout_s=0.7,
                )
                stalled.confirm_entry = True
                stalled.output_tray = output_tray
                probe_pose = np.eye(4)
                probe_pose[2, 3] = 0.002
                timestamp = 0.0
                stalled.observe(
                    probe_pose,
                    np.array([0.0, 0.0, 3.5, 0.0, 0.0, 0.0]),
                    timestamp,
                )
                stalled.command(probe_pose, dt)
                probe_pose[:3, 3] = [0.001, 0.0, 0.0010]
                wrench = np.array(
                    [0.5, 0.0, 4.6 if output_tray else 3.2, 0.02, 0.0, 0.0]
                )
                rebounded = False
                for _ in range(30):
                    timestamp += dt
                    stalled.observe(probe_pose, wrench, timestamp)
                    stalled.command(probe_pose, dt)
                    if stalled.phase == "search" and any(
                        ev.get("rebound_kind") == "settle_stalled"
                        for ev in stalled.events
                    ):
                        rebounded = True
                        break
                self.assertTrue(rebounded)
                theta_before = stalled.theta
                for _ in range(3):
                    timestamp += dt
                    stalled.observe(probe_pose, wrench, timestamp)
                    stalled.command(probe_pose, dt)
                self.assertEqual(stalled.phase, "search")
                self.assertGreater(stalled.theta, theta_before)
                # Genuine deeper drop past entry_drop_m still enters entry.
                probe_pose[2, 3] = 0.0000
                stalled.observe(probe_pose, wrench, timestamp + dt)
                self.assertEqual(stalled.phase, "entry")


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
                self.assertTrue(plan.smoothed)
                self.assertLess(
                    len(plan.command_indices), len(dense.command_indices)
                )
                np.testing.assert_array_equal(
                    plan.joints_rad[[0, -1]], dense.joints_rad[[0, -1]]
                )
                self.assertEqual(
                    plan.command_indices[-1], len(plan.joints_rad) - 1
                )
                max_sample_step = float(
                    np.max(np.abs(np.diff(plan.joints_rad, axis=0)))
                )
                self.assertLessEqual(
                    max_sample_step,
                    self.config["online_backend"]["path_planning"][
                        "maximum_joint_step_rad"
                    ]
                    + 1e-6,
                )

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
                    fallback_approach.joints_rad[[0, -1]],
                    dense.joints_rad[[0, -1]],
                )
                self.assertFalse(
                    any(
                        np.array_equal(point, obstacle)
                        for point in fallback.joints_rad
                    )
                )
                self.assertFalse(
                    any(
                        np.array_equal(point, obstacle)
                        for point in fallback_approach.joints_rad
                    )
                )
                np.testing.assert_array_equal(
                    fallback.joints_rad[[0, -1]], dense.joints_rad[[0, -1]]
                )
                np.testing.assert_allclose(
                    planner.tcp(role), dense.tcp_targets[-1], atol=1e-12
                )

    def test_safe_blend_radius_bounds_corner_deviation(self) -> None:
        """Blend radius is large on collinear segments and bounded on sharp turns."""
        q0 = np.zeros(7)
        q1 = np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        q2_straight = np.array([0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        q2_turn = np.array([0.2, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual(
            live_motion._safe_blend_radius(q0, q1, q2_straight, 0.005), 30
        )
        turn_radius = live_motion._safe_blend_radius(q0, q1, q2_turn, 0.005)
        self.assertGreaterEqual(turn_radius, 5)
        self.assertLessEqual(turn_radius, 10)
        self.assertEqual(
            live_motion._safe_blend_radius(q0, q1, q2_turn, 0.001), 0
        )

    def test_smooth_direct_collapses_vertical_and_rotation_safely(
        self,
    ) -> None:
        """Collapse free-air vertical and yaw moves with collision checks."""
        planner = self.planner
        fixtures = {
            name: np.asarray(spec["T_world_fixture"])
            for name, spec in self.config["online_backend"]["scene"][
                "fixtures"
            ].items()
        }
        planner.update(
            live_scene.Observation(
                "synthetic:smooth-direct",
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
        states = self.states(parked=True)
        role = "source_arm"
        planner.synchronize(states)
        start_tcp = planner.tcp(role)

        vertical_target = start_tcp.copy()
        vertical_target[2, 3] -= 0.064
        rot_target = start_tcp.copy()
        rot_target[:3, :3] = (
            transform.Rotation.from_euler("z", 0.45).as_matrix()
            @ rot_target[:3, :3]
        )
        for label, target in (
            ("vertical", vertical_target),
            ("rotation", rot_target),
        ):
            with self.subTest(move=label):
                dense = planner.plan(
                    role, target, states, insertion=True, smooth_transit=False
                )
                direct = planner.plan(
                    role, target, states, insertion=True, smooth_direct=True
                )
                self.assertTrue(direct.smoothed)
                self.assertEqual(len(direct.command_indices), 1)
                self.assertLess(
                    len(direct.command_indices), len(dense.command_indices)
                )
                np.testing.assert_array_equal(
                    direct.joints_rad[[0, -1]], dense.joints_rad[[0, -1]]
                )

                obstacle = direct.joints_rad[1]
                validate = planner._valid

                def reject_shortcut(
                    arm: str, point: np.ndarray, **options: bool
                ) -> None:
                    if np.array_equal(point, obstacle):
                        raise ValueError("collision")
                    validate(arm, point, **options)

                with mock.patch.object(planner, "_valid", reject_shortcut):
                    fallback = planner.plan(
                        role,
                        target,
                        states,
                        insertion=True,
                        smooth_direct=True,
                    )
                self.assertFalse(
                    any(
                        np.array_equal(point, obstacle)
                        for point in fallback.joints_rad
                    )
                )
                np.testing.assert_array_equal(
                    fallback.joints_rad[[0, -1]], dense.joints_rad[[0, -1]]
                )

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

    def test_partial_output_withdrawal_lifts_before_recentering(self) -> None:
        """Replay a 5.51 mm insert with the USB still touching slot walls."""
        planner = registered_motion.RegisteredPlanner(self.config)
        role = "destination_arm"
        states = self.states(parked=True)
        initial = planner.synchronize(states)
        specs = self.config["online_backend"]["scene"]["fixtures"]
        fixtures = {
            name: live_scene.rigid(spec["T_world_fixture"])
            for name, spec in specs.items()
        }
        slot = fixtures["output"] @ live_scene.rigid(
            specs["output"]["slots"][0]["T_fixture_usb_target"]
        )
        usb = live_scene.Usb("usb_0", (0, 0), "detector", slot)
        scene = live_scene.Observation(
            "partial",
            time.time(),
            fixtures,
            {"output": {(0, 0): slot}},
            {"usb_0": usb},
            {},
        )
        target = np.eye(4)
        target[:3, :3] = [
            [-0.999963851, -0.008502770, -0.000016636],
            [-0.008502785, 0.999961081, 0.002353631],
            [-0.000003377, 0.002353687, -0.999997230],
        ]
        target[:3, 3] = slot[:3, 3] + [-0.00013, -0.000014, 0.02574]
        relative = np.linalg.inv(target) @ slot @ np.diag([-1, 1, -1, 1])
        stopped = target.copy()
        stopped[:3, :3] = [
            [-0.999974054, -0.007203587, -0.000018676],
            [-0.007203611, 0.999970693, 0.002592583],
            [0, 0.002592651, -0.999996639],
        ]
        stopped[:3, 3] += [0.000868, 0.000226, 0.003995]
        clear = target.copy()
        clear[2, 3] += 0.0155
        joints = planner._solve(role, stopped, initial[role])
        joints = planner._solve(role, stopped, joints)
        base = np.asarray(self.config["arms"][role]["T_world_real_base"])
        states[role] = dataclasses.replace(
            states[role],
            joints=tuple(np.rad2deg(joints)),
            tcp_pose=live_scene.pose_values(np.linalg.inv(base) @ stopped),
            gripper=28,
        )
        planner.update(scene, active="usb_0", held_role=role, relative=relative)
        with self.assertRaisesRegex(ValueError, "collision"):
            planner.plan(role, clear, states, insertion=True)
        plan = planner.plan(
            role, clear, states, insertion=True, output_retry=True
        )
        self.assertEqual(plan.method, "output_withdrawal")
        lift = np.asarray(plan.tcp_targets[:-1])
        self.assertTrue(np.all(np.diff(lift[:, 2, 3]) > 0))
        self.assertLessEqual(np.max(np.diff(lift[:, 2, 3])), 0.000501)
        self.assertLess(
            np.max(np.abs(lift[:, :2, 3] - lift[0, :2, 3])), 0.00015
        )
        self.assertAlmostEqual(lift[-1, 2, 3], clear[2, 3], places=5)
        planner._valid(role, plan.joints_rad[-1])
        blocked = dataclasses.replace(usb, identity="usb_1", location="output")
        scene.objects["usb_1"] = blocked
        with self.assertRaisesRegex(ValueError, "collision"):
            planner.plan(role, clear, states, insertion=True, output_retry=True)

    def test_output_vertical_retreat_lifts_10cm_off_center(self) -> None:
        """Lift 10 cm straight up when search drifted off the stale slot."""
        planner = registered_motion.RegisteredPlanner(self.config)
        role = "destination_arm"
        states = self.states(parked=True)
        initial = planner.synchronize(states)
        specs = self.config["online_backend"]["scene"]["fixtures"]
        fixtures = {
            name: live_scene.rigid(spec["T_world_fixture"])
            for name, spec in specs.items()
        }
        slot = fixtures["output"] @ live_scene.rigid(
            specs["output"]["slots"][0]["T_fixture_usb_target"]
        )
        usb = live_scene.Usb("usb_0", (0, 0), "detector", slot)
        scene = live_scene.Observation(
            "off_center",
            time.time(),
            fixtures,
            {"output": {(0, 0): slot}},
            {"usb_0": usb},
            {},
        )
        target = np.eye(4)
        target[:3, :3] = [
            [-0.999963851, -0.008502770, -0.000016636],
            [-0.008502785, 0.999961081, 0.002353631],
            [-0.000003377, 0.002353687, -0.999997230],
        ]
        target[:3, 3] = slot[:3, 3] + [-0.00013, -0.000014, 0.02574]
        relative = np.linalg.inv(target) @ slot @ np.diag([-1, 1, -1, 1])
        stopped = target.copy()
        # Shift 4 mm laterally so _output_lift refuses and direct collides.
        stopped[:3, 3] += [0.004, 0.001, 0.004]
        lifted = stopped.copy()
        lifted[2, 3] += 0.10
        joints = planner._solve(role, stopped, initial[role])
        joints = planner._solve(role, stopped, joints)
        base = np.asarray(self.config["arms"][role]["T_world_real_base"])
        states[role] = dataclasses.replace(
            states[role],
            joints=tuple(np.rad2deg(joints)),
            tcp_pose=live_scene.pose_values(np.linalg.inv(base) @ stopped),
            gripper=28,
        )
        planner.update(
            scene, active="usb_0", held_role=role, relative=relative
        )
        with self.assertRaisesRegex(ValueError, "collision"):
            planner.plan(role, lifted, states, insertion=True)
        plan = planner.plan(
            role, lifted, states, insertion=True, output_retry=True
        )
        self.assertEqual(plan.method, "output_vertical_retreat")
        points = np.asarray(plan.tcp_targets)
        self.assertTrue(np.all(np.diff(points[:, 2, 3]) >= -0.0001))
        self.assertAlmostEqual(points[-1, 2, 3], lifted[2, 3], places=4)
        self.assertLessEqual(
            np.max(np.linalg.norm(points[:, :2, 3] - stopped[:2, 3], axis=1)),
            0.002,
        )
        planner._valid(role, plan.joints_rad[-1])
        lateral = lifted.copy()
        lateral[0, 3] += 0.02
        with self.assertRaisesRegex(ValueError, "collision"):
            planner.plan(
                role, lateral, states, insertion=True, output_retry=True
            )
        scene.objects["usb_1"] = dataclasses.replace(
            usb, identity="usb_1", location="output"
        )
        with self.assertRaisesRegex(ValueError, "collision"):
            planner.plan(
                role, lifted, states, insertion=True, output_retry=True
            )

    def test_detector_stall_withdrawal_lifts_clear_of_detector_floor(
        self,
    ) -> None:
        """Lift vertically out of an over-inserted detector stall pose."""
        planner = registered_motion.RegisteredPlanner(self.config)
        role = "source_arm"
        states = self.states(parked=True)
        initial = planner.synchronize(states)
        specs = self.config["online_backend"]["scene"]["fixtures"]
        fixtures = {
            name: live_scene.rigid(spec["T_world_fixture"])
            for name, spec in specs.items()
        }
        det_usb = fixtures["detector"] @ live_scene.rigid(
            self.config["online_backend"]["T_detector_usb_target"]
        )
        usb = live_scene.Usb("usb_0", (0, 0), "source", det_usb)
        scene = live_scene.Observation(
            "detector_stall",
            time.time(),
            fixtures,
            {"source": {}, "output": {}},
            {"usb_0": usb},
            {},
        )
        target = det_usb.copy()
        target[:3, :3] = np.diag([1.0, -1.0, -1.0])
        target[:3, 3] = det_usb[:3, 3] + [0.0, 0.0, 0.011]
        relative = np.linalg.inv(target) @ det_usb
        stalled = target.copy()
        stalled[:3, 3] += [-0.0012, -0.0003, -0.0018]
        clear = target.copy()
        clear[2, 3] += 0.0165
        joints = planner._solve(role, stalled, initial[role])
        joints = planner._solve(role, stalled, joints)
        base = np.asarray(self.config["arms"][role]["T_world_real_base"])
        states[role] = dataclasses.replace(
            states[role],
            joints=tuple(np.rad2deg(joints)),
            tcp_pose=live_scene.pose_values(np.linalg.inv(base) @ stalled),
            gripper=28,
        )
        planner.update(scene, active="usb_0", held_role=role, relative=relative)
        with self.assertRaisesRegex(ValueError, "collision"):
            planner.plan(role, clear, states, insertion=True)
        plan = planner.plan(
            role, clear, states, insertion=True, detector_retry=True
        )
        self.assertEqual(plan.method, "detector_withdrawal")
        lift = np.asarray(plan.tcp_targets[:-1])
        self.assertTrue(np.all(np.diff(lift[:, 2, 3]) > 0))
        self.assertLessEqual(np.max(np.diff(lift[:, 2, 3])), 0.000501)
        self.assertLess(
            np.max(np.abs(lift[:, :2, 3] - lift[0, :2, 3])), 0.00015
        )
        self.assertAlmostEqual(lift[-1, 2, 3], clear[2, 3], places=5)
        planner._valid(role, plan.joints_rad[-1])
        blocked = dataclasses.replace(usb, identity="usb_1", location="detector")
        scene.objects["usb_1"] = blocked
        with self.assertRaisesRegex(ValueError, "collision"):
            planner.plan(
                role, clear, states, insertion=True, detector_retry=True
            )

    def test_output_withdrawal_rejects_new_or_deeper_contacts(self) -> None:
        """A wall that has cleared cannot become a contact again."""
        start = np.eye(4)
        for case in ("new", "deeper", "recontact", "lateral", "down"):
            with self.subTest(case=case):
                check = registered_motion._OutputWithdrawal(start, 0.0)
                check.check(start, {"wall": -0.0008})
                lifted = start.copy()
                lifted[2, 3] = 0.0005
                contacts = {} if case == "recontact" else {"wall": -0.0004}
                check.check(lifted, contacts)
                current = lifted.copy()
                current[2, 3] = 0 if case == "down" else 0.001
                if case == "lateral":
                    current[0, 3] = 0.0005
                contact = "other" if case == "new" else "wall"
                distance = -0.0005 if case == "deeper" else -0.0003
                with self.assertRaises(ValueError):
                    check.check(current, {contact: distance})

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

    def test_rm_plus_closed_empty_zero_uses_calibrated_closed_model(
        self,
    ) -> None:
        """Map closed-empty RM Plus zero feedback to the closed endpoint."""
        states = self.states(parked=True)
        role = "source_arm"
        states[role] = dataclasses.replace(
            states[role],
            gripper=0,
            gripper_source="rm_plus_state_info.pos[0]",
            gripper_motion_state=1,
        )
        self.planner.synchronize(states)
        fit = self.planner.online["arms"][role][
            "gripper_readback_calibration"
        ]
        drive = fit["drive_at_reading_84_rad"] + fit[
            "slope_rad_per_reading"
        ] * (fit["reading_range"][0] - 84)
        side = self.config["arms"][role]["model_arm"]
        for part, sign in registered_motion.fit_capture_replay.SIGNS.items():
            joint = self.planner.model.joint(f"{side}_{part}").id
            address = self.planner.model.jnt_qposadr[joint]
            self.assertAlmostEqual(
                self.planner.data.qpos[address], drive * sign
            )
        states[role] = dataclasses.replace(
            states[role],
            gripper=0,
            gripper_source="gripper_state.actpos",
            gripper_motion_state=None,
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

    def test_source_approach_keeps_j6_clear_of_the_upper_limit(self) -> None:
        """Replay the source approach that saturated J6 after wrist fitting."""
        planner = self.planner
        role = "source_arm"
        initial = np.deg2rad(
            [5.802, 41.393, 14.692, 10.600, -12.258, 127.996, -30.212]
        )
        target = np.array([
            [0.63575022, -0.77189327, -0.00156009, -0.27230272],
            [-0.77188978, -0.63575207, 0.00233947, 0.07629441],
            [-0.00279765, -0.00028311, -0.99999605, 0.19165295],
            [0.0, 0.0, 0.0, 1.0],
        ])
        arm = planner.online["arms"][role]
        limits = planner.limits[role].copy()
        with mock.patch.dict(
            arm,
            tcp_bounds_world_m=[[-0.58, -0.15, 0.0125], [0.16, 0.20, 0.27]],
        ):
            solution = planner._solve(
                role,
                target,
                initial,
                max_step_rad=registered_motion.IK_TRACKING_MAX_STEP_RAD,
            )
        np.testing.assert_array_equal(planner.limits[role], limits)
        self.assertGreaterEqual(
            limits[5, 1] - solution[5],
            registered_motion.SOURCE_J6_MARGIN_RAD - 1e-12,
        )
        self.assertLessEqual(
            np.max(np.abs(solution - initial)),
            registered_motion.IK_TRACKING_MAX_STEP_RAD,
        )
        planner.data.qpos[planner.q[role]] = solution
        mujoco.mj_kinematics(planner.model, planner.data)
        distance, angle = live_scene.errors(planner.tcp(role), target)
        self.assertLessEqual(
            distance, registered_motion.IK_POSITION_TOLERANCE_M
        )
        self.assertLessEqual(angle, registered_motion.IK_ROTATION_TOLERANCE_RAD)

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
        with self.assertRaisesRegex(
            live_motion.CheckedMotionError, "changed after planning"
        ):
            motion.execute_plan(plan)
        for arm in motion.arms.values():
            arm.move_joint.assert_not_called()
        motion.stop.assert_called_once()

    def test_replan_only_before_first_joint_command(self) -> None:
        """Replan from new readings without following the obsolete route."""
        role, inactive = live_motion.ROLES
        states = self.states()
        initial = self.planner.synchronize(states)
        target = self.planner.tcp(role).copy()
        for name, drift, repeat, expected_plans, moves in (
            (role, 0.010612, False, 2, 1),
            (role, 1.0, False, 2, 1),
            (role, 1.001, False, 1, 0),
            (inactive, 0.010612, False, 1, 0),
            (role, 0.010612, True, 11, 0),
            (role, 0.010612, True, 11, 1),
        ):
            with self.subTest(name=name, drift=drift, repeat=repeat):
                motion = object.__new__(live_motion.MotionController)
                motion.config = self.config
                motion.settings = self.config["online_backend"]["motion"]
                motion.check = mock.Mock()
                motion.stop = mock.Mock()
                motion._inside = mock.Mock()
                motion.arms = {arm: mock.Mock() for arm in states}
                for arm, state in states.items():
                    motion.arms[arm].state.return_value = state
                shifted = initial[name].copy()
                shifted[0] += drift
                changed = dataclasses.replace(
                    states[name], joints=tuple(np.rad2deg(shifted))
                )
                feedback = [states[name], changed]
                for index in range(1, expected_plans):
                    drift_again = repeat and (index < 10 or not moves)
                    feedback.append(changed)
                    feedback.append(states[name] if drift_again else changed)
                feedback.append(changed)
                motion.arms[name].state.side_effect = feedback
                move = motion.arms[role].move_joint
                move.return_value = 0
                backend = object.__new__(online_backend.OnlineBackend)
                backend.motion = motion
                backend.arms = motion.arms
                backend._record = mock.Mock()
                backend._parked = mock.Mock(return_value=True)
                backend._wait_wrist_stable = mock.Mock()
                backend.observation = mock.Mock(fixtures={})
                backend.planner = mock.Mock()
                backend.planner.plan.side_effect = [
                    registered_motion.Plan(
                        role,
                        np.array([start[role], start[role]]),
                        (target, target),
                        start,
                        2,
                        "synthetic",
                    )
                    for start in [initial] + [{**initial, name: shifted}] * 10
                ]
                if moves:
                    backend._move(role, target, insertion=True, time_scale=1)
                    np.testing.assert_allclose(
                        move.call_args.args[0], changed.joints
                    )
                else:
                    with self.assertRaises(live_motion.CheckedMotionError):
                        backend._move(
                            role, target, insertion=True, time_scale=1
                        )
                self.assertEqual(move.call_count, moves)
                self.assertEqual(
                    backend.planner.plan.call_count, expected_plans
                )
                if expected_plans > 1:
                    retry = backend.planner.plan.call_args
                    self.assertIs(retry.args[2][role], changed)
                    np.testing.assert_allclose(retry.args[1], target)
                    self.assertTrue(retry.kwargs["insertion"])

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
        self.assertTrue(to_detector.smoothed)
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


class WristVisualServoTests(unittest.TestCase):
    """Unit tests for same-frame wrist visual servo XY estimation."""

    @staticmethod
    def _camera_pose(tcp_world: np.ndarray) -> np.ndarray:
        """Construct a tilted wrist camera pose seeing USB and fixture."""
        z_cam = np.array([0.45, 0.0, -0.89], dtype=float)
        z_cam /= np.linalg.norm(z_cam)
        x_cam = np.array([0.0, -1.0, 0.0], dtype=float)
        y_cam = np.cross(z_cam, x_cam)
        y_cam /= np.linalg.norm(y_cam)
        world_camera = np.eye(4, dtype=float)
        world_camera[:3, 0] = x_cam
        world_camera[:3, 1] = y_cam
        world_camera[:3, 2] = z_cam
        world_camera[:3, 3] = tcp_world[:3, 3] + np.array(
            [-0.095, 0.0, 0.115], dtype=float
        )
        return world_camera

    @staticmethod
    def _render_frame(
        *,
        fixture: str,
        world_camera: np.ndarray,
        world_tcp: np.ndarray,
        tcp_usb: np.ndarray,
        true_usb_xy_shift_m: tuple[float, float],
        opening_world_m: np.ndarray,
        occupied_output_slot: bool = False,
        include_usb: bool = True,
    ) -> camera.Frame:
        """Render a pinhole-exact aligned RGB-D frame for visual servoing."""
        height, width = 480, 640
        fx = fy = 600.0
        cx, cy = 320.0, 240.0
        depth_scale_m = 0.001

        ys, xs = np.indices((height, width), dtype=float)
        rays_cam = np.stack(
            [(xs - cx) / fx, (ys - cy) / fy, np.ones_like(xs)], axis=-1
        )
        rays_world = rays_cam @ world_camera[:3, :3].T
        origin = world_camera[:3, 3]
        surface_z = float(opening_world_m[2])
        t_plane = (surface_z - origin[2]) / rays_world[..., 2]
        pts_world = origin + rays_world * t_plane[..., None]
        depth_m = t_plane.copy()

        dx = pts_world[..., 0] - float(opening_world_m[0])
        dy = pts_world[..., 1] - float(opening_world_m[1])
        if fixture == "detector":
            gray = np.full((height, width), 150, dtype=np.uint8)
            in_bezel = (np.abs(dx) <= 0.0065) & (np.abs(dy) <= 0.0055)
            gray[in_bezel] = 175
            in_open = (np.abs(dx) <= 0.0048) & (np.abs(dy) <= 0.0028)
            gray[in_open] = 22
        else:
            gray = np.full((height, width), 205, dtype=np.uint8)
            in_open = (np.abs(dx) <= 0.0044) & (np.abs(dy) <= 0.0026)
            gray[in_open] = 85
            if occupied_output_slot:
                depth_m[in_open] = np.maximum(0.05, depth_m[in_open] - 0.015)

        if include_usb:
            half_w, half_l, half_t = (
                wrist_visual_servo.DEFAULT_USB_HALF_EXTENTS_M
            )
            true_tcp = world_tcp.copy()
            true_tcp[0, 3] += true_usb_xy_shift_m[0]
            true_tcp[1, 3] += true_usb_xy_shift_m[1]
            x_front_world = float(
                (true_tcp @ np.array([-half_w, 0.0, 0.0, 1.0]))[0]
            )
            t_usb = (x_front_world - origin[0]) / rays_world[..., 0]
            usb_pts_world = origin + rays_world * t_usb[..., None]
            tcp_inv = np.linalg.inv(true_tcp)
            usb_pts_tcp = (
                usb_pts_world @ tcp_inv[:3, :3].T + tcp_inv[:3, 3]
            )
            usb_z_tcp = float(tcp_usb[2, 3])
            in_usb = (
                (t_usb > 0.05)
                & (t_usb < depth_m)
                & (np.abs(usb_pts_tcp[..., 1]) <= half_t)
                & (usb_pts_tcp[..., 2] >= usb_z_tcp - half_l)
                & (usb_pts_tcp[..., 2] <= usb_z_tcp + half_l)
            )
            gray[in_usb] = 105
            depth_m[in_usb] = t_usb[in_usb]

        color = np.stack([gray, gray, gray], axis=-1)
        depth = np.round(depth_m / depth_scale_m).astype(np.uint16)
        return camera.Frame(
            color=color,
            depth=depth,
            timestamp=1.0,
            color_intrinsics=(fx, fy, cx, cy),
            depth_scale_m=depth_scale_m,
            frame_id="servo-frame-1",
            depth_aligned_to_color=True,
        )

    def test_detector_estimate_cancels_hand_eye_translation_error(
        self,
    ) -> None:
        """Recover detector XY error even with a 5 mm hand-eye bias."""
        world_tcp = np.eye(4, dtype=float)
        world_tcp[:3, :3] = np.diag([1.0, -1.0, -1.0])
        world_tcp[:3, 3] = [0.010, -0.050, 0.104]
        tcp_usb = np.eye(4, dtype=float)
        tcp_usb[2, 3] = 0.011
        opening = np.array([0.010, -0.050, 0.034], dtype=float)
        true_camera = self._camera_pose(world_tcp)
        frame = self._render_frame(
            fixture="detector",
            world_camera=true_camera,
            world_tcp=world_tcp,
            tcp_usb=tcp_usb,
            true_usb_xy_shift_m=(0.0025, -0.0018),
            opening_world_m=opening,
        )
        biased_camera = true_camera.copy()
        biased_camera[:3, 3] += np.array([0.003, -0.002, 0.002])

        estimate = wrist_visual_servo.estimate_insertion_xy_error(
            frame,
            world_tcp,
            biased_camera,
            tcp_usb,
            opening,
            "detector",
        )
        np.testing.assert_allclose(
            estimate.delta_xy_world_m,
            [-0.0025, 0.0018],
            atol=0.0006,
        )
        self.assertGreaterEqual(
            estimate.usb_scanlines, wrist_visual_servo.MIN_USB_SCANLINES
        )

    def test_output_estimate_detects_empty_and_rejects_occupied_slot(
        self,
    ) -> None:
        """Estimate empty output slot offset and reject an occupied slot."""
        world_tcp = np.eye(4, dtype=float)
        world_tcp[:3, :3] = np.diag([1.0, -1.0, -1.0])
        world_tcp[:3, 3] = [0.080, 0.120, 0.085]
        tcp_usb = np.eye(4, dtype=float)
        tcp_usb[2, 3] = 0.0145
        opening = np.array([0.080, 0.120, 0.012], dtype=float)
        world_camera = self._camera_pose(world_tcp)

        empty_frame = self._render_frame(
            fixture="output",
            world_camera=world_camera,
            world_tcp=world_tcp,
            tcp_usb=tcp_usb,
            true_usb_xy_shift_m=(-0.0022, 0.0028),
            opening_world_m=opening,
        )
        estimate = wrist_visual_servo.estimate_insertion_xy_error(
            empty_frame,
            world_tcp,
            world_camera,
            tcp_usb,
            opening,
            "output",
        )
        np.testing.assert_allclose(
            estimate.delta_xy_world_m,
            [0.0022, -0.0028],
            atol=0.0006,
        )

        occupied_frame = self._render_frame(
            fixture="output",
            world_camera=world_camera,
            world_tcp=world_tcp,
            tcp_usb=tcp_usb,
            true_usb_xy_shift_m=(-0.0022, 0.0028),
            opening_world_m=opening,
            occupied_output_slot=True,
        )
        with self.assertRaisesRegex(ValueError, "Empty output slot"):
            wrist_visual_servo.estimate_insertion_xy_error(
                occupied_frame,
                world_tcp,
                world_camera,
                tcp_usb,
                opening,
                "output",
            )

    def test_visual_servo_rejects_excessive_offset_and_missing_features(
        self,
    ) -> None:
        """Reject out-of-bounds corrections, missing USB, and missing depth."""
        world_tcp = np.eye(4, dtype=float)
        world_tcp[:3, :3] = np.diag([1.0, -1.0, -1.0])
        world_tcp[:3, 3] = [0.010, -0.050, 0.104]
        tcp_usb = np.eye(4, dtype=float)
        tcp_usb[2, 3] = 0.011
        opening = np.array([0.010, -0.050, 0.034], dtype=float)
        world_camera = self._camera_pose(world_tcp)

        frame = self._render_frame(
            fixture="detector",
            world_camera=world_camera,
            world_tcp=world_tcp,
            tcp_usb=tcp_usb,
            true_usb_xy_shift_m=(0.0035, 0.0),
            opening_world_m=opening,
        )
        with self.assertRaisesRegex(ValueError, "exceeds"):
            wrist_visual_servo.estimate_insertion_xy_error(
                frame,
                world_tcp,
                world_camera,
                tcp_usb,
                opening,
                "detector",
                max_correction_m=0.002,
            )

        no_usb_frame = self._render_frame(
            fixture="detector",
            world_camera=world_camera,
            world_tcp=world_tcp,
            tcp_usb=tcp_usb,
            true_usb_xy_shift_m=(0.0, 0.0),
            opening_world_m=opening,
            include_usb=False,
        )
        with self.assertRaisesRegex(ValueError, "Held USB"):
            wrist_visual_servo.estimate_insertion_xy_error(
                no_usb_frame,
                world_tcp,
                world_camera,
                tcp_usb,
                opening,
                "detector",
            )

        no_depth_frame = dataclasses.replace(frame, depth=None)
        with self.assertRaisesRegex(ValueError, "aligned RGB-D"):
            wrist_visual_servo.estimate_insertion_xy_error(
                no_depth_frame,
                world_tcp,
                world_camera,
                tcp_usb,
                opening,
                "detector",
            )

    def test_output_estimate_tolerates_tray_lighting_gradient(self) -> None:
        """Detect an empty output slot under uneven white tray lighting."""
        world_tcp = np.eye(4, dtype=float)
        world_tcp[:3, :3] = np.diag([1.0, -1.0, -1.0])
        world_tcp[:3, 3] = [0.080, 0.120, 0.085]
        tcp_usb = np.eye(4, dtype=float)
        tcp_usb[2, 3] = 0.0145
        opening = np.array([0.080, 0.120, 0.012], dtype=float)
        world_camera = self._camera_pose(world_tcp)
        frame = self._render_frame(
            fixture="output",
            world_camera=world_camera,
            world_tcp=world_tcp,
            tcp_usb=tcp_usb,
            true_usb_xy_shift_m=(0.0015, -0.0012),
            opening_world_m=opening,
        )
        ramp = np.linspace(-26.0, 12.0, frame.color.shape[1], dtype=float)
        shaded = np.clip(
            frame.color.astype(float) + ramp[None, :, None], 0.0, 255.0
        ).astype(np.uint8)
        graded_frame = dataclasses.replace(frame, color=shaded)

        estimate = wrist_visual_servo.estimate_insertion_xy_error(
            graded_frame,
            world_tcp,
            world_camera,
            tcp_usb,
            opening,
            "output",
        )
        np.testing.assert_allclose(
            estimate.delta_xy_world_m,
            [-0.0015, 0.0012],
            atol=0.0006,
        )

    def test_exclude_held_usb_masks_usb_without_hiding_opening(self) -> None:
        """Mask projected held USB while preserving true opening detection."""
        world_tcp = np.eye(4, dtype=float)
        world_tcp[:3, :3] = np.diag([1.0, -1.0, -1.0])
        world_tcp[:3, 3] = [0.010, -0.050, 0.088]
        tcp_usb = np.eye(4, dtype=float)
        tcp_usb[2, 3] = 0.011
        opening = np.array([0.010, -0.050, 0.034], dtype=float)
        world_camera = self._camera_pose(world_tcp)
        frame = self._render_frame(
            fixture="detector",
            world_camera=world_camera,
            world_tcp=world_tcp,
            tcp_usb=tcp_usb,
            true_usb_xy_shift_m=(0.0022, -0.0015),
            opening_world_m=opening,
        )
        mask = wrist_visual_servo._held_usb_exclusion_mask(
            frame.color.shape[:2],
            frame.color_intrinsics,
            world_camera,
            world_tcp,
            tcp_usb,
            wrist_visual_servo.DEFAULT_USB_HALF_EXTENTS_M,
        )
        self.assertGreater(int(np.count_nonzero(mask)), 200)

        plain = wrist_visual_servo.estimate_insertion_xy_error(
            frame,
            world_tcp,
            world_camera,
            tcp_usb,
            opening,
            "detector",
            exclude_held_usb=False,
        )
        masked = wrist_visual_servo.estimate_insertion_xy_error(
            frame,
            world_tcp,
            world_camera,
            tcp_usb,
            opening,
            "detector",
            exclude_held_usb=True,
        )
        np.testing.assert_allclose(
            masked.delta_xy_world_m,
            [-0.0022, 0.0015],
            atol=0.0006,
        )
        np.testing.assert_allclose(
            masked.delta_xy_world_m,
            plain.delta_xy_world_m,
            atol=0.0003,
        )
        open_u = int(round(masked.opening_uv[0]))
        open_v = int(round(masked.opening_uv[1]))
        self.assertFalse(bool(mask[open_v, open_u]))

    @staticmethod
    def _render_pickup_frame(
        *,
        world_camera: np.ndarray,
        world_tcp: np.ndarray,
        surface_z: float,
        true_usb_xy_world_m: tuple[float, float],
        adjacent_usb_xy_world_m: tuple[float, float] | None = None,
        include_jaws: bool = True,
    ) -> camera.Frame:
        """Render pinhole-exact open gripper pads and standing USB(s)."""
        height, width = 480, 640
        fx = fy = 600.0
        cx, cy = 320.0, 240.0
        depth_scale_m = 0.001

        ys, xs = np.indices((height, width), dtype=float)
        rays_cam = np.stack(
            [(xs - cx) / fx, (ys - cy) / fy, np.ones_like(xs)], axis=-1
        )
        rays_world = rays_cam @ world_camera[:3, :3].T
        origin = world_camera[:3, 3]
        t_plane = (surface_z - origin[2]) / rays_world[..., 2]
        depth_m = t_plane.copy()
        gray = np.full((height, width), 210, dtype=np.uint8)

        def _paint_box(
            center_world: np.ndarray,
            half_xyz: tuple[float, float, float],
            shade: int,
        ) -> None:
            hx, hy, hz = half_xyz
            x_front = float(center_world[0]) - hx
            t_x = (x_front - origin[0]) / rays_world[..., 0]
            pts_x = origin + rays_world * t_x[..., None]
            hit_x = (
                (t_x > 0.07)
                & (t_x < depth_m)
                & (np.abs(pts_x[..., 1] - center_world[1]) <= hy)
                & (np.abs(pts_x[..., 2] - center_world[2]) <= hz)
            )
            depth_m[hit_x] = t_x[hit_x]
            gray[hit_x] = shade

            z_top = float(center_world[2]) + hz
            t_z = (z_top - origin[2]) / rays_world[..., 2]
            pts_z = origin + rays_world * t_z[..., None]
            hit_z = (
                (t_z > 0.07)
                & (t_z < depth_m)
                & (np.abs(pts_z[..., 0] - center_world[0]) <= hx)
                & (np.abs(pts_z[..., 1] - center_world[1]) <= hy)
            )
            depth_m[hit_z] = t_z[hit_z]
            gray[hit_z] = shade

        usb_z_mid = surface_z + 0.0175
        _paint_box(
            np.array(
                [true_usb_xy_world_m[0], true_usb_xy_world_m[1], usb_z_mid]
            ),
            (0.0058, 0.0022, 0.0065),
            110,
        )
        if adjacent_usb_xy_world_m is not None:
            _paint_box(
                np.array(
                    [
                        adjacent_usb_xy_world_m[0],
                        adjacent_usb_xy_world_m[1],
                        usb_z_mid,
                    ]
                ),
                (0.0058, 0.0022, 0.0065),
                110,
            )

        if include_jaws:
            pad_x = (
                float(world_tcp[0, 3]) - wrist_grasp.SOURCE_PAD_HALF_WIDTH_M
            )
            pad_z = float(world_tcp[2, 3]) - 0.005
            t_pad = (pad_x - origin[0]) / rays_world[..., 0]
            pts_pad = origin + rays_world * t_pad[..., None]
            dy_pad = pts_pad[..., 1] - float(world_tcp[1, 3])
            dz_pad = np.abs(pts_pad[..., 2] - pad_z)
            in_left = (dy_pad >= -0.015) & (dy_pad <= -0.007)
            in_right = (dy_pad >= 0.007) & (dy_pad <= 0.015)
            hit_pad = (
                (t_pad > 0.07)
                & (t_pad < depth_m)
                & (dz_pad <= 0.006)
                & (in_left | in_right)
            )
            depth_m[hit_pad] = t_pad[hit_pad]
            gray[hit_pad] = 30

        color = np.stack([gray, gray, gray], axis=-1)
        depth = np.round(depth_m / depth_scale_m).astype(np.uint16)
        return camera.Frame(
            color=color,
            depth=depth,
            timestamp=1.0,
            color_intrinsics=(fx, fy, cx, cy),
            depth_scale_m=depth_scale_m,
            frame_id="pickup-frame-1",
            depth_aligned_to_color=True,
        )

    def test_pickup_estimate_cancels_hand_eye_bias_and_ignores_adjacent(
        self,
    ) -> None:
        """Center open jaws on target USB despite hand-eye bias & neighbor."""
        world_tcp = np.eye(4, dtype=float)
        world_tcp[:3, :3] = np.diag([1.0, -1.0, -1.0])
        world_tcp[:3, 3] = [0.050, -0.020, 0.140]
        surface_z = 0.015
        predicted_usb = np.array([0.050, -0.020, surface_z + 0.020])
        true_camera = self._camera_pose(world_tcp)
        frame = self._render_pickup_frame(
            world_camera=true_camera,
            world_tcp=world_tcp,
            surface_z=surface_z,
            true_usb_xy_world_m=(0.0524, -0.0218),
            adjacent_usb_xy_world_m=(0.0524, 0.004),
        )
        biased_camera = true_camera.copy()
        biased_camera[:3, 3] += np.array([0.003, -0.002, 0.002])

        estimate = wrist_visual_servo.estimate_pickup_xy_error(
            frame,
            world_tcp,
            biased_camera,
            predicted_usb,
            surface_z,
        )
        np.testing.assert_allclose(
            estimate.delta_xy_world_m,
            [0.0024, -0.0018],
            atol=0.0008,
        )
        self.assertAlmostEqual(estimate.jaw_gap_m, 0.014, delta=0.0015)

        with self.assertRaisesRegex(ValueError, "exceeds"):
            wrist_visual_servo.estimate_pickup_xy_error(
                frame,
                world_tcp,
                true_camera,
                predicted_usb,
                surface_z,
                max_correction_m=0.0015,
            )

        no_jaw_frame = self._render_pickup_frame(
            world_camera=true_camera,
            world_tcp=world_tcp,
            surface_z=surface_z,
            true_usb_xy_world_m=(0.050, -0.020),
            include_jaws=False,
        )
        with self.assertRaisesRegex(ValueError, "gripper pads"):
            wrist_visual_servo.estimate_pickup_xy_error(
                no_jaw_frame,
                world_tcp,
                true_camera,
                predicted_usb,
                surface_z,
            )


class HoverSearchTests(unittest.TestCase):
    """Unit tests for non-scraping hover/peck insertion search."""

    @staticmethod
    def _controller(
        *,
        confirm_entry: bool = True,
        output_tray: bool = True,
        **overrides: Any,
    ) -> bundle_slide.Controller:
        goal = np.eye(4, dtype=float)
        goal[:3, :3] = np.diag([1.0, -1.0, -1.0])
        goal[:3, 3] = [0.10, 0.0, 0.036]
        start = goal.copy()
        start[2, 3] += 0.0095 + 0.006
        params = {
            "search_mode": "heuristic",
            "hover_search": True,
            "radius_m": 0.004,
            "pitch_m": 0.0006,
            "hover_clearance_m": 0.0025,
            "hover_step_m": 0.0007,
            "hover_lift_speed_m_s": 0.018,
            "hover_probe_force_N": 2.0,
            "hover_contact_hold_s": 0.05,
            "hover_probe_timeout_s": 0.8,
            "entry_drop_m": 0.0008,
            "target_z_tolerance_m": 0.002,
        }
        params.update(overrides)
        return bundle_slide.Controller(
            start,
            goal,
            np.array([0.0, 0.0, 1.0]),
            0.0095,
            bundle_slide.Settings.load(params),
            0.0,
            native_force=True,
            confirm_entry=confirm_entry,
            output_tray=output_tray,
        )

    @staticmethod
    def _pose_at(
        controller: bundle_slide.Controller,
        xy: np.ndarray,
        inward_m: float,
    ) -> np.ndarray:
        pose_m = controller.goal.copy()
        pose_m[:3, 3] = (
            controller.mouth + xy - controller.axis * float(inward_m)
        )
        return pose_m

    def test_hover_search_lifts_moves_in_air_probes_and_inserts(self) -> None:
        """Lift off tray before XY moves and switch to insert on drop-in."""
        controller = self._controller()
        now = 0.0
        zero_xy = np.zeros(3)
        surface = -0.001
        controller.observe(
            self._pose_at(controller, zero_xy, surface),
            np.array([0.0, 0.0, 1.5, 0.0, 0.0, 0.0]),
            now,
        )
        self.assertEqual(controller.phase, "hover_probe")
        now += 0.06
        controller.observe(
            self._pose_at(controller, zero_xy, surface),
            np.array([0.0, 0.0, 1.5, 0.0, 0.0, 0.0]),
            now,
        )
        self.assertEqual(controller.phase, "hover_lift")
        z_force, z_speed, xy_mode = controller.force_command(
            self._pose_at(controller, zero_xy, surface)[:3, 3]
        )
        self.assertLess(z_force, 0.0)
        self.assertAlmostEqual(z_speed, 0.018)
        self.assertEqual(xy_mode, 3)

        now += 0.15
        hover_depth = surface - 0.0026
        controller.observe(
            self._pose_at(controller, zero_xy, hover_depth),
            np.zeros(6),
            now,
        )
        self.assertEqual(controller.phase, "hover_move")
        first_xy = controller._hover_target_xy.copy()
        self.assertGreater(float(np.linalg.norm(first_xy)), 0.0004)
        hz_force, hz_speed, hxy_mode = controller.force_command(
            self._pose_at(controller, zero_xy, hover_depth)[:3, 3]
        )
        self.assertLess(hz_force, 0.0)
        self.assertLessEqual(hz_speed, 0.001)
        self.assertEqual(hxy_mode, 3)

        now += 0.1
        controller.observe(
            self._pose_at(controller, first_xy, hover_depth),
            np.zeros(6),
            now,
        )
        self.assertEqual(controller.phase, "hover_probe")
        pz_force, _, pxy_mode = controller.force_command(
            self._pose_at(controller, first_xy, hover_depth)[:3, 3]
        )
        self.assertAlmostEqual(pz_force, 2.0)
        self.assertEqual(pxy_mode, 3)

        now += 0.15
        controller.observe(
            self._pose_at(controller, first_xy, surface),
            np.array([0.0, 0.0, 1.5, 0.0, 0.0, 0.0]),
            now,
        )
        self.assertEqual(controller.phase, "hover_probe")
        now += 0.06
        controller.observe(
            self._pose_at(controller, first_xy, surface),
            np.array([0.0, 0.0, 1.5, 0.0, 0.0, 0.0]),
            now,
        )
        self.assertEqual(controller.phase, "hover_lift")

        now += 0.15
        controller.observe(
            self._pose_at(controller, first_xy, hover_depth),
            np.zeros(6),
            now,
        )
        self.assertEqual(controller.phase, "hover_move")
        second_xy = controller._hover_target_xy.copy()
        now += 0.1
        controller.observe(
            self._pose_at(controller, second_xy, hover_depth),
            np.zeros(6),
            now,
        )
        self.assertEqual(controller.phase, "hover_probe")
        now += 0.2
        controller.observe(
            self._pose_at(controller, second_xy, surface + 0.0012),
            np.array([0.0, 0.0, 0.4, 0.0, 0.0, 0.0]),
            now,
        )
        self.assertEqual(controller.phase, "settle")
        _, _, sxy_mode = controller.force_command(
            self._pose_at(controller, second_xy, surface + 0.0012)[:3, 3]
        )
        self.assertEqual(sxy_mode, 1)
        for step in (0.0020, 0.0032):
            now += 0.05
            controller.observe(
                self._pose_at(controller, second_xy, surface + step),
                np.array([0.0, 0.0, 0.5, 0.0, 0.0, 0.0]),
                now,
            )
        self.assertEqual(controller.phase, "insert")
        now += 0.3
        controller.observe(
            self._pose_at(controller, second_xy, 0.0093),
            np.array([0.0, 0.0, 2.0, 0.0, 0.0, 0.0]),
            now,
        )
        self.assertTrue(controller.done)

    def test_hover_unexpected_contact_and_unlimited_wrap(self) -> None:
        """Bounce to lift on mid-air brush and wrap sweeps indefinitely."""
        controller = self._controller(radius_m=0.0014, hover_step_m=0.0007)
        surface = -0.001
        hover_depth = surface - 0.0026
        now = 0.0
        controller.observe(
            self._pose_at(controller, np.zeros(3), surface),
            np.array([0.0, 0.0, 1.8, 0.0, 0.0, 0.0]),
            now,
        )
        now += 0.06
        controller.observe(
            self._pose_at(controller, np.zeros(3), surface),
            np.array([0.0, 0.0, 1.8, 0.0, 0.0, 0.0]),
            now,
        )
        now += 0.15
        controller.observe(
            self._pose_at(controller, np.zeros(3), hover_depth),
            np.zeros(6),
            now,
        )
        self.assertEqual(controller.phase, "hover_move")
        now += 0.05
        controller.observe(
            self._pose_at(controller, np.zeros(3), hover_depth),
            np.array([0.0, 0.0, 1.5, 0.0, 0.0, 0.0]),
            now,
        )
        self.assertEqual(controller.phase, "hover_lift")

        seen_cycles: set[int] = set()
        for _ in range(40):
            target = controller._next_hover_target()
            self.assertLessEqual(float(np.linalg.norm(target)), 0.0014 + 1e-9)
            seen_cycles.add(controller._search_cycle)
        self.assertGreaterEqual(len(seen_cycles), 2)

    def test_hover_settle_stall_recovers_to_lift_without_surface_drift(
        self,
    ) -> None:
        """Return to hover_lift on a false settle dip and keep surface."""
        controller = self._controller(entry_timeout_s=0.3)
        surface = -0.001
        hover_depth = surface - 0.0026
        now = 0.0
        controller.observe(
            self._pose_at(controller, np.zeros(3), surface),
            np.array([0.0, 0.0, 1.6, 0.0, 0.0, 0.0]),
            now,
        )
        now += 0.06
        controller.observe(
            self._pose_at(controller, np.zeros(3), surface),
            np.array([0.0, 0.0, 1.6, 0.0, 0.0, 0.0]),
            now,
        )
        now += 0.15
        controller.observe(
            self._pose_at(controller, np.zeros(3), hover_depth),
            np.zeros(6),
            now,
        )
        first_xy = controller._hover_target_xy.copy()
        now += 0.1
        controller.observe(
            self._pose_at(controller, first_xy, hover_depth),
            np.zeros(6),
            now,
        )
        now += 0.15
        controller.observe(
            self._pose_at(controller, first_xy, surface + 0.0010),
            np.array([0.0, 0.0, 0.5, 0.0, 0.0, 0.0]),
            now,
        )
        self.assertEqual(controller.phase, "settle")
        now += 0.4
        controller.observe(
            self._pose_at(controller, first_xy, surface + 0.0010),
            np.array([0.0, 0.0, 2.0, 0.0, 0.0, 0.0]),
            now,
        )
        self.assertEqual(controller.phase, "hover_lift")
        self.assertAlmostEqual(float(controller.search_surface), surface)

    def test_hover_settings_validation(self) -> None:
        """Reject invalid hover search parameters."""
        with self.assertRaisesRegex(ValueError, "hover_search"):
            bundle_slide.Settings.load({"hover_search": "yes"})
        with self.assertRaisesRegex(ValueError, "hover_clearance_m"):
            bundle_slide.Settings.load({"hover_clearance_m": 0.05})
        with self.assertRaisesRegex(ValueError, "hover_step_m"):
            bundle_slide.Settings.load(
                {"radius_m": 0.002, "hover_step_m": 0.005}
            )

    def test_hover_direct_accurate_insertion_never_lifts(self) -> None:
        """Never lift when direct insertion already enters the slot."""
        zero_xy = np.zeros(3)

        # 1. Light wall friction at +2.0 mm enters settle -> insert directly.
        ctrl_wall = self._controller()
        now = 0.0
        ctrl_wall.observe(
            self._pose_at(ctrl_wall, zero_xy, 0.0020),
            np.array([0.0, 0.0, 1.6, 0.0, 0.0, 0.0]),
            now,
        )
        self.assertEqual(ctrl_wall.phase, "settle")
        for depth in (0.0028, 0.0040):
            now += 0.05
            ctrl_wall.observe(
                self._pose_at(ctrl_wall, zero_xy, depth),
                np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
                now,
            )
        self.assertEqual(ctrl_wall.phase, "insert")
        now += 0.2
        ctrl_wall.observe(
            self._pose_at(ctrl_wall, zero_xy, 0.0092),
            np.array([0.0, 0.0, 2.5, 0.0, 0.0, 0.0]),
            now,
        )
        self.assertTrue(ctrl_wall.done)
        self.assertNotIn(
            "hover_lift", [ev["phase"] for ev in ctrl_wall.events]
        )

        # 2. Direct descent into seated buffer band (+7.0 mm) never lifts.
        ctrl_buf = self._controller(target_z_tolerance_m=0.003)
        ctrl_buf.observe(
            self._pose_at(ctrl_buf, zero_xy, 0.0070),
            np.array([0.0, 0.0, 2.5, 0.0, 0.0, 0.0]),
            0.0,
        )
        self.assertEqual(ctrl_buf.phase, "insert")
        ctrl_buf.observe(
            self._pose_at(ctrl_buf, zero_xy, 0.0082),
            np.array([0.0, 0.0, 2.5, 0.0, 0.0, 0.0]),
            0.1,
        )
        self.assertTrue(ctrl_buf.done)
        self.assertNotIn(
            "hover_lift", [ev["phase"] for ev in ctrl_buf.events]
        )

        # 3. Chamfer brush at -1.9 mm that keeps sinking enters slot directly.
        ctrl_chamfer = self._controller()
        ctrl_chamfer.observe(
            self._pose_at(ctrl_chamfer, zero_xy, -0.0019),
            np.array([0.0, 0.0, 1.4, 0.0, 0.0, 0.0]),
            0.0,
        )
        self.assertEqual(ctrl_chamfer.phase, "hover_probe")
        ctrl_chamfer.observe(
            self._pose_at(ctrl_chamfer, zero_xy, -0.0015),
            np.array([0.0, 0.0, 1.4, 0.0, 0.0, 0.0]),
            0.05,
        )
        self.assertEqual(ctrl_chamfer.phase, "hover_probe")
        ctrl_chamfer.observe(
            self._pose_at(ctrl_chamfer, zero_xy, -0.0010),
            np.array([0.0, 0.0, 1.2, 0.0, 0.0, 0.0]),
            0.10,
        )
        self.assertEqual(ctrl_chamfer.phase, "settle")
        self.assertNotIn(
            "hover_lift", [ev["phase"] for ev in ctrl_chamfer.events]
        )

    def test_visual_hint_continuous_search_shifts_center_and_exits_probe(
        self,
    ) -> None:
        """Steer continuous search toward hint while honoring guards."""
        controller = self._controller(
            hover_search=False,
            output_tray=False,
            radius_m=0.005,
        )
        # Ignored during approach.
        self.assertIsNone(
            controller.apply_visual_hint(
                np.array([0.002, -0.001]),
                self._pose_at(controller, np.zeros(3), -0.004)[:3, 3],
                0.0,
            )
        )
        # Contact surface and enter search.
        now = 0.1
        controller.observe(
            self._pose_at(controller, np.zeros(3), -0.0005),
            np.array([0.0, 0.0, 1.5, 0.0, 0.0, 0.0]),
            now,
        )
        self.assertEqual(controller.phase, "search")

        # Ignored if already sinking into the hole.
        self.assertIsNone(
            controller.apply_visual_hint(
                np.array([0.002, 0.0]),
                self._pose_at(controller, np.zeros(3), 0.0010)[:3, 3],
                now,
            )
        )

        # Valid hint shifts center, clamps inside radius_m, resets spiral.
        controller.theta = 4.0
        event = controller.apply_visual_hint(
            np.array([0.008, 0.0]),
            self._pose_at(controller, np.zeros(3), -0.0005)[:3, 3],
            now,
        )
        self.assertIsNotNone(event)
        self.assertEqual(controller.visual_hint_count, 1)
        self.assertAlmostEqual(controller.theta, 0.0)
        center_xy = controller.lateral(controller.center - controller.mouth)
        np.testing.assert_allclose(center_xy, [0.005, 0.0, 0.0], atol=1e-7)

        # Respects cooldown before applying another hint.
        self.assertIsNone(
            controller.apply_visual_hint(
                np.array([-0.004, 0.0]),
                self._pose_at(controller, np.zeros(3), -0.0005)[:3, 3],
                now + 0.1,
            )
        )

        # In probe phase, a valid hint after cooldown transitions to search.
        controller.phase = "probe"
        event2 = controller.apply_visual_hint(
            np.array([-0.002, 0.0015]),
            self._pose_at(controller, np.zeros(3), -0.0005)[:3, 3],
            now + 0.6,
        )
        self.assertIsNotNone(event2)
        self.assertEqual(controller.phase, "search")
        self.assertEqual(controller.visual_hint_count, 2)
        self.assertTrue(
            any(
                ev.get("reason") == "visual_hint" for ev in controller.events
            )
        )

        # Ignored once in insert phase.
        controller.phase = "insert"
        self.assertIsNone(
            controller.apply_visual_hint(
                np.array([0.002, 0.0]),
                self._pose_at(controller, np.zeros(3), 0.003)[:3, 3],
                now + 2.0,
            )
        )

    def test_visual_hint_hover_search_redirects_and_queues_next_target(
        self,
    ) -> None:
        """Queue hint during hover_lift and redirect immediately in move."""
        controller = self._controller(radius_m=0.006, hover_clearance_m=0.004)
        now = 0.0
        surface = -0.0005
        controller.observe(
            self._pose_at(controller, np.zeros(3), surface),
            np.array([0.0, 0.0, 1.5, 0.0, 0.0, 0.0]),
            now,
        )
        now += 0.25
        controller.observe(
            self._pose_at(controller, np.zeros(3), surface),
            np.array([0.0, 0.0, 1.5, 0.0, 0.0, 0.0]),
            now,
        )
        self.assertEqual(controller.phase, "hover_lift")
        hover_depth = surface - 0.004

        # Hint during hover_lift queues the target and keeps search_surface.
        ev1 = controller.apply_visual_hint(
            np.array([0.0025, -0.0015]),
            self._pose_at(controller, np.zeros(3), hover_depth)[:3, 3],
            now + 0.05,
        )
        self.assertIsNotNone(ev1)
        self.assertAlmostEqual(float(controller.search_surface), surface)
        next_target = controller._next_hover_target()
        np.testing.assert_allclose(
            next_target, [0.0025, -0.0015, 0.0], atol=1e-7
        )
        # Subsequent hover target spirals around shifted center.
        spiral_target = controller._next_hover_target()
        self.assertGreater(
            float(np.linalg.norm(spiral_target - next_target)), 0.0005
        )

        # During hover_move, hint updates _hover_target_xy directly.
        controller.phase = "hover_move"
        ev2 = controller.apply_visual_hint(
            np.array([-0.0015, 0.0020]),
            self._pose_at(controller, np.zeros(3), hover_depth)[:3, 3],
            now + 0.6,
        )
        self.assertIsNotNone(ev2)
        np.testing.assert_allclose(
            controller._hover_target_xy,
            [-0.0015, 0.0020, 0.0],
            atol=1e-7,
        )
        self.assertIsNone(controller._visual_hint_xy)


if __name__ == "__main__":
    unittest.main()
