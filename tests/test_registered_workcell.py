"""Regress moved-tray registration and measured-state path refusal."""

from __future__ import annotations

import copy
import dataclasses
import json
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

    def vertical_controller(self) -> bundle_slide.Controller:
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
            bundle_slide.Settings(),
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
                }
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


if __name__ == "__main__":
    unittest.main()
