"""Regress partial CAD occupancy, sparse empty refusal and read-only capture."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from sim2real import cad_pointcloud
from sim2real import camera
from sim2real import live_scene
from sim2real import real_runtime
from sim2real import realman
from sim2real import scene_calibrated
from sim2real import scene_registration


class PartialCloudTest(unittest.TestCase):
    """Verify partial positive evidence without granting an object pose."""

    @classmethod
    def setUpClass(cls) -> None:
        """Load the actual immutable USB CAD once."""
        cls.matcher = cad_pointcloud.UsbOccupancyMatcher(
            cad_pointcloud.configuration()
        )
        cls.origin = np.array([0.05, 0.3, 0.2])
        cls.bounds = np.array(
            [[-0.0061, 0.004, -0.0023], [0.0061, 0.0195, 0.0023]]
        )

    def cloud(self) -> np.ndarray:
        """Generate repeatable partial depth on the real visible housing."""
        surface = self.matcher.visible_surface(self.origin, self.bounds)
        rng = np.random.default_rng(11)
        chosen = rng.choice(len(surface), 300, replace=False)
        return surface[chosen] + rng.normal(0, 0.00015, (300, 3))

    def test_partial_depth_matches_cad_without_claiming_pose(self) -> None:
        """Retain occupancy when fewer than 90 percent of rays return depth."""
        observed = self.cloud() + [0.0008, -0.0006, 0.0005]
        result = self.matcher.match(observed, self.origin, self.bounds, 550)
        self.assertGreater(result.inliers.sum(), 250)
        self.assertGreater(result.evidence["model_coverage"], 0.5)
        self.assertFalse(result.evidence["pose_measured"])

    def test_displaced_geometry_is_not_registered_back_into_the_slot(
        self,
    ) -> None:
        """Reject a cloud outside the bounded target neighborhood."""
        with self.assertRaises(ValueError):
            self.matcher.match(
                self.cloud() + [0.04, 0, 0],
                self.origin,
                self.bounds,
                550,
            )

    def test_match_stays_within_the_existing_ten_mm_pose_prior(self) -> None:
        """Recover measured depth behind the narrow nominal surface window."""
        observed = self.cloud() + [0.001, -0.002, -0.007]
        result = self.matcher.match(observed, self.origin, self.bounds, 550)
        self.assertGreater(result.inliers.sum(), 250)
        self.assertLessEqual(
            result.evidence["alignment_translation_norm_m"], 0.01
        )
        self.assertFalse(result.evidence["pose_measured"])

    def test_compact_patch_does_not_prove_usb_occupancy(self) -> None:
        """Reject many points concentrated on a tiny portion of the CAD."""
        rng = np.random.default_rng(4)
        patch = [0, 0.0195, 0] + rng.normal(0, 0.0001, (300, 3))
        with self.assertRaises(ValueError):
            self.matcher.match(patch, self.origin, self.bounds, 550)

    def test_sparse_nonfinite_and_small_footprint_clouds_are_rejected(
        self,
    ) -> None:
        """Keep count, spatial image support and finite-data requirements."""
        for cloud, pixels in (
            (np.empty((0, 3)), 550),
            (self.cloud()[:20], 550),
            (np.full((300, 3), np.nan), 550),
            (self.cloud(), 3000),
        ):
            with self.subTest(points=len(cloud), pixels=pixels):
                with self.assertRaises(ValueError):
                    self.matcher.match(cloud, self.origin, self.bounds, pixels)

    def test_wrong_cad_hash_is_rejected(self) -> None:
        """Bind occupancy to the delivered CAD rather than an arbitrary mesh."""
        spec = cad_pointcloud.configuration()
        spec["mesh_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "hash differs"):
            cad_pointcloud.UsbOccupancyMatcher(spec)

    def test_wrist_occlusion_threshold_does_not_weaken_scene_matching(
        self,
    ) -> None:
        """Permit the documented wrist threshold through its explicit mode."""
        spec = cad_pointcloud.configuration()
        spec["minimum_inlier_fraction"] = 0.6
        with self.assertRaisesRegex(ValueError, "minimum_inlier_fraction"):
            cad_pointcloud.validate_settings(spec)
        cad_pointcloud.validate_settings(spec, wrist_occlusion=True)

    def test_field_calibrated_translation_bound_is_enforced(self) -> None:
        """Allow the measured depth offset while rejecting further expansion."""
        spec = cad_pointcloud.configuration()
        spec["maximum_translation_m"] = cad_pointcloud.MAXIMUM_TRANSLATION_M
        cad_pointcloud.validate_settings(spec)
        spec["maximum_translation_m"] += 0.0001
        with self.assertRaisesRegex(ValueError, "maximum_translation_m"):
            cad_pointcloud.validate_settings(spec)


class DepthDecisionTest(unittest.TestCase):
    """Protect dense empty evidence and the selected partial-positive path."""

    def source(self) -> scene_calibrated.CalibratedSceneSource:
        """Build a simple ray volume for branch-level observation regression."""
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
        source._volumes = {
            (0, 0, 20, 20): (
                np.eye(4),
                np.array([[-1, -1, 1], [1, 1, 1.1]]),
            )
        }
        source.occupancy_evidence = {}
        source._occupancy_matcher = mock.Mock()
        source._occupancy_matcher.settings = {
            "maximum_translation_m": 0.01,
            "maximum_correspondence_m": 0.002,
            "maximum_rotation_rad": 0.12,
        }
        return source

    def test_dense_empty_does_not_require_a_cad_fit(self) -> None:
        """Retain directly observed background as empty evidence."""
        source = self.source()
        occupied, _ = source._occupancy(np.full((20, 20), 1.2), [0, 0, 20, 20])
        self.assertFalse(occupied)
        source._occupancy_matcher.match.assert_not_called()

    def test_sparse_empty_is_not_inferred_from_missing_depth(self) -> None:
        """Refuse a mostly missing empty region despite a configured matcher."""
        source = self.source()
        source._occupancy_matcher.match.side_effect = ValueError(
            "insufficient spatial support"
        )
        depth = np.zeros((20, 20))
        depth[:10] = 1.2
        with self.assertRaises(ValueError):
            source._occupancy(depth, [0, 0, 20, 20])

    def test_occlusion_is_checked_before_partial_matching(self) -> None:
        """Never fit a foreground obstruction back into a nominal USB."""
        source = self.source()
        depth = np.zeros((20, 20))
        depth[:10] = 0.9
        with self.assertRaisesRegex(ValueError, "occluded"):
            source._occupancy(depth, [0, 0, 20, 20])
        source._occupancy_matcher.match.assert_not_called()

    def test_partial_match_supplies_only_its_supported_pixels(self) -> None:
        """Keep the fit mask measured without granting object-pose evidence."""
        source = self.source()
        depth = np.zeros((20, 20))
        depth[:10] = 1.05
        inliers = np.ones(200, dtype=bool)
        inliers[:10] = False
        source._occupancy_matcher.match.return_value = cad_pointcloud.Match(
            inliers, {"method": "partial_usb_cad_icp", "pose_measured": False}
        )
        occupied, mask = source._occupancy(depth, [0, 0, 20, 20])
        self.assertTrue(occupied)
        self.assertEqual(mask.sum(), 190)
        evidence = source.occupancy_evidence[(0, 0, 20, 20)]
        self.assertEqual(evidence["method"], "partial_usb_cad_icp")
        self.assertFalse(evidence["pose_measured"])

    def test_bounded_depth_search_does_not_fill_missing_pixels(self) -> None:
        """Collect real returns behind the nominal volume after a sparse fit."""
        source = self.source()
        depth = np.zeros((20, 20))
        depth[:10] = 1.108
        source._occupancy_matcher.match.side_effect = [
            ValueError("insufficient spatial support"),
            cad_pointcloud.Match(
                np.ones(200, dtype=bool),
                {"method": "partial_usb_cad_icp", "pose_measured": False},
            ),
        ]
        occupied, mask = source._occupancy(depth, [0, 0, 20, 20])
        self.assertTrue(occupied)
        self.assertEqual(mask.sum(), 200)
        self.assertFalse(mask[10:].any())
        self.assertEqual(source._occupancy_matcher.match.call_count, 2)
        evidence = source.occupancy_evidence[(0, 0, 20, 20)]
        self.assertEqual(evidence["foreground_pixels"], 0)
        self.assertEqual(evidence["candidate_pixels"], 200)

    def test_rejected_nonactive_cad_match_retains_surface_occupancy(
        self,
    ) -> None:
        """Use sufficient foreground surfaces when CAD pose quality is poor."""
        source = self.source()
        depth = np.zeros((20, 20))
        depth[:10] = 1.05
        source._occupancy_matcher.match.side_effect = ValueError(
            "insufficient spatial support"
        )

        occupied, mask = source._occupancy(depth, [0, 0, 20, 20])

        self.assertTrue(occupied)
        self.assertEqual(mask.sum(), 200)
        # A wider depth window yielded the very same points.
        source._occupancy_matcher.match.assert_called_once()
        evidence = source.occupancy_evidence[(0, 0, 20, 20)]
        self.assertEqual(
            evidence["method"], "partial_depth_occupancy_fallback"
        )
        self.assertTrue(evidence["occupied"])
        self.assertIn(
            "insufficient spatial support", evidence["cad_match_rejected"]
        )

    def test_rejected_cad_match_rejects_insufficient_surface_support(
        self,
    ) -> None:
        """Keep sparse partial depth from proving non-active-slot occupancy."""
        source = self.source()
        depth = np.zeros((20, 20))
        depth[:3] = 1.05
        source._occupancy_matcher.match.side_effect = ValueError(
            "insufficient spatial support"
        )

        with self.assertRaisesRegex(ValueError, "ambiguous"):
            source._occupancy(depth, [0, 0, 20, 20])

        evidence = source.occupancy_evidence[(0, 0, 20, 20)]
        self.assertEqual(
            evidence["method"], "partial_depth_occupancy_fallback"
        )
        self.assertNotIn("occupied", evidence)

    def test_saved_depth_inspection_is_never_labeled_live(self) -> None:
        """Expose all regions while retaining saved-frame age and scope."""
        source = self.source()
        source.maximum_age_s = 2.0
        source.settings["fixtures"] = {
            name: {
                "slots": [
                    {"slot": [i // 4, i % 4], "roi_xyxy": [0, 0, 20, 20]}
                    for i in range(12)
                ],
                "roi_xyxy": [0, 0, 20, 20],
            }
            for name in live_scene.FIXTURES
        }
        source._prepare_capture = mock.Mock()
        source._fixtures = mock.Mock(
            return_value={name: np.eye(4) for name in live_scene.FIXTURES}
        )
        source._validate_fixture_reference = mock.Mock()
        frame = camera.Frame(
            np.zeros((20, 20, 3), dtype=np.uint8),
            np.full((20, 20), 1.2),
            time.time() - 60,
            (100.0, 100.0, 10.0, 10.0),
            1.0,
            frame_id="saved:1",
            depth_aligned_to_color=True,
        )
        result = source.inspect_depth(frame, offline=True)
        self.assertTrue(result["success"])
        self.assertEqual(len(result["checks"]), 25)
        self.assertFalse(result["inventory_verified"])
        self.assertFalse(result["capture_within_live_age"])
        self.assertFalse(result["physical_acceptance_updated"])
        self.assertEqual(result["captured_at_unix_s"], frame.timestamp)
        with self.assertRaisesRegex(ValueError, "stale"):
            source.inspect_depth(frame)

    def test_offline_report_preserves_capture_age_and_device_isolation(
        self,
    ) -> None:
        """Read an old NPZ without opening devices or refreshing timestamps."""
        frame = camera.Frame(
            np.zeros((20, 20, 3), dtype=np.uint8),
            np.ones((20, 20), dtype=np.uint16),
            time.time() - 60,
            (100.0, 100.0, 10.0, 10.0),
            0.001,
            frame_id="saved:1",
            depth_aligned_to_color=True,
        )
        with tempfile.TemporaryDirectory(prefix="usb-cad-test-") as temporary:
            root = Path(temporary)
            capture = root / "capture"
            scene_registration.RegisteredSceneSource.save_capture(
                frame, capture
            )
            loaded = cad_pointcloud.load_capture(capture)
            self.assertEqual(loaded.timestamp, frame.timestamp)
            config = root / "run.json"
            config.write_text(
                json.dumps(
                    {
                        "perception": {"cameras": {"head": {}}},
                        "online_backend": {
                            "scene": {"kind": "registered_rgbd"}
                        },
                    }
                )
            )
            source = mock.Mock(spec=scene_calibrated.CalibratedSceneSource)
            source.inspect_depth.return_value = {
                "success": True,
                "offline_reanalysis": True,
            }
            with (
                mock.patch.object(
                    scene_calibrated, "create_source", return_value=source
                ),
                mock.patch.object(camera, "CameraManager") as cameras,
                mock.patch.object(realman, "RealManArm") as arms,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                code = real_runtime.main(
                    [
                        "depth-check",
                        "--config",
                        str(config),
                        "--capture",
                        str(capture),
                    ]
                )
            self.assertEqual(code, 0)
            cameras.assert_not_called()
            arms.assert_not_called()
            self.assertTrue(source.inspect_depth.call_args.kwargs["offline"])
            observed = source.inspect_depth.call_args.args[0]
            self.assertEqual(observed.timestamp, frame.timestamp)

    def test_capture_flag_is_refused_for_actuating_entrypoint(self) -> None:
        """Never silently ignore a saved capture while executing hardware."""
        with (
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as raised,
            mock.patch.object(realman, "RealManArm") as arms,
        ):
            real_runtime.main(["run", "--capture", "old.npz", "--execute"])
        self.assertEqual(raised.exception.code, 2)
        arms.assert_not_called()


if __name__ == "__main__":
    unittest.main()
