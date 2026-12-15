"""Regress calibrated wrist-camera grasp verification."""

from __future__ import annotations

import unittest
from unittest import mock

import numpy as np
from scipy.spatial import transform

from sim2real import cad_pointcloud
from sim2real import camera
from sim2real import live_scene
from sim2real import online_backend
from sim2real import wrist_grasp


def _rotated_pose(yaw_rad: float, translation: list[float]) -> np.ndarray:
    """Build one rigid pose with a yaw rotation."""
    result = np.eye(4)
    result[:3, :3] = transform.Rotation.from_euler("z", yaw_rad).as_matrix()
    result[:3, 3] = translation
    return result


class WristProjectionTest(unittest.TestCase):
    """Check wrist projection and CAD matching without opening a device."""

    def test_source_pad_offset_uses_both_visible_fingers(self) -> None:
        """Compare an upright USB with two open pads in an oblique view."""
        tcp = np.diag([1.0, -1.0, -1.0, 1.0])
        tcp[2, 3] = 0.19
        camera_pose = tcp @ np.array([
            [0, 0.6, 0.8, -0.102],
            [-1, 0, 0, 0.012],
            [0, -0.8, 0.6, -0.091],
            [0, 0, 0, 1],
        ])
        depth = np.zeros((480, 640))

        def render_face(face: np.ndarray) -> None:
            view = np.linalg.inv(camera_pose) @ tcp
            u, v, d = (face @ view[:3, :3].T + view[:3, 3]).T
            rows = np.rint(240 + 400 * v / d).astype(int)
            cols = np.rint(320 + 400 * u / d).astype(int)
            depth[rows, cols] = d

        def measure() -> dict[str, float] | None:
            return wrist_grasp.source_pad_measurement(
                depth, (400, 400, 320, 240), camera_pose, tcp, 0.0
            )

        z, y = np.mgrid[-0.001:0.011:0.0001, 0.009:0.017:0.0001]
        pad = np.stack((np.full_like(z, -0.005), y, z), axis=-1)
        render_face(pad)
        x, y = np.mgrid[0.005:0.017:0.0001, 0.0007:0.0053:0.0001]
        render_face(np.stack((x, y, np.full_like(x, 0.151)), axis=-1))
        self.assertIsNone(measure())
        render_face(pad - [0, 0.020, 0])
        sample = measure()
        self.assertIsNotNone(sample)
        self.assertAlmostEqual(sample["pad_center_x_m"], 0.0065, delta=0.0003)
        self.assertGreater(sample["usb_center_x_m"], 0.009)
        self.assertAlmostEqual(sample["pad_center_y_m"], 0.003, delta=0.0004)
        self.assertAlmostEqual(sample["usb_center_y_m"], 0.003, delta=0.0005)

    def _backend(self) -> wrist_grasp.WristGraspVerifier:
        verifier = object.__new__(wrist_grasp.WristGraspVerifier)
        verifier.enabled = True
        verifier.cameras = {
            "source_arm": "source_wrist",
            "destination_arm": "destination_wrist",
        }
        verifier.bounds = np.array([0.0061, 0.0195, 0.0023])
        verifier.full_bounds = np.array([-verifier.bounds, verifier.bounds])
        verifier.matcher_settings = {
            "minimum_points": 64,
            "maximum_translation_m": 0.012,
            "maximum_correspondence_m": 0.002,
        }
        verifier.transforms = {
            "source_arm": np.eye(4),
            "destination_arm": np.eye(4),
        }
        verifier.config = {
            "arms": {
                "source_arm": {
                    "T_real_flange_controller_tcp": np.eye(4).tolist()
                }
            }
        }
        verifier.matcher = mock.Mock()
        verifier.matcher.match.return_value = cad_pointcloud.Match(
            np.ones(64, dtype=bool),
            {"method": "synthetic_cad_match", "pose_measured": False},
        )
        return verifier

    @staticmethod
    def _frame(*, aligned: bool = True) -> camera.Frame:
        depth = np.zeros((480, 640), dtype=np.uint16)
        depth[195:275, 305:335] = 198
        return camera.Frame(
            color=np.zeros((480, 640, 3), dtype=np.uint8),
            depth=depth,
            timestamp=100.0,
            color_intrinsics=(400.0, 400.0, 320.0, 240.0),
            depth_scale_m=0.001,
            frame_id="wrist:1",
            depth_aligned_to_color=aligned,
        )

    def test_verify_projects_and_matches_predicted_held_usb(self) -> None:
        """Match the CAD volume in front of a synthetic wrist camera."""
        verifier = self._backend()
        T_tcp_usb = np.eye(4)
        T_tcp_usb[2, 3] = 0.2

        evidence = verifier.verify(
            self._frame(), "source_arm", np.eye(4), T_tcp_usb
        )

        self.assertTrue(evidence["enabled"])
        self.assertGreaterEqual(evidence["selected_pixels"], 64)
        self.assertGreaterEqual(evidence["foreground_pixels"], 64)
        verifier.matcher.match.assert_called_once()

    def test_xy_refinement_explicitly_allows_partial_coverage(self) -> None:
        """Use the lower coverage bound only for an in-hand XY correction."""
        verifier = self._backend()
        T_tcp_usb = np.eye(4)
        T_tcp_usb[2, 3] = 0.2

        evidence = verifier.verify(
            self._frame(),
            "source_arm",
            np.eye(4),
            T_tcp_usb,
            refine_xy=True,
        )

        self.assertTrue(evidence["xy_refinement"])
        self.assertEqual(
            verifier.matcher.match.call_args.kwargs[
                "minimum_model_coverage"
            ],
            wrist_grasp.XY_REFINEMENT_MINIMUM_MODEL_COVERAGE,
        )

    def test_verify_rejects_unaligned_wrist_depth(self) -> None:
        """Do not accept unaligned depth as hand-eye geometry."""
        with self.assertRaisesRegex(ValueError, "aligned RGB-D"):
            self._backend().verify(
                self._frame(aligned=False),
                "source_arm",
                np.eye(4),
                np.eye(4),
            )

    def test_inverse_brown_distortion_is_converted_to_pinhole(self) -> None:
        """Retain a calibrated D405 frame after exact optical undistortion."""
        frame = self._frame()
        frame = camera.Frame(
            color=frame.color,
            depth=frame.depth,
            timestamp=frame.timestamp,
            color_intrinsics=frame.color_intrinsics,
            depth_scale_m=frame.depth_scale_m,
            color_distortion={
                "model": "distortion.inverse_brown_conrady",
                "coeffs": [
                    -0.052,
                    0.058,
                    0.0001,
                    0.00006,
                    -0.018,
                ],
            },
            frame_id=frame.frame_id,
            depth_aligned_to_color=True,
        )

        corrected = wrist_grasp.undistort_rgbd(frame)

        self.assertEqual(corrected.color.shape, frame.color.shape)
        self.assertEqual(corrected.depth.dtype, frame.depth.dtype)
        self.assertEqual(corrected.color_intrinsics, frame.color_intrinsics)
        self.assertEqual(
            corrected.color_distortion["model"], "distortion.none"
        )
        self.assertTrue(corrected.depth_aligned_to_color)

    def test_wrist_occlusion_threshold_is_separate_from_scene_matching(
        self,
    ) -> None:
        """Allow wrist occlusion without weakening scene occupancy checks."""
        config = {
            "online_backend": {
                "scene": {
                    "pointcloud_occupancy": {
                        "minimum_inlier_fraction": 0.8
                    }
                },
                "wrist_grasp_verification": {
                    "minimum_inlier_fraction": 0.6
                },
            }
        }

        settings = wrist_grasp._matcher_settings(config)

        self.assertEqual(settings["minimum_inlier_fraction"], 0.6)
        self.assertEqual(
            config["online_backend"]["scene"]["pointcloud_occupancy"][
                "minimum_inlier_fraction"
            ],
            0.8,
        )


class GraspOrientationTest(unittest.TestCase):
    """Bind grasp axes to the registered fixture while retaining depth."""

    def test_registered_slot_replaces_one_noisy_pose_orientation(self) -> None:
        """Suppress the measured roll/pitch outlier that tilted the arm."""
        selected = live_scene.Usb(
            "usb_0",
            (2, 1),
            "source",
            _rotated_pose(0.10, [-0.2, 0.02, 0.021]),
        )
        registered = _rotated_pose(0.02, [-0.2, 0.02, 0.0215])
        observation = live_scene.Observation(
            "head:1",
            100.0,
            {"detector": np.eye(4)},
            {"source": {(2, 1): registered}},
            {selected.identity: selected},
            {"visible": True, "state": "off"},
        )
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = {"grasp_orientation_mode": "registered_slot"}
        backend.selected = selected
        backend._record = mock.Mock()

        result = backend._stabilized_pickup_pose(
            selected.world_pose,
            observation=observation,
            location="source",
            role="source_arm",
        )

        np.testing.assert_allclose(result[:3, 3], selected.world_pose[:3, 3])
        np.testing.assert_allclose(result[:3, :3], registered[:3, :3])
        backend._record.assert_called_once()

    def test_stabilized_pickup_pose_clamps_source_depth_below_slot(
        self,
    ) -> None:
        """Restore registered slot Z when noisy source depth sinks too low."""
        selected = live_scene.Usb(
            "usb_1",
            (0, 1),
            "source",
            _rotated_pose(0.06, [-0.2231, 0.0688, 0.01715]),
        )
        registered = _rotated_pose(0.0, [-0.2206, 0.0672, 0.02133])
        observation = live_scene.Observation(
            "head:1",
            100.0,
            {"detector": np.eye(4)},
            {"source": {(0, 1): registered}},
            {selected.identity: selected},
            {"visible": True, "state": "off"},
        )
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = {"grasp_orientation_mode": "registered_slot"}
        backend.selected = selected
        backend._record = mock.Mock()

        result = backend._stabilized_pickup_pose(
            selected.world_pose,
            observation=observation,
            location="source",
            role="source_arm",
        )

        np.testing.assert_allclose(result[:2, 3], selected.world_pose[:2, 3])
        self.assertAlmostEqual(result[2, 3], registered[2, 3])
        np.testing.assert_allclose(result[:3, :3], registered[:3, :3])
        backend._record.assert_any_call(
            "pickup_depth_clamped",
            role="source_arm",
            id="usb_1",
            location="source",
            measured_z_m=0.01715,
            registered_z_m=0.02133,
            applied_z_m=0.02133,
            max_below_slot_m=online_backend.SOURCE_PICKUP_MAX_BELOW_SLOT_Z_M,
        )


class WristRearmTest(unittest.TestCase):
    """Use repeated wrist matches or confirmed gripping during local pickup."""

    def feedback_backend(
        self, feedback: int
    ) -> online_backend.OnlineBackend:
        """Create stable gripper feedback with an occluded wrist CAD view."""
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = {
            "scene": {"timeout_s": 1.5},
            "arms": {"source_arm": {"grasp_feedback_range": [17, 19]}},
            "wrist_grasp_verification": {
                "minimum_consecutive_matches": 2,
                "maximum_tcp_drift_m": 0.001,
                "maximum_tcp_drift_rad": 0.01,
            },
        }
        backend.config = {
            "perception": {
                "camera_role_mapping": {"source_arm": "source_wrist"},
                "cameras": {"source_wrist": {"position": "left_wrist"}},
            }
        }
        backend.relative = np.eye(4)
        backend.wrist = mock.Mock()
        backend.wrist.verify.side_effect = ValueError(
            "tray occludes USB CAD coverage"
        )
        backend.cameras = mock.Mock()
        backend.cameras.snapshot_by_position.return_value = {
            "left_wrist": mock.Mock()
        }
        backend.arms = {"source_arm": mock.Mock()}
        backend.arms["source_arm"].state.return_value.gripper = feedback
        motion = mock.Mock()
        motion.world_tcp.return_value = np.eye(4)
        backend._motion = mock.Mock(return_value=motion)
        backend._save_wrist_evidence = mock.Mock()
        backend._record = mock.Mock()
        backend._wait_wrist_stable = mock.Mock()
        return backend

    def test_confirmed_close_survives_contact_occlusion(self) -> None:
        """Continue closed and micro-lift stages with confirmed USB feedback."""
        for stage in ("closed", "micro_lift"):
            with self.subTest(stage=stage):
                backend = self.feedback_backend(18)

                backend._verify_wrist_grasp("source_arm", stage)

                backend._record.assert_any_call(
                    "wrist_grasp_feedback_fallback",
                    role="source_arm",
                    stage=stage,
                    gripper=18,
                    grasp_feedback_range=[17, 19],
                    visual_error="tray occludes USB CAD coverage",
                )

    def test_empty_or_open_jaw_cannot_replace_wrist_confirmation(self) -> None:
        """Reject insufficient vision when no USB-sized grasp is confirmed."""
        for feedback in (0, 1, 84):
            with self.subTest(feedback=feedback):
                backend = self.feedback_backend(feedback)

                with self.assertRaisesRegex(
                    RuntimeError, "wrist grasp verification failed"
                ):
                    backend._verify_wrist_grasp("source_arm", "closed")

    def test_force_fault_still_blocks_the_feedback_fallback(self) -> None:
        """Do not suppress an active motion-monitor fault for a valid grasp."""
        backend = self.feedback_backend(18)
        motion = backend._motion.return_value
        motion.check.side_effect = RuntimeError(
            "external wrench exceeds limits"
        )

        with self.assertRaisesRegex(RuntimeError, "external wrench"):
            backend._verify_wrist_grasp("source_arm", "closed")

    def test_two_wrist_frames_are_required(self) -> None:
        """Record both matches and reject a moving robot during capture."""
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = {
            "scene": {"timeout_s": 1.5},
            "wrist_grasp_verification": {
                "minimum_consecutive_matches": 2,
                "maximum_tcp_drift_m": 0.001,
                "maximum_tcp_drift_rad": 0.01,
            },
        }
        backend.config = {
            "perception": {
                "camera_role_mapping": {"source_arm": "source_wrist"},
                "cameras": {
                    "source_wrist": {
                        "position": "left_wrist",
                        "serial": "source",
                    }
                },
            }
        }
        backend.relative = np.eye(4)
        backend.wrist = mock.Mock()
        backend.wrist.verify.side_effect = [
            {"frame_id": "wrist:1"},
            {"frame_id": "wrist:2"},
        ]
        backend.cameras = mock.Mock()
        backend.cameras.snapshot_by_position.side_effect = [
            {"left_wrist": mock.Mock()},
            {"left_wrist": mock.Mock()},
        ]
        motion = mock.Mock()
        motion.world_tcp.return_value = np.eye(4)
        backend._motion = mock.Mock(return_value=motion)
        backend._save_wrist_evidence = mock.Mock()
        backend._record = mock.Mock()
        backend._wait_wrist_stable = mock.Mock()

        backend._verify_wrist_grasp("source_arm", "micro_lift")

        backend._wait_wrist_stable.assert_called_once_with("source_arm")
        self.assertEqual(backend.wrist.verify.call_count, 2)
        backend._record.assert_any_call(
            "wrist_grasp_verified",
            role="source_arm",
            stage="micro_lift",
            matches=2,
            frame_ids=["wrist:1", "wrist:2"],
        )


class HeldXYRefinementTest(unittest.TestCase):
    """Use consistent partial wrist matches to correct carried-object XY."""

    def test_refinement_changes_only_translation(self) -> None:
        """Keep grasp orientation while correcting measured world XY."""
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = {
            "scene": {"timeout_s": 1.5},
            "wrist_grasp_verification": {
                "maximum_tcp_drift_m": 0.001,
                "maximum_tcp_drift_rad": 0.01,
            },
        }
        backend.config = {
            "perception": {
                "camera_role_mapping": {"source_arm": "source_wrist"},
                "cameras": {
                    "source_wrist": {
                        "position": "left_wrist",
                        "serial": "source",
                    }
                },
            }
        }
        relative = np.eye(4)
        relative[:3, :3] = transform.Rotation.from_euler(
            "z", 0.2
        ).as_matrix()
        relative[:3, 3] = [0.001, -0.002, 0.01]
        fixed = np.eye(4)
        predicted = fixed @ relative
        local_shift = np.array([0.002, -0.003, 0.006])
        evidence = {
            "frame_id": "wrist:xy",
            "inlier_fraction": 0.9,
            "model_coverage": 0.18,
            "inlier_rmse_m": 0.001,
            "alignment_rotation_norm_rad": 0.08,
            "local_alignment_translation_m": local_shift.tolist(),
            "T_world_predicted_usb": predicted.tolist(),
        }
        backend.relative = relative
        backend.selected = live_scene.Usb(
            "usb_0", (0, 0), "source_arm", predicted
        )
        backend.observation = mock.Mock()
        backend.planner = mock.Mock()
        backend.wrist = mock.Mock()
        backend.wrist.verify.return_value = evidence.copy()
        backend.cameras = mock.Mock()
        backend.cameras.snapshot_by_position.return_value = {
            "left_wrist": mock.Mock()
        }
        motion = mock.Mock()
        motion.world_tcp.return_value = fixed
        backend._motion = mock.Mock(return_value=motion)
        backend._wait_wrist_stable = mock.Mock()
        backend._save_wrist_evidence = mock.Mock()
        backend._record = mock.Mock()

        refined = backend._refine_held_xy_with_wrist(
            "source_arm", stage="placement_detector"
        )

        self.assertTrue(refined)
        np.testing.assert_allclose(
            backend.relative[:3, :3], relative[:3, :3], atol=1e-12
        )
        world_shift = predicted[:3, :3] @ local_shift
        world_shift[2] = 0.0
        np.testing.assert_allclose(
            backend.relative[:3, 3],
            relative[:3, 3] + world_shift,
            atol=1e-12,
        )
        backend.planner.update.assert_called_once()
        backend._record.assert_any_call(
            "wrist_held_xy_refined",
            role="source_arm",
            stage="placement_detector",
            frame_ids=["wrist:xy", "wrist:xy"],
            sample_spread_m=0.0,
            measured_xy_correction_world_m=mock.ANY,
            tcp_correction_m=mock.ANY,
            correction_norm_m=mock.ANY,
            maximum_world_shift_m=0.025,
            previous_tcp_usb_translation_m=mock.ANY,
            refined_tcp_usb_translation_m=mock.ANY,
        )


class WristVerificationRetryTest(unittest.TestCase):
    """Reject transient wrist geometry without weakening verification."""

    def test_transient_cad_rejection_gets_a_fresh_frame(self) -> None:
        """Retry one unstable depth frame without relaxing CAD thresholds."""
        backend = object.__new__(online_backend.OnlineBackend)
        backend.settings = {
            "scene": {"timeout_s": 1.5},
            "wrist_grasp_verification": {
                "minimum_consecutive_matches": 2,
                "maximum_tcp_drift_m": 0.001,
                "maximum_tcp_drift_rad": 0.01,
            },
        }
        backend.config = {
            "perception": {
                "camera_role_mapping": {"source_arm": "source_wrist"},
                "cameras": {
                    "source_wrist": {
                        "position": "left_wrist",
                        "serial": "source",
                    }
                },
            }
        }
        backend.relative = np.eye(4)
        backend.wrist = mock.Mock()
        backend.wrist.verify.side_effect = [
            ValueError("insufficient visible CAD coverage"),
            {"frame_id": "wrist:2"},
            {"frame_id": "wrist:3"},
        ]
        backend.cameras = mock.Mock()
        backend.cameras.snapshot_by_position.side_effect = [
            {"left_wrist": mock.Mock()},
            {"left_wrist": mock.Mock()},
            {"left_wrist": mock.Mock()},
        ]
        motion = mock.Mock()
        motion.world_tcp.return_value = np.eye(4)
        backend._motion = mock.Mock(return_value=motion)
        backend._save_wrist_evidence = mock.Mock()
        backend._record = mock.Mock()
        backend._wait_wrist_stable = mock.Mock()

        backend._verify_wrist_grasp("source_arm", "full_lift")

        self.assertEqual(backend.wrist.verify.call_count, 3)
        backend._record.assert_any_call(
            "wrist_grasp_retry",
            role="source_arm",
            stage="full_lift",
            attempt=1,
            error="insufficient visible CAD coverage",
        )
        backend._record.assert_any_call(
            "wrist_grasp_verified",
            role="source_arm",
            stage="full_lift",
            matches=2,
            frame_ids=["wrist:2", "wrist:3"],
        )


if __name__ == "__main__":
    unittest.main()
