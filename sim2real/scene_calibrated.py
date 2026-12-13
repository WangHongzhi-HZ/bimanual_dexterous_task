"""Check fixed supplied layouts with live RGB-D, without added fiducials."""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import time
from typing import Any

import cv2
import numpy as np
from scipy.spatial import transform

from sim2real import cad_pointcloud
from sim2real import camera
from sim2real import live_scene
from sim2real import scene_rgbd
from sim2real import supplied_calibration


def create_source(
    config: dict[str, Any], *, load_reference: bool = True
) -> live_scene.ObservationSource:
    """Select the explicitly configured scene provider for every entrypoint."""
    kind = config["online_backend"]["scene"]["kind"]
    if kind == "calibrated_rgbd":
        if not load_reference:
            raise ValueError("Supplied-layout vision needs no empty reference")
        return CalibratedSceneSource(config)
    if kind == "registered_rgbd":
        from sim2real import scene_registration  # noqa: PLC0415

        if not load_reference:
            raise ValueError("Live registration needs no empty reference")
        return scene_registration.RegisteredSceneSource(config)
    if kind == "rgbd_foundationpose":
        return scene_rgbd.RgbdSceneSource(config, load_reference=load_reference)
    if kind == "http":
        return live_scene.HttpSceneSource(config["online_backend"]["scene"])
    raise ValueError(f"Unsupported live scene source kind: {kind}")


def ray_box_intervals(
    origins: np.ndarray, directions: np.ndarray, bounds: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return ray entry/exit parameters, including parallel and missed rays."""
    parallel = np.abs(directions) < 1e-12
    safe = np.where(parallel, 1.0, directions)
    first = (bounds[0] - origins) / safe
    second = (bounds[1] - origins) / safe
    near = np.where(parallel, -np.inf, np.minimum(first, second))
    far = np.where(parallel, np.inf, np.maximum(first, second))
    outside = np.any(
        parallel & ((origins < bounds[0]) | (origins > bounds[1])), axis=-1
    )
    entry = np.max(near, axis=-1)
    exit_ = np.min(far, axis=-1)
    invalid = outside | (exit_ < np.maximum(entry, 0))
    return np.where(invalid, np.inf, entry), np.where(invalid, -np.inf, exit_)


class CalibratedSceneSource(scene_rgbd.RgbdSceneSource):
    """Use source-bound fixed poses and independently check current imagery.

    Image feature checks test fixed-layout consistency, not full six-axis pose
    accuracy. Occupancy requires current depth rays through CAD-derived volumes.
    Active USB poses still require independent FoundationPose registration.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        """Load supplied calibration and its original head reference image."""
        supplied_calibration.validate_import(config)
        self.config = config
        self.settings = copy.deepcopy(config["online_backend"]["scene"])
        live_scene.SceneSource.__init__(
            self,
            maximum_age_s=self.settings["maximum_age_s"],
            minimum_confidence=self.settings["minimum_confidence"],
        )
        self.world_camera = live_scene.rigid(
            config["perception"]["T_world_head_camera"]
        )
        self._service_checked = False
        path = self._path(self.settings["reference_image"])
        if (
            hashlib.sha256(path.read_bytes()).hexdigest()
            != (self.settings["reference_image_sha256"])
        ):
            raise ValueError("Supplied reference image hash differs")
        self.reference = cv2.imread(str(path))
        if self.reference is None:
            raise ValueError("Supplied head reference image is unavailable")
        self.profile = json.loads(
            self._path(config["detector"]["event_config"]).read_text()
        )
        self.classifier = scene_rgbd.RealLampClassifier(self.profile)
        self.reference_fixtures = {
            name: live_scene.rigid(value["T_world_fixture"])
            for name, value in self.settings["fixtures"].items()
        }
        self._volumes: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]] = {}
        self.occupancy_evidence: dict[tuple[int, ...], dict[str, Any]] = {}
        pointcloud = self.settings.get("pointcloud_occupancy")
        if pointcloud is not None and (
            pointcloud["maximum_translation_m"]
            > self.settings["pose_prior_translation_m"]
            or pointcloud["maximum_rotation_rad"]
            > self.settings["pose_prior_rotation_rad"]
        ):
            raise ValueError("CAD occupancy search exceeds USB pose priors")
        self._occupancy_matcher = (
            cad_pointcloud.UsbOccupancyMatcher(pointcloud)
            if pointcloud is not None
            else None
        )
        self._feature_masks: dict[str, np.ndarray] = {}
        self._descriptors: dict[str, tuple[list[Any], np.ndarray]] = {}
        self._geometry_key: tuple[object, ...] | None = None
        self._ray_key: tuple[object, ...] | None = None
        self._feature_references: dict[str, np.ndarray] = {}
        self._orb = cv2.ORB_create(
            nfeatures=3000, edgeThreshold=8, fastThreshold=8
        )
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    def _project_box(
        self,
        world_pose: np.ndarray,
        bounds: np.ndarray,
        intrinsics: np.ndarray,
        distortion: np.ndarray,
    ) -> np.ndarray:
        """Project CAD bounds using the actual calibrated camera model."""
        corners = np.array(list(itertools.product(*zip(bounds[0], bounds[1]))))
        world = corners @ world_pose[:3, :3].T + world_pose[:3, 3]
        camera_points = (world - self.world_camera[:3, 3]) @ self.world_camera[
            :3, :3
        ]
        if np.any(camera_points[:, 2] <= 0):
            raise ValueError(
                "Calibrated fixture or USB volume is behind camera"
            )
        pixels, _ = cv2.projectPoints(
            camera_points, np.zeros(3), np.zeros(3), intrinsics, distortion
        )
        return pixels.reshape(-1, 2)

    def _fixture_reference(
        self, name: str, intrinsics: np.ndarray, distortion: np.ndarray
    ) -> np.ndarray:
        """Transfer the recording-specific fixture placement to its prior."""
        spec = self.settings["fixtures"][name]
        expected = self.reference_fixtures[name]
        recorded = live_scene.rigid(spec["T_world_fixture_in_reference_image"])
        if np.allclose(expected, recorded, rtol=0, atol=1e-10):
            return self.reference
        bounds = np.asarray(spec["bounds_fixture_m"], dtype=float)
        plane = np.array(
            [
                [bounds[0, 0], bounds[0, 1], bounds[1, 2]],
                [bounds[1, 0], bounds[0, 1], bounds[1, 2]],
                [bounds[1, 0], bounds[1, 1], bounds[1, 2]],
                [bounds[0, 0], bounds[1, 1], bounds[1, 2]],
            ]
        )
        projections = []
        for fixture in (recorded, expected):
            world = plane @ fixture[:3, :3].T + fixture[:3, 3]
            camera_points = (
                world - self.world_camera[:3, 3]
            ) @ self.world_camera[:3, :3]
            if np.any(camera_points[:, 2] <= 0):
                raise ValueError("Recording fixture plane is behind the camera")
            pixels, _ = cv2.projectPoints(
                camera_points, np.zeros(3), np.zeros(3), intrinsics, distortion
            )
            projections.append(pixels.reshape(4, 2).astype(np.float32))
        homography = cv2.getPerspectiveTransform(*projections)
        return cv2.warpPerspective(
            self.reference,
            homography,
            (self.reference.shape[1], self.reference.shape[0]),
        )

    def _prepare_capture(
        self,
        frame: camera.Frame,
        depth: np.ndarray,
        intrinsics: np.ndarray,
        distortion: np.ndarray,
    ) -> None:
        """Automatically project slots and retain metre-based ray intervals."""
        self.occupancy_evidence.clear()
        self._check_capture(frame, depth, intrinsics, distortion)
        key = (depth.shape, intrinsics.tobytes(), distortion.tobytes())
        if key == self._geometry_key:
            return
        self._project_regions(
            depth.shape, intrinsics, distortion, self.reference_fixtures
        )
        self._prepare_features(intrinsics, distortion)
        self._geometry_key = key

    def _check_capture(
        self,
        frame: camera.Frame,
        depth: np.ndarray,
        intrinsics: np.ndarray,
        distortion: np.ndarray,
    ) -> None:
        """Require the supplied camera model and aligned capture dimensions."""
        if frame.color.shape != self.reference.shape:
            raise ValueError(
                "Live head image differs from calibrated reference"
            )
        if depth.shape != frame.color.shape[:2]:
            raise ValueError("Head depth is not aligned to the color image")
        expected = self.config["perception"]["head_camera_intrinsics"]["color"]
        expected_matrix = np.array(
            [
                [expected["fx"], 0, expected["cx"]],
                [0, expected["fy"], expected["cy"]],
                [0, 0, 1],
            ]
        )
        if not np.allclose(intrinsics, expected_matrix, atol=1e-5, rtol=0):
            raise ValueError(
                "Live head intrinsics differ from supplied calibration"
            )
        if not np.allclose(
            distortion, expected.get("coeffs", [0] * 5), atol=1e-9, rtol=0
        ):
            raise ValueError(
                "Live head distortion differs from supplied calibration"
            )

    def _project_regions(
        self,
        shape: tuple[int, ...],
        intrinsics: np.ndarray,
        distortion: np.ndarray,
        fixtures: dict[str, np.ndarray],
    ) -> None:
        """Rebuild all slot volumes and masks at the given fixture poses."""
        self._volumes.clear()
        self.occupancy_evidence.clear()
        self._feature_masks.clear()
        exclusions = np.zeros(shape, dtype=np.uint8)
        bounds = np.asarray(
            self.settings["occupancy_usb_bounds_m"], dtype=float
        )
        for name in live_scene.FIXTURES:
            spec = self.settings["fixtures"][name]
            fixture = fixtures[name]
            entries = (
                spec["slots"]
                if name != "detector"
                else [
                    {
                        "T_fixture_usb_target": self.config["online_backend"][
                            "T_detector_usb_target"
                        ]
                    }
                ]
            )
            for entry in entries:
                world_target = fixture @ live_scene.rigid(
                    entry["T_fixture_usb_target"]
                )
                pixels = self._project_box(
                    world_target, bounds, intrinsics, distortion
                )
                low = np.floor(pixels.min(axis=0)).astype(int) - 1
                high = np.ceil(pixels.max(axis=0)).astype(int) + 1
                roi = [int(low[0]), int(low[1]), int(high[0]), int(high[1])]
                self._roi(roi, shape)
                if tuple(roi) in self._volumes:
                    raise ValueError(
                        "Projected USB regions are indistinguishable"
                    )
                entry["roi_xyxy"] = roi
                if name == "detector":
                    spec["roi_xyxy"] = roi
                self._volumes[tuple(roi)] = (world_target, bounds)
                # Exclude the full USB (including prior occupied references)
                # from fixture feature checks, rather than its upper head alone.
                half = np.asarray(self.settings["usb_half_extents_m"])
                full = self._project_box(
                    world_target,
                    np.array([-half, half]),
                    intrinsics,
                    distortion,
                )
                cv2.fillConvexPoly(
                    exclusions,
                    cv2.convexHull(np.round(full).astype(np.int32)),
                    255,
                )
            pixels = self._project_box(
                fixture,
                np.asarray(spec["bounds_fixture_m"]),
                intrinsics,
                distortion,
            )
            mask = np.zeros(shape, dtype=np.uint8)
            cv2.fillConvexPoly(
                mask, cv2.convexHull(np.round(pixels).astype(np.int32)), 255
            )
            self._feature_masks[name] = mask
        exclusions = cv2.dilate(exclusions, np.ones((5, 5), dtype=np.uint8))
        for mask in self._feature_masks.values():
            mask[exclusions > 0] = 0
        # Pixel rays depend on calibration, independent of fixture poses.
        ray_key = (
            shape,
            intrinsics.tobytes(),
            distortion.tobytes(),
            self.world_camera[:3, :3].tobytes(),
        )
        if self._ray_key == ray_key:
            return
        ys, xs = np.indices(shape)
        pixels = np.stack([xs, ys], axis=-1).astype(np.float64)
        normalized = cv2.undistortPoints(
            pixels.reshape(-1, 1, 2), intrinsics, distortion
        ).reshape(*shape, 2)
        camera_rays = np.dstack([normalized, np.ones(shape)])
        self._world_rays = camera_rays @ self.world_camera[:3, :3].T
        self._ray_key = ray_key

    def _prepare_features(
        self, intrinsics: np.ndarray, distortion: np.ndarray
    ) -> None:
        """Cache immutable reference descriptors independently of live ROIs."""
        self._descriptors.clear()
        self._feature_references.clear()
        for name, mask in self._feature_masks.items():
            reference = self._fixture_reference(name, intrinsics, distortion)
            self._feature_references[name] = reference
            keys, descriptors = self._orb.detectAndCompute(reference, mask)
            if (
                descriptors is None
                or len(keys)
                < (self.settings["fixture_feature_minimum_inliers"])
            ):
                raise ValueError(
                    f"{name}: insufficient calibrated fixture texture"
                )
            self._descriptors[name] = (keys, descriptors)

    def _fixtures(
        self, image: np.ndarray, intrinsics: np.ndarray, distortion: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Reject missing, moved or poorly constrained fixture appearances."""
        del intrinsics, distortion
        for name in self._feature_masks:
            self._check_fixture_image(name, image)
        return self.reference_fixtures

    def _check_fixture_image(self, name: str, image: np.ndarray) -> None:
        """Check one fixed fixture independently of the moving trays."""
        mask = self._feature_masks[name]
        current, descriptors = self._orb.detectAndCompute(image, mask)
        if descriptors is None:
            raise ValueError(f"{name}: fixture is occluded or unrecognizable")
        reference, original = self._descriptors[name]
        pairs = self._matcher.knnMatch(original, descriptors, k=2)
        matches = [
            pair[0]
            for pair in pairs
            if len(pair) == 2 and pair[0].distance < 0.7 * pair[1].distance
        ]
        unique = {}
        for match in sorted(matches, key=lambda item: item.distance):
            unique.setdefault(match.trainIdx, match)
        matches = list(unique.values())
        minimum = self.settings["fixture_feature_minimum_inliers"]
        if len(matches) < minimum:
            raise ValueError(f"{name}: insufficient live fixture matches")
        source = np.float32([reference[m.queryIdx].pt for m in matches])
        target = np.float32([current[m.trainIdx].pt for m in matches])
        homography, inliers = cv2.findHomography(
            source, target, cv2.RANSAC, 1.5
        )
        if homography is None or inliers is None:
            raise ValueError(f"{name}: fixture registration failed")
        keep = inliers.ravel() != 0
        coverage = cv2.contourArea(cv2.convexHull(source[keep])) / max(
            1, np.count_nonzero(mask)
        )
        if (
            np.count_nonzero(keep) < minimum
            or coverage < self.settings["fixture_feature_minimum_coverage"]
        ):
            raise ValueError(
                f"{name}: fixture matches do not cover its surface"
            )
        ys, xs = np.nonzero(mask)
        corners = np.float32(
            [
                [
                    [xs.min(), ys.min()],
                    [xs.max(), ys.min()],
                    [xs.max(), ys.max()],
                    [xs.min(), ys.max()],
                ]
            ]
        )
        warped = cv2.perspectiveTransform(corners, homography)
        if (
            np.max(np.linalg.norm(warped - corners, axis=-1))
            > (self.settings["fixture_feature_maximum_shift_px"])
        ):
            raise ValueError(
                f"{name}: live fixture differs from supplied layout"
            )

    def _occupancy(
        self, depth: np.ndarray, roi: list[int]
    ) -> tuple[bool, np.ndarray]:
        """Require live surfaces inside or strictly behind the USB volume."""
        pose, bounds = self._volumes[tuple(roi)]
        x0, y0, x1, y1 = roi
        directions = self._world_rays[y0:y1, x0:x1] @ pose[:3, :3]
        origin = (self.world_camera[:3, 3] - pose[:3, 3]) @ pose[:3, :3]
        entry, exit_ = ray_box_intervals(origin, directions, bounds)
        selected = np.isfinite(entry) & (entry > 0) & (exit_ >= entry)
        values = depth[y0:y1, x0:x1]
        valid = selected & np.isfinite(values) & (values > 0)
        selected_count = int(selected.sum())
        fraction = float(valid.sum() / max(1, selected_count))
        tolerance = self.settings["empty_depth_tolerance_m"]
        occluded = valid & (values < entry - tolerance)
        foreground = (
            valid
            & (values >= entry - tolerance)
            & (values <= exit_ + tolerance)
        )
        evidence = {
            "selected_pixels": selected_count,
            "valid_depth_fraction": fraction,
            "foreground_pixels": int(foreground.sum()),
            "occluded_pixels": int(occluded.sum()),
            "method": "cad_volume_depth",
            "pose_measured": False,
        }
        self.occupancy_evidence[tuple(roi)] = evidence
        if selected_count < self.settings["occupied_minimum_pixels"]:
            raise ValueError("Projected USB volume has too few image pixels")
        if (
            np.count_nonzero(occluded)
            > (self.settings["empty_maximum_changed_pixels"])
        ):
            raise ValueError("Projected USB volume is occluded")
        changed = int(foreground.sum())
        if fraction < self.settings["minimum_depth_fraction"]:
            if self._occupancy_matcher is None:
                raise ValueError(
                    "Projected USB volume has insufficient valid depth"
                )
            evidence["method"] = "partial_usb_cad_icp"
            candidates = foreground
            try:
                matched = self._occupancy_matcher.match(
                    origin
                    + directions[candidates] * values[candidates, None],
                    origin,
                    bounds,
                    selected_count,
                )
            except ValueError as original_error:
                spec = self._occupancy_matcher.settings
                radius = float(np.linalg.norm(np.max(np.abs(bounds), axis=0)))
                # Include surfaces reachable by the allowed rigid alignment.
                # Keep the original front-occlusion rejection unchanged.
                margin = (
                    spec["maximum_translation_m"]
                    + spec["maximum_correspondence_m"]
                    + radius * spec["maximum_rotation_rad"]
                )
                candidates = valid & (values >= entry - tolerance) & (
                    values <= exit_ + margin
                )
                evidence["matching_depth_window_m"] = margin
                try:
                    if np.array_equal(candidates, foreground):
                        raise original_error
                    matched = self._occupancy_matcher.match(
                        origin
                        + directions[candidates] * values[candidates, None],
                        origin,
                        bounds,
                        selected_count,
                    )
                except ValueError as error:
                    # Non-active slots still need an occupancy decision. Keep
                    # their surface evidence while reserving CAD pose quality
                    # for the independently fitted active USB.
                    evidence["cad_match_rejected"] = str(error)
                    evidence["candidate_pixels"] = int(candidates.sum())
                    evidence["method"] = "partial_depth_occupancy_fallback"
                    if (
                        changed
                        < self.settings["occupied_minimum_pixels"]
                        or np.count_nonzero(candidates)
                        < self.settings["occupied_minimum_pixels"]
                    ):
                        raise ValueError(
                            "Projected USB occupancy is ambiguous after "
                            "CAD match rejection"
                        ) from error
                    evidence["occupied"] = True
                    mask = np.zeros(depth.shape, dtype=bool)
                    mask[y0:y1, x0:x1] = foreground
                    return True, mask
            evidence["candidate_pixels"] = int(candidates.sum())
            evidence.update(matched.evidence, occupied=True)
            mask = np.zeros(depth.shape, dtype=bool)
            region = mask[y0:y1, x0:x1]
            region[candidates] = matched.inliers
            return True, mask
        if changed <= self.settings["empty_maximum_changed_pixels"]:
            occupied = False
        elif changed >= self.settings["occupied_minimum_pixels"]:
            occupied = True
        else:
            raise ValueError("Projected USB occupancy is ambiguous")
        evidence["occupied"] = occupied
        mask = np.zeros(depth.shape, dtype=bool)
        mask[y0:y1, x0:x1] = foreground
        return occupied, mask

    def _fit(
        self,
        frame: camera.Frame,
        depth: np.ndarray,
        mask: np.ndarray,
        expected: np.ndarray,
        intrinsics: np.ndarray,
        *,
        selected_pixels: int | None = None,
        roi: list[int] | None = None,
    ) -> np.ndarray:
        """Measure exposed inserted USB geometry before full-object CAD."""
        if roi is not None:
            try:
                return self._fit_visible_cad(
                    depth,
                    mask,
                    expected,
                    selected_pixels=selected_pixels,
                    roi=roi,
                )
            except ValueError as cad_error:
                try:
                    return super()._fit(
                        frame,
                        depth,
                        mask,
                        expected,
                        intrinsics,
                        selected_pixels=selected_pixels,
                        roi=roi,
                    )
                except (OSError, ValueError) as foundationpose_error:
                    raise ValueError(
                        f"Visible CAD fit failed: {cad_error}; "
                        f"FoundationPose failed: {foundationpose_error}"
                    ) from foundationpose_error
        try:
            return super()._fit(
                frame,
                depth,
                mask,
                expected,
                intrinsics,
                selected_pixels=selected_pixels,
                roi=roi,
            )
        except (OSError, ValueError) as foundationpose_error:
            try:
                return self._fit_visible_cad(
                    depth,
                    mask,
                    expected,
                    selected_pixels=selected_pixels,
                    roi=None,
                )
            except ValueError as cad_error:
                raise ValueError(
                    f"FoundationPose failed: {foundationpose_error}; "
                    f"visible CAD fit failed: {cad_error}"
                ) from cad_error

    def _fit_visible_cad(
        self,
        depth: np.ndarray,
        mask: np.ndarray,
        expected: np.ndarray,
        *,
        selected_pixels: int | None,
        roi: list[int] | None,
    ) -> np.ndarray:
        """Fit the observed exposed surface to the supplied CAD housing."""
        if self._occupancy_matcher is None:
            raise ValueError("Partial CAD pose fitting is not configured")
        valid = mask & np.isfinite(depth) & (depth > 0)
        world = self.world_camera[:3, 3] + (
            self._world_rays[valid] * depth[valid, None]
        )
        observed = (world - expected[:3, 3]) @ expected[:3, :3]
        origin = (self.world_camera[:3, 3] - expected[:3, 3]) @ (
            expected[:3, :3]
        )
        bounds = np.asarray(
            self.settings["occupancy_usb_bounds_m"], dtype=float
        )
        matched = self._occupancy_matcher.match(
            observed,
            origin,
            bounds,
            selected_pixels or int(np.count_nonzero(mask)),
        )
        parameters = np.asarray(
            matched.evidence["local_alignment_translation_m"], dtype=float
        )
        rotation = transform.Rotation.from_rotvec(
            np.asarray(
                matched.evidence["local_alignment_rotation_rad"], dtype=float
            )
        ).as_matrix()
        fitted = expected.copy()
        fitted[:3, :3] = expected[:3, :3] @ rotation
        fitted[:3, 3] = expected[:3, 3] + expected[:3, :3] @ parameters
        live_scene.rigid(fitted)
        if roi is not None:
            evidence = self.occupancy_evidence[tuple(roi)]
            evidence.update(
                matched.evidence,
                occupied=True,
                pose_measured=True,
                pose_measurement_method="visible_cad_icp",
            )
        return fitted

    def inspect_depth(
        self, frame: camera.Frame, *, offline: bool = False
    ) -> dict[str, Any]:
        """Inspect every slot independently without arms or a pose service.

        Args:
            frame: Original aligned head-camera capture.
            offline: Explicit saved-frame analysis, never live task evidence.

        Returns:
            Per-slot depth decisions, CAD support, failures and capture source.
        """
        if (
            frame.depth is None
            or frame.depth_scale_m is None
            or not frame.depth_aligned_to_color
        ):
            raise ValueError("Depth inspection requires aligned head depth")
        if not offline and not 0 <= time.time() - frame.timestamp <= (
            self.maximum_age_s
        ):
            raise ValueError("Depth inspection capture is stale or future")
        started = time.monotonic()
        depth = frame.depth.astype(float) * frame.depth_scale_m
        intrinsics, distortion = self._intrinsics(frame)
        self._prepare_capture(frame, depth, intrinsics, distortion)
        fixtures = self._fixtures(frame.color, intrinsics, distortion)
        checks = []
        for name in live_scene.FIXTURES:
            self._validate_fixture_reference(name, fixtures[name])
            spec = self.settings["fixtures"][name]
            entries = (
                spec["slots"]
                if name != "detector"
                else [{"roi_xyxy": spec["roi_xyxy"]}]
            )
            for entry in entries:
                roi = entry["roi_xyxy"]
                result = {
                    "fixture": name,
                    "slot": entry.get("slot"),
                    "roi_xyxy": roi,
                }
                try:
                    occupied, _ = self._occupancy(depth, roi)
                    result.update(passed=True, occupied=occupied)
                except ValueError as error:
                    result.update(passed=False, reason=str(error))
                result.update(self.occupancy_evidence.get(tuple(roi), {}))
                checks.append(result)
        fresh = offline or (
            0 <= time.time() - frame.timestamp <= self.maximum_age_s
        )
        return {
            "schema": "usb_depth_occupancy_check_v1",
            "success": all(item["passed"] for item in checks) and fresh,
            "offline_reanalysis": offline,
            "frame_id": frame.frame_id,
            "captured_at_unix_s": frame.timestamp,
            "capture_within_live_age": not offline and fresh,
            "processing_s": time.monotonic() - started,
            "checks": checks,
            "pointcloud_occupancy": self.settings.get("pointcloud_occupancy"),
            "registration": getattr(self, "registration_evidence", None),
            "inventory_verified": False,
            "physical_acceptance_updated": False,
            "motion_commands_sent": 0,
            "gripper_commands_sent": 0,
            "controller_settings_changed": False,
            "tool_switches": 0,
        }
