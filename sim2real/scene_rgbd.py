"""Register marked fixtures, measure occupancy, and fit the active USB CAD.

The native provider requires a measured empty-workcell RGB-D reference and
one visible ArUco marker rigidly attached to each fixed fixture. It uses live
depth to distinguish empty slots, and the existing FoundationPose /estimate
service to fit the active USB. A failed fit, ambiguous occupancy, missing
marker or changed fixture aborts the observation.
"""

from __future__ import annotations

import hashlib
import io
import json
import urllib.error
import urllib.parse
import urllib.request
from collections import abc
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from common import paths
from perception import detector_vision
from sim2real import camera
from sim2real import live_scene
from sim2real import usb_plan

REAL_LAMP_GREEN_BLUE_HUE_SPLIT = 95


class RealLampClassifier(detector_vision.LampClassifier):
    """Workcell lamp classifier calibrated for cyan-shifted green LEDs."""

    def classify(self, image: np.ndarray | None) -> dict[str, Any]:
        """Classify lamp pixels with a 95-degree HSV green/blue split."""
        result = {
            "state": "unknown",
            "visible": False,
            "template_similarity": 0.0,
            "green_pixels": 0,
            "blue_pixels": 0,
        }
        width, height = self.config["image_wh"]
        if image is None or image.shape != (height, width, 3):
            return {**result, "reason": "missing_or_wrong_image_size"}
        x0, y0, x1, y1 = self.context
        context = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        if context.std() < 3:
            return {**result, "reason": "uniform_or_occluded_context"}
        score = max(
            float(cv2.matchTemplate(context, ref, cv2.TM_CCOEFF_NORMED)[0, 0])
            for ref in self.references
        )
        result["template_similarity"] = score
        if (
            not np.isfinite(score)
            or score < self.config["minimum_template_similarity"]
        ):
            return {
                **result,
                "reason": "fixture_not_visible_or_ROI_misaligned",
            }
        lamp, gains = self._lamp_pixels(image)
        if lamp is None:
            return {**result, "reason": "unreliable_neutral_context"}
        hsv = cv2.cvtColor(lamp, cv2.COLOR_BGR2HSV)
        hue, saturation, value = cv2.split(hsv)
        usable = (saturation > 80) & (value > 100)
        split = REAL_LAMP_GREEN_BLUE_HUE_SPLIT
        green_mask = (hue >= 35) & (hue < split) & usable
        blue_mask = (hue >= split) & (hue < 130) & usable
        if gains is not None:
            rx0, ry0, rx1, ry1 = self.roi
            raw = image[ry0:ry1, rx0:rx1]
            raw_hsv = cv2.cvtColor(raw, cv2.COLOR_BGR2HSV)
            raw_hue, raw_saturation, _ = cv2.split(raw_hsv)
            green_agrees = (
                (raw_hue >= 35)
                & (raw_hue < split)
                & (raw_saturation > 80)
                & (raw[:, :, 0] < 250)
            )
            blue_agrees = (
                (raw_hue >= split)
                & (raw_hue < 130)
                & (raw_saturation > 80)
                & (raw[:, :, 1] < 250)
            )
            ambiguous = (green_mask & ~green_agrees) | (
                blue_mask & ~blue_agrees
            )
            green_mask &= green_agrees
            blue_mask &= blue_agrees
            if (
                np.count_nonzero(ambiguous) > 120
                and np.count_nonzero(green_mask) <= 120
                and np.count_nonzero(blue_mask) <= 150
            ):
                return {
                    **result,
                    "reason": "ambiguous_or_saturated_lamp_color",
                    "photometric_gain_bgr": gains,
                }
        green = int(green_mask.sum())
        blue = int(blue_mask.sum())
        state = (
            "blue"
            if blue > 150 and blue > 1.5 * green
            else "green"
            if green > 120 and green > 1.3 * blue
            else "off"
        )
        return {
            **result,
            "state": state,
            "visible": True,
            "green_pixels": green,
            "blue_pixels": blue,
            "reason": "recorded_fixture_appearance_matches",
            "photometric_gain_bgr": gains,
        }

def service_health(settings: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Read FoundationPose model provenance without opening workcell devices."""
    with live_scene.open_service(
        settings["foundationpose_url"].rstrip("/") + "/health",
        timeout_s=settings["timeout_s"],
    ) as response:
        payload = response.read(2 * 1024 * 1024 + 1)
    if len(payload) > 2 * 1024 * 1024:
        raise ValueError("FoundationPose health response is too large")
    health = json.loads(payload)
    if (
        health.get("status") != "ok"
        or health.get("backend") != "sam3_foundationpose"
        or set(health.get("objects", [])) != {"usb", "tray"}
        or not isinstance(health.get("models"), dict)
    ):
        raise ValueError("FoundationPose service/model provenance is invalid")
    signature = hashlib.sha256(
        json.dumps(
            health["models"],
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    return health, signature


class RgbdSceneSource(live_scene.SceneSource):
    """Observe fixed calibrated fixtures and USBs from head RGB-D."""

    def __init__(
        self, config: dict[str, Any], *, load_reference: bool = True
    ) -> None:
        """Load measured geometry and an immutable empty-reference capture."""
        self.config = config
        self.settings = config["online_backend"]["scene"]
        super().__init__(
            maximum_age_s=self.settings["maximum_age_s"],
            minimum_confidence=self.settings["minimum_confidence"],
        )
        self.world_camera = live_scene.rigid(
            config["perception"]["T_world_head_camera"]
        )
        self._service_checked = False
        if load_reference:
            baseline = self._path(self.settings["empty_reference"])
            if (
                hashlib.sha256(baseline.read_bytes()).hexdigest()
                != (self.settings["empty_reference_sha256"])
            ):
                raise ValueError("Empty-workcell reference hash mismatch")
            with np.load(baseline, allow_pickle=False) as packet:
                self.empty_depth = packet["depth_m"].copy()
                self.reference_fixtures = json.loads(
                    str(packet["fixtures"].item())
                )
                self.reference_intrinsics = packet["intrinsics"].copy()
                self.reference_distortion = packet["distortion"].copy()
                self.reference_serial = str(packet["camera_serial"].item())
            if (
                self.reference_serial
                != config["perception"]["cameras"]["head"]["serial"]
            ):
                raise ValueError(
                    "Empty reference belongs to a different camera"
                )
        self.dictionary = cv2.aruco.getPredefinedDictionary(
            getattr(cv2.aruco, self.settings["marker_dictionary"])
        )
        self.detector = cv2.aruco.ArucoDetector(self.dictionary)
        self.profile = json.loads(
            self._path(config["detector"]["event_config"]).read_text()
        )
        self.classifier = RealLampClassifier(self.profile)

    @staticmethod
    def _path(value: str) -> Path:
        """Resolve resources independently of the invoking shell directory."""
        path = Path(value).expanduser()
        return path if path.is_absolute() else paths.REPO_ROOT / path

    def _check_service(self) -> None:
        """Verify the service model receipt before using a CAD pose."""
        _, signature = service_health(self.settings)
        if signature != self.settings["foundationpose_models_sha256"]:
            raise ValueError("FoundationPose CAD models differ from acceptance")
        self._service_checked = True

    def save_empty_reference(self, frame: camera.Frame, path: Path) -> str:
        """Save a user-arranged empty workcell, without asserting acceptance."""
        if (
            frame.depth is None
            or frame.depth_scale_m is None
            or not frame.depth_aligned_to_color
        ):
            raise ValueError("Aligned depth is required for an empty reference")
        intrinsics, distortion = self._intrinsics(frame)
        fixtures = self._fixtures(frame.color, intrinsics, distortion)
        with path.open("xb") as stream:
            np.savez_compressed(
                stream,
                depth_m=frame.depth.astype(float) * frame.depth_scale_m,
                intrinsics=intrinsics,
                distortion=distortion,
                fixtures=np.array(
                    json.dumps(
                        {
                            name: value.tolist()
                            for name, value in fixtures.items()
                        }
                    )
                ),
                camera_serial=np.array(
                    self.config["perception"]["cameras"]["head"]["serial"]
                ),
                captured_at_unix_s=np.array(frame.timestamp),
                color_bgr=frame.color,
            )
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def _fixtures(
        self, image: np.ndarray, intrinsics: np.ndarray, distortion: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Fit marker corners and reject missing or ambiguous markers."""
        corners, identities, _ = self.detector.detectMarkers(image)
        if identities is None:
            raise ValueError("No fixture markers are visible")
        identities = identities.ravel().tolist()
        result = {}
        for name, spec in self.settings["fixtures"].items():
            marker_id = spec["marker_id"]
            if identities.count(marker_id) != 1:
                raise ValueError(f"{name} marker is missing or duplicated")
            half = float(spec["marker_size_m"]) / 2
            points = np.array(
                [
                    [-half, half, 0],
                    [half, half, 0],
                    [half, -half, 0],
                    [-half, -half, 0],
                ],
                dtype=np.float64,
            )
            pixels = corners[identities.index(marker_id)].reshape(4, 2)
            solved, rotation, position = cv2.solvePnP(
                points,
                pixels,
                intrinsics,
                distortion,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if not solved or position[2, 0] <= 0:
                raise ValueError(f"{name} marker pose cannot be solved")
            projected, _ = cv2.projectPoints(
                points, rotation, position, intrinsics, distortion
            )
            residual = np.linalg.norm(
                projected.reshape(4, 2) - pixels, axis=1
            ).max()
            if residual > self.settings["marker_reprojection_limit_px"]:
                raise ValueError(
                    f"{name} marker reprojection error is too large"
                )
            camera_marker = np.eye(4)
            camera_marker[:3, :3] = cv2.Rodrigues(rotation)[0]
            camera_marker[:3, 3] = position[:, 0]
            result[name] = (
                self.world_camera
                @ camera_marker
                @ live_scene.rigid(spec["T_marker_fixture"])
            )
        return result

    @staticmethod
    def _intrinsics(frame: camera.Frame) -> tuple[np.ndarray, np.ndarray]:
        """Use the actual aligned head camera calibration and distortion."""
        fx, fy, cx, cy = frame.color_intrinsics
        intrinsics = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        metadata = frame.color_distortion or {}
        coefficients = np.asarray(metadata.get("coeffs", [0] * 5), dtype=float)
        model = metadata.get("model", "").removeprefix("distortion.")
        if (
            coefficients.shape != (5,)
            or not np.isfinite(coefficients).all()
            or (
                np.any(np.abs(coefficients) > 1e-9)
                and model not in ("brown_conrady", "modified_brown_conrady")
            )
        ):
            raise ValueError("Unsupported nonzero camera distortion")
        return intrinsics, coefficients

    def _roi(self, value: list[int], shape: tuple[int, ...]) -> np.ndarray:
        """Require measured pixel boxes fully inside the aligned capture."""
        x0, y0, x1, y1 = value
        if (
            any(type(x) is not int for x in value)
            or not 0 <= x0 < x1 <= shape[1]
            or not 0 <= y0 < y1 <= shape[0]
        ):
            raise ValueError("Measured ROI leaves the head image")
        mask = np.zeros(shape[:2], dtype=bool)
        mask[y0:y1, x0:x1] = True
        return mask

    def _occupancy(
        self, depth: np.ndarray, roi: list[int]
    ) -> tuple[bool, np.ndarray]:
        """Distinguish occupied, observed empty and unknown depth regions."""
        selected = self._roi(roi, depth.shape)
        valid = (
            selected
            & np.isfinite(depth)
            & (depth > 0)
            & np.isfinite(self.empty_depth)
            & (self.empty_depth > 0)
        )
        if (
            valid.sum() / selected.sum()
            < self.settings["minimum_depth_fraction"]
        ):
            raise ValueError("Slot depth is missing or occluded")
        difference = self.empty_depth - depth
        if (
            np.count_nonzero(
                valid & (difference < -self.settings["empty_depth_tolerance_m"])
            )
            > self.settings["empty_maximum_changed_pixels"]
        ):
            raise ValueError("Empty reference and live slot geometry disagree")
        foreground = valid & (
            difference > self.settings["occupied_depth_threshold_m"]
        )
        changed = int(foreground.sum())
        if changed <= self.settings["empty_maximum_changed_pixels"]:
            return False, foreground
        if changed < self.settings["occupied_minimum_pixels"]:
            raise ValueError("Slot occupancy is ambiguous")
        return True, foreground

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
        """Require an unambiguous, geometry-validated FoundationPose USB fit."""
        del selected_pixels, roi
        self._check_service()
        packet = io.BytesIO()
        metadata = frame.color_distortion or {}
        # Keep the NPZ schema and avoid full-frame compression on loopback.
        host = urllib.parse.urlsplit(
            self.settings["foundationpose_url"]
        ).hostname
        local = host in ("localhost", "127.0.0.1", "::1")
        save_packet = np.savez if local else np.savez_compressed
        save_packet(
            packet,
            object=np.array("usb"),
            rgb=np.ascontiguousarray(frame.color[:, :, ::-1]),
            depth=depth.astype(np.float32),
            K=intrinsics,
            mask=mask.astype(np.uint8),
            distortion_model=np.array(metadata.get("model", "none")),
            distortion_coeffs=np.asarray(metadata.get("coeffs", [0] * 5)),
        )

        request = urllib.request.Request(
            self.settings["foundationpose_url"].rstrip("/") + "/estimate",
            data=packet.getvalue(),
            headers={"Content-Type": "application/octet-stream"},
            method="POST",
        )
        try:
            with live_scene.open_service(
                request, timeout_s=self.settings["timeout_s"]
            ) as response:
                payload = response.read(2 * 1024 * 1024 + 1)
        except urllib.error.HTTPError as error:
            detail = error.read(4097).decode("utf-8", errors="replace")
            raise ValueError(
                f"FoundationPose /estimate returned HTTP {error.code}: "
                f"{detail[:4096]}"
            ) from error
        if len(payload) > 2 * 1024 * 1024:
            raise ValueError("FoundationPose response is too large")
        result = json.loads(payload)
        if (
            result.get("backend") != "sam3_foundationpose"
            or result.get("object") != "usb"
        ):
            raise ValueError("Unexpected FoundationPose model or response")
        accepted = []
        for candidate in result.get("candidates", []):
            quality = candidate["quality"]
            metrics = np.asarray(
                [
                    quality["depth_support"],
                    quality["mask_coverage"],
                    quality["median_depth_error_m"],
                    quality["p90_depth_error_m"],
                ],
                dtype=float,
            )
            if (
                not np.isfinite(metrics).all()
                or quality["depth_support"] < 64
                or quality["mask_coverage"] < 0.7
                or not 0 <= quality["median_depth_error_m"] <= 0.003
                or not 0 <= quality["p90_depth_error_m"] <= 0.008
            ):
                continue
            camera_usb = live_scene.rigid(candidate["T_camera_object"])
            if camera_usb[2, 3] <= 0:
                continue
            world_usb = self.world_camera @ camera_usb
            distance, angle = live_scene.errors(expected, world_usb)
            if (
                distance <= self.settings["pose_prior_translation_m"]
                and angle <= self.settings["pose_prior_rotation_rad"]
            ):
                accepted.append(world_usb)
        if not accepted:
            raise ValueError("No verified CAD pose matches the selected USB")
        for alternative in accepted[1:]:
            distance, angle = live_scene.errors(accepted[0], alternative)
            if distance > 0.002 or angle > np.deg2rad(3):
                raise ValueError("USB pose hypotheses are ambiguous")
        return accepted[0]

    def allow_registered_pose_fallback(self, roi: list[int]) -> bool:
        """Return whether a measured slot pose may replace an active fit."""
        del roi
        return False

    def _prepare_capture(
        self,
        frame: camera.Frame,
        depth: np.ndarray,
        intrinsics: np.ndarray,
        distortion: np.ndarray,
    ) -> None:
        """Check capture geometry against the measured empty reference."""
        del frame
        if depth.shape != self.empty_depth.shape:
            raise ValueError("Head capture differs from the empty reference")
        if not np.allclose(intrinsics, self.reference_intrinsics, atol=1e-6):
            raise ValueError("Head camera intrinsics changed")
        if not np.allclose(distortion, self.reference_distortion, atol=1e-9):
            raise ValueError("Head camera distortion changed")

    def _validate_fixture_reference(self, name: str, pose: np.ndarray) -> None:
        """Reject fixture movement when occupancy uses a fixed reference."""
        distance, angle = live_scene.errors(
            pose, live_scene.rigid(self.reference_fixtures[name])
        )
        if (
            distance > self.settings["reference_fixture_tolerance_m"]
            or angle > self.settings["reference_fixture_tolerance_rad"]
        ):
            raise ValueError(f"{name} moved relative to empty reference")

    def observe(
        self, frames: abc.Mapping[str, camera.Frame], context: dict[str, Any]
    ) -> live_scene.Observation:
        """Observe all occupancy and independently fit the active USB pose."""
        frame = frames["head"]
        if not self._service_checked:
            self._check_service()
        if (
            frame.depth is None
            or frame.depth_scale_m is None
            or not frame.depth_aligned_to_color
        ):
            raise ValueError(
                "Aligned head depth and its measured scale are required"
            )
        depth = frame.depth.astype(float) * frame.depth_scale_m
        intrinsics, distortion = self._intrinsics(frame)
        self._prepare_capture(frame, depth, intrinsics, distortion)
        fixtures = self._fixtures(frame.color, intrinsics, distortion)
        document: dict[str, Any] = {
            "schema": live_scene.SCHEMA,
            "frame": "world",
            "frame_id": str(
                getattr(frame, "frame_id", None) or frame.timestamp
            ),
            "captured_at_unix_s": frame.timestamp,
            "fixture_pose_source": self.settings.get(
                "fixture_pose_source", "live_registration"
            ),
            "fixtures": {},
            "objects": [],
        }
        active = context.get("active_usb_id")
        evidence = {"observed": True, "confidence": 1.0}
        detector_mask = None
        tray_identities: set[str] = set()
        tray_occupied: set[str] = set()
        tray_occupied_count = 0
        for name in live_scene.FIXTURES:
            self._validate_fixture_reference(name, fixtures[name])
            spec = self.settings["fixtures"][name]
            fixture = {**evidence, "T_world_fixture": fixtures[name].tolist()}
            document["fixtures"][name] = fixture
            entries = (
                spec["slots"]
                if name != "detector"
                else [
                    {
                        "roi_xyxy": spec["roi_xyxy"],
                        "T_fixture_usb_target": self.config["online_backend"][
                            "T_detector_usb_target"
                        ],
                    }
                ]
            )
            if name != "detector":
                fixture["slots"] = []
            for entry in entries:
                slot = entry.get("slot")
                pose_fallback_error = None
                try:
                    occupied, mask = self._occupancy(depth, entry["roi_xyxy"])
                except ValueError as error:
                    raise ValueError(
                        f"{name} slot {slot}: {error}"
                    ) from error
                if slot is not None:
                    if name == "output" and "output_mapping" in context:
                        slot = list(
                            usb_plan.logical_slot(
                                tuple(slot), context["output_mapping"]
                            )
                        )
                    identity = f"usb_{slot[0] * 4 + slot[1]}"
                    tray_identities.add(identity)
                    if occupied:
                        tray_occupied.add(identity)
                        tray_occupied_count += 1
                else:
                    identity = (
                        active or self.settings["initial_detector_usb_id"]
                    )
                    if (
                        occupied
                        and identity is None
                        and not context.get("held")
                        and tray_identities
                    ):
                        missing = sorted(tray_identities - tray_occupied)
                        if (
                            len(missing) == 1
                            and tray_occupied_count
                            == len(tray_identities) - 1
                        ):
                            identity = missing[0]
                target = fixtures[name] @ live_scene.rigid(
                    entry["T_fixture_usb_target"]
                )
                if name == "detector":
                    fixture["occupant"] = identity if occupied else None
                    detector_mask = mask
                else:
                    fixture["slots"].append(
                        {
                            **evidence,
                            "slot": slot,
                            "T_world_usb_target": target.tolist(),
                            "occupant": identity if occupied else None,
                        }
                    )
                if occupied:
                    if identity is None:
                        raise ValueError(
                            "Initial detector identity is not measured"
                        )
                    row = int(identity.removeprefix("usb_"))
                    measured = identity == active and context.get(
                        "fit_active_pose", True
                    )
                    occupancy_evidence = getattr(
                        self, "occupancy_evidence", None
                    )
                    if measured and occupancy_evidence is not None:
                        occupancy = occupancy_evidence[
                            tuple(entry["roi_xyxy"])
                        ]
                        try:
                            fitted = self._fit(
                                frame,
                                depth,
                                mask,
                                target,
                                intrinsics,
                                selected_pixels=int(
                                    occupancy["selected_pixels"]
                                ),
                                roi=entry["roi_xyxy"],
                            )
                        except (OSError, ValueError) as error:
                            if not self.allow_registered_pose_fallback(
                                entry["roi_xyxy"]
                            ):
                                raise
                            fitted = target
                            measured = False
                            pose_source = (
                                "registered_slot_after_bundle_occupancy"
                            )
                            pose_fallback_error = str(error)
                        else:
                            pose_source = "independent_fit"
                    elif measured:
                        try:
                            fitted = self._fit(
                                frame, depth, mask, target, intrinsics
                            )
                        except (OSError, ValueError) as error:
                            if not self.allow_registered_pose_fallback(
                                entry["roi_xyxy"]
                            ):
                                raise
                            fitted = target
                            measured = False
                            pose_source = (
                                "registered_slot_after_bundle_occupancy"
                            )
                            pose_fallback_error = str(error)
                        else:
                            pose_source = "independent_fit"
                    else:
                        fitted = target
                        pose_source = "registered_slot_unrequested"
                    document["objects"].append(
                        {
                            **evidence,
                            "id": identity,
                            "slot": [row // 4, row % 4],
                            "location": name,
                            "T_world_usb": fitted.tolist(),
                            "pose_measured": measured,
                            "pose_source": pose_source,
                            **(
                                {"pose_fallback_error": pose_fallback_error}
                                if pose_fallback_error is not None
                                else {}
                            ),
                        }
                    )
        held = context.get("held")
        if held:
            expected = live_scene.rigid(held["T_world_usb_prediction"])
            # Crop using measured geometry. Prediction only selects a region;
            # CAD/depth registration remains the returned pose evidence.
            ys, xs = np.indices(depth.shape)
            pixels = np.stack([xs, ys], axis=-1).astype(np.float64)
            normalized = cv2.undistortPoints(
                pixels.reshape(-1, 1, 2), intrinsics, distortion
            ).reshape(*depth.shape, 2)
            camera_points = np.dstack(
                [
                    normalized[:, :, 0] * depth,
                    normalized[:, :, 1] * depth,
                    depth,
                ]
            )
            world_points = (
                camera_points @ self.world_camera[:3, :3].T
                + self.world_camera[:3, 3]
            )
            local = (world_points - expected[:3, 3]) @ expected[:3, :3]
            half = np.asarray(self.settings["usb_half_extents_m"])
            mask = (
                np.all(
                    np.abs(local) <= half + self.settings["held_mask_margin_m"],
                    axis=-1,
                )
                & np.isfinite(depth)
                & (depth > 0)
            )
            fitted = self._fit(frame, depth, mask, expected, intrinsics)
            identity = held["id"]
            index = int(identity.removeprefix("usb_"))
            document["objects"].append(
                {
                    **evidence,
                    "id": identity,
                    "slot": [index // 4, index % 4],
                    "location": held["role"],
                    "T_world_usb": fitted.tolist(),
                    "pose_measured": True,
                }
            )
        document["lamp"] = self.classifier.classify(frame.color)
        if detector_mask is None:
            raise ValueError("Detector was not observed")
        return self.parse(document)
