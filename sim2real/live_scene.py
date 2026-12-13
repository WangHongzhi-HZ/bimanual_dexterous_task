"""Validate fresh, complete workcell observations without simulator state."""

from __future__ import annotations

import dataclasses
import http.client
import io
import ipaddress
import json
import math
import time
import urllib.parse
import urllib.request
from collections import abc
from typing import Any
from typing import Protocol

import numpy as np
from scipy.spatial import transform

from sim2real import camera

SCHEMA = "usb_workcell_observation_v1"
FIXTURES = ("source", "output", "detector")
LOCATIONS = (*FIXTURES, "source_arm", "destination_arm")
USB_SYMMETRY_FLIP = np.diag([-1.0, 1.0, -1.0, 1.0])


def open_service(
    request: urllib.request.Request | str, *, timeout_s: float
) -> http.client.HTTPResponse:
    """Reach local workcell services directly despite host HTTP proxies."""
    url = (
        request.full_url
        if isinstance(request, urllib.request.Request)
        else request
    )
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("Workcell services require an HTTP(S) URL")
    try:
        address = ipaddress.ip_address(parts.hostname)
        direct = address.is_loopback or address.is_private
    except ValueError:
        direct = parts.hostname == "localhost" or parts.hostname.endswith(
            ".local"
        )
    if direct:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(request, timeout=timeout_s)
    return urllib.request.urlopen(request, timeout=timeout_s)


def rigid(value: object) -> np.ndarray:
    """Require a finite transform mapping child coordinates into its parent."""
    matrix = np.asarray(value, dtype=float)
    if (
        matrix.shape != (4, 4)
        or not np.isfinite(matrix).all()
        or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8)
        or not np.allclose(
            matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-6
        )
        or not np.isclose(np.linalg.det(matrix[:3, :3]), 1, atol=1e-6)
    ):
        raise ValueError("Expected a finite SE(3) transform")
    return matrix


def pose_matrix(pose: abc.Sequence[float]) -> np.ndarray:
    """Convert controller metres and XYZ Euler radians to a rigid matrix."""
    values = np.asarray(pose, dtype=float)
    if values.shape != (6,) or not np.isfinite(values).all():
        raise ValueError("Expected six finite controller pose values")
    matrix = np.eye(4)
    matrix[:3, :3] = transform.Rotation.from_euler(
        "xyz", values[3:]
    ).as_matrix()
    matrix[:3, 3] = values[:3]
    return matrix


def pose_values(matrix: np.ndarray) -> tuple[float, ...]:
    """Convert a validated transform into a controller pose."""
    matrix = rigid(matrix)
    angles = transform.Rotation.from_matrix(matrix[:3, :3]).as_euler("xyz")
    return tuple(float(x) for x in (*matrix[:3, 3], *angles))


def errors(first: np.ndarray, second: np.ndarray) -> tuple[float, float]:
    """Return translation distance in metres and rotation in radians."""
    delta = np.linalg.inv(rigid(first)) @ rigid(second)
    return (
        float(np.linalg.norm(delta[:3, 3])),
        float(transform.Rotation.from_matrix(delta[:3, :3]).magnitude()),
    )


def symmetric_usb_errors(
    first: np.ndarray, second: np.ndarray
) -> tuple[float, float]:
    """Return translation error and minimum 0/180-deg USB vertical rotation."""
    first_pose = rigid(first)
    second_pose = rigid(second)
    distance, direct_angle = errors(first_pose, second_pose)
    _, flipped_angle = errors(first_pose, second_pose @ USB_SYMMETRY_FLIP)
    return distance, min(direct_angle, flipped_angle)


def closest_symmetric_usb_pose(
    target_usb: np.ndarray,
    relative: np.ndarray,
    reference_tcp: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int, float, float]:
    """Choose between 0-deg and 180-deg USB yaw to minimize TCP rotation.

    The USB CAD frame has its vertical insertion axis along +Y, so rotating by
    180 degrees around +Y preserves slot centre and insertion height while
    avoiding unnecessary 180-degree wrist twists between fixtures.
    """
    usb_zero = rigid(target_usb)
    usb_flipped = usb_zero @ USB_SYMMETRY_FLIP
    relative_inverse = np.linalg.inv(rigid(relative))
    reference = rigid(reference_tcp)

    tcp_zero = usb_zero @ relative_inverse
    tcp_flipped = usb_flipped @ relative_inverse
    angle_zero = errors(reference, tcp_zero)[1]
    angle_flipped = errors(reference, tcp_flipped)[1]
    if angle_flipped < angle_zero:
        return (
            usb_flipped,
            tcp_flipped,
            180,
            angle_flipped,
            angle_zero,
        )
    return (
        usb_zero,
        tcp_zero,
        0,
        angle_zero,
        angle_flipped,
    )


@dataclasses.dataclass(frozen=True)
class Usb:
    """An observed USB with a stable paired-slot identity."""

    identity: str
    slot: tuple[int, int]
    location: str
    world_pose: np.ndarray
    pose_measured: bool = True
    pose_source: str = "independent_fit"


@dataclasses.dataclass(frozen=True)
class Observation:
    """Complete inventory and fixture registration from one camera capture."""

    frame_id: str
    captured_at: float
    fixtures: dict[str, np.ndarray]
    slots: dict[str, dict[tuple[int, int], np.ndarray]]
    objects: dict[str, Usb]
    lamp: dict[str, Any]
    fixture_pose_source: str = "live_registration"

    def occupant(self, location: str) -> Usb | None:
        """Return the only occupant of a detector or gripper."""
        found = [
            usb for usb in self.objects.values() if usb.location == location
        ]
        if len(found) > 1:
            raise ValueError(f"Multiple USBs occupy {location}")
        return found[0] if found else None


class ObservationSource(Protocol):
    """A source of independently observed workcell evidence."""

    def observe(
        self, frames: abc.Mapping[str, camera.Frame], context: dict[str, Any]
    ) -> Observation:
        """Observe a capture, using context only to select image regions."""


class SceneSource:
    """Reject incomplete, stale, duplicated or inconsistent scene evidence."""

    def __init__(
        self, *, maximum_age_s: float = 1.0, minimum_confidence: float = 0.9
    ) -> None:
        """Set freshness and confidence bounds for captured data."""
        if not math.isfinite(maximum_age_s) or maximum_age_s <= 0:
            raise ValueError("maximum_age_s must be finite and positive")
        if not 0 < minimum_confidence <= 1:
            raise ValueError("minimum_confidence must be in (0, 1]")
        self.maximum_age_s = maximum_age_s
        self.minimum_confidence = minimum_confidence
        self._last_frame: str | None = None
        self._last_timestamp = float("-inf")

    def parse(self, document: dict[str, Any]) -> Observation:
        """Validate all 24 slots and all 12 paired identities atomically."""
        if document.get("schema") != SCHEMA:
            raise ValueError("Unsupported workcell observation schema")
        if document.get("frame") != "world":
            raise ValueError("Scene poses must use the calibrated world frame")
        frame_id = document.get("frame_id")
        stamp = document.get("captured_at_unix_s")
        if not isinstance(frame_id, str) or not frame_id:
            raise ValueError("A camera frame identity is required")
        if type(stamp) not in (int, float) or not math.isfinite(stamp):
            raise ValueError(
                f"Scene capture has invalid timestamp ({frame_id})"
            )
        age = time.time() - stamp
        if frame_id == self._last_frame:
            reason = "duplicated"
        elif stamp <= self._last_timestamp:
            reason = "out of order"
        elif age < 0:
            reason = "future dated"
        elif age > self.maximum_age_s:
            reason = "stale"
        else:
            reason = None
        if reason:
            raise ValueError(
                f"Scene capture is {reason} (frame={frame_id}, "
                f"age={age:.3f}s, limit={self.maximum_age_s:.3f}s, "
                f"timestamp={stamp:.6f}, previous={self._last_timestamp:.6f})"
            )
        expected = {(row, column) for row in range(3) for column in range(4)}
        fixtures = {}
        slots: dict[str, dict[tuple[int, int], np.ndarray]] = {
            "source": {},
            "output": {},
        }
        occupancy = {}
        for name in FIXTURES:
            item = document["fixtures"][name]
            self._evidence(item)
            fixtures[name] = rigid(item["T_world_fixture"])
            if name == "detector":
                occupancy[(name, None)] = item["occupant"]
                continue
            for entry in item["slots"]:
                slot = self._slot(entry["slot"])
                self._evidence(entry)
                if slot in slots[name]:
                    raise ValueError(f"Duplicate {name} slot")
                slots[name][slot] = rigid(entry["T_world_usb_target"])
                occupancy[(name, slot)] = entry["occupant"]
            if set(slots[name]) != expected:
                raise ValueError(f"All 12 {name} slots must be observed")
        objects = {}
        occupied = set()
        for item in document["objects"]:
            self._evidence(item)
            slot = self._slot(item["slot"])
            identity = f"usb_{slot[0] * 4 + slot[1]}"
            location = item["location"]
            if (
                item["id"] != identity
                or identity in objects
                or location not in LOCATIONS
            ):
                raise ValueError("USB identity or location is inconsistent")
            key = (location, slot if location in slots else None)
            if key in occupied:
                raise ValueError("Multiple USBs occupy the same location")
            occupied.add(key)
            if location in FIXTURES and occupancy.get(key) != identity:
                raise ValueError("USB identity differs from slot occupancy")
            objects[identity] = Usb(
                identity,
                slot,
                location,
                rigid(item["T_world_usb"]),
                item.get("pose_measured") is True,
                str(item.get("pose_source", "independent_fit")),
            )
        if set(objects) != {f"usb_{index}" for index in range(12)}:
            raise ValueError("Exactly 12 unique paired USB identities required")
        for key, identity in occupancy.items():
            if identity is not None and (
                identity not in objects or key not in occupied
            ):
                raise ValueError("Occupancy has no matching observed USB")
        lamp = document["lamp"]
        if lamp.get("visible") is not True or lamp.get("state") not in (
            "off",
            "green",
            "blue",
        ):
            raise ValueError("Fresh, visible lamp evidence is required")
        observation = Observation(
            frame_id,
            float(stamp),
            fixtures,
            slots,
            objects,
            dict(lamp),
            document.get("fixture_pose_source", "live_registration"),
        )
        for location in ("detector", "source_arm", "destination_arm"):
            observation.occupant(location)
        self._last_frame = frame_id
        self._last_timestamp = float(stamp)
        return observation

    def _evidence(self, item: dict[str, Any]) -> None:
        """Require positive observation evidence, including for empty slots."""
        confidence = item.get("confidence")
        if (
            item.get("observed") is not True
            or isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not self.minimum_confidence <= confidence <= 1
        ):
            raise ValueError(
                "Unknown, occluded or low-confidence scene element"
            )

    @staticmethod
    def _slot(value: object) -> tuple[int, int]:
        """Reject ambiguous or out-of-range paired-slot indices."""
        if (
            not isinstance(value, list)
            or len(value) != 2
            or any(type(index) is not int for index in value)
            or not 0 <= value[0] < 3
            or not 0 <= value[1] < 4
        ):
            raise ValueError("Slots use zero-based [row 0..2, column 0..3]")
        return value[0], value[1]


class HttpSceneSource(SceneSource):
    """Send current RGB-D to a scene service with a request deadline."""

    def __init__(self, config: dict[str, Any]) -> None:
        """Configure a complete-scene endpoint, distinct from /estimate."""
        super().__init__(
            maximum_age_s=float(config["maximum_age_s"]),
            minimum_confidence=float(config["minimum_confidence"]),
        )
        self.url = str(config["url"]).rstrip("/")
        self.timeout_s = float(config["timeout_s"])
        if (
            not self.url.startswith(("http://", "https://"))
            or not 0 < self.timeout_s <= self.maximum_age_s
        ):
            raise ValueError("Scene URL or bounded HTTP timeout is invalid")

    def observe(
        self, frames: abc.Mapping[str, camera.Frame], context: dict[str, Any]
    ) -> Observation:
        """Request poses for the supplied camera capture, never cached poses."""
        head = frames["head"]
        if not 0 <= time.time() - head.timestamp <= self.maximum_age_s:
            raise ValueError("The supplied head frame is stale or future dated")
        arrays: dict[str, Any] = {
            "context": np.array(json.dumps(context, allow_nan=False))
        }
        capture_id = str(time.time_ns())
        arrays["capture_id"] = np.array(capture_id)
        for name, frame in frames.items():
            if frame.depth is None or frame.color_intrinsics is None:
                raise ValueError(f"{name} has no aligned RGB-D calibration")
            arrays[f"{name}_bgr"] = frame.color
            arrays[f"{name}_depth"] = frame.depth
            arrays[f"{name}_metadata"] = np.array(
                json.dumps(
                    {
                        "captured_at_unix_s": frame.timestamp,
                        "intrinsics": frame.color_intrinsics,
                        "depth_scale_m": frame.depth_scale_m,
                        "distortion": frame.color_distortion,
                        "depth_aligned_to_color": frame.depth_aligned_to_color,
                    },
                    allow_nan=False,
                )
            )
        packet = io.BytesIO()
        np.savez_compressed(packet, **arrays)
        request = urllib.request.Request(
            f"{self.url}/observe",
            data=packet.getvalue(),
            headers={"Content-Type": "application/octet-stream"},
            method="POST",
        )
        with open_service(request, timeout_s=self.timeout_s) as response:
            data = response.read(4 * 1024 * 1024 + 1)
        if len(data) > 4 * 1024 * 1024:
            raise ValueError("Scene response exceeds the size limit")
        document = json.loads(data)
        if document.get("capture_id") != capture_id:
            raise ValueError(
                "Scene service returned a different camera capture"
            )
        if document.get("captured_at_unix_s") != head.timestamp or (
            head.frame_id is not None
            and document.get("frame_id") != head.frame_id
        ):
            raise ValueError("Scene service changed the head capture identity")
        # Transport time also counts against capture freshness.
        return self.parse(document)
