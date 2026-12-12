"""Match partial USB depth to CAD occupancy without estimating a grasp."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import numpy as np
from scipy import optimize
from scipy.spatial import cKDTree
from scipy.spatial import transform

from common import paths
from sim2real import camera
from sim2real import supplied_calibration

SCHEMA = "usb_cad_occupancy_icp_v1"
MAXIMUM_TRANSLATION_M = 0.012


def load_capture(path: Path) -> camera.Frame:
    """Read a saved head capture without relabeling its original timestamp."""
    if path.is_dir():
        path = path / "head_rgbd.npz"
    with np.load(path, allow_pickle=False) as packet:
        metadata = json.loads(str(packet["metadata"]))
        return camera.Frame(
            color=packet["color_bgr"].copy(),
            depth=packet["depth"].copy(),
            **metadata,
        )


def mesh_path(settings: dict[str, Any]) -> Path:
    """Resolve the explicitly bound CAD surface file."""
    path = Path(settings["mesh"]).expanduser()
    return path if path.is_absolute() else paths.REPO_ROOT / path


def configuration() -> dict[str, Any]:
    """Bind the supplied visual housing with bounded partial-depth criteria."""
    root = ElementTree.parse(supplied_calibration.SOURCE_MODEL).getroot()
    mesh = root.find("./asset/mesh[@name='usb_visual_housing']")
    if mesh is None or not mesh.get("file"):
        raise ValueError("Supplied USB visual housing is missing")
    path = supplied_calibration.SOURCE_MODEL.parent / mesh.attrib["file"]
    return {
        "schema": SCHEMA,
        "mesh": str(path.resolve()),
        "mesh_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "minimum_points": 64,
        "minimum_image_fraction": 0.15,
        "minimum_inlier_fraction": 0.8,
        "minimum_model_coverage": 0.2,
        "maximum_correspondence_m": 0.002,
        "maximum_rmse_m": 0.0015,
        "maximum_translation_m": 0.01,
        "maximum_rotation_rad": 0.12,
    }


def validate_settings(
    settings: dict[str, Any], *, wrist_occlusion: bool = False
) -> None:
    """Reject unsupported or weakened occupancy matching criteria.

    Wrist-mounted cameras can deliberately accept a lower inlier fraction
    because the gripper occludes part of the USB housing. Scene occupancy
    keeps the stricter default.
    """
    if settings.get("schema") != SCHEMA:
        raise ValueError("Unsupported CAD point-cloud occupancy schema")
    minimum_inlier_fraction = 0.6 if wrist_occlusion else 0.8
    for name, low, high in (
        ("minimum_points", 64, 100000),
        ("minimum_image_fraction", 0.15, 1),
        ("minimum_inlier_fraction", minimum_inlier_fraction, 1),
        ("minimum_model_coverage", 0.2, 1),
        ("maximum_correspondence_m", 0.0001, 0.002),
        ("maximum_rmse_m", 0.0001, 0.0015),
        ("maximum_translation_m", 0.0001, MAXIMUM_TRANSLATION_M),
        ("maximum_rotation_rad", 0.0001, 0.12),
    ):
        value = settings.get(name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (float, int))
            or not np.isfinite(value)
            or not low <= value <= high
            or (name == "minimum_points" and type(value) is not int)
        ):
            raise ValueError(f"Invalid point-cloud occupancy setting: {name}")
    path = mesh_path(settings)
    if hashlib.sha256(path.read_bytes()).hexdigest() != settings.get(
        "mesh_sha256"
    ):
        raise ValueError("Point-cloud occupancy CAD hash differs")


def _surface(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Sample the delivered binary STL deterministically, in its CAD frame."""
    data = path.read_bytes()
    if len(data) < 84:
        raise ValueError("USB CAD is not a binary STL")
    count = int.from_bytes(data[80:84], "little")
    if count == 0 or len(data) != 84 + count * 50:
        raise ValueError("USB CAD binary STL size differs")
    dtype = np.dtype(
        [
            ("normal", "<f4", (3,)),
            ("vertices", "<f4", (3, 3)),
            ("attribute", "<u2"),
        ]
    )
    records = np.frombuffer(data, dtype=dtype, count=count, offset=84)
    triangles = records["vertices"].astype(float)
    cross = np.cross(
        triangles[:, 1] - triangles[:, 0],
        triangles[:, 2] - triangles[:, 0],
    )
    areas = np.linalg.norm(cross, axis=1)
    if not np.isfinite(triangles).all() or not areas.sum() > 0:
        raise ValueError("USB CAD surface is empty or nonfinite")
    rng = np.random.default_rng(0)
    indices = rng.choice(count, 24000, p=areas / areas.sum())
    weights = rng.random((len(indices), 2))
    flip = weights.sum(axis=1) > 1
    weights[flip] = 1 - weights[flip]
    chosen = triangles[indices]
    points = (
        chosen[:, 0]
        + (chosen[:, 1] - chosen[:, 0]) * weights[:, :1]
        + (chosen[:, 2] - chosen[:, 0]) * weights[:, 1:]
    )
    normals = cross[indices] / areas[indices, None]
    return points, normals


@dataclasses.dataclass(frozen=True)
class Match:
    """Occupancy support whose local alignment is not a measured USB pose."""

    inliers: np.ndarray
    evidence: dict[str, Any]


class UsbOccupancyMatcher:
    """Use bounded local CAD correspondences to verify positive occupancy."""

    def __init__(
        self, settings: dict[str, Any], *, wrist_occlusion: bool = False
    ) -> None:
        """Validate and sample the immutable USB housing once."""
        validate_settings(settings, wrist_occlusion=wrist_occlusion)
        self.settings = settings
        self.points, self.normals = _surface(mesh_path(settings))

    def visible_surface(
        self, origin: np.ndarray, bounds: np.ndarray
    ) -> np.ndarray:
        """Select CAD surfaces facing the camera in the exposed USB region."""
        visible = np.all(
            (self.points >= bounds[0] - 0.0005)
            & (self.points <= bounds[1] + 0.0005),
            axis=1,
        ) & (np.einsum("ij,ij->i", self.normals, origin - self.points) > 0)
        result = self.points[visible]
        if len(result) < 64:
            raise ValueError("Exposed USB CAD surface has insufficient support")
        return result

    def match(
        self,
        observed: np.ndarray,
        origin: np.ndarray,
        bounds: np.ndarray,
        selected_pixels: int,
        *,
        minimum_model_coverage: float | None = None,
    ) -> Match:
        """Fit local point-to-point correspondences and check both directions.

        Args:
            observed: Valid foreground points in the nominal USB CAD frame.
            origin: Camera origin in the nominal USB CAD frame.
            bounds: Exposed USB region in CAD coordinates, in metres.
            selected_pixels: Number of rays intersecting that region.
            minimum_model_coverage: Optional lower coverage bound for a
                tightly validated in-hand XY refinement.

        Returns:
            Inlier mask and quality evidence for positive occupancy.

        Raises:
            ValueError: Sparse, inconsistent, insufficiently covered or
                out-of-bounds geometry cannot establish positive occupancy.
        """
        spec = self.settings
        if (
            observed.ndim != 2
            or observed.shape[1] != 3
            or not np.isfinite(observed).all()
            or len(observed) < spec["minimum_points"]
            or selected_pixels <= 0
            or len(observed) / selected_pixels < spec["minimum_image_fraction"]
        ):
            raise ValueError(
                "Partial USB cloud has insufficient spatial support"
            )
        model = self.visible_surface(origin, bounds)
        tree = cKDTree(model)

        def residual(parameters: np.ndarray) -> np.ndarray:
            rotation = transform.Rotation.from_rotvec(
                parameters[3:]
            ).as_matrix()
            local = (observed - parameters[:3]) @ rotation
            _, indices = tree.query(local)
            # The prior stabilizes unobservable partial surfaces. Neither it
            # nor the resulting alignment is used as grasp-pose evidence.
            return np.concatenate(
                (
                    (local - model[indices]).ravel(),
                    parameters[:3] * 0.3,
                    parameters[3:] * 0.003,
                )
            )

        translation = spec["maximum_translation_m"]
        rotation = min(0.06, spec["maximum_rotation_rad"] / np.sqrt(3))
        limits = np.array([translation] * 3 + [rotation] * 3)
        fitted = optimize.least_squares(
            residual,
            np.zeros(6),
            bounds=(-limits, limits),
            loss="soft_l1",
            f_scale=0.001,
            max_nfev=35,
            diff_step=1e-4,
        )
        parameters = fitted.x.copy()
        unconstrained_shift = float(np.linalg.norm(parameters[:3]))
        if unconstrained_shift > spec["maximum_translation_m"]:
            parameters[:3] *= (
                spec["maximum_translation_m"] / unconstrained_shift
            )
        rotation_matrix = transform.Rotation.from_rotvec(
            parameters[3:]
        ).as_matrix()
        local = (observed - parameters[:3]) @ rotation_matrix
        distances, _ = tree.query(local)
        inliers = distances <= spec["maximum_correspondence_m"]
        if np.count_nonzero(inliers) < spec["minimum_points"]:
            raise ValueError("USB CAD match has too few inliers")
        rmse = float(np.sqrt(np.mean(distances[inliers] ** 2)))
        reverse, _ = cKDTree(local[inliers]).query(model)
        coverage = float(np.mean(reverse <= spec["maximum_correspondence_m"]))
        required_coverage = float(spec["minimum_model_coverage"])
        if minimum_model_coverage is not None:
            if (
                isinstance(minimum_model_coverage, bool)
                or not isinstance(minimum_model_coverage, (int, float))
                or not np.isfinite(minimum_model_coverage)
                or not 0.15 <= minimum_model_coverage <= required_coverage
            ):
                raise ValueError(
                    "Invalid point-cloud refinement coverage requirement"
                )
            required_coverage = float(minimum_model_coverage)
        shift = float(np.linalg.norm(parameters[:3]))
        angle = float(np.linalg.norm(parameters[3:]))
        fraction = float(inliers.mean())
        # A small compact patch must not count as a complete USB observation.
        spread = np.linalg.svd(
            local[inliers] - local[inliers].mean(axis=0),
            compute_uv=False,
        ) / np.sqrt(np.count_nonzero(inliers))
        evidence = {
            "method": "partial_usb_cad_icp",
            "observed_points": len(observed),
            "inlier_points": int(inliers.sum()),
            "inlier_fraction": fraction,
            "model_coverage": coverage,
            "inlier_rmse_m": rmse,
            "local_alignment_translation_m": parameters[:3].tolist(),
            "local_alignment_rotation_rad": parameters[3:].tolist(),
            "alignment_translation_norm_m": shift,
            "alignment_rotation_norm_rad": angle,
            "alignment_constraint_active": (
                unconstrained_shift > spec["maximum_translation_m"]
            ),
            "minimum_model_coverage_applied": required_coverage,
            "spatial_spread_m": spread.tolist(),
            "pose_measured": False,
        }
        if (
            fraction < spec["minimum_inlier_fraction"]
            or coverage < required_coverage
            or rmse > spec["maximum_rmse_m"]
            or shift > spec["maximum_translation_m"] + 1e-12
            or angle > spec["maximum_rotation_rad"] + 1e-12
            or spread[1] < 0.0008
        ):
            raise ValueError(
                "USB CAD occupancy match rejected: "
                f"inliers={fraction:.3f}, coverage={coverage:.3f}, "
                f"rmse={rmse:.6f} m, shift={shift:.6f} m, "
                f"rotation={angle:.6f} rad, spread={spread[1]:.6f} m"
            )
        return Match(inliers, evidence)
