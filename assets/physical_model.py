"""Build the contact scene from calibrated visual assets."""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from common import paths

ROOT = paths.REPO_ROOT
OUT = ROOT / "simulation/usb_cycle"
FULL = ROOT / "replay/20261118_143128/model_calibrated.xml"
GUARD = ROOT / "inputs/scene_candidate001_u3_r2_guard119/model.xml"


def text(values: np.ndarray | float) -> str:
    """Format numerical values for MuJoCo XML attributes.

    Args:
        values: Values for this operation.

    Returns:
        Formatted value in the existing external representation.
    """
    return " ".join(f"{v:.17g}" for v in np.asarray(values).ravel())


def absolute_assets(root: ET.Element, source: Path) -> None:
    """Resolve XML asset references against the original model.

    directory.

    Args:
        root: Root for this operation.
        source: Source for this operation.
    """
    for asset in root.find("asset"):
        if asset.get("file"):
            asset.set(
                "file", str((source.parent / asset.get("file")).resolve())
            )


def build() -> Path:
    """No grasp welds, payload force actuators, or changed drive.

    limits.

    Returns:
        Resolved path of the prepared artifact.
    """
    OUT.mkdir(parents=True, exist_ok=True)
    root = ET.parse(FULL).getroot()
    compact = ET.parse(GUARD).getroot()
    absolute_assets(root, FULL)
    absolute_assets(compact, GUARD)
    bodies = {b.get("name"): b for b in root.iter("body")}
    cbodies = {b.get("name"): b for b in compact.iter("body")}
    # Robot inertias in the guarded package were frozen before simplification.
    for name, body in bodies.items():
        if name.startswith(("left_", "right_")) and name in cbodies:
            inertial = cbodies[name].find("inertial")
            if inertial is not None:
                previous = body.find("inertial")
                if previous is not None:
                    body.remove(previous)
                body.insert(0, copy.deepcopy(inertial))
    for parent in list(root.iter()):
        for geom in list(parent.findall("geom")):
            if geom.get("group") == "3":
                parent.remove(geom)
            else:
                geom.set("contype", "0")
                geom.set("conaffinity", "0")
    assets = root.find("asset")
    for mesh in compact.find("asset").findall("mesh"):
        if mesh.get("name", "").startswith("guard119_"):
            assets.append(copy.deepcopy(mesh))
    for name, body in bodies.items():
        if name.startswith(("left_", "right_")) and name in cbodies:
            for geom in cbodies[name].findall("geom"):
                if geom.get("contype") == "1":
                    body.append(copy.deepcopy(geom))
    for side in ("left", "right"):
        ET.SubElement(
            bodies[side + "_cad"],
            "site",
            name=side + "_cycle_grasp",
            pos="0 .127 0",
            size=".002",
            group="4",
            rgba="1 0 0 1",
        )
    # Both trays share the CAD-derived 10-piece collision representation.
    for name in ("source", "output"):
        body = bodies[name]
        body.set(
            "pos",
            text([-0.175 if name == "source" else 0.175, -0.05, 0.0000313171]),
        )
        body.set("quat", "1 0 0 0")
        frame = ET.SubElement(
            body, "body", name=name + "_proxy_frame", pos="0 0 -0.0002"
        )
        for geom in cbodies["tray"].findall("geom"):
            if geom.get("contype") == "1":
                geom = copy.deepcopy(geom)
                geom.set("name", geom.get("name").replace("source", name))
                frame.append(geom)
    for i in range(12):
        body = bodies[f"usb_{i}"]
        ET.SubElement(
            body,
            "geom",
            name=f"usb_{i}_contact",
            type="box",
            size=".006 .00225 .0195",
            group="3",
            mass="0",
            contype="1",
            conaffinity="1",
            rgba=".9 .45 .1 .35",
        )
    # Socket frame coincides with the CAD aperture centre, yaw zero.
    detector = bodies["tester"]
    detector.set("pos", ".015 -.05 0")
    floor = 0.0208313171
    shoulder, top = 0.0298343164, 0.0332313171
    half = np.array([0.0063, 0.00255])
    mouth = np.array([0.01429005, 0.006790049]) / 2
    outer = np.array([0.050, 0.035])

    def box(name: str, center: np.ndarray, size: object) -> None:
        """Box.

        Args:
            name: Name for this operation.
            center: Center for this operation.
            size: Size for this operation.
        """
        ET.SubElement(
            detector,
            "geom",
            name=name,
            type="box",
            pos=text(center),
            size=text(size),
            group="3",
            mass="0",
            contype="1",
            conaffinity="1",
        )

    box("detector_support", [0, 0, floor / 2], [*outer, floor / 2])
    for axis in range(2):
        other = 1 - axis
        for sign in (-1, 1):
            center = np.zeros(3)
            size = np.r_[outer, (shoulder - floor) / 2]
            center[axis] = sign * (outer[axis] + half[axis]) / 2
            size[axis] = (outer[axis] - half[axis]) / 2
            center[2] = (floor + shoulder) / 2
            box(f"detector_wall_{axis}_{sign}", center, size)
            vertices = []
            for z, opening in ((shoulder, half[axis]), (top, mouth[axis])):
                for a in (opening, outer[axis]):
                    for b in (-outer[other], outer[other]):
                        point = [0.0, 0.0, z]
                        point[axis], point[other] = sign * a, b
                        vertices.append(point)
            name = f"detector_funnel_{axis}_{sign}"
            ET.SubElement(assets, "mesh", name=name, vertex=text(vertices))
            ET.SubElement(
                detector,
                "geom",
                name=name,
                type="mesh",
                mesh=name,
                group="3",
                mass="0",
                contype="1",
                conaffinity="1",
            )
    # Physical tabletop, including drops. The bench mesh is visual only.
    ET.SubElement(
        bodies["visual_fixtures"],
        "geom",
        name="task_table",
        type="box",
        pos="0 .1 -.0199686829",
        size=".55 .45 .02",
        mass="0",
        group="3",
        contype="1",
        conaffinity="1",
    )
    # Keep the actual waste-bin walls as drop obstacles.
    waste = bodies.get("waste")
    if waste is not None:
        original = ET.parse(FULL).getroot().find('.//body[@name="waste"]')
        for g in original.findall("geom"):
            if g.get("group") == "3":
                waste.append(copy.deepcopy(g))
    used = {g.get("mesh") for g in root.iter("geom") if g.get("mesh")}
    for mesh in list(assets.findall("mesh")):
        if mesh.get("name") not in used:
            assets.remove(mesh)
    # Match the source solver/contact settings; keep original masses and motors.
    root.set("model", "usb_cycle_contact_v1")
    ET.indent(root, space="  ")
    path = OUT / "model.xml"
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    manifest = {
        "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "sources": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (FULL, GUARD)
        },
        "robot": (
            "Original calibrated kinematics and frozen "
            "guard-package inertias; unchanged actuator limits."
        ),
        "usb": (
            "12 x 4.5 x 39 mm guard envelope; original 5 g payload inertia."
        ),
        "trays": (
            "Supplied guard119 CAD funnel meshes, 12.6 x 5.1 "
            "mm straight aperture."
        ),
        "detector": {
            "kind": (
                "New 9-piece rectangular envelope approximation; "
                "not the missing original 11-piece profile."
            ),
            "aperture_m": (2 * half).tolist(),
            "mouth_m": (2 * mouth).tolist(),
            "floor_z_m": floor,
            "funnel_z_m": [shoulder, top],
            "outer_half_xy_m": outer.tolist(),
        },
        "dynamics_calibrated": False,
        "head_camera_and_support": (
            "Inherited calibrated camera and repaired support."
        ),
        "payload_welds": False,
        "payload_pose_writes_after_reset": False,
    }
    (OUT / "model_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    return path


def main(argv: Sequence[str] | None = None) -> int:
    """Run the module command line interface.

    Args:
        argv: Command arguments; None reads the process command line.

    Returns:
        Process exit status; zero indicates success.
    """
    build()
    return 0


if __name__ == "__main__":
    sys.exit(main())
