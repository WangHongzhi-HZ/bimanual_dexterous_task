#!/home/ym-gpu-3/miniforge3/bin/python
"""Gate physical USB transfer using virtual camera lamp evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import cv2
import mujoco
import numpy as np

from assets import viewer as assets_viewer
from perception import detector_vision
from simulation import contact_support
from simulation import usb_cycle

BASE_OUT = usb_cycle.ROOT / "simulation/usb_cycle/visual_loop"
OUT = BASE_OUT / "v2"
PROFILE = BASE_OUT / "profile.json"
PROTOCOL = usb_cycle.ROOT / "configs/visual_cycle_protocol.json"


def renderer_for(
    env: usb_cycle.UsbCycleEnv,
) -> tuple[mujoco.Renderer, mujoco.MjvOption]:
    """Create the cycle camera renderer for the configured environment.

    Args:
        env: Simulation whose model supplies the head camera and geometry.

    Returns:
        A 1280 by 720 renderer and options selecting task visual geometry.
    """
    env.model.vis.global_.offwidth, env.model.vis.global_.offheight = 1280, 720
    option = mujoco.MjvOption()
    option.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    return mujoco.Renderer(env.model, 720, 1280, max_geom=2000), option


def render(
    env: usb_cycle.UsbCycleEnv,
    renderer: mujoco.Renderer,
    option: mujoco.MjvOption,
) -> np.ndarray:
    """Render one virtual camera frame in OpenCV BGR format.

    Args:
        env: Simulation state, optional shadow flag and camera response.
        renderer: Renderer created for this simulation model.
        option: Geometry visibility options for the head camera.

    Returns:
        BGR pixels after any episode-specific camera response is applied.
    """
    renderer.update_scene(env.data, camera="head_d435", scene_option=option)
    if hasattr(env, "render_shadows"):
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = (
            env.render_shadows
        )
    image = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
    if hasattr(env, "process_rgb"):
        return env.process_rgb(image)
    return image


def prepare_profile() -> dict[str, Any]:
    """Generate lamp references independent of task outcomes.

    Returns:
        Virtual lamp calibration profile and source image digests.
    """
    from replay import replay_dataset_layout

    OUT.mkdir(parents=True, exist_ok=True)
    assets_viewer.configure_renderer("gpu")
    env = usb_cycle.UsbCycleEnv()
    project = replay_dataset_layout.camera(ET.parse(env.model_path).getroot())
    g = env.id("geom", "visual_detector_diffuser")
    mesh = env.model.geom_dataid[g]
    start, count = env.model.mesh_vertadr[mesh], env.model.mesh_vertnum[mesh]
    vertices = (
        env.model.mesh_vert[start : start + count]
        @ env.data.geom_xmat[g].reshape(3, 3).T
        + env.data.geom_xpos[g]
    )
    pixels = project(vertices)
    roi = np.r_[
        np.floor(pixels.min(0)).astype(int) - 3,
        np.ceil(pixels.max(0)).astype(int) + 3,
    ]
    context = roi + [-12, -12, 12, 12]
    references = []
    renderer, option = renderer_for(env)
    with renderer:
        for code, name in [(0, "off"), (1, "green"), (2, "blue")]:
            env.indicator.set(code)
            image = render(env, renderer, option)
            filename = OUT / f"reference_{name}.png"
            cv2.imwrite(str(filename), image)
            references.append(str(filename.relative_to(usb_cycle.ROOT)))
    env.indicator.set(0)
    profile = {
        "backend": "simulated_head_RGB_lamp",
        "image_wh": [1280, 720],
        "lamp_roi_xyxy": roi.tolist(),
        "context_roi_xyxy": context.tolist(),
        "minimum_template_similarity": 0.65,
        "normalize_neutral_context": True,
        "reference_images": references,
        "green_stable_s": 0.3,
        "off_stable_s": 0.25,
        "maximum_frame_age_s": 0.25,
        "confirmation_timeout_s": 60.0,
        "camera": "MuJoCo head_d435 only",
        "use_connected_host_cameras": False,
        "calibration": (
            "Project static CAD lamp into the calibrated "
            "virtual camera; three synthetic appearance "
            "references generated before task trials."
        ),
        "runtime_detector_input": (
            "RGB pixels only; no indicator flag, material "
            "RGBA, segmentation or object pose passed to the "
            "lamp classifier."
        ),
        "model_sha256": hashlib.sha256(env.model_path.read_bytes()).hexdigest(),
    }
    usb_cycle.save(PROFILE, profile)
    print("Saved virtual-camera profile", PROFILE, flush=True)
    return profile


class VisualCycleEnv(contact_support.IntegratedSupportEnv):
    """Gate physical transfer on independently rendered lamp images."""

    def __init__(
        self,
        seed: int = 0,
        split: str = "development",
        slot: Sequence[int] = (2, 2),
        directory: Path | None = None,
        fault: str | None = "none",
        record_video: bool = True,
    ) -> None:
        """Initialize the configured task state.

        Args:
            seed: Seed for this operation.
            split: Split for this operation.
            slot: Tray row and column indices.
            directory: Directory containing the scene, trace, and acceptance
                report.
            fault: Fault for this operation.
            record_video: Whether to record the virtual camera stream.

        Raises:
            RuntimeError: The required task or environment condition is
                unavailable.
        """
        self.vision_enabled = False
        super().__init__(seed, split, slot)
        self.directory = directory or OUT / f"{split}_{seed:04d}"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.input_dir = self.directory / "input_context"
        self.input_dir.mkdir(exist_ok=True)
        self.profile = json.loads(PROFILE.read_text())
        references = []
        for name in self.profile["reference_images"]:
            source = usb_cycle.ROOT / name
            target = self.directory / "calibration" / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            references.append(str(target.resolve()))
        self.profile["reference_images"] = references
        self.profile["reference_sha256"] = {
            name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
            for name in references
        }
        self.classifier = detector_vision.LampClassifier(self.profile)
        self.gate = detector_vision.VisualHandoffGate(
            self.profile["off_stable_s"],
            self.profile["green_stable_s"],
            self.profile["maximum_frame_age_s"],
            self.profile["confirmation_timeout_s"],
        )
        self.cycle_id = f"{split}_{seed}_{fault}"
        self.gate.arm(
            self.cycle_id,
            self.slot,
            getattr(self, "active_usb_name", "usb_0"),
            float(self.data.time),
            initial_detector_resume=getattr(
                self, "initial_detector_resume", False
            ),
        )
        self.renderer, self.render_option = renderer_for(self)
        self.last_capture = float("-inf")
        self.capture_id = 0
        self.visual_records = []
        self.authorized = None
        self.fault = fault
        self.frozen_input = None
        self.writer = None
        if record_video:
            self.writer = cv2.VideoWriter(
                str(self.directory / "visual_feedback.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"),
                10,
                (1280, 720),
            )
            if not self.writer.isOpened():
                raise RuntimeError("Cannot open visual feedback video")
        self.vision_enabled = True
        self.capture()

    def observe(self) -> tuple[dict[str, list[float]], dict[str, float]]:
        """Collect the current task evidence without advancing.

        simulation time.

        Returns:
            Computed result with the existing schema and coordinate
            conventions.
        """
        result = super().observe()
        if (
            self.vision_enabled
            and self.data.time - self.last_capture >= 0.1 - 1e-8
        ):
            self.capture()
        return result

    def mechanics(self, observation: dict[str, Any]) -> dict[str, Any]:
        """Robot proprioception and visible GREEN; no payload.

        ground-truth seat.

        gate.

        Args:
            observation: Observation for this operation.

        Returns:
            Computed result with the existing schema and coordinate
            conventions.
        """
        source = usb_cycle.ROLE["source_arm"]
        si = usb_cycle.SIDES.index(source)
        return {
            "cycle_id": self.cycle_id,
            "monotonic_s": float(self.data.time),
            "seated": observation["visible"]
            and observation["state"] == "green",
            "released": bool(
                self.jawcmd[si] < 0.82 and self.data.qpos[self.jq[si]] < 0.82
            ),
            "source_arm_clear": bool(
                np.linalg.norm(
                    self.grip_pose(source)[:3, 3]
                    - np.array([0.015, -0.05, 0.0403313171])
                )
                >= 0.15
            ),
        }

    def capture(self) -> None:
        """Capture and classify a new virtual camera frame.

        Raises:
            RuntimeError: The required task or environment condition is
                unavailable.
        """
        image = render(self, self.renderer, self.render_option)
        self.last_truth_image = image.copy()
        sequence = self.capture_id
        input_image = image
        # Fault injection changes camera input only, never object/contact state.
        if (
            self.fault == "occluded"
            and self.data.time >= getattr(self, "fault_occlusion_start_s", 22.0)
        ):
            input_image = np.zeros_like(image)
        elif (
            self.fault == "frozen"
            and self.data.time >= getattr(self, "fault_frozen_start_s", 25.0)
        ):
            if self.frozen_input is None:
                self.frozen_input = (image.copy(), sequence)
            input_image, sequence = self.frozen_input
        observation = self.classifier.classify(input_image)
        mechanical = self.mechanics(observation)
        status = self.gate.update(
            observation, sequence, float(self.data.time), mechanical
        )
        x0, y0, x1, y1 = self.profile["context_roi_xyxy"]
        filename = self.input_dir / f"{self.capture_id:06d}.png"
        if not cv2.imwrite(str(filename), input_image[y0:y1, x0:x1]):
            raise RuntimeError(f"Cannot write camera input {filename}")
        record = {
            "index": self.capture_id,
            "time_s": float(self.data.time),
            "frame_id": int(sequence),
            "phase": self.phase,
            "active_usb_index": getattr(self, "active_usb_index", 0),
            "observation": observation,
            "mechanical": mechanical,
            "gate": status,
            "context_file": str(filename.relative_to(self.directory)),
            "context_sha256": hashlib.sha256(filename.read_bytes()).hexdigest(),
        }
        self.visual_records.append(record)
        if self.writer:
            panel = input_image.copy()
            a, b, c, physics_state = self.profile["lamp_roi_xyxy"]
            color = (0, 255, 0) if status["handoff_ready"] else (0, 180, 255)
            cv2.rectangle(panel, (a, b), (c, physics_state), color, 2)
            cv2.putText(
                panel,
                f"{self.data.time:.2f}s {self.phase}",
                (20, 30),
                0,
                0.7,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                panel,
                (
                    ("VISION=")
                    + format(observation["state"], "")
                    + ("  HANDOFF=")
                    + format(status["handoff_ready"], "")
                    + ("  fault=")
                    + format(self.fault, "")
                ),
                (20, 60),
                0,
                0.7,
                color,
                2,
            )
            self.writer.write(panel)
        self.last_capture = float(self.data.time)
        self.capture_id += 1

    def await_visual_handoff(self) -> None:
        """Wait for fresh visual and mechanical handoff evidence.

        Raises:
            usb_cycle.TaskFailure: The required task or environment
                condition is unavailable.
        """
        self.phase = "visual_handoff_wait"
        deadline = self.data.time + 4.0
        while True:
            state = self.gate.status(float(self.data.time))
            if state["handoff_ready"]:
                record = self.visual_records[-1]
                self.authorized = {
                    "time_s": float(self.data.time),
                    "event": "visual_handoff_authorized",
                    "visual_record_index": record["index"],
                    "gate": state,
                }
                self.events.append(self.authorized)
                print(
                    (
                        format(self.data.time, "6.2f")
                        + ("s VISUAL HANDOFF authorized from RGB frame ")
                        + format(record["index"], "")
                    ),
                    flush=True,
                )
                return
            if self.data.time >= deadline:
                raise usb_cycle.TaskFailure(
                    (
                        ("Visual handoff refused: ")
                        + format(state["state"], "")
                        + ("; right arm remains parked")
                    )
                )
            self.step(self.qcmd, self.jawcmd)

    def prepare_transfer(self) -> None:
        """Settle the scene and park the receiving arm."""
        destination = usb_cycle.ROLE["destination_arm"]
        self.hold("settle", 0.6)
        self.move(
            "park_destination",
            destination,
            usb_cycle.pose([0.23, -0.02, 0.24], usb_cycle.DOWN),
            3.0,
        )

    def pick_source(self) -> np.ndarray:
        """Grasp and lift the USB from the configured source slot.

        Returns:
            USB pose relative to the source arm's grasp TCP.

        Raises:
            usb_cycle.TaskFailure: Motion or contact verification fails.
        """
        source = usb_cycle.ROLE["source_arm"]
        initial = self.slot_pose("source", self.slot)
        pickup = usb_cycle.pose(
            initial[:3, 3] + [0, 0, 0.010],
            self.grasp_rotation("source", initial),
        )
        above = pickup.copy()
        above[2, 3] = 0.16
        self.move("source_approach", source, above, 3.0)
        self.move("source_descend", source, pickup, 3.0)
        self.hold("source_close", 1.0, source, 0.905639)
        self.move("source_lift", source, above, 3.0)
        self.hold("source_grasp_hold", 0.6)
        self.require_grasp(source, initial[2, 3])
        self.owner = source
        return np.linalg.inv(self.grip_pose(source)) @ self.body_pose()

    def grasp_rotation(self, fixture: str, measured: np.ndarray) -> np.ndarray:
        """Choose a grasp orientation for a source tray or the detector.

        Args:
            fixture: Source tray or detector.
            measured: USB world pose in the task's observation convention.

        Returns:
            Baseline downward grasp; randomized tasks may plan an alternative.
        """
        return (measured[:3, :3] @ usb_cycle.DOWN
                if fixture == "source" else usb_cycle.DOWN.copy())

    def place_detector(self, relative: np.ndarray) -> None:
        """Insert the USB, release it and clear the shared workspace.

        Args:
            relative: USB pose relative to the source arm's grasp TCP.
        """
        source = usb_cycle.ROLE["source_arm"]
        det = usb_cycle.pose([0.015, -0.05, 0.0403313171])
        over = det.copy()
        over[2, 3] = 0.14
        self.move(
            "detector_approach", source, over @ np.linalg.inv(relative), 4.0
        )
        self.move("detector_insert", source, det @ np.linalg.inv(relative), 4.0)
        self.hold("detector_release", 1.0, source, 0.79)
        self.move(
            "source_withdraw", source, over @ np.linalg.inv(relative), 3.0
        )
        self.move(
            "source_clear_shared_space",
            source,
            usb_cycle.pose([-0.23, -0.02, 0.24], usb_cycle.DOWN),
            3.0,
        )
        self.owner = None
        self.hold("inspection_dwell", 1.2)

    def authorize_handoff(self) -> None:
        """Authorize the receiving arm using fresh RGB and robot feedback.

        Raises:
            usb_cycle.TaskFailure: The visual handoff gate times out.
        """
        self.await_visual_handoff()
        self.events.append(
            {
                "time_s": float(self.data.time),
                "event": "handoff",
                "from": usb_cycle.ROLE["source_arm"],
                "to": usb_cycle.ROLE["destination_arm"],
                "source_slot": list(self.slot),
                "decision_source": "rendered_RGB",
            }
        )

    def pick_detector(self) -> np.ndarray:
        """Extract the USB after confirming the handoff permit is fresh.

        Returns:
            USB pose relative to the receiving arm's grasp TCP.

        Raises:
            usb_cycle.TaskFailure: Authorization, motion or grasp fails.
        """
        if (
            self.authorized is None
            or not self.gate.status(float(self.data.time))["handoff_ready"]
        ):
            raise usb_cycle.TaskFailure("Fresh visual handoff required")
        destination = usb_cycle.ROLE["destination_arm"]
        measured = self.body_pose()
        pickup = usb_cycle.pose(
            measured[:3, 3] + [0, 0, 0.010],
            self.grasp_rotation("detector", measured),
        )
        above = pickup.copy()
        above[2, 3] = 0.16
        self.move("destination_approach", destination, above, 3.0)
        self.move("destination_descend", destination, pickup, 3.0)
        self.hold("destination_close", 1.0, destination, 0.905639)
        self.move("detector_extract", destination, above, 3.0)
        self.hold("destination_grasp_hold", 0.6)
        self.require_grasp(destination, measured[2, 3])
        self.owner = destination
        return np.linalg.inv(self.grip_pose(destination)) @ self.body_pose()

    def place_output(self, relative: np.ndarray) -> None:
        """Release the USB into the output tray's matching slot.

        Args:
            relative: USB pose relative to the receiving arm's grasp TCP.
        """
        destination = usb_cycle.ROLE["destination_arm"]
        final = self.slot_pose("output", self.slot)
        over = final.copy()
        over[2, 3] = 0.14
        self.move(
            "output_approach", destination, over @ np.linalg.inv(relative), 4.0
        )
        self.move(
            "output_insert", destination, final @ np.linalg.inv(relative), 4.0
        )
        self.hold("output_release", 1.0, destination, 0.79)
        self.move(
            "destination_withdraw",
            destination,
            over @ np.linalg.inv(relative),
            3.0,
        )
        self.move(
            "destination_clear",
            destination,
            usb_cycle.pose([0.23, -0.02, 0.24], usb_cycle.DOWN),
            3.0,
        )
        self.owner = None
        self.hold("output_stability", 2.0)

    def verify_output(self) -> None:
        """Require stable physical support after the receiving arm releases.

        Raises:
            usb_cycle.TaskFailure: The USB is not stable in the target slot.
        """
        if self.destination_dwell < 1.5:
            raise usb_cycle.TaskFailure(
                "Output not released/stable in matching slot"
            )

    def run_cycle(self) -> None:
        """Execute the physical skills in their visual handoff order."""
        self.prepare_transfer()
        relative = self.pick_source()
        self.place_detector(relative)
        self.authorize_handoff()
        relative = self.pick_detector()
        self.place_output(relative)
        self.verify_output()

    def finish(self, failure: str | None, wall: float) -> dict[str, Any]:
        """Close rendering resources and write the cycle acceptance.

        report.

        Args:
            failure: Recorded task failure, or None for a successful run.
            wall: Wall for this operation.

        Returns:
            Final visual and physical acceptance report.
        """
        if self.writer:
            self.writer.release()
        self.renderer.close()
        usb_cycle.save(
            self.directory / "vision_records.json", self.visual_records
        )
        usb_cycle.save(self.directory / "vision_profile.json", self.profile)
        self.save_support(self.directory)
        cv2.imwrite(
            str(self.directory / "physical_truth_at_stop.jpg"),
            self.last_truth_image,
        )
        report = self.write_result(self.directory, failure, wall)
        report.update(
            schema="usb_visual_contact_cycle_v1",
            success=bool(report["success"] and self.authorized is not None),
            visual_handoff_authorized=self.authorized,
            camera_input=(
                "MuJoCo head_d435 RGB only; no connected host cameras"
            ),
            visual_fault_injection=self.fault,
            visual_frames=len(self.visual_records),
            observations=(
                "RGB lamp decision with jaw/FK feedback. Grasp "
                "planning still uses exact simulated object/"
                "fixture poses."
            ),
            visual_controller_sha256=hashlib.sha256(
                Path(__file__).read_bytes()
            ).hexdigest(),
            visual_classifier_sha256=hashlib.sha256(
                Path(detector_vision.__file__).resolve().read_bytes()
            ).hexdigest(),
            support_observer_sha256=hashlib.sha256(
                Path(contact_support.__file__).resolve().read_bytes()
            ).hexdigest(),
            support_measurement=(
                "Every physical step contact impulse, 100 ms "
                "average. Position and force thresholds unchanged; "
                "stability measured over the same window."
            ),
            visual_protocol_sha256=hashlib.sha256(
                PROTOCOL.read_bytes()
            ).hexdigest(),
        )
        usb_cycle.save(self.directory / "report.json", report)
        return report


def compute(
    seed: int = 0,
    split: str = "development",
    slot: Sequence[int] = (2, 2),
    directory: Path | None = None,
    fault: str | None = "none",
    video: bool = True,
) -> dict[str, Any]:
    """Execute the physical replay and save its trace and report.

    Args:
        seed: Seed for this operation.
        split: Split for this operation.
        slot: Tray row and column indices.
        directory: Directory containing the scene, trace, and acceptance
            report.
        fault: Fault for this operation.
        video: Whether to export video alongside the physical trial.

    Returns:
        Computed result with the existing schema and coordinate conventions.
    """
    if not PROFILE.exists():
        prepare_profile()
    OUT.mkdir(parents=True, exist_ok=True)
    assets_viewer.configure_renderer("gpu")
    directory = directory or OUT / f"{split}_{seed:04d}"
    env = VisualCycleEnv(seed, split, slot, directory, fault, video)
    begin = time.perf_counter()
    failure = None
    try:
        env.run_cycle()
    except usb_cycle.TaskFailure as error:
        failure = str(error)
        print("FAILED:", failure, flush=True)
    report = env.finish(failure, time.perf_counter() - begin)
    print(
        json.dumps(
            {k: report[k] for k in ("success", "failure", "wall_seconds")}
        ),
        flush=True,
    )
    return report


def main(argv: Sequence[str] | None = None) -> int:
    """Run the module command line interface.

    Args:
        argv: Command arguments; None reads the process command line.

    Returns:
        Process exit status; zero indicates success.
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "command", choices=("prepare", "run", "validate", "negative", "view")
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--split", choices=("development", "heldout"), default="development"
    )
    p.add_argument("--slot", type=int, nargs=2, default=(2, 2))
    p.add_argument("--directory", type=Path)
    p.add_argument(
        "--fault", choices=("none", "occluded", "frozen"), default="none"
    )
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--no-video", action="store_true")
    p.add_argument(
        "--camera",
        choices=("head", "free", "source-wrist", "destination-wrist"),
        default="head",
    )
    p.add_argument("--speed", type=float, default=1.0)
    a = p.parse_args()
    if not (0 <= a.slot[0] < 3 and 0 <= a.slot[1] < 4):
        p.error("slot must be 0..2, 0..3")
    if a.command == "prepare":
        prepare_profile()
    elif a.command == "run":
        r = compute(
            a.seed, a.split, a.slot, a.directory, a.fault, not a.no_video
        )
        raise SystemExit(0 if r["success"] else 1)
    elif a.command == "view":
        usb_cycle.playback(
            a.directory or OUT / f"{a.split}_{a.seed:04d}",
            "gpu",
            a.camera,
            a.speed,
            True,
        )
    elif a.command == "negative":
        reports = [
            compute(0, "negative", (2, 2), OUT / ("negative_" + fault), fault)
            for fault in ("occluded", "frozen")
        ]
        passed = all(
            not r["success"]
            and r["visual_handoff_authorized"] is None
            and "Visual handoff refused" in (r["failure"] or "")
            and not r["destination_contact_lift"]
            for r in reports
        )
        usb_cycle.save(
            OUT / "negative_summary.json",
            {"expected_failures_observed": passed, "results": reports},
        )
        raise SystemExit(0 if passed else 1)
    else:
        import concurrent.futures
        import multiprocessing

        if not PROFILE.exists():
            prepare_profile()
        OUT.mkdir(parents=True, exist_ok=True)
        protocol = json.loads(PROTOCOL.read_text())
        (OUT / "validated_visual_controller.py").write_bytes(
            Path(__file__).read_bytes()
        )
        (OUT / "validated_visual_classifier.py").write_bytes(
            Path(detector_vision.__file__).resolve().read_bytes()
        )
        (OUT / "validated_support_observer.py").write_bytes(
            Path(contact_support.__file__).resolve().read_bytes()
        )
        usb_cycle.save(
            OUT / "frozen_protocol.json",
            {
                "protocol": protocol,
                "controller_sha256": hashlib.sha256(
                    Path(__file__).read_bytes()
                ).hexdigest(),
                "classifier_sha256": hashlib.sha256(
                    Path(detector_vision.__file__).resolve().read_bytes()
                ).hexdigest(),
                "support_observer_sha256": hashlib.sha256(
                    Path(contact_support.__file__).resolve().read_bytes()
                ).hexdigest(),
                "profile_sha256": hashlib.sha256(
                    PROFILE.read_bytes()
                ).hexdigest(),
                "reference_sha256": {
                    name: hashlib.sha256(
                        (usb_cycle.ROOT / name).read_bytes()
                    ).hexdigest()
                    for name in json.loads(PROFILE.read_text())[
                        "reference_images"
                    ]
                },
                "model_sha256": hashlib.sha256(
                    (
                        usb_cycle.ROOT / ("simulation/usb_cycle/model.xml")
                    ).read_bytes()
                ).hexdigest(),
                "created_unix_s": time.time(),
            },
        )
        reports = []
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=a.workers,
            mp_context=multiprocessing.get_context("spawn"),
        ) as pool:
            tasks = [
                pool.submit(
                    compute,
                    c["seed"],
                    "heldout",
                    c["slot"],
                    None,
                    "none",
                    not a.no_video,
                )
                for c in protocol["heldout_cases"]
            ]
            for task in concurrent.futures.as_completed(tasks):
                reports.append(task.result())
        reports.sort(key=lambda r: r["seed"])
        usb_cycle.save(
            OUT / "heldout_summary.json",
            {
                "successes": sum(r["success"] for r in reports),
                "trials": len(reports),
                "results": reports,
                "real_trial": False,
            },
        )
        raise SystemExit(0 if all(r["success"] for r in reports) else 1)

    return 0


if __name__ == "__main__":
    sys.exit(main())
