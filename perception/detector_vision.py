#!/home/ym-gpu-3/miniforge3/bin/python
"""Classify camera lamp evidence and gate fresh task handoffs."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from common import paths

ROOT = paths.REPO_ROOT
OUT = ROOT / "simulation/usb_cycle/vision_detector"
CONFIG = ROOT / "configs/detector_vision.json"


def save(path: Path, value: object) -> None:
    """Write a JSON result while preserving the existing output schema.

    Args:
        path: Input or output path for this operation.
        value: Value for this operation.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


class LampClassifier:
    """Classify off, green, blue, and unknown lamp appearance."""

    def __init__(self, config: dict[str, Any] | Path | None) -> None:
        """Initialize the configured task state.

        Args:
            config: Lamp or gate configuration, or its optional JSON path.

        Raises:
            ValueError: Input values violate the required conventions.
        """
        self.config = config
        self.roi = config["lamp_roi_xyxy"]
        self.context = config["context_roi_xyxy"]
        self.references = []
        self.neutral_reference: np.ndarray | None = None
        self.neutral_mask: np.ndarray | None = None
        for filename in config["reference_images"]:
            image = cv2.imread(str(ROOT / filename))
            if image is None:
                raise ValueError(f"Missing lamp reference {filename}")
            x0, y0, x1, y1 = self.context
            self.references.append(
                cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY))
            if (self.neutral_reference is None and
                    config.get("normalize_neutral_context", False)):
                reference = image[y0:y1, x0:x1].astype(np.float32)
                mask = ((reference.min(axis=2) > 25) &
                        (reference.max(axis=2) < 235) &
                        (np.ptp(reference, axis=2) < 15))
                lx0, ly0, lx1, ly1 = self.roi
                mask[ly0 - y0:ly1 - y0, lx0 - x0:lx1 - x0] = False
                if np.count_nonzero(mask) < 100:
                    raise ValueError(
                        "Neutral normalization needs 100 non-lamp pixels")
                self.neutral_reference = reference
                self.neutral_mask = mask

    def _lamp_pixels(
            self,
            image: np.ndarray) -> tuple[np.ndarray | None, list[float] | None]:
        """Normalize using fixture pixels outside the lamp, never its color.

        Args:
            image: Full task-camera frame after fixture visibility checks.

        Returns:
            Lamp pixels and measured BGR gains, or None pixels when the
            calibrated neutral fixture is too dark, saturated or unreliable.
        """
        x0, y0, x1, y1 = self.roi
        lamp = image[y0:y1, x0:x1]
        if self.neutral_reference is None:
            return lamp, None
        cx0, cy0, cx1, cy1 = self.context
        context = image[cy0:cy1, cx0:cx1].astype(np.float32)
        mask = (self.neutral_mask & (context.min(axis=2) > 10) &
                (context.max(axis=2) < 250))
        if np.count_nonzero(mask) < 100:
            return None, None
        gains = np.median(context[mask] / self.neutral_reference[mask], axis=0)
        if (not np.isfinite(gains).all() or
                np.any((gains < 0.2) | (gains > 5.0))):
            return None, None
        # Correct chromatic bias while preserving measured lamp brightness.
        chromatic_gains = gains / np.median(gains)
        normalized = np.clip(lamp.astype(np.float32) / chromatic_gains, 0,
                             255).astype(np.uint8)
        return normalized, gains.tolist()

    def classify(self, image: np.ndarray | None) -> dict[str, Any]:
        """Classify lamp pixels, retaining unknown for insufficient.

        evidence.

        Args:
            image: Image for this operation.

        Returns:
            Computed result with the existing schema and coordinate
            conventions.
        """
        result = {
            "state": "unknown",
            "visible": False,
            "template_similarity": 0.0,
            "green_pixels": 0,
            "blue_pixels": 0,
        }
        w, h = self.config["image_wh"]
        if image is None or image.shape != (h, w, 3):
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
                "reason": ("fixture_not_visible_or_ROI_misaligned"),
            }
        lamp, gains = self._lamp_pixels(image)
        if lamp is None:
            return {**result, "reason": "unreliable_neutral_context"}
        hsv = cv2.cvtColor(lamp, cv2.COLOR_BGR2HSV)
        hue, saturation, value = cv2.split(hsv)
        usable = (saturation > 80) & (value > 100)
        green_mask = (hue >= 35) & (hue < 90) & usable
        blue_mask = (hue >= 90) & (hue < 130) & usable
        if gains is not None:
            x0, y0, x1, y1 = self.roi
            raw = image[y0:y1, x0:x1]
            raw_hsv = cv2.cvtColor(raw, cv2.COLOR_BGR2HSV)
            raw_hue, raw_saturation, _ = cv2.split(raw_hsv)
            green_agrees = ((raw_hue >= 35) & (raw_hue < 90) &
                            (raw_saturation > 80) & (raw[:, :, 0] < 250))
            blue_agrees = ((raw_hue >= 90) & (raw_hue < 130) &
                           (raw_saturation > 80) & (raw[:, :, 1] < 250))
            ambiguous = ((green_mask & ~green_agrees) |
                         (blue_mask & ~blue_agrees))
            green_mask &= green_agrees
            blue_mask &= blue_agrees
            if (np.count_nonzero(ambiguous) > 120 and
                    np.count_nonzero(green_mask) <= 120 and
                    np.count_nonzero(blue_mask) <= 150):
                return {
                    **result,
                    "reason": "ambiguous_or_saturated_lamp_color",
                    "photometric_gain_bgr": gains,
                }
        green = int(green_mask.sum())
        blue = int(blue_mask.sum())
        state = ("blue" if blue > 150 and blue > 1.5 * green else
                 "green" if green > 120 and green > 1.3 * blue else "off")
        return {
            **result,
            "state": state,
            "visible": True,
            "green_pixels": green,
            "blue_pixels": blue,
            "reason": "recorded_fixture_appearance_matches",
            "photometric_gain_bgr": gains,
        }


class VisualHandoffGate:
    """Require fresh visual and mechanical handoff evidence."""

    def __init__(
        self,
        off_s: float = 0.25,
        green_s: float = 0.3,
        max_age_s: float = 0.25,
        timeout_s: float = 20.0,
    ) -> None:
        """Initialize the configured task state.

        Args:
            off_s: Off s in seconds.
            green_s: Green s in seconds.
            max_age_s: Max age s in seconds.
            timeout_s: Timeout s in seconds.
        """
        self.off_s, self.green_s, self.max_age_s, self.timeout_s = (
            off_s,
            green_s,
            max_age_s,
            timeout_s,
        )
        self.arm("unassigned", (2, 2), "usb_0", 0.0)

    def arm(
        self,
        cycle_id: str,
        slot: Sequence[int],
        usb_id: str,
        now: float,
        *,
        initial_detector_resume: bool = False,
    ) -> None:
        """Start a new evidence cycle and discard previous.

        confirmation.

        Args:
            cycle_id: Identity of the current task cycle.
            slot: Tray row and column indices.
            usb_id: Identity of the active USB object.
            now: Current observation time in seconds.
            initial_detector_resume: Allow fresh stable green without an
                off transition only for an explicitly restored, verified
                episode-initial detector occupant. Never reuse a permit.
        """
        self.cycle_id, self.slot, self.usb_id = (
            str(cycle_id),
            list(slot),
            str(usb_id),
        )
        self.started, self.last_now = float(now), float(now)
        self.off_seen, self.confirmed = False, False
        self.initial_detector_resume = initial_detector_resume
        self.off_since = self.green_since = self.last_frame_time = None
        self.last_frame_id = None
        self.state, self.fault = "waiting_visible_off", None
        self.mechanical = None

    def update(
        self,
        observation: dict[str, Any],
        frame_id: int | str,
        now: float,
        mechanical: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Update evidence and apply the configured timing and safety.

        gates.

        Args:
            observation: Observation for this operation.
            frame_id: Identity of this camera frame, used to reject
                duplicate evidence.
            now: Current observation time in seconds.
            mechanical: Fresh contact and release evidence, or None when
                unavailable.

        Returns:
            Computed result with the existing schema and coordinate
            conventions.

        Raises:
            ValueError: Input values violate the required conventions.
        """
        now = float(now)
        if now < self.last_now:
            raise ValueError("Monotonic time required")
        self.last_now = now
        if mechanical is not None:
            self.mechanical = dict(mechanical)
        fresh = frame_id != self.last_frame_id
        if not fresh:
            if (
                self.last_frame_time is None
                or now - self.last_frame_time > self.max_age_s
            ):
                self.confirmed = False
                self.off_since = self.green_since = None
                self.state = "stale_camera"
            return self.status(now)
        if (
            self.last_frame_time is not None
            and now - self.last_frame_time > self.max_age_s
        ):
            self.off_since = self.green_since = None
            self.confirmed = False
        self.last_frame_id, self.last_frame_time = frame_id, now
        if self.fault:
            return self.status(now)
        visible = observation.get("visible") is True
        color = observation.get("state", "unknown") if visible else "unknown"
        if color == "off":
            self.confirmed = False
            self.green_since = None
            if self.off_since is None:
                self.off_since = now
            if now - self.off_since >= self.off_s:
                self.off_seen = True
            self.state = (
                "waiting_green" if self.off_seen else "confirming_visible_off"
            )
        elif color == "green" and (
            self.off_seen or self.initial_detector_resume
        ):
            self.off_since = None
            if self.green_since is None:
                self.green_since = now
            self.confirmed = now - self.green_since >= self.green_s
            self.state = (
                "visual_green_confirmed"
                if self.confirmed
                else "confirming_green"
            )
        else:
            self.confirmed = False
            self.off_since = self.green_since = None
            self.state = (
                "waiting_visible_off"
                if color == "green"
                else "blue_not_pass"
                if color == "blue"
                else "unknown_or_occluded"
            )
        if not self.confirmed and now - self.started >= self.timeout_s:
            self.fault = "visual_confirmation_timeout"
            self.state = self.fault
        return self.status(now)

    def status(self, now: float) -> dict[str, Any]:
        """Describe the current gate state and its task evidence.

        Args:
            now: Current observation time in seconds.

        Returns:
            Computed result with the existing schema and coordinate
            conventions.
        """
        m = self.mechanical or {}
        age = float(now) - float(m.get("monotonic_s", float("-inf")))
        mechanics = (
            m.get("cycle_id") == self.cycle_id
            and 0 <= age <= self.max_age_s
            and all(
                m.get(k) is True
                for k in ("seated", "released", "source_arm_clear")
            )
        )
        recent = (
            self.last_frame_time is not None
            and 0 <= now - self.last_frame_time <= self.max_age_s
        )
        confirmed = bool(self.confirmed and recent and not self.fault)
        return {
            "cycle_id": self.cycle_id,
            "source_slot": self.slot,
            "usb_id": self.usb_id,
            "state": self.state,
            "fault": self.fault,
            "visible_off_seen": self.off_seen,
            "initial_detector_resume": self.initial_detector_resume,
            "visual_green_confirmed": confirmed,
            "handoff_ready": bool(confirmed and mechanics),
            "mechanical_evidence_current": bool(mechanics),
            "signal_source": "camera_lamp",
            "pressure_measured": False,
            "robot_motion_commands_sent": 0,
        }


def read_live_status(
    path: Path, cycle_id: str, now: float | None = None
) -> dict[str, Any]:
    """Read fresh task evidence and reject stale or mismatched cycles.

    Args:
        path: Input or output path for this operation.
        cycle_id: Identity of the current task cycle.
        now: Current observation time in seconds.

    Returns:
        Computed result with the existing schema and coordinate conventions.
    """
    now = time.monotonic() if now is None else now
    try:
        value = json.loads(Path(path).read_text())
        age = now - float(value["observed_monotonic_s"])
        valid = (
            value.get("watcher_running") is True
            and value.get("cycle_id") == cycle_id
            and 0 <= age <= 0.25
        )
    except (OSError, ValueError, KeyError, TypeError):
        value, valid = {}, False
    if not valid:
        value.update(
            visual_green_confirmed=False,
            handoff_ready=False,
            state="stale_or_wrong_cycle",
        )
    return value


def annotate(
    image: np.ndarray,
    observation: dict[str, Any],
    config: dict[str, Any] | Path | None,
) -> np.ndarray:
    """Draw the lamp classification and configured regions on an image.

    Args:
        image: Image for this operation.
        observation: Observation for this operation.
        config: Lamp or gate configuration, or its optional JSON path.

    Returns:
        Computed coordinates or samples in the established frame convention.
    """
    image = image.copy()
    x0, y0, x1, y1 = config["lamp_roi_xyxy"]
    color = (0, 255, 0) if observation["state"] == "green" else (0, 180, 255)
    cv2.rectangle(image, (x0, y0), (x1, y1), color, 2)
    cv2.putText(
        image,
        (
            ("LED=")
            + format(observation["state"], "")
            + (" fixture=")
            + format(observation["template_similarity"], ".3f")
        ),
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2,
    )
    return image


def replay(
    folder: Path, config: dict[str, Any] | Path | None, output: Path | None
) -> None:
    """Classify recorded camera frames and save the lamp evidence.

    Args:
        folder: Folder for this operation.
        config: Lamp or gate configuration, or its optional JSON path.
        output: Optional isolated output path; None uses the established
            default.

    Raises:
        ValueError: Input values violate the required conventions.
    """
    classifier = LampClassifier(config)
    gate = VisualHandoffGate(
        config["off_stable_s"],
        config["green_stable_s"],
        config["maximum_frame_age_s"],
        config["confirmation_timeout_s"],
    )
    gate.arm("recorded_insertion", (2, 2), "usb_0", 0.0)
    frames = []
    events = []
    last = None
    for filename in sorted((folder / "rgb").glob("head_*.jpg")):
        frame = int(filename.stem.split("_")[-1])
        now = frame / 30.0
        observation = classifier.classify(cv2.imread(str(filename)))
        status = gate.update(observation, frame, now)
        frames.append({"frame": frame, "time_s": now, **observation, **status})
        key = (observation["state"], status["visual_green_confirmed"])
        if key != last:
            events.append(
                {
                    "frame": frame,
                    "time_s": now,
                    "lamp": observation["state"],
                    "new_cycle_green_confirmed": status[
                        "visual_green_confirmed"
                    ],
                }
            )
            last = key
    if not frames:
        raise ValueError(f"No recorded RGB images under {folder}")
    report = {
        "source": str(folder),
        "frames": len(frames),
        "events": events,
        "measurements": frames,
        "scope": (
            "Offline visual lamp recovery; no mechanical "
            "observations or robot execution"
        ),
        "vision_new_cycle_confirmed": any(
            r["visual_green_confirmed"] for r in frames
        ),
    }
    save(output, report)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "measurements"},
            ensure_ascii=False,
            indent=2,
        )
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the module command line interface.

    Args:
        argv: Command arguments; None reads the process command line.

    Returns:
        Process exit status; zero indicates success.
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("image", "replay"))
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--image", type=Path)
    p.add_argument(
        "--folder",
        type=Path,
        default=ROOT / "replay/dataset_layout/right_000689",
    )
    p.add_argument("--output", type=Path)
    p.add_argument("--directory", type=Path, default=OUT)
    args = p.parse_args()
    config = json.loads(args.config.read_text())
    if args.command == "image":
        if not args.image:
            p.error("--image required")
        image = cv2.imread(str(args.image))
        if image is None:
            p.error("cannot read image")
        result = LampClassifier(config).classify(image)
        save(args.output or OUT / "image_result.json", result)
        args.directory.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(
            str(args.directory / "image_annotated.jpg"),
            annotate(image, result, config),
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "replay":
        replay(
            args.folder,
            config,
            args.output or OUT / (args.folder.name + "_visual_report.json"),
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
