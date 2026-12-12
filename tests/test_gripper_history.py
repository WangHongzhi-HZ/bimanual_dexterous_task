"""Regress explicitly confirmed historical reuse without fabricated trials."""

from __future__ import annotations

import copy
import json
import unittest
from typing import Any

from common import paths
from sim2real import gripper_history
from sim2real import real_runtime
from sim2real import supplied_calibration


class HistoricalGripperTest(unittest.TestCase):
    """Bind the same workcell, endpoint commands and original feedback files."""

    def config(self) -> dict[str, Any]:
        """Build the source-bound candidate with the delivered gripper rig."""
        hardware = json.loads(
            (paths.CONFIGS_DIR / "usb_cycle_hardware.json").read_text()
        )
        return supplied_calibration.import_configuration(
            real_runtime.template(hardware)
        )

    def test_unconfirmed_history_does_not_change_acceptance(self) -> None:
        """Keep trial requirements until the operator confirms reuse."""
        config = self.config()
        self.assertFalse(gripper_history.validated(config))
        gaps = real_runtime.validate_hardware(config, commissioning=True)
        self.assertTrue(any("gripper_mapping requires" in gap for gap in gaps))

    def test_confirmed_history_replaces_only_the_gripper_requirements(
        self,
    ) -> None:
        """Reuse prior measurements without marking a fresh trial or motion."""
        original = self.config()
        config = gripper_history.confirm_reuse(original)
        self.assertNotIn("gripper_history_reuse", original["online_backend"])
        self.assertTrue(gripper_history.validated(config))
        self.assertEqual(
            config["online_backend"]["acceptance"],
            original["online_backend"]["acceptance"],
        )
        self.assertEqual(config["arms"], original["arms"])
        receipt = config["online_backend"]["gripper_history_reuse"]
        self.assertFalse(receipt["new_physical_trial_performed"])
        self.assertTrue(receipt["sources_sha256"])
        gaps = "\n".join(
            real_runtime.validate_hardware(config, commissioning=True)
        )
        self.assertNotIn("gripper_mapping requires", gaps)
        self.assertNotIn("measured_on_this_workcell", gaps)
        self.assertIn("hardware_control_authorized", gaps)
        self.assertNotIn("force_stop requires", gaps)
        for removed in (
            "scene_observation requires",
            "motion_envelope requires",
            "live_ROI_validated",
        ):
            self.assertNotIn(removed, gaps)

    def test_changed_endpoints_ranges_commands_and_sources_invalidate_reuse(
        self,
    ) -> None:
        """Refuse transfer of an attestation to a changed configuration."""
        base = gripper_history.confirm_reuse(self.config())
        for change in ("ip", "command", "feedback", "hash", "confirmation"):
            config = copy.deepcopy(base)
            receipt = config["online_backend"]["gripper_history_reuse"]
            if change == "ip":
                config["arms"]["source_arm"]["ip"] = "192.168.0.20"
            elif change == "command":
                config["arms"]["source_arm"]["gripper_close_command"] = 2
            elif change == "feedback":
                config["online_backend"]["arms"]["source_arm"][
                    "grasp_feedback_range"
                ] = [1, 2]
            elif change == "hash":
                source = next(iter(receipt["sources_sha256"]))
                receipt["sources_sha256"][source] = "0" * 64
            else:
                receipt["confirmed_by_user"] = False
            with self.subTest(change=change):
                self.assertFalse(gripper_history.validated(config))

    def test_mismatched_history_cannot_be_confirmed(self) -> None:
        """Reject a candidate whose commands or feedback differ from sources."""
        config = self.config()
        config["arms"]["source_arm"]["gripper_close_command"] = 2
        with self.assertRaisesRegex(ValueError, "commands differ"):
            gripper_history.confirm_reuse(config)


if __name__ == "__main__":
    unittest.main()
