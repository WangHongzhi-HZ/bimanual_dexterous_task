"""Regress SLA-compatible RM Plus feedback and read-only diagnostics."""

from __future__ import annotations

import contextlib
import io
import json
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

from sim2real import bridge
from sim2real import realman


def controller(mode: int = 115200) -> mock.Mock:
    """Build the observed workcell case: Plus position 84, legacy position 0."""
    device = mock.Mock()
    device.rm_get_rm_plus_mode.return_value = (0, mode)
    device.rm_get_rm_plus_state_info.return_value = (
        0,
        {
            "sys_state": 0,
            "dof_state": [2, 0, 0, 0, 0, 0],
            "dof_err": [0] * 6,
            "pos": [84, 0, 0, 0, 0, 0],
            "speed": [0] * 6,
            "current": [0] * 6,
        },
    )
    device.rm_get_gripper_state.return_value = (0, {"error": 0, "actpos": 0})
    device.rm_get_current_arm_state.return_value = (
        0,
        {
            "pose": [0.0] * 6,
            "joint": [0.0] * 7,
            "err": {"err_len": 1, "err": ["0"]},
        },
    )
    device.rm_get_force_data.return_value = (0, {})
    device.rm_create_robot_arm.return_value = types.SimpleNamespace(id=1)
    return device


class GripperFeedbackTest(unittest.TestCase):
    """Prevent legacy zeros, device errors and malformed data hiding Plus."""

    def test_plus_position_matches_sla_without_conversion(self) -> None:
        """Use Plus pos[0] rather than the unrelated zero actpos."""
        device = controller()
        feedback = realman.read_gripper_feedback(device)
        self.assertEqual(feedback.position, 84)
        self.assertEqual(feedback.source, "rm_plus_state_info.pos[0]")
        self.assertEqual(feedback.protocol_mode, 115200)
        self.assertEqual(feedback.state["pos"][0], 84)
        self.assertEqual(
            [call[0] for call in device.method_calls],
            ["rm_get_rm_plus_mode", "rm_get_rm_plus_state_info"],
        )

    def test_disabled_plus_uses_legacy_feedback(self) -> None:
        """Accept a legacy zero without enabling a different protocol."""
        device = controller(mode=0)
        feedback = realman.read_gripper_feedback(device)
        self.assertEqual(feedback.position, 0)
        self.assertEqual(feedback.source, "gripper_state.actpos")
        device.rm_get_rm_plus_state_info.assert_not_called()

    def test_measured_zero_and_upper_bound_are_not_command_clamped(
        self,
    ) -> None:
        """Preserve measured endpoint values independently of command limits."""
        for position in (0, 1000):
            device = controller()
            device.rm_get_rm_plus_state_info.return_value[1]["pos"][0] = (
                position
            )
            with self.subTest(position=position):
                self.assertEqual(
                    realman.read_gripper_feedback(device).position, position
                )

    def test_mode_failure_does_not_guess_the_feedback_source(self) -> None:
        """Reject unreadable or malformed protocol modes."""
        for code, mode in ((-2, 0), (0, -1), (0, None), (0, True)):
            device = controller()
            device.rm_get_rm_plus_mode.return_value = (code, mode)
            with self.subTest(code=code, mode=mode):
                with self.assertRaises(RuntimeError):
                    realman.read_gripper_feedback(device)
                device.rm_get_rm_plus_state_info.assert_not_called()
                device.rm_get_gripper_state.assert_not_called()

    def test_plus_failure_never_falls_back_to_actpos(self) -> None:
        """Keep failed Plus feedback from becoming a successful legacy zero."""
        device = controller()
        device.rm_get_rm_plus_state_info.return_value = (-2, {})
        with self.assertRaises(RuntimeError):
            realman.read_gripper_feedback(device)
        device.rm_get_gripper_state.assert_not_called()

    def test_plus_read_retries_only_during_confirmation(self) -> None:
        """Bridge one initialization read error without hiding idle faults."""
        device = controller()
        device.rm_get_rm_plus_state_info.side_effect = [
            (1, {}),
            device.rm_get_rm_plus_state_info.return_value,
        ]
        with mock.patch.object(realman.time, "sleep"):
            feedback = realman.read_gripper_feedback(
                device, allow_current_protection=True
            )
        self.assertEqual(feedback.position, 84)
        self.assertEqual(device.rm_get_rm_plus_state_info.call_count, 2)
        device.rm_get_gripper_state.assert_not_called()

        idle = controller()
        idle.rm_get_rm_plus_state_info.return_value = (1, {})
        with self.assertRaisesRegex(RuntimeError, "code=1"):
            realman.read_gripper_feedback(idle)
        self.assertEqual(idle.rm_get_rm_plus_state_info.call_count, 1)

    def test_device_faults_are_rejected(self) -> None:
        """Refuse system, DoF, current-protection and legacy device faults."""
        cases = (
            (115200, {"sys_state": 1}),
            (115200, {"dof_err": [6]}),
            (115200, {"dof_state": [5]}),
            (115200, {"dof_state": [6]}),
            (0, {"error": 1}),
        )
        for mode, update in cases:
            device = controller(mode)
            call = (
                device.rm_get_rm_plus_state_info
                if mode
                else device.rm_get_gripper_state
            )
            call.return_value[1].update(update)
            with self.subTest(mode=mode, update=update):
                with self.assertRaises(RuntimeError):
                    realman.read_gripper_feedback(device)

    def test_plus_fault_message_includes_raw_protocol_fields(self) -> None:
        """Retain the exact vendor fields needed to diagnose a transient."""
        device = controller()
        state = device.rm_get_rm_plus_state_info.return_value[1]
        state["dof_state"][0] = 6
        state["dof_err"][0] = 12
        state["pos"][0] = 18
        state["speed"][0] = -7
        state["current"][0] = 325
        with self.assertRaisesRegex(
            RuntimeError,
            (
                r"'sys_state': 0, 'dof_state': 6, 'dof_err': 12, "
                r"'pos': 18, 'speed': -7, 'current': 325"
            ),
        ):
            realman.read_gripper_feedback(device)

    def test_current_protection_is_allowed_only_for_active_confirmation(
        self,
    ) -> None:
        """Tolerate the observed clamp transient without hiding other faults."""
        device = controller()
        device.rm_get_rm_plus_state_info.return_value[1][
            "dof_state"
        ][0] = 5
        with self.assertRaisesRegex(RuntimeError, "device fault"):
            realman.read_gripper_feedback(device)
        feedback = realman.read_gripper_feedback(
            device, allow_current_protection=True
        )
        self.assertEqual(feedback.position, 84)
        self.assertEqual(feedback.state["dof_state"][0], 5)

    def test_transient_motion_fault_needs_clear_system_and_finger_errors(
        self,
    ) -> None:
        """Permit only a clean, bounded confirmation-window status."""
        device = controller()
        state = device.rm_get_rm_plus_state_info.return_value[1]
        state["dof_state"][0] = 6
        with self.assertRaisesRegex(RuntimeError, "device fault"):
            realman.read_gripper_feedback(device)
        feedback = realman.read_gripper_feedback(
            device, allow_current_protection=True
        )
        self.assertEqual(feedback.state["dof_state"][0], 6)
        for field, value in (("sys_state", 1), ("dof_err", [12])):
            faulty = controller()
            state = faulty.rm_get_rm_plus_state_info.return_value[1]
            state["dof_state"][0] = 6
            state[field] = value
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                realman.read_gripper_feedback(
                    faulty, allow_current_protection=True
                )

    def test_malformed_or_out_of_range_positions_are_rejected(self) -> None:
        """Reject incomplete, noninteger, nonfinite and sentinel positions."""
        for value in (None, [], [-1], [1001], [float("nan")], [84.5], [True]):
            device = controller()
            device.rm_get_rm_plus_state_info.return_value[1]["pos"] = value
            with self.subTest(value=value):
                with self.assertRaises(RuntimeError):
                    realman.read_gripper_feedback(device)
        device = controller()
        device.rm_get_rm_plus_state_info.return_value = (0, {})
        with self.assertRaises(RuntimeError):
            realman.read_gripper_feedback(device)

    def test_online_state_and_readonly_close_send_only_queries(self) -> None:
        """Feed Plus into online ArmState without warmup or commands."""
        device = controller()
        sdk = mock.Mock()
        sdk.RoboticArm.return_value = device
        with mock.patch.object(realman, "_sdk", return_value=sdk):
            with realman.RealManArm("test", read_only=True) as arm:
                state = arm.state()
        self.assertEqual(state.gripper, 84)
        self.assertEqual(state.gripper_source, "rm_plus_state_info.pos[0]")
        self.assertEqual(
            [call[0] for call in device.method_calls],
            [
                "rm_create_robot_arm",
                "rm_get_current_arm_state",
                "rm_get_rm_plus_mode",
                "rm_get_rm_plus_state_info",
                "rm_delete_robot_arm",
            ],
        )

    def test_controller_fault_survives_successful_state_query(self) -> None:
        """Reject a reported arm fault on both feedback paths."""
        device = controller()
        device.rm_get_current_arm_state.return_value[1]["err"] = {
            "err_len": 1,
            "err": ["4109"],
        }
        sdk = mock.Mock()
        sdk.RoboticArm.return_value = device
        with mock.patch.object(realman, "_sdk", return_value=sdk):
            with realman.RealManArm("test", read_only=True) as arm:
                for read in (arm.arm_pose, arm.state):
                    with self.assertRaisesRegex(RuntimeError, "faults.*4109"):
                        read()
        device.rm_get_rm_plus_mode.assert_not_called()

    def test_arm_pose_reads_controller_without_gripper_io(self) -> None:
        """Read TCP pose and joints without polling RM Plus serial feedback."""
        device = controller()
        sdk = mock.Mock()
        sdk.RoboticArm.return_value = device
        with mock.patch.object(realman, "_sdk", return_value=sdk):
            with realman.RealManArm("test", read_only=True) as arm:
                pose, joints = arm.arm_pose()
        self.assertEqual(len(pose), 6)
        self.assertEqual(len(joints), 7)
        self.assertEqual(
            [call[0] for call in device.method_calls],
            [
                "rm_create_robot_arm",
                "rm_get_current_arm_state",
                "rm_delete_robot_arm",
            ],
        )

    def test_enable_rm_plus_uses_the_sla_baud_rate(self) -> None:
        """Wake RM Plus explicitly after a controller process restarts."""
        device = controller()
        device.rm_set_rm_plus_mode.return_value = 0
        arm = object.__new__(realman.RealManArm)
        arm.ip = "test"
        arm.read_only = False
        arm._lock = threading.RLock()
        arm._arm = device

        arm.enable_rm_plus()

        device.rm_set_rm_plus_mode.assert_called_once_with(
            realman.RM_PLUS_BAUDRATE
        )
        device.rm_get_rm_plus_state_info.assert_called_once_with()
        device.rm_set_gripper_position.assert_not_called()

    def test_enable_waits_for_fresh_plus_feedback(self) -> None:
        """Wait through protocol readiness errors before allowing a command."""
        device = controller()
        device.rm_set_rm_plus_mode.return_value = 0
        device.rm_get_rm_plus_mode.side_effect = [
            (0, 0), (0, 115200), (0, 115200)
        ]
        device.rm_get_rm_plus_state_info.side_effect = [
            (1, {}),
            device.rm_get_rm_plus_state_info.return_value,
        ]
        arm = object.__new__(realman.RealManArm)
        arm.ip = "test"
        arm.read_only = False
        arm._lock = threading.RLock()
        arm._arm = device

        with mock.patch.object(realman.time, "sleep") as sleep:
            arm.enable_rm_plus()

        self.assertEqual(device.rm_get_rm_plus_state_info.call_count, 2)
        self.assertEqual(sleep.call_count, 2)
        device.rm_set_gripper_position.assert_not_called()

    def test_enable_allows_rm_plus_to_finish_a_longer_wakeup(
        self,
    ) -> None:
        """Keep polling through the observed multi-frame startup delay."""
        device = controller()
        device.rm_set_rm_plus_mode.return_value = 0
        device.rm_get_rm_plus_state_info.side_effect = (
            [(1, {})] * 20
            + [device.rm_get_rm_plus_state_info.return_value]
        )
        arm = object.__new__(realman.RealManArm)
        arm.ip = "test"
        arm.read_only = False
        arm._lock = threading.RLock()
        arm._arm = device

        with mock.patch.object(realman.time, "sleep") as sleep:
            arm.enable_rm_plus()

        self.assertEqual(device.rm_get_rm_plus_state_info.call_count, 21)
        self.assertEqual(sleep.call_count, 20)
        device.rm_set_gripper_position.assert_not_called()

    def test_enable_fails_after_bounded_readiness_attempts(self) -> None:
        """Reject persistent missing feedback without issuing gripper motion."""
        device = controller()
        device.rm_set_rm_plus_mode.return_value = 0
        device.rm_get_rm_plus_state_info.return_value = (1, {})
        arm = object.__new__(realman.RealManArm)
        arm.ip = "test"
        arm.read_only = False
        arm._lock = threading.RLock()
        arm._arm = device

        with mock.patch.object(realman.time, "sleep"):
            with self.assertRaisesRegex(
                RuntimeError, r"\[test\].*after enabling 115200.*code=1"
            ):
                arm.enable_rm_plus()

        self.assertEqual(
            device.rm_get_rm_plus_state_info.call_count,
            realman.RM_PLUS_READY_ATTEMPTS,
        )
        device.rm_get_gripper_state.assert_not_called()
        device.rm_set_gripper_position.assert_not_called()

    def test_enable_does_not_retry_reported_device_fault(self) -> None:
        """Reject a reported device fault during readiness polling."""
        device = controller()
        device.rm_set_rm_plus_mode.return_value = 0
        device.rm_get_rm_plus_state_info.return_value[1]["sys_state"] = 1
        arm = object.__new__(realman.RealManArm)
        arm.ip = "test"
        arm.read_only = False
        arm._lock = threading.RLock()
        arm._arm = device

        with mock.patch.object(realman.time, "sleep") as sleep:
            with self.assertRaisesRegex(RuntimeError, "device fault"):
                arm.enable_rm_plus()

        device.rm_get_rm_plus_state_info.assert_called_once_with()
        sleep.assert_not_called()
        device.rm_set_gripper_position.assert_not_called()

    def test_nonblocking_gripper_retries_during_plus_initialization(
        self,
    ) -> None:
        """Retry a command while RM Plus is still becoming ready."""
        device = controller()
        device.rm_set_gripper_position.side_effect = [-1, -1, 0]
        arm = object.__new__(realman.RealManArm)
        arm.ip = "test"
        arm.read_only = False
        arm._lock = threading.RLock()
        arm._arm = device
        with mock.patch.object(realman.time, "sleep"):
            code = arm.set_gripper(85, block=False, timeout=1.0)

        self.assertEqual(code, 0)
        self.assertEqual(device.rm_set_gripper_position.call_count, 3)

    def test_arm_read_failure_does_not_query_the_gripper(self) -> None:
        """Stop a combined state read if the robot pose is unavailable."""
        device = controller()
        device.rm_get_current_arm_state.return_value = (-2, {})
        arm = object.__new__(realman.RealManArm)
        arm.ip = "test"
        arm._lock = threading.RLock()
        arm._arm = device
        with self.assertRaises(RuntimeError):
            arm.state()
        device.rm_get_rm_plus_mode.assert_not_called()

    def test_combined_read_refreshes_pose_on_last_gripper_retry(self) -> None:
        """Reject stale arm readings when the Plus response arrives late."""
        device = controller()
        read = device.rm_get_rm_plus_state_info
        read.side_effect = [(1, {})] * 10 + [read.return_value]
        arm = object.__new__(realman.RealManArm)
        arm.ip = "test"
        arm._lock = threading.RLock()
        arm._arm = device
        with mock.patch.object(realman.time, "sleep"):
            state = arm.state(allow_current_protection=True)
        self.assertEqual(state.gripper, 84)
        self.assertEqual(read.call_count, 11)
        self.assertEqual(device.rm_get_current_arm_state.call_count, 11)
        device.rm_set_gripper_position.assert_not_called()

    def test_read_state_report_distinguishes_selected_and_legacy_feedback(
        self,
    ) -> None:
        """Preserve raw legacy diagnostics alongside the selected Plus value."""
        device = controller()
        package = types.ModuleType("Robotic_Arm")
        sdk = types.ModuleType("Robotic_Arm.rm_robot_interface")
        sdk.RoboticArm = mock.Mock(return_value=device)
        sdk.rm_thread_mode_e = types.SimpleNamespace(RM_TRIPLE_MODE_E=2)
        package.rm_robot_interface = sdk
        config = {
            "arms": {
                role: {"ip": role} for role in ("source_arm", "destination_arm")
            }
        }
        with (
            mock.patch.dict(
                "sys.modules",
                {"Robotic_Arm": package, "Robotic_Arm.rm_robot_interface": sdk},
            ),
            mock.patch.object(
                Path, "read_text", return_value=json.dumps(config)
            ),
            mock.patch.object(bridge.usb_cycle, "save") as save,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            bridge.read_state(Path("unused.json"), Path("unused.output.json"))
        result = save.call_args.args[1]
        self.assertEqual(result["motion_commands_sent"], 0)
        self.assertEqual(result["gripper_commands_sent"], 0)
        self.assertFalse(result["controller_settings_changed"])
        for values in result["arms"].values():
            self.assertEqual(values["gripper"]["actpos"], 0)
            self.assertEqual(values["gripper_feedback"]["position"], 84)
            self.assertEqual(
                values["gripper_feedback"]["source"],
                "rm_plus_state_info.pos[0]",
            )
        self.assertTrue(
            all(
                call[0].startswith("rm_get_")
                or call[0] in ("rm_create_robot_arm", "rm_delete_robot_arm")
                for call in device.method_calls
            )
        )


if __name__ == "__main__":
    unittest.main()
