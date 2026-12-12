#!/home/ym-gpu-3/miniforge3/bin/python
"""Diagnose slip and contact evidence in the failed physical trial."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence

import mujoco
import numpy as np

from replay import replay_capture

OUT = replay_capture.OUT


def main(argv: Sequence[str] | None = None) -> int:
    """Run the module command line interface.

    Args:
        argv: Command arguments; None reads the process command line.

    Returns:
        Process exit status; zero indicates success.
    """
    with np.load(OUT / "usb_candidate.npz") as archive:
        trace = {k: archive[k] for k in archive.files}
    with np.load(OUT / "reference.npz") as archive:
        reference = {k: archive[k] for k in archive.files}
    commands = json.loads((OUT / "gripper_commands.json").read_text())
    model = replay_capture.load_physics_model("contacts", True)
    for body in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body) or ""
        if name.startswith("usb_") and name != "usb_0":
            model.body_gravcomp[body] = 1
            model.geom_contype[model.geom_bodyid == body] = 0
            model.geom_conaffinity[model.geom_bodyid == body] = 0
            model.body_contype[body] = 0
            model.body_conaffinity[body] = 0
    data = mujoco.MjData(model)
    usb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "usb_0")
    _, dof, actuators, _, jaws = replay_capture.indices(model)
    kp = model.actuator_gainprm[actuators, 0]
    kv = -model.actuator_biasprm[actuators, 2]
    damping = model.dof_damping[dof]
    samples = []
    selected = np.flatnonzero(
        (trace["time"] >= 14.3) & (trace["time"] <= 18.5)
    )[::3]
    for i in selected:
        data.qpos[:] = trace["qpos_all"][i]
        data.qvel[:] = trace["qvel_all"][i]
        data.time = trace["time"][i]
        data.ctrl[actuators] = (
            reference["qpos"][i].ravel()
            + (kv + damping) * reference["qvel"][i].ravel() / kp
        )
        command = reference["jaw"][i].copy()
        command[0] = commands["initial_model_drive_rad"]
        for event in commands["events"]:
            if event["time_s"] <= data.time:
                command[0] = event["model_drive_rad"]
        data.ctrl[jaws] = np.repeat(command, 2)
        mujoco.mj_forward(model, data)
        partners = {}
        contact_details = []
        for ci, contact in enumerate(data.contact[: data.ncon]):
            bodies = model.geom_bodyid[[contact.geom1, contact.geom2]]
            if usb not in bodies:
                continue
            partner = bodies[1] if bodies[0] == usb else bodies[0]
            name = mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_BODY, int(partner)
            )
            partners[name] = partners.get(name, 0) + 1
            if "carrier" not in name and not name.endswith("_cad"):
                continue
            force = np.zeros(6)
            mujoco.mj_contactForce(model, data, ci, force)
            contact_details.append(
                {
                    "body": name,
                    "normal_force_n": float(force[0]),
                    "tangent_force_n": float(np.linalg.norm(force[1:3])),
                    "friction": contact.friction.tolist(),
                    "world_position_m": contact.pos.tolist(),
                }
            )
        samples.append(
            {
                "time_s": float(data.time),
                "jaw_drive_reference_rad": float(reference["jaw"][i, 0]),
                "jaw_drive_actual_rad": float(trace["jaw"][i, 0]),
                "jaw_command_rad": float(command[0]),
                "jaw_actuator_force_nm": data.actuator_force[jaws[:2]].tolist(),
                "jaw_actuator_force_limit_nm": model.actuator_forcerange[
                    jaws[:2]
                ].tolist(),
                "usb_position_world_m": trace["usb_position_world"][i].tolist(),
                "contact_partner_counts": partners,
                "finger_contacts": contact_details,
            }
        )
    touching = np.flatnonzero(trace["usb_gripper_contacts"] > 0)
    after_close = np.flatnonzero(
        (trace["time"] > 15) & (reference["gripper_reading"][:, 0] < 40)
    )
    lost = after_close[trace["usb_gripper_contacts"][after_close] == 0]
    report = {
        "source_trial": "usb_candidate_report.json",
        "task_success_verified": False,
        "maximum_lift_above_initial_mm": float(
            (
                trace["usb_position_world"][:, 2].max()
                - trace["usb_position_world"][0, 2]
            )
            * 1000
        ),
        "first_finger_contact_s": float(trace["time"][touching[0]])
        if len(touching)
        else None,
        "last_finger_contact_s": float(trace["time"][touching[-1]])
        if len(touching)
        else None,
        "first_no_contact_after_15s_s": float(trace["time"][lost[0]])
        if len(lost)
        else None,
        "closed_real_readback_median": float(
            np.median(reference["gripper_reading"][after_close, 0])
        ),
        "sim_drive_median_when_contact_lost_rad": float(
            np.median(trace["jaw"][lost, 0])
        ),
        "real_mapped_drive_median_same_frames_rad": float(
            np.median(reference["jaw"][lost, 0])
        ),
        "interpretation": (
            "Simulation briefly grips then loses USB contact "
            "and closes beyond the loaded real readback. Arm "
            "tracking alone does not explain or validate grasp "
            "retention."
        ),
        "unidentified_causes": [
            "Force/friction/compliance and contact shape mismatch",
            "Capture-specific USB seating, dimensions and alignment",
            ("Image-derived readback mapping and actual fingertip geometry"),
        ],
        "force_evaluation": (
            "mj_forward recomputation at saved physical qpos/"
            "qvel and reconstructed controls; sampled "
            "diagnostics, not independent force measurements."
        ),
        "samples": samples,
    }
    (OUT / "usb_grip_diagnosis.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "samples"}, indent=2
        )
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
