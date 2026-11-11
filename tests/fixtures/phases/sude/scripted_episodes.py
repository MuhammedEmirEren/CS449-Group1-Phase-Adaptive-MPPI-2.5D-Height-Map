"""Synthetic scripted episodes for annotation tests (no LFS data, simulator or model).

Each episode is generated closed-loop: the EE is moved to the live FSM target and
contacts are scripted per phase. These are synthetic kinematic fixtures; they test
indexing, event bookkeeping and failure retention, not physical grasp accuracy.
"""

from dataclasses import replace
from itertools import product

import numpy as np

from phase_mppi.common.contracts import CaseKey
from phase_mppi.phases.fsm import advance
from phase_mppi.phases.guards import load_profile
from phase_mppi.phases.observations import PhaseObservation, Pose

METADATA = {"order": ["dx", "dy", "dz", "drot_x", "drot_y", "drot_z", "gripper"],
            "frame": "world (relative OSC_POSE)", "units": "normalized controller inputs",
            "ee_quaternion": "xyzw", "object_quaternion": "wxyz", "control_freq": 20,
            "gripper": "+1 closes / -1 opens; inherited OFT conversion applied once",
            "low": [-1] * 7, "high": [1] * 7,
            "input_min": [-1]*6, "input_max": [1]*6,
            "output_min": [-0.05]*3 + [-0.5]*3, "output_max": [0.05]*3 + [0.5]*3}


def first_observation(case=None):
    return PhaseObservation(
        case=case or CaseKey(0, 0, 0), reset_id="scripted-episode", state_index=0, time_s=0.0,
        dt=0.05, ee=Pose((0.1, 0.0, 0.88), (0.0, 0.0, 0.0, 1.0)),
        bowl=Pose((0.1, 0.0, 0.82), (0.0, 0.0, 0.0, 1.0)),
        plate=Pose((0.4, 0.1, 0.8), (0.0, 0.0, 0.0, 1.0)),
        bowl_name="bowl", plate_name="plate", support_name="table",
        bowl_points_local=tuple(product((-0.04, 0.04), (-0.03, 0.03), (-0.02, 0.02))),
        support_height_m=0.8, plate_height_m=0.8, finger_contacts=(False, False),
        target_grasped=False, gripper_qpos=(0.04, -0.04), gripper_command=-1.0,
        action_metadata=METADATA, contact_pairs=(), support_contact=True,
        geometry_source="synthetic boxes", finger_names=("left_finger", "right_finger"))


def scripted_profile(task_id=0):
    original = load_profile(task_id)
    return replace(original, grasp_offset_bowl=(0.0, 0.0, 0.05),
                   grasp_orientation_bowl_xyzw=(0.0, 0.0, 0.0, 1.0),
                   calibration={"status": "synthetic"})


def _next(obs, **changes):
    return replace(obs, state_index=obs.state_index + 1, time_s=obs.time_s + obs.dt, **changes)


def _shift(pose, delta):
    return replace(pose, xyz=tuple(np.asarray(pose.xyz) + delta))


HOLD = dict(finger_contacts=(True, True), target_grasped=True, gripper_command=1.0,
            gripper_qpos=(0.01, -0.01),
            contact_pairs=(("left_finger", "bowl"), ("right_finger", "bowl")))
OPEN = dict(finger_contacts=(False, False), target_grasped=False, gripper_command=-1.0,
            gripper_qpos=(0.04, -0.04), contact_pairs=())


def scripted(kind="success_at_release", steps=140, case=None, profile=None):
    """Kinds: success_at_release, success_after_retreat, no_grasp, drop_after_lift,
    success_during_grasp."""
    profile = profile or scripted_profile()
    obs = first_observation(case)
    observations, memory, dropped = [obs], None, False
    for _ in range(steps):
        decision = advance(obs, memory, profile)
        memory = decision.next_memory
        phase, target = decision.phase, decision.target
        if obs.success or decision.status in ("failed", "fallback_required") and kind != "no_grasp":
            break
        changes = {}
        if phase in ("MOVE_ABOVE", "APPROACH", "RETREAT") and target is not None:
            changes["ee"] = target
        if phase == "GRASP":
            if kind == "success_during_grasp":
                changes["success"] = True                  # FSM never confirmed the grasp.
            elif kind == "no_grasp":
                changes.update(OPEN)                       # Closes on air: no contact.
                changes["gripper_command"] = 1.0
            else:
                changes.update(HOLD, ee=_shift(obs.ee, [0, 0, 0.002]),
                               bowl=_shift(obs.bowl, [0, 0, 0.002]))
        if phase in ("LIFT", "TRANSPORT", "PLACE") and target is not None:
            if (kind == "drop_after_lift" and phase == "TRANSPORT") or dropped:
                dropped = True
                changes.update(OPEN, ee=_shift(obs.ee, [0, 0, 0.003]))
                changes["bowl"] = replace(obs.bowl, xyz=(obs.bowl.xyz[0], obs.bowl.xyz[1], 0.82))
                changes["support_contact"] = True
            else:
                changes.update(HOLD, ee=target, support_contact=False,
                               bowl=_shift(obs.bowl, np.asarray(target.xyz) - obs.ee.xyz),
                               plate_contact=phase == "PLACE")
        if phase == "RELEASE":
            changes.update(OPEN, plate_contact=True)
            if kind == "success_at_release":
                changes["success"] = True
        if phase == "RETREAT" and kind == "success_after_retreat":
            changes["success"] = True
        if phase in ("RECOVER", "START", "DONE") and not changes:
            changes = {}
        obs = _next(obs, **changes)
        observations.append(obs)
    return ScriptedSource(observations, kind)


class ScriptedSource:
    """Same interface the annotator uses from RecordedObservations."""

    def __init__(self, observations, kind):
        self.observations = tuple(observations)
        self.case = observations[0].case
        success = any(o.success for o in observations)
        self.metadata = dict(trajectory_sha256=format(abs(hash(kind)), "x").rjust(64, "0")[:64],
                             reset_hash="0" * 64, success=success,
                             status="complete" if success else "incomplete",
                             action_metadata=METADATA, artifact_sha256={})
        self.geometry_source = "synthetic boxes"
        self.kind = kind

    def __len__(self):
        return len(self.observations)

    def at(self, index):
        return self.observations[index]
