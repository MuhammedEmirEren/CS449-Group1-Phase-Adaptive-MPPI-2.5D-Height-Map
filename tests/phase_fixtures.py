"""Synthetic contract fixtures, not calibrated manipulation algorithms."""

from phase_mppi.common.contracts import CaseKey
from phase_mppi.phases.configuration import CONTROLLER
from phase_mppi.phases.contracts import (
    AlignmentResult, ControllerSpec, HeldObject, NominalReference, Phase, PhaseComponents,
    PhaseDecision, PhaseObservation, PhaseStatus, Pose,
)


def observation(index=0, case=None, order=None, **kwargs):
    order = order or ("dx", "dy", "dz", "drot_x", "drot_y", "drot_z", "gripper")
    data = dict(case=case or CaseKey(0, 0, 0), reset_hash="0"*64, state_index=index,
                time_s=index / 20, controller=ControllerSpec(order, [-1]*7, [1]*7,
                    [-0.05]*3 + [-0.5]*3, [0.05]*3 + [0.5]*3, 20),
                ee_pose=Pose((0.1, 0.2, 0.5), (0, 0, 0, 1)),
                object_poses_wxyz={"bowl": (0.1, 0.2, 0.4, 1, 0, 0, 0),
                                    "plate": (0.3, 0.2, 0.4, 1, 0, 0, 0)},
                roles={"bowl": "bowl", "plate": "plate"}, official_success=False)
    return PhaseObservation(**{**data, **kwargs})


def reference(case=None, status="verified", controller=None):
    return NominalReference(case=case or CaseKey(0, 0, 0), trajectory_sha256="a"*64,
                            validation_status=status, actions=[(0.1, 0.2, 0.3, 0.1, -0.1, 0.2, 1)]*5,
                            controller=controller or observation().controller)


def held_object(name="bowl"):
    return HeldObject(name, Pose((0, 0, -0.05), (0, 0, 0, 1), "ee"),
                      ((-0.01, -0.01), (0.01, -0.01), (0, 0.01)), (0, 0, -0.08), "synthetic")


def components(advance=None, align=None, mask=None, observe=None):
    def default_advance(obs, memory):
        return PhaseDecision(phase=Phase.LIFT, status=PhaseStatus.RUNNING,
                             reason="synthetic fixture", target_pose=obs.ee_pose,
                             held_object=held_object(),
                             next_memory={"calls": memory.get("calls", 0) + 1})

    def default_align(obs, decision, ref, memory):
        cursor = min(obs.state_index, len(ref.actions))
        return AlignmentResult(segment=(0, len(ref.actions)), cursor=cursor,
                               usable_horizon=min(2, len(ref.actions)-cursor), progress=cursor/5,
                               reason="synthetic fixture", next_memory={"cursor": cursor})

    return PhaseComponents(advance or default_advance, align or default_align,
                           mask or (lambda o, d: tuple(int(n == "dz") for n in o.controller.order)),
                           "synthetic-test-fixture", "1", observe)


def parameter(value, unit="unitless"):
    return dict(value=value, unit=unit, rationale="synthetic test", evidence=["synthetic fixture"])


def component_config(kind):
    parameters = {
        "fsm": dict(hysteresis=parameter({"distance": dict(enter=0.01, exit=0.02, unit="m")}),
                    min_dwell_s=parameter(0.1, "s"), timeout_s=parameter(2, "s"),
                    max_retries=parameter(1, "count"), grasp_confirm_steps=parameter(2, "steps"),
                    loss_confirm_steps=parameter(2, "steps")),
        "masks": dict(phase_coordinates=parameter({p.value: [] for p in Phase}, "action_names")),
        "alignment": dict(cursor_policy=parameter("phase_monotonic"),
                          horizon_end_policy=parameter("truncate"),
                          progress_features=parameter({"LIFT": "support_relative_height"})),
    }[kind]
    return dict(schema_version=1, kind=kind, controller=CONTROLLER.copy(), parameters=parameters,
                task_overrides={}, provenance=dict(calibration_cases_sha256="b"*64,
                                                   code_revision="synthetic-test"))
