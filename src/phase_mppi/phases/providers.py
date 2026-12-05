"""Adapters between the manipulation core and the shared phase components."""

from collections.abc import Mapping
from dataclasses import fields, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from phase_mppi.common.contracts import CaseKey
from phase_mppi.phases.alignment import AlignmentPolicy, PhaseAligner
from phase_mppi.phases.annotation import annotate_source
from phase_mppi.phases.configuration import PhaseConfiguration
from phase_mppi.phases.contracts import (
    Contact, ControllerSpec, HeldObject, IntendedContact, PhaseComponents,
    PhaseDecision, PhaseObservation, Pose, content_hash, plain,
)
from phase_mppi.phases.fsm import FSMMemory, _plain, advance as advance_core
from phase_mppi.phases.guards import profile_from_config
from phase_mppi.phases.observations import (
    PhaseObservation as CoreObservation, Pose as CorePose, RecordedObservations,
)
from phase_mppi.phases.targets import HeldObject as CoreHeldObject, _quaternion

SCHEMA_VERSION = 1
CORE_ORDER = ("dx", "dy", "dz", "drot_x", "drot_y", "drot_z", "gripper")
CORE_FIELDS = (
    "dt", "support_name", "bowl_points_local", "support_height_m", "plate_height_m",
    "finger_contacts", "finger_names", "contact_pairs", "support_contact", "plate_contact",
    "geometry_source", "source_identity", "reference_status", "variant_valid", "action_metadata",
)


def _controller(metadata):
    try:
        return ControllerSpec.from_metadata(metadata)
    except (KeyError, TypeError) as error:
        raise ValueError("phase adapter requires complete controller metadata") from error


def project_observation(observation, *, object_poses_wxyz=None, contacts=None):
    """Copy an enriched live/recorded core observation into the shared contract.

    Resolved contacts and collision surfaces remain in a versioned projection.
    Name-only contact pairs cannot supply signed distances, so ``contacts`` stays
    unknown unless the caller supplies measured Contact records.
    """
    if not isinstance(observation, CoreObservation):
        raise ValueError("projection requires an enriched core PhaseObservation")
    observation.validate()
    if object_poses_wxyz is None:
        object_poses_wxyz = {}
        for name, pose in ((observation.bowl_name, observation.bowl),
                           (observation.plate_name, observation.plate)):
            x, y, z, w = pose.quat_xyzw
            object_poses_wxyz[name] = (*pose.xyz, w, x, y, z)
    core = {name: _plain(getattr(observation, name)) for name in CORE_FIELDS}
    return PhaseObservation(
        case=observation.case, reset_hash=observation.reset_id,
        state_index=observation.state_index, time_s=observation.time_s,
        controller=_controller(observation.action_metadata),
        ee_pose=Pose(observation.ee.xyz, observation.ee.quat_xyzw),
        object_poses_wxyz=object_poses_wxyz,
        roles=dict(bowl=observation.bowl_name, plate=observation.plate_name),
        official_success=observation.success, gripper_qpos=observation.gripper_qpos,
        gripper_command=observation.gripper_command, grasped=observation.target_grasped,
        contacts=contacts, support_geometry=dict(phase_core=dict(schema_version=SCHEMA_VERSION,
                                                               **core)))


def core_observation(observation):
    """Restore core fields while keeping shared poses, identity and flags authoritative."""
    if not isinstance(observation, PhaseObservation):
        raise ValueError("adapter requires the shared PhaseObservation")
    data = (observation.support_geometry or {}).get("phase_core")
    if (not isinstance(data, Mapping) or type(data.get("schema_version")) is not int
            or data.get("schema_version") != SCHEMA_VERSION
            or set(data) != {"schema_version", *CORE_FIELDS}):
        raise ValueError("observation is missing the versioned phase_core geometry projection")
    values = {name: data[name] for name in CORE_FIELDS}
    metadata = plain(values["action_metadata"])
    if _controller(metadata) != observation.controller:
        raise ValueError("phase_core controller metadata disagrees with the shared controller")
    if "relative" not in str(metadata.get("frame", "")):
        raise ValueError("phase adapter requires relative OSC_POSE commands")
    order = observation.controller.order
    arm_order = [name for name in order if name != "gripper"]
    for key in ("low", "high"):
        metadata[key] = [metadata[key][order.index(name)] for name in CORE_ORDER]
    for key in ("input_min", "input_max", "output_min", "output_max"):
        if key in metadata:
            metadata[key] = [metadata[key][arm_order.index(name)] for name in CORE_ORDER[:-1]]
    metadata["order"] = CORE_ORDER
    values["action_metadata"] = metadata
    if observation.gripper_qpos is None:
        raise ValueError("phase adapter requires observed gripper positions")
    poses = {role: Pose.from_wxyz(observation.object_poses_wxyz[observation.roles[role]])
             for role in ("bowl", "plate")}
    return CoreObservation(
        case=observation.case, reset_id=observation.reset_hash,
        state_index=observation.state_index, time_s=observation.time_s,
        ee=CorePose(observation.ee_pose.xyz, observation.ee_pose.quat_xyzw),
        bowl=CorePose(poses["bowl"].xyz, poses["bowl"].quat_xyzw),
        plate=CorePose(poses["plate"].xyz, poses["plate"].quat_xyzw),
        bowl_name=observation.roles["bowl"], plate_name=observation.roles["plate"],
        success=observation.official_success, target_grasped=observation.grasped,
        gripper_qpos=observation.gripper_qpos, gripper_command=observation.gripper_command,
        **values).validate()


def _tuples(value):
    if isinstance(value, (tuple, list)):
        return tuple(_tuples(item) for item in value)
    return value


def _restore_memory(memory, version):
    if not memory:
        return None
    if (set(memory) - {"schema_version", "provider_version", "core", "phase"}
            or type(memory.get("schema_version")) is not int
            or memory.get("schema_version") != SCHEMA_VERSION
            or memory.get("provider_version") != version):
        raise ValueError("phase provider memory changed; explicitly reset the FSM")
    if not isinstance(memory.get("core"), Mapping):
        raise ValueError("missing core FSM memory")
    data = dict(memory["core"])
    if set(data) != {field.name for field in fields(FSMMemory)}:
        raise ValueError("incomplete core FSM memory")
    try:
        if data["case"] is not None:
            data["case"] = CaseKey(**data["case"])
        if data["target"] is not None:
            data["target"] = CorePose(**data["target"])
        if data["held_object"] is not None:
            data["held_object"] = CoreHeldObject(**data["held_object"])
        restored = FSMMemory(**{key: _tuples(value) for key, value in data.items()})
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid core FSM memory: {error}") from error
    if memory.get("phase", restored.phase) != restored.phase:
        raise ValueError("shared phase disagrees with core FSM memory")
    return restored


def _held_object(held, observation):
    if held is None:
        return None
    transform = np.asarray(held.T_ee_bowl)
    points = np.asarray(held.points_local) @ transform[:3, :3].T + transform[:3, 3]
    low, high = points[:, :2].min(axis=0), points[:, :2].max(axis=0)
    footprint = ((low[0], low[1]), (high[0], low[1]),
                 (high[0], high[1]), (low[0], high[1]))
    # World-down is generally not EE-local -Z (the recorded gripper points down).
    from phase_mppi.phases.observations import rotation_matrix

    world = points @ rotation_matrix(observation.ee_pose.quat_xyzw).T + observation.ee_pose.xyz
    lower = points[int(np.argmin(world[:, 2]))]
    return HeldObject(
        held.name, Pose(transform[:3, 3], _quaternion(transform[:3, :3]), "ee"),
        footprint, lower, held.geometry_source, collision_points_local_m=held.points_local)


def build_components(config, *, allow_provisional=False, mode="reduced", reference_sources=(),
                     reference_index=None):
    """Compose the real core, current reference annotations, aligner and mask policy.

    Offline ``observe`` accepts an episode directory. Live callers project their
    enriched observation with ``project_observation`` and may provide validated
    nominal RecordedObservations in ``reference_sources``. Caches contain source
    data/derived reference segments only; live memory stays in each returned output.
    ``mode="full_arm"`` enables all six continuous arm coordinates in planning phases.
    ``reference_index`` overrides only how the aligner picks the recorded index inside
    the live phase segment (``physical_progress`` or ``elapsed_steps``).
    """
    from phase_mppi.phases.masks import MaskPolicy

    if (not isinstance(config, PhaseConfiguration) or config.missing
            or not {"fsm", "masks", "alignment"} <= config.components.keys()):
        raise ValueError("phase provider requires the complete PhaseConfiguration")
    if type(allow_provisional) is not bool:
        raise ValueError("provisional development requires an explicit boolean policy")
    profiles = {task: profile_from_config(task, config.components["fsm"],
                                          allow_provisional=allow_provisional)
                for task in range(10)}
    policy = AlignmentPolicy.from_config(config.components["alignment"])
    if reference_index is not None:
        policy = replace(policy, reference_index=reference_index)
    mask = MaskPolicy.from_config(config.components["masks"], mode)
    version = content_hash(dict(schema_version=SCHEMA_VERSION, config=config.sha256,
                                allow_provisional=allow_provisional, mode=mode))
    sources = {}
    for source in reference_sources:
        if (not isinstance(source, RecordedObservations)
                or source.reference_status not in ("verified", "provisional")
                or (source.reference_status == "provisional" and not allow_provisional)):
            raise ValueError("reference sources require verified or permitted provisional recordings")
        key = source.metadata["trajectory_sha256"]
        if key in sources:
            raise ValueError("duplicate reference source")
        sources[key] = source

    @lru_cache(maxsize=1)
    def recording(path):
        return RecordedObservations(path)

    paths = {}

    def observe(episode_path, state_index):
        path = str(Path(episode_path).resolve())
        source = recording(path)
        paths[source.metadata["trajectory_sha256"]] = path
        core = source.at(state_index)
        names = source.geometry_metadata["geom_names"]
        contacts = tuple(Contact(names[c["geom1"]] or f"geom:{c['geom1']}",
                                 names[c["geom2"]] or f"geom:{c['geom2']}", c["dist"])
                         for c in source.contacts[state_index]["contacts"])
        return project_observation(core, contacts=contacts, object_poses_wxyz=dict(zip(
            source.metadata["object_names"], source.trace.arrays["object_poses_wxyz"][state_index])))

    def advance(observation, memory):
        core = core_observation(observation)
        if core.case.task_id not in profiles:
            raise ValueError("phase adapter requires a task profile for this task ID")
        profile = profiles[core.case.task_id]
        decision = advance_core(core, _restore_memory(memory, version), profile)
        return PhaseDecision(
            phase=decision.phase, status=decision.status, reason=decision.reason,
            target_pose=None if decision.target is None else
            Pose(decision.target.xyz, decision.target.quat_xyzw),
            held_object=_held_object(decision.held_object, observation),
            intended_contacts=tuple(IntendedContact(a, b, profile.value("penetration_limit_m"))
                                    for a, b in decision.intended_contacts),
            guard_metrics=decision.guard_metrics, planning_allowed=decision.planning_allowed,
            next_memory=dict(schema_version=SCHEMA_VERSION, provider_version=version,
                             core=_plain(decision.next_memory)))

    aligners = {}

    def align(observation, decision, reference, memory):
        key = (reference.trajectory_sha256, reference.validation_status)
        if key not in aligners:
            source = sources.get(reference.trajectory_sha256)
            if source is None:
                # The observer knows the explicit episode path; no case/path guessing.
                path = paths.get(reference.trajectory_sha256)
                if path is not None:
                    source = RecordedObservations(path, reference.validation_status,
                                                  allow_provisional=allow_provisional)
            if source is None:
                return PhaseAligner(policy, ())(observation, decision, reference, memory)
            if (source.case != reference.case or source.reference_status != reference.validation_status
                    or tuple(map(tuple, source.trace.arrays["actions"])) != reference.actions
                    or ControllerSpec.from_metadata(source.metadata["action_metadata"]) != reference.controller):
                raise ValueError("reference source disagrees with the exact permitted nominal")
            annotation = annotate_source(source, reference_status=reference.validation_status,
                                         allow_provisional=allow_provisional,
                                         profile=profiles[source.case.task_id], alignment_policy=policy)
            if annotation.reference_segments is None:
                raise ValueError("permitted reference did not produce phase segments")
            aligners[key] = PhaseAligner(policy, (annotation.reference_segments,))
        return aligners[key](observation, decision, reference, memory)

    return PhaseComponents(advance, align, mask, "live_manipulation", version, observe)
