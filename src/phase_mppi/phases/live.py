"""Build the phase provider's enriched observation from a live LIBERO case."""

from dataclasses import replace

import numpy as np

from phase_mppi.environment.nominal import action_metadata
from phase_mppi.heightmaps.heightmap import BOX, box_column
from phase_mppi.phases import Contact, Pose
from phase_mppi.phases.observations import Pose as CorePose
from phase_mppi.phases.providers import project_observation


class LivePhaseObservations:
    def __init__(self, env, world, source):
        # The reference supplies only the rigid bowl's local collision shape and role
        # identities. Poses, contacts and surfaces below are read from the live scene.
        self.static = source.at(0)
        self.metadata = action_metadata(env)
        scene = world.scene
        layers, _ = scene.layer_geoms()
        self.bowl = set(layers[self.static.bowl_name])
        self.plate = set(layers[self.static.plate_name])
        self.support = set(layers[self.static.support_name])
        self.fingers = []
        for name in self.static.finger_names:
            children = scene.descendants(name)
            self.fingers.append({i for i, b in enumerate(scene.geom_bodyid)
                                 if b in children and scene.geom_collides[i]})
        if len(self.fingers) != 2 or not all(self.fingers):
            raise ValueError("live scene does not expose both finger collision groups")
        sim = env._get_robosuite_environment().sim
        self.support_samples = []
        for i in range(sim.data.ncon):
            contact = sim.data.contact[i]
            if abs(float(contact.frame[2])) < .5:
                continue
            geom = self._other(contact, self.support)
            if geom is not None:
                self.support_samples.append((geom, (np.asarray(contact.pos) - scene.geom_xpos[geom])
                                             @ scene.geom_xmat[geom]))
        if not self.support_samples:
            raise ValueError("live initial bowl has no upward contact with its declared support")

    def _other(self, contact, group):
        a, b = int(contact.geom1), int(contact.geom2)
        if a in self.bowl and b in group:
            return b
        if b in self.bowl and a in group:
            return a
        return None

    @staticmethod
    def _height(scene, samples):
        heights = []
        for geom, xy in samples:
            if scene.geom_type[geom] != BOX:
                raise ValueError("phase support surfaces require exact box collision geometry")
            _, height, hit = box_column(scene.geom_xpos[geom], scene.geom_xmat[geom],
                                        scene.geom_size[geom], *map(np.asarray, xy))
            if hit:
                heights.append(float(height))
        if not heights:
            raise ValueError("no live collision surface below the contact samples")
        return max(heights)

    def observe(self, env, world, index, previous_action=None, previous_time=None):
        scene = world.scene
        data = env._get_robosuite_environment().sim.data
        raw = [data.contact[i] for i in range(data.ncon)]

        def touches(group):
            return any(self._other(contact, group) is not None for contact in raw)

        def object_pose(name):
            pose = Pose.from_wxyz(world.object_poses_wxyz[name])
            return CorePose(pose.xyz, pose.quat_xyzw)

        plate = object_pose(self.static.plate_name)
        support = [(geom, (local @ scene.geom_xmat[geom].T + scene.geom_xpos[geom])[:2])
                   for geom, local in self.support_samples]
        pairs = tuple((scene.geom_names[a] or f"geom:{a}", scene.geom_names[b] or f"geom:{b}")
                      for a, b in ((int(c.geom1), int(c.geom2)) for c in raw))
        contacts = tuple(Contact(a, b, c.dist) for (a, b), c in zip(pairs, raw))
        gripper_idx = world.controller.order.index("gripper")
        observation = replace(self.static, case=world.case, reset_id=world.reset_hash,
            state_index=index, time_s=world.time_s,
            dt=1 / world.controller.control_hz if previous_time is None else world.time_s - previous_time,
            ee=CorePose(world.ee_pose.xyz, world.ee_pose.quat_xyzw),
            bowl=object_pose(self.static.bowl_name), plate=plate, action_metadata=self.metadata,
            support_height_m=self._height(scene, support),
            plate_height_m=self._height(scene, [(g, plate.xyz[:2]) for g in self.plate]),
            finger_contacts=tuple(touches(group) for group in self.fingers),
            target_grasped=world.grasped, gripper_qpos=world.gripper_qpos,
            gripper_command=None if previous_action is None else float(previous_action[gripper_idx]),
            contact_pairs=pairs, support_contact=touches(self.support), plate_contact=touches(self.plate),
            variant_valid=True, success=world.official_success)
        return project_observation(observation, object_poses_wxyz=world.object_poses_wxyz,
                                   contacts=contacts)
