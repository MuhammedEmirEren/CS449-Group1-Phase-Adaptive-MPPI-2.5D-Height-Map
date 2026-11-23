"""Reuse robosuite's pre-action forward pass in private LIBERO-Spatial rollouts."""

from functools import cache
from importlib.metadata import PackageNotFoundError, version


@cache
def _validated_runtime():
    try:
        return (version("robosuite") == "1.4.0" and version("mujoco") == "3.8.1"
                and version("hf-libero") == "0.1.4" and version("lerobot") == "0.6.1")
    except PackageNotFoundError:
        return False


def candidate_step(worker):
    """Return a step callable scoped to the validated simulator and controller."""
    if worker.config.suite != "libero_spatial" or not _validated_runtime():
        return worker.step

    import mujoco
    from robosuite.controllers.osc import OperationalSpaceController
    from robosuite.robots.single_arm import SingleArm
    from robosuite.utils.binding_utils import MjSim

    env = worker._get_robosuite_environment()
    # hf-libero registers this class lazily. The exported name can still be
    # None in the package namespace from before the LeRobot backend opened.
    env_type = type(env)
    if ((env_type.__module__, env_type.__qualname__) != (
            "libero.libero.envs.problems.libero_tabletop_manipulation",
            "Libero_Tabletop_Manipulation") or len(env.robots) != 1):
        return worker.step
    robot = env.robots[0]
    controller, sim = robot.controller, env.sim
    if (type(robot) is not SingleArm or type(controller) is not OperationalSpaceController
            or type(sim) is not MjSim or robot.sim is not sim or controller.sim is not sim
            or controller.interpolator_pos is not None or controller.interpolator_ori is not None
            or sim.model._model.nplugin
            or any(getattr(mujoco, name)() is not None
                   for name in dir(mujoco) if name.startswith("get_mjcb_"))):
        return worker.step
    # Instance overrides can change the ordering or observable effects of the calls below.
    if (vars(env).keys() & {"step", "_pre_action"} or "control" in vars(robot)
            or vars(controller).keys() & {"update", "run_controller", "set_goal"}
            or vars(sim).keys() & {"forward", "step"}):
        return worker.step
    return _step_with_forward_reuse(worker.step, env, controller, sim)


def _step_with_forward_reuse(step, env, controller, sim):
    pre_action, update = env._pre_action, controller.update
    in_pre_action = False

    def already_forwarded():
        pass

    def update_controller(force=False):
        if force or not in_pre_action or not controller.new_update:
            return update(force=force)
        # MujocoEnv.step forwards just before _pre_action. For this single-arm
        # path nothing writes to the model/data before OSC reads it in update.
        sim.forward = already_forwarded
        try:
            return update()
        finally:
            del sim.forward

    def run_pre_action(action, policy_step=False):
        nonlocal in_pre_action
        in_pre_action = True
        try:
            return pre_action(action, policy_step=policy_step)
        finally:
            in_pre_action = False

    def run_step(action):
        env._pre_action = run_pre_action
        controller.update = update_controller
        try:
            return step(action)
        finally:
            del controller.update
            del env._pre_action

    return run_step
