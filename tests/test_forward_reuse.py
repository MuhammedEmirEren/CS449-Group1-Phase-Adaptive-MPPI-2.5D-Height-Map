"""The scoped forward override must never escape a candidate step."""

from types import SimpleNamespace

import pytest

from phase_mppi.controllers.forward_reuse import _step_with_forward_reuse


class Sim:
    def __init__(self):
        self.forwards = 0

    def forward(self):
        self.forwards += 1


class Controller:
    def __init__(self, sim):
        self.sim = sim
        self.new_update = True
        self.fail = False

    def update(self, force=False):
        if self.new_update or force:
            self.sim.forward()
            if self.fail:
                raise RuntimeError("update failed")
            self.new_update = False


class Environment:
    def __init__(self, controller):
        self.controller = controller
        self.sim = controller.sim

    def _pre_action(self, action, policy_step=False):
        self.controller.update()
        self.controller.update()
        self.controller.update(force=True)

    def step(self, action):
        self.sim.forward()
        self._pre_action(action, policy_step=True)
        # Forced observations or restoration outside pre-action must still forward.
        self.controller.update(force=True)
        return action


def test_reuse_is_local_to_pre_action_and_keeps_forced_updates():
    sim = Sim()
    controller = Controller(sim)
    env = Environment(controller)
    step = _step_with_forward_reuse(env.step, env, controller, sim)
    assert step("action") == "action"
    assert sim.forwards == 3
    assert not controller.new_update

    controller.new_update = True
    env.step("stock action")
    assert sim.forwards == 7


def test_failed_step_removes_every_override():
    sim = Sim()
    controller = Controller(sim)
    env = Environment(controller)
    step = _step_with_forward_reuse(env.step, env, controller, sim)
    controller.fail = True
    with pytest.raises(RuntimeError, match="update failed"):
        step("action")
    for instance, name in ((sim, "forward"), (env, "_pre_action"), (controller, "update")):
        assert name not in vars(instance)
    assert sim.forwards == 1
    controller.fail = False
    controller.update(force=True)
    assert sim.forwards == 2


def test_reuse_skips_other_suites(monkeypatch):
    from phase_mppi.controllers import forward_reuse

    monkeypatch.setattr(forward_reuse, "_validated_runtime", lambda: True)
    worker = SimpleNamespace(config=SimpleNamespace(suite="libero_object"), step=lambda action: action)
    assert forward_reuse.candidate_step(worker) is worker.step
