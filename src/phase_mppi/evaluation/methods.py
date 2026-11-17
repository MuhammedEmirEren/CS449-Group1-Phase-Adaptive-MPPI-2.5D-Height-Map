"""Methods the paired evaluator runs; each one only chooses actions.

The runner owns reset, stepping, the episode cap, official success and timing of the
simulator. A method implements:

``name``                      ledger label
``identity() -> dict``        model/config/code identity recorded once per run
``prepare(case) -> dict|None``  per-case inputs (may raise MethodSkip); recorded per trial
``start(env, case, world, obs)``  reset internal state for a fresh episode
``act(env, obs) -> Decision``   next action, or ``Decision(None, reason)`` to stop
``finish()``                  release per-episode state (always called)

A method never resets or steps the live environment itself. MPPI methods plug in here
once a live phase provider exists; they report requested K/H in ``Decision.planning``
and actual candidates/simulated steps in ``Decision.counters``.
"""

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import perf_counter

import numpy as np

from phase_mppi.common.contracts import CaseKey

REPO = Path(__file__).resolve().parents[3]


class MethodSkip(Exception):
    """The method cannot run this valid case; recorded as ``skipped`` with the reason."""

    def __init__(self, reason, detail=None):
        super().__init__(reason if detail is None else f"{reason}: {detail}")
        self.reason, self.detail = reason, detail


@dataclass(frozen=True)
class Decision:
    action: object                    # (7,) executable action, or None to stop
    reason: str | None = None         # why the method stopped
    timings_s: dict = field(default_factory=dict)   # inference/fsm/map/planning seconds
    counters: dict = field(default_factory=dict)    # candidates/simulated_steps/fallbacks/violations
    phase: str | None = None          # current manipulation phase, when the method has one
    planning: dict | None = None      # requested K/H, when the method plans


class NominalReplay:
    """Open-loop replay of the recorded, executed nominal actions of the same task/init/seed.

    On a shifted scene this is the "do nothing about the shift" baseline. Only strictly
    replay-verified references are used unless provisional ones are explicitly allowed.
    """

    name = "nominal_replay"

    def __init__(self, run_id, *, allow_provisional=False, repo_root=REPO):
        self.run_id, self.allow_provisional = run_id, bool(allow_provisional)
        self.repo_root = Path(repo_root)
        index = json.loads((self.repo_root / "data/manifests" / run_id / "reference_index.json")
                           .read_text(encoding="utf-8"))
        self._status = {CaseKey(**r["case"]): r["validation_status"] for r in index["references"]}
        self._cache, self._actions, self._cursor = {}, None, 0

    def identity(self):
        return dict(name=self.name, nominal_run_id=self.run_id,
                    allow_provisional=self.allow_provisional,
                    kind="open-loop replay of recorded executed nominal actions")

    def prepare(self, case):
        from phase_mppi.vla.references import load_registered_reference

        nominal = replace(case, variant_id="nominal")
        status = self._status.get(nominal, "missing")
        if status in ("missing", "unavailable"):
            raise MethodSkip("nominal_reference_unavailable", status)
        if status == "provisional" and not self.allow_provisional:
            raise MethodSkip("nominal_reference_provisional")
        if nominal not in self._cache:
            reference = load_registered_reference(self.repo_root, self.run_id, nominal,
                                                  allow_provisional=self.allow_provisional)
            self._cache[nominal] = (np.array(reference.actions, dtype=float), dict(
                trajectory_sha256=reference.trajectory.metadata["trajectory_sha256"],
                validation_status=reference.validation_status,
                action_count=len(reference.actions),
                source=Path(reference.source_path).relative_to(self.repo_root.resolve()).as_posix()))
        self._actions, info = self._cache[nominal]
        return dict(info)

    def start(self, env, case, world, obs):
        if self._actions is None:
            raise RuntimeError("prepare must succeed before start")
        self._cursor = 0

    def act(self, env, obs):
        if self._cursor >= len(self._actions):
            return Decision(None, "reference_exhausted")
        action = self._actions[self._cursor].copy()
        self._cursor += 1
        return Decision(action)

    def finish(self):
        self._actions = None


class FreshVLA:
    """Query the frozen policy every ``chunk`` actions, exactly as the nominal collector does.

    ``policy.predict_action_chunk(agent_frame, wrist_frame, proprio, instruction)`` must
    return an object with ``actions`` (N,7) already converted to executable actions.
    """

    name = "fresh_vla"

    def __init__(self, policy, identity):
        if not callable(getattr(policy, "predict_action_chunk", None)):
            raise ValueError("policy must provide predict_action_chunk")
        if not isinstance(identity, dict) or not identity:
            raise ValueError("record the model identity (repo, revision, unnorm key)")
        self.policy, self._identity = policy, dict(identity)
        self._chunk, self._cursor = None, 0

    def identity(self):
        return dict(name=self.name, **self._identity)

    def prepare(self, case):
        return None

    def start(self, env, case, world, obs):
        self._chunk, self._cursor = None, 0

    def act(self, env, obs):
        timings = {}
        if self._chunk is None or self._cursor >= len(self._chunk):
            tick = perf_counter()
            chunk = self.policy.predict_action_chunk(
                env.agent_frame(obs), env.wrist_frame(obs), env.proprioception(obs),
                env.task_description)
            timings["inference"] = perf_counter() - tick
            self._chunk = np.asarray(chunk.actions, dtype=float)
            if self._chunk.ndim != 2 or self._chunk.shape[1] != 7 or not len(self._chunk):
                raise ValueError("policy returned an invalid action chunk")
            self._cursor = 0
        action = self._chunk[self._cursor].copy()
        self._cursor += 1
        return Decision(action, timings_s=timings)

    def finish(self):
        self._chunk = None
