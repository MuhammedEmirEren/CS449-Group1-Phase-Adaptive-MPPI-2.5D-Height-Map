"""Rich recordings for one interactive inspection of a frozen case."""

import json
import os
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from phase_mppi.evaluation.ledger import REPO, VariantManifest, load_evaluation_config
from phase_mppi.evaluation.methods import NominalReplay
from phase_mppi.evaluation.mppi_method import PhaseAdaptiveMPPI
from phase_mppi.evaluation.selective_method import SelectivePhaseAdaptiveMPPI
from phase_mppi.evaluation.runner import open_task_env, run_trial
from phase_mppi.evaluation.traces import TrialTrace
from phase_mppi.phases.contracts import plain

METHODS = {"replay": ("replay",), "mppi": ("mppi",), "compare": ("replay", "mppi"),
           "selective": ("selective",)}
STOP_REQUEST = ".stop-request"


def process_start(pid):
    """Linux process start tick, used to check whether a detached recording is alive."""
    try:
        return Path(f"/proc/{int(pid)}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (ValueError, OSError, IndexError):
        return None


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


class ReviewReplay(NominalReplay):
    """Label replay actions by their recorded phase while leaving the actions intact."""

    def prepare(self, case):
        from phase_mppi.phases.annotation import annotate_episode

        info = super().prepare(case)
        annotation = annotate_episode(REPO / info["source"], reference_status=info["validation_status"],
                                      allow_provisional=self.allow_provisional)
        self.phases = annotation.state_phase
        return info

    def act(self, env, obs):
        step = self._cursor
        decision = super().act(env, obs)
        return replace(decision, phase=str(self.phases[step])) if decision.action is not None else decision


class Capture:
    """Write an annotated two-camera video and collect a compact live phase timeline."""

    def __init__(self, directory, method, case, progress, *, deferred_video=False):
        self.directory, self.method, self.case, self.progress = directory, method, case, progress
        self.deferred_video = deferred_video
        self.writer, self.observation, self.latest_plan = None, None, None
        self.steps, self.phases, self.maps = [], [], {}

    def plan(self, output, height_map, report):
        order = output.observation.controller.order
        self.latest_plan = dict(
            state_index=output.observation.state_index, phase=output.phase.value,
            fallback=report["status"] == "fallback", phase_reason=output.decision.reason,
            plan_reason=report["reason"], mask=[name for name, on in zip(order, output.action_mask) if on],
            action_order=list(order), nominal_action=report.get("nominal_action"),
            correction=report.get("delta_action"), samples=report["samples"], horizon=report["horizon"],
            valid_candidates=report.get("valid_candidates"), scores=report.get("scores", []),
            goal_cost=report.get("cost_terms", {}).get("goal", []),
            clearance_cost=report.get("cost_terms", {}).get("clearance", []),
            effective_sample_size=report["effective_sample_size"],
            temperature=report.get("temperature"), noise_std=report.get("noise_std"),
            place_descent_prior_neutralized=report.get("place_descent_prior_neutralized", False),
            reference_mode=report["reference_mode"], reference_cursor=output.alignment.cursor,
            recorded_horizon=output.alignment.usable_horizon,
            target_xyz=output.target_pose.xyz if output.target_pose else None,
            guard_metrics=plain(output.decision.guard_metrics))
        if "selective" in report:
            self.latest_plan["selective"] = report["selective"]
        self.current_map = height_map if report.get("selective", {}).get("map_current", True) else None

    def frame(self, env, observation, step, decision, success):
        self.observation = observation
        self.fps = env.config.fps
        if step == 0:
            self.maps["start"] = _final_map(env, self.case, 0)
        phase = (decision.phase or "Recorded replay") if decision else "START"
        plan = (self.latest_plan if self.latest_plan and self.latest_plan["state_index"] + 1 == step else None)
        transition = decision is not None and (not self.phases or phase != self.phases[-1]["phase"])
        if transition:
            self.phases.append(dict(phase=phase, first=step, last=step, mask=plan["mask"] if plan else []))
            if plan and self.current_map is not None:
                self.maps[f"phase-{step:03d}"] = self.current_map
        if decision is not None:
            self.phases[-1]["last"] = step
            if plan and "selective" in plan:
                self.phases[-1]["selective"] = plan["selective"]
                self.phases[-1]["has_map"] = f"phase-{self.phases[-1]['first']:03d}" in self.maps
            self.steps.append(dict(step=step, phase=phase, action=np.asarray(decision.action).tolist(),
                                   reason=decision.reason, success=success, plan=plan))
        activation = plan and plan.get("selective", {}).get("activation_step") == step - 1
        if step == 0 or transition or activation or success or step % 5 == 0:
            self.progress(step, phase, self.phases, plan)

        if not self.deferred_video:
            self.video_frame(env, observation, step, phase, plan, success, self.directory / "video.mp4")

    def video_frame(self, env, observation, step, phase, plan, success, path):
        import imageio.v2 as imageio
        from PIL import Image, ImageDraw, ImageFont

        if self.writer is None:
            from matplotlib import get_data_path

            fonts = Path(get_data_path()) / "fonts/ttf"
            self.title_font = ImageFont.truetype(str(fonts / "DejaVuSans-Bold.ttf"), 25)
            self.detail_font = ImageFont.truetype(str(fonts / "DejaVuSans.ttf"), 22)
            self.writer = imageio.get_writer(str(path), fps=self.fps,
                                             codec="libx264", pixelformat="yuv420p",
                                             macro_block_size=2, ffmpeg_log_level="error",
                                             output_params=["-movflags", "+faststart"])
        frames = np.concatenate([env.agent_frame(observation), env.wrist_frame(observation)], axis=1)
        image = Image.fromarray(frames).resize((frames.shape[1]*2, frames.shape[0]*2))
        canvas = Image.new("RGB", (image.width, image.height+102), "#102421")
        canvas.paste(image, (0, 102))
        draw = ImageDraw.Draw(canvas)
        draw.text((14, 7), f"{phase}  /  Step {step}  /  {self.method}"
                  + ("  /  SUCCESS" if success else ""), fill="#f4fffb", font=self.title_font)
        active = (" ".join(plan["mask"]) or "none") if plan else "recorded actions" if step else "initial state"
        detail = f"Mask: {active}"
        if plan:
            correction = np.linalg.norm(plan["correction"]) if plan["correction"] else 0
            detail += f"   |   MPPI correction: {correction:.3f}   |   K={plan['samples']} H={plan['horizon']}"
        draw.text((14, 40), detail, fill="#a6f4d3", font=self.detail_font)
        draw.text((14, 72), "Agent camera", fill="#c8dfd9", font=self.detail_font)
        draw.text((image.width//2+14, 72), "Wrist camera", fill="#c8dfd9", font=self.detail_font)
        self.writer.append_data(np.asarray(canvas))

    def close(self):
        if self.writer is not None:
            self.writer.close()
            self.writer = None

    def save(self, terminal_plan=None):
        if self.observation is not None:
            save_json(self.directory / "timeline.json", dict(
                fps=self.fps, phases=self.phases, steps=self.steps, terminal_plan=terminal_plan))


def _final_map(env, case, step):
    from phase_mppi.heightmaps import build_map, scene_from_sim, task_from_sim

    return build_map(scene_from_sim(env, case, step), task_from_sim(env, case.task_id))


@contextmanager
def pause_rgb(env):
    """Suspend camera observables without changing the proprioception interface."""
    from phase_mppi.controllers.simulator import disable_candidate_cameras

    wrapper = env._require_single_env()
    base = env._get_robosuite_environment()
    cameras = wrapper.camera_name
    settings = {name: (base._observables[name].is_enabled(), base._observables[name].is_active()) for name in cameras}
    try:
        disable_candidate_cameras(env)
        yield
    finally:
        for name, (enabled, active) in settings.items():
            base.modify_observable(name, "enabled", enabled)
            base.modify_observable(name, "active", active)
        wrapper.camera_name = cameras


def render_replay(env, capture, variant_config, tolerance):
    """Render saved actions after checking each replayed state against the trial trace."""
    from phase_mppi.environment.cases import reset_case

    pending = capture.directory / "video.pending.mp4"
    try:
        with np.load(capture.directory / "trace.npz", allow_pickle=False) as trace:
            obs, world, _ = reset_case(env, capture.case, variant_config)
            replay = TrialTrace(env, world, obs)
            actions = trace["actions"]
            recorded = {key: trace[key] for key in replay.states[0]}
            if len(actions) != len(capture.steps):
                raise RuntimeError("The trace and phase timeline have different lengths.")
            for step in range(len(actions) + 1):
                phase, plan, success = "START", None, world.official_success
                if step:
                    stamp = capture.steps[step - 1]
                    action = actions[step - 1]
                    obs, _, _, _, info = env.step(action)
                    success = bool(info["is_success"])
                    phase, plan = stamp["phase"], stamp["plan"]
                    replay.add(env, obs, action, success, phase)
                for key, actual in replay.states[-1].items():
                    if not np.allclose(actual, recorded[key][step], rtol=0, atol=tolerance):
                        raise RuntimeError(f"Video replay diverged at step {step} ({key}).")
                capture.video_frame(env, obs, step, phase, plan, success, pending)
        capture.close()
        pending.replace(capture.directory / "video.mp4")
    finally:
        capture.close()
        pending.unlink(missing_ok=True)


def inspect_case(case, directory, *, mode="compare", allow_provisional=False, limit=None, config_path=None,
                 samples=None, horizon=None, rollout_workers=1, camera_free_worker=False, tuning=None,
                 defer_video=False, reuse_snapshot_decoding=False, cache_table_layer=False,
                 evaluation_config_path=None, gate_config_path=None):
    """Run one case. Preserve the shared runner's reset and native-success checks."""
    from phase_mppi.environment.variants import load_variant_config
    from phase_mppi.evaluation.inspection_plots import render_plots

    directory = Path(directory)
    config = load_evaluation_config(evaluation_config_path)
    if limit is not None:
        config = replace(config, episode_cap=min(limit, config.episode_cap))
    manifest = VariantManifest(config.variant_manifest)
    variant_config = load_variant_config()
    if variant_config.config_sha256 != manifest.variant_config_sha256 or not manifest.row(case):
        raise ValueError("case and variant configuration must match the frozen manifest")
    names = METHODS[mode]
    should_stop = (directory / STOP_REQUEST).is_file
    results = {}
    pid = os.getpid()
    status = dict(state="running", case=case.to_dict(), mode=mode, methods=list(names),
                  allow_provisional=allow_provisional, limit=config.episode_cap,
                  results=results, phases=[], step=0, pid=pid, process_start=process_start(pid),
                  stop_supported=True, defer_video=defer_video,
                  mppi_config=str(config_path) if config_path else "configs/mppi/core.json")

    def update(**values):
        status.update(values)
        save_json(directory / "status.json", status)

    def progress(step, phase, phases, plan):
        update(step=step, phase=phase, phases=phases, current_plan=plan)

    update()
    maps = {}
    try:
        if should_stop():
            update(state="stopped", plots={})
            return
        env = open_task_env(case.task_id, config.nominal_run_id)
        try:
            for name in names:
                if should_stop():
                    break
                update(method=name, step=0, phase=None, phases=[], current_plan=None)
                path = directory / name
                path.mkdir()
                defer = defer_video and name != "replay"
                labels = dict(mppi="MPPI", replay="Nominal VLA replay", selective="Selective MPPI")
                capture = Capture(path, labels[name], case, progress,
                                  deferred_video=defer)
                if name != "replay":
                    cls, options = PhaseAdaptiveMPPI, {}
                    if name == "selective":
                        cls, options = SelectivePhaseAdaptiveMPPI, {"gate_config_path": gate_config_path}
                    method = cls(config.nominal_run_id, config_path=config_path,
                                               allow_provisional=allow_provisional, on_plan=capture.plan,
                                               samples=samples, horizon=horizon, rollout_workers=rollout_workers,
                                               camera_free_worker=camera_free_worker or defer, tuning=tuning,
                                               reuse_snapshot_decoding=reuse_snapshot_decoding,
                                               cache_table_layer=cache_table_layer, **options)
                    update(mppi_parameters=dict(samples=method.config.samples, horizon=method.config.horizon,
                                                rollout_workers=rollout_workers, tuning=tuning or {},
                                                reuse_snapshot_decoding=reuse_snapshot_decoding,
                                                cache_table_layer=cache_table_layer,
                                                configuration=plain(method.config)))
                else:
                    method = ReviewReplay(config.nominal_run_id, allow_provisional=allow_provisional)
                try:
                    with ExitStack() as camera_stack:
                        def frame(environment, observation, step, decision, success):
                            if defer and step == 0:
                                camera_stack.enter_context(pause_rgb(environment))
                            capture.frame(environment, observation, step, decision, success)

                        result = run_trial(env, method, case, manifest.row(case), config, variant_config,
                                           trace_path=path / "trace.npz", on_frame=frame, should_stop=should_stop)
                finally:
                    capture.close()
                terminal = (capture.latest_plan if capture.latest_plan and
                            capture.latest_plan["state_index"] == result["steps"] else None)
                capture.save(terminal)
                result["identity"] = method.identity()
                if capture.observation is not None:
                    capture.maps["final"] = _final_map(env, case, result["steps"])
                    if (path / "trace.npz").is_file():
                        maps[name] = capture.maps
                        if defer:
                            update(state="rendering", rendering_video=True)
                            started = perf_counter()
                            try:
                                render_replay(env, capture, variant_config, config.reset_match_tolerance)
                                result["video_replay_verified"] = True
                            except (OSError, RuntimeError, ValueError) as error:
                                result["video_error"] = str(error)
                            result["video_render_s"] = perf_counter() - started
                results[name] = result
                update(step=result["steps"], phase=result["failure_phase"] or status["phase"])
        finally:
            env.close()
        update(state="rendering", rendering_video=False)
        plots = render_plots(directory, maps)
        stopped = len(results) < len(names) or any(r["reason"] == "stopped_by_user" for r in results.values())
        update(state="stopped" if stopped else "done", plots=plots)
    except Exception as error:
        update(state="error", error=f"{type(error).__name__}: {error}")
        raise
