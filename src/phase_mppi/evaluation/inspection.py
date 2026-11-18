"""Rich recordings for one interactive inspection of a frozen case."""

import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np

from phase_mppi.evaluation.ledger import REPO, VariantManifest, load_evaluation_config
from phase_mppi.evaluation.methods import NominalReplay
from phase_mppi.evaluation.mppi_method import PhaseAdaptiveMPPI
from phase_mppi.evaluation.runner import open_task_env, run_trial
from phase_mppi.phases.contracts import plain

METHODS = {"replay": ("replay",), "mppi": ("mppi",), "compare": ("replay", "mppi")}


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

    def __init__(self, directory, method, case, progress):
        self.directory, self.method, self.case, self.progress = directory, method, case, progress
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
            reference_mode=report["reference_mode"], reference_cursor=output.alignment.cursor,
            recorded_horizon=output.alignment.usable_horizon,
            target_xyz=output.target_pose.xyz if output.target_pose else None,
            guard_metrics=plain(output.decision.guard_metrics))
        self.current_map = height_map

    def frame(self, env, observation, step, decision, success):
        import imageio.v2 as imageio
        from PIL import Image, ImageDraw, ImageFont

        self.observation = observation
        self.fps = env.config.fps
        if step == 0:
            self.maps["start"] = _final_map(env, self.case, 0)
        phase = (decision.phase or "Recorded replay") if decision else "START"
        plan = (self.latest_plan if self.latest_plan and self.latest_plan["state_index"] + 1 == step else None)
        transition = decision is not None and (not self.phases or phase != self.phases[-1]["phase"])
        if transition:
            self.phases.append(dict(phase=phase, first=step, last=step, mask=plan["mask"] if plan else []))
            if plan:
                self.maps[f"phase-{step:03d}"] = self.current_map
        if decision is not None:
            self.phases[-1]["last"] = step
            self.steps.append(dict(step=step, phase=phase, action=np.asarray(decision.action).tolist(),
                                   reason=decision.reason, success=success, plan=plan))
        if step == 0 or transition or success or step % 5 == 0:
            self.progress(step, phase, self.phases, plan)

        if self.writer is None:
            from matplotlib import get_data_path

            fonts = Path(get_data_path()) / "fonts/ttf"
            self.title_font = ImageFont.truetype(str(fonts / "DejaVuSans-Bold.ttf"), 25)
            self.detail_font = ImageFont.truetype(str(fonts / "DejaVuSans.ttf"), 22)
            self.writer = imageio.get_writer(str(self.directory / "video.mp4"), fps=self.fps,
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

    def save(self, terminal_plan=None):
        if self.observation is not None:
            save_json(self.directory / "timeline.json", dict(
                fps=self.fps, phases=self.phases, steps=self.steps, terminal_plan=terminal_plan))


def _final_map(env, case, step):
    from phase_mppi.heightmaps import build_map, scene_from_sim, task_from_sim

    return build_map(scene_from_sim(env, case, step), task_from_sim(env, case.task_id))


def inspect_case(case, directory, *, mode="compare", allow_provisional=False, limit=None, config_path=None,
                 camera_free_worker=False):
    """Run one case. Preserve the shared runner's reset and native-success checks."""
    from phase_mppi.environment.variants import load_variant_config
    from phase_mppi.evaluation.inspection_plots import render_plots

    directory = Path(directory)
    config = load_evaluation_config()
    if limit is not None:
        config = replace(config, episode_cap=min(limit, config.episode_cap))
    manifest = VariantManifest(config.variant_manifest)
    variant_config = load_variant_config()
    if variant_config.config_sha256 != manifest.variant_config_sha256 or not manifest.row(case):
        raise ValueError("case and variant configuration must match the frozen manifest")
    names = METHODS[mode]
    results = {}
    pid = os.getpid()
    status = dict(state="running", case=case.to_dict(), mode=mode, methods=list(names),
                  allow_provisional=allow_provisional, limit=config.episode_cap,
                  results=results, phases=[], step=0, pid=pid, process_start=process_start(pid),
                  mppi_config=str(config_path) if config_path else "configs/mppi/core.json")

    def update(**values):
        status.update(values)
        save_json(directory / "status.json", status)

    def progress(step, phase, phases, plan):
        update(step=step, phase=phase, phases=phases, current_plan=plan)

    update()
    maps = {}
    try:
        env = open_task_env(case.task_id, config.nominal_run_id)
        try:
            for name in names:
                update(method=name, step=0, phase=None, phases=[], current_plan=None)
                path = directory / name
                path.mkdir()
                capture = Capture(path, "MPPI" if name == "mppi" else "Nominal VLA replay", case, progress)
                if name == "mppi":
                    method = PhaseAdaptiveMPPI(config.nominal_run_id, config_path=config_path,
                                               allow_provisional=allow_provisional, on_plan=capture.plan)
                    if camera_free_worker:
                        _disable_candidate_cameras(method)
                else:
                    method = ReviewReplay(config.nominal_run_id, allow_provisional=allow_provisional)
                try:
                    result = run_trial(env, method, case, manifest.row(case), config, variant_config,
                                       trace_path=path / "trace.npz", on_frame=capture.frame)
                finally:
                    capture.close()
                terminal = (capture.latest_plan if capture.latest_plan and
                            capture.latest_plan["state_index"] == result["steps"] else None)
                capture.save(terminal)
                result["identity"] = method.identity()
                if capture.observation is not None:
                    capture.maps["final"] = _final_map(env, case, result["steps"])
                    maps[name] = capture.maps
                results[name] = result
                update(step=result["steps"], phase=result["failure_phase"] or status["phase"])
        finally:
            env.close()
        update(state="rendering")
        plots = render_plots(directory, maps)
        update(state="done", plots=plots)
    except Exception as error:
        update(state="error", error=f"{type(error).__name__}: {error}")
        raise


def _disable_candidate_cameras(method):
    """Avoid RGB rendering inside private candidate rollouts only."""
    start = method.start

    def start_without_candidate_rgb(*args):
        start(*args)
        wrapper = method.worker._require_single_env()
        simulator = method.worker._get_robosuite_environment()
        for camera in wrapper.camera_name:
            simulator.modify_observable(camera, "enabled", False)
            simulator.modify_observable(camera, "active", False)
        wrapper.camera_name = []

    method.start = start_without_candidate_rgb
