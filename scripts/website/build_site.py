"""Build the static project website and its experiment catalog from the saved archives.

The archives under ``data/`` are only read. Everything this script writes goes to the
output directory (default ``website/_site``), which GitHub Pages can serve as is:

* the hand-written pages and assets from ``website/``
* ``data/results.json``: every headline number, recomputed from the saved ledgers
* ``data/catalog.json``: one record per (experiment group, case) with each method's run
* ``data/traces/<group>/<method>/<case>.json``: browser copies of the saved traces
* ``media/...``: copies of the archived per-case videos

Usage::

    python scripts/website/build_site.py            # build website/_site
    python scripts/website/build_site.py --serve    # build, then serve on http://127.0.0.1:8000

Only numpy is required. No simulator, model or API key is used.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import http.server
import json
import math
import re
import shutil
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
EVAL = REPO / "data" / "evaluation"
NOMINAL = REPO / "data" / "nominal" / "20261019T210917210892Z"
SOURCE = REPO / "website"
DEFAULT_OUT = SOURCE / "_site"
GITHUB_BLOB = "https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/blob/main/"

TASKS = {
    0: "pick up the black bowl between the plate and the ramekin and place it on the plate",
    1: "pick up the black bowl next to the ramekin and place it on the plate",
    2: "pick up the black bowl from table center and place it on the plate",
    3: "pick up the black bowl on the cookie box and place it on the plate",
    4: "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate",
    5: "pick up the black bowl on the ramekin and place it on the plate",
    6: "pick up the black bowl next to the cookie box and place it on the plate",
    7: "pick up the black bowl on the stove and place it on the plate",
    8: "pick up the black bowl next to the plate and place it on the plate",
    9: "pick up the black bowl on the wooden cabinet and place it on the plate",
}

# Method identities shown on the website. Colors follow the presentation video.
METHODS = {
    "replay": ("Nominal replay", "#8A8F94"),
    "fresh_oft": ("Fresh OpenVLA-OFT", "#C08443"),
    "original": ("Phase-adaptive MPPI", "#23675F"),
    "readiness": ("Rule-based selective MPPI", "#5B6B7F"),
    "gemini": ("Gemini Decision 1", "#7A68A6"),
    "historical_original": ("Phase-adaptive MPPI (historical, mixed budget)", "#23675F"),
    "full_space": ("Full-space MPPI", "#9C6B4E"),
    "warm": ("Phase-adaptive MPPI, warm start", "#23675F"),
    "cold": ("Cold-start MPPI", "#4F8F87"),
    "reference_free": ("Reference-free MPPI", "#6E7F5A"),
    "physical": ("Progress alignment, paired rerun", "#23675F"),
    "elapsed": ("Elapsed-step alignment", "#8C7A4B"),
    "no_heightmap": ("No height map or clearance cost", "#3D7EA6"),
    "no_nominal": ("No nominal-deviation cost", "#6A8CAF"),
    "nominal": ("Nominal OpenVLA-OFT recording", "#C08443"),
}
for k in (4, 8, 16, 32):
    METHODS[f"full_k{k}"] = (f"Full-space MPPI, K={k}", "#9C6B4E")
    METHODS[f"adaptive_k{k}"] = (f"Phase-adaptive MPPI, K={k}", "#23675F")

GROUPS = {
    "small": dict(
        label="Main benchmark, 5–10 cm (108)", short="5–10 cm", cases=108,
        description="108 shifted scenes across nine LIBERO-Spatial tasks (±5 or ±10 cm on one world axis).",
        sources=[("libero-spatial-108", {"nominal_replay": "replay", "fresh_vla": "fresh_oft",
                                         "phase_adaptive_mppi": "original"}),
                 ("libero-spatial-108-selective", {"selective_phase_adaptive_mppi": "readiness"}),
                 ("gemini-decision-1/shift-5-10cm", {"gemini_decision_1": "gemini"})]),
    "large": dict(
        label="Main benchmark, 15–20 cm (45)", short="15–20 cm", cases=45,
        description="45 frozen scenes with 15–20 cm shifts, five per supported task.",
        sources=[("libero-spatial-45-large-shifts-nominal-replay", {"nominal_replay": "replay"}),
                 ("libero-spatial-45-large-shifts-fresh-vla", {"fresh_vla": "fresh_oft"}),
                 ("libero-spatial-45-large-shifts", {"phase_adaptive_mppi": "original"}),
                 ("libero-spatial-45-large-shifts-selective", {"selective_phase_adaptive_mppi": "readiness"}),
                 ("gemini-decision-1/shift-15-20cm", {"gemini_decision_1": "gemini"})]),
    "hard": dict(
        label="Ablations (45 hard scenes)", short="45 hard 5–10 cm", cases=45,
        description="All 30 fresh OpenVLA-OFT failures and the 15 longest fresh OpenVLA-OFT successes "
                    "from the 5–10 cm benchmark. Not the same scenes as the 15–20 cm benchmark.",
        sources=[("libero-spatial-108-full-space", {"nominal_replay": "replay", "fresh_vla": "fresh_oft",
                                                    "phase_adaptive_mppi": "historical_original",
                                                    "full_space_mppi": "full_space"}),
                 ("libero-spatial-108-phase-ablation/warm-start", {"phase_adaptive_mppi": "warm"}),
                 ("libero-spatial-108-phase-ablation/cold-start", {"phase_adaptive_cold_start": "cold"}),
                 ("libero-spatial-108-phase-ablation/reference-free",
                  {"phase_adaptive_reference_free": "reference_free"}),
                 ("libero-spatial-108-phase-ablation/elapsed-reference",
                  {"phase_adaptive_mppi": "physical", "phase_adaptive_mppi_elapsed_reference": "elapsed"}),
                 ("libero-spatial-108-phase-ablation/no-heightmap", {"phase_adaptive_no_heightmap": "no_heightmap"}),
                 ("libero-spatial-108-phase-ablation/no-nominal-cost",
                  {"phase_adaptive_no_nominal_cost": "no_nominal"})]),
    "budget": dict(
        label="Sampling budget (45 hard scenes)", short="Sampling budget", cases=45,
        description="The 45 hard 5–10 cm scenes at four sampling budgets with H = 5, for full-space and "
                    "phase-adaptive MPPI (360 scored trials).",
        sources=[(f"libero-spatial-108-sampling-budget/k{k}",
                  {"full_space_mppi": f"full_k{k}", "phase_adaptive_mppi": f"adaptive_k{k}"})
                 for k in (4, 8, 16, 32)]),
    "nominal": dict(
        label="Unshifted demonstrations (30)", short="Nominal", cases=30,
        description="The 30 unshifted OpenVLA-OFT recordings that serve as references.", sources=[]),
}

STEM = re.compile(r"task(\d\d)_init(\d\d\d)_seed(\d+)_(.+)")


def stem_of(case):
    variant = case["variant_id"].replace("/", "_")
    return f"task{case['task_id']:02d}_init{case['init_state_idx']:03d}_seed{case['seed']}_{variant}"


def rel(path):
    return path.relative_to(REPO).as_posix()


def r(value, digits=4):
    if value is None:
        return None
    value = float(value)
    return None if not math.isfinite(value) else round(value, digits)


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def index_files(root, kind, suffix):
    """{(method_folder, stem): path} for <root>/**/<kind>/<method>/<stem><suffix>, skipping audits."""
    found = {}
    for path in sorted(root.rglob(f"*{suffix}")):
        parts = path.relative_to(root).parts
        if "audit" in parts or len(parts) < 3 or parts[-3] != kind:
            continue
        found.setdefault((parts[-2], path.name[: -len(suffix)]), path)
    return found


def variant_info(variant):
    family, _, shift = variant.partition("/")
    match = re.fullmatch(r"([xy])([+-])(\d+\.\d+)", shift)
    if not match:
        return dict(family=family or "nominal", axis=None, direction=None, shift_cm=0)
    axis, sign, size = match.groups()
    return dict(family=family, axis=axis, direction=sign, shift_cm=round(float(size) * 100))


def run_record(row, source, method_id, traces, videos):
    """Compact per-run summary for the catalog."""
    case, stem = row["case"], stem_of(row["case"])
    planning, timings, counters = row.get("planning") or {}, row.get("timings_s") or {}, row.get("counters") or {}
    selective = row.get("selective") or {}
    trace = traces.get((row["method"], stem))
    video = videos.get((row["method"], stem))
    record = dict(
        method=method_id, source=source, internal_method=row["method"],
        status=row.get("status"), success=bool(row.get("official_success")),
        steps=row.get("steps"), end_reason=row.get("end_reason"), reason=row.get("reason"),
        failure_phase=row.get("failure_phase"), episode_cap=row.get("episode_cap"),
        wall_s=r(timings.get("total"), 2), planning_s=r(timings.get("planning"), 2),
        map_s=r(timings.get("map"), 2), inference_s=r(timings.get("inference"), 2),
        candidates=counters.get("candidates"), simulated_steps=counters.get("simulated_steps"),
        fallbacks=counters.get("fallbacks"),
        K=planning.get("samples"), H=planning.get("horizon"), workers=planning.get("rollout_workers"),
        mask_mode=planning.get("mask_mode"),
        reset_hash=row.get("reset_hash"), manifest_reset_hash=row.get("manifest_reset_hash"),
        reset_match=row.get("reset_match"),
        trajectory_sha256=(row.get("method_case") or {}).get("trajectory_sha256"),
        trace_source=rel(trace) if trace else None, video_source=rel(video) if video else None,
    )
    if selective:
        record.update(activated_phases=selective.get("activated_phases"),
                      eligible_phases=selective.get("eligible_phases"),
                      mppi_steps=selective.get("mppi_steps"), reference_steps=selective.get("reference_steps"),
                      mppi_candidates=selective.get("mppi_candidate_rollouts"))
    if row.get("gemini"):
        gem = row["gemini"]
        record.update(gemini_queries=gem.get("queries") if isinstance(gem, dict) else None)
    return {k: v for k, v in record.items() if v is not None}, trace, video


def collect():
    """{group: {stem: {"case": case, "runs": {method_id: (row, record, trace, video)}}}}."""
    groups = {}
    for group, spec in GROUPS.items():
        cases = {}
        for source, mapping in spec["sources"]:
            root = EVAL / source
            traces, videos = index_files(root, "traces", ".npz"), index_files(root, "videos", ".mp4")
            ledgers = sorted(root.rglob("ledger.jsonl"))
            seen = set()
            for ledger in ledgers:
                if "audit" in ledger.relative_to(root).parts:
                    continue
                for row in read_jsonl(ledger):
                    if row.get("method") not in mapping or row.get("status") not in ("success", "failure"):
                        continue
                    stem = stem_of(row["case"])
                    key = (row["method"], stem)
                    if key in seen:
                        continue
                    seen.add(key)
                    method_id = mapping[row["method"]]
                    record, trace, video = run_record(row, source, method_id, traces, videos)
                    entry = cases.setdefault(stem, dict(case=row["case"], runs={}))
                    entry["runs"][method_id] = (row, record, trace, video)
        groups[group] = cases
    borrow_published_traces(groups)
    groups["nominal"] = collect_nominal()
    return groups


def borrow_published_traces(groups):
    """The hard-case archive copies its replay, OFT and historical MPPI rows from the published
    108-case benchmark without the traces. Link the same runs' traces when the rows agree."""
    same_run = {"replay": "replay", "fresh_oft": "fresh_oft", "historical_original": "original"}
    for stem, entry in groups["hard"].items():
        published = groups["small"].get(stem)
        if not published:
            continue
        for method, source in same_run.items():
            if method not in entry["runs"] or source not in published["runs"]:
                continue
            row, record, trace, video = entry["runs"][method]
            prow, precord, ptrace, pvideo = published["runs"][source]
            keys = ("success", "steps", "reset_hash", "trajectory_sha256")
            if trace is None and ptrace is not None and all(record.get(k) == precord.get(k) for k in keys):
                record = dict(record, trace_source=rel(ptrace), trace_note=("trace taken from the published 108-case run of this scene "
                                                                 "(same reset hash, step count and trajectory hash)"))
                entry["runs"][method] = (prow if row is None else row, record, ptrace, video or pvideo)


def lfs_available(path):
    return path.is_file() and not path.read_bytes()[:40].startswith(b"version https://git-lfs")


def collect_nominal():
    cases = {}
    for folder in sorted(NOMINAL.glob("task*_init*_seed*")):
        meta_path = folder / "metadata.json"
        if not meta_path.is_file():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        task, init = int(folder.name[4:6]), int(folder.name[11:14])
        case = dict(suite="libero_spatial", task_id=task, init_state_idx=init, seed=0, variant_id="nominal")
        video = folder / "agent.mp4"
        success = meta.get("success", meta.get("official_success"))
        if success is None:
            success = (meta.get("outcome") or {}).get("success")
        record = dict(method="nominal", source=rel(folder), success=bool(success),
                      status="success" if success else "failure",
                      video_source=rel(video) if lfs_available(video) else None)
        cases[f"task{task:02d}_init{init:03d}_seed0_nominal"] = dict(
            case=case, runs={"nominal": (None, {k: v for k, v in record.items() if v is not None}, None,
                                         video if lfs_available(video) else None)})
    return cases


# ---------------------------------------------------------------- traces

def phase_segments(phases):
    segments, start = [], 0
    for i in range(1, len(phases) + 1):
        if i == len(phases) or phases[i] != phases[start]:
            if phases[start]:
                segments.append([str(phases[start]), start, i])
            start = i
    return segments


def export_trace(path, row):
    with np.load(path, allow_pickle=False) as z:
        actions, phases = z["actions"], z["action_phase"]
        ee, quat, grip = z["ee_xyz"], z["ee_quat_xyzw"], z["gripper_qpos"]
        bowl, plate, time_s = z["bowl_pose_wxyz"], z["plate_pose_wxyz"], z["time_s"]
        success = z["official_success"]

    def arr(a, digits=4):
        return np.round(np.asarray(a, dtype=float), digits).tolist()

    data = dict(
        schema=1, steps=int(len(actions)), states=int(len(ee)),
        note="actions[t] moves the simulator from state t to state t+1; videos show one frame per state.",
        actions=arr(actions, 4), phases=phase_segments([str(p) for p in phases]),
        ee=arr(ee, 4), ee_quat=arr(quat, 4), finger_opening=arr(np.abs(grip[:, 0] - grip[:, 1]), 5),
        bowl=arr(bowl[:, :3], 4), plate=arr(plate[:, :3], 4), time_s=arr(time_s, 3),
        success_state=int(np.argmax(success)) if success.any() else None,
    )
    selective = (row or {}).get("selective") or {}
    if selective.get("phases"):
        data["selector"] = [export_selector_phase(p) for p in selective["phases"]]
    return data


def export_selector_phase(phase):
    keep = ("phase", "occurrence", "start_step", "end_step", "eligible", "activated", "activation_step",
            "activation_reasons", "reference_steps", "mppi_steps", "mppi_candidate_rollouts",
            "gemini_fallback_steps")
    out = {k: phase.get(k) for k in keep if k in phase}
    if phase.get("activation_measurements"):
        out["activation_measurements"] = {k: r(v, 4) if isinstance(v, (int, float)) else v
                                          for k, v in phase["activation_measurements"].items()}
    queries = []
    for q in phase.get("gemini_queries") or []:
        item = dict(score=r(q.get("adaptation_score"), 4), reason=q.get("reason") or q.get("reason_label"),
                    # "step" is the episode control step; input.phase_step is relative to the phase start.
                    step=q.get("step", (phase.get("start_step") or 0) + ((q.get("input") or {}).get("phase_step") or 0)),
                    trigger=q.get("trigger"), latency_s=r(q.get("latency_s"), 3),
                    attempts=q.get("attempts"), fallback=q.get("fallback"),
                    decision=q.get("decision"), threshold=q.get("threshold"))
        queries.append({k: v for k, v in item.items() if v is not None})
    if queries:
        out["gemini_queries"] = queries
    return out


# ---------------------------------------------------------------- statistics

def median(values):
    values = [v for v in values if v is not None]
    return r(statistics.median(values), 2) if values else None


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return round(min(1.0, 2 * tail), 3)


def score(records):
    total = len(records)
    wins = sum(rec["success"] for rec in records)
    return dict(successes=wins, total=total, rate=r(100 * wins / total, 1) if total else None,
                median_wall_s=median([rec.get("wall_s") for rec in records]),
                median_planning_s=median([rec.get("planning_s") for rec in records]),
                median_candidates=median([rec.get("candidates") for rec in records]),
                median_steps=median([rec.get("steps") for rec in records]),
                candidates_total=sum(rec.get("candidates") or 0 for rec in records))


def paired(cases, left, right):
    out = Counter()
    exact = 0
    for entry in cases.values():
        runs = entry["runs"]
        if left not in runs or right not in runs:
            continue
        a, b = runs[left][1], runs[right][1]
        out[("both" if a["success"] and b["success"] else "left_only" if a["success"]
             else "right_only" if b["success"] else "neither")] += 1
        exact += bool(a.get("reset_hash") and a.get("reset_hash") == b.get("reset_hash"))
    n = sum(out.values())
    return dict(left=left, right=right, cases=n, exact_reset=exact, **{k: out[k] for k in
                ("both", "left_only", "right_only", "neither")},
                mcnemar_p=mcnemar_exact(out["left_only"], out["right_only"]))


def breakdown(cases, methods):
    """Success counts by task, family, shift magnitude and axis for each method."""
    keys = {
        "task": lambda c: f"Task {c['task_id']}",
        "family": lambda c: variant_info(c["variant_id"])["family"],
        "magnitude": lambda c: f"{variant_info(c['variant_id'])['shift_cm']} cm",
        "axis": lambda c: f"{variant_info(c['variant_id'])['axis']}{variant_info(c['variant_id'])['direction']}",
        "init": lambda c: f"Init {c['init_state_idx']}",
    }
    out = {}
    for name, key in keys.items():
        table = defaultdict(lambda: defaultdict(lambda: [0, 0]))
        for entry in cases.values():
            label = key(entry["case"])
            for method in methods:
                if method in entry["runs"]:
                    cell = table[label][method]
                    cell[0] += entry["runs"][method][1]["success"]
                    cell[1] += 1

        def order(label):
            number = re.search(r"-?\d+", label)
            return (0, int(number.group())) if number else (1, label)
        out[name] = [dict(group=label, **{m: dict(successes=v[0], total=v[1]) for m, v in table[label].items()})
                     for label in sorted(table, key=order)]
    return out


def results(groups):
    def method_scores(group, methods):
        cases = groups[group]
        return {m: score([e["runs"][m][1] for e in cases.values() if m in e["runs"]]) for m in methods}

    small = method_scores("small", ["replay", "fresh_oft", "original", "readiness", "gemini"])
    large = method_scores("large", ["replay", "fresh_oft", "original", "readiness", "gemini"])
    hard_methods = ["replay", "fresh_oft", "historical_original", "full_space", "warm", "cold", "reference_free",
                    "physical", "elapsed", "no_heightmap", "no_nominal"]
    hard = method_scores("hard", hard_methods)
    budget = method_scores("budget", [f"{kind}_k{k}" for k in (4, 8, 16, 32) for kind in ("full", "adaptive")])

    def cohort(method, label):
        cases = groups["hard"]
        rows = []
        for entry in cases.values():
            fresh = entry["runs"].get("fresh_oft")
            if method in entry["runs"] and fresh and fresh[1]["success"] == (label == "long_oft_successes"):
                rows.append(entry["runs"][method][1])
        return score(rows)

    hard_cohorts = {m: dict(oft_failures=cohort(m, "oft_failures"),
                            long_oft_successes=cohort(m, "long_oft_successes")) for m in hard_methods}
    pairs = dict(
        small_fresh_original=paired(groups["small"], "fresh_oft", "original"),
        small_original_readiness=paired(groups["small"], "original", "readiness"),
        small_readiness_gemini=paired(groups["small"], "readiness", "gemini"),
        large_fresh_original=paired(groups["large"], "fresh_oft", "original"),
        large_original_readiness=paired(groups["large"], "original", "readiness"),
        large_readiness_gemini=paired(groups["large"], "readiness", "gemini"),
        historical_full_space=paired(groups["hard"], "historical_original", "full_space"),
        full_space_warm=paired(groups["hard"], "full_space", "warm"),
        warm_cold=paired(groups["hard"], "warm", "cold"),
        warm_reference_free=paired(groups["hard"], "warm", "reference_free"),
        physical_elapsed=paired(groups["hard"], "physical", "elapsed"),
        warm_no_heightmap=paired(groups["hard"], "warm", "no_heightmap"),
        warm_no_nominal=paired(groups["hard"], "warm", "no_nominal"),
        **{f"budget_k{k}": paired(groups["budget"], f"full_k{k}", f"adaptive_k{k}") for k in (4, 8, 16, 32)},
    )
    combined = {m: dict(successes=small[m]["successes"] + large[m]["successes"],
                        total=small[m]["total"] + large[m]["total"]) for m in ("original", "readiness", "gemini")}
    return dict(
        generated_from="data/evaluation ledgers (recomputed by scripts/website/build_site.py)",
        small=small, large=large, hard=hard, hard_cohorts=hard_cohorts, budget=budget, pairs=pairs,
        selective_combined=combined,
        scenes_main=len(groups["small"]) + len(groups["large"]),
        breakdowns=dict(small=breakdown(groups["small"], ["replay", "fresh_oft", "original", "readiness", "gemini"]),
                        large=breakdown(groups["large"], ["replay", "fresh_oft", "original", "readiness", "gemini"])),
    )


# ---------------------------------------------------------------- build

def version_scripts(out):
    """Keep the HTML and its JavaScript modules from the same deployment."""
    scripts = out / "assets" / "js"
    files = sorted(scripts.glob("*.js"))
    digest = hashlib.sha256()
    for script in files:
        digest.update(script.name.encode("utf-8"))
        digest.update(hashlib.sha256(script.read_bytes()).digest())
    version = digest.hexdigest()[:12]
    versioned = scripts / version
    versioned.mkdir()
    for script in files:
        shutil.copyfile(script, versioned / script.name)

    for page, entry in (("index.html", "site.js"), ("explorer/index.html", "explorer.js")):
        path = out / page
        html = path.read_text(encoding="utf-8")
        path.write_text(html.replace(f'assets/js/{entry}"', f'assets/js/{version}/{entry}"'), encoding="utf-8")


def build(out):
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(SOURCE, out, ignore=shutil.ignore_patterns("_site", "README.md", "*.py"))
    version_scripts(out)
    (out / ".nojekyll").write_text("", encoding="utf-8")
    groups = collect()
    catalog_cases, trace_count, video_count, media_bytes = [], 0, 0, 0
    for group, cases in groups.items():
        for stem, entry in sorted(cases.items()):
            case = entry["case"]
            info = variant_info(case["variant_id"])
            runs = {}
            for method_id, (row, record, trace, video) in sorted(entry["runs"].items()):
                rec = dict(record)
                if trace is not None:
                    target = out / "data" / "traces" / group / method_id / f"{stem}.json"
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(json.dumps(export_trace(trace, row), separators=(",", ":")), encoding="utf-8")
                    rec["trace"] = target.relative_to(out).as_posix()
                    trace_count += 1
                if video is not None:
                    target = out / "media" / group / method_id / f"{stem}.mp4"
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(video, target)
                    rec["video"] = target.relative_to(out).as_posix()
                    video_count += 1
                    media_bytes += target.stat().st_size
                runs[method_id] = rec
            fresh = runs.get("fresh_oft")
            cohort = None
            if group in ("hard", "budget") and fresh:
                cohort = "long_oft_success" if fresh["success"] else "oft_failure"
            catalog_cases.append(dict(
                id=f"{group}/{stem}", group=group, stem=stem, task=case["task_id"], init=case["init_state_idx"],
                seed=case["seed"], variant=case["variant_id"], cohort=cohort, **info, runs=runs))
    if groups["budget"]:
        hard_cohorts = {c["stem"]: c["cohort"] for c in catalog_cases if c["group"] == "hard"}
        for c in catalog_cases:
            if c["group"] == "budget":
                c["cohort"] = hard_cohorts.get(c["stem"])
    catalog = dict(
        schema=1, repository=GITHUB_BLOB, tasks=TASKS,
        methods={k: dict(label=v[0], color=v[1]) for k, v in METHODS.items()},
        groups={k: dict(label=v["label"], short=v["short"], description=v["description"],
                        sources=[s for s, _ in v["sources"]]) for k, v in GROUPS.items()},
        cases=catalog_cases)
    data = out / "data"
    data.mkdir(exist_ok=True)
    (data / "catalog.json").write_text(json.dumps(catalog, separators=(",", ":")), encoding="utf-8")
    (data / "results.json").write_text(json.dumps(results(groups), indent=1), encoding="utf-8")
    (data / "demos.json").write_text(json.dumps(resolve_demos(catalog), indent=1), encoding="utf-8")
    copy_presentation_media(out)
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"cases {len(catalog_cases)} · traces {trace_count} · videos {video_count} "
          f"({media_bytes / 1e6:.1f} MB) · site {size / 1e6:.1f} MB -> {out}")
    return out


def resolve_demos(catalog):
    """Attach catalog runs to the hero and demonstration cases named in site.config.json."""
    config = json.loads((SOURCE / "site.config.json").read_text(encoding="utf-8"))
    cases = {c["id"]: c for c in catalog["cases"]}

    def entry(spec, methods):
        case = cases.get(f"{spec['group']}/{spec['stem']}")
        if case is None:
            raise SystemExit(f"site.config.json names a missing case: {spec['group']}/{spec['stem']}")
        runs = {}
        for method in methods:
            run = case["runs"].get(method)
            if run is None:
                raise SystemExit(f"{case['id']} has no {method} run")
            runs[method] = {k: run.get(k) for k in ("success", "steps", "end_reason", "reason", "failure_phase",
                                                    "video", "wall_s")}
        return dict(spec, id=case["id"], instruction=TASKS[case["task"]], task=case["task"], init=case["init"],
                    variant=case["variant"], family=case["family"], shift_cm=case["shift_cm"], runs=runs)

    hero = config["hero"]
    return dict(hero=entry(hero, [hero["left"], hero["right"]]),
                demos=[entry(d, d["methods"]) for d in config["demos"]],
                methods=catalog["methods"])


def copy_presentation_media(out):
    """Copy only the video (and captions) that site.config.json names, from docs/presentation/media."""
    config = json.loads((SOURCE / "site.config.json").read_text(encoding="utf-8"))
    media = REPO / "docs" / "presentation" / "media"
    for key in ("src", "captions"):
        rel_path = (config.get("presentation") or {}).get(key)
        if not rel_path:
            continue
        source = media / Path(rel_path).name
        if not source.is_file():
            raise SystemExit(f"site.config.json presentation.{key} names a missing file: {source}")
        target = out / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)


class RangeRequestHandler(http.server.SimpleHTTPRequestHandler):
    """Static file handler that also answers single byte-range requests.

    Safari only plays a video when the server honours ``Range`` with 206 Partial Content;
    the stock handler always returns the whole file with 200, so larger videos (the
    presentation) fail locally while GitHub Pages plays them. Other requests are unchanged.
    """

    _remaining = None

    def send_head(self):
        match = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", "").strip())
        path = Path(self.translate_path(self.path))
        if not match or not any(match.groups()) or not path.is_file():
            return super().send_head()
        size = path.stat().st_size
        first, last = match.groups()
        if first:
            start, end = int(first), min(int(last), size - 1) if last else size - 1
        else:  # suffix range: the final N bytes
            start, end = max(size - int(last), 0), size - 1
        if start >= size or start > end:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        handle = path.open("rb")
        handle.seek(start)
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(str(path)))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        self._remaining = end - start + 1
        return handle

    def copyfile(self, source, outputfile):
        if self._remaining is None:
            return super().copyfile(source, outputfile)
        while self._remaining > 0:
            chunk = source.read(min(self._remaining, 1 << 16))
            if not chunk:
                break
            outputfile.write(chunk)
            self._remaining -= len(chunk)


def serve(out, port):
    handler = functools.partial(RangeRequestHandler, directory=str(out))
    with http.server.ThreadingHTTPServer(("127.0.0.1", port), handler) as server:
        print(f"Serving {out} on http://127.0.0.1:{port}/")
        server.serve_forever()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory (default website/_site)")
    parser.add_argument("--serve", action="store_true", help="serve the built site after building")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    out = build(args.out.resolve())
    if args.serve:
        serve(out, args.port)


if __name__ == "__main__":
    main()
