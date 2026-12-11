"""Write an honest snapshot of manifests, training progress and finished evaluation."""
import datetime
import fcntl
import json
import re
from pathlib import Path


def main():
    result_dir = Path("results"); result_dir.mkdir(exist_ok=True)
    lines = ["# Experiment status", "", f"Snapshot: {datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).isoformat()} (Asia/Seoul).", "",
             "Low-dimensional pilot; not a vision-only result or a demonstration of reduced operator time.", "",
             "Official robomimic commit: `d309eaecc18acf4152a830a895a6984b8ac71b05`. Simulator: robosuite 1.5.1, MuJoCo 3.2.3. PyTorch 2.0.0+cu118. Selection seed=0; optimization seed=0. Pilot: 50 epochs × 100 updates. Convergence follow-up: 200 epochs × 100 updates. Batch size 64. Unified DDIM sampler (10 denoising steps); previous DDPM-100 evaluations are archived separately.", "",
             "Historical sweep (stopped): training GPUs 0–3, evaluation GPUs 4–5. Pilot: Full-100, interaction-heavy, transport-heavy, Uniform-10. Convergence follow-up also adds motion-heavy and reach-heavy. Separate evaluation uses 20 paired reset seeds (100000–100019), horizon 400. This is a small pilot; report uncertainty and multiple seeds before drawing conclusions.", "",
             "## Dataset allocation", "", "| Task | Budget (reach, grasp, transport, place) | Retained frames | Windows | Eligible / rejected |", "|---|---|---:|---:|---:|"]
    allocations = []
    if (result_dir / "legacy_cleanup.json").exists():
        lines[4:4] = ["**Legacy sweep stopped at the user's request. Its checkpoints were deleted; the active baseline uses an official pretrained Square-PH checkpoint. The tables below preserve historical results.**", ""]
    if (result_dir / "official_baseline.json").exists():
        official = json.loads((result_dir / "official_baseline.json").read_text())
        score = official.get("metrics", {}).get("test/mean_score")
        lines[4:4] = [f"Official pretrained Square baseline: **{official['state']}**; DDPM100, 50 test episodes. "
                      + (f"Measured success: {score:.1%}. " if score is not None else "Measured success pending. ")
                      + "[Provenance and status](official_baseline.json). Published checkpoint selection score 1.000 is separate from this evaluation.", ""]
    official_rows = []
    official_runs = []
    validation_path = result_dir / 'official500_validation.json'
    validation = {item['name']: item for item in json.loads(validation_path.read_text())} if validation_path.exists() else {}
    plan_path = result_dir / 'official500_plan.json'
    official_plan = json.loads(plan_path.read_text()) if plan_path.exists() else []
    expected = {j['name']: j.get('expected_updates', 56500) for j in official_plan}
    paths = [result_dir / 'official500_jobs' / (j['name'] + '.json') for j in official_plan] if official_plan else sorted(result_dir.glob('official500_jobs/*.json'))
    for path in paths:
        if path.name.endswith('.windows.json'):
            continue
        state = json.loads(path.read_text())
        updates = state.get('updates', 0)
        log = Path(state['out']) / 'logs.json.txt'
        if log.exists():
            with log.open('rb') as stream:
                stream.seek(max(0, log.stat().st_size - 32768))
                for line in reversed(stream.read().decode(errors='replace').splitlines()):
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    updates = int(record['global_step']) + 1
                    break
        score = state.get('metrics', {}).get('test/mean_score')
        target = expected.get(state['name'], 56500)
        audit = validation.get(state['name'], {})
        counts = audit.get('supported_demos', dict.fromkeys(['reach', 'grasp', 'transport', 'place'], 200) if audit.get('uncut') else {})
        effective = tuple(counts[p] for p in ['reach', 'grasp', 'transport', 'place']) if counts else None
        official_runs.append(dict(state, current_updates=updates, expected_updates=target, effective_phase_demos=effective))
        official_rows.append(f"| {state['name']} | {tuple(state['budget'])} | {effective} | {state['state']} | {updates}/{target} | {state['evaluation_state']} | {score:.1%} |" if score is not None else
                             f"| {state['name']} | {tuple(state['budget'])} | {effective} | {state['state']} | {updates}/{target} | {state['evaluation_state']} | pending |")
    if official_rows:
        lines[4:4] = ['## Active official Square / Can factorial study', '',
                      'Full200 uses the unmodified official dataset loader on all 200 intact episodes. Each task has all 16 combinations of phase budgets 200/20. Reduced conditions filter phase windows. Every condition uses 500 epochs and batch 256; Square has 56,500 updates and Can has 43,000, matched within each task. Can starts after all Square training jobs finish. Models use absolute actions and official normalization formulas; reduced-condition normalization sees admitted frames only. Rollouts run separately on GPU4 only, with DDPM100, 50 paired test seeds and horizon 400.', '',
                      '| Condition | Nominal budget (reach, grasp, transport, place) | Effective demos | Training | Updates | Evaluation | Success |',
                      '|---|---|---|---|---:|---|---:|'] + official_rows + ['']
    for p in sorted(Path("data").glob("*/manifests/budget_*.json")):
        m = json.loads(p.read_text()); task = p.parts[1]
        frames = sum(m["selected_frames"].values())
        lines.append(f"| {task} | {tuple(m['budget'])} | {frames} | {m['windows']} | {len(m['records'])} / {len(m['rejected'])} |")
        allocations.append({"task": task, "budget": m["budget"], "frames": frames, "windows": m["windows"],
                            "frames_by_phase": m["selected_frames"], "sha256": m["sha256"],
                            "supported_demos": m.get("supported_demos"), "usable_action_frames": m.get("usable_action_frames")})
    lines += ["", "Supported-demo counts and usable action-target frame counts per phase are included in `summary.json`. Nominal phase budgets can overstate effective supervision when a phase is shorter than the sequence horizon.", "", "## Training and evaluation", "", "| Job | State | Last logged epoch | Evaluated episodes | Success |", "|---|---|---:|---:|---:|"]
    runs = []
    for status in sorted(result_dir.glob("jobs/*.json")):
        s = json.loads(status.read_text()); name = status.stem
        text = status.with_suffix(".log").read_text(errors="replace") if status.with_suffix(".log").exists() else ""
        epochs = re.findall(r"Train Epoch (\d+)", text)
        e = result_dir / "evaluation" / status.name
        evaluation = json.loads(e.read_text()) if e.exists() else None
        n = evaluation["completed_rollouts"] if evaluation else 0
        successes = sum(int(x["Success_Rate"]) for x in evaluation["episodes"]) if evaluation else 0
        success = f"{evaluation['success_rate']:.1%} ({successes}/{n})" if evaluation and evaluation.get("complete") else f"stopped partial ({successes}/{n})" if n and (result_dir / "legacy_cleanup.json").exists() else f"in progress ({successes}/{n})" if n else "cancelled" if s['state'] == 'cancelled' else "pending"
        cfg = json.loads(Path(s["config"]).read_text()) if s.get("config") else None
        total = cfg["train"]["num_epochs"] if cfg else 50
        lines.append(f"| {name} | {s['state']} | {epochs[-1] if epochs else '0'}/{total} | {n} | {success} |")
        runs.append(dict(name=name, status=s, last_epoch=int(epochs[-1]) if epochs else None, evaluation=evaluation))
    completed = [r for r in runs if r["evaluation"] and r["evaluation"].get("complete")]
    lines += ["", "## Interpretation", "",
              "The 5,000-update pilot is a feasibility check. Establish an adequately learned full-data reference before interpreting small differences between allocations. The 20,000-update follow-up repeats the allocations from scratch with a matched schedule; it is not an extension of an already-decayed 50-epoch learning-rate schedule.", "",
              "With only 20 evaluation rollouts and one training/subset seed, neither similar point estimates nor uniformly poor success establishes equivalence or validates the data-efficiency hypothesis. Square transport-heavy additionally has only 17 source demos with effective transport targets after window filtering.", ""]
    if not completed:
        lines += ["No condition has completed all planned evaluation rollouts yet. Partial counts are progress only; no ranking is justified.", ""]
    lines += ["", "Success is reported only after the planned evaluation is complete. A logged epoch may still be checkpointing. Retained frames and admissible windows are different budgets; these conditions are not frame-matched.", "",
              "## Inspect the cuts", "", "- [Can timeline and phase clips](can/index.html)", "- [Square timeline and phase clips](square/index.html)", "",
              "Videos replay source demonstrations, not learned-policy rollouts. The small source-demo audit videos, plots and HTML are committed and viewable after cloning. Training rollout videos and model checkpoints remain outside Git.", "",
              "Training was initially launched with inline evaluation, then resumed from upstream optimizer / EMA checkpoints with inline evaluation disabled. Resume is not bit-exact because upstream does not save all RNG states. No pre-resume success rate is used.", ""]
    if (result_dir / "performance_fix.json").exists():
        lines += ["## Training I/O correction", "",
                  "Active checkpoints now use private NVMe scratch; resume snapshots are saved at epoch 1, every 10 epochs, and the final epoch. Named checkpoint schedules remain unchanged. Final models/configs are copied to persistent `artifacts/checkpoints/` before job completion. Original disk-backed runs are retained.", "",
                  "See `performance_profile.json` for TensorBoard-derived before/after epoch wall times and `gpu_profile.json` for the sampled GPU utilization. Storage migration resumed saved optimizer/scheduler/EMA state; continuation is not bit-exact because upstream omits full RNG state.", ""]
    (result_dir / "STATUS.md").write_text("\n".join(lines))
    (result_dir / "summary.json").write_text(json.dumps(dict(allocations=allocations, runs=runs, official_runs=official_runs), indent=2) + "\n")
    print(result_dir / "STATUS.md")


if __name__ == "__main__":
    Path("results").mkdir(exist_ok=True)
    with open("results/summary.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        main()
