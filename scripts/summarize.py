"""Write an honest snapshot of manifests, training progress and finished evaluation."""
import datetime
import json
import re
from pathlib import Path


def main():
    result_dir = Path("results"); result_dir.mkdir(exist_ok=True)
    lines = ["# Experiment status", "", f"Snapshot: {datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).isoformat()} (Asia/Seoul).", "",
             "Low-dimensional pilot; not a vision-only result or a demonstration of reduced operator time.", "",
             "Official robomimic commit: `d309eaecc18acf4152a830a895a6984b8ac71b05`. Simulator: robosuite 1.5.1, MuJoCo 3.2.3. PyTorch 2.0.0+cu118. Selection seed=0; optimization seed=0. 50 epochs × 100 updates, batch size 64. Official DDPM sampler (100 denoising steps).", "",
             "Training GPUs: 0–3. Evaluation GPU: 4. Four conditions per task: Full-100, interaction-heavy, transport-heavy, Uniform-10. Separate evaluation uses 20 paired reset seeds (100000–100019), horizon 400. This is a small pilot; report uncertainty and multiple seeds before drawing conclusions.", "",
             "## Dataset allocation", "", "| Task | Budget (reach, grasp, transport, place) | Retained frames | Windows | Eligible / rejected |", "|---|---|---:|---:|---:|"]
    allocations = []
    for p in sorted(Path("data").glob("*/manifests/budget_*.json")):
        m = json.loads(p.read_text()); task = p.parts[1]
        frames = sum(m["selected_frames"].values())
        lines.append(f"| {task} | {tuple(m['budget'])} | {frames} | {m['windows']} | {len(m['records'])} / {len(m['rejected'])} |")
        allocations.append({"task": task, "budget": m["budget"], "frames": frames, "windows": m["windows"],
                            "frames_by_phase": m["selected_frames"], "sha256": m["sha256"],
                            "supported_demos": m.get("supported_demos"), "usable_action_frames": m.get("usable_action_frames")})
    lines += ["", "Supported-demo counts and usable action-target frame counts per phase are included in `summary.json`. Nominal phase budgets can overstate effective supervision when a phase is shorter than the sequence horizon.", "", "## Training and evaluation", "", "| Job | State | Last logged epoch | Evaluated episodes | Success |", "|---|---|---:|---:|---:|"]
    runs = []
    for status in sorted(result_dir.glob("jobs/*_seed0.json")):
        s = json.loads(status.read_text()); name = status.stem
        text = status.with_suffix(".log").read_text(errors="replace") if status.with_suffix(".log").exists() else ""
        epochs = re.findall(r"Train Epoch (\d+)", text)
        e = result_dir / "evaluation" / status.name
        evaluation = json.loads(e.read_text()) if e.exists() else None
        n = evaluation["completed_rollouts"] if evaluation else 0
        success = f"{evaluation['success_rate']:.1%}" if evaluation and evaluation.get("complete") else "pending"
        lines.append(f"| {name} | {s['state']} | {epochs[-1] if epochs else 'pending'} | {n} | {success} |")
        runs.append(dict(name=name, status=s, last_epoch=int(epochs[-1]) if epochs else None, evaluation=evaluation))
    lines += ["", "Success is reported only after the planned evaluation is complete. A logged epoch may still be checkpointing. Retained frames and admissible windows are different budgets; these conditions are not frame-matched.", "",
              "## Inspect the cuts", "", "- [Can timeline and phase clips](can/index.html)", "- [Square timeline and phase clips](square/index.html)", "",
              "Videos replay source demonstrations, not learned-policy rollouts. The small source-demo audit videos, plots and HTML are committed and viewable after cloning. Training rollout videos and model checkpoints remain outside Git.", "",
              "Training was initially launched with inline evaluation, then resumed from upstream optimizer / EMA checkpoints with inline evaluation disabled. Resume is not bit-exact because upstream does not save all RNG states. No pre-resume success rate is used.", ""]
    if (result_dir / "performance_fix.json").exists():
        lines += ["## Training I/O correction", "",
                  "Active checkpoints now use private NVMe scratch; resume snapshots are saved at epoch 1, every 10 epochs, and the final epoch. Named checkpoint schedules remain unchanged. Final models/configs are copied to persistent `artifacts/checkpoints/` before job completion. Original disk-backed runs are retained.", "",
                  "See `performance_profile.json` for TensorBoard-derived before/after epoch wall times and `gpu_profile.json` for the sampled GPU utilization. Storage migration resumed saved optimizer/scheduler/EMA state; continuation is not bit-exact because upstream omits full RNG state.", ""]
    (result_dir / "STATUS.md").write_text("\n".join(lines))
    (result_dir / "summary.json").write_text(json.dumps(dict(allocations=allocations, runs=runs), indent=2) + "\n")
    print(result_dir / "STATUS.md")


if __name__ == "__main__": main()
