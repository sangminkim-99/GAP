"""Measure epoch wall time around the storage migration from TensorBoard events."""
import json
from pathlib import Path
import statistics
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

if __name__ == "__main__":
    migration = json.loads(Path("results/performance_fix.json").read_text())
    rows = []
    for job in migration["jobs"]:
        status = json.loads(Path(f"results/jobs/{job['job']}.json").read_text())
        cfg = json.loads(Path(status["config"]).read_text())
        runs = sorted((Path(cfg["train"]["output_dir"]) / cfg["experiment"]["name"]).glob("*/logs/tb"))
        acc = EventAccumulator(str(runs[-1]), size_guidance={"scalars": 0}, purge_orphaned_data=False)
        acc.Reload()
        points = sorted(acc.Scalars("Train/Loss"), key=lambda x: x.wall_time)
        before, after = [], []
        for a, b in zip(points, points[1:]):
            if b.step != a.step + 1: continue
            dt = b.wall_time - a.wall_time
            if b.step <= job["checkpoint_epoch"]:
                before.append(dt)
            # Exclude the first restarted epoch and its setup overhead.
            elif a.step > job["checkpoint_epoch"] + 1:
                after.append(dt)
        row = dict(job=job["job"], last_logged_epoch=points[-1].step,
                   before_median_seconds=statistics.median(before[-10:]) if before else None,
                   after_median_seconds=statistics.median(after[-10:]) if after else None,
                   before_samples=min(len(before), 10), after_samples=min(len(after), 10))
        for label, values in [("before", before[-10:]), ("after", after[-10:])]:
            row[f"{label}_mean_seconds"] = statistics.mean(values) if values else None
            row[f"{label}_maximum_seconds"] = max(values) if values else None
        if row["before_median_seconds"] and row["after_median_seconds"]:
            row["median_speedup"] = row["before_median_seconds"] / row["after_median_seconds"]
        rows.append(row)
    Path("results/performance_profile.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(json.dumps(rows, indent=2))
