"""Launch a bounded 200-epoch, five-allocation convergence check on four GPUs."""
import json
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    root = Path.cwd()
    plan_path = root / "results/convergence_plan.json"
    if plan_path.exists(): raise RuntimeError("Plan already exists; inspect it before relaunching")
    plan = []
    # Prioritize full and interaction-heavy references before other controls.
    for budget in ["100_100_100_100", "10_100_10_100", "10_10_10_10", "10_10_100_10", "100_10_100_10"]:
        for task in ["can", "square"]:
            name = f"{task}_budget_{budget}_seed0_ep200"
            config = root / f"configs/{task}/{name}.json"
            status = root / f"results/jobs/{name}.json"
            manifest = root / f"data/{task}/manifests/budget_{budget}.json"
            if status.exists() or not config.exists() or not manifest.exists(): raise RuntimeError(name)
            plan.append(dict(name=name, config=str(config), manifest=str(manifest), status=str(status)))
    for job in plan:
        Path(job["status"]).write_text(json.dumps(dict(state="queued", config=job["config"], manifest=job["manifest"]), indent=2))
    plan_path.write_text(json.dumps(plan, indent=2))
    for gpu in range(4):
        with open(f"results/convergence_gpu{gpu}.log", "w") as log:
            p = subprocess.Popen([sys.executable, "-u", "-m", "scripts.sweep_worker", "--gpu", str(gpu), "--plan", str(plan_path)],
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        print(gpu, p.pid, flush=True)
