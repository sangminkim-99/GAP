"""Launch exactly four independently logged jobs; refuse occupied GPUs."""
import json
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    root = Path.cwd()
    jobs = [(task, budget) for task in ["can", "square"] for budget in ["100_100_100_100", "10_100_10_100"]]
    out = root / "results/jobs"; out.mkdir(parents=True, exist_ok=True)
    memory = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
    used = [int(x) for x in memory.splitlines()]
    if len(used) < 4 or any(x > 500 for x in used[:4]):
        raise RuntimeError(f"GPUs 0..3 not free: {used}. No jobs launched.")
    plan = []
    for gpu, (task, budget) in enumerate(jobs):
        name = f"{task}_budget_{budget}_seed0"
        config = root / f"configs/{task}/{name}.json"
        manifest = root / f"data/{task}/manifests/budget_{budget}.json"
        status = out / f"{name}.json"
        if status.exists():
            raise RuntimeError(f"Existing job record: {status}; inspect it before relaunching")
        if not config.exists() or not manifest.exists():
            raise FileNotFoundError(name)
        plan.append((gpu, name, config, manifest, status))
    for gpu, name, config, manifest, status in plan:
        with (out / f"{name}.log").open("w") as log:
            p = subprocess.Popen([sys.executable, "-u", "-m", "scripts.run_job", "--config", str(config),
                                  "--manifest", str(manifest), "--status", str(status), "--gpu", str(gpu)],
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True)
        print(json.dumps({"name": name, "gpu": gpu, "pid": p.pid, "status": str(status)}))
