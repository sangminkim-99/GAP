"""Append the reach-only allocation to the current finite training/evaluation plans."""
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys
import psutil

if __name__ == "__main__":
    root = Path.cwd()
    reach_plan = root / "results/reach_plan.json"
    if reach_plan.exists():
        raise RuntimeError("Reach plan already exists; inspect its status rather than duplicating jobs")
    jobs = []
    for task in ["can", "square"]:
        name = f"{task}_budget_100_10_10_10_seed0_ep200"
        config = root / f"configs/{task}/{name}.json"
        manifest = root / f"data/{task}/manifests/budget_100_10_10_10.json"
        uniform = json.loads((root / f"data/{task}/manifests/budget_10_10_10_10.json").read_text())
        new = json.loads(manifest.read_text())
        assert new["pool"] == uniform["pool"] and new["sha256"] == uniform["sha256"]
        assert new["records"] == uniform["records"]
        for phase in ["grasp", "transport", "place"]:
            assert new["selected"][phase] == uniform["selected"][phase]
        assert new["selected"]["reach"][:10] == uniform["selected"]["reach"]
        base_cfg = json.loads((root / f"configs/{task}/{task}_budget_10_10_10_10_seed0_ep200.json").read_text())
        new_cfg = json.loads(config.read_text())
        base_cfg["experiment"]["name"] = new_cfg["experiment"]["name"]
        assert base_cfg == new_cfg, "Only the experiment name / admitted data should differ"
        status = root / f"results/jobs/{name}.json"
        if status.exists(): raise RuntimeError(f"Existing job: {name}")
        jobs.append(dict(name=name, config=str(config), manifest=str(manifest), status=str(status)))
        print(task, "windows", new["windows"], "supported_demos", new["supported_demos"], flush=True)
    plan = root / "results/convergence_plan.json"
    with open(str(plan) + ".lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        existing = json.loads(plan.read_text())
        assert not ({j["name"] for j in existing} & {j["name"] for j in jobs})
        for job in jobs:
            Path(job["status"]).write_text(json.dumps(dict(state="queued", config=job["config"], manifest=job["manifest"]), indent=2))
        plan.write_text(json.dumps(existing + jobs, indent=2))
        reach_plan.write_text(json.dumps(jobs, indent=2))
    evaluation_plan = root / "results/evaluation_plan.json"
    with open(str(evaluation_plan) + ".lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        entries = json.loads(evaluation_plan.read_text())
        names = {entry["name"] for entry in entries}
        evaluation_plan.write_text(json.dumps(entries + [j for j in jobs if j["name"] not in names], indent=2))
    for task in ["can", "square"]:
        destination = root / f"results/manifests/{task}"
        destination.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / f"data/{task}/manifests/budget_100_10_10_10.json", destination)
    # Existing workers still running on 1/3 can also claim the appended jobs.
    for gpu in [0, 2]:
        with open(f"results/reach_gpu{gpu}.log", "w") as log:
            p = subprocess.Popen([sys.executable, "-u", "-m", "scripts.sweep_worker", "--gpu", str(gpu), "--plan", str(plan)],
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        print("training worker", gpu, p.pid, flush=True)
    for gpu in [4, 5]:
        active = []
        for p in psutil.process_iter(["cmdline", "username"]):
            cmd = p.info["cmdline"] or []
            if p.info["username"] != psutil.Process().username() or "scripts.eval_queue" not in cmd: continue
            if "--gpu" in cmd and cmd[cmd.index("--gpu") + 1] == str(gpu): active.append(p)
        if len(active) > 1: raise RuntimeError("Multiple evaluation workers already occupy this GPU")
        command = [sys.executable, "-u", "-m", "scripts.eval_queue", "--gpu", str(gpu), "--rollouts", "20", "--plan", str(reach_plan)]
        if active: command += ["--after-pid", str(active[0].pid)]
        with open(f"results/reach_eval_gpu{gpu}.log", "w") as log:
            p = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        print("evaluation follow-up", gpu, p.pid, flush=True)
