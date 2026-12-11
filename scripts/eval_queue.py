"""One evaluation GPU services completed training jobs, without blocking training."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=4)
    ap.add_argument("--rollouts", type=int, default=20)
    ap.add_argument("--plan", type=Path)
    ap.add_argument("--after-pid", type=int)
    args = ap.parse_args()
    if args.after_pid:
        import psutil
        try:
            previous = psutil.Process(args.after_pid)
            if "scripts.eval_queue" not in previous.cmdline():
                raise RuntimeError("Refusing to wait on an unrelated process")
            previous.wait()
        except psutil.NoSuchProcess:
            pass
    budgets = ["100_100_100_100", "10_100_10_100", "10_10_100_10", "10_10_10_10"]
    names = [(task, f"{task}_budget_{b}_seed0") for task in ["can", "square"] for b in budgets]
    if args.plan:
        names = [(job["name"].split("_")[0], job["name"]) for job in json.loads(args.plan.read_text())]
    out = Path("results/evaluation"); out.mkdir(parents=True, exist_ok=True)
    pending = list(names)
    while pending:
        progress = False
        for task, name in list(pending):
            result = out / f"{name}.json"
            if result.exists() and json.loads(result.read_text()).get("complete"):
                pending.remove((task, name)); continue
            status = Path(f"results/jobs/{name}.json")
            if not status.exists(): continue
            try: state = json.loads(status.read_text())
            except json.JSONDecodeError: continue
            if state["state"] == "failed" and (status.with_suffix(".queue_failed").exists() or time.time() - status.stat().st_mtime > 60):
                print(f"Training failed: {name}; evaluation skipped", flush=True)
                pending.remove((task, name)); continue
            if state["state"] != "completed": continue
            checkpoints = [Path(state[key]) for key in ["runtime_checkpoint_path", "checkpoint_path"]
                           if state.get(key) and Path(state[key]).is_file()]
            if not checkpoints:
                checkpoints = sorted(Path(f"runs/{task}/{name}").glob("*/models/model_epoch_50.pth"))
            if not checkpoints:
                raise FileNotFoundError(f"No final epoch-50 checkpoint for {name}")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), MUJOCO_GL="egl", OMP_NUM_THREADS="2")
            with (out / f"{name}.log").open("w") as log:
                code = subprocess.call([sys.executable, "-u", "-m", "scripts.evaluate", "--checkpoint", str(checkpoints[0]),
                                        "--out", str(result), "--rollouts", str(args.rollouts)], env=env, stdout=log, stderr=subprocess.STDOUT)
            if code: (out / f"{name}.failed").write_text(str(code))
            pending.remove((task, name)); progress = True
            subprocess.run([sys.executable, "-m", "scripts.summarize"], check=False)
        if pending and not progress: time.sleep(15)
    subprocess.run([sys.executable, "-m", "scripts.summarize"], check=False)
