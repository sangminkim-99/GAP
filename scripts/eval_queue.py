"""Independent evaluation GPUs share per-checkpoint claims; training never waits."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from gap.locking import try_file_lock


def complete(path):
    try:
        return json.loads(path.read_text()).get("complete", False)
    except (FileNotFoundError, json.JSONDecodeError):
        return False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=4)
    ap.add_argument("--rollouts", type=int, default=20)
    ap.add_argument("--plan", type=Path)
    ap.add_argument("--after-pid", type=int)
    ap.add_argument("--exclude", nargs="*", default=[])
    args = ap.parse_args()
    if args.after_pid:
        import psutil
        try:
            previous = psutil.Process(args.after_pid)
            if not any(name in previous.cmdline() for name in ["scripts.eval_queue", "scripts.evaluate"]):
                raise RuntimeError("Refusing to wait on an unrelated process")
            if Path(previous.cwd()).resolve() != Path.cwd().resolve():
                raise RuntimeError("Evaluation belongs to another project")
            previous.wait()
        except psutil.NoSuchProcess:
            pass
    budgets = ["100_100_100_100", "10_100_10_100", "10_10_100_10", "10_10_10_10"]
    names = [f"{task}_budget_{b}_seed0" for task in ["can", "square"] for b in budgets]
    if args.plan:
        names = [job["name"] for job in json.loads(args.plan.read_text())]
    out = Path("results/evaluation"); out.mkdir(parents=True, exist_ok=True)
    pending = [name for name in dict.fromkeys(names) if name not in args.exclude]
    while pending:
        progress = False
        for name in list(pending):
            result = out / f"{name}.json"
            if complete(result):
                pending.remove(name); continue
            status = Path(f"results/jobs/{name}.json")
            try: state = json.loads(status.read_text())
            except (FileNotFoundError, json.JSONDecodeError): continue
            if state["state"] == "failed" and (status.with_suffix(".queue_failed").exists() or time.time() - status.stat().st_mtime > 60):
                print(f"Training failed: {name}; evaluation skipped", flush=True)
                pending.remove(name); continue
            if state["state"] != "completed": continue
            with try_file_lock(out / f"{name}.lock") as acquired:
                if not acquired: continue
                if complete(result):
                    pending.remove(name); continue
                checkpoints = [Path(state[key]) for key in ["runtime_checkpoint_path", "checkpoint_path"]
                               if state.get(key) and Path(state[key]).is_file()]
                if not checkpoints:
                    cfg = json.loads(Path(state["config"]).read_text())
                    checkpoints = sorted((Path(cfg["train"]["output_dir"]) / cfg["experiment"]["name"]).glob(
                        f"*/models/model_epoch_{cfg['train']['num_epochs']}.pth"))
                if not checkpoints:
                    raise FileNotFoundError(f"No final checkpoint for {name}")
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), MUJOCO_GL="egl", OMP_NUM_THREADS="2")
                from gap.rendering import egl_index_for_cuda
                env.pop("MUJOCO_EGL_DEVICE_ID", None)
                env["GAP_EGL_DEVICE_INDEX"] = str(egl_index_for_cuda(args.gpu))
                print(f"GPU {args.gpu}: evaluating {name}; EGL device {env['GAP_EGL_DEVICE_INDEX']}", flush=True)
                with (out / f"{name}.log").open("w") as log:
                    code = subprocess.call([sys.executable, "-u", "-m", "scripts.evaluate", "--checkpoint", str(checkpoints[0]),
                                            "--out", str(result), "--rollouts", str(args.rollouts)], env=env, stdout=log, stderr=subprocess.STDOUT)
                if code: (out / f"{name}.failed").write_text(str(code))
                pending.remove(name); progress = True
            subprocess.run([sys.executable, "-m", "scripts.summarize"], check=False)
        if pending and not progress: time.sleep(10)
    subprocess.run([sys.executable, "-m", "scripts.summarize"], check=False)
