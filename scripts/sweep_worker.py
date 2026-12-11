"""Claim a finite experiment plan; immediately fill a GPU when its job finishes."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time


def claim(plan_path, gpu):
    with open(str(plan_path) + ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for job in json.loads(plan_path.read_text()):
            status = Path(job["status"])
            state = json.loads(status.read_text()) if status.exists() else {"state": "queued"}
            if state["state"] != "queued": continue
            state.update(state="dispatching", gpu=gpu)
            status.write_text(json.dumps(state, indent=2))
            return job
    return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True, type=Path)
    ap.add_argument("--gpu", required=True, type=int)
    args = ap.parse_args()
    while True:
        # Do not share a GPU with unrelated users/processes.
        used = int(subprocess.check_output(["nvidia-smi", "-i", str(args.gpu), "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).strip())
        if used > 500:
            print(f"GPU {args.gpu} busy ({used} MiB); waiting", flush=True)
            time.sleep(10); continue
        job = claim(args.plan, args.gpu)
        if job is None: break
        with Path(job["status"]).with_suffix(".log").open("a") as log:
            code = subprocess.call([sys.executable, "-u", "-m", "scripts.run_job", "--gpu", str(args.gpu),
                                    "--config", job["config"], "--manifest", job["manifest"], "--status", job["status"]],
                                   stdout=log, stderr=subprocess.STDOUT)
        print(f"{job['name']} exited {code}; taking next queued job", flush=True)
