"""Persistent worker with an explicit completion record; no GPU process eviction."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--status", required=True)
    ap.add_argument("--gpu", required=True, type=int)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    status = Path(args.status)
    record = vars(args).copy()
    record.update(pid=os.getpid(), started=datetime.datetime.now(datetime.timezone.utc).isoformat(), state="running")
    status.write_text(json.dumps(record, indent=2))
    code = 1
    try:
        with open(f"/tmp/gap-gpu-{args.gpu}.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), MUJOCO_GL="egl", OMP_NUM_THREADS="2")
            code = subprocess.call([sys.executable, "-u", "-m", "scripts.train", "--config", args.config,
                                    "--manifest", args.manifest] + (["--resume"] if args.resume else []), env=env)
        record.update(state="completed" if code == 0 else "failed", exit_code=code)
    except Exception as exc:
        record.update(state="failed", error=str(exc))
        raise
    finally:
        record["finished"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        status.write_text(json.dumps(record, indent=2) + "\n")
    sys.exit(code)
