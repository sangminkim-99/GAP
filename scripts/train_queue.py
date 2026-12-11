"""Sequential training queue for one GPU; evaluations use a different process/GPU."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--task", required=True, choices=["can", "square"])
    ap.add_argument("--budgets", nargs="+", required=True)
    ap.add_argument("--resume-first", action="store_true")
    args = ap.parse_args()
    out = Path("results/jobs"); out.mkdir(parents=True, exist_ok=True)
    for budget in args.budgets:
        name = f"{args.task}_budget_{budget}_seed0"
        status = out / f"{name}.json"
        if not status.exists():
            status.write_text(json.dumps({"state": "queued", "gpu": args.gpu, "task": args.task, "budget": budget}, indent=2))
    for i, budget in enumerate(args.budgets):
        name = f"{args.task}_budget_{budget}_seed0"
        command = [sys.executable, "-u", "-m", "scripts.run_job", "--gpu", str(args.gpu),
                   "--config", str(Path(f"configs/{args.task}/{name}.json").resolve()),
                   "--manifest", str(Path(f"data/{args.task}/manifests/budget_{budget}.json").resolve()),
                   "--status", str((out / f"{name}.json").resolve())]
        if i == 0 and args.resume_first: command += ["--resume"]
        with (out / f"{name}.log").open("a") as log:
            code = subprocess.call(command, stdout=log, stderr=subprocess.STDOUT)
        if code:
            (out / f"{name}.queue_failed").write_text(str(code))
            raise SystemExit(f"Job {name} failed with {code}; queue stopped")
