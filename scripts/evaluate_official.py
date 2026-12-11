"""Run the untouched upstream eval.py and preserve checkpoint provenance."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=4)
    args = ap.parse_args()
    if args.gpu != 4:
        raise ValueError('Rollout evaluation is restricted to GPU4 by user request')
    root = Path(__file__).resolve().parents[1]
    upstream = root / "vendor/diffusion_policy"
    checkpoint = root / "artifacts/official/square_ph_cnn/best.ckpt"
    output = root / "results/official/square_ph_cnn_train0"
    if output.exists():
        raise RuntimeError("Evaluation output already exists; preserve it before rerunning")
    digest = hashlib.sha256()
    with checkpoint.open("rb") as src:
        for block in iter(lambda: src.read(8 * 1024 * 1024), b""):
            digest.update(block)
    state_path = root / "results/official_baseline.json"
    state = dict(state="running", pid=os.getpid(), gpu=args.gpu,
                 started=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 upstream_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=upstream, text=True).strip(),
                 checkpoint=str(checkpoint), checkpoint_sha256=digest.hexdigest(),
                 checkpoint_url="https://diffusion-policy.cs.columbia.edu/data/experiments/low_dim/square_ph/diffusion_policy_cnn/train_0/checkpoints/epoch%3D1750-test_mean_score%3D1.000.ckpt",
                 published_selection_score=1.0, test_episodes=50,
                 sampler="checkpoint default DDPM100", output=str(output))
    state_path.write_text(json.dumps(state, indent=2) + "\n")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), MUJOCO_GL="osmesa", OMP_NUM_THREADS="2", WANDB_MODE="offline")
    env["PATH"] = str(root / ".venv-official/bin") + os.pathsep + env.get("PATH", "")
    code = subprocess.call([sys.executable, "eval.py", "--checkpoint", str(checkpoint),
                            "--output_dir", str(output), "--device", "cuda:0"], cwd=upstream, env=env)
    state.update(state="completed" if code == 0 else "failed", exit_code=code,
                 finished=datetime.datetime.now(datetime.timezone.utc).isoformat())
    if code == 0:
        state["metrics"] = json.loads((output / "eval_log.json").read_text())
    state_path.write_text(json.dumps(state, indent=2) + "\n")
    subprocess.run([str(root / ".venv/bin/python"), "-m", "scripts.summarize"], cwd=root, check=False)
    sys.exit(code)


if __name__ == "__main__":
    main()
