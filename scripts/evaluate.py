"""Evaluate a fixed checkpoint on explicitly paired simulator reset seeds."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import robomimic.utils.file_utils as fu
import robomimic.utils.torch_utils as tu
from robomimic.scripts.run_trained_agent import rollout

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rollouts", type=int, default=20)
    ap.add_argument("--seed", type=int, default=100000)
    args = ap.parse_args()
    torch.set_num_threads(2)
    policy, ckpt = fu.policy_from_checkpoint(ckpt_path=args.checkpoint, device=tu.get_torch_device(True))
    env, _ = fu.env_from_checkpoint(ckpt_dict=ckpt, render=False, render_offscreen=False)
    records = []
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    for i in range(args.rollouts):
        seed = args.seed + i
        np.random.seed(seed); torch.manual_seed(seed)
        # robosuite 1.5 stores a Generator separately from numpy's global RNG.
        if hasattr(env, "env") and hasattr(env.env, "rng"):
            env.env.rng = np.random.default_rng(seed)
        stats, traj = rollout(policy, env, horizon=400, camera_names=["agentview"])
        initial = traj["initial_state_dict"]["states"]
        records.append(dict(seed=seed, initial_state_sha256=hashlib.sha256(np.asarray(initial).tobytes()).hexdigest(), **stats))
        result = {"checkpoint": str(Path(args.checkpoint).resolve()), "completed_rollouts": len(records),
                  "planned_rollouts": args.rollouts, "episodes": records,
                  "success_rate": float(np.mean([r["Success_Rate"] for r in records])),
                  "complete": len(records) == args.rollouts}
        out.write_text(json.dumps(result, indent=2) + "\n")
        print(f"{len(records)}/{args.rollouts}: success={result['success_rate']:.3f}", flush=True)
