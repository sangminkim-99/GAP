"""Evaluate a fixed checkpoint on explicitly paired simulator reset seeds."""
import argparse
import hashlib
import json
import os
import time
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
    ap.add_argument("--video-episodes", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(2)
    policy, ckpt = fu.policy_from_checkpoint(ckpt_path=args.checkpoint, device=tu.get_torch_device(True))
    from gap.sampling import configure_ddim
    sampler = configure_ddim(policy.policy, steps=10)
    if args.video_episodes > 0 and os.environ.get("GAP_EGL_DEVICE_INDEX"):
        # robosuite checks CUDA/EGL numeric equality at import, although their
        # device orders differ on this host. Pin the verified EGL index afterward.
        import robosuite.utils.binding_utils
        os.environ["MUJOCO_EGL_DEVICE_ID"] = os.environ["GAP_EGL_DEVICE_INDEX"]
    env, _ = fu.env_from_checkpoint(ckpt_dict=ckpt, render=False, render_offscreen=args.video_episodes > 0)
    records = []
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    for i in range(args.rollouts):
        seed = args.seed + i
        np.random.seed(seed); torch.manual_seed(seed)
        # robosuite 1.5 stores a Generator separately from numpy's global RNG.
        if hasattr(env, "env") and hasattr(env.env, "rng"):
            env.env.rng = np.random.default_rng(seed)
        start = time.perf_counter()
        writer = None
        video = None
        try:
            if i < args.video_episodes:
                import imageio.v2 as imageio
                video = out.parent / "videos" / f"{out.stem}_seed{seed}.mp4"
                video.parent.mkdir(parents=True, exist_ok=True)
                writer = imageio.get_writer(str(video), fps=10)
            stats, traj = rollout(policy, env, horizon=400, camera_names=["agentview", "robot0_eye_in_hand"],
                                  return_obs=True, video_writer=writer, video_skip=2)
        finally:
            if writer is not None: writer.close()
        stats["elapsed_seconds"] = time.perf_counter() - start
        if video is not None: stats["video_path"] = str(video.resolve())
        # Diagnostic only: v1.5 Can/Square world XYZ uses object[7:10].
        objects = traj["obs"].get("object")
        if objects is not None and objects.shape[1] == 14:
            xyz = objects[:, 7:10]
            baseline = float(np.min(xyz[:min(10, len(xyz)), 2]))
            stats["max_object_lift_m"] = float(np.max(xyz[:, 2]) - baseline)
            stats["ever_lifted_3cm"] = bool(stats["max_object_lift_m"] >= 0.03)
            stats["final_object_xyz"] = xyz[-1].tolist()
        initial = traj["initial_state_dict"]["states"]
        records.append(dict(seed=seed, initial_state_sha256=hashlib.sha256(np.asarray(initial).tobytes()).hexdigest(), **stats))
        result = {"sampler": sampler, "checkpoint": str(Path(args.checkpoint).resolve()), "completed_rollouts": len(records),
                  "planned_rollouts": args.rollouts, "episodes": records,
                  "success_rate": float(np.mean([r["Success_Rate"] for r in records])),
                  "complete": len(records) == args.rollouts}
        temporary = out.with_suffix(f".json.{os.getpid()}.tmp")
        temporary.write_text(json.dumps(result, indent=2) + "\n")
        temporary.replace(out)
        print(f"{len(records)}/{args.rollouts}: success={result['success_rate']:.3f}", flush=True)
