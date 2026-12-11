"""Generate matched official DP configs without changing its architecture."""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--rgb", action="store_true")
    ap.add_argument("--rollouts", type=int, default=50)
    ap.add_argument("--tag", default="")
    ap.add_argument("--budgets", nargs="+", help="Only these budget tuples, joined with underscores")
    args = ap.parse_args()
    import robomimic
    template = Path(robomimic.__file__).parent / "exps/templates/diffusion_policy.json"
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for manifest in sorted(Path(args.manifests).glob("budget_*.json")):
        if args.budgets and manifest.stem.removeprefix("budget_") not in args.budgets:
            continue
        m = json.loads(manifest.read_text())
        for seed in args.seeds:
            cfg = json.loads(template.read_text())
            name = f"{out.name}_{manifest.stem}_seed{seed}" + (f"_{args.tag}" if args.tag else "")
            cfg["train"].update(data=[{"path": m["dataset"]}], output_dir=str(out.parent.parent / "runs" / out.name),
                                seed=seed, num_epochs=args.epochs, batch_size=64,
                                hdf5_cache_mode="low_dim", pad_seq_length=False,
                                pad_frame_stack=False, num_data_workers=0)
            cfg["experiment"].update(name=name, epoch_every_n_steps=args.steps,
                                     render_video=False)
            cfg["experiment"]["save"].update(every_n_epochs=50)
            cfg["experiment"]["rollout"].update(n=args.rollouts, rate=50,
                                                horizon=400, enabled=False)
            if args.rgb:
                cfg["observation"]["modalities"]["obs"].update(
                    low_dim=["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"],
                    rgb=["agentview_image", "robot0_eye_in_hand_image"])
                cfg["observation"]["encoder"]["rgb"]["core_kwargs"] = {
                    "feature_dimension": 64, "backbone_class": "ResNet18Conv",
                    "backbone_kwargs": {"pretrained": False, "input_coord_conv": False},
                    "pool_class": "SpatialSoftmax", "pool_kwargs": {
                        "num_kp": 32, "learnable_temperature": False,
                        "temperature": 1.0, "noise_std": 0.0}}
            (out / f"{name}.json").write_text(json.dumps(cfg, indent=2) + "\n")
            print(out / f"{name}.json")


if __name__ == "__main__":
    main()
