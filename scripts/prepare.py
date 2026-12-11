"""Annotate source demonstrations and write nested phase-budget manifests."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from gap.phases import PHASES, annotate, allowed_frames, valid_window_starts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pool", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budgets", nargs="+", default=["100,100,100,100", "10,100,10,100", "100,10,100,10", "10,10,10,10", "10,10,100,10", "100,10,10,10"])
    ap.add_argument("--object-pos-start", type=int, default=7, help="v1.5 Can/Square world XYZ offset; verify for other versions")
    ap.add_argument("--target-radius", type=float, default=0.06)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    records, rejected = {}, {}
    with h5py.File(args.dataset, "r") as f:
        for key in sorted(f["data"], key=lambda x: int(x.split("_")[-1])):
            d = f["data"][key]
            try:
                if not np.any(d["rewards"][:] > 0):
                    raise ValueError("No recorded success reward")
                seg = annotate(d["obs/robot0_eef_pos"][:], d["obs/object"][:, args.object_pos_start:args.object_pos_start + 3],
                               d["actions"][:], target_radius=args.target_radius)
                records[key] = {"length": len(d["actions"]), "segments": seg}
            except ValueError as e:
                rejected[key] = str(e)
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(list(records)).tolist()
    if len(order) < args.pool:
        raise ValueError(f"Only {len(order)} valid demonstrations for pool={args.pool}; rejections={rejected}")
    pool, heldout = order[:args.pool], order[args.pool:]
    # Stream hash: image datasets can be much larger than RAM.
    digest = hashlib.sha256()
    with open(args.dataset, "rb") as src:
        for block in iter(lambda: src.read(8 * 1024 * 1024), b""):
            digest.update(block)
    common = {"dataset": str(Path(args.dataset).resolve()), "sha256": digest.hexdigest(),
              "selection_seed": args.seed, "phase_order": PHASES, "pool": pool,
              "heldout": heldout, "records": records, "rejected": rejected,
              "annotation": {"lift_height": 0.03, "near_distance": 0.12,
                             "target_radius": args.target_radius, "sustained": 3, "object_pos_start": args.object_pos_start, "grasp_lead": 6, "lift_settle": 6, "place_lead": 8},
              "frame_stack": 2, "seq_length": 16}
    for spec in args.budgets:
        budget = [int(x) for x in spec.split(",")]
        if len(budget) != 4 or min(budget) < 0 or max(budget) > args.pool:
            raise ValueError(f"Invalid budget {budget}")
        chosen = {p: pool[:n] for p, n in zip(PHASES, budget)}
        starts, frame_counts = {}, dict.fromkeys(PHASES, 0)
        usable_frames = dict.fromkeys(PHASES, 0)
        supported_demos = dict.fromkeys(PHASES, 0)
        for demo in pool:
            r = records[demo]
            phases = [p for p in PHASES if demo in chosen[p]]
            for p in phases:
                a, b = r["segments"][p]
                frame_counts[p] += b - a
            starts[demo] = valid_window_starts(
                allowed_frames(r["length"], r["segments"], phases)).tolist()
            targets = np.zeros(r["length"], dtype=bool)
            for t in starts[demo]:
                targets[t - 1:t - 1 + 16] = True
            for p in PHASES:
                a, b = r["segments"][p]
                count = int(targets[a:b].sum())
                usable_frames[p] += count
                supported_demos[p] += int(count > 0)
        manifest = dict(common, budget=budget, selected=chosen, starts=starts,
                        usable_action_frames=usable_frames, supported_demos=supported_demos,
                        selected_frames=frame_counts, windows=sum(map(len, starts.values())))
        if manifest["windows"] == 0:
            raise ValueError("No admissible training windows")
        path = out / ("budget_" + "_".join(map(str, budget)) + ".json")
        path.write_text(json.dumps(manifest, indent=2) + "\n")
        print(path, "windows=", manifest["windows"], "frames=", frame_counts)
    (out / "annotation_audit.json").write_text(json.dumps(common, indent=2) + "\n")


if __name__ == "__main__":
    main()
