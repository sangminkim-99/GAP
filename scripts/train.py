import argparse
from gap.training import train

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--checkpoint-every", type=int, default=10)
    args = ap.parse_args()
    train(args.config, args.manifest, resume=args.resume, checkpoint_every=args.checkpoint_every)
