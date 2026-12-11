"""Prepare Square full-episode reference and four single-phase reductions."""
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    from omegaconf import OmegaConf
    root = Path.cwd().resolve()
    plan = root / 'results/official500_plan.json'
    if plan.exists():
        raise RuntimeError('Plan exists; inspect existing jobs rather than duplicating')
    source = root/'vendor/diffusion_policy/data/robomimic/datasets/square/ph/low_dim_abs.hdf5'
    manifests = root/'data/square/official500_manifests'
    budgets = [[200]*4] + [[20 if j == i else 200 for j in range(4)] for i in range(4)]
    subprocess.run([sys.executable, '-m', 'scripts.prepare', '--dataset', str(source), '--out', str(manifests),
                    '--pool', '200', '--seed', '0', '--object-pos-start', '0', '--budgets']
                   + [','.join(map(str, b)) for b in budgets], check=True)
    destination = root/'configs/official500'
    destination.mkdir(parents=True, exist_ok=True)
    status_dir = root/'results/official500_jobs'
    status_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for i, budget in enumerate(budgets):
        name = 'square_full200' if i == 0 else 'square_' + ['reach', 'grasp', 'transport', 'place'][i-1] + '20'
        cfg = OmegaConf.load(root/'results/reference/square_ph_cnn/config.yaml')
        cfg.training.num_epochs = 500
        cfg.training.seed = 42
        cfg.training.resume = False
        cfg.training.sample_every = 50
        cfg.training.val_every = 50
        cfg.task.dataset.dataset_path = str(source)
        cfg.task.env_runner.dataset_path = str(source)
        cfg.task.dataset_path = str(source)
        cfg.task.dataset.val_ratio = 0.0
        cfg.val_dataloader.shuffle = False
        cfg.logging.mode = 'offline'
        cfg.logging.project = 'gap_official_square'
        cfg.checkpoint.topk.k = 0
        if i:
            cfg.task.dataset._target_ = 'gap.official_dataset.PhaseReplayDataset'
            cfg.task.dataset.manifest_path = str(manifests/('budget_'+'_'.join(map(str,budget))+'.json'))
        config = destination/f'{name}.yaml'
        OmegaConf.save(cfg, config)
        out = Path(f'/tmp/gap-{os.getuid()}/official500')/name
        job = dict(name=name, budget=budget, config=str(config), out=str(out),
                   checkpoint=str(root/'artifacts/official500'/name/'latest.ckpt'),
                   evaluation_out=str(root/'results/official500'/name), status=str(status_dir/f'{name}.json'))
        Path(job['status']).write_text(json.dumps(dict(state='queued', evaluation_state='queued', **job), indent=2)+'\n')
        jobs.append(job)
    plan.write_text(json.dumps(jobs, indent=2)+'\n')
    print(plan)


if __name__ == '__main__':
    main()
