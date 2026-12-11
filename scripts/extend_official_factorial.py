"""Append the remaining Square combinations, then a complete Can factorial."""
import fcntl
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys


PHASES = ['reach', 'grasp', 'transport', 'place']


def condition_name(task, budget):
    low = [i for i, n in enumerate(budget) if n == 20]
    if not low:
        return f'{task}_full200'
    if len(low) == 1:
        return f'{task}_{PHASES[low[0]]}20'
    return f'{task}_budget_' + '_'.join(map(str, budget))


def main():
    from omegaconf import OmegaConf
    import h5py
    root = Path.cwd().resolve()
    plan = root/'results/official500_plan.json'
    budgets = sorted(itertools.product([200, 20], repeat=4), key=lambda b: (b.count(20), tuple(-n for n in b)))
    jobs = []
    for task in ['square', 'can']:
        source = root/f'vendor/diffusion_policy/data/robomimic/datasets/{task}/ph/low_dim_abs.hdf5'
        manifests = root/f'data/{task}/official500_manifests'
        subprocess.run([sys.executable, '-m', 'scripts.prepare', '--dataset', str(source), '--out', str(manifests),
                        '--pool', '200', '--seed', '0', '--object-pos-start', '0', '--budgets']
                       + [','.join(map(str, b)) for b in budgets], check=True)
        reference = OmegaConf.load(root/f'results/reference/{task}_ph_cnn/config.yaml')
        with h5py.File(source) as f:
            windows = sum(len(d['actions']) - int(reference.horizon) + int(reference.task.dataset.pad_before)
                          + int(reference.task.dataset.pad_after) + 1 for d in f['data'].values())
        updates = math.ceil(windows / int(reference.dataloader.batch_size)) * 500
        for budget in budgets:
            name = condition_name(task, budget)
            cfg = OmegaConf.create(OmegaConf.to_container(reference))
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
            cfg.logging.project = f'gap_official_{task}'
            cfg.checkpoint.topk.k = 0
            if min(budget) < 200:
                cfg.task.dataset._target_ = 'gap.official_dataset.PhaseReplayDataset'
                cfg.task.dataset.manifest_path = str(manifests/('budget_'+'_'.join(map(str,budget))+'.json'))
            config = root/f'configs/official500/{name}.yaml'
            if config.exists():
                assert OmegaConf.to_container(OmegaConf.load(config)) == OmegaConf.to_container(cfg), name
            else:
                OmegaConf.save(cfg, config)
            job = dict(name=name, task=task, budget=list(budget), expected_updates=updates,
                       config=str(config), out=f'/tmp/gap-{os.getuid()}/official500/{name}',
                       checkpoint=str(root/f'artifacts/official500/{name}/latest.ckpt'),
                       evaluation_out=str(root/f'results/official500/{name}'),
                       status=str(root/f'results/official500_jobs/{name}.json'))
            if task == 'can':
                job['depends_on'] = [condition_name('square', b) for b in budgets]
            jobs.append(job)
    # Status files are only created for new conditions; running jobs are untouched.
    with (root/'results/official500.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        old = {j['name']: j for j in json.loads(plan.read_text())}
        assert set(old).issubset({j['name'] for j in jobs})
        for job in jobs:
            path = Path(job['status'])
            if job['name'] not in old:
                if path.exists():
                    raise RuntimeError(f'Unexpected status file: {path}')
                path.write_text(json.dumps(dict(state='queued', evaluation_state='queued', **job), indent=2)+'\n')
        temporary = plan.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(jobs, indent=2)+'\n')
        temporary.replace(plan)
    print(json.dumps(dict(total=len(jobs), added=len(jobs)-len(old), tasks=['square', 'can'],
                          square_updates=jobs[0]['expected_updates'], can_updates=jobs[-1]['expected_updates'])))


if __name__ == '__main__':
    main()
