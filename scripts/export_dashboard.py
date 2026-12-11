"""Export scalar training history for the local monitor; no policy imports."""
import datetime
import json
import math
from pathlib import Path


def read_history(path):
    epochs = {}
    if not path.exists():
        return []
    with path.open() as stream:
        for line in stream:
            try:
                row = json.loads(line)
                point = dict(epoch=int(row['epoch'])+1, step=int(row['global_step'])+1)
            except (ValueError, KeyError, TypeError):
                continue
            for source, target in [('train_loss', 'loss'), ('val_loss', 'val_loss'), ('lr', 'lr')]:
                value = row.get(source)
                if isinstance(value, (int, float)) and math.isfinite(value):
                    point[target] = float(f'{value:.7g}')
            epochs[point['epoch']] = point
    return [epochs[key] for key in sorted(epochs)]


def export(root):
    result = root/'results'
    plan = json.loads((result/'official500_plan.json').read_text())
    validation = {r['name']: r for r in json.loads((result/'official500_validation.json').read_text())}
    jobs = []
    for job in plan:
        state = json.loads(Path(job['status']).read_text())
        history = read_history(Path(job['out'])/'logs.json.txt')
        audit = validation.get(job['name'], {})
        effective = audit.get('supported_demos')
        if audit.get('uncut'):
            effective = dict.fromkeys(['reach', 'grasp', 'transport', 'place'], 200)
        metrics = state.get('metrics', {})
        episodes = [v for k, v in metrics.items() if k.startswith('test/sim_max_reward_')]
        jobs.append(dict(name=job['name'], task=job.get('task', job['name'].split('_')[0]),
                         budget=job['budget'], effective=effective, state=state['state'],
                         evaluation=state['evaluation_state'], gpu=state.get('gpu'),
                         expected_updates=job.get('expected_updates', 56500),
                         updates=history[-1]['step'] if history else state.get('updates', 0),
                         epoch=history[-1]['epoch'] if history else 0,
                         started=state.get('started'), finished=state.get('finished'),
                         success=metrics.get('test/mean_score'), episodes=len(episodes),
                         history=history))
    baseline_path = result/'official_baseline.json'
    baseline = json.loads(baseline_path.read_text()) if baseline_path.exists() else {}
    return dict(generated=datetime.datetime.now(datetime.timezone.utc).isoformat(), jobs=jobs,
                pretrained_square_success=baseline.get('metrics', {}).get('test/mean_score'),
                source='Dirac scalar logs; final paired DDPM100 evaluation, 50 test seeds',
                phase_order=['reach', 'grasp', 'transport', 'place'])


if __name__ == '__main__':
    print(json.dumps(export(Path.cwd().resolve()), separators=(',', ':'), allow_nan=False))
