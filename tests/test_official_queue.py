import itertools
import json

from scripts.extend_official_factorial import condition_name
from scripts.official_sweep import claim


def test_factorial_names_cover_all_combinations_and_reuse_initial_names():
    budgets = list(itertools.product([200, 20], repeat=4))
    for task in ['square', 'can']:
        assert len({condition_name(task, b) for b in budgets}) == 16
    assert condition_name('square', [200]*4) == 'square_full200'
    assert condition_name('square', [200, 20, 200, 200]) == 'square_grasp20'


def test_next_task_waits_for_all_previous_task_training(tmp_path):
    (tmp_path/'results').mkdir()
    jobs = []
    for name, state, dependencies in [('square_a', 'completed', []), ('square_b', 'running', []),
                                       ('can_a', 'queued', ['square_a', 'square_b'])]:
        path = tmp_path/f'{name}.json'
        path.write_text(json.dumps(dict(state=state, evaluation_state='queued')))
        jobs.append(dict(name=name, status=str(path), depends_on=dependencies))
    assert claim(tmp_path, jobs, 'train', 0) == 'wait'
    path = tmp_path/'square_b.json'
    path.write_text(json.dumps(dict(state='completed', evaluation_state='queued')))
    assert claim(tmp_path, jobs, 'train', 0)['name'] == 'can_a'
    assert claim(tmp_path, jobs, 'train', 1) is None
    assert json.loads((tmp_path/'can_a.json').read_text())['state'] == 'running'
