"""Finite workers for the official Square 500-epoch allocation study."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def claim(root, jobs, mode, gpu):
    with (root / 'results/official500.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        active = False
        for job in jobs:
            path = Path(job['status'])
            state = json.loads(path.read_text())
            if mode == 'train':
                if state['state'] == 'queued':
                    lookup = {item['name']: item for item in jobs}
                    dependencies = [json.loads(Path(lookup[name]['status']).read_text())['state']
                                    for name in job.get('depends_on', [])]
                    if any(s not in ['completed', 'failed', 'cancelled'] for s in dependencies):
                        active = True
                        continue
                    state.update(state='running', gpu=gpu, started=now())
                    path.write_text(json.dumps(state, indent=2))
                    return job
            else:
                if state['state'] in ['queued', 'running']:
                    active = True
                if state['state'] == 'completed' and state['evaluation_state'] == 'queued':
                    state.update(evaluation_state='running', evaluation_gpu=gpu)
                    path.write_text(json.dumps(state, indent=2))
                    return job
                if state['evaluation_state'] == 'running':
                    active = True
        return 'wait' if active else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['train', 'evaluate'])
    ap.add_argument('--gpu', type=int, required=True)
    ap.add_argument('--plan', default='results/official500_plan.json')
    ap.add_argument('--after-pid', type=int, help='Start after an existing worker exits; do not interrupt training')
    args = ap.parse_args()
    if args.mode == 'evaluate' and args.gpu != 4:
        raise ValueError('Rollout evaluation is restricted to GPU4 by user request')
    if args.mode == 'train' and args.gpu not in range(4):
        raise ValueError('Training is restricted to GPUs 0–3')
    root = Path.cwd().resolve()
    if args.after_pid:
        import psutil
        try:
            previous = psutil.Process(args.after_pid)
            cmd = previous.cmdline()
            if ('scripts.official_sweep' not in cmd or args.mode not in cmd
                    or cmd[cmd.index('--gpu')+1] != str(args.gpu)
                    or Path(previous.cwd()).resolve() != root):
                raise RuntimeError('Predecessor is not the matching GAP worker')
            previous.wait()
        except psutil.NoSuchProcess:
            pass
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), OMP_NUM_THREADS='2',
               MUJOCO_GL='osmesa', WANDB_MODE='offline', PYTHONPATH=str(root) + os.pathsep + str(root/'vendor/diffusion_policy'))
    env['PATH'] = str(root / '.venv-official/bin') + os.pathsep + env.get('PATH', '')
    with open(f'/tmp/gap-gpu-{args.gpu}.lock', 'a') as gpu_lock:
        fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            jobs = json.loads((root / args.plan).read_text())
            memory = int(subprocess.check_output(['nvidia-smi', '-i', str(args.gpu),
                         '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True).strip())
            if memory > 500:
                print(f'GPU {args.gpu} busy ({memory} MiB); waiting', flush=True)
                time.sleep(10)
                continue
            job = claim(root, jobs, args.mode, args.gpu)
            if job == 'wait':
                time.sleep(10)
                continue
            if job is None:
                break
            path = Path(job['status'])
            code = 1
            error = None
            try:
                with path.with_suffix(f'.{args.mode}.log').open('w') as log:
                    if args.mode == 'train':
                        cmd = [sys.executable, '-u', '-m', 'scripts.train_official', '--config', job['config'], '--out', job['out']]
                        cwd = root
                    else:
                        cmd = [sys.executable, '-u', 'eval.py', '--checkpoint', job['checkpoint'], '--output_dir', job['evaluation_out'], '--device', 'cuda:0']
                        cwd = root / 'vendor/diffusion_policy'
                    code = subprocess.call(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
                if args.mode == 'train' and code == 0:
                    archive = Path(job['checkpoint'])
                    archive.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(Path(job['out'])/'checkpoints/latest.ckpt', archive)
                    shutil.copy2(job['config'], archive.parent/'config.yaml')
                    shutil.copy2(Path(job['out'])/'window_audit.json', path.with_suffix('.windows.json'))
            except Exception as exc:
                error = repr(exc)
                code = 1
            with (root/'results/official500.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                state = json.loads(path.read_text())
                if args.mode == 'train':
                    state.update(state='completed' if code == 0 else 'failed', finished=now(), exit_code=code)
                    if code:
                        state['evaluation_state'] = 'skipped'
                    if code == 0:
                        state.update(json.loads((Path(job['out'])/'completed.json').read_text()))
                else:
                    state.update(evaluation_state='completed' if code == 0 else 'failed', evaluation_finished=now())
                    if code == 0:
                        state['metrics'] = json.loads((Path(job['evaluation_out'])/'eval_log.json').read_text())
                if error:
                    state['error'] = error
                path.write_text(json.dumps(state, indent=2)+'\n')
            print(args.mode, job['name'], code, flush=True)


if __name__ == '__main__':
    main()
