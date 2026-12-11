"""Chain expanded-plan workers after existing workers, without interrupting jobs."""
import json
from pathlib import Path
import subprocess
import sys


def main():
    import psutil
    root = Path.cwd().resolve()
    record = root/'results/official500_followup_workers.json'
    if record.exists():
        raise RuntimeError('Follow-up workers already launched; inspect their recorded PIDs')
    launches = []
    for mode, gpus in [('train', [0, 1, 2, 3]), ('evaluate', [4])]:
        for gpu in gpus:
            parents = []
            for process in psutil.process_iter(['username', 'cmdline']):
                try:
                    cmd = process.info['cmdline'] or []
                    if (process.info['username'] == psutil.Process().username()
                            and 'scripts.official_sweep' in cmd and mode in cmd
                            and '--gpu' in cmd and cmd[cmd.index('--gpu')+1] == str(gpu)
                            and Path(process.cwd()).resolve() == root):
                        parents.append(process.pid)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            if len(parents) > 1:
                raise RuntimeError(f'Already multiple workers for {mode} GPU{gpu}')
            launches.append(dict(mode=mode, gpu=gpu, after_pid=parents[0] if parents else None))
    record.write_text('[]\n')
    started = []
    for entry in launches:
        command = [sys.executable, '-u', '-m', 'scripts.official_sweep', entry['mode'], '--gpu', str(entry['gpu'])]
        if entry['after_pid']:
            command += ['--after-pid', str(entry['after_pid'])]
        with open(f"results/official500_followup_{entry['mode']}_gpu{entry['gpu']}.log", 'w') as log:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        started.append(dict(**entry, pid=process.pid))
        record.write_text(json.dumps(started, indent=2)+'\n')
        print(started[-1], flush=True)


if __name__ == '__main__':
    main()
