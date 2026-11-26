"""Shared plumbing of the pipeline launchers: logged, resumable sub-commands."""
import concurrent.futures
import json
import os
from pathlib import Path
import queue
import shlex
import subprocess
import sys
import time
import traceback


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, default=str) + '\n')
    temporary.replace(path)


def module_command(module, *arguments):
    """Command line that runs an installed ``bha`` module with this interpreter."""
    return [sys.executable, '-m', module, *map(str, arguments)]


def environment(gpu, split_seed, extra=None):
    """Process environment of one job: one visible GPU, offline hubs, fixed split seed."""
    env = dict(os.environ)
    env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    env['VALIDATION_SPLIT_SEED'] = str(split_seed)
    env['PYTHONUNBUFFERED'] = '1'
    for name, value in (('HF_HUB_OFFLINE', '1'), ('WANDB_MODE', 'offline'),
                        ('OMP_NUM_THREADS', '4'), ('MKL_NUM_THREADS', '4')):
        env.setdefault(name, value)
    env.update(extra or {})
    return env


class Steps:
    """Run labelled commands of one job; completed steps are skipped on restart."""

    def __init__(self, folder, env, dry_run=False):
        self.folder = Path(folder)
        self.env = env
        self.dry_run = dry_run
        self.records = []

    def run(self, label, command):
        command = list(map(str, command))
        if self.dry_run:
            print(f'[{label}] ' + ' '.join(map(shlex.quote, command)), flush=True)
            return
        done = self.folder / f'{label}.done'
        if done.exists():
            print(f'[{label}] already completed: {done}', flush=True)
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        save_json(self.folder / f'{label}.command.json', dict(
            argv=command,
            environment={k: self.env[k] for k in sorted(self.env)
                         if k.startswith(('BHA_', 'CUDA_VISIBLE', 'VALIDATION_SPLIT', 'THINGS_'))}))
        started = time.time()
        with (self.folder / f'{label}.log').open('w') as log:
            code = subprocess.run(command, env=self.env, stdin=subprocess.DEVNULL,
                                  stdout=log, stderr=subprocess.STDOUT).returncode
        seconds = time.time() - started
        self.records.append(dict(label=label, seconds=seconds, exit_code=code))
        if code:
            raise RuntimeError(f'{label} exited with {code}; see {self.folder / (label + ".log")}')
        save_json(done, dict(label=label, seconds=seconds))
        print(f'[{label}] done in {seconds:.0f}s', flush=True)


def single_file(root, name):
    matches = sorted(Path(root).rglob(name))
    if len(matches) != 1:
        raise RuntimeError(f'Expected exactly one {name} below {root}, found {len(matches)}')
    return matches[0]


def run_jobs(jobs, gpus, execute):
    """Run ``execute(job, gpu)`` for every job, one job per listed GPU at a time.

    Returns ``{job_id: 'completed' | 'failed'}``; a failure is recorded in the
    job's ``status.json`` and does not stop the remaining jobs.
    """
    free = queue.Queue()
    for gpu in gpus:
        free.put(gpu)
    states = {}

    def worker(job):
        gpu = free.get()
        try:
            execute(job, gpu)
            return 'completed'
        except Exception:
            save_json(Path(job['folder']) / 'status.json',
                      dict(status='failed', job=job['id'], error=traceback.format_exc()))
            print(f"FAILED {job['id']}\n{traceback.format_exc()}", file=sys.stderr, flush=True)
            return 'failed'
        finally:
            free.put(gpu)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = {pool.submit(worker, job): job for job in jobs}
        for future in concurrent.futures.as_completed(futures):
            states[futures[future]['id']] = future.result()
            print('JOB', futures[future]['id'], states[futures[future]['id']], flush=True)
    return states
