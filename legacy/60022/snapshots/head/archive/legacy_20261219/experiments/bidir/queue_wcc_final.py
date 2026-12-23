"""Explicit WCC-Final parity, spotcheck or formal dispatch; never cascades stages."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
             'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[_key] = '1'

import argparse
import fcntl
from pathlib import Path
import subprocess
import time

from experiments.bidir import wcc_final_protocol as p
from experiments.bidir.gpu_dispatch import eligible_gpus, settings, snapshot
from experiments.bidir.queue_nine_tuning import RESOURCE_LOCK, workers, pid_start
from experiments.storage import require_external_output

PYTHON = '/home/lixinli/anaconda3/envs/labram/bin/python'


def shared_workers():
    """Include legacy workers that do not advertise --folder (including UBM).

    Read-only process discovery; no changes to unrelated jobs or controllers.
    """
    found = workers()
    for cmdline in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            args = cmdline.read_bytes().decode().split('\0')
            if '--gpu' not in args or '-m' not in args:
                continue
            module = args[args.index('-m') + 1]
            if not module.startswith(('experiments.bidir.run_', 'experiments.bidir.tune_')):
                continue
            pid = int(cmdline.parent.name)
            found.setdefault(pid, dict(gpu=int(args[args.index('--gpu') + 1]), start=pid_start(pid),
                                       folder='legacy:' + module))
        except (OSError, UnicodeDecodeError, ValueError, IndexError):
            continue
    return found


def worker_command(stage, spec, gpu, out):
    common = ['nice', '-n', '10', PYTHON, '-u', '-B', '-m', 'experiments.bidir.run_wcc_final',
              '--folder', str(out), '--gpu', str(gpu), '--dataset', spec['dataset'],
              '--subject', str(spec['subject']), '--seed', str(spec['seed'])]
    if stage == 'formal':
        return common + ['--mode', 'group', '--teacher', spec['teacher']]
    return common + ['--mode', 'job', '--pair', spec['pair'], '--' + ('parity' if stage == 'parity' else 'spotcheck')]


def stage_specs(frozen, stage):
    return p.parity_jobs() if stage == 'parity' else p.spotcheck_jobs() if stage == 'spotcheck' else p.formal_groups(frozen)


def complete(frozen, stage, spec):
    if stage == 'formal':
        return all(p.validate_job(frozen, s) for s in spec['jobs'])
    return p.validate_spotcheck(frozen, spec) if stage == 'spotcheck' else p.validate_job(frozen, spec)


def dispatch(stage, limit=4, poll_seconds=10):
    if not 1 <= limit <= 4 or poll_seconds < 10:
        raise ValueError('Required workers 1..4 and poll >=10 seconds')
    frozen = p.read(p.ROOT / 'frozen.json')
    p.verify_frozen(frozen)
    if stage == 'formal':
        if not all(p.validate_job(frozen, s) for s in p.parity_jobs()) or not all(p.validate_spotcheck(frozen, s) for s in p.spotcheck_jobs()):
            raise ValueError('Formal stage requires all Phase A parity/equivalence gates')
    policy = dict(settings(), shared_workers_limit=4, min_free_gpu_mb=8192)
    specs = stage_specs(frozen, stage)
    pending = [s for s in specs if not complete(frozen, stage, s)]
    processes = {}
    reservations = {}
    failures = []
    attempts = {}
    log_root = require_external_output(p.ROOT / 'logs' / stage)
    log_root.mkdir(parents=True, exist_ok=True)
    RESOURCE_LOCK.parent.mkdir(parents=True, exist_ok=True)
    print(f'[QUEUE] {stage}: pending={len(pending)}/{len(specs)} workers={limit} poll={poll_seconds}', flush=True)
    while pending or processes:
        for pid, (proc, spec, log) in list(processes.items()):
            code = proc.poll()
            if code is None:
                continue
            del processes[pid]
            del reservations[pid]
            if code or not complete(frozen, stage, spec):
                tail = log.read_text(errors='replace')[-4000:]
                key = p.f.digest(spec)
                if 'out of memory' in tail.lower() and attempts.get(key, 0) < 3:
                    attempts[key] = attempts.get(key, 0) + 1
                    pending.append(spec)
                else:
                    failures.append(dict(spec=spec, exit_code=code, log=str(log), tail=tail))
            else:
                print(f'[OK] {stage} {spec}', flush=True)
        # Finish our active jobs on failure; never terminate unrelated workers.
        if failures and not processes:
            p.f.write_json(log_root / 'failures.json', failures)
            raise RuntimeError(str(failures))
        if pending and not failures and len(processes) < limit:
            with RESOURCE_LOCK.open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                active = {**shared_workers(), **reservations}
                records = snapshot()
                choices = eligible_gpus(records, active, policy)
                p.f.write_json(log_root / 'dispatch_snapshot.json', dict(shared_workers=len(active), workers_limit=4,
                                records=records, eligible=choices, policy=policy, updated_unix=time.time()))
                # One assignment per poll; CUDA registration must be visible before reuse.
                if len(active) < 4 and choices:
                    gpu = choices[0]['gpu']
                    spec = pending.pop(0)
                    name = (spec.get('pair') or spec['teacher']) + '_' + spec['dataset'] + f"_s{spec['subject']}_seed{spec['seed']}"
                    out = p.folder(spec) if stage != 'formal' else log_root / name
                    out.mkdir(parents=True, exist_ok=True)
                    log = log_root / (name + '.log')
                    p.f.write_json(out / 'dispatch.json', dict(stage=stage, gpu=gpu, snapshot=records,
                                    policy=policy, active_workers=len(active), updated_unix=time.time()))
                    with log.open('a') as stream:
                        proc = subprocess.Popen(worker_command(stage, spec, gpu, out), cwd=p.f.ROOT,
                                                stdout=stream, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
                    processes[proc.pid] = proc, spec, log
                    reservations[proc.pid] = dict(gpu=gpu, folder=str(out), start=pid_start(proc.pid))
                    print(f'[LAUNCH] {name} gpu={gpu} pid={proc.pid}', flush=True)
        p.f.write_json(log_root / 'status.json', dict(stage=stage, pending=len(pending), active=list(processes),
                        failures=failures, total=len(specs), updated_unix=time.time()))
        if pending or processes:
            time.sleep(poll_seconds)
    passed = sum(complete(frozen, stage, spec) for spec in specs)
    p.f.write_json(log_root / 'verification.json', dict(stage=stage, passed=passed, total=len(specs),
                    frozen_sha256=p.frozen_hash(frozen)))
    print(f'[VERIFIED] {stage} {passed}/{len(specs)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=('parity', 'spotcheck', 'formal'))
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--poll-seconds', type=float, default=10)
    args = parser.parse_args()
    p.ROOT.mkdir(parents=True, exist_ok=True)
    with (p.ROOT / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dispatch(args.stage, args.workers, args.poll_seconds)


if __name__ == '__main__':
    main()
