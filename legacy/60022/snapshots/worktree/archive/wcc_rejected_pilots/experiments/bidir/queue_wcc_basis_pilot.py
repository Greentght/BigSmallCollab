"""Polite cell-at-a-time GPU queue for the 5-cell WCC-Basis pilot."""
from __future__ import annotations

import os
for _key in (
    'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
    'BIGSMALLCOLLAB_CPU_THREADS',
):
    os.environ[_key] = '1'

import argparse
import fcntl
import subprocess
import sys
import time
from pathlib import Path

from experiments.bidir import fixed_fewshot as f
from experiments.bidir import queue_all45_nocam_vs_kd as qbase
from experiments.bidir import report_wcc_basis_pilot as report
from experiments.bidir import wcc_basis_pilot_protocol as p

THREAD_ENV = {k: '1' for k in p.THREAD_KEYS}


def persist(active):
    f.write_json(
        p.ROOT / 'reservations.json',
        {str(pid): {k: v for k, v in row.items() if k != 'process'} for pid, row in active.items()},
    )


def recover(frozen):
    path = p.ROOT / 'reservations.json'
    if not path.exists():
        return {}
    active = {}
    for key, row in p.read(path).items():
        pid = int(key)
        if p.validate_job(frozen, row['spec']):
            continue
        if qbase.pid_token(pid) != row['pid_token']:
            continue
        active[pid] = dict(row, process=None)
    return active


def _write_controller(stage, specs, done, active, workers, own_host_cap, max_per_gpu, poll):
    f.write_json(
        p.ROOT / 'controller.json',
        dict(
            pid=os.getpid(),
            stage=stage,
            updated_unix=time.time(),
            cell_total=len(specs),
            cell_completed=len(done),
            active={str(pid): {k: v for k, v in row.items() if k != 'process'} for pid, row in active.items()},
            own_workers_limit=workers,
            own_host_cap=own_host_cap,
            max_per_gpu=max_per_gpu,
            poll_seconds=poll,
        ),
    )


def launch(spec, gpu):
    out = p.folder(spec)
    out.mkdir(parents=True, exist_ok=True)
    f.write_json(out / 'job.json', spec)
    env = os.environ.copy()
    env.update(THREAD_ENV)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    log = (out / 'worker.log').open('a')
    cmd = [
        'nice', '-n', '10',
        sys.executable, '-u', '-B',
        '-m', 'experiments.bidir.run_wcc_basis_pilot',
        '--folder', str(out),
        '--gpu', str(gpu),
    ]
    proc = subprocess.Popen(cmd, cwd=str(f.ROOT), env=env, stdout=log, stderr=subprocess.STDOUT)
    log.close()
    token = qbase.pid_token(proc.pid)
    return proc, dict(spec=spec, gpu=gpu, pid_token=token, started_unix=time.time(), process=proc)


def dispatch_batch(specs, frozen, workers, poll, stage, active, *, max_per_gpu=2, own_host_cap=6):
    done = {i for i, spec in enumerate(specs) if p.validate_job(frozen, spec)}
    inflight_keys = {tuple(sorted(row['spec'].items())) for row in active.values()}
    while len(done) < len(specs) or active:
        p.verify_frozen(frozen)
        for pid, row in list(active.items()):
            proc = row.get('process')
            running = proc.poll() is None if proc is not None else (qbase.pid_token(pid) == row['pid_token'])
            if running:
                continue
            if not p.validate_job(frozen, row['spec']):
                raise RuntimeError(
                    f'Pilot worker failed; dispatch halted. See {p.folder(row["spec"]) / "worker.log"}'
                )
            inflight_keys.discard(tuple(sorted(row['spec'].items())))
            del active[pid]
            persist(active)
        done = {i for i, spec in enumerate(specs) if p.validate_job(frozen, spec)}
        pending = [
            spec for i, spec in enumerate(specs)
            if i not in done and tuple(sorted(spec.items())) not in inflight_keys
        ]
        if pending and len(active) < workers:
            with qbase.RESOURCE_LOCK.open('a') as rlock:
                fcntl.flock(rlock, fcntl.LOCK_EX)
                records = qbase.snapshot()
                shared = qbase.shared_reservations()
                merged_active = {**shared, **active}
                own_total, choices = qbase.allocation(
                    records,
                    merged_active,
                    own_host_cap,
                    max_per_gpu=max_per_gpu,
                    min_free_mb=12000,
                    max_util=75.0,
                    own_active_count=len(active),
                    own_workers_limit=workers,
                )
                # Respect both this controller's worker cap and host own-user cap.
                room = min(workers - len(active), max(0, own_host_cap - own_total))
                for choice in choices:
                    if room <= 0 or not pending:
                        break
                    if choice['pending_cuda'] > 0:
                        continue
                    spec = pending.pop(0)
                    proc, row = launch(spec, choice['gpu'])
                    active[proc.pid] = row
                    inflight_keys.add(tuple(sorted(spec.items())))
                    persist(active)
                    qbase.reserve_shared(proc.pid, row, owner='wcc_basis_pilot_v1')
                    room -= 1
                    print(
                        f'[dispatch] {stage} {spec["pair"]} {spec["dataset"]} {spec["arm"]} '
                        f's{spec["subject"]} seed{spec["seed"]} -> gpu={choice["gpu"]} pid={proc.pid}',
                        flush=True,
                    )
        _write_controller(stage, specs, done, active, workers, own_host_cap, max_per_gpu, poll)
        if len(done) < len(specs) or active:
            time.sleep(poll)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--own-host-cap', type=int, default=6)
    parser.add_argument('--max-per-gpu', type=int, default=2)
    parser.add_argument('--poll-seconds', type=float, default=10.0)
    parser.add_argument('--arms', nargs='+', choices=p.ARMS, default=list(p.ARMS))
    parser.add_argument('--skip-parity', action='store_true')
    args = parser.parse_args()

    if not 1 <= args.workers <= 4:
        raise ValueError('Shared-server policy requires 1 <= --workers <= 4')
    if args.poll_seconds < 10.0:
        raise ValueError('Shared-server policy requires --poll-seconds >= 10')

    p.ROOT.mkdir(parents=True, exist_ok=True)
    with (p.ROOT / 'queue.lock').open('a') as qlock:
        fcntl.flock(qlock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = p.prepare()
        p.verify_frozen(frozen)
        active = recover(frozen)

        if not args.skip_parity:
            print('[queue] Stage 0: zero-KD CE parity gate (3 student architectures)', flush=True)
            dispatch_batch(
                p.parity_jobs(),
                frozen,
                args.workers,
                args.poll_seconds,
                'parity_gate',
                active,
                max_per_gpu=args.max_per_gpu,
                own_host_cap=args.own_host_cap,
            )
            print('[queue] Stage 0 passed: 0 differing predictions vs frozen CE across IFNet/EEGNet/ADFCNN!', flush=True)

        for arm in args.arms:
            for pair, ds in p.CASES:
                stage = f'{arm}:{pair}:{ds}'
                specs = p.all_jobs(arms=(arm,), cases=((pair, ds),))
                print(f'[queue] Starting cell {stage} ({len(specs)} jobs)', flush=True)
                dispatch_batch(
                    specs,
                    frozen,
                    args.workers,
                    args.poll_seconds,
                    stage,
                    active,
                    max_per_gpu=args.max_per_gpu,
                    own_host_cap=args.own_host_cap,
                )
                report.build_report()
                print(f'[queue] Completed cell {stage}; report refreshed.', flush=True)


if __name__ == '__main__':
    main()
