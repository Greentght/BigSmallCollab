"""Conservative shared-lock GPU controller for CBraMod + TASTEFUL two-level pilot."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
             'BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[_key] = '1'

import argparse
import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path

from experiments.bidir import fixed_fewshot as f
from experiments.bidir import tasteful_pilot_protocol as p
from experiments.bidir.queue_all45_nocam_vs_kd import (
    RESOURCE_LOCK,
    allocation,
    pid_token,
    reserve_shared,
    shared_reservations,
    snapshot,
)


def persist(active: dict) -> None:
    f.write_json(
        p.ROOT / 'reservations.json',
        {str(pid): {k: v for k, v in row.items() if k != 'process'} for pid, row in active.items()},
    )


def recover(frozen: dict) -> dict:
    path = p.ROOT / 'reservations.json'
    if not path.exists():
        return {}
    active = {}
    for key, row in p.read(path).items():
        pid = int(key)
        if p.validate_job(frozen, row['spec']):
            continue
        if pid_token(pid) != row['pid_token']:
            raise RuntimeError('Reserved worker exited without verified completion: ' + str(p.folder(row['spec'])))
        active[pid] = dict(row, process=None)
    return active


def run_batch(
    specs: list[dict],
    frozen: dict,
    workers: int,
    own_host_cap: int,
    max_per_gpu: int,
    poll: float,
    stage_label: str,
    active: dict,
) -> None:
    last_report = time.monotonic()
    changed = False
    done = {i for i, spec in enumerate(specs) if p.validate_job(frozen, spec)}
    while len(done) < len(specs) or active:
        p.verify_frozen(frozen)
        for pid, row in list(active.items()):
            proc = row.get('process')
            running = proc.poll() is None if proc is not None else pid_token(pid) == row['pid_token']
            if running:
                continue
            if not p.validate_job(frozen, row['spec']):
                raise RuntimeError(f'Worker failed; dispatch halted. See {p.folder(row["spec"]) / "worker.log"}')
            del active[pid]
            changed = True
            if row['spec'] in specs:
                done.add(specs.index(row['spec']))
            persist(active)

        f.write_json(
            p.ROOT / 'controller.json',
            dict(
                pid=os.getpid(),
                stage=stage_label,
                updated_unix=time.time(),
                stage_total=len(specs),
                stage_completed=len(done),
                active={str(pid): {k: v for k, v in row.items() if k != 'process'} for pid, row in active.items()},
                workers=workers,
                own_host_cap=own_host_cap,
                max_per_gpu=max_per_gpu,
                poll_seconds=poll,
            ),
        )
        if changed and time.monotonic() - last_report >= 60:
            from experiments.bidir.report_tasteful_pilot import report
            report(frozen, allow_partial=True)
            changed = False
            last_report = time.monotonic()

        active_specs = [row['spec'] for row in active.values()]
        pending = [i for i in range(len(specs)) if i not in done and specs[i] not in active_specs]
        if pending and len(active) < workers:
            with RESOURCE_LOCK.open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                records = snapshot()
                shared_res = shared_reservations()
                shared, choices = allocation(
                    records,
                    {**shared_res, **active},
                    own_host_cap,
                    max_per_gpu=max_per_gpu,
                    min_free_mb=8192,
                    max_util=99.0,
                    own_active_count=len(active),
                    own_workers_limit=workers,
                )
                f.write_json(
                    p.ROOT / 'dispatch_snapshot.json',
                    dict(
                        updated_unix=time.time(),
                        own_workers=shared,
                        records=records,
                        eligible_gpus=[v['gpu'] for v in choices],
                    ),
                )
                if choices:
                    spec, selected = specs[pending[0]], choices[0]
                    out = p.folder(spec)
                    out.mkdir(parents=True, exist_ok=True)
                    if (out / 'failure.json').exists():
                        raise RuntimeError('Previous failure exists; inspect before retry: ' + str(out))
                    f.write_json(out / 'job.json', spec)
                    cmd = [
                        'nice', '-n', '10', sys.executable, '-u', '-B',
                        '-m', 'experiments.bidir.run_tasteful_pilot',
                        '--gpu', str(selected['gpu']), '--folder', str(out),
                    ]
                    with (out / 'worker.log').open('a') as stream:
                        proc = subprocess.Popen(
                            cmd, cwd=f.ROOT, env=os.environ.copy(),
                            stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                            start_new_session=True,
                        )
                    token = pid_token(proc.pid)
                    active[proc.pid] = dict(process=proc, spec=spec, gpu=selected['gpu'], pid_token=token)
                    persist(active)
                    reserve_shared(proc.pid, active[proc.pid], p.ROOT)
                    event = dict(
                        updated_unix=time.time(),
                        spec=spec,
                        pid=proc.pid,
                        pid_token=token,
                        selected_gpu=selected,
                        own_workers_before=shared,
                        own_host_cap=own_host_cap,
                        workers_limit=workers,
                    )
                    with (p.ROOT / 'dispatch_events.jsonl').open('a') as stream:
                        stream.write(json.dumps(event) + '\n')
                    print(
                        f'{stage_label}: dispatch pid={proc.pid} gpu={selected["gpu"]} '
                        f'own={shared + 1}/{own_host_cap} {spec}',
                        flush=True,
                    )
        if len(done) < len(specs) or active:
            time.sleep(poll)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--own-host-cap', type=int, default=8)
    parser.add_argument('--max-per-gpu', type=int, default=2)
    parser.add_argument('--poll-seconds', type=float, default=10.0)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--prepare-only', action='store_true')
    modes.add_argument('--stage1-only', action='store_true')
    modes.add_argument('--parity-only', action='store_true')
    args = parser.parse_args()

    if not 1 <= args.workers <= 4 or args.poll_seconds < 10.0 or not 1 <= args.own_host_cap <= 10:
        parser.error('Require workers in 1..4, own-host-cap in 1..10, poll >= 10s')

    import torch
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    if torch.__version__ != '2.1.0+cu118' or not torch.cuda.is_available():
        raise RuntimeError('Retained CE torch 2.1.0+cu118 CUDA environment required')

    p.ROOT.mkdir(parents=True, exist_ok=True)
    with (p.ROOT / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = p.read(p.ROOT / 'frozen.json') if (p.ROOT / 'frozen.json').exists() else p.prepare()
        p.verify_frozen(frozen)
        if args.prepare_only:
            print(
                f'Frozen pilot ready: stage1={frozen["stage1_jobs"]}, '
                f'parity={frozen["parity_jobs"]}, stage2={frozen["stage2_jobs"]}',
                flush=True,
            )
            return

        active = recover(frozen)
        # Stage 1: CBraMod + TASTEFUL teacher target extraction (27 splits)
        run_batch(p.all_stage1_jobs(), frozen, args.workers, args.own_host_cap, args.max_per_gpu, args.poll_seconds, 'stage1_teacher', active)
        from experiments.bidir.report_tasteful_pilot import report
        report(frozen, allow_partial=True)
        if args.stage1_only:
            print('Stage 1 complete; partial report written.', flush=True)
            return

        # Stage 2 zero-weight parity gates (3 jobs: s0/666 across 3 students)
        run_batch(p.parity_jobs(), frozen, args.workers, args.own_host_cap, args.max_per_gpu, args.poll_seconds, 'stage2_parity', active)
        for spec in p.parity_jobs():
            if not p.validate_job(frozen, spec):
                raise RuntimeError('Zero-weight parity incomplete')
        f.write_json(p.ROOT / 'parity_validation.json', dict(jobs=len(p.parity_jobs()), all_exact_student_ce=True, updated_unix=time.time()))
        if args.parity_only:
            print('Stage 2 parity gates passed.', flush=True)
            return

        # Stage 2 Priority 1 (real arms) then Priority 2 (fake-teacher controls)
        specs = p.all_stage2_jobs()
        p1_count = len(p.REAL_ARMS) * len(p.CASES) * len(p.SUBJECTS) * len(p.SEEDS)
        run_batch(specs[:p1_count], frozen, args.workers, args.own_host_cap, args.max_per_gpu, args.poll_seconds, 'stage2_priority1_real', active)
        report(frozen, allow_partial=True)
        print('Stage 2 Priority 1 (real arms) complete; partial report written.', flush=True)

        run_batch(specs[p1_count:], frozen, args.workers, args.own_host_cap, args.max_per_gpu, args.poll_seconds, 'stage2_priority2_controls', active)
        final = report(frozen, allow_partial=False)
        f.write_json(
            p.ROOT / 'controller.json',
            dict(
                pid=os.getpid(), stage='complete',
                stage1_completed=len(p.all_stage1_jobs()),
                stage2_completed=final['stage2_complete_jobs'],
                stage2_total=len(specs),
                active={}, updated_unix=time.time(),
            ),
        )
        print('CBraMod + TASTEFUL two-level pilot complete.', flush=True)


if __name__ == '__main__':
    main()
