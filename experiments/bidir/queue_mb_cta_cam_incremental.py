"""At most four nice single-thread workers; exact CAM parity gates all 162 jobs."""
from __future__ import annotations

import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
            'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[key] = '1'

import argparse
import fcntl
import subprocess
import sys
import time

from experiments.bidir import fixed_fewshot as f
from experiments.bidir import mb_cta_cam_incremental as p
from experiments.bidir.gpu_dispatch import settings, snapshot, eligible_gpus, provenance
from experiments.bidir.queue_nine_tuning import RESOURCE_LOCK, workers


def verify_frozen(frozen):
    for relative, expected in frozen['code_sha256'].items():
        if f.sha(f.ROOT / relative) != expected:
            raise ValueError('Frozen training dependency changed: ' + relative)
    if f.sha(p.PARAMETERS) != frozen['parameters_sha256']:
        raise ValueError('Frozen arm parameters changed')
    for weight in frozen['weights'].values():
        from pathlib import Path
        stat = Path(weight['path']).stat()
        if stat.st_size != weight['bytes'] or stat.st_mtime_ns != weight['mtime_ns']:
            raise ValueError('Pretrained weight source changed')


def batch(specs, frozen, limit, poll):
    processes = {}
    policy = settings()
    identity = provenance(policy)
    f.write_json(p.ROOT / 'resource_policy.json', dict(**identity, workers_limit=limit, poll_seconds=poll, nice=10))
    while True:
        verify_frozen(frozen)
        for pid, (proc, spec) in list(processes.items()):
            code = proc.poll()
            if code is None:
                continue
            del processes[pid]
            if code or not p.validate_job(frozen, spec):
                raise RuntimeError(f'Worker failed (exit={code}): {p.folder(spec)}; no further dispatch')
        active = workers()
        pending = [s for s in specs if not p.validate_job(frozen, s)]
        local = {pid: v for pid, v in active.items() if v['folder'].startswith(str(p.ROOT) + '/')}
        f.write_json(p.ROOT / 'controller.json', dict(pid=os.getpid(), updated_unix=time.time(), total=len(specs),
                     completed=len(specs) - len(pending), active=local, workers_limit=limit, poll_seconds=poll))
        if not pending and not local:
            return
        in_progress = {v['folder'] for v in active.values()}
        candidates = [s for s in pending if str(p.folder(s)) not in in_progress]
        for spec in candidates[:limit]:
            with RESOURCE_LOCK.open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                active = workers()
                local_count = sum(v['folder'].startswith(str(p.ROOT) + '/') for v in active.values())
                # GPU policy and shared budget are sampled under the existing cross-queue lock.
                records = snapshot()
                choices = eligible_gpus(records, active, policy)
                f.write_json(p.ROOT / 'dispatch_snapshot.json', dict(updated_unix=time.time(), shared_workers=len(active),
                             local_workers=local_count, records=records, eligible_gpus=[v['gpu'] for v in choices]))
                if len(active) < 10 and local_count < limit and choices:
                    selected = choices[0]
                    out = p.folder(spec)
                    out.mkdir(parents=True, exist_ok=True)
                    f.write_json(out / 'job.json', spec)
                    module = dict(p.entry_for(frozen, spec)['module'])
                    if spec['parity']:
                        module['student_weight'] = 0.
                    command = ['nice', '-n', '10', sys.executable, '-u', '-B', '-m',
                               'experiments.bidir.run_multiblock_class_temporal_attn', '--pair', p.PAIR,
                               '--dataset', p.DATASET, '--subject', str(spec['subject']), '--seed', str(spec['seed']),
                               '--gpu', str(selected['gpu']), '--folder', str(out)]
                    # Block weighting and probe LR/WD use the runner's verified identical defaults.
                    for key in ('student_mode', 'temperature', 'student_weight', 'cam_weight', 'cam_head_seed_offset',
                                'warmup_epochs', 'ramp_epochs'):
                        command += ['--' + key.replace('_', '-'), str(module[key])]
                    for key in ('uniform_target', 'shuffle_target', 'target_class_only'):
                        if module[key]: command.append('--' + key.replace('_', '-'))
                    event = dict(updated_unix=time.time(), spec=spec, selected_gpu=selected,
                                 policy_sha256=identity['policy_sha256'], command=command,
                                 CPU_threads=1, interop_threads=1, dataloader_workers=0, nice=10,
                                 frozen_sha256=f.digest(frozen), shared_workers_before=len(active),
                                 local_workers_before=local_count, dispatcher_sha256=f.sha(__file__))
                    f.write_json(out / 'dispatch.json', event)
                    with (out / 'worker.log').open('a') as stream:
                        proc = subprocess.Popen(command, cwd=f.ROOT, env=os.environ.copy(), stdin=subprocess.DEVNULL,
                                                stdout=stream, stderr=subprocess.STDOUT)
                    processes[proc.pid] = (proc, spec)
                    with (p.ROOT / 'dispatch_events.jsonl').open('a') as stream:
                        import json
                        stream.write(json.dumps(dict(event, pid=proc.pid)) + '\n')
                    print(f'dispatch pid={proc.pid} gpu={selected["gpu"]} util={selected["utilization_percent"]} {spec}', flush=True)
        time.sleep(poll)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--poll-seconds', type=float, default=10)
    parser.add_argument('--parity-only', action='store_true')
    a = parser.parse_args()
    if not 1 <= a.workers <= 4 or a.poll_seconds < 10:
        parser.error('Require 1..4 workers and poll-seconds >=10')
    p.ROOT.mkdir(parents=True, exist_ok=True)
    with (p.ROOT / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = p.prepare()
        batch([p.job(mode, 0, 666, True) for mode in p.MODES], frozen, a.workers, a.poll_seconds)
        parity = p.verify_parity(frozen)
        print('Exact prediction parity PASSED for both modes', flush=True)
        if a.parity_only:
            return
        specs = [p.job(arm, subject, seed) for subject in range(9) for seed in p.SEEDS for arm in p.ARMS]
        f.write_json(p.ROOT / 'manifest.json', dict(jobs=specs, total=162, frozen_sha256=f.digest(frozen), parity=parity))
        batch(specs, frozen, a.workers, a.poll_seconds)
        from experiments.bidir.report_mb_cta_cam_incremental import report
        report(frozen)
        print('All 162 jobs and final reports complete', flush=True)


if __name__ == '__main__':
    main()
