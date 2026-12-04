"""At most four nice single-thread workers; three exact parity jobs gate 324 WCC jobs."""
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
from experiments.bidir import window_class_cam_kd_protocol as p
from experiments.bidir.gpu_dispatch import settings, snapshot, eligible_gpus, provenance
from experiments.bidir.queue_nine_tuning import RESOURCE_LOCK, workers


def batch(specs, frozen, limit, poll):
    processes = {}
    policy = settings()
    identity = provenance(policy)
    f.write_json(p.ROOT / 'resource_policy.json', dict(**identity, workers_limit=limit, poll_seconds=poll, nice=10))
    while True:
        p.verify_frozen(frozen)
        for pid, (proc, spec) in list(processes.items()):
            code = proc.poll()
            if code is None:
                continue
            del processes[pid]
            if code or not p.validate_job(frozen, spec):
                raise RuntimeError(f'Worker failed (exit={code}): {p.folder(spec)}; no further dispatch')
        active = workers()
        running_folders = {v['folder'] for v in active.values()}
        # A live worker may be publishing evaluation before its completion marker.
        # Validate after it exits; an orphaned incomplete publication still fails.
        pending = [s for s in specs if str(p.folder(s)) in running_folders or not p.validate_job(frozen, s)]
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
                    command = ['nice', '-n', '10', sys.executable, '-u', '-B', '-m',
                               'experiments.bidir.run_window_class_cam_kd',
                               '--gpu', str(selected['gpu']), '--folder', str(out)]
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
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Use a CUDA-enabled Python matching retained CE torch 2.1.0+cu118')
    p.ROOT.mkdir(parents=True, exist_ok=True)
    with (p.ROOT / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = p.prepare()
        batch(p.parity_jobs(), frozen, 1, a.poll_seconds)
        parity = p.verify_parity(frozen)
        print('Exact prediction parity PASSED for all three pairs', flush=True)
        if a.parity_only:
            return
        specs = p.all_jobs()
        f.write_json(p.ROOT / 'manifest.json', dict(jobs=specs, total=324, frozen_sha256=f.digest(frozen), parity=parity))
        batch(specs, frozen, a.workers, a.poll_seconds)
        from experiments.bidir.report_window_class_cam_kd import report
        report(frozen)
        print('All 324 jobs and final reports complete', flush=True)


if __name__ == '__main__':
    main()
