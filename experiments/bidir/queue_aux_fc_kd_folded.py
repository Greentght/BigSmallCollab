"""Parity-first fixed aux-fc folded queue with a four-worker observed host budget."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
             'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[_key] = '1'

import argparse
import fcntl
import json
import subprocess
import sys
import time
from experiments.bidir import aux_fc_kd_folded_protocol as p
from experiments.bidir import fixed_fewshot as f
from experiments.storage import RESULTS_ROOT

RESOURCE_LOCK = RESULTS_ROOT / 'bidir/tuning_resource_dispatch.lock'


def snapshot():
    """Only NVIDIA resource metadata; never inspect unrelated /proc/cmdline."""
    info = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,utilization.gpu,memory.free',
                                    '--format=csv,noheader,nounits'], text=True, timeout=15)
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                    '--format=csv,noheader,nounits'], text=True, timeout=15)
    records = []
    for line in info.splitlines():
        index, uuid, util, free = [v.strip() for v in line.split(',')]
        pids = sorted({int(line.split(',')[1]) for line in apps.splitlines() if line.split(',')[0].strip() == uuid})
        records.append(dict(gpu=int(index), utilization_percent=float(util), free_mb=int(free), pids=pids))
    return records


def allocation(records, active, limit):
    host_pids = {pid for row in records for pid in row['pids']}
    shared = len(host_pids | set(active))  # Includes own pre-CUDA reservations.
    choices = []
    if shared >= limit:
        return shared, choices
    for row in records:
        pending = sum(v['gpu'] == row['gpu'] and pid not in row['pids'] for pid, v in active.items())
        if (pending or row['free_mb'] < 8192 or not 0 <= row['utilization_percent'] <= 100
                or (row['utilization_percent'] == 100 and len(row['pids']) >= 3)):
            continue
        choices.append(dict(row, processes=len(row['pids']), pending_cuda=0))
    return shared, sorted(choices, key=lambda row: (row['utilization_percent'],row['processes'],-row['free_mb'],row['gpu']))


def batch(specs, frozen, limit, poll, stage):
    active, done = {}, set()
    for i, spec in enumerate(specs):
        if p.validate_job(frozen, spec):
            done.add(i)
    while len(done) < len(specs) or active:
        p.verify_frozen(frozen)
        for pid, worker in list(active.items()):
            code = worker['process'].poll()
            if code is None:
                continue
            del active[pid]
            if code or not p.validate_job(frozen, worker['spec']):
                raise RuntimeError(f'Worker failed exit={code}: {p.folder(worker["spec"])}; dispatch halted')
            done.add(worker['index'])
        f.write_json(p.ROOT / 'controller.json', dict(pid=os.getpid(), stage=stage,
            updated_unix=time.time(), total=len(specs), completed=len(done),
            active={pid:{k:v for k,v in row.items() if k != 'process'} for pid,row in active.items()},
            host_workers_limit=limit, poll_seconds=poll))
        pending = [i for i in range(len(specs)) if i not in done and i not in {v['index'] for v in active.values()}]
        if pending:
            with RESOURCE_LOCK.open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                records = snapshot()
                shared, choices = allocation(records, active, limit)
                f.write_json(p.ROOT / 'dispatch_snapshot.json', dict(updated_unix=time.time(),
                    shared_workers=shared, records=records, eligible_gpus=[row['gpu'] for row in choices]))
                # One assignment per poll; assigned PID is reserved until CUDA registration.
                if choices:
                    i = pending[0]
                    spec, selected = specs[i], choices[0]
                    out = p.folder(spec)
                    out.mkdir(parents=True, exist_ok=True)
                    f.write_json(out / 'job.json', spec)
                    command = ['nice', '-n', '10', sys.executable, '-u', '-B', '-m',
                               'experiments.bidir.run_aux_fc_kd_folded', '--gpu', str(selected['gpu']), '--folder', str(out)]
                    event = dict(updated_unix=time.time(), spec=spec, selected_gpu=selected,
                        command=command, shared_workers_before=shared, host_workers_limit=limit,
                        controller_nice=os.getpriority(os.PRIO_PROCESS, 0), worker_nice=10,
                        CPU_threads=1, interop_threads=1, dataloader_workers=0,
                        thread_environment={k:os.environ[k] for k in p.THREAD_KEYS},
                        poll_seconds=poll, dispatcher_sha256=f.sha(__file__), frozen_sha256=f.digest(frozen),
                        host_gpu_snapshot=records)
                    with (out / 'worker.log').open('a') as stream:
                        proc = subprocess.Popen(command, cwd=f.ROOT, env=os.environ.copy(), stdin=subprocess.DEVNULL,
                            stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                    event['pid'] = proc.pid
                    f.write_json(out / 'dispatch.json', event)
                    with (p.ROOT / 'dispatch_events.jsonl').open('a') as stream:
                        stream.write(json.dumps(event) + '\n')
                    active[proc.pid] = dict(process=proc, index=i, spec=spec, gpu=selected['gpu'])
                    print(f'{stage}: dispatch pid={proc.pid} gpu={selected["gpu"]} host={shared+1}/{limit} {spec}', flush=True)
        if len(done) < len(specs) or active:
            time.sleep(poll)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4, help='host-wide observed GPU worker limit')
    parser.add_argument('--poll-seconds', type=float, default=10)
    parser.add_argument('--prepare-only', action='store_true')
    a = parser.parse_args()
    if not 1 <= a.workers <= 4 or a.poll_seconds < 10:
        parser.error('Require host workers 1..4 and poll >=10s')
    if os.getpriority(os.PRIO_PROCESS, 0) != 0:
        raise RuntimeError('Controller must have nice 0 so nice -n 10 produces effective nice 10')
    import torch
    if torch.__version__ != '2.1.0+cu118' or not torch.cuda.is_available():
        raise RuntimeError('Use retained CE CUDA environment: torch 2.1.0+cu118')
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    p.ROOT.mkdir(parents=True, exist_ok=True)
    with (p.ROOT / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = p.prepare()
        if a.prepare_only:
            print('Frozen references and 108+3 jobs verified', flush=True)
            return
        f.write_json(p.ROOT / 'resource_policy.json', dict(host_workers_limit=a.workers,
            poll_seconds=a.poll_seconds, controller_nice=0, worker_nice=10, min_free_mb=8192,
            CPU_threads=1, interop_threads=1, dataloader_workers=0,
            accounting='unique NVIDIA compute PIDs plus own pending CUDA workers; shared dispatch lock; no unrelated command-line reads',
            observability_limit='External workers not yet registered with CUDA are not visible in NVIDIA metadata.'))
        batch(p.parity_jobs(), frozen, a.workers, a.poll_seconds, 'parity')
        f.write_json(p.ROOT / 'parity_validation.json', dict(jobs=3, all_exact_teacher_and_student=True,
            frozen_sha256=f.digest(frozen), sources=[p.source_record(p.folder(s) / 'evaluation.json') for s in p.parity_jobs()]))
        batch(p.all_jobs(), frozen, a.workers, a.poll_seconds, 'training')
        from experiments.bidir.report_aux_fc_kd_folded import report
        report(frozen)
        f.write_json(p.ROOT / 'controller.json', dict(pid=os.getpid(), stage='complete',
            total=108, completed=108, parity_complete=3, active={}, updated_unix=time.time()))
        print('All 108 jobs, 3 parity gates and final reports complete', flush=True)


if __name__ == '__main__':
    main()
