"""Persistent queue controller for Stage 1 CAM mechanism verification."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
             'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[_key] = '1'

import argparse
import csv
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

from experiments.bidir import cam_stage1_protocol as p
from experiments.bidir import fixed_fewshot as fixed
from experiments.bidir.gpu_dispatch import settings, snapshot, eligible_gpus
from experiments.bidir.queue_nine_tuning import RESOURCE_LOCK, MARKER, workers, pid_start


class Controller:
    def __init__(self, manifest, local_limit: int = 8):
        self.manifest = manifest
        self.jobs = manifest['jobs']
        self.root, self.report = p.roots()
        self.processes = {}
        self.failures = []
        self.retries = {}
        self.local_limit = local_limit

    def status(self, stage: str):
        active = []
        for pid, worker in workers().items():
            if worker['folder'].startswith(str(self.root) + '/'):
                progress = Path(worker['folder']) / 'progress.json'
                details = json.loads(progress.read_text()) if progress.exists() else {}
                active.append({**details, 'pid': pid, 'gpu': worker['gpu'], 'folder': worker['folder']})
        done = sum(p.complete(job) for job in self.jobs)
        fixed.write_json(self.report / 'controller.json', dict(
            stage=stage,
            controller_pid=os.getpid(),
            controller_start=pid_start(os.getpid()),
            completed=done,
            total=len(self.jobs),
            active=active,
            failures=self.failures,
            epochs=self.manifest['epochs'],
            seeds=self.manifest['frozen']['protocol']['seeds'],
            updated_unix=time.time(),
        ))

    def spawn(self, job, smoke: bool) -> bool:
        policy = settings()
        RESOURCE_LOCK.parent.mkdir(parents=True, exist_ok=True)
        with RESOURCE_LOCK.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            active = workers()
            local = [v for v in active.values() if v['folder'].startswith(str(self.root) + '/')]
            if len(active) >= policy['shared_workers_limit'] or len(local) >= self.local_limit:
                return False
            records = snapshot()
            choices = eligible_gpus(records, active, policy)
            fixed.write_json(self.report / 'dispatch_snapshot.json', dict(
                records=records,
                shared_workers=len(active),
                eligible_gpus=[r['gpu'] for r in choices],
                updated_unix=time.time(),
            ))
            if not choices:
                return False
            choice = choices[0]
            out = p.folder(job, smoke)
            out.mkdir(parents=True, exist_ok=True)
            fixed.write_json(out / 'job.json', job)
            command = [
                sys.executable, '-u', '-B', '-m', 'experiments.bidir.run_cam_stage1',
                '--folder', str(out), '--gpu', str(choice['gpu']), '--resource-marker', MARKER,
            ]
            if smoke:
                command.append('--smoke')
            with (out / 'worker.log').open('a') as log:
                process = subprocess.Popen(
                    command, cwd=fixed.ROOT, stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT,
                )
            record = dict(
                job_id=job['id'],
                group=job['group'],
                dataset=job['dataset'],
                model=job['model'],
                condition=job['condition'],
                subject=job['subject'],
                seed=job['seed'],
                gpu=choice['gpu'],
                smoke=smoke,
                pid=process.pid,
                utilization_percent=choice['utilization_percent'],
                processes=choice['processes'],
                free_mb=choice['free_mb'],
                reason=choice['reason'],
                updated_unix=time.time(),
            )
            fixed.write_json(out / 'dispatch.json', record)
            event_path = self.report / 'dispatch_events.csv'
            has_header = event_path.exists()
            with event_path.open('a', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(record))
                if not has_header:
                    writer.writeheader()
                writer.writerow(record)
            self.processes[process.pid] = (process, job, smoke)
        print(
            f"dispatch stage1 {job['group']} {job['condition']} "
            f"subj={job['subject']} seed={job['seed']} gpu={choice['gpu']} smoke={smoke}",
            flush=True,
        )
        return True

    def batch(self, jobs, smoke: bool = False) -> bool:
        fatal = False
        last_report_time = 0.0
        while True:
            for pid, (process, job, is_smoke) in list(self.processes.items()):
                code = process.poll()
                if code is None:
                    continue
                del self.processes[pid]
                if code != 0 or not p.complete(job, is_smoke):
                    self.failures.append(dict(
                        job_id=job['id'],
                        group=job['group'],
                        condition=job['condition'],
                        returncode=code,
                        smoke=is_smoke,
                        log=str(p.folder(job, is_smoke) / 'worker.log'),
                    ))
                    attempt = self.retries.get(job['id'], 0) + 1
                    self.retries[job['id']] = attempt
                    fatal = fatal or attempt >= 2
            required = [j for j in jobs if not p.complete(j, smoke)]
            active = workers()
            own_folders = {w['folder'] for w in active.values()
                           if w['folder'].startswith(str(self.root) + '/')}
            if fatal:
                self.status('smoke_error' if smoke else 'training_error')
                if not own_folders:
                    return False
                time.sleep(5)
                continue
            if not required:
                self.status('smoke_passed' if smoke else 'complete')
                return True
            for job in required:
                if str(p.folder(job, smoke)) in own_folders:
                    continue
                if not self.spawn(job, smoke):
                    break
            self.status('smoke_preflight' if smoke else 'formal_training')
            if not smoke and (time.time() - last_report_time > 60):
                subprocess.run([sys.executable, '-B', '-m', 'experiments.bidir.report_cam_stage1'],
                               cwd=fixed.ROOT, check=False)
                last_report_time = time.time()
            time.sleep(5)


def select_smoke_jobs(manifest):
    """Select one representative job per (model, condition) across distinct datasets."""
    seen = set()
    smoke_jobs = []
    for job in manifest['jobs']:
        key = (job['group'], job['condition'])
        if key not in seen:
            seen.add(key)
            smoke_jobs.append(job)
    return smoke_jobs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--smoke-only', action='store_true')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    root, report = p.roots()
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = p.prepare()
        controller = Controller(manifest, local_limit=args.workers)
        fixed.write_json(report / 'resource_policy.json', dict(
            policy=settings(),
            local_workers=args.workers,
            cpu_threads_per_worker=1,
            num_workers=0,
            resource_parameters_separate_from_training=True,
        ))
        controller.status('prepared')
        if args.prepare_only:
            print(json.dumps(dict(total=len(manifest['jobs']), epochs=manifest['epochs'],
                                  parameter_yaml=str(p.PARAMETERS))))
            return
        smoke_jobs = select_smoke_jobs(manifest)
        if not controller.batch(smoke_jobs, smoke=True):
            raise RuntimeError('Stage 1 CAM smoke preflight failed')
        if args.smoke_only:
            print(json.dumps(dict(smoke_passed=len(smoke_jobs))))
            return
        if not controller.batch(manifest['jobs'], smoke=False):
            raise RuntimeError('Stage 1 CAM formal training failed')
        subprocess.run([sys.executable, '-B', '-m', 'experiments.bidir.report_cam_stage1'],
                       cwd=fixed.ROOT, check=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        _, report = p.roots()
        status = report / 'controller.json'
        saved = json.loads(status.read_text()) if status.exists() else {}
        fixed.write_json(status, {**saved, 'stage': 'error', 'error': f'{type(exc).__name__}: {exc}',
                                  'updated_unix': time.time()})
        raise
