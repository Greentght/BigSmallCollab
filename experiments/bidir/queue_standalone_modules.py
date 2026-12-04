"""Persistent four-condition queue; no CE retraining or stacked-module jobs."""
from __future__ import annotations

import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
             'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[name] = '1'

import argparse
import csv
import fcntl
import json
import subprocess
import sys
import time

from experiments.bidir import queue_cam_ce as base
from experiments.bidir import standalone_modules_protocol as p
from experiments.bidir import fixed_fewshot as f
from experiments.bidir.gpu_dispatch import settings, snapshot, eligible_gpus
from experiments.bidir.queue_nine_tuning import RESOURCE_LOCK, MARKER

base.p = p


class Controller(base.Controller):
    def spawn(self, job, smoke):
        policy = settings()
        RESOURCE_LOCK.parent.mkdir(parents=True, exist_ok=True)
        with RESOURCE_LOCK.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            active = base.workers()
            own = [r for r in active.values() if r['folder'].startswith(str(self.root) + '/')]
            if len(active) >= policy['shared_workers_limit'] or len(own) >= self.local_limit: return False
            records = snapshot(); choices = eligible_gpus(records, active, policy)
            f.write_json(self.report / 'dispatch_snapshot.json', dict(updated_unix=time.time(),
                shared_workers=len(active), records=records, eligible_gpus=[c['gpu'] for c in choices]))
            if not choices: return False
            choice = choices[0]; out = p.folder(job, smoke); out.mkdir(parents=True, exist_ok=True)
            f.write_json(out / 'job.json', job)
            command = [sys.executable, '-u', '-B', '-m', 'experiments.bidir.run_standalone_modules',
                       '--folder', str(out), '--gpu', str(choice['gpu']), '--resource-marker', MARKER]
            if smoke: command.append('--smoke')
            with (out / 'worker.log').open('a') as log:
                child = subprocess.Popen(command, cwd=f.ROOT, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT)
            self.processes[child.pid] = child, job, smoke
            event = dict(job_id=job['id'], method=job['method'], pair=job['pair'], dataset=job['dataset'],
                         subject=job['subject'], seed=job['seed'], smoke=smoke, pid=child.pid,
                         gpu=choice['gpu'], utilization_percent=choice['utilization_percent'],
                         processes=choice['processes'], free_mb=choice['free_mb'], reason=choice['reason'],
                         updated_unix=time.time())
            f.write_json(out / 'dispatch.json', event)
            path = self.report / 'dispatch_events.csv'; header = path.exists()
            with path.open('a', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(event))
                if not header: writer.writeheader()
                writer.writerow(event)
        print(f"dispatch {job['method']} {job['pair']} {job['dataset']} "
              f"subject={job['subject']} seed={job['seed']} gpu={choice['gpu']} smoke={smoke}", flush=True)
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare-only', action='store_true'); parser.add_argument('--smoke-only', action='store_true')
    args = parser.parse_args(); root, report = p.roots(); root.mkdir(parents=True, exist_ok=True)
    with (root / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = p.prepare(); c = Controller(manifest)
        f.write_json(report / 'resource_policy.json', dict(policy=settings(), local_workers=c.local_limit,
                                                         CPU_threads=1, dataloader_workers=0))
        c.status('prepared')
        if args.prepare_only:
            print(json.dumps(dict(total=manifest['total'], methods=p.METHODS, CE_retraining=False,
                                  reused_teacher_model_records=manifest['reused_teacher_model_records']))); return
        smoke = [j for j in manifest['jobs'] if j['subject'] == 0 and j['seed'] == 666]
        if not c.batch(smoke, smoke=True): raise RuntimeError('Standalone smoke/RNG parity failed')
        if args.smoke_only: return
        if not c.batch(manifest['jobs']): raise RuntimeError('Standalone training failed')
        subprocess.run([sys.executable, '-B', '-m', 'experiments.bidir.report_standalone_modules'], cwd=f.ROOT, check=True)


if __name__ == '__main__':
    try: main()
    except Exception as exc:
        _, report = p.roots(); path = report / 'controller.json'
        old = json.loads(path.read_text()) if path.exists() else {}
        f.write_json(path, {**old, 'stage': 'error', 'error': f'{type(exc).__name__}: {exc}', 'updated_unix': time.time()})
        raise
