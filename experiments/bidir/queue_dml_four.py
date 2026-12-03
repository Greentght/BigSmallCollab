"""Run only the four requested DML-DS searches with frozen historical recipes."""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
            'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[key] = '1'

import argparse
import atexit
import fcntl
import json
from pathlib import Path
import resource
import subprocess
import sys
import time

from experiments.bidir import dml_four_protocol as p, queue_param_batch1 as base
from experiments.bidir.gpu_dispatch import settings as resource_settings, snapshot, eligible_gpus, provenance
from experiments.bidir.queue_nine_tuning import RESOURCE_LOCK, MARKER, workers, pid_start


def persist(path, value):
    if path.exists() and json.loads(path.read_text()) != value: raise ValueError('Immutable DML-DS manifest changed')
    p.write_json(path, value)


class Controller(base.Controller):
    def status(self, stage, active, failures, final=None):
        search = [s for s in self.jobs if s['phase'] == 'search']
        p.write_json(self.report / 'controller.json', dict(stage=stage, controller_pid=os.getpid(),
            controller_start=pid_start(os.getpid()), search_completed=sum(p.complete(self.root, s) for s in search),
            search_total=len(search), final_completed=sum(p.complete(self.root, s) for s in final or []),
            final_total=len(final) if final is not None else 0, active=list(active.values()), failures=failures,
            methods=['dml_ds'], new_ce_jobs=0, new_at_jobs=0, epochs=100, seeds=[666, 667, 668],
            runtime_sha256=self.frozen['runtime_sha256'], updated_unix=time.time()))

    def report_now(self):
        if time.monotonic() - getattr(self, 'last_export', 0) < 300: return
        self.last_export = time.monotonic()
        result = subprocess.run([sys.executable, '-B', '-m', 'experiments.bidir.report_dml_four'], cwd=p.ROOT)
        if result.returncode: p.write_json(self.report / 'report_error.json', dict(returncode=result.returncode, workers_continue=True))
        else: (self.report / 'report_error.json').unlink(missing_ok=True)

    def spawn(self, spec, out, smoke, extra, preferred_gpu):
        policy = resource_settings(); RESOURCE_LOCK.parent.mkdir(parents=True, exist_ok=True)
        with RESOURCE_LOCK.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX); active = workers()
            own = sum(w['folder'].startswith(str(self.root) + '/') for w in active.values())
            if len(active) >= policy['shared_workers_limit'] or own >= self.cfg['workers']: return None
            try: records = snapshot()
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                p.write_json(self.report / 'dispatch_error.json', dict(error=str(exc), updated_unix=time.time())); return None
            choices = eligible_gpus(records, active, policy, preferred_gpu)
            p.write_json(self.report / 'dispatch_snapshot.json', dict(records=records,
                eligible_gpus=[x['gpu'] for x in choices], shared_workers=len(active), updated_unix=time.time()))
            if not choices: return None
            selected = choices[0]; gpu = selected['gpu']; out.mkdir(parents=True, exist_ok=True)
            p.write_json(out / 'job.json', spec)
            command = [sys.executable, '-u', '-B', '-m', 'experiments.bidir.run_dml_four',
                       '--folder', str(out), '--gpu', str(gpu), '--resource-marker', MARKER]
            if smoke: command.append('--smoke')
            command.extend(extra)
            with (out / 'worker.log').open('a') as stream:
                child = subprocess.Popen(command, cwd=p.ROOT, stdin=subprocess.DEVNULL,
                    stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            p.write_json(out / 'dispatch.json', dict(policy=provenance(policy), selected_gpu=selected,
                pid=child.pid, python=sys.executable, cpu_threads=1, dataloader_workers=0, updated_unix=time.time()))
            print(f"DML-DS {spec['profile']} {spec['pair']} {spec['dataset']} subject={spec['subject']} "
                  f"seed={spec['seed']} fold={spec.get('inner_fold')} gpu={gpu} smoke={smoke}", flush=True)
            return child, dict(pid=child.pid, start=pid_start(child.pid), gpu=gpu, folder=str(out), job=spec, log=str(out / 'worker.log'))

    def preflight(self):
        marker = self.report / 'preflight.json'
        if marker.exists():
            if json.loads(marker.read_text())['runtime_sha256'] != self.frozen['runtime_sha256']:
                raise ValueError('Preflight numerical identity changed')
            return True
        zero = [s for s in self.jobs if s['subject'] == 0 and s['seed'] == 666 and s['profile'] == 'D0' and s['inner_fold'] == 0]
        if not self.batch(zero, 'preflight_current_recipes', smoke=True, extra=('--reference-parity',)): return False
        varied = [s for s in self.jobs if s['subject'] == 0 and s['seed'] == 666 and s['profile'] == 'D4' and s['inner_fold'] == 0]
        if not self.batch(varied, 'preflight_candidates', smoke=True): return False
        tests = [next(s for s in varied if s['pair'] == name) for name in ('cbramod_ifnet', 'cbramod_adfcnn')]
        for s in tests:
            original = self.root / 'smoke/preflight' / s['id']; resumed = self.root / 'smoke/resume' / s['id']
            gpu = json.loads((original / 'dispatch.json').read_text())['selected_gpu']['gpu']
            if not (resumed / 'evaluation.json').exists():
                if not (resumed / 'training_state.pt').exists():
                    if not self.batch([s], 'preflight_resume', smoke=True, tag='resume', extra=('--stop-after', '1'), preferred_gpu=gpu): return False
                if not self.batch([s], 'preflight_resume', smoke=True, tag='resume', preferred_gpu=gpu): return False
            if json.loads((original / 'evaluation.json').read_text()) != json.loads((resumed / 'evaluation.json').read_text()):
                raise ValueError('Interrupted and uninterrupted DML-DS training differ')
        p.write_json(marker, dict(status='passed', runtime_sha256=self.frozen['runtime_sha256'],
            checks=['four current recipes and four candidates', 'historical model/head initialization',
                'original MI/pair two-epoch numerical parity', 'fixed calibration-only three-fold validation',
                'exact native and legacy resume', 'no CE or AT training'], resume_checks=2))
        return True


def main():
    resource.setrlimit(resource.RLIMIT_CORE, (0, resource.getrlimit(resource.RLIMIT_CORE)[1]))
    parser = argparse.ArgumentParser(); parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--smoke-only', action='store_true'); args = parser.parse_args()
    c = p.settings(); root, report = p.roots(); root.mkdir(parents=True, exist_ok=True)
    base.complete = p.complete; base.folder = p.folder; base.fingerprint = p.fingerprint; base.roots = p.roots
    with (root / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        f = p.prepare(c); jobs = p.make_jobs(c, f)
        persist(report / 'manifest_D.json', dict(jobs=jobs, methods=['dml_ds'], search_total=1530, new_ce_jobs=0, new_at_jobs=0))
        controller = Controller(c, dict(jobs=jobs), f); controller.status('prepared', {}, [])
        if args.prepare_only:
            print(json.dumps(dict(search=1530, final=102, methods=['dml_ds'], parameter_yaml=str(p.CONFIG)))); return
        allocation = dict(c, output_root=str(root)); base.registry(allocation); atexit.register(base.registry, allocation, True)
        controller.report_now()
        if not controller.preflight(): return
        if args.smoke_only: return
        if not controller.batch([s for s in jobs if not p.complete(root, s)], 'D_search'): return
        selection = p.select(c, root, jobs); persist(report / 'selection_D.json', selection)
        final = p.final_jobs(c, f, selection)
        persist(root / 'final_manifest.json', dict(jobs=final, selection_D=selection, methods=['dml_ds'], new_at_jobs=0))
        controller.jobs = jobs + final
        if not controller.batch([s for s in final if not p.complete(root, s)], 'final_refits', final=final): return
        p.write_json(report / 'parameter_change_proposal.json', dict(
            entries=selection['selected'], source_parameter_yaml_sha256=f['source_parameter_yaml_sha256'],
            final_manifest_sha256=p.sha(root / 'final_manifest.json'), validation_only_selection=True,
            automatic_publication=False, existing_ce_and_at_unchanged=True))
        controller.last_export = 0; controller.report_now(); controller.status('complete', {}, [], final)


if __name__ == '__main__':
    try: main()
    except Exception as exc:
        _, report = p.roots(); path = report / 'controller.json'
        previous = json.loads(path.read_text()) if path.exists() else {}
        p.write_json(path, {**previous, 'stage': 'error', 'error': f'{type(exc).__name__}: {exc}', 'updated_unix': time.time()})
        raise
