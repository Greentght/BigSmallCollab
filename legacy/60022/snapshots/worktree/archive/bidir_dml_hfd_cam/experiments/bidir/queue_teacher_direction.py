"""Two finite searches: teacher optimizer, then KL directions, then final refit."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_key] = '1'

import argparse
import atexit
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

from experiments.bidir import queue_param_batch1 as base
from experiments.bidir import param_batch2_protocol as previous
from experiments.bidir.teacher_direction_protocol import (
    ROOT, PREVIOUS, complete, fingerprint, folder, result_path, reference, settings, roots,
    make_jobs, job, select, check_parameters, digest, sha, write_json)
from experiments.bidir.queue_nine_tuning import RESOURCE_LOCK, MARKER, workers, pid_start


def persist(path, value):
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError(f'Immutable manifest changed: {path.name}')
    write_json(path, value)


def prepare(cfg):
    root, report = roots(cfg); root.mkdir(parents=True, exist_ok=True); report.mkdir(parents=True, exist_ok=True)
    prior_summary = json.loads((PREVIOUS / 'summary.json').read_text())
    if prior_summary['final_completed'] != 141 or prior_summary['new_search_completed'] != 705:
        raise ValueError('The previous local search is incomplete')
    prior_manifest = json.loads((PREVIOUS / 'manifest.json').read_text())
    prior_root = Path(prior_manifest['config']['output_root'])
    prior_final = json.loads((prior_root / 'final_manifest.json').read_text())
    prior_frozen = json.loads((prior_root / 'frozen.json').read_text())
    runtime, files = fingerprint()
    for name, value in files.items():
        if (name.startswith(('models/', 'collab/', 'data/', 'configs/models/', 'configs/datasets/')) or
                name in ('config.py', 'experiments/bidir/run_nine_tuning.py')):
            if name in prior_frozen['code_sha256'] and value != prior_frozen['code_sha256'][name]:
                raise ValueError(f'Cannot reuse a changed numerical dependency: {name}')
    references, retained = {}, {}
    for case in cfg['cases']:
        pair, dataset = case['pair'], case['dataset']; winner = prior_final['selection']['selected'][pair+':'+dataset]
        for s in range(case['subjects']):
            for z in cfg['seeds']:
                key = f'{pair}:{dataset}:{s}:{z}'; retained[key] = {}
                for phase, specs in [('search', prior_manifest['jobs']), ('final', prior_final['jobs'])]:
                    candidates = [x for x in specs if (x['pair'], x['dataset'], x['profile'], x['subject'], x['seed']) ==
                                  (pair, dataset, winner, s, z)]
                    if len(candidates) != 1 or not previous.complete(prior_root, candidates[0]):
                        raise ValueError('Missing previous selected validation/final result')
                    path = previous.result_path(prior_root, candidates[0]); doc = json.loads(path.read_text())
                    check_parameters(doc, dict(pair=pair, dataset=dataset, subject=s, seed=z, phase=phase, **case['base']))
                    retained[key][phase] = reference(path)
                references[key] = prior_frozen['references'][key]
    frozen = dict(config=cfg, runtime_sha256=runtime, code_sha256=files, references=references,
                  baseline_results=retained, weights=prior_frozen['weights'],
                  historical_report_sha256=prior_frozen['historical_report_sha256'])
    persist(root / 'frozen.json', frozen)
    jobs = make_jobs(cfg, frozen, 'C'); assert len(jobs) == 705 and sum('reuse' in s for s in jobs) == 141
    manifest = dict(config=cfg, jobs=jobs, stage='C', total_units=705, reused_units=141, new_units=564,
                    total_new_budget_upper_bound=1269)
    persist(report / 'manifest_C.json', manifest)
    save_jobs(root, jobs)
    return manifest, frozen


def save_jobs(root, jobs):
    for spec in jobs:
        if 'reuse' not in spec:
            out = folder(root, spec); out.mkdir(parents=True, exist_ok=True); write_json(out / 'job.json', spec)


class Controller(base.Controller):
    def status(self, stage, active, failures, final=None):
        record = dict(stage=stage, controller_pid=os.getpid(), controller_start=pid_start(os.getpid()),
            active=list(active.values()), failures=failures, epochs=100, seeds=self.cfg['seeds'],
            runtime_sha256=self.frozen['runtime_sha256'], updated_unix=time.time(), new_budget_upper_bound=1269)
        for label, path in [('C', self.report/'manifest_C.json'), ('D', self.report/'manifest_D.json'),
                            ('final', self.root/'final_manifest.json')]:
            specs = json.loads(path.read_text())['jobs'] if path.exists() else []
            done = [s for s in specs if complete(self.root, s)]
            record[label] = dict(completed=len(done), total=len(specs) if specs else (705 if label != 'final' else 141),
                new_completed=sum('reuse' not in s for s in done), reused_completed=sum('reuse' in s for s in done),
                new_total=sum('reuse' not in s for s in specs) if specs else (564 if label != 'final' else None))
        write_json(self.report/'controller.json', record)

    def report_now(self):
        subprocess.run([sys.executable, '-B', '-m', 'experiments.bidir.report_teacher_direction'], cwd=ROOT, check=True)

    def spawn(self, spec, out, smoke, extra, preferred_gpu):
        with RESOURCE_LOCK.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX); active = workers()
            if len(active) >= self.cfg['shared_workers_limit']:
                return None
            info = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.free', '--format=csv,noheader,nounits'], text=True, timeout=15)
            apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True, timeout=15)
            choices = []
            for line in info.splitlines():
                index, uuid, free = [x.strip() for x in line.split(',')]; index = int(index)
                pids = {int(x.split(',')[1].strip()) for x in apps.splitlines() if x.split(',')[0].strip() == uuid}
                count = len(pids) + sum(w['gpu'] == index and pid not in pids for pid, w in active.items())
                if count < 3 and int(free) >= self.cfg['min_free_gpu_mb'] and (preferred_gpu is None or index == preferred_gpu):
                    choices.append((count, index))
            if not choices:
                return None
            gpu = min(choices)[1]; out.mkdir(parents=True, exist_ok=True); write_json(out/'job.json', spec)
            command = [sys.executable, '-u', '-B', '-m', 'experiments.bidir.run_teacher_direction',
                       '--folder', str(out), '--gpu', str(gpu), '--resource-marker', MARKER]
            if smoke:
                command.append('--smoke')
            command.extend(extra)
            with (out/'worker.log').open('a') as stream:
                process = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            print(f"started {spec['stage']} {spec['pair']} {spec['dataset']} {spec['profile']} "
                  f"subject={spec['subject']} seed={spec['seed']} gpu={gpu} smoke={smoke}", flush=True)
            return process, dict(pid=process.pid, start=pid_start(process.pid), gpu=gpu,
                                 folder=str(out), job=spec, log=str(out/'worker.log'))

    def preflight(self, stage):
        marker = self.report/f'preflight_{stage}.json'
        if marker.exists():
            if json.loads(marker.read_text())['runtime_sha256'] != self.frozen['runtime_sha256']:
                raise ValueError('Preflight identity changed')
            return True
        names = ['C1', 'C3', 'C2', 'C4', 'C0'] if stage == 'C' else ['D1', 'D2', 'D3', 'D4', 'D0']
        cases = [next(s for s in self.jobs if (s['pair'], s['dataset'], s['subject'], s['seed'], s['profile']) ==
                      (c['pair'], c['dataset'], 0, 666, p)) for c, p in zip(self.cfg['cases'], names)]
        tag = 'preflight_'+stage
        if not self.batch(cases, tag, smoke=True, tag=tag):
            return False
        test = cases[-1]; original = self.root/'smoke'/tag/test['id']
        gpu = json.loads((original/'progress.json').read_text())['gpu']
        resume = self.root/'smoke'/('resume_'+stage)/test['id']/'evaluation.json'
        if not resume.exists():
            if not resume.with_name('training_state.pt').exists():
                if not self.batch([test], tag, smoke=True, tag='resume_'+stage,
                                  extra=('--stop-after', '1'), preferred_gpu=gpu):
                    return False
            if not self.batch([test], tag, smoke=True, tag='resume_'+stage, preferred_gpu=gpu):
                return False
        if json.loads(resume.read_text()) != json.loads((original/'evaluation.json').read_text()):
            raise ValueError('Continuous and resumed smoke trajectories differ')
        if stage == 'C':
            if not self.batch([test], tag, smoke=True, tag='baseline_parity', extra=('--baseline-parity',), preferred_gpu=gpu):
                return False
        write_json(marker, dict(status='passed', runtime_sha256=self.frozen['runtime_sha256'],
            checks=['five native input paths', 'teacher lr/WD including WD=0' if stage=='C' else 'both KL receiving directions',
                    'actual resolved optimizer/loss values', 'independent RNG', 'exact interrupted resume',
                    'C0 override/direct baseline equality' if stage=='C' else 'C selection locked before D',
                    'calibration-only smoke excluded from results']))
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args(); cfg = settings(); root, report = roots(cfg); root.mkdir(parents=True, exist_ok=True)
    base.complete = complete; base.folder = folder; base.fingerprint = fingerprint
    with (root/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest, frozen = prepare(cfg); controller = Controller(cfg, manifest, frozen); controller.report_now()
        if args.prepare_only:
            print(json.dumps(dict(C_new=564, D_new=564, final_new_upper_bound=141, new_total_upper_bound=1269))); return
        base.registry(cfg); atexit.register(base.registry, cfg, True)
        if not controller.preflight('C') or not controller.batch([s for s in controller.jobs if not complete(root,s)], 'C_search'):
            return
        c_jobs = controller.jobs; c = select(cfg, root, c_jobs, 'C'); persist(report/'selection_C.json', c)
        d_jobs = make_jobs(cfg, frozen, 'D', c, c_jobs); assert len(d_jobs)==705 and sum('reuse' in s for s in d_jobs)==141
        persist(report/'manifest_D.json', dict(jobs=d_jobs, stage='D', teacher_selection_hash=digest(c)))
        save_jobs(root, d_jobs); controller.jobs = d_jobs
        if not controller.preflight('D') or not controller.batch([s for s in d_jobs if not complete(root,s)], 'D_search'):
            return
        d = select(cfg, root, d_jobs, 'D', c); persist(report/'selection_D.json', d)
        final = [job(cfg,frozen,case,s,z,'final',d['selected'][case['pair']+':'+case['dataset']],d)
                 for case in cfg['cases'] for s in range(case['subjects']) for z in cfg['seeds']]
        assert len(final)==141
        persist(root/'final_manifest.json', dict(jobs=final, selection=d, selection_hash=digest(d)))
        save_jobs(root,final); controller.jobs=final
        if not controller.batch([s for s in final if not complete(root,s)], 'final', final=final):
            return
        controller.report_now(); controller.status('completed',{},[],final)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        _, report = roots(settings()); path = report/'controller.json'
        previous_state = json.loads(path.read_text()) if path.exists() else {}
        write_json(path, {**previous_state,'stage':'error','error':f'{type(exc).__name__}: {exc}','updated_unix':time.time()})
        raise
