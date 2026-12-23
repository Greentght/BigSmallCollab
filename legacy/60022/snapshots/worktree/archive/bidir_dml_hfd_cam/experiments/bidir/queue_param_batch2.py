"""Run a bounded local DML-DS search on only the five remaining settings."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
             'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[_key] = '1'

import argparse
import atexit
import csv
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

from experiments.bidir import queue_param_batch1 as base
from experiments.bidir.param_batch2_protocol import (
    ROOT, BATCH1, complete, digest, fingerprint, folder, job, result_path, roots, select,
    settings, sha, write_json, record_successes)
from experiments.bidir.queue_nine_tuning import RESOURCE_LOCK, MARKER, workers, pid_start


def prepare(cfg):
    root, report = roots(cfg)
    root.mkdir(parents=True, exist_ok=True); report.mkdir(parents=True, exist_ok=True)
    first = json.loads((BATCH1 / 'manifest.json').read_text())
    first_frozen = json.loads((Path(first['config']['output_root']) / 'frozen.json').read_text())
    runtime, files = fingerprint()
    # The reused L0 predictions must come from this same numerical training implementation.
    for name, value in first_frozen['code_sha256'].items():
        if name in files and files[name] != value:
            raise ValueError(f'First-batch numerical dependency changed: {name}')
    source = ROOT / 'results/dml_ds_fewshot_100epoch_ce_compare_v1/DMLDS_100epoch_逐被试种子.csv'
    if sha(source) != first_frozen['historical_report_sha256']:
        raise ValueError('Historical reference report changed')
    with source.open(encoding='utf-8-sig') as stream:
        old = {(r['pair'], r['dataset'], int(r['subject']), int(r['seed'])): r
               for r in csv.DictReader(stream) if r['role'] == 'small'}
    references = {}
    for case in cfg['cases']:
        for s in range(case['subjects']):
            for z in cfg['seeds']:
                row = old[case['pair'], case['dataset'], s, z]
                path = Path(row['DMLDS_source'])
                if sha(path) != row['DMLDS_source_sha256']:
                    raise ValueError('Historical source changed')
                identity = json.loads(path.read_text())['identity']
                references[f"{case['pair']}:{case['dataset']}:{s}:{z}"] = {
                    k: identity[k] for k in ('source_manifest_sha256', 'train_uid_sha256', 'test_uid_sha256')}
    frozen = dict(config=cfg, runtime_sha256=runtime, code_sha256=files,
                  weights=first_frozen['weights'], references=references,
                  historical_report_sha256=sha(source),
                  first_batch_selection_sha256=sha(BATCH1 / 'selection.json'))
    frozen_path = root / 'frozen.json'
    if frozen_path.exists() and json.loads(frozen_path.read_text()) != frozen:
        raise ValueError('Frozen second-batch experiment changed')
    write_json(frozen_path, frozen)
    jobs = [job(cfg, digest(frozen), c, s, z, f'L{(i + offset) % 6}')
            for s in range(12) for z in cfg['seeds'] for offset in range(6)
            for i, c in enumerate(cfg['cases']) if s < c['subjects']]
    assert len(jobs) == 846 and len({s['id'] for s in jobs}) == 846
    manifest = dict(config=cfg, jobs=jobs, search_units=846, reused_search_units=141,
                    new_search_units=705, final_units_upper_bound=141,
                    all_jobs_full_dml_ds=True, new_ce_or_ablation_jobs=0,
                    no_automatic_additional_search=True)
    path = report / 'manifest.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError('Second-batch manifest changed')
    write_json(path, manifest)
    for spec in jobs:
        if 'reuse' not in spec:
            out = folder(root, spec); out.mkdir(parents=True, exist_ok=True)
            write_json(out / 'job.json', spec)
    return manifest, frozen


class Controller(base.Controller):
    def report_now(self):
        subprocess.run([sys.executable, '-B', '-m', 'experiments.bidir.report_param_batch2'], cwd=ROOT, check=True)

    def spawn(self, spec, out, smoke, extra, preferred_gpu):
        with RESOURCE_LOCK.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            active = workers()
            if len(active) >= self.cfg['shared_workers_limit']:
                return None
            gpu_text = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.free',
                '--format=csv,noheader,nounits'], text=True, timeout=15)
            app_text = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                '--format=csv,noheader'], text=True, timeout=15)
            choices = []
            for line in gpu_text.splitlines():
                index, uuid, free = [x.strip() for x in line.split(',')]; index = int(index)
                pids = {int(p.split(',')[1].strip()) for p in app_text.splitlines() if p.split(',')[0].strip() == uuid}
                count = len(pids) + sum(w['gpu'] == index and pid not in pids for pid, w in active.items())
                if count < 3 and int(free) >= self.cfg['min_free_gpu_mb'] and (preferred_gpu is None or index == preferred_gpu):
                    choices.append((count, index))
            if not choices:
                return None
            gpu = min(choices)[1]; out.mkdir(parents=True, exist_ok=True); write_json(out / 'job.json', spec)
            command = [sys.executable, '-u', '-B', '-m', 'experiments.bidir.queue_param_batch2',
                       '--folder', str(out), '--gpu', str(gpu), '--resource-marker', MARKER]
            if smoke:
                command.append('--smoke')
            command.extend(extra)
            with (out / 'worker.log').open('a') as stream:
                process = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            print(f"started {spec['phase']} {spec['pair']} {spec['dataset']} {spec['profile']} "
                  f"subject={spec['subject']} seed={spec['seed']} gpu={gpu} smoke={smoke}", flush=True)
            return process, dict(pid=process.pid, start=pid_start(process.pid), gpu=gpu, folder=str(out),
                                 job=spec, log=str(out / 'worker.log'))

    def preflight(self):
        path = self.report / 'preflight.json'
        if path.exists():
            if json.loads(path.read_text())['runtime_sha256'] != self.frozen['runtime_sha256']:
                raise ValueError('Preflight identity changed')
            return True
        cases = [next(s for s in self.jobs if s['pair'] == c['pair'] and s['dataset'] == c['dataset'] and
                      s['subject'] == 0 and s['seed'] == 666 and s['profile'] == f'L{i+1}')
                 for i, c in enumerate(self.cfg['cases'])]
        if not self.batch(cases, 'preflight', smoke=True):
            return False
        test = cases[-1]; original = self.root / 'smoke/preflight' / test['id']
        gpu = json.loads((original / 'progress.json').read_text())['gpu']
        resume = self.root / 'smoke/resume' / test['id']
        if not (resume / 'evaluation.json').exists():
            if not (resume / 'training_state.pt').exists():
                if not self.batch([test], 'preflight', smoke=True, tag='resume', extra=('--stop-after', '1'), preferred_gpu=gpu):
                    return False
            if not self.batch([test], 'preflight', smoke=True, tag='resume', preferred_gpu=gpu):
                return False
        if json.loads((resume / 'evaluation.json').read_text()) != json.loads((original / 'evaluation.json').read_text()):
            raise ValueError('Continuous and resumed local-search smoke results differ')
        for spec in cases:
            identity = json.loads((self.root / 'smoke/preflight' / spec['id'] / 'evaluation.json').read_text())['identity']
            small = spec['pair'].split('_')[1]
            if (identity['small_training']['lr'] != spec['student_lr'] or
                    identity['small_training']['weight_decay'] != self.cfg['student_training'][small]['weight_decay'] * spec['student_wd_scale'] or
                    identity['batch_size'] != spec['batch_size'] or
                    identity['directional_loss_parameters'] != dict(big_DS=spec['alpha_big'], small_DS=spec['alpha'],
                        big_from_small_KL=spec['weight_big'], small_from_big_KL=spec['weight'], temperature=spec['temperature'])):
                raise ValueError('Resolved local-search parameters differ from the manifest')
        write_json(path, dict(status='passed', runtime_sha256=self.frozen['runtime_sha256'], real_cases=5,
            checks=['five native input paths', 'all local override types', 'both detached KL directions',
                    'unchanged teacher parameters and batch', 'independent RNG', 'exact interrupted resume',
                    'smoke uses calibration only and is excluded from formal scores']))
        return True


def worker(args, cfg):
    from experiments.bidir.run_nine_tuning import run
    from experiments.storage import require_external_output
    root, report = roots(cfg); out = require_external_output(args.folder)
    spec = json.loads((out / 'job.json').read_text()); frozen = json.loads((root / 'frozen.json').read_text())
    if fingerprint()[0] != frozen['runtime_sha256'] or spec['frozen_hash'] != digest(frozen):
        raise ValueError('Frozen numerical identity changed')
    if digest({k: v for k, v in spec.items() if k != 'id'}) != spec['id'] or 'reuse' in spec:
        raise ValueError('Invalid training job or attempted retraining of a retained reference')
    if args.stop_after and not args.smoke:
        raise ValueError('Short training is restricted to smoke checks')
    manifest = json.loads(((root / 'final_manifest.json') if spec['phase'] == 'final' else (report / 'manifest.json')).read_text())
    if spec not in manifest['jobs']:
        raise ValueError('Job is outside the frozen manifest')
    if spec['phase'] == 'final' and (spec['selection_hash'] != manifest['selection_hash'] or
                                    digest(manifest['selection']) != manifest['selection_hash']):
        raise ValueError('Final test requires locked validation-only selection')
    if not args.smoke and complete(root, spec):
        return
    with (out / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(spec, cfg, frozen, args.gpu, out, args.smoke, args.stop_after)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--record-successes', action='store_true')
    parser.add_argument('--folder', type=Path); parser.add_argument('--gpu', type=int)
    parser.add_argument('--smoke', action='store_true'); parser.add_argument('--stop-after', type=int)
    parser.add_argument('--resource-marker', default='')
    args = parser.parse_args()
    if args.record_successes:
        print('Preserved recipes:', len(record_successes()['recipes'])); return
    cfg = settings()
    if args.folder:
        if args.gpu is None:
            parser.error('--folder requires --gpu')
        worker(args, cfg); return
    root, report = roots(cfg); root.mkdir(parents=True, exist_ok=True)
    # Reuse the established controller loop in this process only. No frozen source file is edited.
    base.complete = complete; base.fingerprint = fingerprint
    with (root / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest, frozen = prepare(cfg); controller = Controller(cfg, manifest, frozen)
        controller.report_now()
        if args.prepare_only:
            print(json.dumps({k: v for k, v in manifest.items() if k not in ('config', 'jobs')})); return
        base.registry(cfg); atexit.register(base.registry, cfg, True)
        if not controller.preflight():
            return
        if not controller.batch([s for s in controller.jobs if not complete(root, s)], 'search'):
            return
        final = select(cfg, root, controller.jobs, digest(frozen)); path = root / 'final_manifest.json'
        if path.exists() and json.loads(path.read_text()) != final:
            raise ValueError('Locked selection changed')
        write_json(path, final); write_json(report / 'selection.json', final['selection'])
        for spec in final['jobs']:
            if 'reuse' not in spec:
                out = folder(root, spec); out.mkdir(parents=True, exist_ok=True)
                write_json(out / 'job.json', spec)
        if not controller.batch([s for s in final['jobs'] if not complete(root, s)], 'final', final=final['jobs']):
            return
        controller.report_now(); controller.status('completed', {}, [], final['jobs'])


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        if '--folder' not in sys.argv and '--record-successes' not in sys.argv:
            _, report = roots(settings()); path = report / 'controller.json'
            previous = json.loads(path.read_text()) if path.exists() else {}
            write_json(path, {**previous, 'stage': 'error', 'error': f'{type(exc).__name__}: {exc}', 'updated_unix': time.time()})
        raise
