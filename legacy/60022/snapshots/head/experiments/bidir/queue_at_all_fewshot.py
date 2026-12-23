"""Fixed-scope AT expansion; reuse baselines and 54 AT results, no tuning search."""
from __future__ import annotations

import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import subprocess
import sys
import time

import config
from experiments.bidir.at_all_protocol import ROOT, actual_training, complete, digest, fingerprint, roots, settings, sha, write_json
from experiments.bidir.dispatch_hfd_shared import suitable_gpus
from experiments.distill.queue import QueueStore, file_lock, process_identity, query_gpus, validated_root


def prepare(cfg):
    artifact, report = roots(cfg); artifact.mkdir(parents=True, exist_ok=True); report.mkdir(parents=True, exist_ok=True)
    with (ROOT / 'results/joint_fewshot_100epoch_v1/100epoch_subject_seed_results.csv').open(encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    lookup = {}
    for r in rows:
        key = (r['family'], r['dataset'], r['pair'], r['model'], r['method'], int(r['subject']), int(r['seed']))
        if key in lookup: raise ValueError('Duplicate retained baseline fold')
        lookup[key] = r
    def get(family, dataset, pair, model, method, subject, seed):
        row = lookup[family, dataset, pair, model, method, subject, seed]
        if int(row['epochs']) != 100 or sha(row['source']) != row['source_sha256']: raise ValueError('Unverified retained source')
        return row['source']
    jobs = []
    for big in cfg['teachers']:
        for small in cfg['students']:
            pair = big + '_' + small
            for dataset, subjects in cfg['datasets'].items():
                for subject in range(subjects):
                    for seed in cfg['seeds']:
                        family = 'dml_ds_mirepnet_fewshot_8_30_v1' if big == 'mirepnet' else (
                            ('dcm_fewshot_0014_v1' if dataset == 'BNCI2014001-4' else 'dcm_fewshot_all_v1')
                            if pair == 'neurogpt_eegnet' else 'dml_ds_fewshot_pairs_v1')
                        baseline = get(family, dataset, pair, small, 'dml_ds', subject, seed)
                        ce_small = get(family, dataset, pair, small, 'student' if big == 'mirepnet' else 'none', subject, seed)
                        ce_big = get(family, dataset, 'mirepnet' if big == 'mirepnet' else pair, big,
                                     'teacher' if big == 'mirepnet' else 'none', subject, seed)
                        output = artifact / 'runs' / dataset / pair / f'subject_{subject}' / f'seed_{seed}'
                        job = {'pair': pair, 'dataset': dataset, 'subject': subject, 'seed': seed,
                               'epochs': 100, 'at_weight': 1., 'baseline': baseline, 'baseline_sha256': sha(baseline),
                               'baseline_predictions_sha256': sha(Path(baseline).parent / 'predictions.npz'),
                               'ce_small': ce_small, 'ce_big': ce_big,
                               'ce_small_sha256': sha(ce_small), 'ce_big_sha256': sha(ce_big), 'output': str(output),
                               'input_profile': cfg['mirepnet_input'] if big == 'mirepnet' else 'matched_native_100epoch'}
                        if big != 'mirepnet':
                            hfd = 'dml_ds_cross_hfd_fewshot_004_v1' if pair == 'cbramod_eegnet' and dataset == 'BNCI2014004' else 'dml_ds_cross_hfd_fewshot_all_v1'
                            initial = get(hfd, dataset, pair, small, 'dml_ds_cross_hfd', subject, seed)
                            job.update(initial_reference=initial, initial_reference_sha256=sha(initial))
                        if pair == 'cbramod_eegnet' and dataset in cfg['reuse_completed_cbramod_eegnet']:
                            reuse = get('dml_ds_cross_domain_features_fewshot_v1', dataset, pair, small, 'at', subject, seed)
                            doc = json.loads(Path(reuse).read_text())
                            if doc['identity']['feature_weight'] != 1. or doc['identity']['baseline']['result_sha256'] != job['baseline_sha256']:
                                raise ValueError('Existing AT recipe does not match')
                            job.update(reuse_result=reuse, reuse_sha256=sha(reuse), reuse_predictions_sha256=sha(Path(reuse).parent / 'predictions.npz'))
                        job['id'] = digest(job); jobs.append(job)
    # Expose each new architecture early, then finish complete pair/task groups.
    jobs.sort(key=lambda j: (j['subject'] != 0 or j['seed'] != 666,
                            j['dataset'] not in ('BNCI2014004', 'BNCI2014001'), j['pair'], j['dataset'], j['subject'], j['seed']))
    manifest = {'config': cfg, 'jobs': jobs, 'total_units': len(jobs),
                'reuse_units': sum(bool(j.get('reuse_result')) for j in jobs),
                'new_units': sum(not j.get('reuse_result') for j in jobs), 'no_additional_search': True}
    path = report / 'manifest.json'
    if path.exists() and json.loads(path.read_text()) != manifest: raise ValueError('AT manifest changed')
    write_json(path, manifest)
    runtime, files = fingerprint(); frozen_path = artifact / 'frozen.json'
    if frozen_path.exists():
        frozen = json.loads(frozen_path.read_text())
        if (frozen['runtime_sha256'] != runtime or frozen['config'] != cfg or
                frozen['manifest_sha256'] != sha(report / 'manifest.json')):
            raise ValueError('Frozen AT implementation or manifest changed')
    else:
        weights = {}
        for big in cfg['teachers']:
            path = Path(config.weight_path(big)); stat = path.stat()
            weights[big] = {'path': str(path), 'sha256': sha(path), 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
        frozen = {'runtime_sha256': runtime, 'code_sha256': files, 'config': cfg, 'weights': weights,
                  'manifest_sha256': sha(report / 'manifest.json')}
        write_json(frozen_path, frozen)
    for job in jobs: write_json(artifact / 'jobs' / (job['id'] + '.json'), job)
    return manifest, frozen


def smoke_cases(jobs):
    selected = [j for j in jobs if j['subject'] == 0 and j['seed'] == 666 and j['dataset'] in ('BNCI2014004', 'BNCI2014001-4')]
    selected.append(next(j for j in jobs if j['pair'] == 'cbramod_eegnet' and j['dataset'] == 'BNCI2014001' and j['subject'] == 0 and j['seed'] == 666))
    return selected


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--prepare-only', action='store_true')
    args = p.parse_args(); cfg = settings(); artifact, report = roots(cfg)
    artifact.mkdir(parents=True, exist_ok=True)
    with file_lock(artifact / 'controller.lock', blocking=False) as lock:
        manifest, frozen = prepare(cfg); jobs = manifest['jobs']; shared = QueueStore(validated_root())
        if args.prepare_only:
            print(json.dumps({k: manifest[k] for k in ('total_units', 'new_units', 'reuse_units')})); return
        def status(stage, done, active, failures):
            write_json(report / 'controller.json', {'stage': stage, 'total_units': len(jobs),
                'completed': len(done), 'reused': manifest['reuse_units'], 'new_units': manifest['new_units'],
                'workers_limit': cfg['workers'], 'all_epochs': 100, 'controller': process_identity(),
                'active': list(active.values()), 'failures': failures, 'updated_unix': time.time(),
                'runtime_sha256': frozen['runtime_sha256'], 'no_additional_search': True})
        def run_batch(batch, smoke=False, tag='preflight', extra=(), preferred_gpu=None):
            pending = list(batch); active, processes, failures = {}, {}, []; attempts = Counter(); blocked_gpu = {}
            done = set(); last_check = time.monotonic(); last_report = time.monotonic()
            while pending or processes:
                for key, process in list(processes.items()):
                    code = process.poll()
                    if code is None: continue
                    info = active.pop(key); del processes[key]; job = info.pop('job')
                    success = (artifact / 'smoke' / tag / job['dataset'] / job['pair'] / 'evaluation.json').exists() if smoke else complete(job)
                    if code == 0 and success: done.add(job['id'])
                    else:
                        text = Path(info['log']).read_text(errors='replace').rsplit('Traceback', 1)[-1]
                        oom = 'out of memory' in text.lower()
                        if attempts[key] < (6 if oom else 2):
                            if oom: blocked_gpu[job['id'], info['gpu']] = time.time() + 180
                            pending.append(job)
                        else: failures.append({**info, 'exit_code': code, 'job_id': job['id']})
                if time.monotonic() - last_check > 30:
                    if (fingerprint()[0] != frozen['runtime_sha256'] or
                            sha(report / 'manifest.json') != frozen['manifest_sha256']):
                        raise ValueError('AT numerical code or manifest changed')
                    last_check = time.monotonic()
                if (artifact / 'stop').exists():
                    if not processes:
                        status('stopped', {j['id'] for j in jobs if complete(j)}, {}, failures)
                        return False
                else:
                    with shared.lock():
                        try: devices = query_gpus()
                        except (RuntimeError, subprocess.SubprocessError) as exc:
                            print('Waiting for GPU query:', exc, flush=True); devices = {}
                        states = shared.states()
                        while pending and len(active) < cfg['workers']:
                            candidates = suitable_gpus(devices, states + list(active.values()), cfg['gpu_process_limit'], cfg['min_free_gpu_mb'])
                            choice = next(((i, c) for i, job in enumerate(pending) for c in candidates
                                           if blocked_gpu.get((job['id'], c[2]), 0) <= time.time()
                                           and (preferred_gpu is None or c[2] == preferred_gpu)), None)
                            if choice is None: break
                            index, (_, _, gpu, uuid) = choice; job = pending.pop(index)
                            folder = artifact / 'smoke' / tag / job['dataset'] / job['pair'] if smoke else Path(job['output'])
                            folder.mkdir(parents=True, exist_ok=True)
                            command = [sys.executable, '-u', '-B', '-m', 'experiments.bidir.run_at_all_fewshot',
                                       '--job', str(artifact / 'jobs' / (job['id'] + '.json')), '--gpu', str(gpu)]
                            if smoke: command += ['--smoke', '--smoke-tag', tag, *extra]
                            with (folder / 'worker.log').open('a') as log:
                                process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
                            key = job['id']; attempts[key] += 1; processes[key] = process
                            active[key] = {'job': job, 'pair': job['pair'], 'dataset': job['dataset'], 'subject': job['subject'],
                                'seed': job['seed'], 'gpu': gpu, 'gpu_uuid': uuid, 'status': 'running',
                                'worker': process_identity(process.pid), 'log': str(folder / 'worker.log')}
                            print('Start AT', 'smoke' if smoke else '100epoch', job['pair'], job['dataset'], job['subject'], job['seed'], 'gpu', gpu, flush=True)
                completed = {j['id'] for j in jobs if complete(j)}
                status('preflight' if smoke else 'training', completed, active, failures)
                if not smoke and time.monotonic() - last_report > 300:
                    subprocess.run([sys.executable, '-B', '-m', 'experiments.bidir.report_at_all_fewshot'], cwd=ROOT, check=True); last_report = time.monotonic()
                if pending or processes: time.sleep(5)
            if failures: raise RuntimeError(f'AT failures: {failures}')
            return True
        marker = report / 'preflight.json'
        if not marker.exists():
            cases = smoke_cases(jobs)
            if not run_batch(cases, smoke=True): return
            compatibility = cases[-1]
            first = artifact / 'smoke/preflight' / compatibility['dataset'] / compatibility['pair']
            same_gpu = json.loads((first / 'progress.json').read_text())['gpu']
            if not run_batch([compatibility], smoke=True, tag='reference', extra=('--reference-cbramod-eegnet',), preferred_gpu=same_gpu): return
            second = artifact / 'smoke/reference' / compatibility['dataset'] / compatibility['pair']
            a, b = [json.loads((x / 'evaluation.json').read_text()) for x in (first, second)]
            if a['model_sha256'] != b['model_sha256'] or a['head_sha256'] != b['head_sha256']:
                raise RuntimeError('AT generalization changed the original CBraMod–EEGNet smoke trajectory')
            # Same two-epoch run interrupted after epoch one, using its retained state.
            # This is a separate diagnostic output and never enters formal scores.
            job = compatibility; folder = artifact / 'smoke/resume' / job['dataset'] / job['pair']; folder.mkdir(parents=True, exist_ok=True)
            while True:
                devices = suitable_gpus(query_gpus(), [], cfg['gpu_process_limit'], cfg['min_free_gpu_mb'])
                devices = [d for d in devices if d[2] == same_gpu]
                if devices: break
                time.sleep(5)
            for stop in (True, False):
                command = [sys.executable, '-u', '-B', '-m', 'experiments.bidir.run_at_all_fewshot', '--job',
                    str(artifact / 'jobs' / (job['id'] + '.json')), '--gpu', str(devices[0][2]), '--smoke', '--smoke-tag', 'resume']
                if stop: command += ['--stop-after', '1']
                with (folder / 'worker.log').open('a') as log: subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            resumed = json.loads((folder / 'evaluation.json').read_text())
            if resumed != a: raise RuntimeError('Interrupted AT resume differs from uninterrupted training')
            write_json(marker, {'status': 'passed', 'runtime_sha256': frozen['runtime_sha256'],
                'cases': len(cases), 'checks': ['six-architecture shapes', 'both detached gradient directions',
                    'original CBraMod–EEGNet exact model/head trajectory', 'exact interrupted resume', 'calibration-only smoke evaluation']})
        elif json.loads(marker.read_text())['runtime_sha256'] != frozen['runtime_sha256']:
            raise ValueError('Preflight numerical identity changed')
        todo = [j for j in jobs if not complete(j)]
        if not run_batch(todo): return
        subprocess.run([sys.executable, '-B', '-m', 'experiments.bidir.report_at_all_fewshot'], cwd=ROOT, check=True)
        status('completed', {j['id'] for j in jobs if complete(j)}, {}, [])


if __name__ == '__main__':
    try: main()
    except Exception as exc:
        cfg = settings(); _, report = roots(cfg); path = report / 'controller.json'
        state = json.loads(path.read_text()) if path.exists() else {}
        state.update(stage='error', error=f'{type(exc).__name__}: {exc}', updated_unix=time.time())
        write_json(path, state)
        raise
