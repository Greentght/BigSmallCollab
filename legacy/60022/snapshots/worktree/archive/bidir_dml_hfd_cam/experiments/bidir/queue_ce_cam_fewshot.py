"""Bounded, resumable dispatcher for the CE+CAM-CE few-shot experiment."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS',
             'BIGSMALLCOLLAB_CPU_THREADS'):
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

import yaml

from experiments.bidir import run_ce_cam_fewshot as worker
from experiments.bidir.gpu_dispatch import settings as resource_settings, snapshot, eligible_gpus, provenance
from experiments.bidir.nine_tuning_protocol import digest, sha, write_json
from experiments.bidir.queue_nine_tuning import RESOURCE_LOCK, MARKER, pid_start, workers
from experiments.storage import require_external_output, require_report_output

ROOT = Path(__file__).resolve().parents[2]
BASELINE_FIELDS = ('source_manifest_sha256', 'train_uid_sha256', 'test_uid_sha256')


def archive_preformal(path, value):
    index = 1
    while path.with_name(f'{path.stem}.preformal_{index:02d}{path.suffix}').exists():
        index += 1
    write_json(path.with_name(f'{path.stem}.preformal_{index:02d}{path.suffix}'), value)


def any_training_started(artifact):
    return any((artifact / name).exists() and any(p.is_file() for p in (artifact / name).rglob('*'))
               for name in ('runs', 'smoke'))


def freeze(cfg, artifact, report):
    baseline_path = ROOT / cfg['baseline_detail']
    if not baseline_path.is_file(): raise FileNotFoundError(baseline_path)
    baseline_rows = {}
    with baseline_path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            key = (row['pair'], row['dataset'], int(row['subject']), int(row['seed']), row['role'])
            baseline_rows[key] = row
    references = {}
    for case in cfg['cases']:
        big, small = case['pair'].split('_')
        for subject in range(case['subjects']):
            for seed in cfg['seeds']:
                roles = {}
                for role, name in (('big', big), ('small', small)):
                    row = baseline_rows[(case['pair'], case['dataset'], subject, seed, role)]
                    source = Path(row['none_source'])
                    if sha(source) != row['none_source_sha256']:
                        raise ValueError(f'CE baseline changed: {source}')
                    doc = json.loads(source.read_text())
                    identity = doc['identity']
                    if identity.get('smoke', False) or identity.get('epochs') != cfg['epochs']:
                        raise ValueError('CE reference must be a complete 100-epoch result')
                    if identity.get('protocol') != 'fewshot_stratified_random_30_70':
                        raise ValueError('CE reference protocol differs from this few-shot experiment')
                    source_runner = ('experiments/bidir/run_mirepnet_fewshot_8_30.py'
                                     if case['pair'] == 'mirepnet_ifnet'
                                     else 'experiments/bidir/run_dml_ds_fewshot_pairs.py')
                    if identity.get('code_sha256', {}).get(source_runner) != sha(ROOT / source_runner):
                        raise ValueError(f'CE initialization runner changed: {source_runner}')
                    if case['pair'] == 'mirepnet_ifnet':
                        expected_kind = 'teacher' if role == 'big' else 'student'
                        if (identity.get('kind') != expected_kind or
                                identity.get('student') != ('ifnet' if role == 'small' else None)):
                            raise ValueError('MIRepNet/IFNet CE reference role mismatch')
                    else:
                        if identity.get('batch_size') != case['batch_size']:
                            raise ValueError('CE batch size differs from the selected CE recipe')
                        config_key = 'big_training' if role == 'big' else 'small_training'
                        expected = case[role]
                        actual = identity[config_key]
                        for field in ('optimizer', 'lr', 'weight_decay'):
                            if actual[field] != expected[field]:
                                raise ValueError(f'{role} CE {field} differs for {case["pair"]}/{case["dataset"]}')
                        if role == 'big' and identity[config_key]['batch_size'] != case['batch_size']:
                            raise ValueError('Big-model CE batch size differs')
                    roles[role] = {
                        'source': str(source), 'sha256': row['none_source_sha256'],
                        'identity': {k: identity[k] for k in BASELINE_FIELDS},
                        'full_identity': identity,
                        'metric': float(row['none_accuracy']),
                        'balanced_accuracy': float(row['none_balanced_accuracy']),
                    }
                if any(roles['big']['identity'][field] != roles['small']['identity'][field]
                       for field in BASELINE_FIELDS):
                    raise ValueError('The two CE references do not use the same trial split/source')
                references[f'{case["pair"]}:{case["dataset"]}:{subject}:{seed}'] = roles
    code_paths = [worker.CONFIG, Path(worker.__file__), Path(__file__), ROOT / 'collab/post_at_pilot.py',
                  ROOT / 'experiments/bidir/run_dml_ds_fewshot_pairs.py',
                  ROOT / 'experiments/bidir/run_mirepnet_fewshot_8_30.py',
                  ROOT / 'experiments/distill/run_fewshot_structure_kd.py',
                  ROOT / 'data/loso_source.py', ROOT / 'data/split.py', ROOT / 'data/preproc.py']
    code_hashes = {str(path.relative_to(ROOT)): sha(path) for path in code_paths}
    frozen = {'config': cfg, 'code_sha256': code_hashes,
              'baseline_csv': str(baseline_path), 'baseline_csv_sha256': sha(baseline_path),
              'baseline_references': references,
              'source_policy': 'verified broadband source; MIRepNet teacher derives 8-30Hz from broadband'}
    path = artifact / 'frozen.json'
    if path.exists():
        old = json.loads(path.read_text())
        if old != frozen:
            if any_training_started(artifact):
                raise ValueError('Frozen CE+CAM identity changed after training started')
            archive_preformal(path, old)
            write_json(path, frozen)
        frozen = old
        if frozen != json.loads(path.read_text()):
            frozen = json.loads(path.read_text())
    else:
        write_json(path, frozen)
    jobs = []
    frozen_hash = digest(frozen)
    for case in cfg['cases']:
        for subject in range(case['subjects']):
            for seed in cfg['seeds']:
                ref = references[f'{case["pair"]}:{case["dataset"]}:{subject}:{seed}']
                job = {'experiment': cfg['experiment_id'], 'frozen_hash': frozen_hash,
                       'pair': case['pair'], 'dataset': case['dataset'], 'subject': subject,
                       'seed': seed, 'epochs': cfg['epochs'], 'batch_size': case['batch_size'],
                       'init_path': case['init_path'], 'big': case['big'], 'small': case['small'],
                       'baseline_refs': {r: {
                           'source': ref[r]['source'], 'sha256': ref[r]['sha256'],
                           'identity': {**{k: ref[r]['full_identity'][k] for k in BASELINE_FIELDS},
                                        **({'initial_hashes': ref[r]['full_identity']['initial_hashes']}
                                           if 'initial_hashes' in ref[r]['full_identity'] else {})},
                       } for r in ('big', 'small')}}
                job['id'] = digest(job)
                jobs.append(job)
    if len(jobs) != 132 or len({j['id'] for j in jobs}) != 132:
        raise ValueError('Expected 132 unique CE+CAM pair/subject/seed jobs')
    manifest = {'config': cfg, 'jobs': jobs, 'total_units': 132, 'epochs_per_unit': 100,
                'methods': ['CE+CAM-CE'], 'reused_baselines': ['CE'],
                'not_included': ['DS-CE', 'bidirectional KL', 'AT', 'CAM map alignment']}
    manifest_path = report / 'manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        if any_training_started(artifact):
            raise ValueError('Report manifest differs after formal training started')
        archive_preformal(manifest_path, json.loads(manifest_path.read_text()))
    write_json(manifest_path, manifest)
    write_json(report / 'resource_policy.json', provenance(resource_settings()))
    return frozen, jobs, manifest


def job_folder(root, spec):
    return root / 'runs' / spec['pair'] / spec['dataset'] / f'subject_{spec["subject"]}' / f'seed_{spec["seed"]}'


def complete(root, spec):
    folder = job_folder(root, spec)
    marker, evaluation, predictions = folder / 'completion.json', folder / 'evaluation.json', folder / 'predictions.npz'
    if not marker.exists(): return False
    record = json.loads(marker.read_text())
    if record != {'job_id': spec['id'], 'evaluation_sha256': sha(evaluation),
                  'predictions_sha256': sha(predictions)}:
        raise ValueError(f'Completion identity mismatch: {folder}')
    result = json.loads(evaluation.read_text())
    if result['job'] != spec or result['epochs'] != 100 or result['identity']['smoke']:
        raise ValueError(f'Completed run protocol mismatch: {folder}')
    return True


class Controller:
    def __init__(self, cfg, artifact, report, jobs):
        self.cfg, self.root, self.report, self.jobs = cfg, artifact, report, jobs
        self.failures = []
        self.retries = {}

    def status(self, stage, active):
        finished = sum(complete(self.root, job) for job in self.jobs)
        write_json(self.report / 'controller.json', {
            'stage': stage, 'completed': finished, 'total': len(self.jobs),
            'active': list(active.values()), 'failures': self.failures,
            'epochs': 100, 'seeds': self.cfg['seeds'], 'updated_unix': time.time(),
        })

    def spawn(self, spec, folder, smoke=False):
        folder.mkdir(parents=True, exist_ok=True)
        write_json(folder / 'job.json', spec)
        policy = resource_settings()
        with RESOURCE_LOCK.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            active = workers()
            local = sum(w['folder'].startswith(str(self.root) + '/') for w in active.values())
            if len(active) >= policy['shared_workers_limit'] or local >= self.cfg['workers']:
                return None
            records = snapshot()
            choices = eligible_gpus(records, active, policy)
            write_json(self.report / 'dispatch_snapshot.json', {
                'updated_unix': time.time(), 'shared_workers': len(active),
                'records': records, 'eligible_gpus': [r['gpu'] for r in choices],
            })
            if not choices: return None
            choice = choices[0]
            command = [sys.executable, '-u', '-B', '-m', 'experiments.bidir.run_ce_cam_fewshot',
                       '--folder', str(folder), '--gpu', str(choice['gpu']), '--resource-marker', MARKER]
            if smoke: command.append('--smoke')
            dispatch = {'updated_unix': time.time(), 'gpu': choice['gpu'],
                        'utilization_percent': choice['utilization_percent'],
                        'processes': choice['processes'], 'free_mb': choice['free_mb'],
                        'reason': choice['reason'], 'job_id': spec['id'], 'smoke': smoke,
                        'cpu_threads_per_worker': 1, 'num_workers': 0}
            write_json(folder / 'dispatch.json', dispatch)
            event_path = self.report / 'dispatch_events.csv'
            has_header = event_path.exists() and event_path.stat().st_size > 0
            with event_path.open('a', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(dispatch))
                if not has_header: writer.writeheader()
                writer.writerow(dispatch)
            log = (folder / 'worker.log').open('a')
            process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            log.close()
            fcntl.flock(lock, fcntl.LOCK_UN)
        print(f'dispatch CE+CAM {spec["pair"]} {spec["dataset"]} '
              f'subject={spec["subject"]} seed={spec["seed"]} gpu={choice["gpu"]} smoke={smoke}',
              flush=True)
        return process, {'pid': process.pid, 'start': pid_start(process.pid),
                         'gpu': choice['gpu'], 'folder': str(folder), 'job': spec, 'smoke': smoke}

    def batch(self, specs, stage, smoke=False):
        pending = list(specs)
        active = {}
        completed_smoke = set()
        while pending or active:
            for pid, (process, record) in list(active.items()):
                code = process.poll()
                if code is None: continue
                del active[pid]
                folder = Path(record['folder'])
                eval_exists = (folder / 'evaluation.json').exists()
                if code == 0 and eval_exists:
                    if smoke: completed_smoke.add(record['job']['id'])
                else:
                    failure = {'job': record['job']['id'], 'returncode': code,
                               'log': str(folder / 'worker.log'), 'smoke': smoke}
                    self.failures.append(failure)
                    count = self.retries.get(record['job']['id'], 0)
                    if count < 2:
                        self.retries[record['job']['id']] = count + 1
                        pending.append(record['job'])
                    else:
                        safe_active = {active_pid: active_record
                                       for active_pid, (_, active_record) in active.items()}
                        self.status(stage + '_error', safe_active)
                        return False
            while pending and len(active) < self.cfg['workers']:
                spec = pending[0]
                folder = (self.root / 'smoke' / spec['id']) if smoke else job_folder(self.root, spec)
                launched = self.spawn(spec, folder, smoke)
                if launched is None: break
                pending.pop(0)
                process, record = launched
                active[process.pid] = (process, record)
            self.status(stage, {pid: record for pid, (_, record) in active.items()})
            if pending or active:
                time.sleep(10)
        if smoke:
            expected = {s['id'] for s in specs}
            if completed_smoke != expected:
                return False
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    cfg = worker.settings()
    artifact, report = worker.output_roots(cfg)
    artifact.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    frozen, jobs, manifest = freeze(cfg, artifact, report)
    controller = Controller(cfg, artifact, report, jobs)
    controller.status('prepared', {})
    if args.prepare_only:
        print(json.dumps({'total_units': 132, 'epochs': 100, 'smoke_required': True}))
        return
    with (artifact / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        smoke_jobs = [next(j for j in jobs if j['pair'] == case['pair'] and
                           j['dataset'] == case['dataset']) for case in cfg['cases']]
        missing_smokes = []
        for spec in smoke_jobs:
            smoke_result = artifact / 'smoke' / spec['id'] / 'evaluation.json'
            if not smoke_result.exists():
                missing_smokes.append(spec)
                continue
            doc = json.loads(smoke_result.read_text())
            if doc['identity']['smoke'] is not True or doc['epochs'] != 2:
                raise ValueError('Retained smoke run identity mismatch')
        if missing_smokes and not controller.batch(missing_smokes, 'smoke_preflight', smoke=True):
            raise RuntimeError('CAM smoke preflight failed; formal jobs were not started')
        if not controller.batch([j for j in jobs if not complete(artifact, j)], 'formal_training'):
            raise RuntimeError('One or more formal jobs failed after retry')
        controller.status('complete', {})
    print(json.dumps({'stage': 'complete', 'total_units': 132, 'artifact_root': str(artifact)}))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        try:
            cfg = worker.settings()
            _, report = worker.output_roots(cfg)
            old_path = report / 'controller.json'
            old = json.loads(old_path.read_text()) if old_path.exists() else {}
            write_json(old_path, {**old, 'stage': 'error',
                                  'error': f'{type(exc).__name__}: {exc}', 'updated_unix': time.time()})
        except Exception:
            pass
        raise
