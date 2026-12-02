"""Prepare or explicitly execute fixed-scope LOSO cells using memory-first GPUs.

Default: write a reviewable task manifest only. --execute first runs source-only
smokes, then the requested formal folds/seeds; no unrelated jobs are modified.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from experiments.bidir import run_dml_ds_pairs_loso as runner
from experiments.distill.queue import QueueStore, process_identity, process_alive, query_gpus
from experiments.storage import PROJECT_ROOT, require_external_output


def prepare(cfg, spec, folds=None, seeds=None):
    folds = cfg['folds'] if folds is None else folds
    seeds = cfg['seeds'] if seeds is None else seeds
    if (not folds or not seeds or len(set(folds)) != len(folds) or len(set(seeds)) != len(seeds)
            or not set(folds) <= set(cfg['folds']) or not set(seeds) <= set(cfg['seeds'])):
        raise ValueError('Requested folds/seeds must be unique subsets of the frozen scope')
    jobs = [{'condition': c, 'fold': f, 'seed': s}
            for s in seeds for f in folds for c in cfg['conditions']]
    manifest = {'spec_sha256': spec['sha256'], 'formal_jobs': jobs,
                'requested_units': len(jobs), 'full_scope_units': len(cfg['conditions']) * 27,
                'gpu_policy': cfg['scheduling'], 'execution_requires_explicit_flag': True}
    root = Path(cfg['report_root'])
    frozen = root / 'config_resolved.json'
    if frozen.exists() and json.loads(frozen.read_text()) != spec:
        raise ValueError('Existing experiment has different provenance; use a new experiment directory')
    runner.write_json(frozen, spec)
    # Different requested phases have separate manifests; full scope remains fixed.
    runner.write_json(root / f"manifest_{runner.digest(jobs)[:12]}.json", manifest)
    return manifest


def choose_gpu(devices, reservations, min_free_mb):
    """Free VRAM decides eligibility; utilization and process count never veto it."""
    choices = []
    for gpu, info in devices.items():
        free = info['total_mb'] - info['used_mb']
        for state in reservations:
            if state.get('gpu') != gpu or state.get('status') not in ('starting', 'running'):
                continue
            process = state.get('child') or state.get('worker') or {}
            if not process_alive(process):
                continue
            if process.get('pid') not in info['pids']:
                # GPU allocations are not visible during interpreter/cache startup.
                free -= min_free_mb
        if free >= min_free_mb:
            choices.append((free, -len(info['pids']), gpu))
    return max(choices)[2] if choices else None


class AdoptedWorker:
    """Track an owned child left running by an interrupted controller."""
    def __init__(self, identity, cfg, spec, job, smoke, stop):
        self.identity, self.cfg, self.spec = identity, cfg, spec
        self.job, self.smoke, self.stop = job, smoke, stop

    def poll(self):
        if process_alive(self.identity): return None
        if runner.read_completed(self.cfg, self.spec, **self.job, smoke=self.smoke) is not None: return 0
        return 75 if self.stop.exists() else 1


def dispatch(cfg, spec, jobs, gpus, *, smoke=False):
    pending = list(jobs); active = {}; stopped = False; failures = []
    shared = QueueStore()
    root = Path(cfg['report_root'])
    stop = root / 'stop'
    for job in list(pending):
        artifact, report = runner.cell_paths(cfg, **job, smoke=smoke)
        assignment = report / 'gpu_assignment.json'
        if not assignment.is_file(): continue
        saved = json.loads(assignment.read_text())
        if saved['spec_sha256'] != spec['sha256']:
            raise ValueError('Existing GPU assignment has different provenance')
        if process_alive(saved['worker']):
            active[saved['worker']['pid']] = {
                'process': AdoptedWorker(saved['worker'], cfg, spec, job, smoke, stop),
                'stream': None, 'job': job, 'log': saved.get('log', str(artifact / 'worker.log')),
                'reservation': {'status': 'running', 'gpu': saved['gpu'], 'worker': saved['worker']}}
            pending.remove(job)
    while pending or active:
        for pid, item in list(active.items()):
            code = item['process'].poll()
            if code is None: continue
            if item['stream'] is not None: item['stream'].close()
            del active[pid]
            if code == 75:
                stopped = True
            elif code != 0:
                # Let the controller reap its other children, then report failure.
                item['failure'] = f"Runner exited {code}; inspect {item['log']}"
                failures.append(item['failure'])
            else:
                job = item['job']
                if runner.read_completed(cfg, spec, **job, smoke=smoke) is None:
                    failures.append(f'Missing completion: {job}')
        if stop.exists() or failures or stopped:
            pending.clear()
            if not active: break
        else:
            while pending and len(active) < cfg['scheduling']['workers']:
                job = pending[0]
                if runner.read_completed(cfg, spec, **job, smoke=smoke) is not None:
                    pending.pop(0); continue
                # Coordinate reservations with the shared queue's dispatch lock.
                with shared.lock():
                    all_devices = query_gpus()
                    if set(gpus) - set(all_devices):
                        raise ValueError(f'Requested GPU IDs are unavailable: {set(gpus) - set(all_devices)}')
                    devices = {i: d for i, d in all_devices.items() if i in gpus}
                    reservations = shared.states() + [v['reservation'] for v in active.values()]
                    gpu = choose_gpu(devices, reservations, cfg['scheduling']['min_free_gpu_mb'])
                    if gpu is None: break
                    artifact, report = runner.cell_paths(cfg, **job, smoke=smoke)
                    report.mkdir(parents=True, exist_ok=True)
                    log = require_external_output(artifact / 'worker.log')
                    log.parent.mkdir(parents=True, exist_ok=True)
                    command = [sys.executable, '-u', '-B', '-m', 'experiments.bidir.run_dml_ds_pairs_loso',
                               '--config', cfg['_config_path'], '--pair', cfg['pair'], '--execute', '--gpu', '0',
                               '--condition', job['condition'], '--fold', str(job['fold']),
                               '--seed', str(job['seed']), '--expected-spec', spec['sha256'],
                               '--stop-file', str(stop)]
                    if smoke: command.append('--smoke')
                    stream = log.open('a')
                    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[gpu]['uuid'])
                    try:
                        process = subprocess.Popen(command, cwd=PROJECT_ROOT, stdout=stream,
                                                   stderr=subprocess.STDOUT, env=environment)
                    except Exception:
                        stream.close(); raise
                    active[process.pid] = {'process': process, 'stream': stream, 'job': job, 'log': str(log),
                        'reservation': {'status': 'running', 'gpu': gpu, 'worker': process_identity(process.pid)}}
                    runner.write_json(report / 'gpu_assignment.json', {
                        'policy': 'memory_first', 'gpu': gpu, 'gpu_uuid': devices[gpu]['uuid'],
                        'free_mb_at_launch': devices[gpu]['total_mb'] - devices[gpu]['used_mb'],
                        'existing_compute_pids': sorted(devices[gpu]['pids']),
                        'controller': process_identity(), 'worker': process_identity(process.pid),
                        'spec_sha256': spec['sha256'], 'log': str(log)})
                    pending.pop(0)
                    print(f'Start {job} smoke={smoke} GPU={gpu}', flush=True)
        runner.write_json(root / 'controller.json', {
            'status': 'stopping' if stop.exists() or failures or stopped else 'running',
            'smoke': smoke, 'pending': len(pending), 'active': [v['reservation'] for v in active.values()],
            'failures': failures, 'controller': process_identity(), 'spec_sha256': spec['sha256']})
        if pending or active: time.sleep(cfg['scheduling']['poll_seconds'])
    if failures: raise RuntimeError('; '.join(failures))
    return not (stop.exists() or stopped)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=runner.DEFAULT_CONFIG)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--pairs', choices=runner.PAIRS, nargs='+')
    parser.add_argument('--folds', type=int, nargs='+')
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--gpus', type=int, nargs='+')
    args = parser.parse_args(argv)
    if args.execute and (not args.gpus or len(set(args.gpus)) != len(args.gpus) or min(args.gpus) < 0):
        parser.error('--execute requires explicit unique --gpus')
    pairs = args.pairs or list(runner.PAIRS)
    if len(set(pairs)) != len(pairs): parser.error('Duplicate pairs')
    # Resolve every requested scope before producing manifests or starting jobs.
    scopes = {}
    for pair in pairs:
        cfg = runner.read_config(args.config, pair)
        scopes[pair] = (cfg, runner.resolved_spec(cfg))
    for pair in pairs:
        cfg, spec = scopes[pair]
        with runner.run_lock(Path(cfg['report_root']) / 'controller.lock'):
            manifest = prepare(cfg, spec, args.folds, args.seeds)
            print(json.dumps(manifest, indent=2), flush=True)
            if not args.execute: continue
            smokes = [{'condition': c, 'fold': 0, 'seed': 666} for c in cfg['conditions']]
            if not dispatch(cfg, spec, smokes, args.gpus, smoke=True): return
            if not dispatch(cfg, spec, manifest['formal_jobs'], args.gpus): return
            from experiments.bidir.summarize_dml_ds_pairs_loso import export
            status = export(cfg, spec)
            runner.write_json(Path(cfg['report_root']) / 'controller.json',
                              {'status': 'completed_requested_phase', 'spec_sha256': spec['sha256'], **status})


if __name__ == '__main__':
    main()
