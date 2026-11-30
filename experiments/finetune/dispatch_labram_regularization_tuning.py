"""Screen LaBraM regularization with a fixed classifier type and 20 epochs."""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = '1'

import argparse
import csv
import fcntl
import json
from pathlib import Path
import signal
import subprocess
import sys
import time
from experiments.finetune.tune_labram_regularization import (
    COUNTS, spec, implementation, root_for, cell_path, validate_completed,
    choose, file_hash, digest_json, write_json)
from experiments.finetune.dispatch_labram_broadband_fewshot import gpu_uuids, DATA_MANIFESTS
from experiments.storage import PROJECT_ROOT, REPORTS_ROOT, require_report_output
import config


def campaign_identity():
    cfg = spec()
    return dict(implementation=implementation(), spec=cfg,
                pretrained_sha256=file_hash(config.weight_path('labram')),
                source_manifest_sha256={ds: file_hash(DATA_MANIFESTS[ds]) for ds in cfg['datasets']})


def atomic_csv(path, rows):
    path = require_report_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def tasks(mode, campaign):
    cfg = campaign['spec']
    rates = list(cfg['candidates']) if mode == 'search' else [None]
    seeds = cfg['selection_seeds'] if mode == 'search' else cfg['evaluation_seeds']
    return [(mode, ds, subject, seed, rate) for ds in cfg['datasets'] for seed in seeds
            for rate in rates for subject in range(COUNTS[ds])]


def checked(run_id, task, campaign):
    mode, ds, subject, seed, rate = task
    record = validate_completed(cell_path(run_id, *task), campaign)
    if record:
        ident = record['identity']
        if ((ident['mode'], ident['dataset'], ident['subject'], ident['seed']) != (mode, ds, subject, seed)
                or (mode == 'search' and ident['candidate'] != rate)
                or ident['campaign_sha256'] != digest_json(campaign)):
            raise ValueError('completed result does not match task')
    return record


def select_all(run_id, campaign):
    cfg = campaign['spec']
    selection = dict(campaign_sha256=digest_json(campaign), datasets={})
    rows = []
    for ds in cfg['datasets']:
        selection['datasets'][ds] = {}
        for seed in cfg['selection_seeds']:
            records = {lr: [checked(run_id, ('search', ds, subject, seed, lr), campaign)
                            for subject in range(COUNTS[ds])] for lr in list(cfg['candidates'])}
            if not all(all(items) for items in records.values()):
                raise ValueError('cannot select from incomplete validation results')
            winner = dict(choose(records), epochs=cfg['epochs'], lr=cfg['lr'])
            winner.update(cfg['candidates'][winner['candidate']])
            selection['datasets'][ds][str(seed)] = winner
            rows.append(dict(dataset=ds, seed=seed, **winner))
    write_json(root_for(run_id) / 'selection.json', selection)
    report = REPORTS_ROOT / 'fewshot/labram_regularization_tuning' / run_id
    write_json(require_report_output(report / 'selection.json'), selection)
    atomic_csv(report / 'selection.csv', rows)
    return selection


def summarize(run_id, campaign):
    cfg = campaign['spec']
    rows = []
    for ds in cfg['datasets']:
        means = []
        completed = 0
        row = dict(dataset=ds, model='labram', protocol=cfg['protocol'],
                   method='nested_support_validation_fixed_head_regularization', expected_cells=COUNTS[ds]*len(cfg['evaluation_seeds']))
        for seed in cfg['evaluation_seeds']:
            records = [checked(run_id, ('refit', ds, s, seed, None), campaign) for s in range(COUNTS[ds])]
            completed += sum(r is not None for r in records)
            value = sum(r['accuracy_pct'] for r in records)/len(records) if all(records) else None
            row[f'accuracy_pct_seed_{seed}'] = '' if value is None else value
            means.append(value)
        row.update(completed_cells=completed, complete=all(x is not None for x in means),
                   accuracy_pct=sum(means)/len(means) if all(x is not None for x in means) else '')
        rows.append(row)
    atomic_csv(REPORTS_ROOT / 'fewshot/labram_regularization_tuning' / run_id / 'summary.csv', rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id', required=True)
    p.add_argument('--gpus', nargs='+', type=int, default=[3,4])
    p.add_argument('--min-free-mb', type=int, default=5000)
    p.add_argument('--poll-seconds', type=float, default=10)
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--report-only', action='store_true')
    args = p.parse_args()
    if Path(args.run_id).name != args.run_id or not args.run_id or len(args.gpus) != len(set(args.gpus)):
        raise ValueError('invalid run ID/GPU list')
    controller = root_for(args.run_id) / 'controller'
    controller.mkdir(parents=True, exist_ok=True)
    manager_lock = (controller / 'manager.lock').open('a+')
    fcntl.flock(manager_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    campaign = campaign_identity()
    manifest = controller / 'campaign.json'
    if manifest.exists() and json.loads(manifest.read_text()) != campaign:
        raise ValueError('campaign code, input or configuration changed')
    if not manifest.exists():
        write_json(manifest, campaign)
    if args.prepare_only:
        print(json.dumps({'search_tasks': len(tasks('search', campaign)), 'refit_tasks': len(tasks('refit', campaign))}))
        return 0
    if args.report_only:
        summarize(args.run_id, campaign)
        return 0
    stopping = False
    def request_stop(*_):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    running, failed = {}, None
    for mode in ('search', 'refit'):
        if mode == 'refit':
            select_all(args.run_id, campaign)
        all_tasks = tasks(mode, campaign)
        while True:
            for gpu, job in list(running.items()):
                code = job['process'].poll()
                if code is None:
                    continue
                job['log'].close()
                job['gpu_lock'].close()
                del running[gpu]
                if code != 0 or checked(args.run_id, job['task'], campaign) is None:
                    failed = dict(task=job['task'], exit_code=code, log=str(job['log_path']))
            done = {task for task in all_tasks if checked(args.run_id, task, campaign)}
            active = {job['task'] for job in running.values()}
            missing = [task for task in all_tasks if task not in done and task not in active]
            write_json(controller / 'status.json', dict(stage=mode, completed=len(done), total=len(all_tasks),
                pending=len(missing), stopping=stopping, failure=failed,
                running=[dict(gpu=gpu, task=job['task'], pid=job['process'].pid) for gpu,job in running.items()]))
            if mode == 'refit':
                summarize(args.run_id, campaign)
            if failed or stopping:
                if not running:
                    return 1 if failed else 75
            elif len(done) == len(all_tasks) and not running:
                print(f'[completed] stage={mode}', flush=True)
                break
            else:
                available = gpu_uuids(args.gpus, args.min_free_mb)
                for gpu in args.gpus:
                    if gpu in running or gpu not in available or not missing:
                        continue
                    gpu_lock = (controller / f'gpu{gpu}.lock').open('a+')
                    try:
                        fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        gpu_lock.close()
                        continue
                    if campaign_identity() != campaign:
                        raise ValueError('implementation, source or pretrained weights changed')
                    task = missing.pop(0)
                    _, ds, subject, seed, rate = task
                    log_path = controller / 'logs' / mode / ds / f'subject{subject+1:02d}_seed{seed}_lr{rate}.log'
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    log = log_path.open('a')
                    cmd = [sys.executable, '-u', '-B', '-m', 'experiments.finetune.tune_labram_regularization',
                           '--mode', mode, '--dataset', ds, '--subject', str(subject), '--seed', str(seed),
                           '--run-id', args.run_id, '--gpu', '0']
                    if rate is not None:
                        cmd += ['--candidate', str(rate)]
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=available[gpu], CUDA_DEVICE_ORDER='PCI_BUS_ID', PYTHONDONTWRITEBYTECODE='1')
                    process = subprocess.Popen(cmd, cwd=PROJECT_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, pass_fds=(gpu_lock.fileno(),))
                    running[gpu] = dict(task=task, process=process, log=log, log_path=log_path, gpu_lock=gpu_lock)
                    print(f'[start] gpu={gpu} task={task} pid={process.pid}', flush=True)
            time.sleep(args.poll_seconds)
    write_json(controller / 'status.json', dict(stage='completed', failure=None))
    return 0


if __name__ == '__main__':
    sys.exit(main())
