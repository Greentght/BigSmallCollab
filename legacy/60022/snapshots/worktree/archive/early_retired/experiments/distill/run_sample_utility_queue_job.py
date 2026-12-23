"""Run one queued seed of the wideband adaptive-weight BNCI2014004 pilot."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from experiments.storage import REPORTS_ROOT, RESULTS_ROOT, require_report_output


def _write_progress(path: Path, *, status: str, seed: int, records, message: str):
    value = {'status': status, 'seed': int(seed), 'records': records,
             'total_cells': 9, 'message': message}
    path = require_report_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    os.replace(temp, path)


def _completed_folds(protocol_id: str, seed: int):
    root = RESULTS_ROOT / 'distill' / protocol_id / f'seed_{seed}' / 'folds'
    conditions = ('BASE_CE', 'DELAYED_KD_ALL',
                  'ADAPTIVE_WEIGHT_KD', 'ADAPTIVE_SHUFFLE')
    completed = []
    for fold in range(1, 10):
        matches = list(root.glob(f'target_{fold:02d}_feedback_*_seed_{seed}_*'))
        if len(matches) != 1:
            continue
        ok = True
        for condition in conditions:
            manifest = matches[0] / condition / 'manifest.json'
            if not manifest.is_file():
                ok = False
                break
            try:
                data = json.loads(manifest.read_text())
            except (OSError, json.JSONDecodeError):
                ok = False
                break
            if data.get('status') != 'complete' or data.get('final_epoch') != 100:
                ok = False
                break
        if ok:
            completed.append({'fold': fold})
    return completed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--config-sha256', required=True)
    parser.add_argument('--seed', required=True, type=int, choices=(666, 667, 668))
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--progress', required=True)
    parser.add_argument('--stop-file', required=True)
    args = parser.parse_args(argv)
    config_path = Path(args.config).resolve()
    if hashlib.sha256(config_path.read_bytes()).hexdigest() != args.config_sha256:
        raise RuntimeError(f'experiment config changed after queue submission: {config_path}')
    raw = __import__('yaml').safe_load(config_path.read_text())
    if args.seed not in [int(seed) for seed in raw.get('seeds', [])]:
        raise ValueError(f'seed {args.seed} is not listed in {config_path}')
    from experiments.distill import sample_utility_protocol as protocol
    protocol_id = protocol.effective_protocol_id(config_path, raw)
    progress_path = Path(args.progress)
    stop_file = Path(args.stop_file)
    records = _completed_folds(protocol_id, args.seed)
    _write_progress(progress_path, status='running', seed=args.seed,
                    records=records, message='training adaptive conditions')
    module = 'experiments.distill.run_sample_utility_adaptive_rl_loso'
    common = [sys.executable, '-B', '-m', module,
              '--config', str(config_path), '--seed', str(args.seed),
              '--gpu', str(args.gpu), '--resume', '--stop-file', str(stop_file)]
    for stage in ('all', 'evaluate', 'report'):
        if stop_file.exists():
            records = _completed_folds(protocol_id, args.seed)
            _write_progress(progress_path, status='paused', seed=args.seed,
                            records=records, message='paused at a fold boundary')
            return 75
        result = subprocess.run([*common, '--stage', stage], check=False)
        records = _completed_folds(protocol_id, args.seed)
        if result.returncode == 75:
            _write_progress(progress_path, status='paused', seed=args.seed,
                            records=records, message='paused at a fold boundary')
            return 75
        if result.returncode:
            _write_progress(progress_path, status='failed', seed=args.seed,
                            records=records, message=f'{stage} exited {result.returncode}')
            return result.returncode
        if stage == 'report':
            external_root = (RESULTS_ROOT / 'distill' / protocol_id
                             / f'seed_{args.seed}')
            report_root = REPORTS_ROOT / 'distill' / protocol_id / f'seed_{args.seed}'
            for name in ('report.md', 'metrics_by_subject.csv',
                         'paired_comparisons.csv'):
                source_path = external_root / name
                if source_path.is_file():
                    destination = require_report_output(report_root / name)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source_path, destination)
            resolved_yaml = external_root / 'resolved.yaml'
            if resolved_yaml.is_file():
                import yaml

                destination = require_report_output(report_root / 'resolved_config.json')
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(json.dumps(
                    yaml.safe_load(resolved_yaml.read_text()), indent=2,
                    ensure_ascii=False, sort_keys=True) + '\n')
        if stage == 'all':
            _write_progress(progress_path, status='running', seed=args.seed,
                            records=records, message='training complete; final evaluation/report next')
    _write_progress(progress_path, status='completed', seed=args.seed,
                    records=records, message='all nine folds trained, evaluated, and reported')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
