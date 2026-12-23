"""Summarize complete paired DML Cross-MCC LOSO results."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from eval.stats import holm, paired_stats
from experiments.storage import require_report_output


CONTRASTS = [('dml_kl', 'ce'), ('dml_cross_mcc', 'ce'),
             ('dml_cross_mcc', 'dml_kl'), ('dml_cross_mcc', 'ce_mcc')]


def collect_results(config):
    root = Path(config['output_root'])
    pair = config['pairs'][config['pair']]
    rows = []
    data_identity = None
    for condition, fold, seed in product(config['conditions'], config['folds'], config['seeds']):
        path = root / condition / f'fold_{fold}' / f'seed_{seed}' / 'evaluation.json'
        if not path.is_file():
            raise FileNotFoundError(f'Incomplete experiment: {path}')
        record = json.loads(path.read_text())
        identity = (record['dataset'], record['condition'], int(record['fold']), int(record['seed']))
        expected = (config['dataset'], condition, int(fold), int(seed))
        if identity != expected:
            raise ValueError(f'{path}: identity {identity} differs from {expected}')
        provenance = record['identity']
        if provenance['config_sha256'] != config['_config_sha256']:
            raise ValueError(f'{path}: configuration hash differs')
        recorded = tuple(provenance[key] for key in (
            'source_manifest_sha256', 'big_input_manifest_sha256',
            'small_input_manifest_sha256', 'pretrained_sha256'))
        if data_identity is None:
            data_identity = recorded
        elif recorded != data_identity:
            raise ValueError(f'{path}: data or pretrained checkpoint identity differs')
        for model in ('big', 'small'):
            accuracy = float(record[f'{model}_accuracy'])
            kappa = float(record[f'{model}_kappa'])
            if not np.isfinite(accuracy) or not 0 <= accuracy <= 100 or not np.isfinite(kappa):
                raise ValueError(f'{path}: invalid {model} metrics')
            rows.append({'dataset': config['dataset'], 'model': pair[model]['model'], 'method': condition,
                         'fold': int(fold), 'seed': int(seed), 'acc': accuracy,
                         'kappa': kappa, 'lambda': record.get('lambda')})
    return pd.DataFrame(rows)


def summarize(frame, config):
    pair = config['pairs'][config['pair']]
    models = (pair['big']['model'], pair['small']['model'])
    expected = {(model, condition, int(fold), int(seed))
                for model, condition, fold, seed in product(
                    models, config['conditions'], config['folds'], config['seeds'])}
    keys = list(zip(frame.model, frame.method, frame.fold, frame.seed))
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError('Results must contain exactly one record per model, condition, fold and seed')
    subject = frame.groupby(['model', 'method', 'fold'], as_index=False)[['acc', 'kappa']].mean()
    summary = subject.groupby(['model', 'method'], as_index=False)[['acc', 'kappa']].mean()
    draws = int(config.get('report', {}).get('bootstrap_draws', 10000))
    ci_seed = int(config.get('report', {}).get('bootstrap_seed', 0))
    small_model = pair['small']['model']
    small = frame[frame.model == small_model]
    contrasts = []
    differences = []
    for method, baseline in CONTRASTS:
        stats = paired_stats(small, method, baseline, n_boot=draws, ci_seed=ci_seed)
        a = subject[(subject.model == small_model) & (subject.method == method)].set_index('fold').acc
        b = subject[(subject.model == small_model) & (subject.method == baseline)].set_index('fold').acc
        delta = a.sort_index() - b.sort_index()
        stats.update(n_tie=int((delta == 0).sum()), n_loss=int((delta < 0).sum()))
        contrasts.append(stats)
        differences.extend({'method': method, 'baseline': baseline, 'fold': int(fold),
                            'delta_pp': float(value)} for fold, value in delta.items())
    adjusted = holm([(f'{r["method"]}-{r["baseline"]}', r['pvalue']) for r in contrasts])
    for row in contrasts:
        row['holm_p'] = adjusted[f'{row["method"]}-{row["baseline"]}']
    return summary, pd.DataFrame(contrasts), pd.DataFrame(differences)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/experiments/loso/dml_cross_mcc.yaml')
    args = parser.parse_args()
    raw = Path(args.config).read_bytes()
    config = yaml.safe_load(raw)
    config['_config_sha256'] = hashlib.sha256(raw).hexdigest()
    frame = collect_results(config)
    summary, contrasts, differences = summarize(frame, config)
    output = Path(config['report_root'])
    for name, data in [('fold_results.csv', frame), ('summary.csv', summary),
                       ('ifnet_paired_contrasts.csv', contrasts),
                       ('ifnet_subject_differences.csv', differences)]:
        destination = require_report_output(output / name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f'.{destination.name}.{os.getpid()}.partial')
        data.to_csv(temporary, index=False)
        os.replace(temporary, destination)
    print(f'Wrote complete results to {output}')


if __name__ == '__main__':
    main()
