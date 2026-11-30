"""Historical DML-DS source verifier; the CLI exports parameter-only YAML."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'

from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
import yaml

from experiments.bidir.nine_tuning_protocol import ROOT, digest, sha, write_json
from experiments.storage import require_report_output

REGISTRY = ROOT / 'configs/experiments/fewshot_dml_ds_preserved_recipes_v1.yaml'
REPORT = ROOT / 'results/dml_ds_fewshot_100epoch_ce_compare_v1'
SUBJECTS = {'BNCI2014004': 9, 'BNCI2014001': 9, 'BNCI2014001-4': 9, 'BNCI2015001': 12, 'AlexMI': 8}


def validate_extension(original, extended):
    """Original four entries and every original metadata value remain unchanged."""
    for key, value in original.items():
        if key != 'recipes' and extended.get(key) != value:
            raise ValueError(f'Frozen registry metadata changed: {key}')
    size = len(original['recipes'])
    if extended['recipes'][:size] != original['recipes']:
        raise ValueError('Original selected recipes changed')
    keys = [(r['pair'], r['dataset']) for r in extended['recipes']]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate pair/dataset recipes')
    for recipe in extended['recipes'][size:]:
        student = recipe['pair'].split('_')[1]
        scores = recipe['scores'][student]
        if recipe['source_kind'] != 'original_dml_ds_above_student_ce' or scores['accuracy_percent'] <= scores['none_accuracy_percent']:
            raise ValueError('An added recipe does not exceed its matched student CE')
        if recipe['actual_epochs'] != 100 or recipe['seeds'] != [666, 667, 668]:
            raise ValueError('Added recipe has the wrong training budget or seeds')


def extract_parameters(identity):
    """Read omitted fields only from the exact hash-matched executed config/code."""
    configs = [p for p in identity['code_sha256'] if p.startswith('configs/experiments/') and 'loso/' not in p]
    if len(configs) != 1:
        raise ValueError(f'Expected one recorded experiment config: {configs}')
    path = ROOT / configs[0]
    if sha(path) != identity['code_sha256'][configs[0]]:
        raise ValueError('Recorded experiment YAML no longer matches the executed version')
    cfg = yaml.safe_load(path.read_text())
    source_names = [p for p in identity['code_sha256'] if p.startswith('experiments/bidir/run_')]
    if len(source_names) != 1 or sha(ROOT / source_names[0]) != identity['code_sha256'][source_names[0]]:
        raise ValueError('Recorded training implementation no longer matches')
    source = (ROOT / source_names[0]).read_text()
    if 'clip_grad_norm_' not in source or 'np.cos' not in source:
        raise ValueError('Inspect an unfamiliar scheduler or clipping implementation')
    pair = identity.get('pair') or 'mirepnet_' + identity['student']
    big, small = pair.split('_')
    if 'big_training' in identity:
        bt, st = dict(identity['big_training']), dict(identity['small_training'])
    elif big == 'mirepnet':
        bt, st = dict(cfg['teacher_training']), dict(cfg['student_training'][small])
    else:
        p = cfg['pairs'][pair]
        if 'torch.optim.AdamW(' not in source:
            raise ValueError('Inspect an unfamiliar optimizer in the original DCM runner')
        bt = dict(optimizer='adamw', lr=p['big_lr'], weight_decay=p['big_weight_decay'])
        st = dict(optimizer='adamw', lr=p['small_lr'], weight_decay=p['small_weight_decay'])
    batch = int(identity['batch_size'])
    bt.update(epochs=100, batch_size=batch); st.update(epochs=100, batch_size=batch)
    return dict(big_training=bt, small_training=st, batch_size=batch,
        directional_loss_parameters=dict(big_DS=cfg['alpha'], small_DS=cfg['alpha'],
            big_from_small_KL=cfg['lambda'], small_from_big_KL=cfg['lambda'], temperature=cfg['temperature']),
        calibration_fraction=cfg['calibration_fraction'], test_fraction=cfg['test_fraction'],
        scheduler='epoch_cosine_no_warmup', gradient_clip_norm=1.0,
        auxiliary_ce_reduction='mean_of_two_heads', KL_temperature_squared_scaling=True,
        independent_model_and_head_rng=big == 'mirepnet',
        parameter_sources=dict(experiment_yaml=configs[0], experiment_yaml_sha256=sha(path),
                               training_code=source_names[0], training_code_sha256=sha(ROOT / source_names[0])))


def collect():
    with (REPORT / 'DMLDS_100epoch_逐被试种子.csv').open(encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    groups = defaultdict(list)
    for row in rows:
        if int(row['epochs']) != 100:
            raise ValueError('Mixed training budget in original results')
        groups[row['pair'], row['dataset'], row['role']].append(row)
    if len(groups) != 90:
        raise ValueError('Expected all 45 pair/dataset settings and both roles')
    source_docs = {}; verified_files = {}; extracted = {}

    def document(path, expected):
        if path not in source_docs:
            p = Path(path)
            if sha(p) != expected:
                raise ValueError('An original evaluation changed')
            source_docs[path] = json.loads(p.read_text()); verified_files[path] = expected
        if verified_files[path] != expected:
            raise ValueError('Inconsistent source hash')
        return source_docs[path]

    recipes = []
    for (pair, dataset, role), small_rows in groups.items():
        if role != 'small':
            continue
        count = SUBJECTS[dataset]; expected = {(s, z) for s in range(count) for z in (666, 667, 668)}
        if len(small_rows) != len(expected) or {(int(r['subject']), int(r['seed'])) for r in small_rows} != expected:
            raise ValueError('Missing or duplicate original subject/seed record')
        accuracy = mean(float(r['DMLDS_accuracy']) for r in small_rows)
        ce = mean(float(r['CE_accuracy']) for r in small_rows)
        if accuracy <= ce + 1e-10:
            continue
        big, small = pair.split('_'); scores = {}; identities = []; parameters = []
        retained = {}
        for r in small_rows:
            doc = document(r['DMLDS_source'], r['DMLDS_source_sha256']); identity = doc['identity']
            if identity['epochs'] != 100 or identity.get('condition', identity.get('kind')) != 'dml_ds' or identity['smoke']:
                raise ValueError('Not a completed formal DML-DS run')
            if int(identity['seed']) != int(r['seed']) or int(identity['subject']) != int(r['subject']) or identity['dataset'] != dataset:
                raise ValueError('Source experiment identity differs')
            key = digest({k: v for k, v in identity.items() if k in ('code_sha256', 'big_training', 'small_training', 'pair', 'student', 'batch_size')})
            if key not in extracted:
                extracted[key] = extract_parameters(identity)
            parameters.append(extracted[key]); identities.append(identity)
            retained[r['DMLDS_source']] = r['DMLDS_source_sha256']
            # Independently verify original reported Accuracy from retained predictions.
            prediction_path = Path(r['DMLDS_source']).with_name('predictions.npz')
            with np.load(prediction_path, allow_pickle=False) as prediction:
                p = prediction[small] if small in prediction.files else prediction['small']
                if abs(float(np.mean(p == prediction['y']) * 100) - float(r['DMLDS_accuracy'])) > 1e-8:
                    raise ValueError('Original report and predictions differ')
                test_uids, truth = prediction['uids'].tolist(), prediction['y'].tolist()
            ce_doc = document(r['CE_source'], r['CE_source_sha256'])
            for field in ('source_manifest_sha256', 'train_uid_sha256', 'test_uid_sha256'):
                if identity[field] != ce_doc['identity'][field]:
                    raise ValueError('Student CE and DML-DS data/split differ')
            with np.load(Path(r['CE_source']).with_name('predictions.npz'), allow_pickle=False) as prediction:
                p = prediction[small] if small in prediction.files else prediction['small']
                if prediction['uids'].tolist() != test_uids or prediction['y'].tolist() != truth or abs(float(np.mean(p == prediction['y']) * 100) - float(r['CE_accuracy'])) > 1e-8:
                    raise ValueError('Original CE report or matched trial labels differ')
        if any(p != parameters[0] for p in parameters):
            raise ValueError('A setting mixes actual training parameters')
        for side, model in [('big', big), ('small', small)]:
            rr = groups[pair, dataset, side]
            if len(rr) != len(expected) or {(int(r['subject']), int(r['seed'])) for r in rr} != expected:
                raise ValueError('Missing teacher or student baseline cohort')
            for r in rr:
                document(r['DMLDS_source'], r['DMLDS_source_sha256'])
                document(r['CE_source'], r['CE_source_sha256'])
            scores[model] = dict(accuracy_percent=mean(float(r['DMLDS_accuracy']) for r in rr),
                balanced_accuracy_percent=mean(float(r['DMLDS_BA']) for r in rr),
                none_accuracy_percent=mean(float(r['CE_accuracy']) for r in rr),
                none_balanced_accuracy_percent=mean(float(r['CE_BA']) for r in rr))
        recipes.append(dict(pair=pair, dataset=dataset, subjects=count,
            source_kind='original_dml_ds_above_student_ce', selected_profile='original_fixed_dml_ds',
            scenario='within_subject_fewshot_30cal_70test', actual_epochs=100, seeds=[666, 667, 668],
            selection_metric=None, inner_validation_fraction=None, inner_seed_offset=None,
            **parameters[0], preprocessing=dict(input_profile=small_rows[0]['input_profile'],
                source_policy=identities[0].get('mirepnet_preprocessing', identities[0].get('input_preprocessing', 'native EEG adapters')),
                ea_policy='calibration_only_refit_per_subject_seed' if big == 'mirepnet' else 'native_adapter_protocol',
                model_config_sha256={p: h for p, h in identities[0]['code_sha256'].items() if p.startswith('configs/models/')}),
            cpu_threads=1, num_workers=0, scores=scores,
            provenance=dict(original_report=str(REPORT.relative_to(ROOT) / 'DMLDS_100epoch_逐被试种子.csv'),
                evaluation_files_sha256=retained, pretrained_sha256=identities[0]['pretrained_sha256'],
                source_and_split_identities_sha256=digest([{k: i[k] for k in ('source_manifest_sha256', 'train_uid_sha256', 'test_uid_sha256', 'subject', 'seed')} for i in identities]))))
    if len(recipes) != 36:
        raise ValueError(f'Expected 36 original successful settings, got {len(recipes)}')
    return recipes, verified_files


def main():
    # Keep the historical verifier above for source audits, but never write scores
    # back into an experiment configuration through this older command.
    from experiments.bidir.dml_parameter_catalog import main as parameter_main
    parameter_main()


if __name__ == '__main__':
    main()
