"""Dataset-first, parameter-only DML-DS configurations; results stay in results/."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'

import argparse
import csv
import json
from pathlib import Path

import yaml

from experiments.bidir.nine_tuning_protocol import ROOT, digest, sha, write_json
from experiments.storage import require_report_output

CATALOG = ROOT / 'configs/experiments/fewshot_dml_ds_preserved_recipes_v1.yaml'
ARTIFACT = Path('/data1/llx/BigSmallcollab/results/bidir/dml_ds_parameter_batch2_fewshot_100_v1')
DATASETS = ('BNCI2014004', 'BNCI2014001', 'BNCI2014001-4', 'BNCI2015001', 'AlexMI')
TEACHERS = ('cbramod', 'mirepnet', 'neurogpt')
STUDENTS = ('ifnet', 'eegnet', 'adfcnn')
NAMES = dict(zip(TEACHERS + STUDENTS, ('CBraMod', 'MIRepNet', 'NeuroGPT', 'IFNet', 'EEGNet', 'ADFCNN')))
BANNED = ('score', 'accuracy', 'balanced_accuracy', 'none_accuracy', 'delta', 'ci95',
          'mean_result', 'test_result', 'validation_result')


def entries(document):
    for dataset, pairs in document.items():
        for pair, methods in pairs.items():
            yield dataset, pair, methods['dml_ds']


def validate(document):
    def walk(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if any(word in str(key).lower() for word in BANNED):
                    raise ValueError(f'Result field is forbidden in parameter YAML: {key}')
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)
    walk(document)
    if tuple(document) != DATASETS:
        raise ValueError('Expected the five datasets in the established order')
    expected_pairs = {NAMES[b] + '-' + NAMES[s] for b in TEACHERS for s in STUDENTS}
    for dataset in DATASETS:
        if set(document[dataset]) != expected_pairs:
            raise ValueError('Every dataset must explicitly list all nine model pairs')
    pending = 0
    for dataset, pair, p in entries(document):
        if p['dataset'] != dataset or p['model_name'] != pair or p['task_mode'] != 'Fewshot':
            raise ValueError('Wrong dataset, model pair or scenario')
        if p['epochs'] != 100 or p['seeds'] != [666, 667, 668]:
            raise ValueError('Wrong epochs or seeds')
        if p['train_percentage'] != .3 or p['test_percentage'] != .7:
            raise ValueError('Wrong few-shot split')
        if p['dataloader_workers'] != 0 or p['cpu_threads'] != 1:
            raise ValueError('Wrong CPU allocation')
        if p['parameter_status'] not in ('fixed', 'tuning_in_progress'):
            raise ValueError('Unknown parameter status')
        pending += p['parameter_status'] == 'tuning_in_progress'
        for role in ('teacher', 'student'):
            if p[role]['lr'] <= 0 or p[role]['weight_decay'] < 0:
                raise ValueError('Missing actual optimizer settings')
            if p[role]['epochs'] != 100 or p[role]['batch_size'] != p['batch_size']:
                raise ValueError('Model training budgets differ from the actual paired run')
        if min(p[k] for k in ('alpha_teacher', 'alpha_student', 'lambda_teacher_from_student',
                              'lambda_student_from_teacher', 'temperature')) <= 0:
            raise ValueError('Every recipe must retain complete DML-DS')
    if pending not in (0, 5):
        raise ValueError('Local selections must be published together after all five settings complete')


def initial_parameters():
    snapshot = ARTIFACT / 'frozen_expanded_recipes.yaml'
    source = yaml.safe_load(snapshot.read_text())
    if len(source['recipes']) != 40:
        raise ValueError('Expected the audited forty-recipe snapshot')
    recipes = {(r['pair'], r['dataset']): dict(r) for r in source['recipes']}
    metadata = {(r['pair'], r['dataset']): dict(r['provenance']) for r in source['recipes']}
    cfg = yaml.safe_load((ROOT / 'configs/experiments/fewshot_dml_ds_parameter_batch2_v1.yaml').read_text())
    batch1 = ROOT / 'results/dml_ds_parameter_batch1_fewshot_100_v1/subject_seed_results.csv'
    with batch1.open(encoding='utf-8-sig') as stream:
        final = [r for r in csv.DictReader(stream) if r['phase'] == 'final']
    local_path = ARTIFACT / 'final_manifest.json'
    local = json.loads(local_path.read_text()) if local_path.exists() else None
    finished = False
    if local:
        from experiments.bidir.param_batch2_protocol import complete
        finished = len(local['jobs']) == 141 and all(complete(ARTIFACT, s) for s in local['jobs'])
    for case in cfg['cases']:
        key = case['pair'], case['dataset']
        if key in recipes:
            raise ValueError('Pending local-search case overlaps a preserved recipe')
        small = case['pair'].split('_')[1]
        rows = [r for r in final if (r['pair'], r['dataset'], r['student'].lower()) == (*key, small)]
        expected = {(s, z) for s in range(case['subjects']) for z in cfg['seeds']}
        if len(rows) != len(expected) or {(int(r['subject']), int(r['seed'])) for r in rows} != expected:
            raise ValueError('Pending recipe needs its complete previously selected run')
        paths = [Path(r['source']) for r in rows]
        logical_profile = None
        if finished:
            from experiments.bidir.param_batch2_protocol import result_path
            specs = [s for s in local['jobs'] if (s['pair'], s['dataset']) == key]
            if len(specs) != len(expected) or {(s['subject'], s['seed']) for s in specs} != expected:
                raise ValueError('Completed local selection has an incomplete cohort')
            paths = [result_path(ARTIFACT, s) for s in specs]
            logical_profile = local['selection']['selected'][key[0] + ':' + key[1]]
        docs = [json.loads(path.read_text()) for path in paths]
        values = [{k: d['identity'][k] for k in ('big_training', 'small_training', 'batch_size',
                    'directional_loss_parameters', 'resolved_model_config', 'independent_model_and_head_rng')}
                  for d in docs]
        if any(x != values[0] for x in values):
            raise ValueError('A pending setting mixes actual parameters')
        recipes[key] = dict(pair=key[0], dataset=key[1], actual_epochs=100,
            selected_profile=logical_profile or docs[0]['job']['profile'], preprocessing=docs[0]['identity']['preprocessing'],
            **values[0], source_kind='local_search_completed' if finished else 'first_batch_selection_still_under_local_search')
        metadata[key] = dict(source_evaluations={str(path): sha(path) for path in paths},
                             candidate_yaml='configs/experiments/fewshot_dml_ds_parameter_batch2_v1.yaml')
        if finished:
            metadata[key].update(selection_json='results/dml_ds_parameter_batch2_fewshot_100_v1/selection.json',
                                 selection_hash=local['selection_hash'])
    teacher_root = ARTIFACT.parent / 'dml_ds_teacher_direction_fewshot_100_v1'
    teacher_final_path = teacher_root / 'final_manifest.json'
    if teacher_final_path.exists():
        from experiments.bidir.teacher_direction_protocol import complete as teacher_complete, result_path as teacher_result
        teacher_final = json.loads(teacher_final_path.read_text())
        if len(teacher_final['jobs']) == 141 and all(teacher_complete(teacher_root, s) for s in teacher_final['jobs']):
            for case in cfg['cases']:
                key = case['pair'], case['dataset']
                specs = [s for s in teacher_final['jobs'] if (s['pair'], s['dataset']) == key]
                paths = [teacher_result(teacher_root, s) for s in specs]
                docs = [json.loads(p.read_text()) for p in paths]
                values = [{k: d['identity'][k] for k in ('big_training', 'small_training', 'batch_size',
                            'directional_loss_parameters', 'resolved_model_config', 'independent_model_and_head_rng')}
                          for d in docs]
                if len(specs) != case['subjects'] * 3 or any(v != values[0] for v in values):
                    raise ValueError('Completed teacher-direction recipe has inconsistent parameters')
                recipes[key].update(values[0], source_kind='teacher_direction_completed',
                                    selected_profile=specs[0]['teacher_profile']+'/'+specs[0]['profile'])
                metadata[key] = dict(source_evaluations={str(p): sha(p) for p in paths},
                                     selection_hash=teacher_final['selection_hash'],
                                     candidate_yaml='configs/experiments/fewshot_dml_ds_teacher_direction_v1.yaml')
    return recipes, metadata, source


def build():
    recipes, provenance, source = initial_parameters()
    result = {}; audit = {}
    for dataset in DATASETS:
        result[dataset] = {}; audit[dataset] = {}
        for big in TEACHERS:
            for small in STUDENTS:
                recipe = recipes[big + '_' + small, dataset]
                pair = NAMES[big] + '-' + NAMES[small]
                pending = recipe.get('source_kind') == 'first_batch_selection_still_under_local_search'
                losses = recipe['directional_loss_parameters']; batch = recipe['batch_size']
                item = dict(dataset=dataset, model_name=pair, teacher_model_name=NAMES[big],
                    student_model_name=NAMES[small], seeds=[666, 667, 668], gpuid='auto',
                    task_mode='Fewshot', train_percentage=.3, test_percentage=.7,
                    finetune_strategy='full', epochs=100, batch_size=batch,
                    dataloader_workers=0, cpu_threads=1,
                    parameter_status='tuning_in_progress' if pending else 'fixed',
                    parameter_profile=recipe['selected_profile'],
                    parameter_origin=recipe.get('source_kind', 'first_batch_selected'),
                    use_lr_scheduler=True, lr_scheduler='epoch_cosine', warmup_epochs=0,
                    min_lr=0.0, use_weight_decay_schedule=False, use_grad_clipping=True,
                    clip_grad_norm=1.0, main_ce_weight=1.0, num_auxiliary_heads=2,
                    auxiliary_ce_reduction='mean', alpha_teacher=losses['big_DS'],
                    alpha_student=losses['small_DS'],
                    lambda_teacher_from_student=losses['big_from_small_KL'],
                    lambda_student_from_teacher=losses['small_from_big_KL'],
                    temperature=losses['temperature'], temperature_squared_scaling=True,
                    peer_target_detach=True,
                    independent_model_and_head_rng=recipe.get('independent_model_and_head_rng', True))
                for role, name, key in [('teacher', big, 'big_training'), ('student', small, 'small_training')]:
                    actual = recipe[key]
                    item[role] = dict(model_name=NAMES[name], optimizer_type=actual['optimizer'],
                        lr=actual['lr'], weight_decay=actual['weight_decay'], batch_size=batch,
                        epochs=100, initialization='official_pretrained' if role == 'teacher' else 'random')
                if big == 'mirepnet':
                    item['teacher'].update(target_fs=250, l_freq=8.0, h_freq=30.0,
                        filter_order=4, filter_phase='zero_phase', apply_EA=True,
                        ea_fit_scope='actual_training_subset', channel_mapping='pad_to_45', time_length=4.0)
                if small == 'ifnet':
                    item['student'].update(target_fs=250, use_filter_bank=True,
                                           filter_bank_hz=[[4.0, 16.0], [16.0, 40.0]], time_length=4.0)
                # Keep recorded adapter input/architecture settings, excluding unused optimizer defaults.
                configs = recipe.get('resolved_model_config')
                if configs:
                    excluded = {'env', 'size', 'dataset_name', 'epochs', 'lr', 'batch_size', 'weight_decay',
                                'optimizer', 'warmup_epochs', 'min_lr', 'momentum', 'samples', 'skip_preprocess'}
                    for role, config in zip(('teacher', 'student'), configs):
                        architecture = {k: v for k, v in config.items() if k not in excluded}
                        if architecture:
                            item[role]['model_parameters'] = architecture
                if pending:
                    item['search_config'] = 'configs/experiments/fewshot_dml_ds_parameter_batch2_v1.yaml'
                    item['current_parameters'] = 'previously_selected_recipe_until_validation_selection_is_locked'
                result[dataset][pair] = {'dml_ds': item}
                audit[dataset][pair] = dict(source=provenance[big + '_' + small, dataset],
                    parameter_sha256=digest(item), source_kind=recipe.get('source_kind', 'first_batch_selected'),
                    source_snapshot=str(ARTIFACT / 'frozen_expanded_recipes.yaml'))
    validate(result)
    return result, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--validate', action='store_true')
    args = parser.parse_args()
    if args.validate:
        validate(yaml.safe_load(CATALOG.read_text())); print('Validated: 5 datasets, 45 explicit parameter entries, no result fields.'); return
    result, audit = build()
    header = '# Parameters only. Evaluation metrics and provenance are stored under results/.\n'
    tmp = CATALOG.with_name('.dml_parameters.tmp.yaml')
    tmp.write_text(header + yaml.safe_dump(result, allow_unicode=True, sort_keys=False)); tmp.replace(CATALOG)
    write_json(require_report_output('results/dml_ds_parameter_batch2_fewshot_100_v1/parameter_catalog_provenance.json'),
               dict(parameter_file=str(CATALOG.relative_to(ROOT)), parameter_sha256=sha(CATALOG),
                    entries=audit, contains_evaluation_metrics=False))
    pending = sum(p['parameter_status'] == 'tuning_in_progress' for _, _, p in entries(result))
    print(f'Saved parameter-only YAML: 5 datasets × 9 pairs; {45-pending} fixed and {pending} under tuning.')


if __name__ == '__main__':
    main()
