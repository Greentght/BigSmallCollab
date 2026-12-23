"""Five-setting local search, with immutable first-batch reference reuse."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean

import yaml

from experiments.bidir.nine_tuning_protocol import ROOT, digest, sha, write_json, fingerprint as numerical_fingerprint
from experiments.bidir.param_batch1_protocol import complete as original_complete, folder, roots

CONFIG = ROOT / 'configs/experiments/fewshot_dml_ds_parameter_batch2_v1.yaml'
RECIPES = ROOT / 'configs/experiments/fewshot_dml_ds_preserved_recipes_v1.yaml'
BATCH1 = ROOT / 'results/dml_ds_parameter_batch1_fewshot_100_v1'
FIELDS = ('alpha', 'weight', 'weight_big', 'temperature', 'student_lr', 'student_wd_scale', 'batch_size')


def settings():
    cfg = yaml.safe_load(CONFIG.read_text())
    if cfg['epochs'] != 100 or cfg['seeds'] != [666, 667, 668]:
        raise ValueError('Expected the existing 100-epoch, three-seed protocol')
    expected = {('cbramod_ifnet', 'BNCI2014001'), ('mirepnet_adfcnn', 'BNCI2014004'),
                ('neurogpt_ifnet', 'BNCI2014004'), ('neurogpt_ifnet', 'BNCI2015001'),
                ('neurogpt_ifnet', 'AlexMI')}
    if {(c['pair'], c['dataset']) for c in cfg['cases']} != expected or len(cfg['cases']) != 5:
        raise ValueError('Only the five requested settings may be retuned')
    if sum(c['subjects'] for c in cfg['cases']) != 47:
        raise ValueError('Expected 141 subject/seed units per candidate')
    for case in cfg['cases']:
        if list(case['profiles']) != ['L0', 'L1', 'L2', 'L3', 'L4', 'L5']:
            raise ValueError('Expected the retained recipe plus five local variants')
        base = case['profiles']['L0']
        for name, profile in case['profiles'].items():
            if set(profile) != set(FIELDS) or min(profile[k] for k in FIELDS if k != 'batch_size') <= 0:
                raise ValueError('Every candidate must retain complete bidirectional DML-DS')
            changed = {k for k in FIELDS if profile[k] != base[k]}
            intended = {'L0': set(), 'L1': {'alpha'}, 'L2': {'weight'}, 'L3': {'student_lr'},
                        'L4': {'student_wd_scale'}, 'L5': {'weight'}}[name]
            if changed != intended:
                raise ValueError('Local candidates must change exactly the declared student parameter')
    return cfg


def fingerprint():
    _, files = numerical_fingerprint()
    dependencies = [ROOT / 'experiments/bidir/queue_param_batch1.py',
                    ROOT / 'experiments/bidir/param_batch1_protocol.py']
    for p in [CONFIG, RECIPES, *dependencies, *ROOT.glob('experiments/bidir/*param_batch2*.py')]:
        files[str(p.relative_to(ROOT))] = sha(p)
    return digest(files), files


def source_record(case, subject, seed, phase):
    manifest = json.loads((BATCH1 / 'manifest.json').read_text())
    root = Path(manifest['config']['output_root'])
    document = (json.loads((root / 'final_manifest.json').read_text()) if phase == 'final' else manifest)
    matches = [s for s in document['jobs'] if (s['pair'], s['dataset'], s['profile'], s['subject'], s['seed']) ==
               (case['pair'], case['dataset'], case['previous_profile'], subject, seed)]
    if len(matches) != 1 or not original_complete(root, matches[0]):
        raise ValueError('Missing, duplicate or invalid first-batch reference')
    spec = matches[0]
    path = folder(root, spec) / 'evaluation.json'
    actual_batch = json.loads(path.read_text())['identity']['batch_size']
    if (any(spec[k] != case['profiles']['L0'][k] for k in FIELDS if k != 'batch_size') or
            actual_batch != case['profiles']['L0']['batch_size']):
        raise ValueError('L0 differs from the actual selected first-batch recipe')
    return {'evaluation': str(path), 'evaluation_sha256': sha(path),
            'predictions_sha256': sha(path.with_name('predictions.npz'))}


def job(cfg, frozen_hash, case, subject, seed, profile, phase='search', selection_hash=None):
    if phase not in ('search', 'final'):
        raise ValueError('Unknown experiment phase')
    spec = dict(experiment=cfg['experiment_id'], frozen_hash=frozen_hash, pair=case['pair'],
                dataset=case['dataset'], subject=subject, seed=seed, profile=profile,
                alpha_big=cfg['alpha_big'], **case['profiles'][profile], epochs=100,
                phase=phase, selection_hash=selection_hash)
    if profile == 'L0':
        spec['reuse'] = source_record(case, subject, seed, phase)
    spec['id'] = digest(spec)
    return spec


def result_path(root, spec):
    return Path(spec['reuse']['evaluation']) if 'reuse' in spec else folder(root, spec) / 'evaluation.json'


def complete(root, spec):
    if 'reuse' not in spec:
        return original_complete(root, spec)
    reference = spec['reuse']; path = result_path(root, spec)
    if sha(path) != reference['evaluation_sha256'] or sha(path.with_name('predictions.npz')) != reference['predictions_sha256']:
        raise ValueError('A retained first-batch reference changed')
    doc = json.loads(path.read_text()); original = doc['job']
    if (original['phase'] != spec['phase'] or doc['epochs'] != 100 or doc['method'] != 'dml_ds' or
            doc['evaluation_scope'] != ('validation' if spec['phase'] == 'search' else 'test')):
        raise ValueError('Reference scope or training protocol differs')
    for k in (*FIELDS, 'pair', 'dataset', 'subject', 'seed', 'alpha_big'):
        actual = doc['identity']['batch_size'] if k == 'batch_size' else original[k]
        if actual != spec[k]:
            raise ValueError(f'Reference parameter differs: {k}')
    return True


def select(cfg, root, jobs, frozen_hash):
    selected, scores = {}, {}
    for case in cfg['cases']:
        values = {}
        for profile in case['profiles']:
            group = [s for s in jobs if (s['pair'], s['dataset'], s['profile']) ==
                     (case['pair'], case['dataset'], profile)]
            expected = {(s, z) for s in range(case['subjects']) for z in cfg['seeds']}
            if len(group) != len(expected) or {(s['subject'], s['seed']) for s in group} != expected:
                raise ValueError('Every validation candidate needs the full subject/seed cohort')
            if any(s['phase'] != 'search' or not complete(root, s) for s in group):
                raise ValueError('Selection requires completed validation data only')
            rows = [json.loads(result_path(root, s).read_text()) for s in group]
            if any(r['evaluation_scope'] != 'validation' for r in rows):
                raise ValueError('Outer test data cannot select parameters')
            values[profile] = mean(r['models'][case['pair'].split('_')[1]]['balanced_accuracy'] for r in rows)
        key = case['pair'] + ':' + case['dataset']
        selected[key] = max(values, key=values.get)
        scores[key] = values
    selection = dict(metric='small_model_validation_balanced_accuracy', selected=selected, scores=scores,
                     test_data_used=False, tie_break='configuration_order_L0_first')
    selection_hash = digest(selection)
    final = [job(cfg, frozen_hash, c, s, z, selected[c['pair'] + ':' + c['dataset']], 'final', selection_hash)
             for c in cfg['cases'] for s in range(c['subjects']) for z in cfg['seeds']]
    return {'selection': selection, 'selection_hash': selection_hash, 'jobs': final}


def record_successes():
    """Expand the four recipes from actual resolved runs, not YAML defaults."""
    summary = json.loads((BATCH1 / 'summary.json').read_text())
    if summary['final_completed'] != 249 or summary['search_completed'] != 1992:
        raise ValueError('First batch must be complete before preserving its recipes')
    with (BATCH1 / 'subject_seed_results.csv').open(encoding='utf-8-sig') as stream:
        final = [r for r in csv.DictReader(stream) if r['phase'] == 'final']
    historical = ROOT / 'results/dml_ds_fewshot_100epoch_ce_compare_v1/DMLDS_100epoch_逐被试种子.csv'
    with historical.open(encoding='utf-8-sig') as stream:
        old = {(r['pair'], r['dataset'], r['role'], int(r['subject']), int(r['seed'])): r for r in csv.DictReader(stream)}
    expected = [('cbramod_ifnet', 'BNCI2014001-4'), ('mirepnet_ifnet', 'BNCI2014004'),
                ('neurogpt_ifnet', 'BNCI2014001'), ('neurogpt_ifnet', 'BNCI2014001-4')]
    recipes = []
    for pair, dataset in expected:
        big, small = pair.split('_')
        rows = [r for r in final if (r['pair'], r['dataset']) == (pair, dataset)]
        own = [r for r in rows if r['student'].lower() == small]
        required = {(s, z) for s in range(9) for z in (666, 667, 668)}
        if len(own) != 27 or {(int(r['subject']), int(r['seed'])) for r in own} != required:
            raise ValueError('Cannot preserve an incomplete successful setting')
        documents = [json.loads(Path(r['source']).read_text()) for r in own]
        source_root = Path(json.loads((BATCH1 / 'manifest.json').read_text())['config']['output_root'])
        if any(not original_complete(source_root, d['job']) for d in documents):
            raise ValueError('A preserved source is not a verified completion')
        identities = [d['identity'] for d in documents]
        training = [{k: i[k] for k in ('big_training', 'small_training', 'batch_size', 'directional_loss_parameters')}
                    for i in identities]
        if any(v != training[0] for v in training):
            raise ValueError('A preserved setting mixes resolved training parameters')
        scores = {}
        for role, name in [('small', small), ('big', big)]:
            matching = [r for r in rows if r['student'].lower() == name]
            scores[name] = {'accuracy_percent': mean(float(r['accuracy_percent']) for r in matching),
                            'balanced_accuracy_percent': mean(float(r['balanced_accuracy_percent']) for r in matching),
                            'none_accuracy_percent': mean(float(old[pair, dataset, role, int(r['subject']), int(r['seed'])]['CE_accuracy']) for r in matching)}
        if scores[small]['accuracy_percent'] <= scores[small]['none_accuracy_percent']:
            raise ValueError('Preserved recipe must exceed its student none reference')
        recipes.append({'pair': pair, 'dataset': dataset, 'subjects': 9,
                        'selected_profile': documents[0]['job']['profile'], **training[0],
                        'preprocessing': identities[0]['preprocessing'],
                        'resolved_model_config': identities[0]['resolved_model_config'],
                        'actual_epochs': 100, 'scores': scores,
                        'provenance': {'source_root': str(Path(own[0]['source']).parents[2]),
                                       'evaluation_files_sha256': digest({r['source']: sha(r['source']) for r in own})}})
    manifest = json.loads((BATCH1 / 'manifest.json').read_text())
    source_frozen = json.loads((Path(manifest['config']['output_root']) / 'frozen.json').read_text())
    output = {'method': 'dml_ds', 'scenario': 'within_subject_fewshot_30cal_70test', 'epochs': 100,
              'seeds': [666, 667, 668], 'calibration_fraction': .3, 'test_fraction': .7,
              'inner_validation_fraction': .2, 'inner_seed_offset': 81013,
              'selection_metric': 'student_validation_balanced_accuracy',
              'scheduler': 'epoch_cosine_no_warmup', 'gradient_clip_norm': 1.0,
              'auxiliary_ce_reduction': 'mean_of_two_heads', 'KL_temperature_squared_scaling': True,
              'independent_model_and_head_rng': True, 'cpu_threads': 1, 'num_workers': 0,
              'status': 'preserved_no_further_search', 'recipes': recipes,
              'provenance': {'candidate_yaml': 'configs/experiments/fewshot_dml_ds_parameter_batch1_v1.yaml',
                             'selection_json': str((BATCH1 / 'selection.json').relative_to(ROOT)),
                             'selection_sha256': sha(BATCH1 / 'selection.json'),
                             'subject_seed_csv_sha256': sha(BATCH1 / 'subject_seed_results.csv'),
                             'historical_reference_csv_sha256': sha(historical),
                             'runtime_sha256': source_frozen['runtime_sha256'],
                             'official_pretrained_weights': source_frozen['weights']},
              'notes': ['Resolved training fields are authoritative; nested adapter configs can contain unused default epochs/lr.',
                        'MIRepNet EA is refitted on the actual training subset, never copied across subjects.',
                        'These are exploratory development results; historical CE references use their original RNG recipes.']}
    text = yaml.safe_dump(output, allow_unicode=True, sort_keys=False)
    if RECIPES.exists() and RECIPES.read_text() != text:
        raise ValueError('Preserved recipes already exist with different identities')
    RECIPES.write_text(text)
    return output
