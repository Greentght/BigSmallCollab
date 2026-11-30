import copy
import json

import pytest
import yaml

from experiments.bidir import param_batch2_protocol as protocol
from experiments.bidir.dml_parameter_catalog import entries, validate


def retain(root, spec, score):
    out = protocol.folder(root, spec); out.mkdir(parents=True)
    (out / 'predictions.npz').write_bytes(b'retained-predictions-no-weights')
    doc = dict(job=spec, epochs=100, method='dml_ds', evaluation_scope='validation',
               models={'ifnet': {'balanced_accuracy': score}}, outer_test_score=100-score)
    protocol.write_json(out / 'evaluation.json', doc)
    protocol.write_json(out / 'completion.json', dict(job_id=spec['id'],
        evaluation_sha256=protocol.sha(out / 'evaluation.json'), predictions_sha256=protocol.sha(out / 'predictions.npz')))


def test_only_five_failed_settings_and_four_preserved_successes():
    cfg = protocol.settings()
    assert sum(c['subjects'] * 3 for c in cfg['cases']) == 141
    assert sum(len(c['profiles']) * c['subjects'] * 3 for c in cfg['cases']) == 846
    saved = yaml.safe_load(protocol.RECIPES.read_text())
    validate(saved)
    fixed = [(ds, p) for ds, _, p in entries(saved) if p['parameter_status'] == 'fixed']
    assert len(fixed) in (40, 45)
    pending = {(p['teacher_model_name'].lower() + '_' + p['student_model_name'].lower(), ds)
               for ds, _, p in entries(saved) if p['parameter_status'] == 'tuning_in_progress'}
    assert pending == ({(c['pair'], c['dataset']) for c in cfg['cases']} if len(fixed) == 40 else set())
    for _, _, p in entries(saved):
        assert p['epochs'] == 100 and p['student']['lr'] > 0
    for c in cfg['cases']:
        base = c['profiles']['L0']
        for p in c['profiles'].values():
            assert min(p['alpha'], p['weight'], p['weight_big']) > 0
            assert p['weight_big'] == base['weight_big']
            assert p['temperature'] == base['temperature'] and p['batch_size'] == base['batch_size']


def test_native_batch_reference_is_reused_without_retraining(tmp_path):
    cfg = protocol.settings(); case = next(c for c in cfg['cases'] if c['pair'] == 'mirepnet_adfcnn')
    spec = protocol.job(cfg, 'frozen', case, 0, 666, 'L0')
    assert spec['batch_size'] == 8 and protocol.complete(tmp_path, spec)
    assert not protocol.folder(tmp_path, spec).exists()
    altered = copy.deepcopy(spec); altered['weight'] *= 2
    with pytest.raises(ValueError, match='parameter differs'):
        protocol.complete(tmp_path, altered)


def test_selection_requires_validation_and_complete_three_seeds(tmp_path):
    cfg = protocol.settings(); cfg['cases'] = [copy.deepcopy(cfg['cases'][0])]
    case = cfg['cases'][0]; case['subjects'] = 1
    case['profiles'] = {k: v for k, v in case['profiles'].items() if k in ('L1', 'L2')}
    jobs = []
    for profile, score in [('L1', 40.), ('L2', 60.)]:
        for seed in cfg['seeds']:
            spec = protocol.job(cfg, 'frozen', case, 0, seed, profile)
            jobs.append(spec); retain(tmp_path, spec, score)
    final = protocol.select(cfg, tmp_path, jobs, 'frozen')
    assert list(final['selection']['selected'].values()) == ['L2']
    assert len(final['jobs']) == 3 and not final['selection']['test_data_used']
    assert all(s['phase'] == 'final' and s['alpha'] > 0 and s['weight'] > 0 and s['weight_big'] > 0 for s in final['jobs'])
    with pytest.raises(ValueError, match='full subject/seed'):
        protocol.select(cfg, tmp_path, jobs[:-1], 'frozen')
    path = protocol.result_path(tmp_path, jobs[0]); doc = json.loads(path.read_text())
    doc['evaluation_scope'] = 'test'; protocol.write_json(path, doc)
    protocol.write_json(path.with_name('completion.json'), dict(job_id=jobs[0]['id'],
        evaluation_sha256=protocol.sha(path), predictions_sha256=protocol.sha(path.with_name('predictions.npz'))))
    with pytest.raises(ValueError):
        protocol.select(cfg, tmp_path, jobs, 'frozen')


def test_equal_validation_prefers_the_retained_recipe(tmp_path, monkeypatch):
    cfg = protocol.settings(); cfg['cases'] = [copy.deepcopy(cfg['cases'][0])]
    case = cfg['cases'][0]; case['subjects'] = 1
    case['profiles'] = {k: v for k, v in case['profiles'].items() if k in ('L0', 'L1')}
    # Synthetic records avoid accessing outer tests even when final L0 is retained.
    monkeypatch.setattr(protocol, 'source_record', lambda *a: {})
    jobs = []
    for profile in case['profiles']:
        for seed in cfg['seeds']:
            spec = protocol.job(cfg, 'frozen', case, 0, seed, profile)
            spec.pop('reuse', None); spec['id'] = protocol.digest({k: v for k, v in spec.items() if k != 'id'})
            jobs.append(spec); retain(tmp_path, spec, 60.)
    final = protocol.select(cfg, tmp_path, jobs, 'frozen')
    assert list(final['selection']['selected'].values()) == ['L0']
