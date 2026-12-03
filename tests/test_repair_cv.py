import copy
from fractions import Fraction
import json

import numpy as np
import pytest
import torch

from experiments.bidir import repair_cv_protocol as p
from experiments.bidir.final_dml_config import load
from experiments.bidir.run_repair_cv import LogitCapture, cross_entropy


def test_three_folds_rotate_every_calibration_trial_once_and_never_use_test():
    c = p.settings()
    outer = dict(y_cal=np.array([0] * 7 + [1] * 8), trial_uid_cal=np.array([f'cal{i}' for i in range(15)]),
                 x_cal_raw=np.arange(30).reshape(15, 2), y_test=np.array([1, 0]),
                 x_test_raw=np.zeros((2, 2)), trial_uid_test=np.array(['test0', 'test1']))
    for seed in c['seeds']:
        seen = []
        for k in range(3):
            split = p.split_calibration(outer, seed, c, k, 'search')
            assert set(split['y_cal']) == set(split['y_test']) == {0, 1}
            assert len(split['y_cal']) == 10 and len(split['y_test']) == 5
            assert not set(split['trial_uid_test']) & set(outer['trial_uid_test'])
            seen.extend(split['trial_uid_test'])
            again = p.split_calibration(outer, seed, c, k, 'search')
            np.testing.assert_array_equal(again['trial_uid_test'], split['trial_uid_test'])
        assert sorted(seen) == sorted(outer['trial_uid_cal'])
    assert p.split_calibration(outer, 666, c, None, 'final') is outer
    with pytest.raises(ValueError, match='Every class'):
        p.folds([0, 0, 1, 1, 1], 666, c)


def test_cv_job_counts_seed_budget_and_refits():
    c = p.settings(); document = load()
    f = dict(recipes={x['pair'] + ':' + x['dataset']: document[x['dataset']][p.label(x['pair'])] for x in c['cases']})
    d = p.make_jobs(c, f, 'D')
    selection_d = dict(selected={x['pair'] + ':' + x['dataset']: dict(profile='D0', parameters=next(
        s['parameters'] for s in d if s['pair'] == x['pair'] and s['dataset'] == x['dataset'] and s['profile'] == 'D0'))
        for x in c['cases'] if 'D' in x['stages']})
    b = p.make_jobs(c, f, 'B', selection_d)
    selection_b = dict(selected={x['pair'] + ':' + x['dataset']: dict(profile='B0', parameters=next(
        s['parameters'] for s in b if s['pair'] == x['pair'] and s['dataset'] == x['dataset'] and s['profile'] == 'B0'))
        for x in c['cases'] if 'B' in x['stages']})
    final = p.final_jobs(c, f, selection_d, selection_b)
    assert len(d) == len(b) == 1575 and len(final) == 237
    assert len({s['id'] for s in d + b + final}) == 3387
    for s in d + b + final:
        assert s['method'] in ('dml_ds', 'dml_ds_at') and s['epochs'] == 100
        assert s['seed'] in [666, 667, 668]
    assert {s['inner_fold'] for s in d + b} == {0, 1, 2}
    assert all('inner_fold' not in s for s in final)


def test_ties_use_validation_cross_entropy_then_frozen_order():
    scores = dict(D0=dict(accuracy=Fraction(50), cross_entropy=.6),
                  D1=dict(accuracy=Fraction(50), cross_entropy=.4),
                  D2=dict(accuracy=Fraction(50), cross_entropy=.4))
    assert p.choose(scores) == 'D1'
    scores['D0']['accuracy'] = Fraction(51)
    assert p.choose(scores) == 'D0'


def test_saved_logits_capture_real_eval_without_extra_forward_or_rng():
    class Adapter:
        calls = 0
        def forward(self, model, x):
            self.calls += 1
            return x, model(x)
    model = torch.nn.Linear(3, 2); adapter = Adapter(); capture = LogitCapture(['small'])
    capture.wrap(adapter, 'small'); x = torch.randn(5, 3)
    model.train(); adapter.forward(model, x)
    assert not capture.parts['small']
    model.eval(); state = torch.get_rng_state().clone()
    with torch.no_grad():
        logits = adapter.forward(model, x)[1]
    saved = capture.enrich(dict(y=np.array([0, 1, 0, 1, 0]), small=logits.argmax(1).numpy()))
    assert adapter.calls == 2 and torch.equal(state, torch.get_rng_state())
    np.testing.assert_array_equal(saved['logits__small'], logits.numpy())
    expected = torch.nn.functional.cross_entropy(logits.double(), torch.tensor(saved['y'])).item()
    assert cross_entropy(saved['logits__small'], saved['y'])['mean'] == pytest.approx(expected)


def test_oof_aggregation_pools_unequal_folds_and_rejects_duplicate_uids(tmp_path, monkeypatch):
    c = dict(seeds=[666], inner_folds=3); case = dict(pair='big_small', dataset='demo', subjects=1)
    splits = [['a', 'b', 'c'], ['d', 'e'], ['f', 'g']]
    f = dict(inner_splits={'demo:0:666': dict(calibration_uids=list('abcdefg'),
            folds=[dict(validation_uids=uids) for uids in splits])})
    jobs = []; outputs = {}
    for k, uids in enumerate(splits):
        out = tmp_path / str(k); out.mkdir(); outputs[k] = out
        y = np.array(([0, 1, 0] if k == 0 else [0, 1]))
        pred = y if k else 1 - y
        np.savez_compressed(out / 'predictions.npz', uids=uids, y=y, big=pred, small=pred)
        (out / 'evaluation.json').write_text(json.dumps(dict(validation_cross_entropy={
            model: dict(sum=len(y) * (k + 1)) for model in ['big', 'small']})))
        jobs.append(dict(subject=0, seed=666, inner_fold=k, phase='search', dataset='demo'))
    monkeypatch.setattr(p, 'complete', lambda *_: True)
    monkeypatch.setattr(p, 'folder', lambda root, s: outputs[s['inner_fold']])
    metrics = p.oof_metrics(c, f, tmp_path, case, jobs)['small']
    assert metrics['accuracy'] == Fraction(400, 7)
    assert metrics['cross_entropy'] == pytest.approx(13 / 7)
    broken = copy.deepcopy(f); broken['inner_splits']['demo:0:666']['folds'][2]['validation_uids'] = ['e', 'g']
    with pytest.raises(ValueError, match='frozen inner fold'):
        p.oof_metrics(c, broken, tmp_path, case, jobs)
