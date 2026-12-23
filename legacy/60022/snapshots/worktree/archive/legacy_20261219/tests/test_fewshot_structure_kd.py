import numpy as np
import torch
import torch.nn as nn

from collab import distill
from experiments.distill import run_fewshot_structure_kd as runner


class ToyNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.feature = nn.Linear(2, 4)
        self.bn = nn.BatchNorm1d(4)
        self.dropout = nn.Dropout(0.35)
        self.classifier = nn.Linear(4, num_classes)

    def forward(self, x, return_features=False):
        value = self.feature(x.mean(dim=-1))
        value = self.bn(value)
        value = torch.tanh(value)
        logits = self.classifier(self.dropout(value))
        return (value, logits) if return_features else logits


class ToyAdapter:
    device = torch.device('cpu')

    def __init__(self):
        self.cfg = {'batch_size': 4}

    def build(self, num_classes):
        return ToyNet(num_classes)

    @staticmethod
    def preprocess(x):
        return torch.as_tensor(np.asarray(x), dtype=torch.float32)

    @staticmethod
    def forward(model, x):
        return model(x, return_features=True)

    @torch.no_grad()
    def infer(self, model, x):
        model.eval()
        features, logits = [], []
        x = self.preprocess(x)
        for start in range(0, len(x), self.cfg['batch_size']):
            feat, logit = model(x[start:start + self.cfg['batch_size']],
                                return_features=True)
            features.append(feat.cpu().numpy())
            logits.append(logit.cpu().numpy())
        return np.concatenate(features), np.concatenate(logits)


def _toy_data():
    rng = np.random.default_rng(17)
    y = np.asarray([0, 1] * 4, dtype=np.int64)
    x = rng.normal(size=(8, 2, 12)).astype(np.float32)
    x[y == 1, 0] += 0.8
    x[y == 0, 1] += 0.4
    teacher_logits = np.stack([1.0 - y, y], axis=1).astype(np.float32)
    teacher_features = rng.normal(size=(8, 3)).astype(np.float32)
    return x, y, teacher_features, teacher_logits


def test_three_losses_train_with_gradients_and_shared_batch_order():
    x, y, teacher_features, teacher_logits = _toy_data()
    adapter = ToyAdapter()
    torch.manual_seed(666)
    initial = {name: value.detach().clone()
               for name, value in adapter.build(2).state_dict().items()}
    results = {}
    for method in runner.METHODS:
        kwargs = runner._method_kwargs(
            method, {'lam_kd': 0.25, 'temperature': 2.0},
            runner._load_yaml(runner.DEFAULT_CONFIG)['method_parameters'][method],
            666, 'BNCI2014004', 'mirepnet', 'ifnet', 0)
        preds, details = distill.distill_student(
            adapter, 2, x, y, teacher_features, teacher_logits,
            x[:4], epochs=2, lr=0.01, weight_decay=0.0,
            batch_size=4, initial_state_dict=initial, sample_uid=np.column_stack(
                (np.zeros(8, dtype=np.int64), np.arange(8, dtype=np.int64))),
            **kwargs)
        assert preds.shape == (4,)
        assert np.isfinite(preds).all()
        assert details['gradient_checks_passed']
        assert details['gradient_batches_checked'] == 4
        results[method] = details
    hashes = [results[method]['batch_order_hashes'] for method in runner.METHODS]
    assert hashes[0] == hashes[1] == hashes[2]
    assert len(results['kd_proto']['training_history']) == 2
    assert results['kd_proto']['training_history'][-1]['total_loss'] > 0
    assert results['kd_relation']['ea_kd_history'] == []
    assert results['kd_relation']['relational_history']
    ea = results['ea_kd']['ea_kd_history'][-1]
    assert ea['sample_count'] == 8
    assert ea['effective_sample_size'] > 0
    assert ea['weight_denominator_sum'] > 0
    assert np.isfinite(ea['mean_scaled_ea_kd_contribution'])


def test_calibration_split_is_stratified_and_reuses_source_uids():
    class Source:
        subjects = np.repeat([0, 1], 20)
        y = np.tile(np.asarray([0, 1] * 10), 2)
        x = np.arange(40 * 2 * 8, dtype=np.float32).reshape(40, 2, 8)
        sample_uid = np.column_stack((subjects, np.tile(np.arange(20), 2)))
        trial_uid = np.asarray([f'trial-{i}' for i in range(40)])

    first = runner._split_subject(Source, 'BNCI2014004', 0, 666, .30, .70)
    second = runner._split_subject(Source, 'BNCI2014004', 0, 666, .30, .70)
    assert len(first['y_cal']) == 6
    assert len(first['y_test']) == 14
    assert np.bincount(first['y_cal'], minlength=2).tolist() == [3, 3]
    assert np.array_equal(first['uid_cal'], second['uid_cal'])
    assert np.array_equal(first['uid_test'], second['uid_test'])
    assert not set(map(tuple, first['uid_cal'])) & set(map(tuple, first['uid_test']))


def test_model_input_cache_identity_reuse_and_rebuild(tmp_path):
    identity = {'dataset': 'toy', 'policy': 'fixed'}
    directory = tmp_path / 'cache'
    arrays = {'X_cal': np.arange(6, dtype=np.float32).reshape(3, 2)}
    runner._write_cache(directory, 'model_inputs', identity, arrays, {})
    cached, reason = runner._read_cache(directory, identity, 'model_inputs')
    assert reason == ''
    assert np.array_equal(cached[0]['X_cal'], arrays['X_cal'])
    mismatch, reason = runner._read_cache(
        directory, {'dataset': 'toy', 'policy': 'changed'}, 'model_inputs')
    assert mismatch is None
    assert reason == 'manifest identity differs'


def test_resolved_budget_and_student_method_mapping():
    resolved = runner.resolve_experiment(runner.DEFAULT_CONFIG, run_id='unit-test')
    assert resolved['scope']['subject_task_units'] == 47
    assert resolved['scope']['new_student_fits'] == 2538
    assert resolved['scope']['new_fits_per_method'] == 846
    assert resolved['scope']['teacher_finetune_upper_bound'] == 282
    assert runner._method_kwargs(
        'kd_relation', {'lam_kd': .5, 'temperature': 2},
        resolved['method_parameters']['kd_relation'], 666,
        'BNCI2014004', 'mirepnet', 'ifnet', 0)['relational'] == {
            'mode': 'intra_inter', 'lam_intra': .25, 'lam_inter': .25}


def test_historical_pairing_requires_exact_saved_uid_and_training_fields():
    from experiments.distill import summarize_fewshot_structure_kd as summary

    resolved = {
        'scope': {'seeds': [666], 'methods': ['kd_proto']},
        'dataset_configs': {'BNCI2014004': {'keys': [0, 1]}},
        'student_configs': {'BNCI2014004/ifnet': {}},
        'kd_parameters': {'mirepnet': {'ifnet': {'lam_kd': 0.5,
                                                  'temperature': 2.0}}},
    }
    old_rows, new_rows = [], []
    for subject in (1, 2):
        old_rows.append({
            'protocol': 'fewshot', 'subject': subject, 'seed': 666,
            'n_test': 14, 'train_uid_sha256': f'train-{subject}',
            'test_uid_sha256': f'test-{subject}', 'epochs': 100,
            'lr': 0.001, 'batch_size': 16, 'weight_decay': 0.01,
            'optimizer': 'adamw', 'scheduler': 'CosineAnnealingLR',
            'lambda_kd': 0.5, 'temperature': 2.0,
            'initial_state_sha256': f'init-{subject}',
        })
        new_rows.append({
            'dataset': 'BNCI2014004', 'teacher': 'mirepnet',
            'student': 'ifnet', 'method': 'kd_proto',
            'protocol': 'fewshot', 'subject': subject, 'seed': 666,
            'n_test': 14, 'train_uid_sha256': f'train-{subject}',
            'test_uid_sha256': f'test-{subject}', 'epochs': 100,
            'lr': 0.001, 'batch_size': 16, 'weight_decay': 0.01,
            'optimizer': 'adamw',
            'scheduler': 'CosineAnnealingLR stepped once at epoch end',
            'lambda_kd': 0.5, 'temperature': 2.0,
            'initial_state_sha256': f'init-{subject}',
        })
    reference = {'matchable': True, 'method_rows': old_rows, 'reason': 'metadata present'}
    matched, _ = summary._strict_history_match(
        resolved, 'BNCI2014004', 'mirepnet', 'ifnet', 'KD', reference,
        new_rows, new_method='kd_proto')
    assert matched
    new_rows[1]['test_uid_sha256'] = 'wrong-split'
    matched, reason = summary._strict_history_match(
        resolved, 'BNCI2014004', 'mirepnet', 'ifnet', 'KD', reference,
        new_rows, new_method='kd_proto')
    assert not matched
    assert 'uid_sha256 mismatch' in reason
