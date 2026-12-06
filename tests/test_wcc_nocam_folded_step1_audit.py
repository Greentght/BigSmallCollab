"""CPU-only algebra, provenance and reporting checks; no models or training."""
from itertools import product
import csv
import io
import json

from diagnostics import wcc_nocam_folded_step1_audit as audit
import numpy as np
import pytest


def test_folding_identity_covers_every_correctness_transition():
    y, main, aux, folded = np.array(list(product(range(3), repeat=4))).T
    result = audit.head_decomposition(y, main, aux, folded)
    terms = ('rescue_gain_pp', 'corruption_loss_pp',
             'both_wrong_rescue_pp', 'both_correct_loss_pp')
    assert all(result[k] > 0 for k in terms)
    signed = result[terms[0]] - result[terms[1]] + result[terms[2]] - result[terms[3]]
    assert result['folded_acc'] - result['main_acc'] == pytest.approx(signed, abs=1e-9)
    assert result['net_rescue_pp'] == pytest.approx(signed, abs=1e-9)
    assert sum(result[k] for k in ('both_correct_n', 'main_only_n', 'aux_only_n', 'both_wrong_n')) == len(y)
    assert result['rescue_rate'] == pytest.approx(1 / 3)
    assert result['corruption_rate'] == pytest.approx(2 / 3)
    assert result['asymmetry_ratio'] == pytest.approx(.5)
    assert result['oracle_acc'] == pytest.approx(100 * 5 / 9)
    assert result['cohens_kappa'] == pytest.approx(0)


@pytest.mark.parametrize('seed', [0, 17, 666])
def test_both_decomposition_identities_with_multiclass_predictions(seed):
    rng = np.random.default_rng(seed)
    y = np.tile(np.arange(4), 37)
    main, aux, folded, teacher = rng.integers(0, 4, size=(4, len(y)))
    h = audit.head_decomposition(y, main, aux, folded)
    assert h['net_rescue_pp'] == pytest.approx(h['net_folding_gain_pp'], abs=1e-9)
    d = audit.teacher_decomposition(y, main, folded, teacher)
    signed = (d['gain_teacher_correct_pp'] + d['gain_teacher_wrong_pp']
              - d['loss_teacher_wrong_pp'] - d['loss_teacher_correct_pp'])
    assert d['delta_vs_student_ce_pp'] == pytest.approx(signed, abs=1e-9)
    assert d['teacher_aligned_net_pp'] + d['beyond_teacher_net_pp'] == pytest.approx(signed, abs=1e-9)


def test_teacher_transfer_four_terms_and_conditional_agreement():
    y, student, arm, teacher = np.array(list(product(range(3), repeat=4))).T
    d = audit.teacher_decomposition(y, student, arm, teacher)
    assert d['gain_teacher_correct_pp'] == pytest.approx(100 * 2 / 27)
    assert d['gain_teacher_wrong_pp'] == pytest.approx(100 * 4 / 27)
    assert d['loss_teacher_wrong_pp'] == pytest.approx(100 * 4 / 27)
    assert d['loss_teacher_correct_pp'] == pytest.approx(100 * 2 / 27)
    c = audit.conditional_teacher_metrics(y, teacher, {'arm': arm})
    assert c['arm_acc_teacher_correct'] == pytest.approx(100 / 3)
    assert c['arm_acc_teacher_wrong'] == pytest.approx(100 / 3)
    assert c['arm_agreement_teacher_ce'] == pytest.approx(1 / 3)
    assert c['arm_teacher_correct_n'] == 27


def test_empty_quadrants_and_degenerate_kappa_remain_undefined():
    y = np.array([0, 1, 0, 1])
    d = audit.head_decomposition(y, y, y, y)
    assert d['rescue_rate'] is None and d['corruption_rate'] is None
    assert d['asymmetry_ratio'] is None and d['oracle_capture_ratio'] is None
    constant = audit.head_decomposition(y, np.zeros(4, int), np.zeros(4, int), np.zeros(4, int))
    assert constant['cohens_kappa'] is None
    c = audit.conditional_teacher_metrics(y, y, {'arm': y})
    assert c['arm_acc_teacher_wrong'] is None and c['arm_teacher_wrong_n'] == 0


def test_alignment_accepts_exact_order_only():
    audit.verify_alignment(['a', 'b'], [0, 1], ['a', 'b'], [0, 1])


@pytest.mark.parametrize('uids,y,other_uids,other_y,message', [
    (['a', 'b'], [0, 1], ['b', 'a'], [1, 0], 'ordered trial UID mismatch'),
    (['a', 'b'], [0, 1], ['a', 'b'], [1, 0], 'ordered y_true mismatch'),
    (['a', 'a'], [0, 1], ['a', 'a'], [0, 1], 'duplicate trial UID'),
    (['a', 'b'], [0, 1], ['a'], [0], 'ordered trial UID mismatch'),
    (['a'], [0, 1], ['a'], [0], 'invalid UID/label shape'),
    (['a', 'b'], [0., 1.], ['a', 'b'], [0, 1], 'labels must be integers'),
])
def test_alignment_rejects_mismatches(uids, y, other_uids, other_y, message):
    with pytest.raises(ValueError, match=message):
        audit.verify_alignment(uids, y, other_uids, other_y)


def paired_rows():
    a, b = [], []
    for subject, delta in enumerate((1., 3., -2., 4.)):
        for seed, perturbation in zip(audit.SEEDS, (-20., 5., 15.)):
            base = 50. + subject + (seed - 666)
            b.append(dict(subject=subject, seed=seed, score=base, trials=10 ** subject))
            a.append(dict(subject=subject, seed=seed, score=base + delta + perturbation,
                          trials=10 ** subject))
    return a, b


def test_aggregation_equal_subject_then_equal_seed_and_subject_paired_t_ci():
    a, b = paired_rows()
    result = audit.aggregate_metric(a, 'score', 4)
    assert result['mean'] == pytest.approx(54.)
    assert result['valid_runs'] == result['expected_runs'] == 12
    assert result['per_seed'] == pytest.approx({'666': 33., '667': 59., '668': 70.})
    ci = audit.paired_ci(a, list(reversed(b)), 'score', 4)
    assert ci['subject_deltas'] == pytest.approx([1., 3., -2., 4.])
    assert ci['mean'] == pytest.approx(1.5)
    half = 3.182446305284263 * np.std([1., 3., -2., 4.], ddof=1) / 2
    assert ci['ci95'] == pytest.approx([1.5 - half, 1.5 + half], abs=1e-9)
    assert (ci['n'], ci['df'], ci['positive'], ci['negative'], ci['zero']) == (4, 3, 3, 1, 0)


def test_report_preserves_sign_of_near_zero_ci_endpoint():
    text = audit.format_ci(dict(mean=-2.64, ci95=[-5.28, -.0038836143]))
    assert text == '-2.64 [-5.28, -0.003884]'
    assert audit.format_ci(dict(mean=None, ci95=None)) == 'NA'


@pytest.mark.parametrize('mutation,message', [
    ('missing', 'Incomplete subject/seed grid'),
    ('duplicate', 'Duplicate subject/seed record'),
    ('wrong_seed', 'Incomplete subject/seed grid'),
])
def test_aggregation_rejects_incomplete_or_duplicate_grids(mutation, message):
    a, _ = paired_rows()
    if mutation == 'missing':
        a.pop()
    elif mutation == 'duplicate':
        a.append(a[0])
    else:
        a[0]['seed'] = 999
    with pytest.raises(ValueError, match=message):
        audit.aggregate_metric(a, 'score', 4)


def test_optional_metrics_expose_counts_and_missing_pairs_do_not_get_ci():
    a, b = paired_rows()
    a[0]['score'] = None
    agg = audit.aggregate_metric(a, 'score', 4)
    assert agg['valid_runs'] == 11 and agg['mean'] is not None
    assert audit.paired_ci(a, b, 'score', 4)['ci95'] is None
    for row in a:
        if row['seed'] == 666:
            row['score'] = None
    assert audit.aggregate_metric(a, 'score', 4)['mean'] is None


def head_artifact():
    return audit.Artifact(
        doc={'identity': {}, 'reparameterization': {
            'alpha': .5, 'differing_predictions': 0, 'max_abs_logit_diff': 1e-7}},
        arrays={'y': np.array([0, 1, 2]), 'uids': np.array(['a', 'b', 'c']),
                'eegnet': np.array([0, 0, 2]), 'eegnet_aux': np.array([1, 1, 2]),
                'eegnet_folded': np.array([0, 1, 2])}, source={'path': 'synthetic'})


def test_missing_raw_logits_stays_null_through_head_audit_without_fabrication():
    artifact = head_artifact()
    assert audit.raw_candidates(artifact.doc, artifact.arrays, 3) == []
    _, _, detail = audit.read_heads(artifact, 'eegnet')
    for quadrants in detail['calibration'].values():
        for metric in quadrants.values():
            assert metric['raw_logits_retained'] is False
            assert metric['raw_probabilities_retained'] is False
            assert 'Step 2' in metric['deferred']
            assert all(metric[k] is None for k in ('ece', 'nll', 'mean_logit_margin', 'mean_entropy'))
            assert 'NaN' not in json.dumps(metric, allow_nan=False)


def test_retained_scores_calibrate_actual_logits_and_do_not_invent_probability_margin():
    y = np.array([0, 1])
    logits = np.array([[np.log(3), 0], [0, np.log(3)]])
    result = audit.calibration_metrics(y, logits=logits)
    assert result['raw_logits_retained'] is True
    assert result['ece'] == pytest.approx(.25)
    assert result['nll'] == pytest.approx(-np.log(.75))
    assert result['mean_logit_margin'] == pytest.approx(np.log(3))
    probabilities = audit.calibration_metrics(y, probs=np.array([[.75, .25], [.25, .75]]))
    assert probabilities['mean_logit_margin'] is None
    assert probabilities['nll'] == pytest.approx(result['nll'])
    empty = audit.calibration_metrics(y, logits=logits, mask=np.zeros(2, bool))
    assert empty['n'] == 0 and empty['ece'] is None


def test_diagnostic_aliases_and_missing_values_preserve_actual_scope():
    result = audit.normalize_diagnostic(dict(kd_loss=2., real_loss=1.5,
        shuffled_loss=3., kd_to_main_ratio=.2, teacher_entropy=.4,
        window_kl_per_bin=[1., 2., 3., 4.]))
    assert result['shuffled_minus_real_gap'] == 1.5
    assert result['auxiliary_to_main_ratio'] == .2
    assert result['window_kl_bin_4'] == 4.
    assert result['teacher_win_entropy'] is None and result['teacher_probe_acc'] is None
    missing = audit.normalize_diagnostic({'kd_loss': 2.})
    assert missing['shuffled_minus_real_gap'] is None
    assert missing['window_kl_bin_1'] is None
    with pytest.raises(ValueError, match='four nominal KL bins'):
        audit.normalize_diagnostic({'window_kl_per_bin': [1., 2.]})


def test_dynamic_cell_selection_and_snapshot_count_validation():
    first = dict(pair='cbramod_ifnet', dataset='BNCI2014001', complete=True)
    second = dict(pair='cbramod_eegnet', dataset='BNCI2014001', complete=False)
    matrix = dict(cells=[first, second], complete_cells=1)
    assert audit.complete_cells(matrix) == [first]
    second['complete'] = True
    with pytest.raises(ValueError, match='count is inconsistent'):
        audit.complete_cells(matrix)
    matrix['complete_cells'] = 2
    assert audit.complete_cells(matrix) == [first, second]
    matrix['cells'][1] = first.copy()
    with pytest.raises(ValueError, match='Duplicate matrix cell'):
        audit.complete_cells(matrix)


def test_reader_verifies_hashes_order_and_unchanged_sources(tmp_path):
    path = tmp_path / 'evaluation.json'
    path.write_text(json.dumps(dict(dataset='synthetic', identity={})))
    np.savez(tmp_path / 'predictions.npz', y=np.array([0, 1]), uids=np.array(['a', 'b']),
             eegnet=np.array([0, 0]))
    record = dict(path=str(path), evaluation_sha256=audit.sha_bytes(path.read_bytes()),
                  predictions_sha256=audit.sha_bytes(path.with_name('predictions.npz').read_bytes()))
    reader = audit.Reader()
    assert reader.read(record).y.tolist() == [0, 1]
    reader.verify_unchanged()
    with pytest.raises(ValueError, match='Source hash mismatch'):
        reader.read({**record, 'predictions_sha256': 'wrong'})
    path.write_text('{}')
    with pytest.raises(ValueError, match='Source changed during audit'):
        reader.verify_unchanged()


def test_export_uses_storage_guard_for_exact_six_reports_without_mutating_rows(tmp_path, monkeypatch):
    guarded = []
    def guard(path):
        guarded.append(path)
        return tmp_path / path.name
    monkeypatch.setattr(audit, 'require_report_output', guard)
    monkeypatch.setattr(audit, 'markdown_report', lambda summary: 'Synthetic report\n')
    summary = {'cells': [dict(cell='synthetic', runs=6, training_dynamics={
        'WCC no_cam': {'1': {'teacher_probe_acc': dict(mean=None, valid_runs=0)}}})]}
    diagnostics = [dict(cell='synthetic', epoch=1, teacher_probe_acc=None)]
    audit.write_reports(summary, [], [], diagnostics, [])
    expected = {'summary.json', 'cell_disagreement.csv', 'teacher_transfer_breakdown.csv',
                'training_diagnostics.csv', 'subject_profiles.csv', 'report.md'}
    assert {p.name for p in guarded} == expected
    assert all(p.parent == audit.REPORT_DIR for p in guarded)
    assert {p.name for p in tmp_path.iterdir()} == expected
    assert len(diagnostics) == 1
    rows = list(csv.DictReader(io.StringIO((tmp_path / 'training_diagnostics.csv').read_text())))
    assert [r['row_level'] for r in rows] == ['run', 'cell_mean']
    assert all(r['teacher_probe_acc'] == '' for r in rows)
    assert rows[1]['teacher_probe_acc_valid_runs'] == '0'


def test_correlations_are_subject_level_descriptive_and_keep_n_pvalues():
    profiles = [dict(cell='synthetic', subject=s, student_ce=float(s),
                     wcc_minus_student_ce_pp=float(s * s)) for s in range(5)]
    correlations = audit.descriptive_correlations(profiles)
    result = next(r for r in correlations if r['cell'] == 'synthetic' and r['predictor'] == 'student_ce')
    assert result['n'] == 5 and result['rho'] == pytest.approx(1.)
    assert result['pvalue'] is not None and 'descriptive/exploratory' in result['interpretation']
    assert next(r for r in correlations if r['predictor'] == 'training_grad_cosine')['n'] == 0


def test_architecture_contrast_reports_both_architectures_and_pending_cells():
    assert audit.architecture_contrast([])['status'] == 'pending complete cells'
    keys = ('student_ce', 'teacher_ce', 'wcc_main', 's_cam', 'wcc_folded',
            'wcc_minus_student_ce_pp', 'wcc_minus_aux_folded_pp', 'wcc_disagreement',
            'rescue_rate', 'corruption_rate')
    cells = [dict(cell=name, metrics={k: {'mean': score} for k in keys}) for name, score in
             [('cbramod_ifnet/BNCI2014001', 74.6), ('cbramod_eegnet/BNCI2014001', 56.6)]]
    result = audit.architecture_contrast(cells)
    assert result['ifnet_minus_eegnet_s_cam_pp'] == pytest.approx(18.)
    assert 'Post-hoc' in result['interpretation']


def test_standalone_rejects_high_priority_and_any_torch_import(monkeypatch):
    monkeypatch.setattr(audit.os, 'getpriority', lambda *args: 0)
    with pytest.raises(RuntimeError, match='nice -n 10'):
        audit.main()
    monkeypatch.setattr(audit.os, 'getpriority', lambda *args: 10)
    monkeypatch.setitem(audit.sys.modules, 'torch', object())
    with pytest.raises(RuntimeError, match='must not import torch'):
        audit.main()
    assert all(audit.os.environ[k] == '1' for k in audit.THREAD_KEYS)
    assert audit.os.environ['CUDA_VISIBLE_DEVICES'] == ''


def test_end_to_end_retained_anchor_audit_and_six_reports(tmp_path, monkeypatch):
    """Exercise real JSON/NPZ/hash/alignment readers, all analyses and Markdown."""
    pair, dataset = 'cbramod_ifnet', 'BNCI2014001'
    y = np.array([0, 1, 2, 1])
    teacher = np.array([0, 1, 0, 1])
    baseline = np.array([0, 0, 2, 0])
    rows = {arm: [] for arm in (*audit.ARMS.values(), 'student_ce', 'teacher_ce')}
    historical = {method: {'rows': []} for method in ('WCC-KD no_cam', 'WCC-KD v1', 'CE+CAM')}
    old = []
    original_hashes = {}
    acc = lambda v: float(np.mean(v == y) * 100)
    for subject in range(2):
        for seed in audit.SEEDS:
            specs = {
                'CE': (baseline, None, None),
                'WCC no_cam': (np.array([0, 0, 2, 1]), y, y),
                'Aux-FC': (baseline, teacher, np.array([0, 1, 2, 0])),
                'Direct fc KD': (np.array([0, 1, 2, 0]), None, None),
                'WCC-KD v1': (baseline, y, np.array([0, 1, 2, 0])),
                'CE+CAM': (baseline, y, np.array([0, 1, 2, 0])),
            }
            for method, (main, aux, folded) in specs.items():
                folder = tmp_path / method / f'{subject}_{seed}'
                folder.mkdir(parents=True)
                path = folder / 'evaluation.json'
                doc = dict(dataset=dataset, subject=subject, seed=seed, identity={},
                    reparameterization=dict(alpha=.5, differing_predictions=0, max_abs_logit_diff=1e-7),
                    diagnostics=[dict(epoch=e, scope='calibration_training_batch', kd_loss=1.,
                        shuffled_loss=1.2, mean_gate=.5, grad_cosine=None if e <= 10 else -.1,
                        auxiliary_to_main_ratio=0. if e <= 10 else .2) for e in audit.EPOCHS])
                path.write_text(json.dumps(doc))
                arrays = dict(y=y, uids=np.array(['a', 'b', 'c', 'd']), cbramod=teacher, ifnet=main)
                if aux is not None:
                    arrays.update(ifnet_aux=aux, ifnet_folded=folded)
                np.savez(folder / 'predictions.npz', **arrays)
                source = dict(path=str(path), evaluation_sha256=audit.sha_bytes(path.read_bytes()),
                    predictions_sha256=audit.sha_bytes((folder / 'predictions.npz').read_bytes()))
                original_hashes[path] = source['evaluation_sha256']
                original_hashes[folder / 'predictions.npz'] = source['predictions_sha256']
                row = dict(subject=subject, seed=seed, source=source, accuracy=acc(main))
                if method == 'CE':
                    rows['student_ce'].append(row)
                    rows['teacher_ce'].append({**row, 'accuracy': acc(teacher)})
                elif method in audit.ARMS:
                    if aux is not None:
                        row.update(accuracy=acc(folded), main={'accuracy': acc(main)}, aux={'accuracy': acc(aux)})
                    rows[audit.ARMS[method]].append(row)
                    if method == 'WCC no_cam':
                        historical['WCC-KD no_cam']['rows'].append(row)
                else:
                    row['student'] = dict(accuracy=acc(main), cam_aux_accuracy=acc(aux), avg_head_accuracy=acc(folded))
                    historical[method]['rows'].append(row)
                    if method == 'WCC-KD v1':
                        old.append(row)
    cell = dict(pair=pair, dataset=dataset, complete=True, expected_per_arm=6,
                completed_per_arm={arm: 6 for arm in audit.ARMS.values()}, rows=rows)
    inputs = {
        audit.INPUTS[0]: dict(cells=[cell, dict(pair='pending', dataset='AlexMI', complete=False)],
                             complete_cells=1, complete_jobs=18),
        audit.INPUTS[1]: {'pairs': {pair + '/' + dataset: {'methods': historical}}},
        audit.INPUTS[2]: {'pairs': {pair + '/' + dataset: {'methods': {'window_cam_kd': {'rows': old}}}}},
    }
    monkeypatch.setattr(audit, 'snapshot_inputs', lambda: (inputs, {}))
    monkeypatch.setitem(audit.SUBJECTS, dataset, 2)
    reports = audit.execute()
    summary, heads, transfer, diagnostics, profiles = reports
    assert summary['completed_cell_count'] == 1 and summary['total_cell_count'] == 2
    assert summary['completed_subject_seed_groups'] == 6 and summary['alignment_checks'] == 42
    assert summary['raw_logits_retained'] is False
    assert summary['resource_audit']['torch_imported'] is False
    c = summary['cells'][0]
    assert c['metrics']['wcc_minus_student_ce_pp']['mean'] == 50.
    assert c['nocam_minus_ce_cam']['folded_acc']['mean'] == 25.
    assert c['nocam_minus_v1']['epoch_100_teacher_probe_acc']['mean'] is None
    assert len(heads) == 4 and len(transfer) == 3 and len(profiles) == 2
    assert len(diagnostics) == 120
    output = tmp_path / 'reports'
    monkeypatch.setattr(audit, 'require_report_output', lambda path: output / path.name)
    audit.write_reports(*reports)
    assert len(list(output.iterdir())) == 6
    assert 'no_cam minus CE+CAM' in (output / 'report.md').read_text()
    assert 'Architecture contrast' in (output / 'report.md').read_text()
    assert all(audit.sha_bytes(path.read_bytes()) == digest for path, digest in original_hashes.items())
