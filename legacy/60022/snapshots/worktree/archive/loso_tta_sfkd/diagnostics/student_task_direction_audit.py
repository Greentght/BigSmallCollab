"""Read-only FM comparison and native-CE student task-direction LOSO audit."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
             'TORCH_NUM_THREADS', 'TORCH_NUM_INTEROP_THREADS', 'BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[_key] = '1'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import argparse
import copy
from contextlib import contextmanager
import csv
import fcntl
import io
import json
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import torch
from scipy.stats import t as student_t
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler

from experiments.loso import run_identity_collab_stage1 as stage
from experiments.storage import DATA_CACHE_ROOT, RESULTS_ROOT, REPORTS_ROOT, require_external_output, require_report_output
from diagnostics import frozen_fm_identity_audit as frozen
from diagnostics.frozen_fm_ea_audit import per_subject_ea, EA_CONFIG
from models import get_adapter

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = 'student_task_direction_audit_v1'
ARTIFACTS = RESULTS_ROOT / 'loso' / EXPERIMENT
CACHE = DATA_CACHE_ROOT / EXPERIMENT
REPORT = REPORTS_ROOT / EXPERIMENT
DATASETS, STUDENTS, SEEDS = stage.DATASETS, stage.STUDENTS, stage.SEEDS
CONDITIONS = ('student_native', 'student_ea')
VARIANTS = ('mirepnet_no_ea', 'mirepnet_ea', 'cbramod_spatial_preserve', 'cbramod_ea_spatial_preserve')
GPUS = (0, 2, 5)
PROTOCOL = dict(epochs=100, seeds=list(SEEDS), source_subjects=8, target_subjects=1,
    optimizer='AdamW', grad_clip_norm=1.0, schedule='CosineAnnealingLR_epoch_end',
    batch_shuffle='CPU_torch_Generator_seed_native_randperm_per_epoch',
    snapshots=[0, 100], geometry_spaces=['raw', 'source_standardized'],
    standardization='source_trials_only_StandardScaler_ddof0',
    identity_basis='unweighted_source_subject_centroids_centered_across_8_subjects_SVD_rank_tol',
    within_class_spread='sqrt(mean_trials(sum_coordinates((H-mu_subject_class)**2)))',
    split_half_repeats=20, split_half_seed=666, split_half='stratified_disjoint_halves_each_class_no_discard',
    source_direction='mean_of_8_unit_task_vectors_then_cosine',
    norm_max_min_ratio='max_over_9_subject_task_norms/min_over_9_within_each_fold_coordinate_system',
    oracle_center='same_fitted_head(H_test-mu_target+mu_train); diagnostic_uses_unlabeled_target_mean',
    teacher_probe='source_StandardScaler_RidgeClassifier_alpha1_lsqr_tol1e-5_maxiter2000',
    teacher_probe_accuracy='same_stage0_scaled_probe_reported_in_both_geometry_spaces',
    student_accuracy='native_CE_head_not_refitted_for_standardized_geometry',
    num_workers=0, cpu_threads=1, deterministic_algorithms=True, teacher_forward_calls=0,
    diagnostic_selection='none; target_label_geometry_is_posthoc_not_training',
    allowed_gpus=list(GPUS), minimum_free_mib=8192)
METRICS = ('target_to_source_cos', 'target_to_source_angle_deg', 'target_to_clf_cos',
    'target_to_clf_angle_deg', 'source_pairwise_cos', 'source_pairwise_angle_deg',
    'target_split_half_cos', 'target_norm', 'target_snr', 'target_id_overlap',
    'norm_max_min_ratio', 'loso_acc', 'loso_acc_oracle_center')


def read_json(path):
    return json.loads(Path(path).read_text())


def implementation():
    files = stage.implementation()
    for path in (Path(__file__), ROOT/'diagnostics/frozen_fm_identity_audit.py',
                 ROOT/'diagnostics/frozen_fm_ea_audit.py'):
        files[str(path.relative_to(ROOT))] = stage.sha_file(path)
    return files


def cosine(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    denominator = np.linalg.norm(a)*np.linalg.norm(b)
    return None if denominator == 0 else float(np.clip(np.dot(a, b)/denominator, -1., 1.))


def angle(a, b):
    value = cosine(a, b)
    return None if value is None else float(np.degrees(np.arccos(value)))


def source_coordinates(h, subjects, held_out):
    """The target contributes to neither the scaler nor the identity basis."""
    h = np.asarray(h, dtype=np.float64)
    subjects = np.asarray(subjects)
    train = subjects != held_out
    if len(np.unique(subjects[train])) < 2 or not train.any():
        raise ValueError('insufficient source subjects')
    scaler = StandardScaler().fit(h[train])
    return scaler


def identity_basis(h_source, source_subjects):
    h_source = np.asarray(h_source, dtype=np.float64)
    means = np.stack([h_source[source_subjects == v].mean(0) for v in np.unique(source_subjects)])
    centered = means-means.mean(0)
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    tolerance = singular[0]*max(centered.shape)*np.finfo(np.float64).eps if len(singular) else 0.
    return vt[singular > tolerance].T


def task_direction(h, y):
    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError('both canonical classes required')
    return h[y == 1].mean(0)-h[y == 0].mean(0)


def split_halves(y):
    rng = np.random.default_rng(PROTOCOL['split_half_seed'])
    result = []
    for _ in range(PROTOCOL['split_half_repeats']):
        halves = [[], []]
        for label in (0, 1):
            rows = rng.permutation(np.flatnonzero(y == label))
            if len(rows) < 2:
                raise ValueError('split-half needs >=2 trials/class')
            middle = len(rows)//2
            halves[0].extend(rows[:middle])
            halves[1].extend(rows[middle:])
        result.append(tuple(np.asarray(v, dtype=np.int64) for v in halves))
    return result


def geometry(h, y, subjects, held_out, weight=None):
    h = np.asarray(h, dtype=np.float64)
    source_subjects = np.unique(subjects[subjects != held_out])
    if len(source_subjects) != 8 or not np.array_equal(np.unique(subjects), np.arange(9)):
        raise ValueError('geometry requires exactly 8 seen and 1 unseen subjects')
    directions = np.stack([task_direction(h[subjects == v], y[subjects == v]) for v in range(9)])
    norms = np.linalg.norm(directions, axis=1)
    if np.any(norms == 0):
        raise ValueError('undefined zero subject task direction')
    units = directions/norms[:, None]
    target = directions[held_out]
    source = units[source_subjects].mean(0)
    pairwise = [(cosine(directions[a], directions[b]), angle(directions[a], directions[b]))
                for i, a in enumerate(source_subjects) for b in source_subjects[i+1:]]
    ht, yt = h[subjects == held_out], y[subjects == held_out]
    draws = split_halves(yt)
    split = [cosine(task_direction(ht[a], yt[a]), task_direction(ht[b], yt[b])) for a, b in draws]
    if any(v is None for v in split):
        raise ValueError('undefined split-half direction')
    class_mean = np.stack([ht[yt == c].mean(0) for c in (0, 1)])
    spread = float(np.sqrt(np.mean(np.sum((ht-class_mean[yt])**2, axis=1))))
    basis = identity_basis(h[subjects != held_out], subjects[subjects != held_out])
    result = dict(target_to_source_cos=cosine(target, source), target_to_source_angle_deg=angle(target, source),
        target_to_clf_cos=None if weight is None else cosine(target, weight),
        target_to_clf_angle_deg=None if weight is None else angle(target, weight),
        source_pairwise_cos=float(np.mean([p[0] for p in pairwise])),
        source_pairwise_angle_deg=float(np.mean([p[1] for p in pairwise])),
        target_split_half_cos=float(np.mean(split)), target_norm=float(norms[held_out]),
        target_snr=None if spread == 0 else float(norms[held_out]/spread),
        target_id_overlap=float(np.linalg.norm(basis.T@units[held_out])),
        norm_max_min_ratio=float(norms.max()/norms.min()), identity_rank=basis.shape[1],
        target_within_class_spread=spread)
    evidence = dict(directions=directions, subject_norms=norms, identity_basis=basis,
        split_half_cos=np.asarray(split), split_half_a=np.stack([a for a, _ in draws]),
        split_half_b=np.stack([b for _, b in draws]))
    return result, evidence


@contextmanager
def isolated_inspection(model):
    """Eval forwards may renorm weights: restore tensors, module modes and all RNGs."""
    state = copy.deepcopy(model.state_dict())
    modes = {m: m.training for m in model.modules()}
    cpu = torch.get_rng_state().clone()
    cuda = torch.cuda.get_rng_state().clone() if torch.cuda.is_initialized() else None
    numpy, python = np.random.get_state(), random.getstate()
    try:
        model.eval()
        with torch.no_grad():
            yield
    finally:
        model.load_state_dict(state)
        for module, mode in modes.items():
            module.training = mode
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state(cuda)
        np.random.set_state(numpy)
        random.setstate(python)


def linear_head(model, name):
    layer = model.fc if name == 'ifnet' else model.fc1 if name == 'eegnet' else model.classifier[0]
    weight = layer.weight.detach().reshape(2, -1).clone()
    bias = layer.bias.detach().clone() if layer.bias is not None else weight.new_zeros(2)
    return weight, bias


@torch.no_grad()
def extract(model, name, x, batch_size):
    features, native, affine, errors, native_errors = [], [], [], [], []
    capture = []
    hook = model.classifier[0].register_forward_hook(lambda m, i, o: capture.append(o.flatten(1))) if name == 'adfcnn' else None
    try:
        with isolated_inspection(model):
            for start in range(0, len(x), batch_size):
                h, logits = model(x[start:start+batch_size], return_features=True)
                pre = capture.pop() if name == 'adfcnn' else logits
                weight, bias = linear_head(model, name)
                reconstruction = h@weight.T+bias
                errors.append(float((reconstruction-pre).abs().max()))
                native_errors.append(float(((reconstruction.log_softmax(1) if name == 'adfcnn' else reconstruction)-logits).abs().max()))
                features.append(h.cpu().numpy())
                native.append(logits.cpu().numpy())
                affine.append(pre.cpu().numpy())
            if max(errors+native_errors) >= 1e-4:
                raise AssertionError(f'affine/native equivalence failed: {name}: {max(errors)}, {max(native_errors)}')
            return (np.concatenate(features).astype(np.float64), np.concatenate(native),
                    weight.cpu().numpy().astype(np.float64), bias.cpu().numpy().astype(np.float64),
                    dict(affine_max_abs=max(errors), native_max_abs=max(native_errors),
                         native_output='log_softmax_of_affine' if name == 'adfcnn' else 'affine'), np.concatenate(affine))
    finally:
        if hook is not None:
            hook.remove()


def snapshot(model, name, x, xt, arrays, train, test, held_out, epoch, batch_size):
    ht, native, weight, bias, eqt, pre = extract(model, name, xt, batch_size)
    h, _, _, _, eqs, _ = extract(model, name, x, batch_size)
    hall = np.empty((len(arrays['y']), h.shape[1]), dtype=np.float64)
    hall[train], hall[test] = h, ht
    scaler = source_coordinates(hall, arrays['subjects'], held_out)
    # Same native head; this is its equivalent covector in standardized coordinates.
    oracle = (ht-ht.mean(0)+h.mean(0))@weight.T+bias
    acc = float(100*np.mean(native.argmax(1) == arrays['y'][test]))
    oracle_acc = float(100*np.mean(oracle.argmax(1) == arrays['y'][test]))
    metrics, retained = {}, dict()
    for space, values, w in (('raw', hall, weight[1]-weight[0]),
            ('source_standardized', scaler.transform(hall), (weight[1]-weight[0])*scaler.scale_)):
        met, evidence = geometry(values, arrays['y'], arrays['subjects'], held_out, w)
        metrics[space] = dict(**met, loso_acc=acc, loso_acc_oracle_center=oracle_acc)
        retained.update({f'epoch{epoch}_{space}_{key}': v for key, v in evidence.items()})
    retained.update({f'epoch{epoch}_{key}': value for key, value in dict(native_logits=native,
        affine_logits=pre, oracle_logits=oracle, prediction=native.argmax(1),
        oracle_prediction=oracle.argmax(1), source_scaler_mean=scaler.mean_, source_scaler_scale=scaler.scale_).items()})
    return metrics, retained, dict(test=eqt, source=eqs)


def frozen_folder(dataset, variant):
    root = 'frozen_fm_ea_audit_v1' if variant == 'cbramod_ea_spatial_preserve' else 'frozen_fm_audit_v1'
    return DATA_CACHE_ROOT/root/dataset/variant


def validate_teacher(source, provenance, dataset, variant):
    folder = frozen_folder(dataset, variant)
    manifest = read_json(folder/'manifest.json')
    if stage.sha_file(folder/'features.npz') != manifest['features_file_sha256']:
        raise ValueError(f'frozen feature checksum mismatch: {folder}')
    arrays = stage.load_npz(folder/'features.npz')
    if manifest['identity']['source'] != provenance or manifest['identity']['variant'] != variant:
        raise ValueError('frozen source/variant manifest mismatch')
    for key in ('y', 'subjects', 'trial_uid', 'sample_uid'):
        if not np.array_equal(arrays[key], getattr(source, key)):
            raise ValueError(f'frozen {key} exact trial ordering mismatch')
    expected_d = 256 if variant.startswith('mirepnet') else source.x.shape[1]*200
    if (arrays['features'].dtype != np.float32 or arrays['features'].shape != (len(source.y), expected_d)
            or list(arrays['features'].shape) != manifest['feature_shape'] or not np.isfinite(arrays['features']).all()):
        raise ValueError('frozen feature shape/dtype/finite mismatch')
    evidence = manifest['evidence']
    if evidence['state_sha256_before'] != evidence['state_sha256_after']:
        raise ValueError('teacher not frozen in retained extraction')
    return arrays, dict(path=str(folder), manifest_sha256=stage.sha_file(folder/'manifest.json'),
        features_sha256=manifest['features_file_sha256'], identity_sha256=stage.digest(manifest['identity']))


def prepare(datasets):
    from data.preproc import bandpass
    result = {}
    for dataset in datasets:
        source, provenance = frozen.load_source(dataset)
        references = {}
        for variant in VARIANTS:
            _, references[variant] = validate_teacher(source, provenance, dataset, variant)
        identity = dict(source=provenance, frozen=references,
            y_sha256=stage.array_hash(source.y), subjects_sha256=stage.array_hash(source.subjects),
            sample_uid_sha256=stage.array_hash(source.sample_uid))
        aligned, ea_evidence = per_subject_ea(source.x, source.subjects)
        # Prove exact raw-EA equivalence to the retained Stage 0-EA transform.
        ea_manifest = read_json(frozen_folder(dataset, VARIANTS[-1])/'manifest.json')
        if ea_evidence != ea_manifest['evidence']['ea']:
            raise ValueError('EA transform/evidence differs from Stage 0-EA')
        products = {}
        for name in STUDENTS:
            cfg = stage.resolved_config(dataset, name)
            for condition in CONDITIONS:
                if condition == 'student_native':
                    path = stage.CACHE/dataset/f'{name}_inputs.npz'
                    manifest = read_json(path.with_suffix('.json'))
                    prior = manifest['identity']
                    p = prior['source']
                    if (stage.sha_file(path) != manifest['sha256'] or prior['config'] != cfg
                            or p['source_manifest_sha256'] != provenance['source_manifest_sha256']
                            or p['source_array_sha256'] != provenance['source_array_sha256']):
                        raise ValueError('native input cache identity mismatch')
                    for relative, expected in prior['preprocessing_implementation'].items():
                        if stage.sha_file(ROOT/relative) != expected:
                            raise ValueError('native preprocessing implementation changed')
                    a = stage.load_npz(path)
                    for key in ('y', 'subjects', 'trial_uid', 'sample_uid'):
                        if not np.array_equal(a[key], getattr(source, key)):
                            raise ValueError('native input trial ordering mismatch')
                else:
                    path = CACHE/dataset/f'{name}_{condition}_inputs.npz'
                    ci = dict(source=identity, config=cfg, ea=ea_evidence,
                        preprocessing_implementation={k: v for k, v in implementation().items()
                            if k.startswith(('data/', 'models/'))})
                    def build(name=name, cfg=cfg):
                        x = (get_adapter(name, **cfg).preprocess(aligned).numpy() if name == 'ifnet'
                             else bandpass(aligned.astype(np.float64), 250, 8., 32.).astype(np.float32))
                        return dict(x=x, y=source.y, subjects=source.subjects,
                            trial_uid=source.trial_uid, sample_uid=source.sample_uid)
                    manifest = stage.cache_product(path, ci, build)
                products[f'{name}/{condition}'] = dict(path=str(path), sha256=manifest['sha256'],
                    manifest_sha256=stage.sha_file(path.with_suffix('.json')))
        record = dict(identity=identity, inputs=products)
        path = CACHE/dataset/'verified_source.json'
        if path.exists() and read_json(path) != record:
            raise ValueError('prior verified audit source differs; preserve and inspect')
        stage.atomic_json(path, record)
        result[dataset] = record
        print(f'VERIFIED {dataset}: EEG + all 4 frozen caches + exact trial/label/subject/UID order + Stage0-EA + native inputs', flush=True)
    return result


def folder_for(base, job):
    dataset, name, condition, subject, seed = job
    return base/dataset/name/condition/f'subject_{subject}'/f'seed_{seed}'


def completed(folder, identity=None):
    path = folder/'result.json'
    if not path.exists():
        if (folder/'predictions.npz').exists():
            raise RuntimeError(f'partial fold will not silently retrain: {folder}')
        return None
    record = read_json(path)
    if identity is not None and identity != record['identity']:
        raise RuntimeError(f'completed fold identity mismatch: {folder}')
    if stage.sha_file(folder/'predictions.npz') != record['predictions_sha256']:
        raise RuntimeError(f'completed prediction/geometry evidence corrupt: {folder}')
    return record


def run_fold(job, hashes, resource, epochs=100):
    dataset, name, condition, subject, seed = job
    cfg = stage.resolved_config(dataset, name)
    verified = read_json(CACHE/dataset/'verified_source.json')
    product = verified['inputs'][f'{name}/{condition}']
    path = Path(product['path'])
    if stage.sha_file(path) != product['sha256'] or stage.sha_file(path.with_suffix('.json')) != product['manifest_sha256']:
        raise ValueError('verified model inputs changed')
    identity = dict(experiment=EXPERIMENT, dataset=dataset, student=name, input_condition=condition,
        held_out=subject, seed=seed, epochs=epochs, resolved_config=cfg, source=verified,
        implementation_sha256=hashes, protocol=PROTOCOL, preprocessing_transductive=condition == 'student_ea')
    base = ARTIFACTS if epochs == 100 else ARTIFACTS/'smoke_2epoch'
    folder = require_external_output(folder_for(base, job))
    if completed(folder, identity) is not None:
        print(f'REUSE {job}', flush=True)
        return
    a = stage.load_npz(path)
    for key, expected in [('y', verified['identity']['y_sha256']), ('subjects', verified['identity']['subjects_sha256']),
                          ('sample_uid', verified['identity']['sample_uid_sha256']),
                          ('trial_uid', verified['identity']['source']['trial_uid_sha256'])]:
        if stage.array_hash(a[key]) != expected:
            raise ValueError('verified input row identity changed')
    train, test = np.flatnonzero(a['subjects'] != subject), np.flatnonzero(a['subjects'] == subject)
    device = torch.device('cuda:0')
    x, xt = [torch.as_tensor(a['x'][rows], device=device) for rows in (train, test)]
    y = torch.as_tensor(a['y'][train], device=device)
    del a['x']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    model = get_adapter(name, device=device, **cfg).build(2)
    initial = stage.state_hash(model)
    zero = stage.epoch_zero(model, x[:cfg['batch_size']])
    anchor_path = stage.fold_folder(stage.ARTIFACTS, dataset, name, subject, seed, 'ce_matched')
    anchor = read_json(anchor_path/'result.json') if condition == 'student_native' and (anchor_path/'result.json').exists() else None
    if anchor is not None:
        if (anchor['identity']['resolved_config'] != cfg or
            anchor['randomness']['student_initial_sha256'] != initial or anchor['randomness']['epoch_zero'] != zero):
            raise AssertionError('native CE anchor initialization/RNG mismatch')
    rng_before, state_before = stage.rng_hash(), stage.state_hash(model)
    start = time.monotonic()
    m0, retained, eq0 = snapshot(model, name, x, xt, a, train, test, subject, 0, cfg['batch_size'])
    if stage.rng_hash() != rng_before or stage.state_hash(model) != state_before:
        raise AssertionError('epoch-zero feature inspection changed RNG/model state')
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    shuffle = torch.Generator(device='cpu').manual_seed(seed)
    randomness, history = [], []
    for epoch in range(1, epochs+1):
        model.train()
        order = torch.randperm(len(train), generator=shuffle)
        evidence = dict(shuffle=stage.array_hash(order.numpy()), before=stage.rng_hash())
        if anchor is not None and evidence != dict(shuffle=anchor['randomness']['shuffle'][epoch-1],
                before=anchor['randomness']['dropout_rng'][epoch-1]['before']):
            raise AssertionError('native CE batch/dropout start parity failed')
        order = order.to(device)
        total = torch.zeros((), device=device)
        for offset in range(0, len(train), cfg['batch_size']):
            idx = order[offset:offset+cfg['batch_size']]
            optimizer.zero_grad(set_to_none=True)
            _, logits = model(x[idx], return_features=True)
            ce = torch.nn.functional.cross_entropy(logits, y[idx])
            loss = ce+stage.cka_weight(epoch)*ce.new_zeros(())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += ce.detach()*len(idx)
        schedule.step()
        evidence['after'] = stage.rng_hash()
        if anchor is not None and evidence['after'] != anchor['randomness']['dropout_rng'][epoch-1]['after']:
            raise AssertionError('native CE dropout end parity failed')
        randomness.append(evidence)
        history.append(dict(epoch=epoch, ce=float(total/len(train))))
        if epoch in (1, 50, 100) or epoch == epochs:
            print(f'TRAIN {job} epoch={epoch}/{epochs} CE={history[-1]["ce"]:.5f}', flush=True)
    m100, arrays, eq100 = snapshot(model, name, x, xt, a, train, test, subject, epochs, cfg['batch_size'])
    retained.update(arrays)
    parity = None
    if anchor is not None and epochs == 100:
        prior = stage.load_npz(anchor_path/'predictions.npz')
        if stage.sha_file(anchor_path/'predictions.npz') != anchor['files_sha256']['predictions.npz']:
            raise ValueError('native CE anchor prediction checksum mismatch')
        if not np.array_equal(prior['trial_uid'], a['trial_uid'][test]) or not np.array_equal(prior['y'], a['y'][test]):
            raise ValueError('native CE anchor trial identity mismatch')
        parity = float(np.max(np.abs(prior['logits_ce_matched'][0]-retained['epoch100_native_logits'])))
        if parity >= 1e-4 or not np.array_equal(prior['prediction_ce_matched'][0], retained['epoch100_prediction']):
            raise AssertionError(f'native CE trained prediction parity failed: {parity}')
    terminal_rng = stage.rng_hash()
    parameters = sum(p.numel() for p in model.parameters())
    del model, optimizer, schedule, x, xt, y
    torch.cuda.empty_cache()
    retained.update(y=a['y'][test], subjects=a['subjects'][test], trial_uid=a['trial_uid'][test],
        sample_uid=a['sample_uid'][test], train_indices=train, test_indices=test)
    stage.atomic_npz(folder/'predictions.npz', **retained)
    record = dict(identity=identity, metrics={'0': m0, str(epochs): m100},
        equivalence={'0': eq0, str(epochs): eq100}, randomness=randomness,
        initial_state_sha256=initial, epoch_zero=zero, terminal_rng=terminal_rng, history=history,
        epoch_zero_rng_and_state_restored=True, native_ce_anchor=str(anchor_path) if anchor else None,
        native_ce_max_abs=parity, native_ce_bitwise_logits_equal=parity == 0 if parity is not None else None,
        teacher_forward_calls=0, retained_model_weights=False, parameter_count=parameters,
        resource=resource, wall_seconds=time.monotonic()-start,
        predictions_sha256=stage.sha_file(folder/'predictions.npz'),
        software=dict(python=sys.version, torch=torch.__version__, numpy=np.__version__))
    stage.atomic_json(folder/'result.json', record)
    print(f'DONE {job} seconds={record["wall_seconds"]:.1f} acc={m100["raw"]["loso_acc"]:.2f} angle={m100["raw"]["target_to_source_angle_deg"]:.2f}', flush=True)


def teacher_references(datasets):
    rows = []
    for dataset in datasets:
        source, provenance = frozen.load_source(dataset)
        for variant in VARIANTS:
            a, reference = validate_teacher(source, provenance, dataset, variant)
            identity = dict(experiment=EXPERIMENT, dataset=dataset, variant=variant,
                reference=reference, protocol=PROTOCOL, implementation_sha256=implementation())
            folder = ARTIFACTS/'teacher_references'/dataset/variant
            existing = completed(folder, identity)
            if existing is not None:
                rows.extend(existing['rows'])
                continue
            h = a['features'].astype(np.float64)
            retained, local_rows = {}, []
            for subject in range(9):
                train, test = a['subjects'] != subject, a['subjects'] == subject
                scaler = source_coordinates(h, a['subjects'], subject)
                z = scaler.transform(h)
                clf = RidgeClassifier(alpha=1., solver='lsqr', tol=1e-5, max_iter=2000,
                    fit_intercept=True, class_weight=None).fit(z[train], a['y'][train])
                if clf.n_iter_ is not None and np.max(clf.n_iter_) >= 2000:
                    raise RuntimeError('teacher Ridge probe hit iteration cap')
                raw_prediction = clf.predict(z[test])
                oracle = h[test]-h[test].mean(0)+h[train].mean(0)
                oracle_prediction = clf.predict(scaler.transform(oracle))
                # The probe covector in raw coordinates differs by inverse source SD.
                w_std = clf.coef_[0]
                for space, values, w in (('raw', h, w_std/scaler.scale_), ('source_standardized', z, w_std)):
                    metrics, evidence = geometry(values, a['y'], a['subjects'], subject, w)
                    local_rows.append(dict(dataset=dataset, model=variant, role='teacher', input_condition=variant,
                        epoch='frozen', seed=666, held_out=subject, space=space,
                        preprocessing_transductive=variant in ('mirepnet_ea', 'cbramod_ea_spatial_preserve'),
                        loso_acc=float(100*np.mean(raw_prediction == a['y'][test])),
                        loso_acc_oracle_center=float(100*np.mean(oracle_prediction == a['y'][test])), **metrics))
                    retained.update({f's{subject}_{space}_{k}': v for k, v in evidence.items()})
                retained.update({f's{subject}_{k}': v for k, v in dict(prediction=raw_prediction,
                    oracle_prediction=oracle_prediction, y=a['y'][test], trial_uid=a['trial_uid'][test],
                    probe_weight=w_std, probe_bias=clf.intercept_, scaler_mean=scaler.mean_, scaler_scale=scaler.scale_).items()})
            stage.atomic_npz(folder/'predictions.npz', **retained)
            stage.atomic_json(folder/'result.json', dict(identity=identity, rows=local_rows,
                predictions_sha256=stage.sha_file(folder/'predictions.npz'), teacher_forward_calls=0))
            rows.extend(local_rows)
            print(f'TEACHER COMPLETE {dataset}/{variant} (read-only cache; 9 source-only probes)', flush=True)
    return rows


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    stream = io.StringIO()
    writer = csv.DictWriter(stream, keys)
    writer.writeheader()
    writer.writerows(rows)
    path = require_report_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(stream.getvalue())
    tmp.replace(path)


def interval(values):
    values = np.asarray(values, dtype=np.float64)
    mean = float(values.mean())
    margin = float(student_t.ppf(.975, len(values)-1)*values.std(ddof=1)/np.sqrt(len(values))) if len(values) > 1 else 0.
    return mean, mean-margin, mean+margin


def export_reports(print_table=True):
    rows, fold_records = [], []
    for dataset in DATASETS:
        for variant in VARIANTS:
            record = completed(ARTIFACTS/'teacher_references'/dataset/variant)
            if record:
                rows.extend(record['rows'])
        for name in STUDENTS:
            for condition in CONDITIONS:
                for subject in range(9):
                    for seed in SEEDS:
                        job = [dataset, name, condition, subject, seed]
                        record = completed(folder_for(ARTIFACTS, job))
                        if not record:
                            continue
                        fold_records.append(record)
                        for epoch in ('0', '100'):
                            for space in ('raw', 'source_standardized'):
                                rows.append(dict(dataset=dataset, model=stage.DISPLAY[name], role='student',
                                    input_condition=condition, epoch=epoch, seed=seed, held_out=subject, space=space,
                                    preprocessing_transductive=condition == 'student_ea', **record['metrics'][epoch][space]))
    summary = []
    keys = list(dict.fromkeys((r['dataset'], r['model'], r['role'], r['input_condition'], str(r['epoch']), r['space']) for r in rows))
    for dataset, model, role, condition, epoch, space in keys:
        group = [r for r in rows if (r['dataset'], r['model'], r['role'], r['input_condition'], str(r['epoch']), r['space']) == (dataset, model, role, condition, epoch, space)]
        expected = [(u, s) for u in range(9) for s in (SEEDS if role == 'student' else (666,))]
        actual = [(r['held_out'], r['seed']) for r in group]
        complete = sorted(expected) == sorted(actual)
        row = dict(dataset=dataset, model=model, role=role, input_condition=condition, epoch=epoch, space=space,
            completed_records=len(group), expected_records=len(expected), complete=complete,
            seeds='666,667,668' if role == 'student' else '666 (fixed deterministic probe)',
            preprocessing_transductive=group[0]['preprocessing_transductive'])
        for metric in METRICS:
            valid = complete and all(r.get(metric) is not None for r in group)
            values = [np.mean([r[metric] for r in group if r['held_out'] == u]) for u in range(9)] if valid else []
            for suffix, value in zip(('', '_ci95_low', '_ci95_high'), interval(values) if valid else (None, None, None)):
                row[metric+suffix] = value
        summary.append(row)
    comparison = [r for r in summary if r['role'] == 'teacher' or r['epoch'] == '100']
    paired = []
    for student in [r for r in comparison if r['role'] == 'student' and r['complete']]:
        ea = student['input_condition'] == 'student_ea'
        for teacher in [r for r in comparison if r['role'] == 'teacher' and r['complete'] and r['dataset'] == student['dataset'] and r['space'] == student['space'] and r['preprocessing_transductive'] == ea]:
            result = dict(dataset=student['dataset'], student=student['model'], input_condition=student['input_condition'],
                teacher=teacher['model'], space=student['space'], definition='teacher_minus_student_seed_mean_within_subject', subjects=9)
            for metric in ('target_to_source_angle_deg', 'target_to_source_cos', 'target_snr', 'target_id_overlap', 'loso_acc'):
                diffs = []
                for u in range(9):
                    sr = [r[metric] for r in rows if r['dataset'] == student['dataset'] and r['model'] == student['model'] and r['input_condition'] == student['input_condition'] and str(r['epoch']) == '100' and r['space'] == student['space'] and r['held_out'] == u]
                    tr = [r[metric] for r in rows if r['dataset'] == teacher['dataset'] and r['model'] == teacher['model'] and r['space'] == teacher['space'] and r['held_out'] == u]
                    diffs.append(float(np.mean(tr)-np.mean(sr)))
                mean, low, high = interval(diffs)
                result.update({metric+'_delta': mean, metric+'_ci95_low': low, metric+'_ci95_high': high,
                    metric+'_positive_subjects': int(np.sum(np.asarray(diffs) > 0)), metric+'_negative_subjects': int(np.sum(np.asarray(diffs) < 0))})
            paired.append(result)
    write_csv(REPORT/'per_subject.csv', rows)
    write_csv(REPORT/'summary.csv', summary)
    write_csv(REPORT/'teacher_vs_student_comparison.csv', comparison)
    payload = dict(experiment=EXPERIMENT, protocol=PROTOCOL, completed_training_folds=len(fold_records),
        expected_training_folds=324, complete=len(fold_records) == 324 and len([r for r in comparison if r['role'] == 'teacher']) == 16,
        summary=summary, paired_teacher_minus_student=paired,
        aggregation='equal subject mean within seed, then equal seeds; CI after seed averaging within each of 9 subjects',
        teacher_accuracy_note='frozen encoder + fitted source-only Ridge; student uses native CE head; different head training objectives',
        posthoc=True, selection='none', teacher_forward_calls=0,
        native_ce_anchors_checked=sum(r['native_ce_max_abs'] is not None for r in fold_records),
        max_native_ce_logit_error=max([r['native_ce_max_abs'] for r in fold_records if r['native_ce_max_abs'] is not None] or [0]),
        max_head_equivalence_error=max([e[k]['affine_max_abs'] for r in fold_records for e in r['equivalence'].values() for k in ('test', 'source')] or [0]),
        resources=dict(allowed_gpus=list(GPUS), workers_max=3, cpu_threads=1, num_workers=0),
        total_fold_wall_seconds=sum(r['wall_seconds'] for r in fold_records))
    stage.atomic_json(require_report_output(REPORT/'summary.json'), payload)
    if print_table:
        print('Dataset       Model                            Condition       Space  Angle(deg)  SNR   IDoverlap Acc(%) Oracle(%)', flush=True)
        for r in comparison:
            if r['complete']:
                print(f'{r["dataset"]:13} {r["model"]:32} {r["input_condition"]:15} {r["space"]:19} {r["target_to_source_angle_deg"]:7.2f} {r["target_snr"]:6.3f} {r["target_id_overlap"]:7.3f} {r["loso_acc"]:7.2f} {r["loso_acc_oracle_center"]:7.2f}', flush=True)
        print(f'Complete student training folds: {len(fold_records)}/324', flush=True)
        print('BNCI2014001 s1/s4 highlights (zero-based IDs; means over student seeds):', flush=True)
        for u in (1, 4):
            for r in comparison:
                if r['dataset'] != DATASETS[0] or not r['complete'] or r['space'] != 'raw':
                    continue
                g = [v for v in rows if v['dataset'] == DATASETS[0] and v['model'] == r['model'] and v['input_condition'] == r['input_condition'] and str(v['epoch']) == r['epoch'] and v['space'] == 'raw' and v['held_out'] == u]
                print(f' s{u} {r["model"]:32} {r["input_condition"]:15} angle={np.mean([v["target_to_source_angle_deg"] for v in g]):6.2f} acc={np.mean([v["loso_acc"] for v in g]):6.2f}', flush=True)
    return payload


def gpu_idle(gpu):
    processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], text=True)
    snapshot = stage.gpu_snapshot()[gpu]
    busy = any(row.split(',')[0].strip() == snapshot['uuid'] for row in processes.splitlines())
    return snapshot, not busy and snapshot['utilization'] == 0 and snapshot['free_mib'] >= 8192


def worker(args):
    if args.gpu not in GPUS or os.environ.get('CUDA_VISIBLE_DEVICES') != str(args.gpu):
        raise ValueError('only physical GPUs 0,2,5, exactly one visible device/worker')
    if os.getpriority(os.PRIO_PROCESS, 0) < 10:
        raise ValueError('nice >=10 is required')
    if stage.gpu_snapshot()[args.gpu]['free_mib'] < 8192 or torch.cuda.device_count() != 1:
        raise RuntimeError('GPU memory/visibility guard failed')
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    hashes = implementation()
    resource = dict(physical_gpu=args.gpu, pid=os.getpid(), nice=os.getpriority(os.PRIO_PROCESS, 0),
        cpu_threads=1, num_workers=0, cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'])
    for job in read_json(args.jobs):
        if implementation() != hashes:
            raise RuntimeError('source code changed during sweep; refusing mixed identities')
        # Existing unrelated compute processes are a hard gate for subsequent folds.
        while True:
            snapshot = stage.gpu_snapshot()[args.gpu]
            processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], text=True)
            others = [line for line in processes.splitlines() if line.split(',')[0].strip() == snapshot['uuid'] and int(line.split(',')[1]) != os.getpid()]
            if not others and snapshot['free_mib'] >= 8192:
                break
            print(f'WAIT own GPU {args.gpu}: unrelated processes or memory guard {snapshot}', flush=True)
            time.sleep(30)
        run_fold(job, hashes, resource, args.epochs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('prepare', 'smoke', 'run', 'report', 'worker'), default='run')
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--conditions', nargs='+', choices=CONDITIONS, default=list(CONDITIONS))
    parser.add_argument('--gpus', nargs='+', type=int, default=list(GPUS))
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--gpu', type=int)
    parser.add_argument('--jobs')
    parser.add_argument('--epochs', type=int, choices=(2, 100), default=100)
    args = parser.parse_args()
    stage.cpu_budget()
    if args.phase == 'worker':
        worker(args)
        return
    if args.phase == 'report':
        export_reports()
        return
    if not set(args.gpus).issubset(GPUS) or len(set(args.gpus)) != len(args.gpus) or not 1 <= args.workers <= 3:
        raise ValueError('only GPUs 0,2,5 and max 3 workers authorized')
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    with (ARTIFACTS/'coordinator.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(args.datasets)
        teacher_references(args.datasets)
        if args.phase == 'prepare':
            export_reports()
            return
        epochs = 2 if args.phase == 'smoke' else 100
        base = ARTIFACTS/'smoke_2epoch' if epochs == 2 else ARTIFACTS
        jobs = [[d, n, c, u, s] for c in args.conditions for d in args.datasets for n in STUDENTS for u in range(9) for s in SEEDS]
        if epochs == 2:
            jobs = jobs[:1]
        # Distribute models (rather than seeds of the same model) to balance GPU costs.
        gpu_ids = args.gpus[:min(args.workers, len(jobs))]
        stage.atomic_json(base/'executed_plan.json', dict(jobs=jobs, epochs=epochs, protocol=PROTOCOL,
            implementation_sha256=implementation(), workers=len(gpu_ids), gpus=gpu_ids))
        children, logs = [], []
        try:
            for index, gpu in enumerate(gpu_ids):
                while True:
                    snap, idle = gpu_idle(gpu)
                    if idle:
                        break
                    if any(p.poll() not in (None, 0) for p in children):
                        raise RuntimeError('worker failed during dispatch')
                    print(f'WAIT idle GPU {gpu}: {snap}', flush=True)
                    time.sleep(30)
                path = base/f'gpu_{gpu}_jobs.json'
                stage.atomic_json(path, jobs[index::len(gpu_ids)])
                log = (base/f'gpu_{gpu}.log').open('a', buffering=1)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1')
                cmd = ['nice', '-n', '10', sys.executable, '-B', '-m', 'diagnostics.student_task_direction_audit',
                       '--phase', 'worker', '--gpu', str(gpu), '--jobs', str(path), '--epochs', str(epochs)]
                child = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                children.append(child)
                logs.append(log)
                stage.atomic_json(base/f'gpu_{gpu}_dispatch.json', dict(pid=child.pid, snapshot=snap, command=cmd))
                print(f'DISPATCH GPU {gpu} pid={child.pid} folds={len(jobs[index::len(gpu_ids)])} log={log.name}', flush=True)
                # Never assign this GPU again: one persistent process per GPU.
            last_report = 0
            while any(p.poll() is None for p in children):
                if any(p.poll() not in (None, 0) for p in children):
                    raise RuntimeError('audit worker failed; inspect external GPU logs')
                if time.monotonic()-last_report > 60:
                    if epochs == 100:
                        p = export_reports(False)
                        print(f'PROGRESS {p["completed_training_folds"]}/324', flush=True)
                    last_report = time.monotonic()
                time.sleep(10)
            if any(p.returncode != 0 for p in children):
                raise RuntimeError('audit worker failed; inspect external GPU logs')
            if epochs == 100:
                export_reports()
            else:
                print('SMOKE PASSED: one fold, epoch 0 and epoch 2, head/RNG/state invariants verified', flush=True)
        finally:
            for p in children:
                if p.poll() is None:
                    p.terminate()
            for log in logs:
                log.close()


if __name__ == '__main__':
    main()
