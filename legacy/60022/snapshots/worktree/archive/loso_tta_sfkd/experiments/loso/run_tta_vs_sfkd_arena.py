"""Leak-free calibration/TTA/SFKD arena. See docs/tta_vs_sfkd_arena_v1.md."""
from __future__ import annotations
import os
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
           'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_k] = '1'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import argparse
import copy
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
from scipy.special import softmax
from collab.sfkd_deft import fit_inductive_ea, apply_inductive_ea, center_logits
from collab.sfkd_deft_ablation import FrozenResidualHead
from collab.tta_arena import (fit_prior_align_shift, fit_logit_zscore, apply_logit_zscore,
    make_imbalanced_adapt_splits, extract_penultimate_and_head, update_adabn,
    run_tent, run_shot_im, adapt_student_kd_warm, batchnorm_layers, native_logits)
from experiments.loso import run_sfkd_3fm_deft_ablation as reference
from experiments.loso import run_identity_collab_stage1 as ce_reference
from experiments.storage import (RESULTS_ROOT, REPORTS_ROOT, require_external_output,
                                 require_report_output)
from models import get_adapter

EXPERIMENT = 'tta_vs_sfkd_arena_v1'
OUT = RESULTS_ROOT / 'loso' / EXPERIMENT
REPORT = REPORTS_ROOT / EXPERIMENT
PYTHON = '/home/lixinli/anaconda3/envs/mirepnet/bin/python'
DATASETS = ('BNCI2014001', 'BNCI2014004')
TEACHERS = ('cbramod', 'mirepnet_no_ea', 'mirepnet_inductive_ea')
STUDENTS = ('ifnet', 'eegnet', 'adfcnn')
SEEDS = (666, 667, 668)
B_METHODS = ('fm_raw', 'fm_token_center', 'fm_token_center_zero', 'fm_penult_center',
             'fm_logit_center', 'fm_logit_zscore', 'fm_prior_align', 'fm_shot_im')
A_METHODS = ('sm_raw', 'sm_adabn', 'sm_feat_center', 'sm_logit_center', 'sm_logit_zscore',
    'sm_prior_align', 'sm_tent', 'sm_shot', 'sm_ea_inductive', 'sm_ea_adabn',
    'sm_ea_logit_center', 'sm_ea_prior_align', 'sm_ea_tent', 'sm_ea_shot')
C_METHODS = ('sfkd_scratch_revkl', 'sfkd_warm_raw_revkl', 'sfkd_warm_center_revkl',
    'sfkd_warm_center_fwdkl', 'sfkd_warm_prior_revkl', 'sfkd_warm_ea_center_revkl')
RECIPE = dict(teacher=dict(epochs=50, lr=.001, weight_decay=.01, batch_size=64,
    optimizer='AdamW', schedule='epoch_cosine', hidden=32), source='ce_reference.resolved_config',
    scratch=dict(epochs=100, lr=.001, temperature=2.), warm=dict(epochs=30, lr=.0005,
    weight_decay=.0001, temperature=2.), tent=dict(steps=10, lr=.001),
    shot=dict(steps=10, lr=.0005), fm_shot=dict(steps=10, lr=.001),
    num_workers=0, cpu_threads=1, evaluation='terminal_fixed_budget_no_selection',
    source_ea='per_source_subject_broadband_before_native_preprocessing',
    target_ea='adapt_subset_broadband_before_native_preprocessing',
    token_center='target_mean_to_source_mean; zero_center_separate_control',
    logit_center='zero_source_mean_exact_z_minus_adapt_mean')


def configure():
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def sha_file(path):
    return ce_reference.sha_file(path)


def ah(array):
    return ce_reference.array_hash(array)


def output(path, report=False):
    p = require_report_output(path) if report else require_external_output(path)
    root = REPORT if report else OUT
    if root.resolve() not in p.resolve().parents:
        raise ValueError(f'outside isolated arena tree: {p}')
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def write_json(path, value, report=False):
    p = output(path, report)
    temp = p.with_name(p.name+f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n')
    temp.replace(p)


def save_npz(path, **arrays):
    p = output(path)
    temp = p.with_name(p.stem+f'.{os.getpid()}.tmp.npz')
    np.savez_compressed(temp, **arrays)
    temp.replace(p)


def load_npz(path):
    return ce_reference.load_npz(path)


def implementation():
    paths = ['collab/tta_arena.py', 'experiments/loso/run_tta_vs_sfkd_arena.py',
        'experiments/loso/tta_arena_report.py', 'collab/sfkd_deft.py',
        'collab/sfkd_deft_ablation.py', 'experiments/loso/run_identity_collab_stage1.py',
        'experiments/loso/run_sfkd_3fm_deft_ablation.py', 'data/preproc.py',
        'models/ifnet/ifnet.py', 'models/eegnet/residual_eegnet.py', 'models/adfcnn/adfcnn.py']
    return {p: sha_file(Path(__file__).resolve().parents[2]/p) for p in paths}


def folder(root, group, dataset, name, subject, seed):
    return root / group / dataset / name / f'subject_{subject}' / f'seed_{seed}'


def identity(args, job, evidence):
    return dict(experiment=EXPERIMENT, job=job, recipe=RECIPE,
        implementation=args.implementation, source=evidence, smoke=args.smoke,
        source_epochs=2 if args.smoke else 100,
        teacher_epochs=2 if args.smoke else 50,
        cached_ea_policy=args.cached_ea_policy)


def completed(path, ident):
    p = path / 'result.json'
    if not p.exists():
        return None
    record = json.loads(p.read_text())
    if record['identity'] != ident or sha_file(path/'predictions.npz') != record['prediction_sha256']:
        raise ValueError(f'completed fold identity/content mismatch: {path}')
    return record


def regimes(source, subject, seed):
    adapt, evaluation = reference.subject_splits(source)[subject]
    stress = make_imbalanced_adapt_splits(adapt, source.y[adapt], seed=seed,
                                         key=f'{source.source_manifest_sha256}|{subject}')
    result = [('balanced', 'none', adapt, evaluation,
        dict(counts=np.bincount(source.y[adapt], minlength=2).tolist()))]
    for polarity, subset in stress.items():
        result.append(('imbalanced_75_25', polarity, subset['indices'], evaluation,
            {k:v for k,v in subset.items() if k != 'indices'}))
    return result


def regime_key(regime, polarity):
    return regime+'__'+polarity


def score(y, logits):
    p = np.argmax(logits, axis=1)
    recalls = [float(np.mean(p[y == c] == c)*100) for c in (0,1)]
    return dict(accuracy=float(np.mean(p == y)*100), balanced_accuracy=float(np.mean(recalls)),
        class0_recall=recalls[0], class1_recall=recalls[1],
        predicted_class0_rate=float(np.mean(p == 0)), predicted_class1_rate=float(np.mean(p == 1)))


@torch.no_grad()
def predict(model, x, batch_size=32):
    # Restore forward-time native weight constraints; eval can never alter weights.
    state, training = copy.deepcopy(model.state_dict()), model.training
    try:
        model.eval()
        z = torch.cat([native_logits(model, c) for c in x.split(batch_size)]).cpu().numpy()
        if not np.isfinite(z).all():
            raise FloatingPointError('nonfinite predictions')
        return z
    finally:
        model.load_state_dict(state)
        model.train(training)


def preprocess(student, cfg, raw):
    if student == 'ifnet':
        return get_adapter(student, **cfg).preprocess(raw).numpy()
    from data.preproc import bandpass
    return bandpass(raw.astype(np.float64), 250, 8., 32.).astype(np.float32)


def load_data(dataset, memory):
    if dataset not in memory:
        source, prov = reference.stage0.load_source(dataset)
        memory[dataset] = dict(source=source, provenance=prov)
    return memory[dataset]


def teacher_data(dataset, fm, memory):
    data = load_data(dataset, memory)
    if fm not in data:
        path = reference.CACHE_ROOT/dataset/fm/'tokens.npz'
        meta_path = path.with_name('manifest.json')
        meta = json.loads(meta_path.read_text())
        if meta['source_array_sha256'] != data['provenance']['source_array_sha256']:
            raise ValueError('frozen token/source identity mismatch')
        arrays = load_npz(path)
        for field in ('y', 'subjects', 'trial_uid'):
            if not np.array_equal(arrays[field], getattr(data['source'], field)):
                raise ValueError(f'token/source row mismatch: {field}')
        data[fm] = arrays
        data[fm+'_evidence'] = dict(path=str(path), sha256=sha_file(path),
                                   manifest_sha256=sha_file(meta_path), manifest=meta)
    return data


def supervised_fit(model, x, y, *, epochs, batch_size, lr, weight_decay, seed):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    shuffle = torch.Generator().manual_seed(seed)
    history, dropout_rng, orders = [], [], []
    for epoch in range(epochs):
        model.train()
        order_cpu = torch.randperm(len(x), generator=shuffle)
        orders.append(ah(order_cpu.numpy()))
        dropout_rng.append(dict(before=ce_reference.rng_hash()))
        total = 0.
        for idx in order_cpu.to(x.device).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(native_logits(model, x[idx]), y[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach())*len(idx)
        schedule.step()
        dropout_rng[-1]['after'] = ce_reference.rng_hash()
        history.append(total/len(x))
        if (epoch+1) % 25 == 0:
            print(f'  source epoch={epoch+1}/{epochs} CE={history[-1]:.5f}', flush=True)
    model.eval()
    return dict(history=history, shuffle=orders, dropout_rng=dropout_rng)


def run_teacher(args, job, memory, device):
    dataset, fm, subject, seed = job
    data = teacher_data(dataset, fm, memory)
    source, arrays = data['source'], data[fm]
    evidence = dict(source=data['provenance'], cache=data[fm+'_evidence'])
    ident = identity(args, job, evidence)
    out = folder(args.root, 'teachers', dataset, fm, subject, seed)
    if completed(out, ident):
        return
    started = time.monotonic()
    source_tokens = arrays['source_tokens'] if fm == 'mirepnet_inductive_ea' else arrays['tokens']
    target_tokens = arrays['target_adapt_tokens'] if fm == 'mirepnet_inductive_ea' else arrays['tokens']
    train = np.flatnonzero(source.subjects != subject)
    x = torch.as_tensor(source_tokens[train], device=device)
    y = torch.as_tensor(source.y[train], device=device)
    reference.set_deterministic(seed)
    model = FrozenResidualHead(x.shape[1], x.shape[-1], hidden=32).to(device)
    training = supervised_fit(model, x, y, epochs=2 if args.smoke else 50,
        batch_size=64, lr=.001, weight_decay=.01, seed=seed)
    src_h, head = extract_penultimate_and_head(model, x, 64)
    src_mean_h = src_h.mean(0)
    src_mean_tok = x.mean(0)
    predictions, records, unavailable = {}, [], []
    for regime, polarity, ai, ei, sampling in regimes(source, subject, seed):
        if regime != 'balanced' and fm == 'mirepnet_inductive_ea' and args.cached_ea_policy == 'strict':
            unavailable.append(dict(regime=regime, polarity=polarity,
                reason='cached target EA fitted on balanced half, not stress subset; re-extraction forbidden'))
            continue
        key = regime_key(regime, polarity)
        xa = torch.as_tensor(target_tokens[ai], device=device)
        xe = torch.as_tensor(target_tokens[ei], device=device)
        za, ze = predict(model, xa, 64), predict(model, xe, 64)
        shift = fit_prior_align_shift(za)
        zs = fit_logit_zscore(za)
        residual = float(np.max(np.abs(softmax(za-shift, axis=1).mean(0)-.5)))
        ha, _ = extract_penultimate_and_head(model, xa, 64)
        he, _ = extract_penultimate_and_head(model, xe, 64)
        with torch.no_grad():
            feature_center = head(he-ha.mean(0)+src_mean_h).cpu().numpy()
        algebra_error = float(np.max(np.abs(feature_center-(ze-za.mean(0)+predict(model,x,64).mean(0)))))
        shot, diagnostic = run_shot_im(model, xa, steps=2 if args.smoke else 10, lr=.001)
        candidates = dict(fm_raw=ze, fm_logit_center=center_logits(ze,za),
            fm_logit_zscore=apply_logit_zscore(ze,zs), fm_prior_align=ze-shift,
            fm_penult_center=feature_center,
            fm_token_center=predict(model, xe-xa.mean(0)+src_mean_tok, 64),
            fm_token_center_zero=predict(model, xe-xa.mean(0), 64), fm_shot_im=predict(shot,xe,64))
        adapt_targets = dict(fm_raw=za, fm_logit_center=center_logits(za,za),
                             fm_prior_align=za-shift, fm_shot_im=predict(shot,xa,64))
        predictions[key+'__adapt_indices'] = ai
        predictions[key+'__eval_indices'] = ei
        predictions[key+'__y_eval'] = source.y[ei]
        predictions[key+'__prior_shift'] = shift
        for method,z in candidates.items():
            predictions[key+'__eval__'+method] = z
            if method in adapt_targets:
                predictions[key+'__adapt__'+method] = adapt_targets[method]
            records.append(dict(group='B',dataset=dataset,teacher=fm,student='',subject=subject,
                seed=seed,regime=regime,polarity=polarity,method=method,**score(source.y[ei],z)))
        predictions[key+'__adapt_uid_opaque'] = np.array([hashlib.sha256(str(u).encode()).hexdigest() for u in source.trial_uid[ai]])
        diagnostic.update(prior_residual=residual, penult_logit_algebra_max_error=algebra_error,
            sampling=sampling, adapt_indices_sha256=ah(ai), eval_indices_sha256=ah(ei),
            ea_fit='balanced_full_adapt_cached' if fm == 'mirepnet_inductive_ea' else 'none',
            protocol_exception=bool(regime != 'balanced' and fm == 'mirepnet_inductive_ea'))
        write_json(out/(key+'.json'), diagnostic)
        del shot
    save_npz(out/'predictions.npz', **predictions)
    write_json(out/'result.json', dict(identity=ident, records=records, training=training,
        prediction_sha256=sha_file(out/'predictions.npz'), unavailable=unavailable,
        seconds=time.monotonic()-started, software=dict(torch=torch.__version__, numpy=np.__version__)))
    print(f'DONE teacher {job} seconds={time.monotonic()-started:.1f}',flush=True)


def verify_ce(model, initial_hash, training, data, cfg, student, subject, seed, device):
    source = data['source']
    path = ce_reference.fold_folder(ce_reference.ARTIFACTS, cfg['dataset_name'], student, subject, seed, 'ce_matched')
    if not (path/'result.json').exists():
        return dict(status='reference_missing',path=str(path))
    r = json.loads((path/'result.json').read_text())
    for field in ('source_array_sha256','source_manifest_sha256','trial_uid_sha256'):
        if r['identity']['source'][field] != data['provenance'][field]:
            raise ValueError(f'CE reference broadband source mismatch: {field}')
    p = load_npz(path/'predictions.npz')
    if sha_file(path/'predictions.npz') != r['files_sha256']['predictions.npz']:
        raise ValueError('CE reference prediction checksum mismatch')
    test = np.flatnonzero(source.subjects == subject)
    if not np.array_equal(p['trial_uid'],source.trial_uid[test]) or not np.array_equal(p['y'],source.y[test]):
        raise ValueError('CE reference target alignment mismatch')
    z = predict(model, torch.as_tensor(data[student+'_raw'][test],device=device),cfg['batch_size'])
    reference_logits = p['logits_ce_matched'][0]
    accuracy = score(source.y[test], z)['accuracy']
    value = dict(status='checked', reference_path=str(path), reference_prediction_sha256=sha_file(path/'predictions.npz'),
        config_diff={k:[r['identity']['resolved_config'].get(k),v] for k,v in cfg.items() if r['identity']['resolved_config'].get(k)!=v},
        initial_weights_identical=initial_hash==r['randomness']['student_initial_sha256'],
        input_arrays_identical=data[student+'_input_match'],
        shuffle_identical=training['shuffle']==r['randomness']['shuffle'],
        dropout_rng_identical=training['dropout_rng']==r['randomness']['dropout_rng'],
        full_target_accuracy=accuracy, reference_full_target_accuracy=r['metrics']['ce_matched']['accuracy'],
        accuracy_difference_pp=accuracy-r['metrics']['ce_matched']['accuracy'],
        full_target_logit_max_abs_diff=float(np.max(np.abs(z-reference_logits))),
        predictions_identical=bool(np.array_equal(z.argmax(1),reference_logits.argmax(1))))
    return value


def student_data(dataset, student, memory):
    data = load_data(dataset,memory)
    if student+'_raw' not in data:
        cfg = ce_reference.resolved_config(dataset, student)
        data[student+'_raw'] = preprocess(student,cfg,data['source'].x)
        ref_path = ce_reference.CACHE/dataset/(student+'_inputs.npz')
        ref_manifest = json.loads(ref_path.with_suffix('.json').read_text())
        if sha_file(ref_path) != ref_manifest['sha256']:
            raise ValueError('CE reference input cache checksum mismatch')
        ref_inputs = load_npz(ref_path)
        for field in ('y','subjects','trial_uid'):
            if not np.array_equal(ref_inputs[field],getattr(data['source'],field)):
                raise ValueError(f'CE source cache row mismatch: {field}')
        data[student+'_input_match'] = bool(np.array_equal(ref_inputs['x'],data[student+'_raw']))
        if not data[student+'_input_match']:
            raise ValueError('student preprocessing differs from ce_matched input arrays')
        aligned = np.empty_like(data['source'].x)
        for u in range(9):
            rows = np.flatnonzero(data['source'].subjects == u)
            aligned[rows] = apply_inductive_ea(data['source'].x[rows],fit_inductive_ea(data['source'].x[rows]))
        data[student+'_source_ea'] = preprocess(student,cfg,aligned)
        data[student+'_cfg'] = cfg
    return data


def run_student(args, job, memory, device):
    dataset, student, subject, seed = job
    data = student_data(dataset, student, memory)
    source, cfg = data['source'],data[student+'_cfg']
    teacher_records = {}
    for fm in TEACHERS:
        p = folder(args.root,'teachers',dataset,fm,subject,seed)/'result.json'
        if not p.exists():
            raise ValueError(f'teacher phase incomplete: {p}')
        r = json.loads(p.read_text())
        if sha_file(p.with_name('predictions.npz')) != r['prediction_sha256']:
            raise ValueError('teacher logits checksum mismatch')
        teacher_records[fm] = r
    evidence = dict(source=data['provenance'],cfg=cfg,inputs_sha256=ah(data[student+'_raw']),
        teachers={fm:dict(identity_sha256=digest(r['identity']), predictions_sha256=r['prediction_sha256']) for fm,r in teacher_records.items()})
    ident = identity(args,job,evidence)
    out = folder(args.root,'students',dataset,student,subject,seed)
    if completed(out,ident):
        return
    started = time.monotonic()
    train = np.flatnonzero(source.subjects != subject)
    y = torch.as_tensor(source.y[train],device=device)
    models, trainings, initials = {}, {}, {}
    for kind in ('raw','ea'):
        reference.set_deterministic(seed)
        model = get_adapter(student,device=device,**cfg).build(2)
        initials[kind] = ce_reference.state_hash(model)
        x = torch.as_tensor(data[student+('_raw' if kind=='raw' else '_source_ea')][train],device=device)
        trainings[kind] = supervised_fit(model,x,y,epochs=2 if args.smoke else 100,
            batch_size=cfg['batch_size'],lr=cfg['lr'],weight_decay=cfg['weight_decay'],seed=seed)
        models[kind] = model
    verification = verify_ce(models['raw'],initials['raw'],trainings['raw'],data,cfg,student,subject,seed,device)
    if not args.smoke and (verification.get('config_diff') or not verification.get('initial_weights_identical',True)
                           or not verification.get('shuffle_identical',True)):
        raise ValueError(f'CE recipe/initialization mismatch: {verification}')
    # Cloud-computed source feature reference; no source trials reach adaptation APIs.
    hs, source_head = extract_penultimate_and_head(models['raw'],
        torch.as_tensor(data[student+'_raw'][train],device=device),cfg['batch_size'])
    source_mean_h = hs.mean(0)
    predictions, records, diagnostics = {}, [], {}
    teacher_arrays = {fm:load_npz(folder(args.root,'teachers',dataset,fm,subject,seed)/'predictions.npz') for fm in TEACHERS}
    for regime,polarity,ai,ei,sampling in regimes(source,subject,seed):
        key = regime_key(regime,polarity)
        xa = torch.as_tensor(data[student+'_raw'][ai],device=device)
        xe = torch.as_tensor(data[student+'_raw'][ei],device=device)
        inv = fit_inductive_ea(source.x[ai])
        xea = torch.as_tensor(preprocess(student,cfg,apply_inductive_ea(source.x[ai],inv)),device=device)
        xee = torch.as_tensor(preprocess(student,cfg,apply_inductive_ea(source.x[ei],inv)),device=device)
        candidates, detail = {}, {}
        for kind, a, e in (('raw',xa,xe),('ea',xea,xee)):
            base = models[kind]
            za,ze = predict(base,a,cfg['batch_size']),predict(base,e,cfg['batch_size'])
            prefix = 'sm_' if kind == 'raw' else 'sm_ea_'
            candidates['sm_raw' if kind=='raw' else 'sm_ea_inductive'] = ze
            candidates[prefix+'logit_center'] = center_logits(ze,za)
            shift = fit_prior_align_shift(za)
            candidates[prefix+'prior_align'] = ze-shift
            detail[kind+'_prior_residual'] = float(np.max(np.abs(softmax(za-shift,axis=1).mean(0)-.5)))
            bnmodel = copy.deepcopy(base)
            detail[kind+'_bn_count'] = update_adabn(bnmodel,a)
            candidates[prefix+'adabn'] = predict(bnmodel,e,cfg['batch_size'])
            del bnmodel
            for method, fitter in (('tent',run_tent),('shot',run_shot_im)):
                reference.set_deterministic(seed)
                adapted,diag = fitter(base,a,steps=2 if args.smoke else 10)
                candidates[prefix+method] = predict(adapted,e,cfg['batch_size'])
                detail[prefix+method] = diag
                del adapted
            if kind == 'raw':
                candidates['sm_logit_zscore'] = apply_logit_zscore(ze,fit_logit_zscore(za))
                ha,head = extract_penultimate_and_head(base,a,cfg['batch_size'])
                he,_ = extract_penultimate_and_head(base,e,cfg['batch_size'])
                with torch.no_grad():
                    candidates['sm_feat_center'] = head(he-ha.mean(0)+source_mean_h).cpu().numpy()
                    affine_error = (head(he-ha.mean(0)+source_mean_h) - (head(he)-head(ha).mean(0)+source_head(hs).mean(0))).abs().max()
                detail['feature_algebra_max_error'] = float(affine_error)
        for method,z in candidates.items():
            predictions[key+'__A__'+method] = z
            records.append(dict(group='A',dataset=dataset,student=student,teacher='',subject=subject,
                seed=seed,regime=regime,polarity=polarity,method=method,**score(source.y[ei],z)))
        for fm,targets in teacher_arrays.items():
            if key+'__adapt_indices' not in targets:
                continue
            if not np.array_equal(targets[key+'__adapt_indices'],ai) or not np.array_equal(targets[key+'__eval_indices'],ei):
                raise ValueError('teacher/edge split mismatch')
            for method in C_METHODS:
                reference.set_deterministic(seed)
                teacher_method = ('fm_raw' if method=='sfkd_warm_raw_revkl' else
                    'fm_prior_align' if method=='sfkd_warm_prior_revkl' else 'fm_logit_center')
                teacher = torch.as_tensor(targets[key+'__adapt__'+teacher_method],dtype=torch.float32,device=device)
                ea = method=='sfkd_warm_ea_center_revkl'
                original = (get_adapter(student,device=device,**cfg).build(2) if method=='sfkd_scratch_revkl'
                            else models['ea' if ea else 'raw'])
                adapted,history = adapt_student_kd_warm(original,xea if ea else xa,teacher,seed=seed,
                    epochs=(2 if args.smoke else 100 if method=='sfkd_scratch_revkl' else 30),
                    lr=.001 if method=='sfkd_scratch_revkl' else .0005,
                    weight_decay=cfg['weight_decay'] if method=='sfkd_scratch_revkl' else .0001,
                    batch_size=cfg['batch_size'],kl_mode='forward' if method.endswith('fwdkl') else 'reverse')
                z = predict(adapted,xee if ea else xe,cfg['batch_size'])
                predictions[key+'__C__'+fm+'__'+method] = z
                detail[fm+'__'+method] = history
                records.append(dict(group='C',dataset=dataset,student=student,teacher=fm,subject=subject,
                    seed=seed,regime=regime,polarity=polarity,method=method,**score(source.y[ei],z)))
                del adapted
        predictions[key+'__adapt_indices'] = ai
        predictions[key+'__eval_indices'] = ei
        predictions[key+'__y_eval'] = source.y[ei]
        predictions[key+'__ea_inverse_root'] = inv
        detail.update(sampling=sampling,adapt_indices_sha256=ah(ai),eval_indices_sha256=ah(ei))
        diagnostics[key] = detail
    save_npz(out/'predictions.npz',**predictions)
    write_json(out/'result.json',dict(identity=ident,records=records,trainings=trainings,
        verification=verification,bn_count=len(batchnorm_layers(models['raw'])), diagnostics=diagnostics,
        prediction_sha256=sha_file(out/'predictions.npz'),seconds=time.monotonic()-started,
        software=dict(torch=torch.__version__,numpy=np.__version__)))
    print(f'DONE student {job} seconds={time.monotonic()-started:.1f} CE={verification}',flush=True)


def gpu_snapshot():
    text = subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.free',
                                   '--format=csv,noheader,nounits'],text=True)
    return [tuple(map(int,line.split(','))) for line in text.strip().splitlines()]


def worker(args):
    configure()
    args.implementation = implementation()
    device = torch.device('cuda:0')
    memory = {}
    for job in json.loads(Path(args.jobs).read_text()):
        print(f'START {args.phase} {job} gpu={args.gpu}',flush=True)
        fn = run_teacher if args.phase=='teachers' else run_student
        fn(args,job,memory,device)
        torch.cuda.empty_cache()


def dispatch(args,phase):
    import collections
    jobs = collections.deque((ds,name,u,seed) for ds in args.datasets
        for name in (args.teachers if phase=='teachers' else args.students)
        for u in args.subjects for seed in args.seeds)
    running,number,finished = {},0,0
    while jobs or running:
        for gpu,(process,log) in list(running.items()):
            if process.poll() is not None:
                log.close()
                del running[gpu]
                if process.returncode:
                    raise RuntimeError(f'worker failed: {log.name}; other arena workers finish current shards')
                finished += 1
                if finished % 12 == 0:
                    from experiments.loso.tta_arena_report import export_reports
                    export_reports(args.root,REPORT/('smoke' if args.smoke else ''))
        snapshot = gpu_snapshot()
        compute = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid',
                                           '--format=csv,noheader,nounits'],text=True)
        compute_pids = {int(p.strip()) for p in compute.splitlines() if p.strip().isdigit()}
        pending = sum(process.pid not in compute_pids for process,_ in running.values())
        shared_slots = max(0,10-len(compute_pids)-pending)
        free = [g for g,util,mb in snapshot if g in args.gpus and util<=10 and mb>=8192 and g not in running]
        for gpu in free[:min(shared_slots,max(0,args.max_workers-len(running)))]:
            if not jobs:
                break
            # One fold per dispatch: re-check utilization before every assignment.
            job = jobs.popleft()
            number += 1
            stamp = f'{phase}_{time.time_ns()}_{number}_gpu{gpu}'
            jobpath = output(args.root/'queue'/(stamp+'.json'))
            write_json(jobpath,[job])
            logpath = output(args.root/'logs'/(stamp+'.log'))
            log = logpath.open('w')
            env = dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONDONTWRITEBYTECODE='1')
            cmd = ['nice','-n','10',PYTHON,'-B','-m','experiments.loso.run_tta_vs_sfkd_arena',
                '--phase',phase,'--jobs',str(jobpath),'--gpu',str(gpu),
                '--cached-ea-policy',args.cached_ea_policy]
            if args.smoke:
                cmd.append('--smoke')
            process = subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            running[gpu] = process,log
            write_json(args.root/'dispatch'/(stamp+'.json'),dict(job=job,pid=process.pid,
                gpu=gpu,snapshot=snapshot,command=cmd,wall_time=time.time(),nice=10,
                shared_compute_processes=len(compute_pids),pending_cuda=pending))
            print(f'DISPATCH {phase} {job} gpu={gpu} pid={process.pid}',flush=True)
        if jobs or running:
            time.sleep(max(10,args.poll_seconds))


def main():
    configure()
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--phase',choices=('teachers','students','report','all'),default='all')
    p.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS))
    p.add_argument('--teachers',nargs='+',choices=TEACHERS,default=list(TEACHERS))
    p.add_argument('--students',nargs='+',choices=STUDENTS,default=list(STUDENTS))
    p.add_argument('--subjects',nargs='+',type=int,choices=range(9),default=list(range(9)))
    p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=list(SEEDS))
    p.add_argument('--gpus',nargs='+',type=int,default=[0,1,2,3])
    p.add_argument('--max-workers',type=int,choices=range(1,5),default=4)
    p.add_argument('--poll-seconds',type=int,default=15)
    p.add_argument('--smoke',action='store_true',help='separate two-epoch engineering artifacts; never final results')
    p.add_argument('--jobs',help=argparse.SUPPRESS)
    p.add_argument('--gpu',type=int,help=argparse.SUPPRESS)
    p.add_argument('--cached-ea-policy',choices=('strict','balanced_cache_exception'),default='strict')
    args = p.parse_args()
    args.root = OUT/('smoke' if args.smoke else 'full')
    if args.jobs:
        worker(args)
        return
    if args.phase=='report':
        from experiments.loso.tta_arena_report import export_reports
        export_reports(args.root,REPORT/('smoke' if args.smoke else ''))
        return
    # A single controller lock limits all arena dispatchers to four workers.
    lockpath = output(OUT/'controller.lock')
    with lockpath.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan = dict(recipe=RECIPE,implementation=implementation(),arguments=vars(args)|{'root':str(args.root)},
                    caveats=['outer-test best-TTA selection is descriptive only; fixed-reference contrasts are primary'])
        write_json(args.root/('executed_plan_'+str(time.time_ns())+'.json'),plan)
        for phase in (('teachers','students') if args.phase=='all' else (args.phase,)):
            dispatch(args,phase)
        from experiments.loso.tta_arena_report import export_reports
        export_reports(args.root,REPORT/('smoke' if args.smoke else ''))


if __name__=='__main__':
    main()
