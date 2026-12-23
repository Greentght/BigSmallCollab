"""Two-threshold frozen-student audit; cached FM arrays only, no FM code."""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "TORCH_NUM_THREADS", "TORCH_NUM_INTEROP_THREADS", "BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[_key] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import argparse
import copy
import csv
import fcntl
import io
import json
from pathlib import Path
import random
import subprocess
import sys
import time
import warnings

import numpy as np
import torch
from scipy.linalg import eigh
from scipy.stats import pearsonr
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from experiments.loso import run_identity_collab_stage1 as stage
from experiments.storage import require_external_output, require_report_output
from models import get_adapter

EXPERIMENT = "student_center_shift_audit_v1"
ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = stage.RESULTS_ROOT / "loso" / EXPERIMENT
REPORT = stage.REPORTS_ROOT / EXPERIMENT
DATASETS, STUDENTS, SEEDS = stage.DATASETS, stage.STUDENTS, stage.SEEDS
VARIANTS = ("cbramod_global_mean", "cbramod_spatial_preserve")
ALPHAS = (0.1, 1., 10., 100., 1000., 10000., 100000.)
ALLOWED_GPUS = (1, 2, 4)
REGIMES = ("all", "k16", "k4", "k1_online", "k8_imbalanced_single_class", "ctrl_wrong_subj_fm")
PROTOCOL = dict(epochs=100, seeds=list(SEEDS), draw_seeds=list(range(666,671)),
    alphas=list(ALPHAS), ridge="trial_to_subject_offset_no_intercept",
    alpha_cv="inner_source_subject_LOSO_centroid_MSE_recomputed_reference_means",
    preprocessing="source_only_StandardScaler_no_PCA_exact_dual_eigendecomposition",
    centered_probe="LogisticRegression_L2_C1_lbfgs_tol1e-8_maxiter10000_no_scaling",
    native_ce=stage.PROTOCOL, geometry="raw_and_descriptive_coordinate_zscore",
    cpu_threads=1, num_workers=0, teacher_forward_calls=0,
    adfcnn_affine_reference="pre_LogSoftmax_convolution_scores_plus_native_normalized_check")


def implementation():
    return {**stage.implementation(), str(Path(__file__).relative_to(ROOT)): stage.sha_file(__file__),
            "docs/student_center_shift_audit_v1.md": stage.sha_file(ROOT / "docs/student_center_shift_audit_v1.md")}


def read_json(path):
    return json.loads(Path(path).read_text())


def validate_inputs(dataset):
    """Read-only validation; never calls Stage 1's mutating prepare()."""
    from data.loso_source import load_dataset_subjects
    import config
    expected = Path('/data1/llx') / dataset / 'wide_fre_band'
    if Path(config.load_loso_dataset_config(dataset)['source_directory']).resolve() != expected:
        raise ValueError('noncanonical broadband source')
    source = load_dataset_subjects(dataset, list(range(9)))
    if source.x.shape != (1296 if dataset == DATASETS[0] else 1400,
                          22 if dataset == DATASETS[0] else 3, 1000):
        raise ValueError('unexpected broadband source shape')
    folder = stage.CACHE / dataset
    identity = read_json(folder / 'verified_source.json')
    actual = dict(dataset=dataset, source_manifest_sha256=source.source_manifest_sha256,
        source_array_sha256=stage.array_hash(source.x), trial_uid_sha256=stage.array_hash(source.trial_uid),
        y_sha256=stage.array_hash(source.y), subjects_sha256=stage.array_hash(source.subjects))
    for key, value in actual.items():
        if identity[key] != value:
            raise ValueError(f'Stage 1 source identity mismatch: {key}')
    for variant in VARIANTS:
        vf = stage.FROZEN / dataset / variant
        m = read_json(vf / 'manifest.json')
        ref = identity['frozen'][variant]
        if (stage.sha_file(vf / 'manifest.json') != ref['manifest_sha256'] or
                stage.sha_file(vf / 'features.npz') != ref['features_sha256'] or
                m['features_file_sha256'] != ref['features_sha256'] or
                stage.digest(m['identity']) != ref['identity_sha256']):
            raise ValueError('Stage 0 manifest/features checksum mismatch')
        stage.validate_alignment(source, stage.load_npz(vf / 'features.npz'), m, variant)
    for name in STUDENTS:
        path = folder / f'{name}_inputs.npz'
        m = read_json(path.with_suffix('.json'))
        if (m['identity']['source'] != identity or m['identity']['config'] != stage.resolved_config(dataset,name)
                or stage.sha_file(path) != m['sha256']):
            raise ValueError('native input cache manifest/checksum mismatch')
        for p, h in m['identity']['preprocessing_implementation'].items():
            if stage.sha_file(ROOT / p) != h:
                raise ValueError(f'preprocessing implementation changed: {p}')
        a = stage.load_npz(path)
        for key, expected_array in [('y',source.y), ('subjects',source.subjects),
                ('trial_uid',source.trial_uid), ('sample_uid',source.sample_uid)]:
            if not np.array_equal(a[key],expected_array):
                raise ValueError(f'native input {key} ordering mismatch')
    print(f'VERIFIED {dataset}: broadband EEG, manifests, both FM arrays and native inputs', flush=True)
    return identity


def subset_draws(y):
    """Local target indices, shared by every estimator; labels only for stress test."""
    y = np.asarray(y)
    out = {'all':np.arange(len(y))[None,:]}
    for k in (16,4):
        out[f'k{k}'] = np.stack([np.random.default_rng(s).choice(len(y), k, replace=False)
                                for s in range(666,671)])
    out['k8_imbalanced_single_class'] = np.stack([
        np.random.default_rng(s).choice(np.flatnonzero(y == c),8,replace=False)
        for c in (0,1) for s in range(666,671)])
    return out


def subject_targets(h, subjects):
    keys = np.unique(subjects)
    mu = h.mean(0)
    centers = np.stack([h[subjects == u].mean(0)-mu for u in keys])
    indicator = (subjects[:,None] == keys[None,:]).astype(np.float64)
    return centers, indicator


class RidgeSubjectProjector:
    """fit accepts source arrays only; all inner transforms exclude validation subject.

    Targets have at most S-1 rank. Factoring through source onehot indicators
    exactly equals multioutput Ridge on repeated subject offsets, without storing
    a large D_teacher x D_student matrix. No target labels/features are accepted.
    """
    def __init__(self, alphas=ALPHAS):
        self.alphas = np.asarray(alphas,dtype=np.float64)

    @staticmethod
    def spectrum(z, subjects):
        scaler = StandardScaler().fit(z)
        x = scaler.transform(z)
        _, indicator = subject_targets(np.zeros((len(z),1)),subjects)
        # Exact primal if D<N, exact dual otherwise. Float64 throughout.
        if x.shape[1] < len(x):
            eig, vectors = eigh(x.T @ x, check_finite=False, driver='evd')
            rhs = vectors.T @ (x.T @ indicator)
            basis = vectors
        else:
            eig, vectors = eigh(x @ x.T, check_finite=False, driver='evd')
            rhs = vectors.T @ indicator
            basis = x.T @ vectors
        return scaler, np.maximum(eig,0), basis, rhs

    def fit(self, z_source, h_source, subjects_source, w, *, forbidden_subject):
        z = np.asarray(z_source,dtype=np.float64)
        h = np.asarray(h_source,dtype=np.float64)
        subjects = np.asarray(subjects_source)
        if len(z) != len(h) or len(h) != len(subjects) or forbidden_subject in subjects:
            raise ValueError('target leakage / unaligned source arrays')
        keys = np.unique(subjects)
        if len(keys) < 3:
            raise ValueError('need at least three source subjects')
        self.fit_subjects_ = keys.tolist()
        self.fit_source_sha256_ = dict(z=stage.array_hash(z), h=stage.array_hash(h),
                                      subjects=stage.array_hash(subjects))
        self.cv_splits_ = []
        full_errors, scalar_errors = [], []
        for val in keys:
            train, valid = subjects != val, subjects == val
            scaler,eig,basis,rhs = self.spectrum(z[train],subjects[train])
            centers,_ = subject_targets(h[train],subjects[train])
            true = h[valid].mean(0)-h[train].mean(0)
            query = (z[valid].mean(0)-scaler.mean_) / scaler.scale_
            spectral_query = query @ basis
            predictions = np.stack([((spectral_query / (eig+a)) @ rhs) @ centers for a in self.alphas])
            full_errors.append(np.mean((predictions-true)**2,axis=1))
            scalar_errors.append(((predictions-true) @ w)**2)
            self.cv_splits_.append(dict(validation_subject=int(val),
                fit_subjects=np.unique(subjects[train]).tolist(),
                scaler_fit_z_sha256=stage.array_hash(z[train]),
                student_reference_sha256=stage.array_hash(h[train].mean(0)),
                fm_reference_sha256=stage.array_hash(scaler.mean_),
                vector_mse=full_errors[-1].tolist(), scalar_mse=scalar_errors[-1].tolist()))
        self.cv_mse_ = np.mean(full_errors,axis=0)
        self.cv_scalar_mse_ = np.mean(scalar_errors,axis=0)
        self.alpha_ = float(self.alphas[np.argmin(self.cv_mse_)])
        self.alpha_1d_ = float(self.alphas[np.argmin(self.cv_scalar_mse_)])
        self.scaler_,eig,basis,rhs = self.spectrum(z,subjects)
        self.centers_,_ = subject_targets(h,subjects)
        self.coef_subject_ = (basis / (eig+self.alpha_)) @ rhs
        self.coef_subject_1d_ = (basis / (eig+self.alpha_1d_)) @ rhs
        self.scalar_centers_ = self.centers_ @ w
        return self

    def predict(self,z):
        return self.scaler_.transform(np.atleast_2d(z)) @ self.coef_subject_ @ self.centers_

    def predict_1d(self,z):
        return self.scaler_.transform(np.atleast_2d(z)) @ self.coef_subject_1d_ @ self.scalar_centers_

    def evidence(self):
        return dict(alpha=self.alpha_,alpha_1d=self.alpha_1d_,alphas=self.alphas.tolist(),
            vector_cv_mse=self.cv_mse_.tolist(),scalar_cv_mse=self.cv_scalar_mse_.tolist(),
            fit_subjects=self.fit_subjects_,source_hashes=self.fit_source_sha256_,cv=self.cv_splits_)


def linear_head(model,name):
    layer = model.fc if name == 'ifnet' else model.fc1 if name == 'eegnet' else model.classifier[0]
    weight = layer.weight.detach().reshape(2,-1).clone()
    bias = layer.bias.detach().clone() if layer.bias is not None else weight.new_zeros(2)
    return weight,bias


@torch.no_grad()
def extract(model,name,x,batch_size):
    """Restore native eval constraints afterwards; capture ADFCNN pre-LogSoftmax."""
    initial = copy.deepcopy(model.state_dict())
    model.eval()
    features, native, affine = [], [], []
    capture = []
    hook = model.classifier[0].register_forward_hook(lambda m,i,o: capture.append(o.flatten(1))) if name == 'adfcnn' else None
    try:
        for start in range(0,len(x),batch_size):
            h,logits = model(x[start:start+batch_size],return_features=True)
            features.append(h.cpu())
            native.append(logits.cpu())
            affine.append((capture.pop() if capture else logits).cpu())
        weight,bias = linear_head(model,name)
        h,logits,pre = torch.cat(features),torch.cat(native),torch.cat(affine)
        reconstructed = h @ weight.cpu().T + bias.cpu()
        error = float((reconstructed-pre).abs().max())
        normalized_error = float((reconstructed.log_softmax(1)-logits).abs().max()) if name == 'adfcnn' else error
        if error >= 1e-4 or normalized_error >= 1e-4:
            raise AssertionError(f'{name} affine/native head invariant failed: {error}, {normalized_error}')
        return h.numpy().astype(np.float64),logits.numpy(),weight.cpu().numpy().astype(np.float64),bias.cpu().numpy().astype(np.float64),dict(affine_max_abs=error,native_max_abs=normalized_error)
    finally:
        if hook is not None:
            hook.remove()
        model.load_state_dict(initial)


def shift_logits(logits,offsets,weight):
    return np.asarray(logits) - np.asarray(offsets) @ np.asarray(weight).T


def scalar_shift_logits(logits,scalar):
    out = np.array(logits,copy=True)
    out[...,1] -= np.asarray(scalar)
    return out


def geometry(h,y,subjects):
    def one(a):
        total = np.sum((a-a.mean(0))**2)
        def between(labels):
            return sum(np.sum(labels == u)*np.sum((a[labels == u].mean(0)-a.mean(0))**2) for u in np.unique(labels)) / total if total > 0 else None
        subj,task = between(subjects),between(y)
        return dict(student_var_subj_r2=subj,student_var_task_r2=task,
                    student_subj_to_task_var_ratio=subj/task if task else None)
    return dict(raw=one(h),coordinate_zscore=one(StandardScaler().fit_transform(h)))


def cosine(a,b):
    a,b = np.atleast_2d(a),np.asarray(b)
    den = np.linalg.norm(a,axis=-1)*np.linalg.norm(b)
    v = np.divide(a @ b,den,out=np.full(len(a),np.nan),where=den>0)
    return float(np.nanmean(v)) if np.isfinite(v).any() else None


def vector_r2(true,pred):
    den = np.sum((true-np.mean(true))**2)
    return float(1-np.sum((true-pred)**2)/den) if den > 0 else None


def diagnostics(h,ht,y,yt,subjects,zs,weight,bias,trial_uids):
    mu,mut = h.mean(0),ht.mean(0)
    true = mut-mu
    w = weight[1]-weight[0]
    raw = ht @ weight.T + bias
    predictions,metrics,qualities = {},{},{}
    draws = subset_draws(yt)
    arrays = dict(y=yt,trial_uid=trial_uids,true_offset=true,
                  logit_offset_true=np.array(true@w))
    for regime,idx in draws.items():
        arrays['draw_'+regime] = idx
    def record(condition,logits):
        logits = np.asarray(logits)
        if logits.ndim == 2:
            logits = logits[None,:,:]
        p = logits.argmax(-1)
        arrays['logits_'+condition] = logits
        arrays['prediction_'+condition] = p
        metrics[condition] = stage.score(yt,p)
    record('raw_ce',raw)
    record('oracle_self_center_all',shift_logits(raw,true,weight))
    record('oracle_self_center_zero',shift_logits(raw,mut,weight))
    centered = h.copy()
    for u in np.unique(subjects):
        centered[subjects == u] -= h[subjects == u].mean(0)
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        probe = LogisticRegression(C=1.,solver='lbfgs',tol=1e-8,max_iter=10000).fit(centered,y)
    record('centered_probe_oracle',np.column_stack([np.zeros(len(ht)),probe.decision_function(ht-mut)]))
    for regime,idx in draws.items():
        offsets = np.stack([ht[draw].mean(0)-mu for draw in idx])
        record('student_self_center__'+regime,np.stack([shift_logits(raw,o,weight) for o in offsets]))
    metrics['student_self_center__k1_online'] = dict(accuracy=None,balanced_accuracy=None,status='N/A_degenerate_Hi_minus_Hi_plus_mu_train')
    for variant,(z,zt) in zs.items():
        held_out = int(np.setdiff1d(np.arange(9),np.unique(subjects))[0])
        projector = RidgeSubjectProjector().fit(z,h,subjects,w,forbidden_subject=held_out)
        pred = projector.predict(zt.mean(0))[0]
        pred_1d = float(projector.predict_1d(zt.mean(0))[0])
        pred_trial = projector.predict(zt)
        scalar_trial = projector.predict_1d(zt)
        q = dict(offset_cosine_all=cosine(pred,true),offset_r2_all=vector_r2(true,pred),
            logit_offset_true=float(true@w),logit_offset_pred=float(pred@w),
            logit_offset_pred_1d=pred_1d,offset_cosine_k1=cosine(pred_trial,true),
            logit_offset_mae_k1=float(np.abs(pred_trial@w-true@w).mean()),
            logit_offset_mae_k1_1d=float(np.abs(scalar_trial-true@w).mean()),
            evidence=projector.evidence())
        qualities[variant] = q
        arrays['pred_offset_'+variant] = pred
        arrays['pred_offset_k1_'+variant] = pred_trial
        arrays['logit_offset_k1_1d_'+variant] = scalar_trial
        for regime,idx in draws.items():
            offsets = projector.predict(np.stack([zt[draw].mean(0) for draw in idx]))
            scalars = projector.predict_1d(np.stack([zt[draw].mean(0) for draw in idx]))
            record('fm_proj_center__'+variant+'__'+regime,np.stack([shift_logits(raw,o,weight) for o in offsets]))
            record('proj_1d_logit__'+variant+'__'+regime,np.stack([scalar_shift_logits(raw,o) for o in scalars]))
        record('fm_proj_center__'+variant+'__k1_online',shift_logits(raw,pred_trial,weight))
        record('proj_1d_logit__'+variant+'__k1_online',scalar_shift_logits(raw,scalar_trial))
        wrong_means = np.stack([z[subjects == u].mean(0) for u in np.unique(subjects)])
        record('fm_proj_center__'+variant+'__ctrl_wrong_subj_fm',np.stack([shift_logits(raw,o,weight) for o in projector.predict(wrong_means)]))
        record('proj_1d_logit__'+variant+'__ctrl_wrong_subj_fm',np.stack([scalar_shift_logits(raw,o) for o in projector.predict_1d(wrong_means)]))
    arrays['wrong_source_subjects'] = np.unique(subjects)
    geom = dict(source=geometry(h,y,subjects),
        all=geometry(np.concatenate([h,ht]),np.concatenate([y,yt]),
                     np.concatenate([subjects,np.full(len(ht),-1)])),
        target_mean_shift_norm=float(np.linalg.norm(true)),
        target_logit_shift=float(true@w),probe_iterations=probe.n_iter_.tolist())
    return metrics,qualities,geom,arrays


def fold_folder(dataset,name,subject,seed):
    return ARTIFACTS / dataset / name / f'subject_{subject}' / f'seed_{seed}'


def read_completed(folder,identity=None):
    path = folder / 'result.json'
    if not path.exists():
        if (folder / 'predictions.npz').exists():
            raise RuntimeError(f'partial completion; refusing silent retraining: {folder}')
        return None
    r = read_json(path)
    if identity is not None and r['identity'] != identity:
        raise RuntimeError(f'completed identity mismatch: {folder}')
    if stage.sha_file(folder / 'predictions.npz') != r['predictions_sha256']:
        raise RuntimeError('completed predictions missing/corrupt')
    return r


def anchor_record(dataset,name,subject,seed):
    folder = stage.fold_folder(stage.ARTIFACTS,dataset,name,subject,seed,'ce_matched')
    r = read_json(folder / 'result.json')
    for f,h in r['files_sha256'].items():
        if stage.sha_file(folder / f) != h:
            raise ValueError('CE anchor completion evidence corrupted')
    for p,h in r['identity']['implementation_sha256'].items():
        if stage.sha_file(ROOT / p) != h:
            raise ValueError(f'Stage 1 implementation changed: {p}')
    return r,folder


def run_fold(job,hashes,resource):
    dataset,name,subject,seed = job
    cfg = stage.resolved_config(dataset,name)
    anchor,anchor_path = anchor_record(*job)
    if anchor['identity']['resolved_config'] != cfg or anchor['evaluation_epoch'] != 100:
        raise ValueError('native recipe differs from CE anchor')
    inputs_path = stage.CACHE / dataset / f'{name}_inputs.npz'
    m = read_json(inputs_path.with_suffix('.json'))
    if stage.sha_file(inputs_path) != m['sha256'] or m['identity']['source'] != anchor['identity']['source']:
        raise ValueError('input cache no longer matches anchor')
    identity = dict(experiment=EXPERIMENT,dataset=dataset,student=name,held_out=subject,seed=seed,
        protocol=PROTOCOL,resolved_config=cfg,implementation_sha256=hashes,
        source=m['identity']['source'],input_sha256=m['sha256'],
        anchor_path=str(anchor_path),anchor_sha256=stage.sha_file(anchor_path / 'result.json'))
    folder = require_external_output(fold_folder(*job))
    if read_completed(folder,identity) is not None:
        print(f'REUSE {job}',flush=True)
        return
    start = time.monotonic()
    a = stage.load_npz(inputs_path)
    train,test = np.flatnonzero(a['subjects'] != subject),np.flatnonzero(a['subjects'] == subject)
    if not np.array_equal(np.unique(a['subjects'][train]),np.delete(np.arange(9),subject)):
        raise ValueError('not eight source subjects')
    for key,hash_key in [('y','y_sha256'),('subjects','subjects_sha256'),('trial_uid','trial_uid_sha256')]:
        if stage.array_hash(a[key]) != identity['source'][hash_key]:
            raise ValueError('input ordering changed')
    zs = {}
    for variant in VARIANTS:
        vp = stage.FROZEN / dataset / variant / 'features.npz'
        if stage.sha_file(vp) != identity['source']['frozen'][variant]['features_sha256']:
            raise ValueError('FM bytes changed')
        za = stage.load_npz(vp)
        for key in ('y','subjects','trial_uid','sample_uid'):
            if not np.array_equal(za[key],a[key]):
                raise ValueError('FM/native row alignment changed')
        zs[variant] = za['features'][train],za['features'][test]
    device = torch.device('cuda:0')
    x,xt = (torch.as_tensor(a['x'][idx],device=device) for idx in (train,test))
    y = torch.as_tensor(a['y'][train],device=device)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    model = get_adapter(name,device=device,**cfg).build(2)
    initial_hash = stage.state_hash(model)
    zero = stage.epoch_zero(model,x[:cfg['batch_size']])
    if initial_hash != anchor['randomness']['student_initial_sha256'] or zero != anchor['randomness']['epoch_zero']:
        raise AssertionError('CE initialization/epoch-zero parity failed')
    optimizer = torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=100)
    shuffle = torch.Generator(device='cpu').manual_seed(seed)
    history = []
    for epoch in range(1,101):
        model.train()
        order = torch.randperm(len(train),generator=shuffle)
        if stage.array_hash(order.numpy()) != anchor['randomness']['shuffle'][epoch-1]:
            raise AssertionError('CE shuffle parity failed')
        if stage.rng_hash() != anchor['randomness']['dropout_rng'][epoch-1]['before']:
            raise AssertionError('CE pre-epoch RNG parity failed')
        order = order.to(device)
        total = torch.zeros((),device=device)
        for offset in range(0,len(train),cfg['batch_size']):
            idx = order[offset:offset+cfg['batch_size']]
            optimizer.zero_grad(set_to_none=True)
            _,logits = model(x[idx],return_features=True)
            ce = torch.nn.functional.cross_entropy(logits,y[idx])
            loss = ce + stage.cka_weight(epoch)*ce.new_zeros(())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            total += ce.detach()*len(idx)
        schedule.step()
        if stage.rng_hash() != anchor['randomness']['dropout_rng'][epoch-1]['after']:
            raise AssertionError('CE post-epoch RNG parity failed')
        history.append(dict(epoch=epoch,ce=float(total/len(train))))
        if epoch in (1,50,100):
            print(f'TRAIN {job} epoch={epoch} CE={history[-1]["ce"]:.5f}',flush=True)
    training_seconds = time.monotonic()-start
    ht,native,weight,bias,eqt = extract(model,name,xt,cfg['batch_size'])
    h,_,_,_,eqs = extract(model,name,x,cfg['batch_size'])
    old = stage.load_npz(anchor_path / 'predictions.npz')
    if not np.array_equal(old['trial_uid'],a['trial_uid'][test]) or not np.array_equal(old['y'],a['y'][test]):
        raise ValueError('anchor predictions row mismatch')
    parity_error = float(np.max(np.abs(native-old['logits_ce_matched'][0])))
    if not np.array_equal(native.argmax(-1),old['prediction_ce_matched'][0]) or parity_error >= 1e-4:
        raise AssertionError(f'raw CE parity failed: max native difference {parity_error}')
    # Release every student/head/optimizer weight before CPU projector diagnostics.
    parameters = sum(p.numel() for p in model.parameters())
    del model,optimizer,schedule,x,xt,y
    torch.cuda.empty_cache()
    metrics,qualities,geom,arrays = diagnostics(h,ht,a['y'][train],a['y'][test],a['subjects'][train],
                                              zs,weight,bias,a['trial_uid'][test])
    raw_prediction = arrays['prediction_raw_ce'][0]
    if not np.array_equal(raw_prediction,old['prediction_ce_matched'][0]):
        raise AssertionError('affine/raw CE classification parity failed')
    arrays.update(subjects=a['subjects'][test],sample_uid=a['sample_uid'][test],native_logits=native)
    stage.atomic_npz(folder / 'predictions.npz',**arrays)
    record = dict(identity=identity,metrics=metrics,projector_quality=qualities,geometry=geom,
        invariants=dict(test=eqt,source=eqs,native_ce_max_abs=parity_error,
            native_ce_prediction_equal=True,initial_state_equal=True,all_epoch_rng_and_shuffle_equal=True),
        history=history,resource=resource,base_student_parameters=parameters,
        training_seconds=training_seconds,wall_seconds=time.monotonic()-start,
        teacher_forward_calls=0,retained_model_weights=False,
        predictions_sha256=stage.sha_file(folder / 'predictions.npz'),
        software=dict(python=sys.version,torch=torch.__version__,numpy=np.__version__))
    stage.atomic_json(folder / 'result.json',record)
    print(f'DONE {job} seconds={record["wall_seconds"]:.1f} raw={metrics["raw_ce"]["accuracy"]:.2f} oracle={metrics["oracle_self_center_all"]["accuracy"]:.2f}',flush=True)


def csv_report(path,rows):
    path = require_report_output(path)
    fields = list(dict.fromkeys(k for row in rows for k in row)) or ['dataset','student']
    stream = io.StringIO()
    writer = csv.DictWriter(stream,fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow({k:format(v,'.8f') if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(stream.getvalue())
    tmp.replace(path)


def effect_stats(values,prefix):
    mean,low,high = stage.paired_summary(values)
    return {prefix:mean,prefix+'_ci95_low':low,prefix+'_ci95_high':high,
        prefix+'_pos':int(np.sum(values>1e-9)),prefix+'_zero':int(np.sum(np.abs(values)<=1e-9)),
        prefix+'_neg':int(np.sum(values < -1e-9))}


def export_reports(*,print_table=True):
    plan_path = ARTIFACTS / 'executed_plan.json'
    plan = read_json(plan_path) if plan_path.exists() else None
    records,quality_rows,subject_rows,rows,sources = {},[],[],[],[]
    for d in DATASETS:
        for n in STUDENTS:
            for u in range(9):
                for s in SEEDS:
                    folder = fold_folder(d,n,u,s)
                    if not (folder / 'result.json').exists():
                        continue
                    r = read_completed(folder)
                    i = r['identity']
                    if (i['dataset'],i['student'],i['held_out'],i['seed']) != (d,n,u,s) or i['protocol'] != PROTOCOL:
                        raise ValueError('result path/protocol mismatch')
                    if plan is None or i['implementation_sha256'] != plan['implementation_sha256']:
                        raise ValueError('result differs from executed implementation')
                    a = stage.load_npz(folder / 'predictions.npz')
                    for c,m in r['metrics'].items():
                        if m['accuracy'] is not None and stage.score(a['y'],a['prediction_'+c]) != m:
                            raise ValueError('retained predictions disagree with metrics')
                    records[d,n,u,s] = r
                    sources.append(dict(path=str(folder / 'result.json'),sha256=stage.sha_file(folder / 'result.json')))
            complete = all((d,n,u,s) in records for u in range(9) for s in SEEDS)
            cell = [r for (dd,nn,_,_),r in records.items() if (dd,nn)==(d,n)]
            if not cell:
                continue
            conditions = list(cell[0]['metrics'])
            for c in conditions:
                row = dict(dataset=d,student=stage.DISPLAY[n],condition=c,
                           completed_seed_folds=len(cell),expected_seed_folds=27,
                           status='complete' if complete else 'pending')
                if c == 'student_self_center__k1_online':
                    row['status'] = 'N/A_degenerate'
                    rows.append(row)
                    continue
                if complete:
                    for metric in ('accuracy','balanced_accuracy'):
                        values = np.array([[records[d,n,u,s]['metrics'][c][metric] for u in range(9)] for s in SEEDS])
                        val = values.mean(0)
                        raw = np.array([np.mean([records[d,n,u,s]['metrics']['raw_ce'][metric] for s in SEEDS]) for u in range(9)])
                        row[metric] = float(values.mean(1).mean())
                        row.update(effect_stats(val-raw,metric+'_delta_vs_raw_ce'))
                        if c.startswith(('fm_proj_center__','proj_1d_logit__')):
                            regime = c.split('__')[-1]
                            for label,control in [('fm_minus_self','student_self_center__'+regime),
                                    ('correct_minus_wrong',c.rsplit('__',1)[0]+'__ctrl_wrong_subj_fm')]:
                                if regime == 'ctrl_wrong_subj_fm' or control not in cell[0]['metrics'] or cell[0]['metrics'][control]['accuracy'] is None:
                                    continue
                                ctrl = np.array([np.mean([records[d,n,u,s]['metrics'][control][metric] for s in SEEDS]) for u in range(9)])
                                row.update(effect_stats(val-ctrl,metric+'_'+label))
                        for u in range(9):
                            if metric == 'accuracy':
                                sr = dict(dataset=d,student=stage.DISPLAY[n],condition=c,subject=u,
                                    seeds='666,667,668',accuracy=float(val[u]),accuracy_delta_vs_raw_ce=float(val[u]-raw[u]))
                                for scope in ('source','all'):
                                    for k in records[d,n,u,SEEDS[0]]['geometry'][scope]['raw']:
                                        sr[scope+'_'+k] = float(np.mean([records[d,n,u,s]['geometry'][scope]['raw'][k] for s in SEEDS]))
                                sr['target_mean_shift_norm'] = float(np.mean([records[d,n,u,s]['geometry']['target_mean_shift_norm'] for s in SEEDS]))
                                subject_rows.append(sr)
                            else:
                                subject_rows[-9+u].update(balanced_accuracy=float(val[u]),balanced_accuracy_delta_vs_raw_ce=float(val[u]-raw[u]))
                rows.append(row)
            for variant in VARIANTS:
                qrow = dict(dataset=d,student=stage.DISPLAY[n],representation=variant,
                            completed_seed_folds=len(cell),expected_seed_folds=27)
                if complete:
                    for k in cell[0]['projector_quality'][variant]:
                        if k == 'evidence':
                            continue
                        vals = [records[d,n,u,s]['projector_quality'][variant][k] for u in range(9) for s in SEEDS]
                        qrow[k] = float(np.mean(vals)) if all(v is not None for v in vals) else None
                    true = np.array([np.mean([records[d,n,u,s]['projector_quality'][variant]['logit_offset_true'] for s in SEEDS]) for u in range(9)])
                    for label,key in [('full','logit_offset_pred'),('1d','logit_offset_pred_1d')]:
                        pred = np.array([np.mean([records[d,n,u,s]['projector_quality'][variant][key] for s in SEEDS]) for u in range(9)])
                        qrow['logit_'+label+'_pearson_subjects'] = float(pearsonr(true,pred).statistic) if np.std(true)>0 and np.std(pred)>0 else None
                        qrow['logit_'+label+'_r2_subjects'] = vector_r2(true,pred)
                        qrow['logit_'+label+'_mae_subjects'] = float(np.abs(true-pred).mean())
                        qrow['logit_'+label+'_pearson_each_seed'] = json.dumps([float(pearsonr(
                            [records[d,n,u,s]['projector_quality'][variant]['logit_offset_true'] for u in range(9)],
                            [records[d,n,u,s]['projector_quality'][variant][key] for u in range(9)]).statistic) for s in SEEDS])
                quality_rows.append(qrow)
    # The user-facing Stage 1 CSV is an independent aggregate parity check.
    anchor_rows = list(csv.DictReader((stage.REPORT / 'summary.csv').open()))
    for row in rows:
        if row['condition'] != 'raw_ce' or 'accuracy' not in row:
            continue
        anchor = next(r for r in anchor_rows if r['dataset']==row['dataset'] and r['student']==row['student'] and r['condition']=='ce_matched')
        for metric in ('accuracy','balanced_accuracy'):
            delta = row[metric]-float(anchor[metric])
            if abs(delta)>1e-5:
                raise AssertionError(f'Stage 1 summary parity failed: {row["dataset"]}/{row["student"]}: {delta}')
            row[metric+'_stage1_parity_delta_pp'] = delta
    decisions = []
    for d in DATASETS:
        for n in STUDENTS:
            group = [r for r in rows if r['dataset']==d and r['student']==stage.DISPLAY[n]]
            lookup = {r['condition']:r for r in group}
            oracle = lookup.get('oracle_self_center_all',{})
            t1 = 'pending'
            if 'accuracy' in oracle:
                t1 = 'supported' if oracle['accuracy_delta_vs_raw_ce_ci95_low']>0 else 'negative' if oracle['accuracy_delta_vs_raw_ce_ci95_high']<0 else 'inconclusive'
            for variant in VARIANTS:
                for method in ('fm_proj_center','proj_1d_logit'):
                    for regime in ('all','k16','k4','k1_online','k8_imbalanced_single_class'):
                        r = lookup.get(method+'__'+variant+'__'+regime,{})
                        t2 = 'pending'
                        if 'accuracy' in r:
                            comparisons = ['accuracy_delta_vs_raw_ce','accuracy_correct_minus_wrong']
                            if regime != 'k1_online':
                                comparisons.append('accuracy_fm_minus_self')
                            t2 = 'supported' if all(r[k+'_ci95_low']>0 for k in comparisons) else 'negative' if any(r[k+'_ci95_high']<0 for k in comparisons) else 'inconclusive'
                        decisions.append(dict(dataset=d,student=stage.DISPLAY[n],method=method,representation=variant,
                            regime=regime,threshold1=t1,threshold2=t2,
                            self_comparison='N/A_degenerate' if regime=='k1_online' else 'paired',
                            retain='supported' if t1==t2=='supported' else 'not_established'))
    summary = dict(experiment=EXPERIMENT,completed_folds=len(records),expected_folds=162,complete=len(records)==162,
        protocol=PROTOCOL,aggregation='equal subjects within seed, then equal seeds 666,667,668; paired contrasts across nine seed-averaged subjects',
        uncertainty='two-sided Student-t 95%, descriptive, no multiplicity adjustment',
        condition_summary=rows,projector_quality=quality_rows,decisions=decisions,result_sources=sources,
        limitations=['Outer tests never select parameters','All/K16/K4/K8 are transductive',
            'K8 class labels construct diagnostic stress test only','K1 self-center is degenerate',
            'ADFCNN affine invariant references pre-LogSoftmax scores',
            'No FM encoder instantiation or forward; cached extraction cost excluded',
            'Unknown FM pretraining overlap; identity association is not causal proof'])
    csv_report(REPORT / 'summary.csv',rows)
    csv_report(REPORT / 'projector_quality.csv',quality_rows)
    csv_report(REPORT / 'per_subject.csv',subject_rows)
    stage.atomic_json(require_report_output(REPORT / 'summary.json'),summary)
    if print_table:
        print(f'COMPLETION {len(records)}/162 CE folds')
        print('dataset       student  raw CE   oracle  delta [95%CI]       threshold1')
        for d in DATASETS:
            for n in STUDENTS:
                group = {r['condition']:r for r in rows if r['dataset']==d and r['student']==stage.DISPLAY[n]}
                o,raw = group.get('oracle_self_center_all',{}),group.get('raw_ce',{})
                if 'accuracy' in o:
                    status = next(x['threshold1'] for x in decisions if x['dataset']==d and x['student']==stage.DISPLAY[n])
                    print(f'{d:13} {stage.DISPLAY[n]:7} {raw["accuracy"]:7.2f} {o["accuracy"]:7.2f} {o["accuracy_delta_vs_raw_ce"]:+6.2f} [{o["accuracy_delta_vs_raw_ce_ci95_low"]:+.2f},{o["accuracy_delta_vs_raw_ce_ci95_high"]:+.2f}] {status}')
        print('Threshold2: dataset/student/representation/method | regime | Acc | deltaRaw | FM-self | decision')
        for x in decisions:
            if x['threshold2']=='pending' or x['regime'] not in ('k4','k8_imbalanced_single_class'):
                continue
            c = x['method']+'__'+x['representation']+'__'+x['regime']
            r = next(r for r in rows if r['dataset']==x['dataset'] and r['student']==x['student'] and r['condition']==c)
            print(f'{x["dataset"]}/{x["student"]}/{x["representation"]}/{x["method"]} | {x["regime"]} | {r["accuracy"]:.2f} | {r["accuracy_delta_vs_raw_ce"]:+.2f} | {r["accuracy_fm_minus_self"]:+.2f} | {x["threshold2"]}')
    return summary


def idle_gpu(gpu):
    snap = stage.gpu_snapshot()[gpu]
    rows = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
    busy = any(row.split(',')[0].strip()==snap['uuid'] for row in rows.splitlines())
    return snap,not busy and snap['utilization']==0 and snap['free_mib']>=8192


def worker(args):
    if args.gpu not in ALLOWED_GPUS or os.environ.get('CUDA_VISIBLE_DEVICES') != str(args.gpu):
        raise ValueError('only one authorized physical GPU may be visible')
    if os.getpriority(os.PRIO_PROCESS,0)<10:
        raise ValueError('nice >=10 required')
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise ValueError('exactly one visible GPU required')
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    plan = read_json(ARTIFACTS / 'executed_plan.json')
    hashes = implementation()
    if hashes != plan['implementation_sha256']:
        raise ValueError('worker implementation differs from plan')
    resource = dict(physical_gpu=args.gpu,snapshot=stage.gpu_snapshot()[args.gpu],
        nice=os.getpriority(os.PRIO_PROCESS,0),cpu_threads=1,num_workers=0,pid=os.getpid(),
        cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'])
    # CUDA reservation is registered before the coordinator dispatches again.
    torch.zeros(1,device='cuda:0')
    for job in read_json(args.jobs):
        if implementation()!=hashes:
            raise RuntimeError('source changed during sweep')
        if stage.gpu_snapshot()[args.gpu]['free_mib']<8192:
            raise RuntimeError('8 GiB free guard before next fold')
        run_fold(job,hashes,resource)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=('prepare','smoke','run','worker','report'),default='run')
    p.add_argument('--gpus',nargs='+',type=int,default=list(ALLOWED_GPUS))
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--gpu',type=int)
    p.add_argument('--jobs')
    args = p.parse_args()
    stage.cpu_budget()
    if args.phase=='worker':
        worker(args)
        return
    if args.phase=='report':
        export_reports()
        return
    if not set(args.gpus).issubset(ALLOWED_GPUS) or len(set(args.gpus))!=len(args.gpus) or not 1<=args.workers<=3:
        raise ValueError('only GPUs 1,2,4; maximum three workers')
    if os.getpriority(os.PRIO_PROCESS,0)<10:
        raise ValueError('launch with nice -n 10')
    ARTIFACTS.mkdir(parents=True,exist_ok=True)
    with (ARTIFACTS / 'coordinator.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        provenance = {d:validate_inputs(d) for d in DATASETS}
        if args.phase=='prepare':
            return
        jobs = [[d,n,u,s] for d in DATASETS for n in STUDENTS for u in range(9) for s in SEEDS]
        plan = dict(experiment=EXPERIMENT,protocol=PROTOCOL,implementation_sha256=implementation(),
            source=provenance,all_jobs=jobs,expected_folds=162,allowed_gpus=list(ALLOWED_GPUS),
            workers=3,selection='inner_source_LOSO_only',outer_test='evaluation_only')
        plan_path = ARTIFACTS / 'executed_plan.json'
        if plan_path.exists() and read_json(plan_path)!=plan:
            raise ValueError('existing executed plan differs; refusing overwrite')
        stage.atomic_json(plan_path,plan)
        if args.phase=='smoke':
            jobs=jobs[:1]
        elif read_completed(fold_folder(*jobs[0])) is None:
            raise ValueError('complete one-fold smoke before full dispatch')
        gpu_ids=args.gpus[:min(args.workers,len(jobs))]
        children,logs=[],[]
        try:
            for idx,gpu in enumerate(gpu_ids):
                while True:
                    snap,ok=idle_gpu(gpu)
                    if ok:
                        break
                    print(f'WAIT idle GPU {gpu}: {snap}',flush=True)
                    time.sleep(10)
                jobs_path=ARTIFACTS / f'gpu_{gpu}_jobs.json'
                stage.atomic_json(jobs_path,jobs[idx::len(gpu_ids)])
                log=(ARTIFACTS / f'gpu_{gpu}.log').open('a',buffering=1)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1')
                cmd=['nice','-n','10',sys.executable,'-B','-m','diagnostics.student_center_shift_audit',
                     '--phase','worker','--gpu',str(gpu),'--jobs',str(jobs_path)]
                child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                children.append(child)
                logs.append(log)
                stage.atomic_json(ARTIFACTS / f'gpu_{gpu}_dispatch.json',dict(pid=child.pid,snapshot=snap,command=cmd))
                print(f'DISPATCH GPU {gpu} PID {child.pid} folds={len(jobs[idx::len(gpu_ids)])}',flush=True)
            last=0
            while any(c.poll() is None for c in children):
                if any(c.poll() not in (None,0) for c in children):
                    raise RuntimeError('worker failed; inspect external GPU logs')
                if time.monotonic()-last>45:
                    summary=export_reports(print_table=False)
                    print(f'PROGRESS {summary["completed_folds"]}/162',flush=True)
                    last=time.monotonic()
                time.sleep(5)
            if any(c.returncode!=0 for c in children):
                raise RuntimeError('worker failed; inspect external GPU logs')
            summary=export_reports()
            if args.phase=='run' and not summary['complete']:
                raise RuntimeError('full sweep returned without all 162 folds')
        finally:
            for c in children:
                if c.poll() is None:
                    c.terminate()
            for log in logs:
                log.close()


if __name__=='__main__':
    main()
