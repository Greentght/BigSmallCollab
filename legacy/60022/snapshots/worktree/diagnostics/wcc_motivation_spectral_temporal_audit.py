"""Cross-teacher spectral bias and temporal-window physiological alignment audit.

Strictly single CPU thread, nice=10, zero test leakage, 0-mismatch CE parity.
Covers all 3 foundation teachers (CBraMod, MIRepNet, NeuroGPT) and 2 lightweight
students (IFNet, EEGNet) on BNCI2014001.
"""
from __future__ import annotations

import os
THREAD_KEYS = (
    'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
    'OMP_THREAD_LIMIT', 'NUMEXPR_MAX_THREADS', 'BIGSMALLCOLLAB_CPU_THREADS',
)
for _k in THREAD_KEYS:
    os.environ[_k] = '1'

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eigh
from scipy.signal import butter, hilbert, sosfiltfilt, spectrogram
from scipy.special import softmax
from scipy.stats import spearmanr
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
import torch
from torch.nn import functional as F

import config
from collab.all45_nocam_vs_kd import teacher_probe
from data.channels import BNCI2014001_chn_names
from diagnostics import wcc_step2_metrics as m
from experiments.bidir import all45_nocam_vs_kd_protocol as p
from experiments.bidir import fixed_fewshot as f
from experiments.bidir.ce_rng_replay import build as build_ce_replay
from experiments.storage import REPORTS_ROOT, require_report_output

FS = 250
BANDS_6 = (
    ('delta', 1.0, 4.0),
    ('theta', 4.0, 8.0),
    ('mu', 8.0, 13.0),
    ('low_beta', 13.0, 20.0),
    ('high_beta', 20.0, 30.0),
    ('gamma', 30.0, 40.0),
)
TEACHERS = ('cbramod', 'mirepnet', 'neurogpt')
STUDENTS = ('ifnet', 'eegnet')
ALL_MODELS = TEACHERS + STUDENTS
STEP2_CBRAMOD_DIR = Path(
    '/data1/llx/BigSmallcollab/results/diagnostics/wcc_nocam_folded_step2_v1/teacher_terminals/BNCI2014001'
)


def bandpass(x: np.ndarray, low: float, high: float, fs: int = FS, order: int = 4) -> np.ndarray:
    sos = butter(order, (low, high), btype='bandpass', fs=fs, output='sos')
    return sosfiltfilt(sos, np.asarray(x, dtype=np.float64), axis=-1)


def occlude_window(raw: np.ndarray, baseline: np.ndarray, window: int, fs: int = FS) -> np.ndarray:
    out = raw.copy()
    sl = slice(window * fs, (window + 1) * fs)
    out[:, :, sl] = baseline[:, :, sl]
    return out


def predict_model_and_probe(adapter, model, name, dataset, split, raw_test, device, probe=None):
    mod_split = dict(split)
    mod_split['x_test_raw'] = raw_test.astype(np.float32)
    _, test_tensor, _ = f.prepare_input(name, dataset, mod_split, adapter)
    batch_size = int(adapter.cfg.get('batch_size', 16))
    logits_list, maps_list = [], []
    model.eval()
    if probe is not None:
        probe.eval()
    with torch.no_grad():
        for chunk in test_tensor.split(batch_size):
            z = adapter.forward(model, chunk.to(device))[1]
            logits_list.append(z.cpu().numpy())
            if probe is not None:
                _, maps = probe.take(len(chunk))
                maps_list.append(maps.cpu())
    logits = np.concatenate(logits_list, axis=0)
    if probe is None:
        return logits, None, None
    maps_all = torch.cat(maps_list, dim=0)
    t4 = F.adaptive_avg_pool1d(maps_all, 4).numpy()
    return logits, t4, maps_all.numpy()


def train_or_load_model(name, dataset, subject, seed, split, cal_uids, test_uids, frozen, device, with_probe=False):
    pair = f'{name}_ifnet' if name in TEACHERS else f'cbramod_{name}'
    spec = p.job(pair, dataset, 'wcc_no_cam_folded', subject, seed)
    module = p.expected_module(frozen, spec)
    protocol = frozen['protocol']
    ref = frozen['references'][p.ref_key(pair, dataset, subject, seed)]['ce'][name]
    classes = int(config.load_dataset_config(dataset)['num_classes'])

    random.seed(seed)
    np.random.seed(seed)
    adapter, model, stream, _ = build_ce_replay(name, dataset, split, classes, seed, device, ref, protocol)
    x_cal, _, _ = f.prepare_input(name, dataset, split, adapter)

    probe = None
    if with_probe:
        probe_seed = seed + module['probe_head_seed_offset'] + protocol['model_seed_offsets'][name]
        probe = teacher_probe(model, name, classes, int(split['x_cal_raw'].shape[1]), probe_seed).to(device)

    ckpt_path = STEP2_CBRAMOD_DIR / f's{subject}_seed{seed}.pt'
    if name == 'cbramod' and ckpt_path.exists():
        saved = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        model.load_state_dict(saved['teacher'])
        if probe is not None and 'probe' in saved:
            probe.load_state_dict(saved['probe'])
        model.eval()
        if probe is not None:
            probe.eval()
        logits, t4, maps = predict_model_and_probe(adapter, model, name, dataset, split, split['x_test_raw'], device, probe)
        u, y_ref, pred_ref = p.prediction(ref['path'], name)
        m.verify_predictions(test_uids, split['y_test'], logits.argmax(1), u, y_ref, pred_ref)
        return adapter, model, probe, logits, t4, maps

    native = ref['parameters']
    opt_cls = {'adam': torch.optim.Adam, 'adamw': torch.optim.AdamW}[native['optimizer_type']]
    opt = opt_cls(
        model.parameters(),
        lr=float(native['lr']),
        weight_decay=float(native['weight_decay']),
        eps=float(native['optimizer_eps']),
        betas=tuple(native['optimizer_betas']),
    )
    probe_opt = None
    if probe is not None:
        probe_opt = torch.optim.AdamW(probe.parameters(), lr=module['probe_lr'], weight_decay=module['probe_wd'])

    batch_size = int(native['batch_size'])
    labels = torch.as_tensor(split['y_cal'], dtype=torch.long)
    generator = torch.Generator().manual_seed(seed + int(protocol['shuffle_seed_offset']))

    for epoch in range(100):
        model.train()
        if probe is not None:
            probe.train()
        order = torch.randperm(len(labels), generator=generator)
        for rows in order.split(batch_size):
            opt.zero_grad(set_to_none=True)
            with stream.use(len(rows)):
                z = adapter.forward(model, x_cal[rows].to(device))[1]
            y = labels[rows].to(device)
            if probe is not None:
                probe_logits, _ = probe.take(len(rows))
            ce = F.cross_entropy(z, y, label_smoothing=float(native['label_smoothing']))
            ce.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), native['clip_grad_norm'])
            opt.step()
            if probe_opt is not None:
                probe_opt.zero_grad(set_to_none=True)
                pce = F.cross_entropy(probe_logits, y)
                pce.backward()
                torch.nn.utils.clip_grad_norm_(probe.parameters(), module['probe_clip'])
                probe_opt.step()
        factor = 0.5 * (1.0 + np.cos(np.pi * (epoch + 1) / 100.0))
        for group in opt.param_groups:
            group['lr'] = float(native['lr']) * factor
        if probe_opt is not None:
            for group in probe_opt.param_groups:
                group['lr'] = module['probe_lr'] * factor

    model.eval()
    if probe is not None:
        probe.eval()
    logits, t4, maps = predict_model_and_probe(adapter, model, name, dataset, split, split['x_test_raw'], device, probe)
    u, y_ref, pred_ref = p.prediction(ref['path'], name)
    m.verify_predictions(test_uids, split['y_test'], logits.argmax(1), u, y_ref, pred_ref)
    return adapter, model, probe, logits, t4, maps


def fit_csp_filters(x_band: np.ndarray, y: np.ndarray, n_pairs: int = 2, reg: float = 1e-4) -> np.ndarray:
    """Regularized binary CSP fitted strictly on calibration trials [N, C, T]."""
    covs = []
    for c in (0, 1):
        xc = x_band[y == c]
        csum = np.zeros((x_band.shape[1], x_band.shape[1]), dtype=np.float64)
        for trial in xc:
            cov = trial @ trial.T
            tr = np.trace(cov)
            if tr > 1e-12:
                csum += cov / tr
        covs.append(csum / max(1, len(xc)))
    c0, c1 = covs[0], covs[1]
    eye = np.eye(c0.shape[0], dtype=np.float64)
    c0 = (1.0 - reg) * c0 + reg * (np.trace(c0) / c0.shape[0]) * eye
    c1 = (1.0 - reg) * c1 + reg * (np.trace(c1) / c1.shape[0]) * eye
    evals, evecs = eigh(c0, c0 + c1)
    idx = np.argsort(evals)
    selected = np.concatenate([idx[:n_pairs], idx[-n_pairs:]])
    return evecs[:, selected].T


def csp_logvar(x_win: np.ndarray, filters: np.ndarray) -> np.ndarray:
    proj = np.einsum('fc,nct->nft', filters, x_win)
    var = np.var(proj, axis=-1)
    var = np.maximum(var, 1e-12)
    return np.log(var / np.sum(var, axis=1, keepdims=True))


def compute_neurophysiology_ground_truth(raw_cal: np.ndarray, y_cal: np.ndarray, raw_test: np.ndarray, y_test: np.ndarray):
    """Calibration-fitted sliding-window CSP+LDA and C3/C4 contralateral ERD."""
    cal_mb = bandpass(raw_cal, 8.0, 30.0)
    test_mb = bandpass(raw_test, 8.0, 30.0)

    bin_acc = []
    bin_prob_true = np.zeros((len(y_test), 4), dtype=np.float64)
    bin_conf = np.zeros((len(y_test), 4), dtype=np.float64)
    bin_pred = np.zeros((len(y_test), 4), dtype=np.int64)
    for w in range(4):
        sl = slice(w * FS, (w + 1) * FS)
        filt = fit_csp_filters(cal_mb[:, :, sl], y_cal, n_pairs=2)
        f_cal = csp_logvar(cal_mb[:, :, sl], filt)
        f_test = csp_logvar(test_mb[:, :, sl], filt)
        lda = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto').fit(f_cal, y_cal)
        probs = lda.predict_proba(f_test)
        preds = probs.argmax(1)
        bin_pred[:, w] = preds
        bin_acc.append(float(np.mean(preds == y_test) * 100.0))
        bin_prob_true[:, w] = probs[np.arange(len(y_test)), y_test]
        ent = -(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum(1)
        bin_conf[:, w] = np.clip(1.0 - ent / math.log(2.0), 0.0, 1.0)

    step_samples = 25
    win_samples = 250
    starts = list(range(0, raw_test.shape[-1] - win_samples + 1, step_samples))
    centers_s = [(s + win_samples / 2.0) / FS for s in starts]
    slide_acc = []
    slide_prob_true = np.zeros((len(y_test), len(starts)), dtype=np.float64)
    for idx_s, st in enumerate(starts):
        sl = slice(st, st + win_samples)
        filt = fit_csp_filters(cal_mb[:, :, sl], y_cal, n_pairs=2)
        f_cal = csp_logvar(cal_mb[:, :, sl], filt)
        f_test = csp_logvar(test_mb[:, :, sl], filt)
        lda = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto').fit(f_cal, y_cal)
        probs = lda.predict_proba(f_test)
        slide_acc.append(float(np.mean(probs.argmax(1) == y_test) * 100.0))
        slide_prob_true[:, idx_s] = probs[np.arange(len(y_test)), y_test]

    c3_idx = BNCI2014001_chn_names.index('C3')
    c4_idx = BNCI2014001_chn_names.index('C4')
    analytic = hilbert(test_mb[:, [c3_idx, c4_idx], :], axis=-1)
    power = np.abs(analytic) ** 2
    logp = np.log(np.maximum(power, 1e-12))
    ref_early = logp[:, :, :62].mean(axis=-1, keepdims=True)
    erd_drop = -(logp - ref_early)
    contra_idx = np.where(y_test == 0, 1, 0)
    ipsi_idx = 1 - contra_idx
    n_idx = np.arange(len(y_test))
    contra_erd_ts = erd_drop[n_idx, contra_idx, :]
    lat_erd_ts = logp[n_idx, ipsi_idx, :] - logp[n_idx, contra_idx, :]

    bin_contra_erd = np.stack([contra_erd_ts[:, w * FS:(w + 1) * FS].mean(-1) for w in range(4)], axis=1)
    bin_lat_erd = np.stack([lat_erd_ts[:, w * FS:(w + 1) * FS].mean(-1) for w in range(4)], axis=1)
    ts_centers = np.arange(40) * 0.1 + 0.05
    contra_erd_40 = contra_erd_ts.reshape(len(y_test), 40, 25).mean(-1)
    lat_erd_40 = lat_erd_ts.reshape(len(y_test), 40, 25).mean(-1)

    return dict(
        bin_acc=bin_acc,
        bin_prob_true=bin_prob_true,
        bin_conf=bin_conf,
        bin_pred=bin_pred,
        slide_centers_s=centers_s,
        slide_acc=slide_acc,
        slide_prob_true=slide_prob_true,
        ts_centers_s=ts_centers.tolist(),
        bin_contra_erd=bin_contra_erd,
        bin_lat_erd=bin_lat_erd,
        contra_erd_40=contra_erd_40,
        lat_erd_40=lat_erd_40,
        logp_c3c4=logp,
    )


def analyze_subject(subject: int, seed: int, gpu: int, frozen: dict):
    dataset = 'BNCI2014001'
    protocol = frozen['protocol']
    device = torch.device(f'cuda:{gpu}')
    torch.cuda.set_device(device)
    _, split, cal_uids, test_uids = f.data_for(dataset, subject, seed, protocol)
    raw_cal, raw_test = split['x_cal_raw'], split['x_test_raw']
    y_cal, y_test = split['y_cal'], split['y_test']
    baseline = raw_cal.mean(axis=0, keepdims=True).astype(np.float32)

    neuro = compute_neurophysiology_ground_truth(raw_cal, y_cal, raw_test, y_test)
    spectral_rows = []
    temporal_rows = []
    locality_rows = []
    teacher_artifacts = {}

    for name in ALL_MODELS:
        is_teacher = name in TEACHERS
        t0 = time.monotonic()
        adapter, model, probe, clean_logits, clean_t4, _ = train_or_load_model(
            name, dataset, subject, seed, split, cal_uids, test_uids, frozen, device, with_probe=is_teacher
        )
        base_acc = float(np.mean(clean_logits.argmax(1) == y_test) * 100.0)
        base_scores = m.scores(clean_logits, y_test)
        print(
            f'[s{subject} seed{seed}] {name}: parity OK, acc={base_acc:.2f}%, '
            f'ece={base_scores["ece"]:.4f} ({time.monotonic() - t0:.1f}s)',
            flush=True,
        )

        for band, low, high in BANDS_6:
            for intervention in ('bandstop', 'phase_scramble'):
                if intervention == 'bandstop':
                    pert = m.bandstop(raw_test, FS, (low, high))
                    fft_err = None
                else:
                    pert = m.phase_scramble(raw_test, FS, (low, high), seed + int(low * 101) + subject * 17)
                    fft_err = float(np.max(np.abs(
                        np.abs(np.fft.rfft(pert, axis=-1)) - np.abs(np.fft.rfft(raw_test.astype(np.float64), axis=-1))
                    )))
                    if fft_err > 1e-8:
                        raise ValueError(f'Phase scramble altered FFT magnitude: {fft_err}')
                z_pert, _, _ = predict_model_and_probe(adapter, model, name, dataset, split, pert, device, None)
                acc_pert = float(np.mean(z_pert.argmax(1) == y_test) * 100.0)
                spectral_rows.append(dict(
                    subject=subject, seed=seed, model=name, role='teacher' if is_teacher else 'student',
                    band=band, low_hz=low, high_hz=high, intervention=intervention,
                    base_accuracy=base_acc, accuracy=acc_pert, drop_pp=base_acc - acc_pert,
                    max_fft_mag_error=fft_err,
                ))

        if is_teacher:
            raw_4_40 = bandpass(raw_test, 4.0, 40.0)
            z_440, _, _ = predict_model_and_probe(adapter, model, name, dataset, split, raw_4_40, device, None)
            acc_440 = float(np.mean(z_440.argmax(1) == y_test) * 100.0)
            spectral_rows.append(dict(
                subject=subject, seed=seed, model=name, role='teacher',
                band='matched_4_40', low_hz=4.0, high_hz=40.0, intervention='bandpass_4_40',
                base_accuracy=base_acc, accuracy=acc_440, drop_pp=base_acc - acc_440,
                max_fft_mag_error=None,
            ))

        occ_drops = []
        loc_mat = np.zeros((4, 4), dtype=np.float64)
        for w in range(4):
            raw_occ = occlude_window(raw_test, baseline, w)
            z_occ, t4_occ, _ = predict_model_and_probe(adapter, model, name, dataset, split, raw_occ, device, probe)
            occ_acc = float(np.mean(z_occ.argmax(1) == y_test) * 100.0)
            occ_drops.append(base_acc - occ_acc)
            if is_teacher:
                diff = np.abs(t4_occ - clean_t4).mean(axis=(0, 1))
                loc_mat[w, :] = diff

        if is_teacher:
            probs_t4 = softmax(clean_t4, axis=1)
            ent_t4 = -(probs_t4 * np.log(np.clip(probs_t4, 1e-12, 1.0))).sum(axis=1)
            gates_t4 = np.clip(1.0 - ent_t4 / math.log(2.0), 0.0, 1.0)
            preds_t4 = clean_t4.argmax(axis=1)
            probe_win_acc = [(preds_t4[:, w] == y_test).mean() * 100.0 for w in range(4)]
            probe_mean_acc = float((clean_t4.mean(-1).argmax(1) == y_test).mean() * 100.0)
            probe_win_gate = gates_t4.mean(axis=0).tolist()
            probe_prob_true = probs_t4[np.arange(len(y_test)), y_test, :]

            diag_mean = float(np.diag(loc_mat).mean())
            off_mask = ~np.eye(4, dtype=bool)
            off_mean = float(loc_mat[off_mask].mean())
            locality_ratio = diag_mean / max(off_mean, 1e-12)

            peak_w = gates_t4.argmax(axis=1)
            low_w = gates_t4.argmin(axis=1)
            n_idx = np.arange(len(y_test))
            csp_acc_at_peak = float((neuro['bin_pred'][n_idx, peak_w] == y_test).mean() * 100.0)
            csp_acc_at_low = float((neuro['bin_pred'][n_idx, low_w] == y_test).mean() * 100.0)
            erd_at_peak = float(neuro['bin_lat_erd'][n_idx, peak_w].mean())
            erd_at_low = float(neuro['bin_lat_erd'][n_idx, low_w].mean())
            peak_match_csp = float((peak_w == neuro['bin_conf'].argmax(axis=1)).mean() * 100.0)
            peak_match_erd = float((peak_w == neuro['bin_lat_erd'].argmax(axis=1)).mean() * 100.0)
            r_gate_csp = float(spearmanr(gates_t4.ravel(), neuro['bin_prob_true'].ravel()).statistic)
            r_gate_erd = float(spearmanr(gates_t4.ravel(), neuro['bin_lat_erd'].ravel()).statistic)

            for w in range(4):
                temporal_rows.append(dict(
                    subject=subject, seed=seed, model=name, window=w, window_label=f'{w}-{w+1}s',
                    base_acc=base_acc, ece=base_scores['ece'], probe_full_acc=probe_mean_acc,
                    probe_win_acc=float(probe_win_acc[w]), probe_win_gate=float(probe_win_gate[w]),
                    causal_occ_drop_pp=float(occ_drops[w]),
                    csp_win_acc=float(neuro['bin_acc'][w]),
                    contra_erd=float(neuro['bin_contra_erd'][:, w].mean()),
                    lat_erd=float(neuro['bin_lat_erd'][:, w].mean()),
                ))
            locality_rows.append(dict(
                subject=subject, seed=seed, model=name,
                diag_mean=diag_mean, off_diag_mean=off_mean, locality_ratio=locality_ratio,
                matrix=loc_mat.tolist(),
                csp_acc_at_peak_gate=csp_acc_at_peak, csp_acc_at_low_gate=csp_acc_at_low,
                erd_at_peak_gate=erd_at_peak, erd_at_low_gate=erd_at_low,
                peak_match_csp_pct=peak_match_csp, peak_match_erd_pct=peak_match_erd,
                spearman_gate_vs_csp_prob=r_gate_csp, spearman_gate_vs_lat_erd=r_gate_erd,
            ))
            if subject == 0:
                teacher_artifacts[name] = dict(
                    clean_logits=clean_logits,
                    clean_t4=clean_t4,
                    probs_t4=probs_t4,
                    gates_t4=gates_t4,
                    probe_prob_true=probe_prob_true,
                    loc_mat=loc_mat,
                )
        else:
            for w in range(4):
                temporal_rows.append(dict(
                    subject=subject, seed=seed, model=name, window=w, window_label=f'{w}-{w+1}s',
                    base_acc=base_acc, ece=base_scores['ece'], probe_full_acc=None,
                    probe_win_acc=None, probe_win_gate=None,
                    causal_occ_drop_pp=float(occ_drops[w]),
                    csp_win_acc=float(neuro['bin_acc'][w]),
                    contra_erd=float(neuro['bin_contra_erd'][:, w].mean()),
                    lat_erd=float(neuro['bin_lat_erd'][:, w].mean()),
                ))

        if probe is not None:
            probe.close()
        del model, probe
        torch.cuda.empty_cache()

    single_trial_pack = None
    if subject == 0:
        examples = []
        for cls_id, cls_name in ((0, 'Left Hand'), (1, 'Right Hand')):
            cand = np.where(y_test == cls_id)[0]
            score = (
                (neuro['bin_lat_erd'][cand].max(axis=1) - neuro['bin_lat_erd'][cand].min(axis=1))
                + (neuro['bin_prob_true'][cand].max(axis=1) - neuro['bin_prob_true'][cand].min(axis=1))
            )
            chosen = int(cand[int(np.argmax(score))])
            ex = dict(
                subject=subject, trial_index=chosen, trial_uid=str(test_uids[chosen]),
                label=cls_id, label_name=cls_name,
                raw_c3=raw_test[chosen, BNCI2014001_chn_names.index('C3')].tolist(),
                raw_c4=raw_test[chosen, BNCI2014001_chn_names.index('C4')].tolist(),
                ts_centers_s=neuro['ts_centers_s'],
                lat_erd_40=neuro['lat_erd_40'][chosen].tolist(),
                contra_erd_40=neuro['contra_erd_40'][chosen].tolist(),
                slide_centers_s=neuro['slide_centers_s'],
                csp_slide_prob_true=neuro['slide_prob_true'][chosen].tolist(),
                csp_bin_prob_true=neuro['bin_prob_true'][chosen].tolist(),
                csp_bin_conf=neuro['bin_conf'][chosen].tolist(),
                erd_bin_lat=neuro['bin_lat_erd'][chosen].tolist(),
                teachers={},
            )
            for tname in TEACHERS:
                ta = teacher_artifacts[tname]
                ex['teachers'][tname] = dict(
                    full_pred=int(ta['clean_logits'][chosen].argmax()),
                    probe_win_pred=ta['clean_t4'][chosen].argmax(axis=0).tolist(),
                    probe_win_prob_true=ta['probe_prob_true'][chosen].tolist(),
                    probe_win_gate=ta['gates_t4'][chosen].tolist(),
                )
            examples.append(ex)
        single_trial_pack = examples

    return dict(
        subject=subject,
        spectral=spectral_rows,
        temporal=temporal_rows,
        locality=locality_rows,
        slide_centers_s=neuro['slide_centers_s'],
        slide_acc=neuro['slide_acc'],
        ts_centers_s=neuro['ts_centers_s'],
        mean_lat_erd_40=neuro['lat_erd_40'].mean(axis=0).tolist(),
        mean_contra_erd_40=neuro['contra_erd_40'].mean(axis=0).tolist(),
        single_trials=single_trial_pack,
    )


def make_figures(out_dir: Path, spectral_rows, temporal_rows, locality_rows, subj_results, single_trials):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=False)
    bands = [b[0] for b in BANDS_6]
    band_labels = ['delta\n1-4Hz', 'theta\n4-8Hz', 'mu\n8-13Hz', 'low-beta\n13-20Hz', 'high-beta\n20-30Hz', 'gamma\n30-40Hz']
    colors = {'cbramod': '#d62728', 'mirepnet': '#ff7f0e', 'neurogpt': '#9467bd', 'ifnet': '#1f77b4', 'eegnet': '#2ca02c'}
    markers = {'cbramod': 'o', 'mirepnet': 's', 'neurogpt': '^', 'ifnet': 'D', 'eegnet': 'v'}
    labels_map = {'cbramod': 'CBraMod (Big)', 'mirepnet': 'MIRepNet (Big)', 'neurogpt': 'NeuroGPT (Big)',
                  'ifnet': 'IFNet (Small)', 'eegnet': 'EEGNet (Small)'}
    x = np.arange(len(bands))
    for ax, interv, title in zip(axes, ('bandstop', 'phase_scramble'), ('Bandstop Accuracy Drop (pp)', 'FFT Phase-Scramble Accuracy Drop (pp)')):
        for name in ALL_MODELS:
            vals = [np.mean([r['drop_pp'] for r in spectral_rows if r['model'] == name and r['band'] == b and r['intervention'] == interv]) for b in bands]
            ls = '-' if name in TEACHERS else '--'
            ax.plot(x, vals, marker=markers[name], color=colors[name], linestyle=ls, linewidth=2.2, markersize=6, label=labels_map[name])
        ax.axvspan(-0.4, 0.5, color='#eeeeee', alpha=0.8, label='Outside IFNet/EEGNet passband' if interv == 'bandstop' else None)
        ax.set_xticks(x)
        ax.set_xticklabels(band_labels)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_ylabel('Accuracy Drop (pp)')
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color='black', linewidth=0.8, alpha=0.5)
    axes[0].legend(fontsize=8.5, loc='upper right')
    fig.suptitle('Cross-Teacher & Student 6-Band Spectral Dependency Audit (BNCI2014001)', fontsize=12, fontweight='bold')
    fig.tight_layout()
    fig.savefig(require_report_output(out_dir / 'fig1_spectral_bias_all_teachers.png'), dpi=300)
    plt.close(fig)

    fig = plt.figure(figsize=(14, 8.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0])
    ax_top = fig.add_subplot(gs[0, :2])
    ax_gate = fig.add_subplot(gs[0, 2])

    slide_x = subj_results[0]['slide_centers_s']
    slide_y = np.mean([r['slide_acc'] for r in subj_results], axis=0)
    ax_top.plot(slide_x, slide_y, color='black', linewidth=2.5, label='CSP+LDA (8-30Hz) Sliding 1s Acc')
    bin_x = np.array([0.5, 1.5, 2.5, 3.5])
    for tname in TEACHERS:
        w_acc = [np.mean([r['probe_win_acc'] for r in temporal_rows if r['model'] == tname and r['window'] == w]) for w in range(4)]
        ax_top.plot(bin_x, w_acc, marker=markers[tname], color=colors[tname], linewidth=2.0, markersize=7, label=f'{labels_map[tname]} Probe 4-Bin Acc')
    ax_top2 = ax_top.twinx()
    erd_x = subj_results[0]['ts_centers_s']
    erd_y = np.mean([r['mean_lat_erd_40'] for r in subj_results], axis=0)
    ax_top2.fill_between(erd_x, 0, erd_y, color='#17becf', alpha=0.18, label='Contralateral ERD (ipsi-contra logP)')
    ax_top2.set_ylabel('Contralateral ERD (log-power diff)', color='#17becf')
    ax_top.set_xlim(0, 4)
    ax_top.set_xlabel('Time within MI trial (s)')
    ax_top.set_ylabel('Accuracy (%)')
    ax_top.set_title('Ground-Truth CSP+LDA & ERD vs. Teacher WCC Probe 4-Window Accuracy', fontweight='bold')
    ax_top.grid(True, alpha=0.3)
    h1, l1 = ax_top.get_legend_handles_labels()
    h2, l2 = ax_top2.get_legend_handles_labels()
    ax_top.legend(h1 + h2, l1 + l2, fontsize=8, loc='lower left')

    width = 0.25
    for idx_t, tname in enumerate(TEACHERS):
        occ = [np.mean([r['causal_occ_drop_pp'] for r in temporal_rows if r['model'] == tname and r['window'] == w]) for w in range(4)]
        ax_gate.bar(np.arange(4) + (idx_t - 1) * width, occ, width=width, color=colors[tname], alpha=0.85, label=labels_map[tname])
    ax_gate.set_xticks(np.arange(4))
    ax_gate.set_xticklabels(['0-1s', '1-2s', '2-3s', '3-4s'])
    ax_gate.set_ylabel('Full-Trial Acc Drop when Occluded (pp)')
    ax_gate.set_title('Causal Raw-Window Occlusion Drop', fontweight='bold')
    ax_gate.grid(True, axis='y', alpha=0.3)
    ax_gate.legend(fontsize=8)

    for idx_t, tname in enumerate(TEACHERS):
        ax = fig.add_subplot(gs[1, idx_t])
        mats = [np.array(r['matrix']) for r in locality_rows if r['model'] == tname]
        mean_mat = np.mean(mats, axis=0)
        ratio = np.mean([r['locality_ratio'] for r in locality_rows if r['model'] == tname])
        im = ax.imshow(mean_mat, cmap='YlOrRd', aspect='auto')
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f'{mean_mat[i, j]:.2f}', ha='center', va='center', fontsize=8.5,
                        color='white' if mean_mat[i, j] > mean_mat.max() * 0.6 else 'black')
        ax.set_xticks(range(4)); ax.set_xticklabels(['Bin0\n0-1s', 'Bin1\n1-2s', 'Bin2\n2-3s', 'Bin3\n3-4s'])
        ax.set_yticks(range(4)); ax.set_yticklabels(['Occ 0-1s', 'Occ 1-2s', 'Occ 2-3s', 'Occ 3-4s'])
        ax.set_title(f'{labels_map[tname]}\nDiag/Off-Diag Ratio = {ratio:.2f}x', fontweight='bold', fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle('Temporal Window Alignment & Causal Locality Audit (BNCI2014001)', fontsize=12.5, fontweight='bold')
    fig.tight_layout()
    fig.savefig(require_report_output(out_dir / 'fig2_temporal_window_alignment_cohort.png'), dpi=300)
    plt.close(fig)

    if single_trials:
        fig, axes = plt.subplots(3, len(single_trials), figsize=(13, 8.8), sharex='col')
        if len(single_trials) == 1:
            axes = axes[:, None]
        for col, ex in enumerate(single_trials):
            raw_c3 = np.array(ex['raw_c3'], dtype=np.float64)
            raw_c4 = np.array(ex['raw_c4'], dtype=np.float64)
            f_s, t_s, S_c3 = spectrogram(raw_c3, fs=FS, nperseg=128, noverlap=112)
            _, _, S_c4 = spectrogram(raw_c4, fs=FS, nperseg=128, noverlap=112)
            fmask = (f_s >= 4) & (f_s <= 35)
            diff_spec = (
                np.log(S_c3[fmask] + 1e-12) - np.log(S_c4[fmask] + 1e-12)
                if ex['label'] == 0
                else np.log(S_c4[fmask] + 1e-12) - np.log(S_c3[fmask] + 1e-12)
            )
            im = axes[0, col].pcolormesh(t_s, f_s[fmask], diff_spec, shading='gouraud', cmap='RdBu_r', vmin=-3, vmax=3)
            axes[0, col].axhspan(8, 30, fill=False, edgecolor='black', linestyle='--', linewidth=1.0)
            axes[0, col].set_ylabel('Freq (Hz)')
            axes[0, col].set_title(f's0 Trial #{ex["trial_index"]} ({ex["label_name"]}) - Contralateral ERD (Red=ERD)', fontweight='bold')
            fig.colorbar(im, ax=axes[0, col], fraction=0.046, pad=0.02)

            ax1 = axes[1, col]
            ax1.plot(ex['slide_centers_s'], ex['csp_slide_prob_true'], color='black', linewidth=2.2, label='CSP+LDA P(true class)')
            ax1.axhline(0.5, color='gray', linestyle=':', linewidth=1.0)
            ax1.set_ylim(0, 1.05)
            ax1.set_ylabel('CSP+LDA P(true)')
            ax1b = ax1.twinx()
            ax1b.fill_between(ex['ts_centers_s'], 0, ex['lat_erd_40'], color='#17becf', alpha=0.25, label='mu+beta Lateralized ERD')
            ax1b.set_ylabel('Lat. ERD (ipsi-contra)', color='#17becf')
            ax1.grid(True, alpha=0.3)
            h1, l1 = ax1.get_legend_handles_labels()
            h2, l2 = ax1b.get_legend_handles_labels()
            ax1.legend(h1 + h2, l1 + l2, fontsize=8, loc='lower right')

            ax2 = axes[2, col]
            bx = np.array([0.5, 1.5, 2.5, 3.5])
            bw = 0.24
            for idx_t, tname in enumerate(TEACHERS):
                td = ex['teachers'][tname]
                ax2.bar(bx + (idx_t - 1) * bw, td['probe_win_prob_true'], width=bw, color=colors[tname], alpha=0.75, label=f'{labels_map[tname]} P(true)')
                ax2.plot(bx + (idx_t - 1) * bw, td['probe_win_gate'], marker='o', color=colors[tname], linestyle='none', markersize=5, markeredgecolor='black')
            ax2.axhline(0.5, color='gray', linestyle=':', linewidth=1.0)
            ax2.set_ylim(0, 1.08)
            ax2.set_xlim(0, 4)
            ax2.set_xlabel('Time (s) - Bars = Probe P(true), Dots = WCC Gate g_t')
            ax2.set_ylabel('Probe P(true) & Gate')
            ax2.grid(True, alpha=0.3)
            ax2.legend(fontsize=7.5, loc='lower right')

        fig.suptitle('Single-Trial Case Study: Physiological ERD & CSP+LDA vs. Teacher WCC Probe Windows', fontsize=12.5, fontweight='bold')
        fig.tight_layout()
        fig.savefig(require_report_output(out_dir / 'fig3_single_trial_case_study.png'), dpi=300)
        plt.close(fig)


def write_outputs(out_dir: Path, subjects, seed, spectral_rows, temporal_rows, locality_rows, subj_results, single_trials):
    out_dir.mkdir(parents=True, exist_ok=True)

    def dump_csv(path, rows):
        if not rows:
            return
        with require_report_output(path).open('w', newline='') as fp:
            w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    dump_csv(out_dir / 'spectral_all_models.csv', spectral_rows)
    dump_csv(out_dir / 'temporal_alignment.csv', temporal_rows)
    loc_flat = [{k: v for k, v in r.items() if k != 'matrix'} for r in locality_rows]
    dump_csv(out_dir / 'locality_matrix.csv', loc_flat)

    lines = [
        '# WCC Motivation Verification Audit: Cross-Teacher Spectral Bias & Temporal-Window Alignment',
        '',
        f'- Dataset: `BNCI2014001`, Subjects: `{subjects}` (n={len(subjects)}), Seed: `{seed}`',
        '- Strict controls: single CPU thread, `nice=10`, 0-mismatch CE prediction parity on all 5 models, zero test leakage (CSP+LDA, teacher probes, and baseline waveforms fitted on calibration split only).',
        '',
        '## 1. Cross-Teacher & Student 6-Band Spectral Bias (Drop in pp; higher = stronger reliance)',
        '',
        '### 1A. Bandstop Drop (pp) + Matched 4-40 Hz Control',
        '| Model | Base Acc (%) | delta (1-4Hz) | theta (4-8Hz) | mu (8-13Hz) | low-beta (13-20Hz) | high-beta (20-30Hz) | gamma (30-40Hz) | 4-40Hz Matched Drop |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for name in ALL_MODELS:
        base = np.mean([r['base_accuracy'] for r in spectral_rows if r['model'] == name and r['band'] == 'mu' and r['intervention'] == 'bandstop'])
        vals = [np.mean([r['drop_pp'] for r in spectral_rows if r['model'] == name and r['band'] == b[0] and r['intervention'] == 'bandstop']) for b in BANDS_6]
        m440_rows = [r['drop_pp'] for r in spectral_rows if r['model'] == name and r['band'] == 'matched_4_40']
        m440 = f'{np.mean(m440_rows):+.2f}' if m440_rows else 'N/A'
        lines.append(f'| {name} | {base:.2f} | ' + ' | '.join(f'{v:+.2f}' for v in vals) + f' | {m440} |')

    lines += [
        '',
        '### 1B. Exact-Magnitude FFT Phase-Scramble Drop (pp)',
        '| Model | Base Acc (%) | delta (1-4Hz) | theta (4-8Hz) | mu (8-13Hz) | low-beta (13-20Hz) | high-beta (20-30Hz) | gamma (30-40Hz) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for name in ALL_MODELS:
        base = np.mean([r['base_accuracy'] for r in spectral_rows if r['model'] == name and r['band'] == 'mu' and r['intervention'] == 'phase_scramble'])
        vals = [np.mean([r['drop_pp'] for r in spectral_rows if r['model'] == name and r['band'] == b[0] and r['intervention'] == 'phase_scramble']) for b in BANDS_6]
        lines.append(f'| {name} | {base:.2f} | ' + ' | '.join(f'{v:+.2f}' for v in vals) + ' |')

    lines += [
        '',
        '## 2. Temporal-Window Truth & Ground-Truth Neurophysiology Alignment',
        '',
        '| Signal / Model | 0-1s | 1-2s | 2-3s | 3-4s | Peak Window |',
        '|---|---:|---:|---:|---:|---|',
    ]
    csp_bins = [np.mean([r['csp_win_acc'] for r in temporal_rows if r['model'] == 'cbramod' and r['window'] == w]) for w in range(4)]
    erd_bins = [np.mean([r['lat_erd'] for r in temporal_rows if r['model'] == 'cbramod' and r['window'] == w]) for w in range(4)]
    lines.append('| Ground-Truth CSP+LDA Acc (%) | ' + ' | '.join(f'{v:.2f}' for v in csp_bins) + f' | {int(np.argmax(csp_bins))}-{int(np.argmax(csp_bins))+1}s |')
    lines.append('| Ground-Truth C3/C4 Lat-ERD | ' + ' | '.join(f'{v:+.4f}' for v in erd_bins) + f' | {int(np.argmax(erd_bins))}-{int(np.argmax(erd_bins))+1}s |')
    for tname in TEACHERS:
        pacc = [np.mean([r['probe_win_acc'] for r in temporal_rows if r['model'] == tname and r['window'] == w]) for w in range(4)]
        pgate = [np.mean([r['probe_win_gate'] for r in temporal_rows if r['model'] == tname and r['window'] == w]) for w in range(4)]
        pocc = [np.mean([r['causal_occ_drop_pp'] for r in temporal_rows if r['model'] == tname and r['window'] == w]) for w in range(4)]
        lines.append(f'| {tname} Probe Win Acc (%) | ' + ' | '.join(f'{v:.2f}' for v in pacc) + f' | {int(np.argmax(pacc))}-{int(np.argmax(pacc))+1}s |')
        lines.append(f'| {tname} WCC Gate g_t | ' + ' | '.join(f'{v:.4f}' for v in pgate) + f' | {int(np.argmax(pgate))}-{int(np.argmax(pgate))+1}s |')
        lines.append(f'| {tname} Causal Occlusion Drop (pp) | ' + ' | '.join(f'{v:+.2f}' for v in pocc) + f' | {int(np.argmax(pocc))}-{int(np.argmax(pocc))+1}s |')
    for sname in STUDENTS:
        socc = [np.mean([r['causal_occ_drop_pp'] for r in temporal_rows if r['model'] == sname and r['window'] == w]) for w in range(4)]
        lines.append(f'| {sname} Causal Occlusion Drop (pp) | ' + ' | '.join(f'{v:+.2f}' for v in socc) + f' | {int(np.argmax(socc))}-{int(np.argmax(socc))+1}s |')

    lines += [
        '',
        '## 3. Causal Temporal Locality (4x4 Perturbation Matrix) & Trial-Level Gate Truth Test',
        '',
        '| Teacher | Diag/Off-Diag Locality Ratio | CSP Acc @ Peak Gate (%) | CSP Acc @ Low Gate (%) | Delta CSP Acc (pp) | Lat-ERD @ Peak Gate | Lat-ERD @ Low Gate | Peak-Window Match CSP (%) | Peak-Window Match ERD (%) | Spearman(Gate, CSP P_true) | Spearman(Gate, Lat-ERD) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for tname in TEACHERS:
        rs = [r for r in locality_rows if r['model'] == tname]
        ratio = np.mean([r['locality_ratio'] for r in rs])
        cp = np.mean([r['csp_acc_at_peak_gate'] for r in rs])
        cl = np.mean([r['csp_acc_at_low_gate'] for r in rs])
        ep = np.mean([r['erd_at_peak_gate'] for r in rs])
        el = np.mean([r['erd_at_low_gate'] for r in rs])
        mc = np.mean([r['peak_match_csp_pct'] for r in rs])
        me = np.mean([r['peak_match_erd_pct'] for r in rs])
        rc = np.mean([r['spearman_gate_vs_csp_prob'] for r in rs])
        re = np.mean([r['spearman_gate_vs_lat_erd'] for r in rs])
        lines.append(f'| {tname} | {ratio:.2f}x | {cp:.2f} | {cl:.2f} | {cp-cl:+.2f} | {ep:+.4f} | {el:+.4f} | {mc:.1f} | {me:.1f} | {rc:+.3f} | {re:+.3f} |')

    if single_trials:
        lines += ['', '## 4. Concrete Single-Trial Examples (Subject 0, Seed 666)', '']
        for ex in single_trials:
            lines.append(f'### Trial #{ex["trial_index"]} (`{ex["trial_uid"]}`, True = {ex["label_name"]})')
            lines.append('- Ground-truth 4-bin CSP+LDA `P(true)`: ' + ', '.join(f'{w}-{w+1}s={v:.3f}' for w, v in enumerate(ex['csp_bin_prob_true'])))
            lines.append('- Ground-truth 4-bin C3/C4 Lat-ERD: ' + ', '.join(f'{w}-{w+1}s={v:+.3f}' for w, v in enumerate(ex['erd_bin_lat'])))
            for tname in TEACHERS:
                td = ex['teachers'][tname]
                lines.append(
                    f'- `{tname}` (full_pred={td["full_pred"]}): '
                    + 'P(true)=[' + ', '.join(f'{v:.3f}' for v in td['probe_win_prob_true']) + '], '
                    + 'Gate=[' + ', '.join(f'{v:.3f}' for v in td['probe_win_gate']) + ']'
                )
            lines.append('')

    require_report_output(out_dir / 'report.md').write_text('\n'.join(lines) + '\n')
    require_report_output(out_dir / 'summary.json').write_text(json.dumps(dict(
        subjects=subjects, seed=seed, spectral=spectral_rows, temporal=temporal_rows,
        locality=locality_rows, single_trials=single_trials,
    ), indent=2))
    make_figures(out_dir, spectral_rows, temporal_rows, locality_rows, subj_results, single_trials)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', type=int, default=4)
    ap.add_argument('--seed', type=int, default=666)
    ap.add_argument('--subjects', type=int, nargs='+', default=list(range(9)))
    ap.add_argument('--out-name', type=str, default='wcc_motivation_audit_v1')
    args = ap.parse_args()

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    frozen = p.read(p.ROOT / 'frozen.json')
    out_dir = REPORTS_ROOT / args.out_name
    spectral_rows, temporal_rows, locality_rows, subj_results = [], [], [], []
    single_trials = None
    t_all = time.monotonic()
    for s in args.subjects:
        res = analyze_subject(s, args.seed, args.gpu, frozen)
        spectral_rows.extend(res['spectral'])
        temporal_rows.extend(res['temporal'])
        locality_rows.extend(res['locality'])
        subj_results.append(res)
        if res['single_trials'] is not None:
            single_trials = res['single_trials']
    write_outputs(out_dir, args.subjects, args.seed, spectral_rows, temporal_rows, locality_rows, subj_results, single_trials)
    print(f'DONE all {len(args.subjects)} subjects in {time.monotonic() - t_all:.1f}s -> {out_dir}', flush=True)


if __name__ == '__main__':
    main()
