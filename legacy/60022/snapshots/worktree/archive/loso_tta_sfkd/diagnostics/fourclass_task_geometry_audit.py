"""4-class BNCI2014001-4 frozen-FM task-vector spatial geometry & Procrustes audit.

Extracts frozen representations (MIRepNet no_ea/ea, CBraMod spatial/global,
NeuroGPT global/flatten) on broadband BNCI2014001-4 (9 subjects x 4 classes),
subtracts each subject mean mu_u to obtain 4 centered task vectors
t_{u,c} = mu_{u,c} - mu_u, and evaluates:
  1. 6 pairwise internal angles (L-R, L-F, L-T, R-F, R-T, F-T) per subject &
     cross-subject skeleton similarity (angle MAE, angle/cosine correlation,
     and within-subject split-half noise ceiling).
  2. Direct unrotated LOO alignment angle across subjects.
  3. Exact Orthogonal Procrustes rotation alignment + 23 wrong-label
     permutation control (anti-high-dim artifact check) + leak-free split-half
     transfer accuracy check.
  4. 4-class linear-probe reference accuracy (within, LOSO raw, LOSO centered).
"""
from __future__ import annotations

import os
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import csv
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from data.loso_source import load_dataset_subjects
from diagnostics import frozen_fm_identity_audit as stage0
from experiments.storage import DATA_CACHE_ROOT, require_report_output

EXPERIMENT = "fourclass_task_geometry_audit_v1"
DATASET = "BNCI2014001-4"
SEED = 666
CLASS_NAMES = ("left_hand", "right_hand", "feet", "tongue")
PAIR_INDICES = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
PAIR_LABELS = [f"{CLASS_NAMES[i]}_vs_{CLASS_NAMES[j]}" for i, j in PAIR_INDICES]
VARIANTS = (
    "mirepnet_no_ea",
    "mirepnet_ea",
    "cbramod_spatial_preserve",
    "cbramod_global_mean",
    "neurogpt_global_mean",
    "neurogpt_flatten",
)
CACHE_ROOT = DATA_CACHE_ROOT / EXPERIMENT
REPORT_ROOT = ROOT / "results" / EXPERIMENT


def load_fourclass_source():
    cfg = config.load_dataset_config(DATASET)
    loso = config.load_loso_dataset_config(DATASET)
    expected = Path("/data1/llx/BNCI2014001/wide_fre_band")
    if Path(loso["source_directory"]).resolve() != expected.resolve():
        raise ValueError(f"unexpected source_directory: {loso['source_directory']}")
    source = load_dataset_subjects(DATASET, list(range(int(cfg["num_subjects"]))))
    x, y, s = source.x, source.y, source.subjects
    if x.shape != (len(y), int(cfg["channels"]), 1000):
        raise ValueError(f"noncanonical shape: {x.shape}")
    if len(np.unique(s)) != 9 or len(np.unique(y)) != 4:
        raise ValueError(f"expected 9 subjects and 4 classes, got {len(np.unique(s))}, {len(np.unique(y))}")
    if len(set(source.trial_uid.tolist())) != len(y) or not np.isfinite(x).all():
        raise ValueError("duplicate trial UIDs or nonfinite EEG")
    provenance = dict(
        dataset=DATASET,
        path=str(source.source_path),
        selected_session="0train",
        window="first1000_native",
        sample_rate=250,
        samples=1000,
        source_manifest_sha256=source.source_manifest_sha256,
        class_mapping=source.identity.get("class_mapping", cfg.get("loso", {}).get("class_mapping")),
        trial_uid_sha256=stage0.array_hash(np.asarray(source.trial_uid, dtype=str)),
        source_array_sha256=stage0.array_hash(x),
        n_trials=int(len(y)),
        n_subjects=int(len(np.unique(s))),
        n_classes=4,
        class_counts_by_subject={str(u): np.bincount(y[s == u], minlength=4).tolist()
                                 for u in np.unique(s)},
    )
    return source, provenance


def centered_class_vectors(features, labels, subjects, num_classes=4):
    """Return per-subject centered class means T [S, C, D] and unit vectors U [S, C, D]."""
    subjs = np.unique(subjects)
    T = np.zeros((len(subjs), num_classes, features.shape[1]), dtype=np.float64)
    for idx_u, u in enumerate(subjs):
        mask_u = subjects == u
        mu_u = features[mask_u].mean(axis=0)
        for c in range(num_classes):
            mask_uc = mask_u & (labels == c)
            if not np.any(mask_uc):
                raise ValueError(f"missing class {c} for subject {u}")
            T[idx_u, c] = features[mask_uc].mean(axis=0) - mu_u
    norms = np.linalg.norm(T, axis=2, keepdims=True)
    U = T / np.maximum(norms, 1e-12)
    return subjs, T, U, norms[..., 0]


def pairwise_angles_deg(U_one):
    """Given U_one [4, D] unit rows, return 6 pairwise angles in degrees & cosines."""
    G = np.clip(U_one @ U_one.T, -1.0, 1.0)
    cosines = np.array([G[i, j] for i, j in PAIR_INDICES], dtype=np.float64)
    angles = np.degrees(np.arccos(cosines))
    return angles, cosines


def orthogonal_procrustes_align(A, B):
    """Find compact orthogonal R minimizing ||A R - B||_F."""
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    stacked = np.vstack([A, B]).T  # [D, 2C]
    Q, _ = np.linalg.qr(stacked, mode="reduced")  # [D, r], r <= 2C
    Aq = A @ Q
    Bq = B @ Q
    U_svd, _, Vt_svd = np.linalg.svd(Aq.T @ Bq, full_matrices=True)
    Rq = U_svd @ Vt_svd
    aligned_q = Aq @ Rq
    an = np.linalg.norm(aligned_q, axis=1)
    bn = np.linalg.norm(Bq, axis=1)
    cos = np.clip(np.sum(aligned_q * Bq, axis=1) / np.maximum(an * bn, 1e-12), -1.0, 1.0)
    angles = np.degrees(np.arccos(cos))
    return dict(
        mean_angle_deg=float(np.mean(angles)),
        per_class_angles_deg=[float(v) for v in angles],
        mean_cos=float(np.mean(cos)),
        Q=Q,
        Rq=Rq,
    )


def apply_compact_rotation(X, Q, Rq):
    """Apply exact orthogonal transform R = I - Q Q^T + Q Rq Q^T to X [N, D]."""
    proj = X @ Q
    return X + (proj @ (Rq - np.eye(Rq.shape[0]))) @ Q.T


def safe_corr(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def evaluate_geometry(features, labels, subjects, seed=SEED):
    X = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=int)
    s = np.asarray(subjects, dtype=int)
    subjs, T, U, norms = centered_class_vectors(X, y, s, num_classes=4)
    S = len(subjs)
    rng = np.random.default_rng(seed)

    subj_angles = np.zeros((S, 6), dtype=np.float64)
    subj_cosines = np.zeros((S, 6), dtype=np.float64)
    for i in range(S):
        subj_angles[i], subj_cosines[i] = pairwise_angles_deg(U[i])

    angle_maes, angle_corrs, cos_corrs = [], [], []
    for i in range(S):
        for j in range(i + 1, S):
            angle_maes.append(float(np.mean(np.abs(subj_angles[i] - subj_angles[j]))))
            angle_corrs.append(safe_corr(subj_angles[i], subj_angles[j]))
            cos_corrs.append(safe_corr(subj_cosines[i], subj_cosines[j]))

    sh_angle_maes, sh_angle_corrs, sh_cos_corrs, sh_vec_angles = [], [], [], []
    for i, u in enumerate(subjs):
        idx_u = np.flatnonzero(s == u)
        for _ in range(20):
            idx_a, idx_b = [], []
            for c in range(4):
                ic = idx_u[y[idx_u] == c]
                perm = rng.permutation(ic)
                half = len(perm) // 2
                idx_a.append(perm[:half])
                idx_b.append(perm[half:])
            idx_a = np.concatenate(idx_a)
            idx_b = np.concatenate(idx_b)
            mu_a = X[idx_a].mean(axis=0)
            mu_b = X[idx_b].mean(axis=0)
            Ta = np.stack([X[idx_a[y[idx_a] == c]].mean(0) - mu_a for c in range(4)])
            Tb = np.stack([X[idx_b[y[idx_b] == c]].mean(0) - mu_b for c in range(4)])
            Ua = Ta / np.maximum(np.linalg.norm(Ta, axis=1, keepdims=True), 1e-12)
            Ub = Tb / np.maximum(np.linalg.norm(Tb, axis=1, keepdims=True), 1e-12)
            ang_a, cos_a = pairwise_angles_deg(Ua)
            ang_b, cos_b = pairwise_angles_deg(Ub)
            sh_angle_maes.append(float(np.mean(np.abs(ang_a - ang_b))))
            sh_angle_corrs.append(safe_corr(ang_a, ang_b))
            sh_cos_corrs.append(safe_corr(cos_a, cos_b))
            vec_cos = np.clip(np.sum(Ua * Ub, axis=1), -1.0, 1.0)
            sh_vec_angles.append(float(np.mean(np.degrees(np.arccos(vec_cos)))))

    all_perms = list(itertools.permutations(range(4)))
    identity_perm = (0, 1, 2, 3)
    per_subject_rows = []
    direct_angles = []
    # Pairwise Procrustes between distinct subjects (i, j) avoids distorting the
    # template by averaging differently rotated subjects!
    pw_proc_correct, pw_proc_wrong_means, pw_proc_wrong_bests, pw_proc_ranks = [], [], [], []
    pw_unnorm_correct, pw_unnorm_wrong_means, pw_unnorm_ranks = [], [], []
    T_normed = T / np.maximum(np.linalg.norm(T.reshape(S, -1), axis=1)[:, None, None], 1e-12)

    subj_pw_corr = [[] for _ in range(S)]
    subj_pw_wmean = [[] for _ in range(S)]
    subj_pw_wbest = [[] for _ in range(S)]
    subj_pw_rank = [[] for _ in range(S)]
    subj_pw_trank = [[] for _ in range(S)]

    for i in range(S):
        for j in range(i + 1, S):
            perm_scores = {}
            t_scores = {}
            for perm in all_perms:
                A_u = U[i][list(perm)]
                res = orthogonal_procrustes_align(A_u, U[j])
                perm_scores[perm] = res["mean_angle_deg"]

                A_t = T_normed[i][list(perm)]
                res_t = orthogonal_procrustes_align(A_t, T_normed[j])
                A_rot = apply_compact_rotation(A_t, res_t["Q"], res_t["Rq"])
                t_scores[perm] = float(np.linalg.norm(A_rot - T_normed[j]))

            c_ang = perm_scores[identity_perm]
            w_vals = [v for k, v in perm_scores.items() if k != identity_perm]
            rank = 1 + sum(1 for v in w_vals if v < c_ang) + 0.5 * sum(1 for v in w_vals if abs(v - c_ang) < 1e-9)
            pw_proc_correct.append(c_ang)
            pw_proc_wrong_means.append(float(np.mean(w_vals)))
            pw_proc_wrong_bests.append(float(np.min(w_vals)))
            pw_proc_ranks.append(float(rank))

            tc = t_scores[identity_perm]
            tw = [v for k, v in t_scores.items() if k != identity_perm]
            trank = 1 + sum(1 for v in tw if v < tc) + 0.5 * sum(1 for v in tw if abs(v - tc) < 1e-9)
            pw_unnorm_correct.append(tc)
            pw_unnorm_wrong_means.append(float(np.mean(tw)))
            pw_unnorm_ranks.append(float(trank))

            for idx_s in (i, j):
                subj_pw_corr[idx_s].append(c_ang)
                subj_pw_wmean[idx_s].append(float(np.mean(w_vals)))
                subj_pw_wbest[idx_s].append(float(np.min(w_vals)))
                subj_pw_rank[idx_s].append(float(rank))
                subj_pw_trank[idx_s].append(float(trank))

    for i, u in enumerate(subjs):
        other_U = np.delete(U, i, axis=0).mean(axis=0)
        other_U = other_U / np.maximum(np.linalg.norm(other_U, axis=1, keepdims=True), 1e-12)
        dir_cos = np.clip(np.sum(U[i] * other_U, axis=1), -1.0, 1.0)
        dir_ang = float(np.mean(np.degrees(np.arccos(dir_cos))))
        direct_angles.append(dir_ang)

        row = dict(
            subject=int(u),
            direct_loo_angle_deg=dir_ang,
            procrustes_correct_angle_deg=float(np.mean(subj_pw_corr[i])),
            procrustes_wrong_perm_mean_deg=float(np.mean(subj_pw_wmean[i])),
            procrustes_wrong_perm_best_deg=float(np.mean(subj_pw_wbest[i])),
            procrustes_correct_rank=float(np.mean(subj_pw_rank[i])),
            procrustes_shape_length_rank=float(np.mean(subj_pw_trank[i])),
            mean_task_norm=float(norms[i].mean()),
            norm_max_min_within_subj=float(norms[i].max() / max(norms[i].min(), 1e-12)),
        )
        for lbl, ang in zip(PAIR_LABELS, subj_angles[i]):
            row[f"angle_{lbl}"] = float(ang)
        per_subject_rows.append(row)

    angle_summary = {}
    for k, lbl in enumerate(PAIR_LABELS):
        angle_summary[lbl] = dict(
            mean_deg=float(subj_angles[:, k].mean()),
            sd_deg=float(subj_angles[:, k].std()),
            min_deg=float(subj_angles[:, k].min()),
            max_deg=float(subj_angles[:, k].max()),
        )

    return dict(
        pair_angles=angle_summary,
        shape_angle_mae_deg=float(np.mean(angle_maes)),
        shape_angle_corr=float(np.mean(angle_corrs)),
        shape_cos_corr=float(np.mean(cos_corrs)),
        within_split_half_angle_mae_deg=float(np.mean(sh_angle_maes)),
        within_split_half_angle_corr=float(np.mean(sh_angle_corrs)),
        within_split_half_cos_corr=float(np.mean(sh_cos_corrs)),
        within_split_half_vec_angle_deg=float(np.mean(sh_vec_angles)),
        direct_loo_angle_deg=float(np.mean(direct_angles)),
        procrustes_correct_angle_deg=float(np.mean(pw_proc_correct)),
        procrustes_wrong_perm_mean_deg=float(np.mean(pw_proc_wrong_means)),
        procrustes_wrong_perm_best_deg=float(np.mean(pw_proc_wrong_bests)),
        procrustes_correct_rank_mean=float(np.mean(pw_proc_ranks)),
        procrustes_better_than_wrong_mean_subjects=int(sum(np.mean(subj_pw_corr[i]) < np.mean(subj_pw_wmean[i]) for i in range(S))),
        procrustes_shape_length_rank_mean=float(np.mean(pw_unnorm_ranks)),
        procrustes_shape_length_better_subjects=int(sum(np.mean(subj_pw_trank[i]) < 12.5 for i in range(S))),
        per_subject=per_subject_rows,
    )


def dual_or_primal_ridge_predict(Xtr, ytr, Xte, alpha=1.0, num_classes=4):
    """Exact closed-form RidgeClassifier (identical to sklearn RidgeClassifier(alpha=1.0))."""
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(Xtr)
    Xte_s = scaler.transform(Xte)
    # Center both X and one-hot Y to include exact intercept
    x_mean = Xtr_s.mean(axis=0, keepdims=True)
    Xtr_c = Xtr_s - x_mean
    Xte_c = Xte_s - x_mean
    Y = np.eye(num_classes, dtype=np.float64)[ytr] * 2.0 - 1.0
    y_mean = Y.mean(axis=0, keepdims=True)
    Yc = Y - y_mean
    n, d = Xtr_c.shape
    if d <= n:
        A = Xtr_c.T @ Xtr_c + alpha * np.eye(d)
        W = np.linalg.solve(A, Xtr_c.T @ Yc)
        scores = Xte_c @ W + y_mean
    else:
        K = Xtr_c @ Xtr_c.T + alpha * np.eye(n)
        dual_w = np.linalg.solve(K, Yc)
        scores = (Xte_c @ Xtr_c.T) @ dual_w + y_mean
    return np.argmax(scores, axis=1)


def evaluate_fourclass_probes(features, labels, subjects, seed=SEED):
    X = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=int)
    s = np.asarray(subjects, dtype=int)
    subjs = np.unique(s)
    rng = np.random.default_rng(seed)

    within_accs = []
    for u in subjs:
        idx = np.flatnonzero(s == u)
        Xu, yu = X[idx], y[idx]
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        preds = np.empty_like(yu)
        for tr, te in skf.split(Xu, yu):
            preds[te] = dual_or_primal_ridge_predict(Xu[tr], yu[tr], Xu[te])
        within_accs.append(float(np.mean(preds == yu) * 100.0))

    loso_raw_accs, loso_center_accs, loso_proc_split_accs, loso_center_split_accs = [], [], [], []
    Xc = stage0.subject_center(X, s)
    for u in subjs:
        tr = s != u
        te = s == u
        loso_raw_accs.append(float(np.mean(dual_or_primal_ridge_predict(X[tr], y[tr], X[te]) == y[te]) * 100.0))
        loso_center_accs.append(float(np.mean(dual_or_primal_ridge_predict(Xc[tr], y[tr], Xc[te]) == y[te]) * 100.0))

        scaler = StandardScaler()
        Xtr_s = scaler.fit_transform(Xc[tr])
        Xte_s = scaler.transform(Xc[te])
        src_T = np.stack([Xtr_s[y[tr] == c].mean(0) for c in range(4)])
        src_U = src_T / np.maximum(np.linalg.norm(src_T, axis=1, keepdims=True), 1e-12)
        yu = y[te]
        cal_idx, eval_idx = [], []
        for c in range(4):
            ic = np.flatnonzero(yu == c)
            perm = rng.permutation(ic)
            h = len(perm) // 2
            cal_idx.append(perm[:h])
            eval_idx.append(perm[h:])
        cal_idx = np.concatenate(cal_idx)
        eval_idx = np.concatenate(eval_idx)
        cal_T = np.stack([Xte_s[cal_idx[yu[cal_idx] == c]].mean(0) for c in range(4)])
        cal_U = cal_T / np.maximum(np.linalg.norm(cal_T, axis=1, keepdims=True), 1e-12)
        rot = orthogonal_procrustes_align(cal_U, src_U)
        Xeval_rot = apply_compact_rotation(Xte_s[eval_idx], rot["Q"], rot["Rq"])
        loso_center_split_accs.append(float(np.mean(dual_or_primal_ridge_predict(Xtr_s, y[tr], Xte_s[eval_idx]) == yu[eval_idx]) * 100.0))
        loso_proc_split_accs.append(float(np.mean(dual_or_primal_ridge_predict(Xtr_s, y[tr], Xeval_rot) == yu[eval_idx]) * 100.0))

    return dict(
        within_acc_4class=float(np.mean(within_accs)),
        loso_raw_acc_4class=float(np.mean(loso_raw_accs)),
        loso_subj_center_acc_4class=float(np.mean(loso_center_accs)),
        loso_evalhalf_center_acc_4class=float(np.mean(loso_center_split_accs)),
        loso_evalhalf_procrustes_acc_4class=float(np.mean(loso_proc_split_accs)),
    )


def extract_all_variants(source, provenance, device, batch_size=64):
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    families = [
        ("mirepnet", ("mirepnet_no_ea", "mirepnet_ea")),
        ("cbramod", ("cbramod_spatial_preserve", "cbramod_global_mean")),
        ("neurogpt", ("neurogpt_global_mean", "neurogpt_flatten")),
    ]
    features_by_variant = {}
    for name, variants in families:
        cached = all((CACHE_ROOT / v / "features.npz").exists() and (CACHE_ROOT / v / "manifest.json").exists()
                     for v in variants)
        if cached:
            ok = True
            for v in variants:
                man = json.loads((CACHE_ROOT / v / "manifest.json").read_text())
                if man.get("source_array_sha256") != provenance["source_array_sha256"]:
                    ok = False
                    break
            if ok:
                for v in variants:
                    arr = np.load(CACHE_ROOT / v / "features.npz", allow_pickle=False)
                    features_by_variant[v] = arr["features"]
                print(f"reused cached {name}", flush=True)
                continue

        adapter, model, model_prov = stage0.build_frozen(name, "BNCI2014001", 22, device)
        before = stage0.model_state_hash(model)
        t0 = time.monotonic()
        if name == "cbramod":
            inputs = adapter.preprocess(source.x)
            outputs = {v: [] for v in variants}
            with torch.no_grad():
                for pos in range(0, len(inputs), batch_size):
                    tokens = model.backbone(inputs[pos:pos + batch_size].to(device)).cpu().numpy()
                    for v, h in stage0.pool_cbramod(tokens).items():
                        outputs[v].append(h)
            arrays = {v: np.concatenate(parts).astype(np.float32) for v, parts in outputs.items()}
        elif name == "mirepnet":
            from data.preproc import bandpass
            width = model_prov["official_embedding_width"]
            arrays = {v: np.empty((len(source.y), width), dtype=np.float32) for v in variants}
            src_ch = adapter._src_channels.get(DATASET, adapter._src_channels["BNCI2014001"])
            for u in np.unique(source.subjects):
                rows = np.flatnonzero(source.subjects == u)
                filtered = bandpass(source.x[rows].astype(np.float64), 250, 8, 30).astype(np.float32)
                for v in variants:
                    block = adapter._EA(filtered).astype(np.float32) if v == "mirepnet_ea" else filtered
                    padded = adapter._pad(block, adapter._template, src_ch).astype(np.float32)
                    with torch.no_grad():
                        for pos in range(0, len(rows), batch_size):
                            data = torch.from_numpy(padded[pos:pos + batch_size]).to(device)
                            arrays[v][rows[pos:pos + batch_size]] = model(data)[0].cpu().numpy()
        else:
            inputs = adapter.preprocess(source.x)
            outputs = {v: [] for v in variants}
            with torch.no_grad():
                for pos in range(0, len(inputs), batch_size):
                    data = inputs[pos:pos + batch_size].to(device)
                    if model.fixed_channel_matrix is not None:
                        data = torch.einsum("oc,bct->bot", model.fixed_channel_matrix, data)
                    else:
                        data = model.channel_projection(data)
                    chunks = data.reshape(len(data), 22, 2, 500).permute(0, 2, 1, 3).reshape(-1, 22, 500)
                    tokens = model.encoder(chunks).reshape(len(data), 2, 27, 40).cpu().numpy()
                    for v, h in stage0.pool_neurogpt(tokens).items():
                        outputs[v].append(h)
            arrays = {v: np.concatenate(parts).astype(np.float32) for v, parts in outputs.items()}

        after = stage0.model_state_hash(model)
        if before != after or model.training:
            raise RuntimeError(f"frozen state changed for {name}")
        elapsed = time.monotonic() - t0
        for v in variants:
            vdir = CACHE_ROOT / v
            vdir.mkdir(parents=True, exist_ok=True)
            stage0.atomic_npz(
                vdir / "features.npz",
                features=arrays[v],
                y=source.y.astype(np.int64),
                subjects=source.subjects.astype(np.int64),
                trial_uid=np.asarray(source.trial_uid, dtype=str),
            )
            stage0.atomic_json(
                vdir / "manifest.json",
                dict(
                    experiment=EXPERIMENT,
                    dataset=DATASET,
                    variant=v,
                    source_array_sha256=provenance["source_array_sha256"],
                    feature_shape=list(arrays[v].shape),
                    extraction_seconds=elapsed,
                    model=model_prov,
                    source=provenance,
                ),
            )
            features_by_variant[v] = arrays[v]
            print(f"extracted {v} {arrays[v].shape} ({elapsed:.1f}s)", flush=True)
        del model, arrays
        torch.cuda.empty_cache()
    return features_by_variant


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()

    stage0.cpu_budget()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    source, provenance = load_fourclass_source()
    feats_map = extract_all_variants(source, provenance, device, batch_size=args.batch_size)

    summary_rows = []
    skeleton_rows = []
    per_subject_all = []
    full_json = dict(experiment=EXPERIMENT, dataset=DATASET, provenance=provenance, results={})

    for v in VARIANTS:
        tv0 = time.monotonic()
        X = feats_map[v].astype(np.float64)
        mu = X.mean(axis=0, keepdims=True)
        sd = X.std(axis=0, keepdims=True)
        sd[sd < 1e-12] = 1.0
        Xs = (X - mu) / sd
        probes = evaluate_fourclass_probes(X, source.y, source.subjects)
        geom_raw = evaluate_geometry(X, source.y, source.subjects)
        geom_std = evaluate_geometry(Xs, source.y, source.subjects)
        print(f"evaluated {v} in {time.monotonic() - tv0:.1f}s", flush=True)
        full_json["results"][v] = dict(probes=probes, raw=geom_raw, standardized=geom_std)

        for space_name, g in (("raw", geom_raw), ("standardized", geom_std)):
            summary_rows.append(dict(
                variant=v,
                space=space_name,
                feat_dim=int(X.shape[1]),
                shape_angle_mae_deg=round(g["shape_angle_mae_deg"], 2),
                shape_angle_corr=round(g["shape_angle_corr"], 3),
                shape_cos_corr=round(g["shape_cos_corr"], 3),
                within_sh_angle_mae_deg=round(g["within_split_half_angle_mae_deg"], 2),
                within_sh_angle_corr=round(g["within_split_half_angle_corr"], 3),
                within_sh_vec_angle_deg=round(g["within_split_half_vec_angle_deg"], 2),
                direct_loo_angle_deg=round(g["direct_loo_angle_deg"], 2),
                procrustes_correct_angle_deg=round(g["procrustes_correct_angle_deg"], 2),
                procrustes_wrong_perm_mean_deg=round(g["procrustes_wrong_perm_mean_deg"], 2),
                procrustes_wrong_perm_best_deg=round(g["procrustes_wrong_perm_best_deg"], 2),
                procrustes_correct_rank_mean=round(g["procrustes_correct_rank_mean"], 2),
                procrustes_better_subjects=g["procrustes_better_than_wrong_mean_subjects"],
                procrustes_shape_length_rank_mean=round(g["procrustes_shape_length_rank_mean"], 2),
                within_acc_4class=round(probes["within_acc_4class"], 2),
                loso_raw_acc_4class=round(probes["loso_raw_acc_4class"], 2),
                loso_subj_center_acc_4class=round(probes["loso_subj_center_acc_4class"], 2),
                loso_evalhalf_center_acc=round(probes["loso_evalhalf_center_acc_4class"], 2),
                loso_evalhalf_procrustes_acc=round(probes["loso_evalhalf_procrustes_acc_4class"], 2),
            ))
            srow = dict(variant=v, space=space_name)
            for lbl in PAIR_LABELS:
                srow[f"{lbl}_mean"] = round(g["pair_angles"][lbl]["mean_deg"], 1)
                srow[f"{lbl}_sd"] = round(g["pair_angles"][lbl]["sd_deg"], 1)
            skeleton_rows.append(srow)
            for pr in g["per_subject"]:
                per_subject_all.append(dict(variant=v, space=space_name, **pr))

    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    write_csv(require_report_output(REPORT_ROOT / "summary.csv"), summary_rows)
    write_csv(require_report_output(REPORT_ROOT / "angle_skeletons.csv"), skeleton_rows)
    write_csv(require_report_output(REPORT_ROOT / "per_subject.csv"), per_subject_all)
    stage0.atomic_json(require_report_output(REPORT_ROOT / "summary.json"), full_json)

    print("\n=== SUMMARY (RAW SPACE) ===")
    for r in summary_rows:
        if r["space"] == "raw":
            print(r)
    print("\n=== 6 PAIRWISE ANGLES (RAW SPACE) ===")
    for r in skeleton_rows:
        if r["space"] == "raw":
            print(r)


if __name__ == "__main__":
    main()
