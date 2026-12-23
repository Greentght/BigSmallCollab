"""Matched 3-FM DEFT disentanglement ablation & pure-logit SFKD runner.

Tests CBraMod, MIRepNet (no_ea & inductive_ea), and NeuroGPT under strict
frozen-backbone matched controls:
  - frozen_linear (L_cls only)
  - frozen_residual_no_deft (same content residual MLP capacity, L_cls only)
  - frozen_deft (DeftAdapter with style branch + L_tvar + L_scon + L_rec)

Then runs pure-logit Source-Free edge student distillation (IFNet, EEGNet,
ADFCNN) strictly on the held-out subject's first 50% unlabeled adapt split,
evaluating strictly on the unseen second 50% eval split, comparing:
  - no_deft_fwd_kl vs deft_fwd_kl (clean DEFT causal effect on student)
  - deft_fwd_kl vs deft_rev_kl (Forward KL vs Reverse KL)
  - deft_fwd_kl vs source_exposed_loso_raw (privacy-crossing benchmark)
"""
from __future__ import annotations

import os
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from scipy import stats as sp_stats
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from collab.seed import set_seed
from collab.sfkd_deft import (
    DeftAdapter,
    UnlabeledAdapt,
    apply_inductive_ea,
    center_logits,
    chronological_split,
    deft_losses,
    fit_inductive_ea,
)
from collab.sfkd_deft_ablation import (
    DEFT_WEIGHTS,
    FrozenLinearHead,
    FrozenResidualHead,
    train_student_sfkd,
)
from diagnostics import frozen_fm_identity_audit as stage0
from experiments.storage import (
    DATA_CACHE_ROOT,
    REPORTS_ROOT,
    RESULTS_ROOT,
    require_external_output,
    require_report_output,
)
from models import get_adapter

EXPERIMENT = "sfkd_3fm_deft_ablation_v1"
CACHE_ROOT = DATA_CACHE_ROOT / EXPERIMENT
ARTIFACTS_ROOT = RESULTS_ROOT / "loso" / EXPERIMENT
REPORT_ROOT = REPORTS_ROOT / EXPERIMENT
STAGE1_REF_ROOT = RESULTS_ROOT / "loso" / "identity_collab_stage1_v1"

DATASETS = ("BNCI2014001", "BNCI2014004")
FM_FAMILIES = ("cbramod", "mirepnet_no_ea", "mirepnet_inductive_ea", "neurogpt")
HEAD_MODES = ("frozen_linear", "frozen_residual_no_deft", "frozen_deft")
STUDENTS = ("ifnet", "eegnet", "adfcnn")
STUDENT_CONDITIONS = (
    ("no_deft_fwd_kl", "frozen_residual_no_deft", "forward"),
    ("deft_fwd_kl", "frozen_deft", "forward"),
    ("deft_rev_kl", "frozen_deft", "reverse"),
)
SEEDS = (666, 667, 668)
TEACHER_EPOCHS = 50
TEACHER_LR = 1e-3
TEACHER_WD = 1e-2
TEACHER_BATCH = 64
STUDENT_EPOCHS = 100
TEMPERATURE = 2.0


def set_deterministic(seed: int):
    set_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = False


def atomic_json(path: Path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def save_npz(path: Path, **arrays):
    path = require_external_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + f".{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def load_npz(path: Path):
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def write_csv(path: Path, rows):
    if not rows:
        return
    path = require_report_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def subject_splits(source):
    """Return {subject: (adapt_global_idx, eval_global_idx)} in chronological order."""
    splits = {}
    for u in np.unique(source.subjects):
        rows = np.flatnonzero(source.subjects == u)
        rel_adapt, rel_eval = chronological_split(source.trial_uid[rows])
        splits[int(u)] = (rows[rel_adapt], rows[rel_eval])
    return splits


def extract_frozen_tokens(dataset: str, device: torch.device, batch_size: int = 64):
    """Extract and cache frozen 4D tokens [N, C_spatial, T_time, D_width] for all 4 FM families."""
    source, prov = stage0.load_source(dataset)
    splits = subject_splits(source)
    channels = int(source.x.shape[1])
    ds_cache = CACHE_ROOT / dataset
    ds_cache.mkdir(parents=True, exist_ok=True)

    # 1) cbramod: [N, C_native, 4, 200]
    p_cb = ds_cache / "cbramod" / "tokens.npz"
    if not p_cb.exists():
        adapter, model, mprov = stage0.build_frozen("cbramod", dataset, channels, device)
        before = stage0.model_state_hash(model)
        inputs = adapter.preprocess(source.x)
        parts = []
        with torch.no_grad():
            for pos in range(0, len(inputs), batch_size):
                tok = model.backbone(inputs[pos:pos + batch_size].to(device)).cpu().numpy()
                parts.append(tok.astype(np.float32))
        if stage0.model_state_hash(model) != before or model.training:
            raise RuntimeError("CBraMod frozen state changed")
        tokens = np.concatenate(parts, axis=0)
        save_npz(p_cb, tokens=tokens, y=source.y.astype(np.int64),
                 subjects=source.subjects.astype(np.int64),
                 trial_uid=np.asarray(source.trial_uid, dtype=str))
        atomic_json(ds_cache / "cbramod" / "manifest.json",
                    dict(dataset=dataset, fm="cbramod", shape=list(tokens.shape),
                         source_array_sha256=prov["source_array_sha256"], model=mprov))
        print(f"[extract] {dataset} cbramod {tokens.shape}", flush=True)
        del model, tokens
        torch.cuda.empty_cache()

    # 2) neurogpt: [N, 1, 54, 40]
    p_ng = ds_cache / "neurogpt" / "tokens.npz"
    if not p_ng.exists():
        adapter, model, mprov = stage0.build_frozen("neurogpt", dataset, channels, device)
        before = stage0.model_state_hash(model)
        inputs = adapter.preprocess(source.x)
        parts = []
        with torch.no_grad():
            for pos in range(0, len(inputs), batch_size):
                data = inputs[pos:pos + batch_size].to(device)
                if model.fixed_channel_matrix is not None:
                    data = torch.einsum("oc,bct->bot", model.fixed_channel_matrix, data)
                else:
                    data = model.channel_projection(data)
                chunks = data.reshape(len(data), 22, 2, 500).permute(0, 2, 1, 3).reshape(-1, 22, 500)
                tok = model.encoder(chunks).reshape(len(data), 1, 54, 40).cpu().numpy()
                parts.append(tok.astype(np.float32))
        if stage0.model_state_hash(model) != before or model.training:
            raise RuntimeError("NeuroGPT frozen state changed")
        tokens = np.concatenate(parts, axis=0)
        save_npz(p_ng, tokens=tokens, y=source.y.astype(np.int64),
                 subjects=source.subjects.astype(np.int64),
                 trial_uid=np.asarray(source.trial_uid, dtype=str))
        atomic_json(ds_cache / "neurogpt" / "manifest.json",
                    dict(dataset=dataset, fm="neurogpt", shape=list(tokens.shape),
                         source_array_sha256=prov["source_array_sha256"], model=mprov))
        print(f"[extract] {dataset} neurogpt {tokens.shape}", flush=True)
        del model, tokens
        torch.cuda.empty_cache()

    # 3) mirepnet_no_ea & mirepnet_inductive_ea: [N, 1, L_time, 256]
    # Note: for mirepnet_inductive_ea, each subject u has:
    #   - source_ea_tokens[u]: EA fitted on all trials of subject u (used ONLY when u is a SOURCE subject!)
    #   - target_adapt_ea_tokens[u]: EA fitted STRICTLY on adapt (first 50%) of subject u, applied to BOTH adapt and eval (used ONLY when u is the HELD-OUT TARGET subject!)
    p_mn = ds_cache / "mirepnet_no_ea" / "tokens.npz"
    p_me = ds_cache / "mirepnet_inductive_ea" / "tokens.npz"
    if (not p_mn.exists()) or (not p_me.exists()):
        from data.preproc import bandpass
        adapter, model, mprov = stage0.build_frozen("mirepnet", dataset, channels, device)
        before = stage0.model_state_hash(model)
        src_ch = adapter._src_channels[dataset]

        def forward_mirep_tokens(padded_arr):
            out = []
            with torch.no_grad():
                for pos in range(0, len(padded_arr), batch_size):
                    x_b = torch.from_numpy(padded_arr[pos:pos + batch_size]).to(device)
                    tok = model.transformer(model.embedding(x_b)).cpu().numpy()  # [B, L, D]
                    out.append(tok[:, None, :, :].astype(np.float32))
            return np.concatenate(out, axis=0)

        no_ea_all, src_ea_all, tgt_ea_all = None, None, None
        for u in np.unique(source.subjects):
            u = int(u)
            rows = np.flatnonzero(source.subjects == u)
            adapt_idx, eval_idx = splits[u]
            filtered = bandpass(source.x[rows].astype(np.float64), 250, 8, 30).astype(np.float32)

            # no_ea
            pad_no = adapter._pad(filtered, adapter._template, src_ch).astype(np.float32)
            t_no = forward_mirep_tokens(pad_no)

            # source_ea (all trials of u, used only when u is a training source subject)
            inv_src = fit_inductive_ea(filtered)
            ea_src = apply_inductive_ea(filtered, inv_src)
            pad_src = adapter._pad(ea_src, adapter._template, src_ch).astype(np.float32)
            t_src = forward_mirep_tokens(pad_src)

            # target_inductive_ea (EA fitted STRICTLY on first 50% adapt of u, applied to all trials of u)
            rel_adapt = np.searchsorted(rows, adapt_idx)
            inv_tgt = fit_inductive_ea(filtered[rel_adapt])
            ea_tgt = apply_inductive_ea(filtered, inv_tgt)
            pad_tgt = adapter._pad(ea_tgt, adapter._template, src_ch).astype(np.float32)
            t_tgt = forward_mirep_tokens(pad_tgt)

            if no_ea_all is None:
                L, D = t_no.shape[2], t_no.shape[3]
                no_ea_all = np.empty((len(source.y), 1, L, D), dtype=np.float32)
                src_ea_all = np.empty((len(source.y), 1, L, D), dtype=np.float32)
                tgt_ea_all = np.empty((len(source.y), 1, L, D), dtype=np.float32)
            no_ea_all[rows] = t_no
            src_ea_all[rows] = t_src
            tgt_ea_all[rows] = t_tgt

        if stage0.model_state_hash(model) != before or model.training:
            raise RuntimeError("MIRepNet frozen state changed")
        save_npz(p_mn, tokens=no_ea_all, y=source.y.astype(np.int64),
                 subjects=source.subjects.astype(np.int64),
                 trial_uid=np.asarray(source.trial_uid, dtype=str))
        atomic_json(ds_cache / "mirepnet_no_ea" / "manifest.json",
                    dict(dataset=dataset, fm="mirepnet_no_ea", shape=list(no_ea_all.shape),
                         source_array_sha256=prov["source_array_sha256"], model=mprov))
        save_npz(p_me, source_tokens=src_ea_all, target_adapt_tokens=tgt_ea_all,
                 y=source.y.astype(np.int64),
                 subjects=source.subjects.astype(np.int64),
                 trial_uid=np.asarray(source.trial_uid, dtype=str))
        atomic_json(ds_cache / "mirepnet_inductive_ea" / "manifest.json",
                    dict(dataset=dataset, fm="mirepnet_inductive_ea", shape=list(src_ea_all.shape),
                         ea_policy="source_subjects_own_trials; held_out_subject_adapt_first_half_only",
                         source_array_sha256=prov["source_array_sha256"], model=mprov))
        print(f"[extract] {dataset} mirepnet_no_ea & mirepnet_inductive_ea {no_ea_all.shape}", flush=True)
        del model, no_ea_all, src_ea_all, tgt_ea_all
        torch.cuda.empty_cache()


def load_fm_fold_tokens(dataset: str, fm: str, held_out: int):
    ds_cache = CACHE_ROOT / dataset / fm / "tokens.npz"
    d = load_npz(ds_cache)
    y = d["y"].astype(np.int64)
    s = d["subjects"].astype(np.int64)
    uids = d["trial_uid"].astype(str)
    if fm == "mirepnet_inductive_ea":
        tokens = d["source_tokens"].copy()
        tgt_mask = s == held_out
        tokens[tgt_mask] = d["target_adapt_tokens"][tgt_mask]
    else:
        tokens = d["tokens"]
    return tokens, y, s, uids


def fast_subject_id_diagnostics(features_2d: np.ndarray, subjects: np.ndarray, seed: int = 666):
    """Fast 5-fold dual/primal Ridge subject-ID accuracy + subject variance R^2."""
    X = np.asarray(features_2d, dtype=np.float64)
    s = np.asarray(subjects, dtype=int)
    # Subject variance R^2
    mu_all = X.mean(axis=0, keepdims=True)
    tot_ss = float(np.sum((X - mu_all) ** 2))
    subjs = np.unique(s)
    bet_ss = 0.0
    for u in subjs:
        m = s == u
        bet_ss += int(m.sum()) * float(np.sum((X[m].mean(axis=0, keepdims=True) - mu_all) ** 2))
    var_r2 = bet_ss / max(tot_ss, 1e-12)

    # Remap subjects to 0..K-1 for fast closed-form Ridge CV
    remap = {int(u): idx for idx, u in enumerate(subjs)}
    s_idx = np.array([remap[int(u)] for u in s], dtype=int)
    K = len(subjs)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    preds = np.empty_like(s_idx)
    for tr, te in skf.split(X, s_idx):
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(X[tr])
        Xte = scaler.transform(X[te])
        xm = Xtr.mean(0, keepdims=True)
        Xtr_c, Xte_c = Xtr - xm, Xte - xm
        Y = np.eye(K, dtype=np.float64)[s_idx[tr]] * 2.0 - 1.0
        ym = Y.mean(0, keepdims=True)
        Yc = Y - ym
        n, d = Xtr_c.shape
        if d <= n:
            W = np.linalg.solve(Xtr_c.T @ Xtr_c + 10.0 * np.eye(d), Xtr_c.T @ Yc)
            scores = Xte_c @ W + ym
        else:
            G = Xtr_c @ Xtr_c.T + 10.0 * np.eye(n)
            A = np.linalg.solve(G, Yc)
            scores = (Xte_c @ Xtr_c.T) @ A + ym
        preds[te] = np.argmax(scores, axis=1)
    acc = float(np.mean(preds == s_idx) * 100.0)
    return dict(subj_id_acc_5fold=acc, var_subj_r2=float(var_r2))


def teacher_fold_path(dataset: str, fm: str, head: str, subject: int, seed: int) -> Path:
    return ARTIFACTS_ROOT / "teachers" / dataset / fm / head / f"subject_{subject}" / f"seed_{seed}"


def student_fold_path(dataset: str, fm: str, student: str, cond_name: str, subject: int, seed: int) -> Path:
    return ARTIFACTS_ROOT / "students" / dataset / fm / student / cond_name / f"subject_{subject}" / f"seed_{seed}"


def run_teacher_fold(dataset: str, fm: str, held_out: int, seed: int, device: torch.device):
    """Run all 3 matched teacher heads for one (dataset, fm, subject, seed) fold."""
    # Check if all 3 already complete
    if all((teacher_fold_path(dataset, fm, h, held_out, seed) / "result.json").exists() for h in HEAD_MODES):
        return "reused"

    tokens, y, s, uids = load_fm_fold_tokens(dataset, fm, held_out)
    rows_u = np.flatnonzero(s == held_out)
    rel_adapt, rel_eval = chronological_split(uids[rows_u])
    adapt_idx = rows_u[rel_adapt]
    eval_idx = rows_u[rel_eval]
    train_idx = np.flatnonzero(s != held_out)

    # Zero overlap invariant
    assert len(set(adapt_idx.tolist()) & set(eval_idx.tolist())) == 0
    assert len(set(train_idx.tolist()) & set(rows_u.tolist())) == 0

    C_sp, _, D_w = tokens.shape[1], tokens.shape[2], tokens.shape[3]
    hidden = min(32, D_w)

    x_tr = torch.from_numpy(tokens[train_idx]).to(device)
    y_tr = torch.from_numpy(y[train_idx]).to(device)
    s_tr = torch.from_numpy(s[train_idx]).to(device)
    x_ad = torch.from_numpy(tokens[adapt_idx]).to(device)
    x_ev = torch.from_numpy(tokens[eval_idx]).to(device)
    y_ev = y[eval_idx]

    # Raw token baseline subject-ID diag (once per fold for seed 666 to keep super fast)
    raw_diag = fast_subject_id_diagnostics(tokens[train_idx].mean(axis=2).reshape(len(train_idx), -1), s[train_idx]) if seed == 666 else None

    for head_mode in HEAD_MODES:
        out_dir = teacher_fold_path(dataset, fm, head_mode, held_out, seed)
        if (out_dir / "result.json").exists():
            continue
        t0 = time.monotonic()
        set_deterministic(seed)
        if head_mode == "frozen_linear":
            model = FrozenLinearHead(C_sp, D_w, classes=2).to(device)
        elif head_mode == "frozen_residual_no_deft":
            model = FrozenResidualHead(C_sp, D_w, hidden=hidden, classes=2).to(device)
        else:
            model = DeftAdapter(channels=C_sp, width=D_w, hidden=hidden, classes=2).to(device)

        opt = torch.optim.AdamW(model.parameters(), lr=TEACHER_LR, weight_decay=TEACHER_WD)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=TEACHER_EPOCHS)
        gen = torch.Generator().manual_seed(seed)

        for _ in range(TEACHER_EPOCHS):
            model.train()
            order = torch.randperm(len(x_tr), generator=gen)
            for b in order.split(TEACHER_BATCH):
                b = b.to(device)
                opt.zero_grad(set_to_none=True)
                if head_mode == "frozen_deft":
                    losses = deft_losses(model, x_tr[b], y_tr[b], s_tr[b])
                    loss = sum(DEFT_WEIGHTS[k] * v for k, v in losses.items())
                else:
                    logits = model(x_tr[b])[1]
                    loss = F.cross_entropy(logits, y_tr[b])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            if head_mode == "frozen_deft":
                tr_logits, tr_content, tr_style, _ = model(x_tr, return_parts=True)
                ad_logits = model(x_ad)[1].cpu().numpy()
                ev_logits = model(x_ev)[1].cpu().numpy()
                tr_logits_np = tr_logits.cpu().numpy()
                disentangle_diag = None
                if seed == 666:
                    c_feat = tr_content.mean(dim=2).flatten(1).cpu().numpy()
                    st_feat = tr_style.mean(dim=(1, 2)).cpu().numpy()
                    disentangle_diag = dict(
                        raw_token=raw_diag,
                        content=fast_subject_id_diagnostics(c_feat, s[train_idx]),
                        style=fast_subject_id_diagnostics(st_feat, s[train_idx]),
                    )
            else:
                tr_feat, tr_logits = model(x_tr)
                ad_logits = model(x_ad)[1].cpu().numpy()
                ev_logits = model(x_ev)[1].cpu().numpy()
                tr_logits_np = tr_logits.cpu().numpy()
                disentangle_diag = None
                if seed == 666 and head_mode == "frozen_residual_no_deft":
                    disentangle_diag = dict(
                        raw_token=raw_diag,
                        content=fast_subject_id_diagnostics(tr_feat.cpu().numpy(), s[train_idx]),
                    )

        src_mean = tr_logits_np.mean(axis=0).astype(np.float64)
        ad_centered = center_logits(ad_logits, ad_logits, src_mean).astype(np.float32)
        ev_centered = center_logits(ev_logits, ad_logits, src_mean).astype(np.float32)

        def score(lg):
            pred = np.argmax(lg, axis=1)
            return dict(
                accuracy=float(accuracy_score(y_ev, pred) * 100.0),
                balanced_accuracy=float(balanced_accuracy_score(y_ev, pred) * 100.0),
            )

        out_dir.mkdir(parents=True, exist_ok=True)
        save_npz(
            out_dir / "targets.npz",
            logits_adapt_raw=ad_logits.astype(np.float32),
            logits_adapt_centered=ad_centered.astype(np.float32),
            logits_eval_raw=ev_logits.astype(np.float32),
            logits_eval_adapt_centered=ev_centered.astype(np.float32),
            source_train_logit_mean=src_mean.astype(np.float32),
            y_eval=y_ev.astype(np.int64),
            adapt_uid=uids[adapt_idx],
            eval_uid=uids[eval_idx],
        )
        atomic_json(
            out_dir / "result.json",
            dict(
                dataset=dataset,
                fm=fm,
                head=head_mode,
                subject=int(held_out),
                seed=int(seed),
                param_count=int(sum(p.numel() for p in model.parameters())),
                wall_seconds=float(time.monotonic() - t0),
                metrics=dict(
                    teacher_raw=score(ev_logits),
                    teacher_adapt_centered=score(ev_centered),
                ),
                disentangle_diag=disentangle_diag,
            ),
        )
        del model, opt, sched
    torch.cuda.empty_cache()
    return "trained"


def load_preprocessed_student_target(dataset: str, student: str, device: torch.device, source_cache: dict):
    """Preprocess per-trial target EEG with native student preprocessing (no source fit)."""
    key = (dataset, student)
    if key not in source_cache:
        from data.preproc import bandpass
        source, _ = stage0.load_source(dataset)
        ds_cfg = config.load_dataset_config(dataset)
        cfg = dict(config.load_model_config(student, dataset, "loso"))
        cfg.setdefault("in_channels", int(ds_cfg["channels"]))
        cfg.setdefault("samples", 1000)
        adapter = get_adapter(student, device=device, **cfg)
        if student == "ifnet":
            x_proc = adapter.preprocess(source.x)
            if isinstance(x_proc, np.ndarray):
                x_proc = torch.from_numpy(x_proc.astype(np.float32))
            else:
                x_proc = x_proc.float()
        else:
            x_bp = bandpass(source.x.astype(np.float64), 250, 8.0, 32.0).astype(np.float32)
            x_proc = torch.from_numpy(x_bp)
        source_cache[key] = (source, cfg, adapter, x_proc, subject_splits(source))
    return source_cache[key]


def run_student_fold(dataset: str, fm: str, student: str, held_out: int, seed: int,
                     device: torch.device, source_cache: dict):
    """Run all 3 matched pure-logit SFKD student conditions on X_adapt ONLY."""
    if all((student_fold_path(dataset, fm, student, c[0], held_out, seed) / "result.json").exists()
           for c in STUDENT_CONDITIONS):
        return "reused"

    source, cfg, adapter, x_proc, splits = load_preprocessed_student_target(dataset, student, device, source_cache)
    adapt_idx, eval_idx = splits[held_out]
    x_ad = x_proc[adapt_idx].to(device)
    x_ev = x_proc[eval_idx].to(device)
    y_ev = source.y[eval_idx].astype(np.int64)

    opaque_uids = np.array([hashlib.sha256(str(u).encode()).hexdigest() for u in source.trial_uid[adapt_idx]], dtype=str)
    adapt_bundle = UnlabeledAdapt(
        x=x_ad,
        subjects=source.subjects[adapt_idx],
        opaque_uid=opaque_uids,
        held_out=int(held_out),
    )

    lr = float(cfg["lr"])
    wd = float(cfg["weight_decay"])
    bs = int(cfg["batch_size"])

    for cond_name, teacher_head, kl_mode in STUDENT_CONDITIONS:
        out_dir = student_fold_path(dataset, fm, student, cond_name, held_out, seed)
        if (out_dir / "result.json").exists():
            continue
        t_npz = load_npz(teacher_fold_path(dataset, fm, teacher_head, held_out, seed) / "targets.npz")
        assert np.array_equal(t_npz["adapt_uid"].astype(str), source.trial_uid[adapt_idx].astype(str))
        assert np.array_equal(t_npz["eval_uid"].astype(str), source.trial_uid[eval_idx].astype(str))
        teacher_logits_ad = torch.from_numpy(t_npz["logits_adapt_centered"]).to(device)

        t0 = time.monotonic()
        set_deterministic(seed)
        model = adapter.build(2).to(device)
        # Dry run forward for lazy layers if any, preserving seed parity
        hist = train_student_sfkd(
            model,
            adapt_bundle,
            teacher_logits_ad,
            kl_mode=kl_mode,
            epochs=STUDENT_EPOCHS,
            batch_size=bs,
            lr=lr,
            weight_decay=wd,
            seed=seed,
            temperature=TEMPERATURE,
        )
        model.eval()
        with torch.no_grad():
            ev_logits = model(x_ev, return_features=True)[1].cpu().numpy()
        pred = np.argmax(ev_logits, axis=1)
        metrics = dict(
            accuracy=float(accuracy_score(y_ev, pred) * 100.0),
            balanced_accuracy=float(balanced_accuracy_score(y_ev, pred) * 100.0),
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        save_npz(
            out_dir / "predictions.npz",
            logits_eval=ev_logits.astype(np.float32),
            pred_eval=pred.astype(np.int64),
            y_eval=y_ev,
            eval_uid=source.trial_uid[eval_idx].astype(str),
        )
        atomic_json(
            out_dir / "result.json",
            dict(
                dataset=dataset,
                fm=fm,
                student=student,
                condition=cond_name,
                teacher_head=teacher_head,
                kl_mode=kl_mode,
                subject=int(held_out),
                seed=int(seed),
                wall_seconds=float(time.monotonic() - t0),
                history=hist,
                metrics=dict(eval_raw=metrics),
            ),
        )
        del model
    torch.cuda.empty_cache()
    return "trained"


def paired_stats_9subj(vals_a_by_subj: np.ndarray, vals_b_by_subj: np.ndarray):
    """Two-sided Student-t 95% CI across 9 subjects after seed averaging."""
    diff = np.asarray(vals_a_by_subj, dtype=np.float64) - np.asarray(vals_b_by_subj, dtype=np.float64)
    n = len(diff)
    mean = float(diff.mean())
    sd = float(diff.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 0 else 0.0
    t_crit = float(sp_stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    tol = 1e-9
    return dict(
        delta=mean,
        ci95_low=mean - t_crit * se,
        ci95_high=mean + t_crit * se,
        pos=int(np.sum(diff > tol)),
        zero=int(np.sum(np.abs(diff) <= tol)),
        neg=int(np.sum(diff < -tol)),
    )


def load_source_exposed_ce_eval(dataset: str, student: str):
    """Load exact verified ce_matched held-out predictions from Stage 1 on eval (second 50%)."""
    source, _ = stage0.load_source(dataset)
    splits = subject_splits(source)
    by_subj = np.zeros((9, len(SEEDS)), dtype=np.float64)
    ba_by_subj = np.zeros((9, len(SEEDS)), dtype=np.float64)
    for u in range(9):
        _, eval_idx = splits[u]
        rel_eval = np.searchsorted(np.flatnonzero(source.subjects == u), eval_idx)
        y_ev = source.y[eval_idx]
        for si, seed in enumerate(SEEDS):
            p = STAGE1_REF_ROOT / dataset / student / f"subject_{u}" / f"seed_{seed}" / "ce_matched" / "predictions.npz"
            if not p.exists():
                # Fallback to sfkd_target_split_v1 reference if path differs
                p2 = RESULTS_ROOT / "loso" / "sfkd_target_split_v1" / "reference" / dataset / student / f"subject_{u}" / f"seed_{seed}" / "result.json"
                if p2.exists():
                    r = json.loads(p2.read_text())
                    m = r["metrics"]["source_exposed_loso_raw"]
                    by_subj[u, si] = m["accuracy"]
                    ba_by_subj[u, si] = m["balanced_accuracy"]
                    continue
                raise FileNotFoundError(f"missing reference CE prediction: {p}")
            d = load_npz(p)
            assert np.array_equal(d["trial_uid"][rel_eval].astype(str), source.trial_uid[eval_idx].astype(str))
            assert np.array_equal(d["y"][rel_eval].astype(int), y_ev.astype(int))
            lg = d["logits_ce_matched"][0][rel_eval]
            pred = np.argmax(lg, axis=1)
            by_subj[u, si] = float(accuracy_score(y_ev, pred) * 100.0)
            ba_by_subj[u, si] = float(balanced_accuracy_score(y_ev, pred) * 100.0)
    return by_subj.mean(axis=1), ba_by_subj.mean(axis=1)


def aggregate_and_report():
    teacher_rows = []
    student_rows = []
    contrast_rows = []
    per_subject_rows = []

    # Cache subject-level seed-averaged arrays
    t_acc = {}  # (ds, fm, head, mode) -> [9]
    t_ba = {}
    s_acc = {}  # (ds, fm, student, cond) -> [9]
    s_ba = {}

    for ds in DATASETS:
        for fm in FM_FAMILIES:
            for head in HEAD_MODES:
                for eval_mode in ("teacher_raw", "teacher_adapt_centered"):
                    acc_mat = np.zeros((9, len(SEEDS)))
                    ba_mat = np.zeros((9, len(SEEDS)))
                    c_id_list, s_id_list, r_id_list = [], [], []
                    c_r2_list, s_r2_list, r_r2_list = [], [], []
                    for u in range(9):
                        for si, seed in enumerate(SEEDS):
                            r = json.loads((teacher_fold_path(ds, fm, head, u, seed) / "result.json").read_text())
                            acc_mat[u, si] = r["metrics"][eval_mode]["accuracy"]
                            ba_mat[u, si] = r["metrics"][eval_mode]["balanced_accuracy"]
                            if eval_mode == "teacher_adapt_centered" and seed == 666 and r.get("disentangle_diag"):
                                dd = r["disentangle_diag"]
                                if dd.get("raw_token"):
                                    r_id_list.append(dd["raw_token"]["subj_id_acc_5fold"])
                                    r_r2_list.append(dd["raw_token"]["var_subj_r2"])
                                if dd.get("content"):
                                    c_id_list.append(dd["content"]["subj_id_acc_5fold"])
                                    c_r2_list.append(dd["content"]["var_subj_r2"])
                                if dd.get("style"):
                                    s_id_list.append(dd["style"]["subj_id_acc_5fold"])
                                    s_r2_list.append(dd["style"]["var_subj_r2"])
                    subj_acc = acc_mat.mean(axis=1)
                    subj_ba = ba_mat.mean(axis=1)
                    t_acc[(ds, fm, head, eval_mode)] = subj_acc
                    t_ba[(ds, fm, head, eval_mode)] = subj_ba
                    teacher_rows.append(dict(
                        dataset=ds, fm=fm, head=head, eval_mode=eval_mode,
                        accuracy=round(float(subj_acc.mean()), 2),
                        balanced_accuracy=round(float(subj_ba.mean()), 2),
                        raw_token_subj_id_acc=round(float(np.mean(r_id_list)), 2) if r_id_list else "",
                        content_subj_id_acc=round(float(np.mean(c_id_list)), 2) if c_id_list else "",
                        style_subj_id_acc=round(float(np.mean(s_id_list)), 2) if s_id_list else "",
                        raw_token_subj_r2=round(float(np.mean(r_r2_list)), 4) if r_r2_list else "",
                        content_subj_r2=round(float(np.mean(c_r2_list)), 4) if c_r2_list else "",
                        style_subj_r2=round(float(np.mean(s_r2_list)), 4) if s_r2_list else "",
                    ))

            # Teacher paired contrasts (adapt_centered & raw)
            for eval_mode in ("teacher_raw", "teacher_adapt_centered"):
                for ref_head in ("frozen_residual_no_deft", "frozen_linear"):
                    st = paired_stats_9subj(t_acc[(ds, fm, "frozen_deft", eval_mode)],
                                            t_acc[(ds, fm, ref_head, eval_mode)])
                    contrast_rows.append(dict(
                        level="teacher", dataset=ds, fm=fm, student="",
                        contrast=f"frozen_deft - {ref_head}", eval_mode=eval_mode,
                        accuracy_delta=round(st["delta"], 2),
                        ci95_low=round(st["ci95_low"], 2),
                        ci95_high=round(st["ci95_high"], 2),
                        pos=st["pos"], zero=st["zero"], neg=st["neg"],
                        sig=bool(st["ci95_low"] > 0 or st["ci95_high"] < 0),
                    ))

        # Students + source-exposed reference
        ce_ref = {stu: load_source_exposed_ce_eval(ds, stu) for stu in STUDENTS}
        for fm in FM_FAMILIES:
            for stu in STUDENTS:
                for cond_name, t_head, kl_mode in STUDENT_CONDITIONS:
                    acc_mat = np.zeros((9, len(SEEDS)))
                    ba_mat = np.zeros((9, len(SEEDS)))
                    for u in range(9):
                        for si, seed in enumerate(SEEDS):
                            r = json.loads((student_fold_path(ds, fm, stu, cond_name, u, seed) / "result.json").read_text())
                            acc_mat[u, si] = r["metrics"]["eval_raw"]["accuracy"]
                            ba_mat[u, si] = r["metrics"]["eval_raw"]["balanced_accuracy"]
                        per_subject_rows.append(dict(
                            dataset=ds, fm=fm, student=stu, condition=cond_name, subject=u,
                            accuracy=round(float(acc_mat[u].mean()), 2),
                            balanced_accuracy=round(float(ba_mat[u].mean()), 2),
                        ))
                    subj_acc = acc_mat.mean(axis=1)
                    subj_ba = ba_mat.mean(axis=1)
                    s_acc[(ds, fm, stu, cond_name)] = subj_acc
                    s_ba[(ds, fm, stu, cond_name)] = subj_ba
                    st_ce = paired_stats_9subj(subj_acc, ce_ref[stu][0])
                    student_rows.append(dict(
                        dataset=ds, fm=fm, student=stu, condition=cond_name,
                        teacher_head=t_head, kl_mode=kl_mode,
                        accuracy=round(float(subj_acc.mean()), 2),
                        balanced_accuracy=round(float(subj_ba.mean()), 2),
                        source_exposed_ce_acc=round(float(ce_ref[stu][0].mean()), 2),
                        delta_vs_source_ce=round(st_ce["delta"], 2),
                        ci95_low_vs_ce=round(st_ce["ci95_low"], 2),
                        ci95_high_vs_ce=round(st_ce["ci95_high"], 2),
                        pos_vs_ce=st_ce["pos"], zero_vs_ce=st_ce["zero"], neg_vs_ce=st_ce["neg"],
                    ))

                # Student causal contrasts
                for cname, a_k, b_k in (
                    ("deft_fwd_kl - no_deft_fwd_kl", "deft_fwd_kl", "no_deft_fwd_kl"),
                    ("deft_fwd_kl - deft_rev_kl", "deft_fwd_kl", "deft_rev_kl"),
                ):
                    st = paired_stats_9subj(s_acc[(ds, fm, stu, a_k)], s_acc[(ds, fm, stu, b_k)])
                    contrast_rows.append(dict(
                        level="student", dataset=ds, fm=fm, student=stu,
                        contrast=cname, eval_mode="eval_raw",
                        accuracy_delta=round(st["delta"], 2),
                        ci95_low=round(st["ci95_low"], 2),
                        ci95_high=round(st["ci95_high"], 2),
                        pos=st["pos"], zero=st["zero"], neg=st["neg"],
                        sig=bool(st["ci95_low"] > 0 or st["ci95_high"] < 0),
                    ))

    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    write_csv(REPORT_ROOT / "teacher_summary.csv", teacher_rows)
    write_csv(REPORT_ROOT / "student_summary.csv", student_rows)
    write_csv(REPORT_ROOT / "ablation_contrasts.csv", contrast_rows)
    write_csv(REPORT_ROOT / "per_subject.csv", per_subject_rows)
    atomic_json(
        require_report_output(REPORT_ROOT / "summary.json"),
        dict(experiment=EXPERIMENT, teacher_summary=teacher_rows,
             student_summary=student_rows, ablation_contrasts=contrast_rows),
    )

    print("\n=== TEACHER MATCHED DEFT ABLATION (eval adapt_centered Accuracy %) ===")
    for ds in DATASETS:
        print(f"--- {ds} ---")
        for fm in FM_FAMILIES:
            vals = {r["head"]: r for r in teacher_rows if r["dataset"] == ds and r["fm"] == fm and r["eval_mode"] == "teacher_adapt_centered"}
            lin = vals["frozen_linear"]["accuracy"]
            res = vals["frozen_residual_no_deft"]["accuracy"]
            dft = vals["frozen_deft"]["accuracy"]
            c_id = vals["frozen_deft"]["content_subj_id_acc"]
            s_id = vals["frozen_deft"]["style_subj_id_acc"]
            r_id = vals["frozen_deft"]["raw_token_subj_id_acc"]
            print(f"  {fm:22s} | linear={lin:5.2f}  residual_no_deft={res:5.2f}  deft={dft:5.2f} (d_vs_res={dft-res:+5.2f}) | subj_id: raw={r_id} content={c_id} style={s_id}")

    print("\n=== STUDENT PURE-LOGIT SFKD (eval_raw Accuracy %) ===")
    for ds in DATASETS:
        print(f"--- {ds} ---")
        for fm in FM_FAMILIES:
            for stu in STUDENTS:
                vals = {r["condition"]: r for r in student_rows if r["dataset"] == ds and r["fm"] == fm and r["student"] == stu}
                nd = vals["no_deft_fwd_kl"]["accuracy"]
                df = vals["deft_fwd_kl"]["accuracy"]
                dr = vals["deft_rev_kl"]["accuracy"]
                ce = vals["deft_fwd_kl"]["source_exposed_ce_acc"]
                print(f"  {fm:22s} -> {stu:6s} | no_deft(fwd)={nd:5.2f}  deft(fwd)={df:5.2f}  deft(rev)={dr:5.2f} | src_CE={ce:5.2f}")


def worker_loop(phase: str, jobs_file: Path, gpu: int):
    stage0.cpu_budget()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    jobs = json.loads(jobs_file.read_text())
    source_cache = {}
    t_start = time.monotonic()
    for idx, job in enumerate(jobs, 1):
        if phase == "teachers":
            ds, fm, u, seed = job
            status = run_teacher_fold(ds, fm, u, seed, device)
        else:
            ds, fm, stu, u, seed = job
            status = run_student_fold(ds, fm, stu, u, seed, device, source_cache)
        if idx % 10 == 0 or idx == len(jobs):
            print(f"[gpu{gpu} {phase}] {idx}/{len(jobs)} ({status}) elapsed={time.monotonic()-t_start:.1f}s", flush=True)


def dispatch_parallel(phase: str, jobs: list, gpus: list[int]):
    ARTIFACTS_ROOT.mkdir(parents=True, exist_ok=True)
    buckets = [[] for _ in gpus]
    for i, j in enumerate(jobs):
        buckets[i % len(gpus)].append(j)
    procs = []
    for gpu, bucket in zip(gpus, buckets):
        if not bucket:
            continue
        jf = ARTIFACTS_ROOT / f"{phase}_gpu{gpu}_jobs.json"
        atomic_json(jf, bucket)
        logf = ARTIFACTS_ROOT / f"{phase}_gpu{gpu}.log"
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[v] = "1"
        cmd = ["nice", "-n", "10", sys.executable, "-B", "-m",
               "experiments.loso.run_sfkd_3fm_deft_ablation",
               "--phase", f"worker_{phase}", "--gpu", str(gpu), "--jobs", str(jf)]
        f_handle = open(logf, "w")
        procs.append((gpu, subprocess.Popen(cmd, env=env, stdout=f_handle, stderr=subprocess.STDOUT), f_handle, logf))
        print(f"dispatched {phase} on GPU {gpu}: {len(bucket)} jobs -> {logf}", flush=True)
    failed = []
    for gpu, proc, fh, logf in procs:
        rc = proc.wait()
        fh.close()
        if rc != 0:
            failed.append((gpu, rc, str(logf)))
    if failed:
        raise RuntimeError(f"worker failure in {phase}: {failed}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", default="all",
                        choices=["all", "extract", "teachers", "students", "report",
                                 "worker_teachers", "worker_students", "smoke"])
    parser.add_argument("--gpus", nargs="+", type=int, default=[1, 2, 4, 5])
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--jobs", type=str, default="")
    args = parser.parse_args()

    stage0.cpu_budget()
    if args.phase == "worker_teachers":
        worker_loop("teachers", Path(args.jobs), args.gpu)
        return
    if args.phase == "worker_students":
        worker_loop("students", Path(args.jobs), args.gpu)
        return
    if args.phase == "smoke":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        extract_frozen_tokens("BNCI2014004", device)
        run_teacher_fold("BNCI2014004", "cbramod", 0, 666, device)
        sc = {}
        for stu in STUDENTS:
            run_student_fold("BNCI2014004", "cbramod", stu, 0, 666, device, sc)
        print("SMOKE OK (all 3 students)", flush=True)
        return

    if args.phase in ("all", "extract"):
        # Extract frozen tokens sequentially on first idle GPU (fast, ~1.5 min total)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpus[0])
        if args.phase == "extract":
            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            for ds in DATASETS:
                extract_frozen_tokens(ds, device)
            return
        else:
            subprocess.check_call(
                ["nice", "-n", "10", sys.executable, "-B", "-m",
                 "experiments.loso.run_sfkd_3fm_deft_ablation", "--phase", "extract",
                 "--gpus", str(args.gpus[0])],
                env=env,
            )

    if args.phase in ("all", "teachers"):
        t_jobs = [[ds, fm, u, seed] for ds in DATASETS for fm in FM_FAMILIES for u in range(9) for seed in SEEDS]
        dispatch_parallel("teachers", t_jobs, args.gpus)

    if args.phase in ("all", "students"):
        s_jobs = [[ds, fm, stu, u, seed] for ds in DATASETS for fm in FM_FAMILIES for stu in STUDENTS for u in range(9) for seed in SEEDS]
        dispatch_parallel("students", s_jobs, args.gpus)

    if args.phase in ("all", "report"):
        aggregate_and_report()


if __name__ == "__main__":
    main()
