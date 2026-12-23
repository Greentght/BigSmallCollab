"""Faithful ku-milab/TASTEFUL CBraMod reproduction on BNCI2014001 (30/70 few-shot).

Tests frozen official pretrained CBraMod with literal CBraMod_TASTEFUL across
all 5 official parameter budgets (dim_size = 6, 20, 40, 80, 144), comparing:
- Official CBraMod/TASTEFUL scaling (/100 uV, no CAR) vs BigSmallCollab adapter
  scaling (scale=1, CAR) vs CAR+/100;
- Official no-scale QK-Norm vs scaled QK-Norm ablation;
- Official 1-logit BCEWithLogitsLoss vs 2-logit LabelSmoothing CE;
- Frozen CBraMod linear probes (flatten & mean_pool) and retained full FT CE (75.14%).
"""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
             'BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[_key] = '1'

import argparse
import csv
import fcntl
import json
import math
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from scipy import stats
import torch
from torch import nn
from torch.nn import functional as F

import config
from collab.official_tasteful import (
    CBraModLayerCapture,
    OFFICIAL_CBRAMOD_BUDGETS,
    OfficialCBraModTASTEFUL,
    extract_tasteful_saliency,
)
from experiments.bidir import all45_nocam_vs_kd_protocol as old
from experiments.bidir import fixed_fewshot as f
from experiments.bidir import tasteful_pilot_protocol as tp
from experiments.bidir.queue_all45_nocam_vs_kd import (
    RESOURCE_LOCK,
    allocation,
    pid_token,
    reserve_shared,
    shared_reservations,
    snapshot,
)
from experiments.storage import (
    REPORTS_ROOT,
    RESULTS_ROOT,
    require_external_output,
    require_report_output,
)

ROOT = require_external_output(RESULTS_ROOT / 'bidir/official_tasteful_cbramod_repro_v1')
REPORT = require_report_output(REPORTS_ROOT / 'official_tasteful_cbramod_repro_v1/summary.json').parent
DATASET = 'BNCI2014001'
SUBJECTS = tuple(range(9))
SEEDS = (666, 667, 668)

CONDITIONS = (
    # All 5 official parameter budgets on official CBraMod/TASTEFUL (/100, no CAR)
    dict(name='official_div100_b0_d6', prep='official_div100', mode='tasteful', budget=0, use_scale=False, binary_bce=False, lr=5e-4, wd=5e-2, ls=0.1, backbone_train_drop=True),
    dict(name='official_div100_b1_d20', prep='official_div100', mode='tasteful', budget=1, use_scale=False, binary_bce=False, lr=5e-4, wd=5e-2, ls=0.1, backbone_train_drop=True),
    dict(name='official_div100_b2_d40', prep='official_div100', mode='tasteful', budget=2, use_scale=False, binary_bce=False, lr=5e-4, wd=5e-2, ls=0.1, backbone_train_drop=True),
    dict(name='official_div100_b3_d80', prep='official_div100', mode='tasteful', budget=3, use_scale=False, binary_bce=False, lr=5e-4, wd=5e-2, ls=0.1, backbone_train_drop=True),
    dict(name='official_div100_b4_d144', prep='official_div100', mode='tasteful', budget=4, use_scale=False, binary_bce=False, lr=5e-4, wd=5e-2, ls=0.1, backbone_train_drop=True),
    # Official 1-logit BCEWithLogitsLoss (exact run_models_finetune_PEFT_all_auto.py binary mode)
    dict(name='official_div100_b2_d40_bce', prep='official_div100', mode='tasteful', budget=2, use_scale=False, binary_bce=True, lr=5e-4, wd=5e-2, ls=0.0, backbone_train_drop=True),
    dict(name='official_div100_b3_d80_bce', prep='official_div100', mode='tasteful', budget=3, use_scale=False, binary_bce=True, lr=5e-4, wd=5e-2, ls=0.0, backbone_train_drop=True),
    # Ablations: CAR + /100 vs adapter scale=1 + CAR vs with_scale vs eval_cached
    dict(name='car_div100_b2_d40', prep='car_div100', mode='tasteful', budget=2, use_scale=False, binary_bce=False, lr=5e-4, wd=5e-2, ls=0.1, backbone_train_drop=True),
    dict(name='car_div100_b3_d80', prep='car_div100', mode='tasteful', budget=3, use_scale=False, binary_bce=False, lr=5e-4, wd=5e-2, ls=0.1, backbone_train_drop=True),
    dict(name='adapter_scale1_b2_d40', prep='adapter_scale1', mode='tasteful', budget=2, use_scale=False, binary_bce=False, lr=5e-4, wd=5e-2, ls=0.1, backbone_train_drop=True),
    dict(name='adapter_scale1_b3_d80', prep='adapter_scale1', mode='tasteful', budget=3, use_scale=False, binary_bce=False, lr=5e-4, wd=5e-2, ls=0.1, backbone_train_drop=True),
    dict(name='official_div100_b2_with_scale', prep='official_div100', mode='tasteful', budget=2, use_scale=True, binary_bce=False, lr=5e-4, wd=5e-2, ls=0.1, backbone_train_drop=True),
    dict(name='official_div100_b2_eval_backbone', prep='official_div100', mode='tasteful', budget=2, use_scale=False, binary_bce=False, lr=5e-4, wd=5e-2, ls=0.1, backbone_train_drop=False),
    # Frozen CBraMod linear-probe references on official /100 input
    dict(name='official_div100_lp_flatten', prep='official_div100', mode='lp_flatten', budget=None, use_scale=False, binary_bce=False, lr=5e-4, wd=5e-2, ls=0.1, backbone_train_drop=True),
    dict(name='official_div100_lp_mean200', prep='official_div100', mode='lp_mean200', budget=None, use_scale=False, binary_bce=False, lr=5e-4, wd=5e-2, ls=0.1, backbone_train_drop=True),
)


def _saliency_stats(p_ch: np.ndarray, p_t: np.ndarray) -> dict:
    ch = np.clip(p_ch.astype(np.float64), 1e-12, 1.0)
    tm = np.clip(p_t.astype(np.float64), 1e-12, 1.0)
    ch_ent = float((-(ch * np.log(ch)).sum(axis=-1)).mean())
    tm_ent = float((-(tm * np.log(tm)).sum(axis=-1)).mean())
    core_roi = float(ch[:, list(tp.CORE_MOTOR_IDX)].sum(axis=-1).mean())
    broad_roi = float(ch[:, list(tp.BROAD_MOTOR_IDX)].sum(axis=-1).mean())
    mean_ch = ch.mean(axis=0)
    top5 = [tp.BNCI14001_CHANNELS[int(i)] for i in np.argsort(-mean_ch)[:5]]
    return dict(
        ch_ent_ratio=ch_ent / math.log(ch.shape[-1]),
        t_ent_ratio=tm_ent / math.log(tm.shape[-1]),
        core_roi=core_roi,
        broad_roi=broad_roi,
        mean_win=[float(v) for v in tm.mean(axis=0)],
        mean_ch=[float(v) for v in mean_ch],
        top5=top5,
    )


def _build_frozen_cbramod(device: torch.device):
    from models import get_adapter
    cfg = config.load_model_config('cbramod', DATASET, 'fewshot')
    cfg.update(in_channels=22, samples=1000, skip_preprocess=False)
    adapter = get_adapter('cbramod', device=device, dataset_name=DATASET, **cfg)
    model = adapter.build(2)
    for param in model.parameters():
        param.requires_grad = False
    model.eval()
    return adapter, model


def _prep_variants(adapter, split: dict) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    # 1) Exact BigSmallCollab CBraModAdapter (0.3-75Hz, notch60, CAR, 200Hz, scale=1)
    cal_a, test_a, _ = f.prepare_input('cbramod', DATASET, split, adapter)
    # 2) Same + official /100 scaling
    cal_car100, test_car100 = cal_a / 100.0, test_a / 100.0
    # 3) Official CBraMod / ku-milab/TASTEFUL scaling: 0.3-75Hz, notch60, 200Hz, NO CAR, /100
    orig_norm = adapter.cfg.get('norm_method')
    orig_scale = adapter.cfg.get('scale')
    try:
        adapter.cfg['norm_method'] = None
        adapter.cfg['scale'] = 100.0
        cal_off = adapter.preprocess(split['x_cal_raw'])
        test_off = adapter.preprocess(split['x_test_raw'])
    finally:
        adapter.cfg['norm_method'] = orig_norm
        adapter.cfg['scale'] = orig_scale
    return dict(
        adapter_scale1=(cal_a, test_a),
        car_div100=(cal_car100, test_car100),
        official_div100=(cal_off, test_off),
    )


def _param_groups(module: nn.Module, wd: float) -> list[dict]:
    decay, no_decay = [], []
    for name, param in module.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or name.endswith('.bias'):
            no_decay.append(param)
        else:
            decay.append(param)
    groups = []
    if decay:
        groups.append(dict(params=decay, weight_decay=wd))
    if no_decay:
        groups.append(dict(params=no_decay, weight_decay=0.0))
    return groups


def _step_cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr: float = 1e-5) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return 1e-6 + (base_lr - 1e-6) * (step / float(max(1, warmup_steps)))
    progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _eval_tasteful(model, head, capture, x_tensor, y_np, batch_size, device, binary_bce):
    model.eval()
    head.eval()
    preds, pch_l, pt_l, pch_mid_l, pt_mid_l = [], [], [], [], []
    with torch.no_grad():
        for chunk in x_tensor.split(batch_size):
            model.backbone(chunk.to(device))
            feats = capture.take(len(chunk))
            logits, _, attn_maps = head(feats)
            _, pch, pt = extract_tasteful_saliency(attn_maps)
            _, pch_m, pt_m = extract_tasteful_saliency(attn_maps, layer_indices=range(4, 12))
            if binary_bce:
                pred = (torch.sigmoid(logits.squeeze(-1)) >= 0.5).long().cpu()
            else:
                pred = logits.argmax(-1).cpu()
            preds.append(pred)
            pch_l.append(pch.cpu().numpy())
            pt_l.append(pt.cpu().numpy())
            pch_mid_l.append(pch_m.cpu().numpy())
            pt_mid_l.append(pt_m.cpu().numpy())
    pred_np = torch.cat(preds).numpy()
    m = tp.metrics(y_np, pred_np)
    return dict(
        metrics=m,
        pred=pred_np,
        saliency=_saliency_stats(np.concatenate(pch_l, axis=0), np.concatenate(pt_l, axis=0)),
        saliency_middeep=_saliency_stats(np.concatenate(pch_mid_l, axis=0), np.concatenate(pt_mid_l, axis=0)),
    )


def _run_condition(cond: dict, model, x_cal: torch.Tensor, y_cal: np.ndarray,
                   x_test: torch.Tensor, y_test: np.ndarray,
                   seed: int, device: torch.device, epochs: int = 100, batch_size: int = 16) -> dict:
    run_seed = seed + 950000 + sum(ord(c) * (i + 1) for i, c in enumerate(cond['name'])) % 10000
    random.seed(run_seed)
    np.random.seed(run_seed)
    torch.manual_seed(run_seed)
    torch.cuda.manual_seed(run_seed)

    y_cal_t = torch.as_tensor(y_cal, dtype=torch.long, device=device)
    x_cal_gpu = x_cal.to(device)
    n_cal = len(y_cal)
    gen = torch.Generator().manual_seed(run_seed + 31)

    # Number of optimizer steps per epoch (drop_last=False)
    steps_per_ep = math.ceil(n_cal / batch_size)
    total_steps = epochs * steps_per_ep
    warmup_steps = 1 * steps_per_ep

    if cond['mode'] == 'tasteful':
        bcfg = OFFICIAL_CBRAMOD_BUDGETS[cond['budget']]
        out_dim = 1 if cond['binary_bce'] else 2
        head = OfficialCBraModTASTEFUL(
            out_dim=out_dim, in_channels=22,
            dim_size=bcfg['dim_size'], heads=bcfg['heads'],
            num_prompts=5, depth=12, d_model=200,
            init_values=0.1, dropout=0.1, use_scale=cond['use_scale'],
        ).to(device)
        opt = torch.optim.AdamW(_param_groups(head, cond['wd']), lr=cond['lr'], eps=1e-8)
        capture = CBraModLayerCapture(model)
        params = sum(p.numel() for p in head.parameters())
        ep50_eval = None
        global_step = 0
        try:
            for epoch in range(epochs):
                model.train(bool(cond['backbone_train_drop']))
                head.train(True)
                order = torch.randperm(n_cal, generator=gen)
                for rows in order.split(batch_size):
                    lr = _step_cosine_lr(global_step, total_steps, warmup_steps, cond['lr'], min_lr=1e-5)
                    for group in opt.param_groups:
                        group['lr'] = lr
                    opt.zero_grad(set_to_none=True)
                    with torch.no_grad():
                        model.backbone(x_cal_gpu[rows])
                        feats = capture.take(len(rows))
                    logits, _, _ = head(feats)
                    if cond['binary_bce']:
                        loss = F.binary_cross_entropy_with_logits(logits.squeeze(-1), y_cal_t[rows].float())
                    else:
                        loss = F.cross_entropy(logits, y_cal_t[rows], label_smoothing=float(cond['ls']))
                    loss.backward()
                    opt.step()
                    global_step += 1
                if epoch + 1 == 50:
                    ep50_eval = _eval_tasteful(model, head, capture, x_test, y_test, batch_size, device, cond['binary_bce'])
            ep100_cal = _eval_tasteful(model, head, capture, x_cal, y_cal, batch_size, device, cond['binary_bce'])
            ep100_test = _eval_tasteful(model, head, capture, x_test, y_test, batch_size, device, cond['binary_bce'])
        finally:
            capture.close()
        return dict(
            name=cond['name'],
            params=params,
            ep50_test=ep50_eval['metrics'],
            ep100_cal=ep100_cal['metrics'],
            ep100_test=ep100_test['metrics'],
            cal_saliency=ep100_cal['saliency'],
            test_saliency=ep100_test['saliency'],
            cal_saliency_middeep=ep100_cal['saliency_middeep'],
        )

    # Frozen CBraMod linear probes (flatten 17600->2 or mean200->2)
    in_dim = 22 * 4 * 200 if cond['mode'] == 'lp_flatten' else 200
    head = nn.Linear(in_dim, 2).to(device)
    nn.init.kaiming_normal_(head.weight, mode='fan_out', nonlinearity='relu')
    opt = torch.optim.AdamW(_param_groups(head, cond['wd']), lr=cond['lr'], eps=1e-8)
    params = sum(p.numel() for p in head.parameters())
    global_step = 0
    ep50_metrics = None

    def _eval_lp(x_tensor, y_np):
        model.eval()
        head.eval()
        preds = []
        with torch.no_grad():
            for chunk in x_tensor.split(batch_size):
                h = model.backbone(chunk.to(device))
                feat = h.flatten(1) if cond['mode'] == 'lp_flatten' else h.mean(dim=(1, 2))
                preds.append(head(feat).argmax(-1).cpu())
        return tp.metrics(y_np, torch.cat(preds).numpy())

    for epoch in range(epochs):
        model.train(bool(cond['backbone_train_drop']))
        head.train(True)
        order = torch.randperm(n_cal, generator=gen)
        for rows in order.split(batch_size):
            lr = _step_cosine_lr(global_step, total_steps, warmup_steps, cond['lr'], min_lr=1e-5)
            for group in opt.param_groups:
                group['lr'] = lr
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                h = model.backbone(x_cal_gpu[rows])
                feat = h.flatten(1) if cond['mode'] == 'lp_flatten' else h.mean(dim=(1, 2))
            logits = head(feat)
            loss = F.cross_entropy(logits, y_cal_t[rows], label_smoothing=float(cond['ls']))
            loss.backward()
            opt.step()
            global_step += 1
        if epoch + 1 == 50:
            ep50_metrics = _eval_lp(x_test, y_test)

    return dict(
        name=cond['name'],
        params=params,
        ep50_test=ep50_metrics,
        ep100_cal=_eval_lp(x_cal, y_cal),
        ep100_test=_eval_lp(x_test, y_test),
    )


def run_split(subject: int, seed: int, gpu: int) -> dict:
    out = ROOT / 'splits' / f's{subject}_seed{seed}'
    out.mkdir(parents=True, exist_ok=True)
    done_path = out / 'completion.json'
    eval_path = out / 'evaluation.json'
    if done_path.exists() and eval_path.exists():
        return json.loads(eval_path.read_text())

    device = torch.device(f'cuda:{gpu}')
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    started = time.monotonic()
    protocol = f.load_protocol()
    _, split, cal_uids, test_uids = f.data_for(DATASET, subject, seed, protocol)
    adapter, model = _build_frozen_cbramod(device)
    preps = _prep_variants(adapter, split)

    results = {}
    for cond in CONDITIONS:
        xc, xt = preps[cond['prep']]
        results[cond['name']] = _run_condition(
            cond, model, xc, split['y_cal'], xt, split['y_test'], seed, device,
        )

    doc = dict(
        subject=subject,
        seed=seed,
        n_cal=int(len(split['y_cal'])),
        n_test=int(len(split['y_test'])),
        train_uid_sha256=f.uid_hash(cal_uids),
        test_uid_sha256=f.uid_hash(test_uids),
        wall_seconds=time.monotonic() - started,
        conditions=results,
    )
    f.write_json(eval_path, doc)
    f.write_json(done_path, dict(evaluation_sha256=f.sha(eval_path), subject=subject, seed=seed))
    print(
        f's{subject}_seed{seed} done in {doc["wall_seconds"]:.1f}s | '
        f'off_b2={results["official_div100_b2_d40"]["ep100_test"]["accuracy"]:.1f} '
        f'off_b3={results["official_div100_b3_d80"]["ep100_test"]["accuracy"]:.1f} '
        f'off_b4={results["official_div100_b4_d144"]["ep100_test"]["accuracy"]:.1f} '
        f'sc1_b2={results["adapter_scale1_b2_d40"]["ep100_test"]["accuracy"]:.1f}',
        flush=True,
    )
    return doc


def _seed_subject_mean(rows: dict[tuple[int, int], float]) -> float:
    return float(np.mean([np.mean([rows[(s, z)] for s in SUBJECTS]) for z in SEEDS]))


def _paired_vs(a: dict[tuple[int, int], float], b: dict[tuple[int, int], float]) -> dict:
    diffs = np.array([np.mean([a[(s, z)] - b[(s, z)] for z in SEEDS]) for s in SUBJECTS], dtype=np.float64)
    mean = float(diffs.mean())
    se = float(diffs.std(ddof=1)) / math.sqrt(len(diffs))
    t_crit = float(stats.t.ppf(0.975, df=len(diffs) - 1))
    return dict(
        delta=mean, ci_low=mean - t_crit * se, ci_high=mean + t_crit * se,
        pos=int((diffs > 1e-9).sum()), zero=int((np.abs(diffs) <= 1e-9).sum()), neg=int((diffs < -1e-9).sum()),
    )


def generate_report() -> dict:
    anchor = old.read(old.ROOT / 'frozen.json')
    ft_acc, ft_bacc = {}, {}
    for s in SUBJECTS:
        for z in SEEDS:
            ref = anchor['references'][old.ref_key('cbramod_ifnet', DATASET, s, z)]['ce']['cbramod']
            _, y, pred = old.prediction(ref['path'], 'cbramod')
            m = old.metrics(y, pred)
            ft_acc[(s, z)] = m['accuracy']
            ft_bacc[(s, z)] = m['balanced_accuracy']

    docs = {}
    for s in SUBJECTS:
        for z in SEEDS:
            p = ROOT / 'splits' / f's{s}_seed{z}' / 'evaluation.json'
            if p.exists():
                docs[(s, z)] = json.loads(p.read_text())
    if len(docs) != 27:
        raise RuntimeError(f'Incomplete reproduction: {len(docs)}/27 splits')

    ft_acc_mean = _seed_subject_mean(ft_acc)
    ft_bacc_mean = _seed_subject_mean(ft_bacc)

    md = [
        '# Official `ku-milab/TASTEFUL` CBraMod Reproduction on BNCI2014001 (30/70 Few-Shot)',
        '',
        '27/27 splits complete (`s0..s8 × seeds 666/667/668`, 43 cal / 101 test trials per subject). '
        'Backbone: official pretrained `CBraMod` (`/data1/llx/pre_weight/cbramod.pth`, completely frozen).',
        '',
        '| Condition | Tunable Params | Cal Acc (ep100) | Test Acc (ep50) | Test Acc (ep100) | Test BAcc (ep100) | Δ vs FT CBraMod (75.14%) | W/T/L | Ch Ent | Tm Ent | Core ROI (C3/Cz/C4) | Top-5 Channels |',
        '|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---|',
        f'| **CBraMod Full FT (Reference)** | ~4.9M | — | — | **{ft_acc_mean:.2f}** | **{ft_bacc_mean:.2f}** | 0.00 | — | — | — | — | — |',
    ]

    summary_rows = []
    for cond in CONDITIONS:
        cname = cond['name']
        cal100 = {k: d['conditions'][cname]['ep100_cal']['accuracy'] for k, d in docs.items()}
        tst50 = {k: d['conditions'][cname]['ep50_test']['accuracy'] for k, d in docs.items()}
        tst100 = {k: d['conditions'][cname]['ep100_test']['accuracy'] for k, d in docs.items()}
        bacc100 = {k: d['conditions'][cname]['ep100_test']['balanced_accuracy'] for k, d in docs.items()}
        st = _paired_vs(tst100, ft_acc)
        params = docs[(0, 666)]['conditions'][cname]['params']
        row = dict(
            condition=cname, params=params,
            cal_acc_100=round(_seed_subject_mean(cal100), 4),
            test_acc_50=round(_seed_subject_mean(tst50), 4),
            test_acc_100=round(_seed_subject_mean(tst100), 4),
            test_bacc_100=round(_seed_subject_mean(bacc100), 4),
            delta_vs_ft=round(st['delta'], 4),
            ci_low=round(st['ci_low'], 4),
            ci_high=round(st['ci_high'], 4),
            wtl=f'{st["pos"]}/{st["zero"]}/{st["neg"]}',
        )
        if cond['mode'] == 'tasteful':
            ch_ent = float(np.mean([d['conditions'][cname]['cal_saliency']['ch_ent_ratio'] for d in docs.values()]))
            tm_ent = float(np.mean([d['conditions'][cname]['cal_saliency']['t_ent_ratio'] for d in docs.values()]))
            roi = float(np.mean([d['conditions'][cname]['cal_saliency']['core_roi'] for d in docs.values()]))
            mean_ch = np.mean([d['conditions'][cname]['cal_saliency']['mean_ch'] for d in docs.values()], axis=0)
            top5 = [tp.BNCI14001_CHANNELS[int(i)] for i in np.argsort(-mean_ch)[:5]]
            row.update(ch_ent_ratio=round(ch_ent, 4), tm_ent_ratio=round(tm_ent, 4), core_roi=round(roi, 4))
            sal_str = f'{ch_ent:.3f} | {tm_ent:.3f} | {roi:.3f} | {", ".join(top5)}'
        else:
            sal_str = '— | — | — | —'
        md.append(
            f'| `{cname}` | {params:,} | {row["cal_acc_100"]:.2f} | {row["test_acc_50"]:.2f} | '
            f'**{row["test_acc_100"]:.2f}** | {row["test_bacc_100"]:.2f} | '
            f'{st["delta"]:+.2f} [{st["ci_low"]:+.2f}, {st["ci_high"]:+.2f}] | {row["wtl"]} | {sal_str} |'
        )
        summary_rows.append(row)

    REPORT.mkdir(parents=True, exist_ok=True)
    require_report_output(REPORT / 'report.md').write_text('\n'.join(md) + '\n')
    summary = dict(ft_cbramod_acc=ft_acc_mean, ft_cbramod_bacc=ft_bacc_mean, rows=summary_rows)
    f.write_json(require_report_output(REPORT / 'summary.json'), summary)
    with require_report_output(REPORT / 'summary.csv').open('w', newline='') as handle:
        fields = ['condition', 'params', 'cal_acc_100', 'test_acc_50', 'test_acc_100', 'test_bacc_100',
                  'delta_vs_ft', 'ci_low', 'ci_high', 'wtl', 'ch_ent_ratio', 'tm_ent_ratio', 'core_roi']
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for r in summary_rows:
            writer.writerow(r)
    return summary


def run_queue(workers: int = 2, own_host_cap: int = 8, max_per_gpu: int = 2, poll: float = 10.0) -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    specs = [(s, z) for s in SUBJECTS for z in SEEDS]
    done = {sp for sp in specs if (ROOT / 'splits' / f's{sp[0]}_seed{sp[1]}' / 'completion.json').exists()}
    active: dict[int, dict] = {}
    while len(done) < len(specs) or active:
        for pid, row in list(active.items()):
            proc = row['process']
            if proc.poll() is None:
                continue
            sp = row['spec']
            if proc.returncode != 0 or not (ROOT / 'splits' / f's{sp[0]}_seed{sp[1]}' / 'completion.json').exists():
                raise RuntimeError(f'Worker failed on s{sp[0]}_seed{sp[1]}; rc={proc.returncode}')
            done.add(sp)
            del active[pid]

        active_specs = {row['spec'] for row in active.values()}
        pending = [sp for sp in specs if sp not in done and sp not in active_specs]
        if pending and len(active) < workers:
            with RESOURCE_LOCK.open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                records = snapshot()
                shared_res = shared_reservations()
                shared, choices = allocation(
                    records,
                    {**shared_res, **active},
                    own_host_cap,
                    max_per_gpu=max_per_gpu,
                    min_free_mb=8192,
                    max_util=99.0,
                    own_active_count=len(active),
                    own_workers_limit=workers,
                )
                if choices:
                    sp, sel = pending[0], choices[0]
                    out = ROOT / 'splits' / f's{sp[0]}_seed{sp[1]}'
                    out.mkdir(parents=True, exist_ok=True)
                    cmd = [
                        'nice', '-n', '10', sys.executable, '-u', '-B',
                        '-m', 'experiments.bidir.reproduce_official_tasteful_cbramod',
                        '--worker', '--subject', str(sp[0]), '--seed', str(sp[1]), '--gpu', str(sel['gpu']),
                    ]
                    with (out / 'worker.log').open('a') as stream:
                        proc = subprocess.Popen(
                            cmd, cwd=f.ROOT, env=os.environ.copy(),
                            stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                            start_new_session=True,
                        )
                    token = pid_token(proc.pid)
                    active[proc.pid] = dict(process=proc, spec=sp, gpu=sel['gpu'], pid_token=token)
                    reserve_shared(proc.pid, active[proc.pid], ROOT)
                    print(f'dispatch pid={proc.pid} gpu={sel["gpu"]} s{sp[0]}_seed{sp[1]} ({len(done)}/{len(specs)})', flush=True)
        if len(done) < len(specs) or active:
            time.sleep(poll)
    generate_report()
    print('Official CBraMod-TASTEFUL reproduction complete.', flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--subject', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--gpu', type=int)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--poll-seconds', type=float, default=10.0)
    args = parser.parse_args()
    if args.worker:
        run_split(args.subject, args.seed, args.gpu)
    else:
        run_queue(workers=args.workers, poll=args.poll_seconds)


if __name__ == '__main__':
    main()
