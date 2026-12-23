"""Fast calibration-only inner-split diagnostic pilot for P300 (4-token + CW-KD) and SSVEP.

Strictly zero outer-test access: splits ONLY ``cal`` with a deterministic stratified
75/25 inner split per subject. Prints and saves JSON summary after EVERY subject.
"""
from __future__ import annotations

import os

THREAD_KEYS = (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS", "LOKY_MAX_CPU_COUNT", "BIGSMALLCOLLAB_CPU_THREADS",
)
for _k in THREAD_KEYS:
    os.environ[_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedShuffleSplit
import torch
from torch.nn import functional as F

from collab.all45_nocam_vs_kd import fold, receiver, take
from collab.direct_fc_kd import effective_kd_weight, student_objective
from collab.unified_pack4_probe import UnifiedPack4TeacherProbe
from collab.wcc_class_weighted_kd import (
    ClassWeightedDirectFCKDLoss,
    ClassWeightedWindowClassCAMKDLoss,
)
from experiments.bidir import p300_ssvep_wcc_v4_protocol as p
from experiments.bidir.run_p300_ssvep_wcc_v4 import ModelRNG, cosine, optimizer, seeded

OUT_DIR = Path("/data1/llx/BigSmallcollab/results/bidir/p300_ssvep_4tok_cw_pilot")


def preprocess_mode(raw, model, dataset, cfg, p300_4tok_mode="4tok_resample"):
    entry = cfg["datasets"][dataset]
    fs = 200 if model in ("cbramod", "labram") else 250
    length = entry["samples_250"] * fs // 250
    x = resample_poly(np.asarray(raw, dtype=np.float64), fs, 256, axis=-1)[..., :length]
    if x.shape[-1] != length:
        raise ValueError("Source too short")
    bands = None
    if model in p.STUDENTS:
        bands = (
            [(.5, 8), (8, 24)] if entry["classes"] == 2 else [(4, 16), (16, 40)]
        ) if model == "ifnet" else (
            [(.5, 24)] if entry["classes"] == 2 else [(4, 40)]
        )
    elif entry["classes"] == 2:
        bands = [(.5, 40)]
    if bands:
        order = 5 if model == "ifnet" else 4
        x = np.concatenate(
            [sosfiltfilt(butter(order, b, fs=fs, btype="bandpass", output="sos"), x, axis=-1) for b in bands],
            axis=1,
        )
    if model == "cbramod":
        x = (x - x.mean(axis=1, keepdims=True)) / 100.0
    elif model == "labram":
        x = x / 100.0
    elif model == "neurogpt":
        x = (x - x.mean(axis=-1, keepdims=True)) / np.maximum(x.std(axis=-1, keepdims=True), 1e-6)

    t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
    if fs == 200:
        if entry["classes"] == 2:
            if p300_4tok_mode == "1tok_ref":
                if length == 160:
                    t = F.pad(t, (0, 40))
                t = t.reshape(len(t), t.shape[1], 1, 200)
            elif p300_4tok_mode == "4tok_resample":
                t = F.interpolate(t, size=800, mode="linear", align_corners=False)
                t = t.reshape(len(t), t.shape[1], 4, 200)
            elif p300_4tok_mode == "4tok_zeropad":
                q = length // 4
                t = t.reshape(len(t), t.shape[1], 4, q)
                t = F.pad(t, (0, 200 - q))
            else:
                raise ValueError(p300_4tok_mode)
        else:
            t = t.reshape(len(t), t.shape[1], 4, 200)
    return t


def build_model(name, dataset, seed, device, cfg, n_patch_override=None):
    entry = cfg["datasets"][dataset]
    channels, classes, samples = entry["channels"], entry["classes"], entry["samples_250"]
    arch = cfg["architecture"][name]
    n_patch = (4 if classes == 12 else 1) if n_patch_override is None else n_patch_override
    with seeded(seed + cfg["model_seed_offsets"][name], device):
        if name == "cbramod":
            from models.cbramod.adapter import _CBraModModel
            model = _CBraModModel(
                classes, channels, n_patch=n_patch,
                dropout=arch["dropout"], feature_head=arch["feature_head"],
                pretrain=p.config.weight_path(name),
            ).to(device)
            forward = lambda m, x: m(x)[1]
        elif name == "labram":
            from models.labram.adapter import LaBraMAdapter
            adapter = LaBraMAdapter(
                device=device, dataset_name=dataset, **arch, patch_num=n_patch,
            )
            model = adapter.build(classes)
            forward = lambda m, x: adapter.forward(m, x)[1]
        elif name == "neurogpt":
            from models.neurogpt.adapter import NeuroGPTAdapter
            adapter = NeuroGPTAdapter(
                device=device, input_channels=channels, samples=samples,
                head_dropout=arch["head_dropout"],
            )
            model = adapter.build(classes)
            forward = lambda m, x: m(x)[1]
        elif name == "ifnet":
            from models.ifnet.ifnet import IFNet
            model = IFNet(
                channels, samples, classes, use_filter_bank=True,
                patch_size=arch["ssvep_patch_size"] if classes == 12 else arch["erp_patch_size"],
            ).to(device)
            forward = lambda m, x: m(x)
        elif name == "eegnet":
            from models.eegnet.residual_eegnet import ResidualEEGNet
            model = ResidualEEGNet(channels, samples, classes).to(device)
            forward = lambda m, x: m(x)
        elif name == "adfcnn":
            from models.adfcnn.adfcnn import ADFCNN_Net
            model = ADFCNN_Net(channels, samples, classes).to(device)
            forward = lambda m, x: m(x)
        else:
            raise ValueError(name)
    return model, forward


def make_probe_model(model, name, dataset, seed, cfg):
    entry = cfg["datasets"][dataset]
    samples = entry["samples_250"]
    chunks = 2 if samples == 1000 else 1
    tokens = chunks * ((samples // chunks - 25 + 1 - 75) // 15 + 1)
    return UnifiedPack4TeacherProbe(
        model, name, entry["classes"], entry["channels"],
        seed + cfg["model_seed_offsets"][name] + cfg["module"]["probe_head_seed_offset"],
        seq_tokens=tokens if name == "neurogpt" else None,
    )


def train_teacher_inner(
    name, dataset, x_tr, y_tr, x_va, y_va, seed, device, cfg,
    n_patch=4, probe_lr=3e-4, probe_wd=0.1,
):
    entry = cfg["datasets"][dataset]
    model, forward = build_model(name, dataset, seed, device, cfg, n_patch_override=n_patch)
    rng = ModelRNG(seed + cfg["model_seed_offsets"][name] + cfg["model_dropout_seed_offset"], device)
    recipe = cfg["methods"]["teacher_ce"]["models"][name]
    opt = optimizer(model, recipe, cfg)
    y_t = torch.from_numpy(y_tr).long().to(device)
    w_arr = p.class_weights(y_tr, entry["classes"], entry["weighted_ce"])
    weight = torch.as_tensor(w_arr, dtype=torch.float32, device=device) if w_arr is not None else None

    probe = make_probe_model(model, name, dataset, seed, cfg).to(device)
    probe_opt = torch.optim.AdamW(probe.parameters(), lr=probe_lr, weight_decay=probe_wd)
    probe_opt.param_groups[0]["base_lr"] = probe_lr

    gen = torch.Generator().manual_seed(seed + cfg["shuffle_seed_offset"])
    trial_series, map_series = [], []
    for epoch in range(cfg["epochs"]):
        model.train()
        probe.train()
        order = torch.randperm(len(y_t), generator=gen)
        trial_ep = torch.empty(len(y_t), entry["classes"])
        map_ep = None
        for rows in order.split(recipe["batch_size"]):
            opt.zero_grad(set_to_none=True)
            with rng.use():
                z = forward(model, x_tr[rows].to(device))
            ce = F.cross_entropy(z, y_t[rows], weight=weight)
            probe_z, probe_maps = probe.take(len(rows))
            if map_ep is None:
                map_ep = torch.empty(len(y_t), probe_maps.shape[1], probe_maps.shape[2])
            map_ep[rows] = probe_maps.detach().cpu()
            trial_ep[rows] = z.detach().cpu()
            ce.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_grad_norm"])
            opt.step()

            probe_opt.zero_grad(set_to_none=True)
            F.cross_entropy(probe_z, y_t[rows], weight=weight).backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(), cfg["module"]["probe_clip"])
            probe_opt.step()
        cosine(opt, epoch + 1, cfg["epochs"])
        cosine(probe_opt, epoch + 1, cfg["epochs"])
        trial_series.append(trial_ep)
        map_series.append(map_ep)

    model.eval()
    probe.eval()
    main_preds, probe_preds = [], []
    with torch.no_grad():
        for chunk in x_va.split(recipe["batch_size"]):
            z = forward(model, chunk.to(device))
            pz, _ = probe.take(len(chunk))
            main_preds.append(z.cpu())
            probe_preds.append(pz.cpu())
    probe.close()
    main_z = torch.cat(main_preds).numpy()
    probe_z = torch.cat(probe_preds).numpy()
    t_bca = 100.0 * balanced_accuracy_score(y_va, main_z.argmax(1))
    p_bca = 100.0 * balanced_accuracy_score(y_va, probe_z.argmax(1))
    targets = dict(trial=torch.stack(trial_series), maps=torch.stack(map_series))
    return t_bca, p_bca, targets


def train_student_inner(
    name, arm, dataset, x_tr, y_tr, x_va, y_va, seed, device, cfg,
    targets=None, head_lr_mult=1.0, use_cw_kd=True,
):
    entry = cfg["datasets"][dataset]
    model, forward = build_model(name, dataset, seed, device, cfg)
    rng = ModelRNG(seed + cfg["model_seed_offsets"][name] + cfg["model_dropout_seed_offset"], device)
    recipe = cfg["methods"]["student_ce"]["models"][name]
    opt = optimizer(model, recipe, cfg)
    y_t = torch.from_numpy(y_tr).long().to(device)
    w_arr = p.class_weights(y_tr, entry["classes"], entry["weighted_ce"])
    weight = torch.as_tensor(w_arr, dtype=torch.float32, device=device) if w_arr is not None else None

    is_wcc = arm == "wcc"
    kind = "cam" if is_wcc else "aux"
    head = None
    if arm in ("aux_fc", "wcc"):
        head = receiver(
            model, name, kind, entry["classes"],
            seed + cfg["model_seed_offsets"][name] + cfg["module"]["head_seed_offset"],
        ).to(device)
        lr = recipe["lr"] * (head_lr_mult if is_wcc else 1.0)
        opt.add_param_group(dict(params=list(head.parameters()), lr=lr, base_lr=lr))

    crit = (
        ClassWeightedWindowClassCAMKDLoss(4.0, 4, True)
        if is_wcc
        else ClassWeightedDirectFCKDLoss(4.0, True)
    )
    gen = torch.Generator().manual_seed(seed + cfg["shuffle_seed_offset"])
    for epoch in range(cfg["epochs"]):
        model.train()
        order = torch.randperm(len(y_t), generator=gen)
        eff = effective_kd_weight(epoch + 1, 0.5, 5, 5) if arm != "student_ce" else 0.0
        for rows in order.split(recipe["batch_size"]):
            opt.zero_grad(set_to_none=True)
            with rng.use():
                z = forward(model, x_tr[rows].to(device))
            ce = F.cross_entropy(z, y_t[rows], weight=weight)
            aux = maps = None
            if head is not None:
                aux, maps = take(head, len(rows))
            loss = ce
            if targets is not None and arm != "student_ce":
                sw = weight[y_t[rows]] if (use_cw_kd and weight is not None) else None
                if is_wcc:
                    kd, _ = crit(targets["maps"][epoch, rows].to(device), maps, compute_diagnostics=False, sample_weight=sw)
                else:
                    kd, _ = crit(z if aux is None else aux, targets["trial"][epoch, rows].to(device), sample_weight=sw)
                loss = student_objective(ce, kd, eff)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([v for g in opt.param_groups for v in g["params"]], cfg["clip_grad_norm"])
            opt.step()
        cosine(opt, epoch + 1, cfg["epochs"])

    model.eval()
    folded = None
    if head is not None:
        head.eval()
        folded = fold(model, head, name, kind, 0.5)
    main_parts, fold_parts = [], []
    with torch.no_grad():
        for chunk in x_va.split(recipe["batch_size"]):
            xb = chunk.to(device)
            z = forward(model, xb)
            main_parts.append(z.cpu())
            fold_parts.append(forward(folded, xb).cpu() if folded is not None else z.cpu())
    if head is not None:
        head.close()
    main_l = torch.cat(main_parts).numpy()
    fold_l = torch.cat(fold_parts).numpy()
    cam_l = 2.0 * fold_l - main_l if head is not None else main_l
    res = dict(
        fold=100.0 * balanced_accuracy_score(y_va, fold_l.argmax(1)),
        main=100.0 * balanced_accuracy_score(y_va, main_l.argmax(1)),
        cam=100.0 * balanced_accuracy_score(y_va, cam_l.argmax(1)),
    )
    if entry["classes"] == 2:
        res["nt_fold"] = 100.0 * float((fold_l.argmax(1) == 1).mean())
        res["nt_cam"] = 100.0 * float((cam_l.argmax(1) == 1).mean())
    return res


def print_p300_summary(ds, stats, done_subs):
    sce = float(np.mean([np.mean(stats[("student_ce", s)]) for s in ("ifnet", "eegnet", "adfcnn")]))
    print(f"\n[SUMMARY {ds} after subs={done_subs}] Student CE avg={sce:.2f} (" + ", ".join(f"{s}={np.mean(stats[('student_ce', s)]):.2f}" for s in ("ifnet", "eegnet", "adfcnn")) + ")", flush=True)
    summary = {"dataset": ds, "subjects": list(done_subs), "student_ce": sce, "rows": {}}
    for mode in ("4tok_resample", "4tok_zeropad", "1tok_ref"):
        print(f"  [mode={mode}]", flush=True)
        for t in ("cbramod", "labram", "neurogpt"):
            if (mode, t, "teacher_ce") not in stats:
                continue
            tb = float(np.mean(stats[(mode, t, "teacher_ce")]))
            pb = float(np.mean(stats[(mode, t, "probe")]))
            dk = float(np.mean([np.mean(stats[(mode, t, "direct_cw", s)]) for s in ("ifnet", "eegnet", "adfcnn")]))
            af = float(np.mean([np.mean(stats[(mode, t, "aux_cw", s)]) for s in ("ifnet", "eegnet", "adfcnn")]))
            row = {"teacher_ce": tb, "probe": pb, "direct_cw": dk, "aux_cw": af}
            parts = [f"T_CE={tb:.2f}", f"T_probe={pb:.2f}", f"DirectCW={dk:.2f}", f"AuxCW={af:.2f}"]
            for tag in ("wcc_nocw_v4", "wcc_cw_v4", "wcc_cw_1x"):
                if (mode, t, tag, "ifnet") not in stats:
                    continue
                all_r = [r for s in ("ifnet", "eegnet", "adfcnn") for r in stats[(mode, t, tag, s)]]
                fm = float(np.mean([r["fold"] for r in all_r]))
                mm = float(np.mean([r["main"] for r in all_r]))
                cm = float(np.mean([r["cam"] for r in all_r]))
                ntc = float(np.mean([r["nt_cam"] for r in all_r]))
                row[tag] = {"fold": fm, "main": mm, "cam": cm, "nt_cam": ntc}
                parts.append(f"{tag}:fold={fm:.2f}(main={mm:.2f},cam={cm:.2f},NTc={ntc:.0f}%)")
            print(f"    {t:8s}: " + " | ".join(parts), flush=True)
            summary["rows"][f"{mode}:{t}"] = row
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"summary_{ds}.json").write_text(json.dumps(summary, indent=2))


def run_p300_dataset(ds, device, cfg, subjects=(1, 2, 3), seed=666):
    print(f"\n=== P300 INNER-CAL PILOT: {ds} subjects={subjects} ===", flush=True)
    stats, done_subs = {}, []
    for sub in subjects:
        t_sub = time.monotonic()
        _, split = p.load_split(dict(dataset=ds, subject=sub, seed=seed), cfg)
        x_raw, y_all = split["x_cal"], split["y_cal"]
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=seed + sub)
        tr_idx, va_idx = next(sss.split(x_raw, y_all))
        y_tr, y_va = y_all[tr_idx], y_all[va_idx]
        s_x = {
            s: (preprocess_mode(x_raw[tr_idx], s, ds, cfg), preprocess_mode(x_raw[va_idx], s, ds, cfg))
            for s in ("ifnet", "eegnet", "adfcnn")
        }
        for s in ("ifnet", "eegnet", "adfcnn"):
            r = train_student_inner(s, "student_ce", ds, s_x[s][0], y_tr, s_x[s][1], y_va, seed, device, cfg)
            stats.setdefault(("student_ce", s), []).append(r["fold"])
        for mode in ("4tok_resample", "4tok_zeropad", "1tok_ref"):
            n_patch = 1 if mode == "1tok_ref" else 4
            for t in ("cbramod", "labram", "neurogpt"):
                if t == "neurogpt" and mode != "4tok_resample":
                    continue
                xt_tr = preprocess_mode(x_raw[tr_idx], t, ds, cfg, mode)
                xt_va = preprocess_mode(x_raw[va_idx], t, ds, cfg, mode)
                t_bca, p_bca, targets = train_teacher_inner(
                    t, ds, xt_tr, y_tr, xt_va, y_va, seed, device, cfg, n_patch=n_patch
                )
                stats.setdefault((mode, t, "teacher_ce"), []).append(t_bca)
                stats.setdefault((mode, t, "probe"), []).append(p_bca)
                for s in ("ifnet", "eegnet", "adfcnn"):
                    r_dk = train_student_inner(s, "direct_fc", ds, s_x[s][0], y_tr, s_x[s][1], y_va, seed, device, cfg, targets=targets, use_cw_kd=True)
                    stats.setdefault((mode, t, "direct_cw", s), []).append(r_dk["fold"])
                    r_af = train_student_inner(s, "aux_fc", ds, s_x[s][0], y_tr, s_x[s][1], y_va, seed, device, cfg, targets=targets, use_cw_kd=True)
                    stats.setdefault((mode, t, "aux_cw", s), []).append(r_af["fold"])
                    v4_m = cfg["student_head_lr_mult"][s]
                    configs = [("wcc_cw_v4", v4_m, True), ("wcc_cw_1x", 1.0, True)]
                    if mode == "4tok_resample":
                        configs.insert(0, ("wcc_nocw_v4", v4_m, False))
                    for tag, mult, cw_flag in configs:
                        r_w = train_student_inner(s, "wcc", ds, s_x[s][0], y_tr, s_x[s][1], y_va, seed, device, cfg, targets=targets, head_lr_mult=mult, use_cw_kd=cw_flag)
                        stats.setdefault((mode, t, tag, s), []).append(r_w)
        done_subs.append(sub)
        print(f"  [DONE {ds} s{sub}] elapsed={time.monotonic() - t_sub:.1f}s (n_tr={len(y_tr)}, n_va={len(y_va)})", flush=True)
        print_p300_summary(ds, stats, done_subs)


def print_ssvep_summary(ds, stats, done_subs):
    sce = float(np.mean([np.mean(stats[("student_ce", s)]) for s in ("ifnet", "eegnet", "adfcnn")]))
    print(f"\n[SUMMARY {ds} after subs={done_subs}] Student CE avg={sce:.2f} (" + ", ".join(f"{s}={np.mean(stats[('student_ce', s)]):.2f}" for s in ("ifnet", "eegnet", "adfcnn")) + ")", flush=True)
    summary = {"dataset": ds, "subjects": list(done_subs), "student_ce": sce, "rows": {}}
    for t in ("cbramod", "labram", "neurogpt"):
        dk = float(np.mean([np.mean(stats[(t, "direct", s)]) for s in ("ifnet", "eegnet", "adfcnn")]))
        af = float(np.mean([np.mean(stats[(t, "aux", s)]) for s in ("ifnet", "eegnet", "adfcnn")]))
        for plr in (3e-4, 3e-3):
            tb = float(np.mean(stats[(t, plr, "teacher_ce")]))
            pb = float(np.mean(stats[(t, plr, "probe")]))
            row = {"teacher_ce": tb, "probe": pb, "direct": dk, "aux": af}
            parts = [f"T_CE={tb:.2f}", f"T_probe={pb:.2f}", f"Direct={dk:.2f}", f"Aux={af:.2f}"]
            for tag in ("v4", "1x", "10x"):
                all_r = [r for s in ("ifnet", "eegnet", "adfcnn") for r in stats[(t, plr, tag, s)]]
                fm = float(np.mean([r["fold"] for r in all_r]))
                mm = float(np.mean([r["main"] for r in all_r]))
                cm = float(np.mean([r["cam"] for r in all_r]))
                row[tag] = {"fold": fm, "main": mm, "cam": cm}
                parts.append(f"{tag}:fold={fm:.2f}(main={mm:.2f},cam={cm:.2f})")
            print(f"  {t:8s} plr={plr:g}: " + " | ".join(parts), flush=True)
            summary["rows"][f"{t}:plr={plr:g}"] = row
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"summary_{ds}.json").write_text(json.dumps(summary, indent=2))


def run_ssvep_dataset(device, cfg, subjects=(1, 2, 3), seed=666):
    ds = "Nakanishi2015"
    print(f"\n=== SSVEP INNER-CAL PILOT: {ds} subjects={subjects} ===", flush=True)
    stats, done_subs = {}, []
    for sub in subjects:
        t_sub = time.monotonic()
        _, split = p.load_split(dict(dataset=ds, subject=sub, seed=seed), cfg)
        x_raw, y_all = split["x_cal"], split["y_cal"]
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=seed + sub)
        tr_idx, va_idx = next(sss.split(x_raw, y_all))
        y_tr, y_va = y_all[tr_idx], y_all[va_idx]
        s_x = {
            s: (preprocess_mode(x_raw[tr_idx], s, ds, cfg), preprocess_mode(x_raw[va_idx], s, ds, cfg))
            for s in ("ifnet", "eegnet", "adfcnn")
        }
        for s in ("ifnet", "eegnet", "adfcnn"):
            r = train_student_inner(s, "student_ce", ds, s_x[s][0], y_tr, s_x[s][1], y_va, seed, device, cfg)
            stats.setdefault(("student_ce", s), []).append(r["fold"])
        for t in ("cbramod", "labram", "neurogpt"):
            xt_tr = preprocess_mode(x_raw[tr_idx], t, ds, cfg)
            xt_va = preprocess_mode(x_raw[va_idx], t, ds, cfg)
            for plr in (3e-4, 3e-3):
                t_bca, p_bca, targets = train_teacher_inner(
                    t, ds, xt_tr, y_tr, xt_va, y_va, seed, device, cfg, n_patch=4, probe_lr=plr, probe_wd=0.1
                )
                stats.setdefault((t, plr, "teacher_ce"), []).append(t_bca)
                stats.setdefault((t, plr, "probe"), []).append(p_bca)
                for s in ("ifnet", "eegnet", "adfcnn"):
                    if plr == 3e-4:
                        r_dk = train_student_inner(s, "direct_fc", ds, s_x[s][0], y_tr, s_x[s][1], y_va, seed, device, cfg, targets=targets, use_cw_kd=False)
                        stats.setdefault((t, "direct", s), []).append(r_dk["fold"])
                        r_af = train_student_inner(s, "aux_fc", ds, s_x[s][0], y_tr, s_x[s][1], y_va, seed, device, cfg, targets=targets, use_cw_kd=False)
                        stats.setdefault((t, "aux", s), []).append(r_af["fold"])
                    for tag, mult in [("v4", cfg["student_head_lr_mult"][s]), ("1x", 1.0), ("10x", 10.0)]:
                        r_w = train_student_inner(s, "wcc", ds, s_x[s][0], y_tr, s_x[s][1], y_va, seed, device, cfg, targets=targets, head_lr_mult=mult, use_cw_kd=False)
                        stats.setdefault((t, plr, tag, s), []).append(r_w)
        done_subs.append(sub)
        print(f"  [DONE {ds} s{sub}] elapsed={time.monotonic() - t_sub:.1f}s", flush=True)
        print_ssvep_summary(ds, stats, done_subs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--dataset", choices=("BNCI2014008", "BNCI2014009", "Nakanishi2015"), required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg = p.settings()
    t0 = time.monotonic()
    if args.dataset == "Nakanishi2015":
        run_ssvep_dataset(device, cfg)
    else:
        run_p300_dataset(args.dataset, device, cfg)
    print(f"\n[{args.dataset}] Pilot finished in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
