"""Fast calibration-only inner-split pilot for Per-Window Independent WCC (pack vs pool) on P300 & SSVEP.

Zero outer-test access. Uses 4-token slicing (`4tok_zeropad` for P300 CBraMod/LaBraM,
native 4-window for NeuroGPT & SSVEP), class-weighted KD for P300, and per-window
independent weights W_0..W_3 (no cross-window weight sharing). Prints & saves JSON
summary after EVERY subject.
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
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedShuffleSplit
import torch
from torch.nn import functional as F

from collab.all45_nocam_vs_kd import fold, receiver, take
from collab.direct_fc_kd import effective_kd_weight, student_objective
from collab.wcc_class_weighted_kd import (
    ClassWeightedDirectFCKDLoss,
    ClassWeightedWindowClassCAMKDLoss,
)
from collab.wcc_per_window_head import (
    PerWindowPack4TeacherProbe,
    PerWindowStudentHead,
    fold_per_window_student,
)
from experiments.bidir import p300_ssvep_wcc_v4_protocol as p
from experiments.bidir.pilot_p300_ssvep_4tok_cw import build_model, preprocess_mode
from experiments.bidir.run_p300_ssvep_wcc_v4 import ModelRNG, cosine, optimizer

OUT_DIR = Path("/data1/llx/BigSmallcollab/results/bidir/wcc_perwin_pilot")


def make_perwin_probe(model, name, dataset, seed, cfg):
    entry = cfg["datasets"][dataset]
    samples = entry["samples_250"]
    chunks = 2 if samples == 1000 else 1
    tokens = chunks * ((samples // chunks - 25 + 1 - 75) // 15 + 1)
    return PerWindowPack4TeacherProbe(
        model, name, entry["classes"], entry["channels"],
        seed + cfg["model_seed_offsets"][name] + cfg["module"]["probe_head_seed_offset"],
        target_steps=4,
        seq_tokens=tokens if name == "neurogpt" else 4,
    )


def train_teacher(name, dataset, x_tr, y_tr, x_va, y_va, seed, device, cfg):
    entry = cfg["datasets"][dataset]
    model, forward = build_model(name, dataset, seed, device, cfg, n_patch_override=4)
    rng = ModelRNG(seed + cfg["model_seed_offsets"][name] + cfg["model_dropout_seed_offset"], device)
    recipe = cfg["methods"]["teacher_ce"]["models"][name]
    opt = optimizer(model, recipe, cfg)
    y_t = torch.from_numpy(y_tr).long().to(device)
    w_arr = p.class_weights(y_tr, entry["classes"], entry["weighted_ce"])
    weight = torch.as_tensor(w_arr, dtype=torch.float32, device=device) if w_arr is not None else None

    probe = make_perwin_probe(model, name, dataset, seed, cfg).to(device)
    probe_opt = torch.optim.AdamW(probe.parameters(), lr=3e-4, weight_decay=0.1)
    probe_opt.param_groups[0]["base_lr"] = 3e-4

    gen = torch.Generator().manual_seed(seed + cfg["shuffle_seed_offset"])
    trial_series, map_series = [], []
    for epoch in range(cfg["epochs"]):
        model.train()
        probe.train()
        order = torch.randperm(len(y_t), generator=gen)
        trial_ep = torch.empty(len(y_t), entry["classes"])
        map_ep = torch.empty(len(y_t), entry["classes"], 4)
        for rows in order.split(recipe["batch_size"]):
            opt.zero_grad(set_to_none=True)
            with rng.use():
                z = forward(model, x_tr[rows].to(device))
            ce = F.cross_entropy(z, y_t[rows], weight=weight)
            probe_z, probe_maps = probe.take(len(rows))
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
    t_bca = 100.0 * balanced_accuracy_score(y_va, torch.cat(main_preds).numpy().argmax(1))
    p_bca = 100.0 * balanced_accuracy_score(y_va, torch.cat(probe_preds).numpy().argmax(1))
    return t_bca, p_bca, dict(trial=torch.stack(trial_series), maps=torch.stack(map_series))


def train_student(
    name, arm, dataset, x_tr, y_tr, x_va, y_va, seed, device, cfg,
    targets=None, head_lr_mult=1.0, perwin_mode="pack",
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
    head = None
    if arm == "aux_fc":
        head = receiver(
            model, name, "aux", entry["classes"],
            seed + cfg["model_seed_offsets"][name] + cfg["module"]["head_seed_offset"],
        ).to(device)
        opt.add_param_group(dict(params=list(head.parameters()), lr=recipe["lr"], base_lr=recipe["lr"]))
    elif is_wcc:
        head = PerWindowStudentHead(
            model, name, entry["classes"],
            seed + cfg["model_seed_offsets"][name] + cfg["module"]["head_seed_offset"],
            input_samples=entry["samples_250"],
            mode=perwin_mode,
            target_steps=4,
        ).to(device)
        lr = recipe["lr"] * head_lr_mult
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
                sw = weight[y_t[rows]] if weight is not None else None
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
        if is_wcc:
            folded = fold_per_window_student(model, head, name, alpha=0.5)
        else:
            folded = fold(model, head, name, "aux", 0.5)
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
    aux_l = 2.0 * fold_l - main_l if head is not None else main_l
    res = dict(
        fold=100.0 * balanced_accuracy_score(y_va, fold_l.argmax(1)),
        main=100.0 * balanced_accuracy_score(y_va, main_l.argmax(1)),
        aux=100.0 * balanced_accuracy_score(y_va, aux_l.argmax(1)),
    )
    if entry["classes"] == 2:
        res["nt_aux"] = 100.0 * float((aux_l.argmax(1) == 1).mean())
    return res


def print_summary(ds, stats, done_subs):
    sce = float(np.mean([np.mean(stats[("student_ce", s)]) for s in ("ifnet", "eegnet", "adfcnn")]))
    print(
        f"\n[PERWIN SUMMARY {ds} subs={done_subs}] Student CE={sce:.2f} ("
        + ", ".join(f"{s}={np.mean(stats[('student_ce', s)]):.2f}" for s in ("ifnet", "eegnet", "adfcnn"))
        + ")",
        flush=True,
    )
    summary = {"dataset": ds, "subjects": list(done_subs), "student_ce": sce, "rows": {}}
    for t in ("cbramod", "labram", "neurogpt"):
        tb = float(np.mean(stats[(t, "teacher_ce")]))
        pb = float(np.mean(stats[(t, "probe")]))
        dk = float(np.mean([np.mean(stats[(t, "direct", s)]) for s in ("ifnet", "eegnet", "adfcnn")]))
        af = float(np.mean([np.mean(stats[(t, "aux_fc", s)]) for s in ("ifnet", "eegnet", "adfcnn")]))
        row = {"teacher_ce": tb, "probe": pb, "direct": dk, "aux_fc": af}
        parts = [f"T_CE={tb:.2f}", f"T_probe={pb:.2f}", f"Direct={dk:.2f}", f"AuxFC={af:.2f}"]
        for tag in ("pack_1x", "pack_5x", "pool_1x", "pool_5x"):
            all_r = [r for s in ("ifnet", "eegnet", "adfcnn") for r in stats[(t, tag, s)]]
            fm = float(np.mean([r["fold"] for r in all_r]))
            mm = float(np.mean([r["main"] for r in all_r]))
            am = float(np.mean([r["aux"] for r in all_r]))
            row[tag] = {"fold": fm, "main": mm, "aux": am}
            extra = f",NTa={np.mean([r['nt_aux'] for r in all_r]):.0f}%" if "nt_aux" in all_r[0] else ""
            parts.append(f"{tag}:fold={fm:.2f}(main={mm:.2f},aux={am:.2f}{extra})")
        print(f"  {t:8s}: " + " | ".join(parts), flush=True)
        summary["rows"][t] = row
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"summary_{ds}.json").write_text(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--dataset", choices=("BNCI2014008", "BNCI2014009", "Nakanishi2015"), required=True)
    parser.add_argument("--subjects", type=int, nargs="+", default=[1, 2, 3, 4])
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
    ds = args.dataset
    seed = 666
    stats, done_subs = {}, []
    t0 = time.monotonic()
    print(f"\n=== PER-WINDOW INDEPENDENT WCC PILOT: {ds} subjects={args.subjects} ===", flush=True)
    for sub in args.subjects:
        ts = time.monotonic()
        _, split = p.load_split(dict(dataset=ds, subject=sub, seed=seed), cfg)
        x_raw, y_all = split["x_cal"], split["y_cal"]
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=seed + sub)
        tr_idx, va_idx = next(sss.split(x_raw, y_all))
        y_tr, y_va = y_all[tr_idx], y_all[va_idx]
        s_x = {
            s: (preprocess_mode(x_raw[tr_idx], s, ds, cfg, "4tok_zeropad"),
                preprocess_mode(x_raw[va_idx], s, ds, cfg, "4tok_zeropad"))
            for s in ("ifnet", "eegnet", "adfcnn")
        }
        for s in ("ifnet", "eegnet", "adfcnn"):
            r = train_student(s, "student_ce", ds, s_x[s][0], y_tr, s_x[s][1], y_va, seed, device, cfg)
            stats.setdefault(("student_ce", s), []).append(r["fold"])
        for t in ("cbramod", "labram", "neurogpt"):
            xt_tr = preprocess_mode(x_raw[tr_idx], t, ds, cfg, "4tok_zeropad")
            xt_va = preprocess_mode(x_raw[va_idx], t, ds, cfg, "4tok_zeropad")
            t_bca, p_bca, targets = train_teacher(t, ds, xt_tr, y_tr, xt_va, y_va, seed, device, cfg)
            stats.setdefault((t, "teacher_ce"), []).append(t_bca)
            stats.setdefault((t, "probe"), []).append(p_bca)
            for s in ("ifnet", "eegnet", "adfcnn"):
                r_dk = train_student(s, "direct_fc", ds, s_x[s][0], y_tr, s_x[s][1], y_va, seed, device, cfg, targets=targets)
                stats.setdefault((t, "direct", s), []).append(r_dk["fold"])
                r_af = train_student(s, "aux_fc", ds, s_x[s][0], y_tr, s_x[s][1], y_va, seed, device, cfg, targets=targets)
                stats.setdefault((t, "aux_fc", s), []).append(r_af["fold"])
                for tag, mode, mult in [
                    ("pack_1x", "pack", 1.0),
                    ("pack_5x", "pack", 5.0),
                    ("pool_1x", "pool", 1.0),
                    ("pool_5x", "pool", 5.0),
                ]:
                    r_w = train_student(s, "wcc", ds, s_x[s][0], y_tr, s_x[s][1], y_va, seed, device, cfg, targets=targets, head_lr_mult=mult, perwin_mode=mode)
                    stats.setdefault((t, tag, s), []).append(r_w)
        done_subs.append(sub)
        print(f"  [DONE {ds} s{sub}] elapsed={time.monotonic() - ts:.1f}s", flush=True)
        print_summary(ds, stats, done_subs)
    print(f"\n[{ds}] Per-window pilot finished in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
