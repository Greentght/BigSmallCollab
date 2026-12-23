"""Fast calibration-only inner-split MI comparison: Shared-W WCC vs Per-Window WCC (pack/pool).

Zero outer-test access: splits ONLY ``cal`` (n=40 -> 30 train / 10 val per subject across
all 9 subjects of BNCI2014001 and BNCI2014004, seed=666). Uses exact frozen MI recipes.
"""
from __future__ import annotations

import os
for _k in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS", "LOKY_MAX_CPU_COUNT", "BIGSMALLCOLLAB_CPU_THREADS",
):
    os.environ[_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedShuffleSplit
import torch
from torch.nn import functional as F

import config
from collab.all45_nocam_vs_kd import fold, receiver, take
from collab.direct_fc_kd import effective_kd_weight, student_objective
from collab.unified_pack4_probe import UnifiedPack4TeacherProbe
from collab.wcc_per_window_head import (
    PerWindowPack4TeacherProbe,
    PerWindowStudentHead,
    fold_per_window_student,
)
from collab.window_class_cam_kd import WindowClassCAMKDLoss
from experiments.bidir import fixed_fewshot as f
from experiments.bidir import wcc_unified_pack4_final_protocol as p
from experiments.bidir.ce_rng_replay import build as build_ce_replay

OUT_DIR = Path("/data1/llx/BigSmallcollab/results/bidir/wcc_perwin_pilot")


def apply_cosine(opt, ep, total=100):
    fac = 0.5 * (1.0 + float(np.cos(np.pi * ep / total)))
    for g in opt.param_groups:
        g["lr"] = float(g["base_lr"]) * fac


def run_teacher(t_name, ds, sub_split, classes, seed, device, ref_t, protocol, perwin: bool):
    t_adapter, t_model, t_stream, _ = build_ce_replay(t_name, ds, sub_split, classes, seed, device, ref_t, protocol)
    x_tr, x_va, _ = f.prepare_input(t_name, ds, sub_split, t_adapter)
    t_nat = ref_t["parameters"]
    cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[t_nat["optimizer_type"]]
    opt = cls(t_model.parameters(), lr=float(t_nat["lr"]), weight_decay=float(t_nat["weight_decay"]),
              eps=float(t_nat["optimizer_eps"]), betas=tuple(t_nat["optimizer_betas"]))
    for g in opt.param_groups:
        g["base_lr"] = float(t_nat["lr"])

    p_seed = seed + 920003 + int(protocol["model_seed_offsets"][t_name])
    in_ch = int(sub_split["x_cal_raw"].shape[1])
    probe = (
        PerWindowPack4TeacherProbe(t_model, t_name, classes, in_ch, p_seed, target_steps=4)
        if perwin
        else UnifiedPack4TeacherProbe(t_model, t_name, classes, in_ch, p_seed, target_steps=4)
    ).to(device)
    p_opt = torch.optim.AdamW(probe.parameters(), lr=3e-4, weight_decay=0.1)
    for g in p_opt.param_groups:
        g["base_lr"] = 3e-4

    y_tr = torch.as_tensor(sub_split["y_cal"], dtype=torch.long)
    gen = torch.Generator().manual_seed(seed + int(protocol["shuffle_seed_offset"]))
    orders = [torch.randperm(len(y_tr), generator=gen) for _ in range(100)]
    bs = int(t_nat["batch_size"])
    maps_series = []
    for ep in range(100):
        t_model.train()
        probe.train()
        ep_maps = torch.empty(len(y_tr), classes, 4)
        for rows in orders[ep].split(bs):
            opt.zero_grad(set_to_none=True)
            with t_stream.use(len(rows)):
                z = t_adapter.forward(t_model, x_tr[rows].to(device))[1]
            pz, pm = probe.take(len(rows))
            ep_maps[rows] = pm.detach().cpu()
            yb = y_tr[rows].to(device)
            F.cross_entropy(z, yb, label_smoothing=float(t_nat["label_smoothing"])).backward()
            torch.nn.utils.clip_grad_norm_(t_model.parameters(), t_nat["clip_grad_norm"])
            opt.step()

            p_opt.zero_grad(set_to_none=True)
            F.cross_entropy(pz, yb).backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
            p_opt.step()
        apply_cosine(opt, ep + 1)
        apply_cosine(p_opt, ep + 1)
        maps_series.append(ep_maps)

    t_model.eval()
    probe.eval()
    tp, pp = [], []
    with torch.no_grad():
        for chunk in x_va.split(bs):
            z = t_adapter.forward(t_model, chunk.to(device))[1]
            pz, _ = probe.take(len(chunk))
            tp.append(z.argmax(-1).cpu())
            pp.append(pz.argmax(-1).cpu())
    probe.close()
    t_acc = 100.0 * accuracy_score(sub_split["y_test"], torch.cat(tp).numpy())
    p_acc = 100.0 * accuracy_score(sub_split["y_test"], torch.cat(pp).numpy())
    return t_acc, p_acc, maps_series, orders


def run_student(s_name, ds, sub_split, classes, seed, device, ref_s, protocol, orders, maps_series, variant, head_lr_mult):
    s_adapter, s_model, s_stream, _ = build_ce_replay(s_name, ds, sub_split, classes, seed, device, ref_s, protocol)
    x_tr, x_va, _ = f.prepare_input(s_name, ds, sub_split, s_adapter)
    s_nat = ref_s["parameters"]
    cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[s_nat["optimizer_type"]]
    opt = cls(s_model.parameters(), lr=float(s_nat["lr"]), weight_decay=float(s_nat["weight_decay"]),
              eps=float(s_nat["optimizer_eps"]), betas=tuple(s_nat["optimizer_betas"]))
    for g in opt.param_groups:
        g["base_lr"] = float(s_nat["lr"])

    head = None
    h_seed = seed + 910007 + int(protocol["model_seed_offsets"][s_name])
    if variant == "shared":
        head = receiver(s_model, s_name, "cam", classes, h_seed).to(device)
    elif variant in ("pack", "pool"):
        head = PerWindowStudentHead(s_model, s_name, classes, h_seed, input_samples=1000, mode=variant, target_steps=4).to(device)
    if head is not None:
        hlr = float(s_nat["lr"]) * head_lr_mult
        opt.add_param_group(dict(params=list(head.parameters()), lr=hlr, base_lr=hlr))

    crit = WindowClassCAMKDLoss(4.0, 4, True)
    y_tr = torch.as_tensor(sub_split["y_cal"], dtype=torch.long)
    bs = int(s_nat["batch_size"])
    for ep in range(100):
        s_model.train()
        eff = effective_kd_weight(ep + 1, 0.5, 5, 5) if variant != "ce" else 0.0
        for rows in orders[ep].split(bs):
            opt.zero_grad(set_to_none=True)
            with s_stream.use(len(rows)):
                z = s_adapter.forward(s_model, x_tr[rows].to(device))[1]
            ce = F.cross_entropy(z, y_tr[rows].to(device), label_smoothing=float(s_nat["label_smoothing"]))
            loss = ce
            if head is not None:
                _, smaps = take(head, len(rows))
                kd, _ = crit(maps_series[ep][rows].to(device), smaps, compute_diagnostics=False)
                loss = student_objective(ce, kd, eff)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([v for g in opt.param_groups for v in g["params"]], s_nat["clip_grad_norm"])
            opt.step()
        apply_cosine(opt, ep + 1)

    s_model.eval()
    folded = None
    if head is not None:
        head.eval()
        folded = fold(s_model, head, s_name, "cam", 0.5) if variant == "shared" else fold_per_window_student(s_model, head, s_name, 0.5)
    preds = []
    with torch.no_grad():
        for chunk in x_va.split(bs):
            xb = chunk.to(device)
            z = folded(xb) if folded is not None else s_adapter.forward(s_model, xb)[1]
            preds.append(z.argmax(-1).cpu())
    if head is not None:
        head.close()
    return 100.0 * accuracy_score(sub_split["y_test"], torch.cat(preds).numpy())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=9)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    frozen = p.read(p.ROOT / "frozen.json")
    protocol = frozen["protocol"]
    seed = 666
    t0 = time.monotonic()

    for ds in ("BNCI2014001", "BNCI2014004"):
        classes = int(config.load_dataset_config(ds)["num_classes"])
        stats, done_subs = {}, []
        print(f"\n=== MI INNER-CAL PILOT: {ds} (s0..s8, 75/25 inner cal split) ===", flush=True)
        for sub in range(0, 9):
            ts = time.monotonic()
            random.seed(seed)
            np.random.seed(seed)
            _, split, _, _ = f.data_for(ds, sub, seed, protocol)
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=seed + sub)
            tr, va = next(sss.split(split["x_cal_raw"], split["y_cal"]))
            sub_split = dict(
                x_cal_raw=split["x_cal_raw"][tr],
                y_cal=split["y_cal"][tr],
                x_test_raw=split["x_cal_raw"][va],
                y_test=split["y_cal"][va],
            )
            # Student CE
            for s in ("ifnet", "eegnet", "adfcnn"):
                ref_s = frozen["references"][p.ref_key(f"cbramod_{s}", ds, sub, seed)]["ce"][s]
                gen = torch.Generator().manual_seed(seed + int(protocol["shuffle_seed_offset"]))
                orders = [torch.randperm(len(sub_split["y_cal"]), generator=gen) for _ in range(100)]
                acc = run_student(s, ds, sub_split, classes, seed, device, ref_s, protocol, orders, None, "ce", 1.0)
                stats.setdefault(("ce", s), []).append(acc)
            for t in ("mirepnet", "cbramod", "neurogpt"):
                ref_t = frozen["references"][p.ref_key(f"{t}_ifnet", ds, sub, seed)]["ce"][t]
                t_sh, p_sh, m_sh, orders = run_teacher(t, ds, sub_split, classes, seed, device, ref_t, protocol, perwin=False)
                t_pw, p_pw, m_pw, _ = run_teacher(t, ds, sub_split, classes, seed, device, ref_t, protocol, perwin=True)
                stats.setdefault((t, "t_ce"), []).append(t_sh)
                stats.setdefault((t, "p_sh"), []).append(p_sh)
                stats.setdefault((t, "p_pw"), []).append(p_pw)
                for s in ("ifnet", "eegnet", "adfcnn"):
                    ref_s = frozen["references"][p.ref_key(f"{t}_{s}", ds, sub, seed)]["ce"][s]
                    sh_mult = 1.0 if (s == "ifnet" and ds == "BNCI2014004") else (10.0 if s == "ifnet" else 20.0)
                    stats.setdefault((t, "shared", s), []).append(
                        run_student(s, ds, sub_split, classes, seed, device, ref_s, protocol, orders, m_sh, "shared", sh_mult)
                    )
                    for tag, var, mult in [("pack_1x", "pack", 1.0), ("pack_5x", "pack", 5.0), ("pool_1x", "pool", 1.0), ("pool_5x", "pool", 5.0)]:
                        stats.setdefault((t, tag, s), []).append(
                            run_student(s, ds, sub_split, classes, seed, device, ref_s, protocol, orders, m_pw, var, mult)
                        )
            done_subs.append(sub)
            print(f"  [DONE {ds} s{sub}] elapsed={time.monotonic()-ts:.1f}s", flush=True)
            sce = float(np.mean([np.mean(stats[("ce", s)]) for s in ("ifnet", "eegnet", "adfcnn")]))
            print(f"[MI SUMMARY {ds} subs={done_subs}] Student CE={sce:.2f}", flush=True)
            out = {"dataset": ds, "subjects": list(done_subs), "student_ce": sce, "rows": {}}
            for t in ("mirepnet", "cbramod", "neurogpt"):
                row = {
                    "t_ce": float(np.mean(stats[(t, "t_ce")])),
                    "p_sh": float(np.mean(stats[(t, "p_sh")])),
                    "p_pw": float(np.mean(stats[(t, "p_pw")])),
                }
                for tag in ("shared", "pack_1x", "pack_5x", "pool_1x", "pool_5x"):
                    row[tag] = float(np.mean([np.mean(stats[(t, tag, s)]) for s in ("ifnet", "eegnet", "adfcnn")]))
                out["rows"][t] = row
                print(
                    f"  {t:8s}: T_CE={row['t_ce']:.2f} p_sh={row['p_sh']:.2f} p_pw={row['p_pw']:.2f} | "
                    f"Shared={row['shared']:.2f} | pack_1x={row['pack_1x']:.2f} pack_5x={row['pack_5x']:.2f} | "
                    f"pool_1x={row['pool_1x']:.2f} pool_5x={row['pool_5x']:.2f}",
                    flush=True,
                )
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            (OUT_DIR / f"summary_mi_{ds}.json").write_text(json.dumps(out, indent=2))
    print(f"\nMI pilot finished in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
