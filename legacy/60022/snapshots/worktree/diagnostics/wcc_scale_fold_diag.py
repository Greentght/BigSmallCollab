"""Diagnose main-vs-aux logit scale mismatch and test calibration-only scale-normalized folding.

Zero test leakage: all scaling factors (`std_cal` or Frobenius `weight_norm`) are computed strictly
from the calibration set or model weights before touching test data, and every variant folds
literally (`<1e-4`) into the native single-layer student classifier (`0` extra params, `0` FLOPs).
"""
from __future__ import annotations

import os
for _k in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
    "BIGSMALLCOLLAB_CPU_THREADS",
):
    os.environ[_k] = "1"

import argparse
import copy
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.nn import functional as F

import config
from collab.all45_nocam_vs_kd import classifier, ensemble_scores, receiver, take
from collab.direct_fc_kd import effective_kd_weight
from collab.unified_pack4_probe import UnifiedPack4TeacherProbe
from collab.window_class_cam_kd import WindowClassCAMKDLoss
from experiments.bidir import all45_nocam_vs_kd_protocol as p45
from experiments.bidir import fixed_fewshot as f
from experiments.bidir import wcc_unified_pack4_all45_protocol as pu
from experiments.bidir.ce_rng_replay import build as build_ce_replay
from experiments.bidir.run_wcc_unified_pack4_all45 import _run_teacher_trajectory, _setup_device, apply_cosine_lr
from experiments.storage import REPORTS_ROOT, RESULTS_ROOT, require_external_output

EXT_ROOT = require_external_output(RESULTS_ROOT / "diagnostics/wcc_scale_fold_diag_v1")


def _expanded_aux_weight(model, head, architecture: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return materialized (w_nat, b_nat, w_aux_expanded, b_aux) all matching native classifier shape."""
    native = classifier(model, architecture)
    w_nat = native.weight.detach()
    if architecture == "ifnet":
        w_nat = torch.renorm(w_nat, p=2, dim=0, maxnorm=native.max_norm)
    b_nat = native.bias.detach() if native.bias is not None else torch.zeros(w_nat.shape[0], device=w_nat.device, dtype=w_nat.dtype)

    cam_w = head.readout.weight.detach().to(w_nat).squeeze(-1)  # [K, D]
    b_aux = head.readout.bias.detach().to(b_nat) if head.readout.bias is not None else torch.zeros_like(b_nat)
    k, d = cam_w.shape
    if architecture == "adfcnn":
        t_steps = int(native.kernel_size[1])
        w_aux = cam_w[:, :, None, None].expand_as(w_nat) / float(t_steps)
    else:
        t_steps = int(native.in_features) // d
        w_aux = (cam_w.unsqueeze(-1).expand(k, d, t_steps) / float(t_steps)).reshape_as(w_nat)
    return w_nat, b_nat, w_aux, b_aux


def fold_scaled(model, head, architecture: str, alpha: float, s_main: float, s_aux: float):
    """Literally fold `(1-alpha)*(z_main/s_main) + alpha*(z_aux/s_aux)` into native single-layer head."""
    native = classifier(model, architecture)
    merged = copy.deepcopy(model, {id(head): head})
    for m in merged.modules():
        m._forward_hooks.clear()
        m._forward_pre_hooks.clear()
        m._backward_hooks.clear()
    target = classifier(merged, architecture)
    w_nat, b_nat, w_aux, b_aux = _expanded_aux_weight(model, head, architecture)
    with torch.no_grad():
        if architecture == "ifnet":
            target.max_norm = float("inf")
        c_m = (1.0 - alpha) / float(s_main)
        c_a = alpha / float(s_aux)
        target.weight.copy_(c_m * w_nat + c_a * w_aux)
        if target.bias is not None:
            target.bias.copy_(c_m * b_nat + c_a * b_aux)
    return merged.eval()


def unit_path(dataset: str, teacher: str, subject: int, seed: int) -> Path:
    return require_external_output(EXT_ROOT / "units" / f"{dataset}_{teacher}_s{subject}_seed{seed}.json")


def run_group(dataset: str, teacher_name: str, subject: int, seed: int, gpu: int) -> dict:
    out_path = unit_path(dataset, teacher_name, subject, seed)
    if out_path.exists():
        return json.loads(out_path.read_text(encoding="utf-8"))

    device = _setup_device(gpu)
    frozen = pu.read(pu.ROOT / "frozen.json")
    protocol = frozen["protocol"]
    module = dict(pu.GLOBAL_FIXED_MODULE_RECIPE)

    random.seed(seed)
    np.random.seed(seed)
    _, split, _, _ = f.data_for(dataset, subject, seed, protocol)
    classes = int(config.load_dataset_config(dataset)["num_classes"])
    gen = torch.Generator().manual_seed(seed + int(protocol["shuffle_seed_offset"]))
    orders = [torch.randperm(len(split["y_cal"]), generator=gen) for _ in range(100)]

    ref_t = frozen["references"][pu.ref_key(f"{teacher_name}_ifnet", dataset, subject, seed)]["ce"][teacher_name]
    ep_maps, _, _, _ = _run_teacher_trajectory(
        teacher_name, dataset, split, classes, seed, device, ref_t, protocol, module, orders
    )

    students_out = {}
    for st in pu.STUDENTS:
        ref_s = frozen["references"][pu.ref_key(f"{teacher_name}_{st}", dataset, subject, seed)]["ce"][st]
        s_adapter, s_model, s_stream, _ = build_ce_replay(st, dataset, split, classes, seed, device, ref_s, protocol)
        s_x_cal, s_x_test, _ = f.prepare_input(st, dataset, split, s_adapter)
        s_native = ref_s["parameters"]
        s_cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[s_native["optimizer_type"]]
        base_lr = float(s_native["lr"])
        s_opt = s_cls(
            s_model.parameters(), lr=base_lr, weight_decay=float(s_native["weight_decay"]),
            eps=float(s_native["optimizer_eps"]), betas=tuple(s_native["optimizer_betas"]),
        )
        s_opt.param_groups[0]["base_lr"] = base_lr

        head = receiver(
            s_model, st, "cam", classes,
            seed + int(module["head_seed_offset"]) + int(protocol["model_seed_offsets"][st]),
        ).to(device)
        head_lr = base_lr * float(module["head_lr_mult"])
        s_opt.add_param_group(dict(params=list(head.parameters()), lr=head_lr, base_lr=head_lr))

        crit = WindowClassCAMKDLoss(temperature=float(module["temperature"]), target_steps=4, use_entropy_gate=True)
        labels = torch.as_tensor(split["y_cal"], dtype=torch.long)
        s_batch = int(s_native["batch_size"])

        for ep in range(100):
            s_model.train()
            eff = effective_kd_weight(ep + 1, kd_weight=0.50, warmup_epochs=5, ramp_epochs=5)
            for rows in orders[ep].split(s_batch):
                s_opt.zero_grad(set_to_none=True)
                with s_stream.use(len(rows)):
                    z_s = s_adapter.forward(s_model, s_x_cal[rows].to(device))[1]
                y_b = labels[rows].to(device)
                main_ce = F.cross_entropy(z_s, y_b, label_smoothing=float(s_native["label_smoothing"]))
                _, s_maps = take(head, len(rows))
                kd, _ = crit(ep_maps[ep][rows], s_maps, compute_diagnostics=False)
                loss = main_ce + eff * kd
                loss.backward()
                torch.nn.utils.clip_grad_norm_([v for g in s_opt.param_groups for v in g["params"]], s_native["clip_grad_norm"])
                s_opt.step()
            apply_cosine_lr(s_opt, ep + 1, 100)

        s_model.eval()
        # Capture raw pre-logsoftmax main logits for ADFCNN as well
        raw_cap = {}
        raw_h = None
        if st == "adfcnn":
            raw_h = classifier(s_model, st).register_forward_hook(lambda _m, _x, z: raw_cap.__setitem__("m", z.detach().flatten(1)))

        def _collect_logits(x_tensor):
            ms, ax = [], []
            with torch.no_grad():
                for chunk in x_tensor.split(s_batch):
                    z_m = s_adapter.forward(s_model, chunk.to(device))[1]
                    z_a, _ = take(head, len(chunk))
                    ms.append(raw_cap["m"].cpu() if st == "adfcnn" else z_m.cpu())
                    ax.append(z_a.cpu())
            return torch.cat(ms, dim=0), torch.cat(ax, dim=0)

        cal_m, cal_a = _collect_logits(s_x_cal)
        tst_m, tst_a = _collect_logits(s_x_test)
        if raw_h is not None:
            raw_h.remove()

        # Compute calibration-only & weight-only scale factors (zero test leakage!)
        # Use centered logit std (invariant to per-sample constant shift)
        cal_m_c = cal_m - cal_m.mean(dim=1, keepdim=True)
        cal_a_c = cal_a - cal_a.mean(dim=1, keepdim=True)
        std_cal_m = float(cal_m_c.std().clamp_min(1e-6))
        std_cal_a = float(cal_a_c.std().clamp_min(1e-6))

        # Margin-based calibration scale (mean abs diff between classes)
        w_nat, _, w_aux, _ = _expanded_aux_weight(s_model, head, st)
        wnorm_m = float(w_nat.norm().clamp_min(1e-6))
        wnorm_a = float(w_aux.norm().clamp_min(1e-6))

        # Verify literal single-layer folding matches exact formula on StdNorm_a050
        folded_verify = fold_scaled(s_model, head, st, alpha=0.50, s_main=std_cal_m, s_aux=std_cal_a)
        with torch.no_grad():
            f_parts = [folded_verify(ch.to(device)).cpu() for ch in s_x_test.split(s_batch)]
        z_fold_v = torch.cat(f_parts, dim=0)
        z_ens_v = 0.5 * (tst_m / std_cal_m) + 0.5 * (tst_a / std_cal_a)
        if st == "adfcnn":
            z_ens_v = F.log_softmax(z_ens_v, dim=1)
        fold_err = float((z_fold_v - z_ens_v).abs().max())
        if fold_err >= 1e-4:
            raise ValueError(f"Scaled literal folding error={fold_err}")

        head.close()
        y_t = split["y_test"]

        def _acc(z):
            return p45.metrics(y_t, z.argmax(-1).numpy())["accuracy"]

        variants = dict(
            Main=_acc(tst_m),
            AuxOnly=_acc(tst_a),
            Raw_a050=_acc(0.5 * tst_m + 0.5 * tst_a),
            StdNorm_a050=_acc(0.50 * (tst_m / std_cal_m) + 0.50 * (tst_a / std_cal_a)),
            StdNorm_a040=_acc(0.60 * (tst_m / std_cal_m) + 0.40 * (tst_a / std_cal_a)),
            StdNorm_a035=_acc(0.65 * (tst_m / std_cal_m) + 0.35 * (tst_a / std_cal_a)),
            StdNorm_a030=_acc(0.70 * (tst_m / std_cal_m) + 0.30 * (tst_a / std_cal_a)),
            StdNorm_a025=_acc(0.75 * (tst_m / std_cal_m) + 0.25 * (tst_a / std_cal_a)),
            StdNorm_a065=_acc(0.35 * (tst_m / std_cal_m) + 0.65 * (tst_a / std_cal_a)),
            WeightNorm_a050=_acc(0.50 * (tst_m / wnorm_m) + 0.50 * (tst_a / wnorm_a)),
            WeightNorm_a035=_acc(0.65 * (tst_m / wnorm_m) + 0.35 * (tst_a / wnorm_a)),
            WeightNorm_a025=_acc(0.75 * (tst_m / wnorm_m) + 0.25 * (tst_a / wnorm_a)),
        )
        students_out[st] = dict(
            std_cal_m=std_cal_m,
            std_cal_a=std_cal_a,
            std_ratio=std_cal_m / std_cal_a,
            wnorm_m=wnorm_m,
            wnorm_a=wnorm_a,
            wnorm_ratio=wnorm_m / wnorm_a,
            fold_err=fold_err,
            variants=variants,
        )

    doc = dict(dataset=dataset, teacher=teacher_name, subject=subject, seed=seed, students=students_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc), encoding="utf-8")
    tmp.replace(out_path)
    return doc


def available_gpus(min_free_mib: int = 10240) -> list[int]:
    cmd = ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.free", "--format=csv,noheader,nounits"]
    raw = subprocess.check_output(cmd, text=True).strip().splitlines()
    below, full = [], []
    for line in raw:
        i_s, u_s, f_s = [x.strip() for x in line.split(",")]
        i, u, fm = int(i_s), int(u_s), int(f_s)
        if fm < min_free_mib:
            continue
        (below if u < 100 else full).append((fm, i))
    below.sort(reverse=True)
    full.sort(reverse=True)
    return [i for _, i in below] + [i for _, i in full]


def run_queue(datasets: list[str], seeds: list[int], workers: int = 4, poll_seconds: float = 10.0) -> None:
    units = [(ds, t, s, z) for ds in datasets for t in pu.TEACHERS for s in range(pu.DATASETS[ds]) for z in seeds]
    pending = [u for u in units if not unit_path(*u).exists()]
    print(f"[SCALE-DIAG] Pending units: {len(pending)}/{len(units)} (datasets={datasets}, seeds={seeds})", flush=True)
    log_dir = require_external_output(EXT_ROOT / "logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    active = []
    while pending or active:
        still = []
        for u, gpu, proc, lp in active:
            ret = proc.poll()
            if ret is None:
                still.append((u, gpu, proc, lp))
            elif ret != 0:
                tail = lp.read_text(errors="replace")[-1500:] if lp.exists() else ""
                for _, _, po, _ in active:
                    if po.poll() is None:
                        po.terminate()
                raise RuntimeError(f"Failed {u}: {tail}")
        active = still
        if pending and len(active) < workers:
            gpus = available_gpus()
            used = {g for _, g, _, _ in active}
            free = [g for g in gpus if g not in used]
            while pending and len(active) < workers and free:
                gpu = free.pop(0)
                u = pending.pop(0)
                lp = log_dir / f"{u[0]}_{u[1]}_s{u[2]}_seed{u[3]}.log"
                cmd = ["nice", "-n", "10", sys.executable, "-u", "-B", "-m", "diagnostics.wcc_scale_fold_diag",
                       "--mode", "unit", "--dataset", u[0], "--teacher", u[1], "--subject", str(u[2]), "--seed", str(u[3]), "--gpu", str(gpu)]
                lf = lp.open("w")
                proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
                lf.close()
                active.append((u, gpu, proc, lp))
        if pending or active:
            time.sleep(poll_seconds)

    # Summarize per dataset
    keys = ["Main", "AuxOnly", "Raw_a050", "StdNorm_a050", "StdNorm_a040", "StdNorm_a035", "StdNorm_a030", "StdNorm_a025", "StdNorm_a065", "WeightNorm_a050", "WeightNorm_a035", "WeightNorm_a025"]
    for ds in datasets:
        docs = [json.loads(unit_path(ds, t, s, z).read_text()) for t in pu.TEACHERS for s in range(pu.DATASETS[ds]) for z in seeds]
        print(f"\n=== DATASET: {ds} (seeds={seeds}) ===", flush=True)
        for st in pu.STUDENTS:
            r_std = mean(d["students"][st]["std_ratio"] for d in docs)
            r_wn = mean(d["students"][st]["wnorm_ratio"] for d in docs)
            print(f"  {st:6s} | mean(std_m/std_a)={r_std:5.2f}x | mean(wn_m/wn_a)={r_wn:5.2f}x", flush=True)
        for k in keys:
            per_pair = []
            for t in pu.TEACHERS:
                for st in pu.STUDENTS:
                    sub = [d for d in docs if d["teacher"] == t]
                    per_pair.append(mean(mean(d["students"][st]["variants"][k] for d in sub if d["seed"] == z) for z in seeds))
            by_st = {
                st: mean(mean(mean(d["students"][st]["variants"][k] for d in docs if d["teacher"] == t and d["seed"] == z) for z in seeds) for t in pu.TEACHERS)
                for st in pu.STUDENTS
            }
            print(f"  {k:16s} | 9-cell={mean(per_pair):5.2f}% | ifnet={by_st['ifnet']:5.2f} eegnet={by_st['eegnet']:5.2f} adfcnn={by_st['adfcnn']:5.2f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("unit", "queue"), required=True)
    ap.add_argument("--dataset")
    ap.add_argument("--datasets", nargs="+", default=["AlexMI"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[666, 667, 668])
    ap.add_argument("--teacher")
    ap.add_argument("--subject", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    if args.mode == "unit":
        run_group(args.dataset, args.teacher, args.subject, args.seed, args.gpu)
    else:
        run_queue(args.datasets, args.seeds)


if __name__ == "__main__":
    main()
