"""Test principled step-budget normalization (`scale = max(1, 4 / steps_per_epoch)`) on AlexMI.

Because AlexMI has only N_cal=12 trials (< batch_size 16/32), every epoch has only 1 optimizer step
(100 total steps vs 300-1100 on all other datasets). This tests restoring WCC linear heads' effective
step budget (probe_lr and/or head_lr) while keeping native teacher/student CE recipes 100% frozen,
aux_ce_weight=0.0, kd_weight=0.50, and exact `<1e-4` zero-overhead single-head folding at alpha=0.50.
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
from collab.all45_nocam_vs_kd import classifier, ensemble_scores, fold, receiver, take
from collab.direct_fc_kd import effective_kd_weight
from collab.window_class_cam_kd import WindowClassCAMKDLoss
from diagnostics.wcc_scale_fold_diag import _expanded_aux_weight, available_gpus
from experiments.bidir import all45_nocam_vs_kd_protocol as p45
from experiments.bidir import fixed_fewshot as f
from experiments.bidir import wcc_unified_pack4_all45_protocol as pu
from experiments.bidir.ce_rng_replay import build as build_ce_replay
from experiments.bidir.run_wcc_unified_pack4_all45 import _run_teacher_trajectory, _setup_device, apply_cosine_lr
from experiments.storage import RESULTS_ROOT, require_external_output

DATASET = "AlexMI"
SEEDS = (666, 667, 668)
EXT_ROOT = require_external_output(RESULTS_ROOT / "diagnostics/wcc_alexmi_stepbudget_v1")

ARMS = (
    dict(name="HeadStep4x", head_scale=4.0, probe_scale=1.0),
    dict(name="BothStep4x", head_scale=4.0, probe_scale=4.0),
    dict(name="Head2x_Probe4x", head_scale=2.0, probe_scale=4.0),
)


def unit_path(teacher: str, subject: int, seed: int) -> Path:
    return require_external_output(EXT_ROOT / "units" / f"{teacher}_s{subject}_seed{seed}.json")


def run_unit(teacher_name: str, subject: int, seed: int, gpu: int) -> dict:
    out_path = unit_path(teacher_name, subject, seed)
    if out_path.exists():
        return json.loads(out_path.read_text(encoding="utf-8"))

    device = _setup_device(gpu)
    frozen = pu.read(pu.ROOT / "frozen.json")
    protocol = frozen["protocol"]
    base_mod = dict(pu.GLOBAL_FIXED_MODULE_RECIPE)

    random.seed(seed)
    np.random.seed(seed)
    _, split, _, _ = f.data_for(DATASET, subject, seed, protocol)
    classes = int(config.load_dataset_config(DATASET)["num_classes"])
    n_cal = len(split["y_cal"])
    gen = torch.Generator().manual_seed(seed + int(protocol["shuffle_seed_offset"]))
    orders = [torch.randperm(n_cal, generator=gen) for _ in range(100)]

    ref_t = frozen["references"][pu.ref_key(f"{teacher_name}_ifnet", DATASET, subject, seed)]["ce"][teacher_name]
    t_steps_ep = max(1, math.ceil(n_cal / int(ref_t["parameters"]["batch_size"])))

    # Run teacher trajectory for probe_scale in {1.0, 4.0}
    ep_maps_by_pscale = {}
    for ps in (1.0, 4.0):
        mod_t = dict(base_mod)
        mod_t["probe_lr"] = float(base_mod["probe_lr"]) * max(1.0, ps / t_steps_ep)
        ep_maps, _, _, _ = _run_teacher_trajectory(
            teacher_name, DATASET, split, classes, seed, device, ref_t, protocol, mod_t, orders
        )
        ep_maps_by_pscale[ps] = ep_maps

    out_students = {}
    for st in pu.STUDENTS:
        ref_s = frozen["references"][pu.ref_key(f"{teacher_name}_{st}", DATASET, subject, seed)]["ce"][st]
        s_native = ref_s["parameters"]
        s_batch = int(s_native["batch_size"])
        s_steps_ep = max(1, math.ceil(n_cal / s_batch))
        out_students[st] = {}

        for arm in ARMS:
            s_adapter, s_model, s_stream, _ = build_ce_replay(st, DATASET, split, classes, seed, device, ref_s, protocol)
            s_x_cal, s_x_test, _ = f.prepare_input(st, DATASET, split, s_adapter)
            s_cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[s_native["optimizer_type"]]
            base_lr = float(s_native["lr"])
            s_opt = s_cls(
                s_model.parameters(), lr=base_lr, weight_decay=float(s_native["weight_decay"]),
                eps=float(s_native["optimizer_eps"]), betas=tuple(s_native["optimizer_betas"]),
            )
            s_opt.param_groups[0]["base_lr"] = base_lr

            head = receiver(
                s_model, st, "cam", classes,
                seed + int(base_mod["head_seed_offset"]) + int(protocol["model_seed_offsets"][st]),
            ).to(device)
            hlr_mult = float(base_mod["head_lr_mult"]) * max(1.0, float(arm["head_scale"]) / s_steps_ep)
            head_lr = base_lr * hlr_mult
            s_opt.add_param_group(dict(params=list(head.parameters()), lr=head_lr, base_lr=head_lr))

            crit = WindowClassCAMKDLoss(temperature=4.0, target_steps=4, use_entropy_gate=True)
            labels = torch.as_tensor(split["y_cal"], dtype=torch.long)
            ep_maps = ep_maps_by_pscale[float(arm["probe_scale"])]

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
            native_f = fold(s_model, head, st, "cam", alpha=0.50)
            m_parts, a_parts, f_parts = [], [], []
            with torch.no_grad():
                for chunk in s_x_test.split(s_batch):
                    cd = chunk.to(device)
                    zm = s_adapter.forward(s_model, cd)[1]
                    za, _ = take(head, len(chunk))
                    zf = native_f(cd)
                    m_parts.append(zm.argmax(-1).cpu())
                    a_parts.append(za.argmax(-1).cpu())
                    f_parts.append(zf.argmax(-1).cpu())
            head.close()
            yt = split["y_test"]
            out_students[st][arm["name"]] = dict(
                main=p45.metrics(yt, torch.cat(m_parts).numpy())["accuracy"],
                aux=p45.metrics(yt, torch.cat(a_parts).numpy())["accuracy"],
                folded=p45.metrics(yt, torch.cat(f_parts).numpy())["accuracy"],
            )

    doc = dict(teacher=teacher_name, subject=subject, seed=seed, students=out_students)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc), encoding="utf-8")
    tmp.replace(out_path)
    return doc


def run_queue(workers: int = 4, poll_seconds: float = 10.0) -> None:
    units = [(t, s, z) for t in pu.TEACHERS for s in range(pu.DATASETS[DATASET]) for z in SEEDS]
    pending = [u for u in units if not unit_path(*u).exists()]
    print(f"[ALEXMI-STEP] Pending units: {len(pending)}/{len(units)}", flush=True)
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
                lp = log_dir / f"{u[0]}_s{u[1]}_seed{u[2]}.log"
                cmd = ["nice", "-n", "10", sys.executable, "-u", "-B", "-m", "diagnostics.wcc_alexmi_stepbudget_diag",
                       "--mode", "unit", "--teacher", u[0], "--subject", str(u[1]), "--seed", str(u[2]), "--gpu", str(gpu)]
                lf = lp.open("w")
                proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
                lf.close()
                active.append((u, gpu, proc, lp))
        if pending or active:
            time.sleep(poll_seconds)

    docs = [json.loads(unit_path(*u).read_text()) for u in units]
    for arm in ARMS:
        an = arm["name"]
        all9 = []
        by_t = {}
        for t in pu.TEACHERS:
            sub = [d for d in docs if d["teacher"] == t]
            t_vals = {}
            for st in pu.STUDENTS:
                v = mean(mean(d["students"][st][an]["folded"] for d in sub if d["seed"] == z) for z in SEEDS)
                t_vals[st] = v
                all9.append(v)
            by_t[t] = (mean(t_vals.values()), t_vals)
        print(f"\n[ARM: {an}] AlexMI 9-cell mean = {mean(all9):.2f}%", flush=True)
        for t in pu.TEACHERS:
            tm, tv = by_t[t]
            print(f"  {t:8s} mean={tm:5.2f}% | ifnet={tv['ifnet']:5.2f} eegnet={tv['eegnet']:5.2f} adfcnn={tv['adfcnn']:5.2f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("unit", "queue"), required=True)
    ap.add_argument("--teacher")
    ap.add_argument("--subject", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    if args.mode == "unit":
        run_unit(args.teacher, args.subject, args.seed, args.gpu)
    else:
        run_queue()


if __name__ == "__main__":
    main()
