"""Empirical benchmark of Learnable Uncertainty Weighting (Scheme A) vs. Gradient-Norm
Auto-Balancing (Scheme B) to eliminate manual `kd_weight` (`kdw`) tuning in WCC.

Evaluates 5 arms across all 9 full cells (`CBraMod x {IFNet, EEGNet, ADFCNN} x
{BNCI2014001, BNCI2014001-4, BNCI2014004}`, seeds `666/667/668` = 81 units = 243 runs/arm):
  - All arms share identical, dataset-agnostic, channel-independent settings:
    `cam_weight = 0.0` (locked), `head_lr_mult = 20.0`, `temperature = 4.0`,
    `warmup_epochs = 5, ramp_epochs = 5`, `probe = (3e-4, 0.10)`, `alpha = 0.50`.
  - ZERO manual per-dataset `kdw` tuning in any arm:
    1. `Fixed_kdw050`: Untuned default `kdw = 0.50` anchor.
    2. `A1_Kendall_Raw`: End-to-end learnable homoscedastic log-variances `(s_ce, s_kd)`
       minimizing `exp(-s_ce)*L_CE + exp(-s_kd)*L_KD + 0.5*(s_ce + s_kd)`.
    3. `A2_Kendall_TrueKL`: Learnable homoscedastic `(s_ce, s_kd)` fitted on scale-matched
       `(L_CE, L_KD / T^2)` (removing artificial T^2 variance inflation) while preserving
       T^2 logit gradient scaling via `w_learned = exp(s_ce - s_kd)`.
    4. `B1_GradNorm_Auto`: Parameter-free shared-backbone gradient L2 balancing
       `w_auto = stopgrad(||grad_backbone(L_CE)|| / (||grad_backbone(L_CE)|| + ||grad_backbone(L_KD)|| + eps))`.
    5. `B2_GradNorm_Decoupled`: Same `w_auto` on shared backbone while `s_cam` readout
       receives full `ramp * 1.0` KD gradient so readout convergence is never attenuated.
"""
from __future__ import annotations

import os
THREAD_KEYS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BIGSMALLCOLLAB_CPU_THREADS",
)
for _k in THREAD_KEYS:
    os.environ[_k] = "1"

import argparse
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy.stats import t as student_t
import torch
from torch.nn import functional as F

import config
from collab.all45_nocam_vs_kd import classifier, ensemble_scores, fold, receiver, take, teacher_probe
from collab.direct_fc_kd import effective_kd_weight
from collab.window_class_cam_kd import WindowClassCAMKDLoss
from experiments.bidir import all45_nocam_vs_kd_protocol as p45
from experiments.bidir import fixed_fewshot as f
from experiments.bidir.ce_rng_replay import build as build_ce_replay
from experiments.storage import REPORTS_ROOT, RESULTS_ROOT, require_external_output, require_report_output

TEACHER = "cbramod"
STUDENTS = ("ifnet", "eegnet", "adfcnn")
DATASETS = ("BNCI2014001", "BNCI2014001-4", "BNCI2014004")
SEEDS = (666, 667, 668)
EPOCHS = 100

# Strictly dataset-agnostic, channel-independent base hyperparameters
GLOBAL_HEAD_LR_MULT = 20.0
GLOBAL_TEMP = 4.0
GLOBAL_WARMUP = 5
GLOBAL_RAMP = 5
GLOBAL_PROBE_LR = 0.0003
GLOBAL_PROBE_WD = 0.10
GLOBAL_ALPHA = 0.50

ARMS = (
    dict(
        name="Fixed_kdw050",
        desc="Untuned fixed kdw=0.50 (baseline default kdw)",
    ),
    dict(
        name="A1_Kendall_Raw",
        desc="Scheme A1: Learnable uncertainty (s_ce, s_kd) on raw (L_CE, L_KD)",
    ),
    dict(
        name="A2_Kendall_TrueKL",
        desc="Scheme A2: Learnable uncertainty (s_ce, s_kd) on scale-matched (L_CE, L_KD/T^2)",
    ),
    dict(
        name="B1_GradNorm_Auto",
        desc="Scheme B1: Parameter-free backbone gradient norm ratio ||g_CE||/(||g_CE||+||g_KD||)",
    ),
    dict(
        name="B2_GradNorm_Decoupled",
        desc="Scheme B2: Backbone gradient norm balance + unattenuated s_cam readout gradient",
    ),
)


def apply_cosine_lr(opt: torch.optim.Optimizer, epoch_1based: int, total_epochs: int = EPOCHS) -> float:
    factor = 0.5 * (1.0 + float(np.cos(np.pi * epoch_1based / total_epochs)))
    for group in opt.param_groups:
        group["lr"] = float(group["base_lr"]) * factor
    return factor


def shared_backbone_parameters(model: torch.nn.Module, architecture: str) -> list[torch.nn.Parameter]:
    """Return trainable backbone parameters excluding the final native classifier head."""
    cls_mod = classifier(model, architecture)
    cls_ids = {id(p) for p in cls_mod.parameters()}
    params = [p for p in model.parameters() if p.requires_grad and id(p) not in cls_ids]
    if not params:
        raise ValueError(f"No shared backbone parameters found for {architecture}")
    return params


def compute_gradnorm_auto_weight(
    main_ce: torch.Tensor,
    kd: torch.Tensor,
    backbone_params: list[torch.nn.Parameter],
    eps: float = 1e-8,
) -> tuple[float, float, float]:
    """Compute stopgrad `||g_CE||_2 / (||g_CE||_2 + ||g_KD||_2 + eps)` on shared backbone."""
    g_ce = torch.autograd.grad(main_ce, backbone_params, retain_graph=True, allow_unused=True)
    g_kd = torch.autograd.grad(kd, backbone_params, retain_graph=True, allow_unused=True)
    sq_ce = sum((g.detach().pow(2).sum() for g in g_ce if g is not None), main_ce.new_zeros(()))
    sq_kd = sum((g.detach().pow(2).sum() for g in g_kd if g is not None), main_ce.new_zeros(()))
    norm_ce = float(torch.sqrt(sq_ce).item())
    norm_kd = float(torch.sqrt(sq_kd).item())
    w_auto = norm_ce / (norm_ce + norm_kd + eps)
    return w_auto, norm_ce, norm_kd


def backward_decoupled_head_kd(
    main_ce: torch.Tensor,
    kd: torch.Tensor,
    backbone_weight: float,
    head_weight: float,
    head_params: list[torch.nn.Parameter],
) -> None:
    """Backpropagate `main_ce + backbone_weight * kd` to backbone/main and `head_weight * kd` to `head_params`."""
    delta_w = head_weight - backbone_weight
    extra_head_grads = (
        torch.autograd.grad(delta_w * kd, head_params, retain_graph=True, allow_unused=True)
        if abs(delta_w) > 1e-12
        else [None] * len(head_params)
    )
    loss = main_ce + backbone_weight * kd
    loss.backward()
    for hp, eg in zip(head_params, extra_head_grads):
        if hp.grad is not None and eg is not None:
            hp.grad.add_(eg.detach())


def unit_path(ext_root: Path, dataset: str, subject: int, seed: int) -> Path:
    return require_external_output(ext_root / "units" / dataset / f"s{subject}_seed{seed}.json")


def all_units() -> list[tuple[str, int, int]]:
    out = []
    for ds in DATASETS:
        for s in range(p45.DATASETS[ds]):
            for seed in SEEDS:
                out.append((ds, s, seed))
    return out


def run_unit(dataset: str, subject: int, seed: int, gpu: int, ext_root: Path) -> Path:
    out_file = unit_path(ext_root, dataset, subject, seed)
    if out_file.exists():
        return out_file

    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if os.getpriority(os.PRIO_PROCESS, 0) < 10:
        raise RuntimeError(f"Effective nice >= 10 required, got {os.getpriority(os.PRIO_PROCESS, 0)}")

    t0 = time.monotonic()
    frozen = p45.read(p45.ROOT / "frozen.json")
    protocol = frozen["protocol"]
    random.seed(seed)
    np.random.seed(seed)

    _, split, _, _ = f.data_for(dataset, subject, seed, protocol)
    classes = int(config.load_dataset_config(dataset)["num_classes"])
    labels = torch.as_tensor(split["y_cal"], dtype=torch.long)
    y_test = split["y_test"]
    n_channels = int(split["x_cal_raw"].shape[1])

    generator = torch.Generator().manual_seed(seed + int(protocol["shuffle_seed_offset"]))
    orders = [torch.randperm(len(labels), generator=generator) for _ in range(EPOCHS)]

    # 1. Run deterministic Teacher (CBraMod) + detached probe once
    ref_teacher = frozen["references"][p45.ref_key(f"{TEACHER}_ifnet", dataset, subject, seed)]["ce"][TEACHER]
    t_adapter, t_model, t_stream, _ = build_ce_replay(TEACHER, dataset, split, classes, seed, device, ref_teacher, protocol)
    t_x_cal, t_x_test, _ = f.prepare_input(TEACHER, dataset, split, t_adapter)
    t_params = ref_teacher["parameters"]
    t_opt_cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[t_params["optimizer_type"]]
    t_opt = t_opt_cls(
        t_model.parameters(),
        lr=float(t_params["lr"]),
        weight_decay=float(t_params["weight_decay"]),
        eps=float(t_params["optimizer_eps"]),
        betas=tuple(t_params["optimizer_betas"]),
    )
    for g in t_opt.param_groups:
        g["base_lr"] = float(t_params["lr"])

    probe_seed = seed + 920003 + int(protocol["model_seed_offsets"][TEACHER])
    probe = teacher_probe(t_model, TEACHER, classes, n_channels, probe_seed).to(device)
    probe_opt = torch.optim.AdamW(probe.parameters(), lr=GLOBAL_PROBE_LR, weight_decay=GLOBAL_PROBE_WD)
    for g in probe_opt.param_groups:
        g["base_lr"] = GLOBAL_PROBE_LR

    t_batch = int(t_params["batch_size"])
    cached_maps: list[torch.Tensor] = []
    for ep in range(EPOCHS):
        t_model.train()
        order = orders[ep]
        ep_maps = torch.empty(len(labels), classes, 4, device=device)
        for rows in order.split(t_batch):
            t_opt.zero_grad(set_to_none=True)
            with t_stream.use(len(rows)):
                z_t = t_adapter.forward(t_model, t_x_cal[rows].to(device))[1]
            y_b = labels[rows].to(device)
            p_logits, p_maps = probe.take(len(rows))
            ep_maps[rows] = F.adaptive_avg_pool1d(p_maps.detach(), 4)

            ce_t = F.cross_entropy(z_t, y_b, label_smoothing=float(t_params["label_smoothing"]))
            ce_t.backward()
            torch.nn.utils.clip_grad_norm_(t_model.parameters(), t_params["clip_grad_norm"])
            t_opt.step()

            probe_opt.zero_grad(set_to_none=True)
            p_ce = F.cross_entropy(p_logits, y_b)
            p_ce.backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
            probe_opt.step()

        apply_cosine_lr(t_opt, ep + 1, EPOCHS)
        apply_cosine_lr(probe_opt, ep + 1, EPOCHS)
        cached_maps.append(ep_maps)

    t_model.eval()
    t_preds = []
    with torch.no_grad():
        for chunk in t_x_test.split(t_batch):
            t_preds.append(t_adapter.forward(t_model, chunk.to(device))[1].argmax(-1).cpu())
    t_pred_np = torch.cat(t_preds).numpy()
    _, _, ref_t_pred = p45.prediction(ref_teacher["path"], TEACHER)
    if not np.array_equal(t_pred_np, ref_t_pred):
        raise RuntimeError(f"Teacher parity mismatch on {dataset} s{subject} seed{seed}")
    probe.close()
    del t_model, t_opt, probe, probe_opt

    # 2. Evaluate all 3 students across the 5 zero-manual-kdw arms
    students_out: dict[str, dict] = {}
    for st_name in STUDENTS:
        pair = f"{TEACHER}_{st_name}"
        ref_stu = frozen["references"][p45.ref_key(pair, dataset, subject, seed)]["ce"][st_name]
        s_params = ref_stu["parameters"]
        s_batch = int(s_params["batch_size"])
        base_lr = float(s_params["lr"])
        head_seed = seed + 910007 + int(protocol["model_seed_offsets"][st_name])

        s_adapter0, s_model0, _, _ = build_ce_replay(st_name, dataset, split, classes, seed, device, ref_stu, protocol)
        s_x_cal, s_x_test, _ = f.prepare_input(st_name, dataset, split, s_adapter0)
        del s_model0
        _, _, ref_stu_ce_pred = p45.prediction(ref_stu["path"], st_name)

        arms_out: dict[str, dict] = {}
        for arm in ARMS:
            aname = arm["name"]
            s_adapter, s_model, s_stream, _ = build_ce_replay(
                st_name, dataset, split, classes, seed, device, ref_stu, protocol
            )
            s_opt_cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[s_params["optimizer_type"]]
            s_opt = s_opt_cls(
                s_model.parameters(),
                lr=base_lr,
                weight_decay=float(s_params["weight_decay"]),
                eps=float(s_params["optimizer_eps"]),
                betas=tuple(s_params["optimizer_betas"]),
            )
            s_opt.param_groups[0]["base_lr"] = base_lr

            head = receiver(s_model, st_name, "cam", classes, head_seed).to(device)
            head_params = list(head.parameters())
            head_lr = base_lr * GLOBAL_HEAD_LR_MULT
            s_opt.add_param_group(dict(params=head_params, lr=head_lr, base_lr=head_lr))
            backbone_params = shared_backbone_parameters(s_model, st_name)

            crit = WindowClassCAMKDLoss(
                temperature=GLOBAL_TEMP,
                target_steps=4,
                use_entropy_gate=True,
            )

            # Learnable log-variance parameters (s_ce, s_kd) for Scheme A1 / A2 (initialized to 0.0)
            log_vars = None
            unc_opt = None
            if aname in ("A1_Kendall_Raw", "A2_Kendall_TrueKL"):
                log_vars = torch.zeros(2, device=device, requires_grad=True)
                unc_opt = torch.optim.Adam([log_vars], lr=0.02)

            weight_trace = {}
            for ep in range(EPOCHS):
                s_model.train()
                order = orders[ep]
                ep_maps = cached_maps[ep]
                # Standard warmup/ramp envelope in [0, 1] (kd_weight=1.0 envelope)
                ramp = effective_kd_weight(
                    ep + 1,
                    kd_weight=1.0,
                    warmup_epochs=GLOBAL_WARMUP,
                    ramp_epochs=GLOBAL_RAMP,
                )
                ep_eff_weights = []

                for rows in order.split(s_batch):
                    s_opt.zero_grad(set_to_none=True)
                    with s_stream.use(len(rows)):
                        z_s = s_adapter.forward(s_model, s_x_cal[rows].to(device))[1]
                    y_b = labels[rows].to(device)
                    main_ce = F.cross_entropy(z_s, y_b, label_smoothing=float(s_params["label_smoothing"]))
                    _, s_maps = take(head, len(rows))
                    kd, _ = crit(ep_maps[rows], s_maps, compute_diagnostics=False)

                    if ramp == 0.0:
                        main_ce.backward()
                        ep_eff_weights.append(0.0)
                    elif aname == "Fixed_kdw050":
                        eff_w = 0.50 * ramp
                        (main_ce + eff_w * kd).backward()
                        ep_eff_weights.append(eff_w)
                    elif aname == "A1_Kendall_Raw":
                        assert log_vars is not None and unc_opt is not None
                        unc_opt.zero_grad(set_to_none=True)
                        s_ce = log_vars[0].clamp(-4.0, 4.0)
                        s_kd = log_vars[1].clamp(-4.0, 4.0)
                        # Textbook Kendall homoscedastic uncertainty loss
                        loss_a1 = torch.exp(-s_ce) * main_ce + ramp * (torch.exp(-s_kd) * kd) + 0.5 * (s_ce + ramp * s_kd)
                        loss_a1.backward()
                        unc_opt.step()
                        ep_eff_weights.append(float((ramp * torch.exp((s_ce - s_kd).detach())).item()))
                    elif aname == "A2_Kendall_TrueKL":
                        assert log_vars is not None and unc_opt is not None
                        unc_opt.zero_grad(set_to_none=True)
                        s_ce = log_vars[0].clamp(-4.0, 4.0)
                        s_kd = log_vars[1].clamp(-4.0, 4.0)
                        true_kl = kd.detach() / (GLOBAL_TEMP ** 2)
                        unc_loss = torch.exp(-s_ce) * main_ce.detach() + torch.exp(-s_kd) * true_kl + 0.5 * (s_ce + s_kd)
                        unc_loss.backward()
                        unc_opt.step()
                        w_rel = float(torch.exp((log_vars[0] - log_vars[1]).clamp(-4.0, 2.0)).detach().item())
                        eff_w = ramp * w_rel
                        (main_ce + eff_w * kd).backward()
                        ep_eff_weights.append(eff_w)
                    elif aname == "B1_GradNorm_Auto":
                        w_auto, _, _ = compute_gradnorm_auto_weight(main_ce, kd, backbone_params)
                        eff_w = ramp * w_auto
                        (main_ce + eff_w * kd).backward()
                        ep_eff_weights.append(eff_w)
                    elif aname == "B2_GradNorm_Decoupled":
                        w_auto, _, _ = compute_gradnorm_auto_weight(main_ce, kd, backbone_params)
                        eff_w = ramp * w_auto
                        backward_decoupled_head_kd(
                            main_ce=main_ce,
                            kd=kd,
                            backbone_weight=eff_w,
                            head_weight=ramp,
                            head_params=head_params,
                        )
                        ep_eff_weights.append(eff_w)
                    else:
                        raise ValueError(f"Unknown arm: {aname}")

                    all_params = [v for g in s_opt.param_groups for v in g["params"]]
                    torch.nn.utils.clip_grad_norm_(all_params, s_params["clip_grad_norm"])
                    s_opt.step()

                apply_cosine_lr(s_opt, ep + 1, EPOCHS)
                if (ep + 1) in (10, 20, 50, 100):
                    weight_trace[str(ep + 1)] = float(mean(ep_eff_weights))

            # Evaluate & verify literal zero-overhead folding at GLOBAL_ALPHA = 0.50
            s_model.eval()
            test_main_list, test_aux_list = [], []
            with torch.no_grad():
                for chunk in s_x_test.split(s_batch):
                    zm = s_adapter.forward(s_model, chunk.to(device))[1]
                    za, _ = take(head, len(chunk))
                    test_main_list.append(zm.cpu())
                    test_aux_list.append(za.cpu())
            test_main = torch.cat(test_main_list, dim=0)
            test_aux = torch.cat(test_aux_list, dim=0)

            folded_model = fold(s_model, head, st_name, "cam", alpha=GLOBAL_ALPHA)
            folded_list = []
            with torch.no_grad():
                for chunk in s_x_test.split(s_batch):
                    folded_list.append(folded_model(chunk.to(device)).cpu())
            folded_out = torch.cat(folded_list, dim=0)
            ens_out = ensemble_scores(test_main, test_aux, st_name, alpha=GLOBAL_ALPHA)
            max_diff = float((folded_out - ens_out).abs().max())
            pred_diff = int((folded_out.argmax(-1) != ens_out.argmax(-1)).sum())
            if max_diff >= 1e-4 or pred_diff != 0:
                raise RuntimeError(f"Folding verification failed on {pair} {dataset} {aname}: diff={max_diff}")

            main_pred = test_main.argmax(-1).numpy()
            aux_pred = test_aux.argmax(-1).numpy()
            fold_pred = folded_out.argmax(-1).numpy()
            head.close()

            arms_out[aname] = dict(
                main=p45.metrics(y_test, main_pred),
                aux=p45.metrics(y_test, aux_pred),
                folded=p45.metrics(y_test, fold_pred),
                agree=float(np.mean(main_pred == aux_pred) * 100.0),
                effective_kdw_trace=weight_trace,
                max_fold_diff=max_diff,
            )

        students_out[st_name] = dict(
            pair=pair,
            student_ce=p45.metrics(y_test, ref_stu_ce_pred),
            teacher_ce=p45.metrics(y_test, ref_t_pred),
            arms=arms_out,
        )

    payload = dict(
        dataset=dataset,
        subject=subject,
        seed=seed,
        teacher=TEACHER,
        wall_seconds=time.monotonic() - t0,
        students=students_out,
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_file.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(out_file)
    return out_file


def available_gpus(min_free_mib: int = 10240) -> list[int]:
    cmd = ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.free", "--format=csv,noheader,nounits"]
    raw = subprocess.check_output(cmd, text=True).strip().splitlines()
    below, full = [], []
    for line in raw:
        i_s, u_s, f_s = [x.strip() for x in line.split(",")]
        idx, util, free_mib = int(i_s), int(u_s), int(f_s)
        if free_mib < min_free_mib:
            continue
        if util < 100:
            below.append((free_mib, idx))
        else:
            full.append((free_mib, idx))
    below.sort(reverse=True)
    full.sort(reverse=True)
    return [idx for _, idx in below] + [idx for _, idx in full]


def summarize_results(ext_root: Path, report_dir: Path) -> dict:
    all45 = json.loads((REPORTS_ROOT / "all45_nocam_vs_kd_100_v1/summary.json").read_text(encoding="utf-8"))
    all45_map = {(c["pair"], c["dataset"]): c["scores"] for c in all45["cells"]}

    prev_tune = json.loads((REPORTS_ROOT / "wcc_hparam_tuning_v1/summary.json").read_text(encoding="utf-8"))
    w3_map = {
        (c["pair"], c["dataset"]): c["candidates"]["W3_hlr020_kdw035_soft_w5"]["folded_by_alpha"]["0.50"]["accuracy"]
        for c in prev_tune["cells"]
    }

    records = [json.loads(unit_path(ext_root, ds, s, z).read_text(encoding="utf-8")) for ds, s, z in all_units()]

    cells = []
    for st in STUDENTS:
        pair = f"{TEACHER}_{st}"
        for ds in DATASETS:
            n_sub = p45.DATASETS[ds]
            sub_recs = [r for r in records if r["dataset"] == ds]
            bs = all45_map[(pair, ds)]

            arm_summaries = {}
            for arm in ARMS:
                aname = arm["name"]
                fold_accs = [r["students"][st]["arms"][aname]["folded"]["accuracy"] for r in sub_recs]
                fold_bas = [r["students"][st]["arms"][aname]["folded"]["balanced_accuracy"] for r in sub_recs]
                main_accs = [r["students"][st]["arms"][aname]["main"]["accuracy"] for r in sub_recs]
                aux_accs = [r["students"][st]["arms"][aname]["aux"]["accuracy"] for r in sub_recs]
                w_ep20 = mean(r["students"][st]["arms"][aname]["effective_kdw_trace"]["20"] for r in sub_recs)
                w_ep50 = mean(r["students"][st]["arms"][aname]["effective_kdw_trace"]["50"] for r in sub_recs)
                w_ep100 = mean(r["students"][st]["arms"][aname]["effective_kdw_trace"]["100"] for r in sub_recs)

                deltas_vs_ce, deltas_vs_kdw05 = [], []
                for s_idx in range(n_sub):
                    sg = [r for r in sub_recs if r["subject"] == s_idx]
                    vm = mean(r["students"][st]["arms"][aname]["folded"]["accuracy"] for r in sg)
                    cem = mean(r["students"][st]["student_ce"]["accuracy"] for r in sg)
                    k5m = mean(r["students"][st]["arms"]["Fixed_kdw050"]["folded"]["accuracy"] for r in sg)
                    deltas_vs_ce.append(vm - cem)
                    deltas_vs_kdw05.append(vm - k5m)

                tc = float(student_t.ppf(0.975, n_sub - 1))
                m_ce = mean(deltas_vs_ce)
                h_ce = tc * stdev(deltas_vs_ce) / math.sqrt(n_sub)
                m_k5 = mean(deltas_vs_kdw05)
                h_k5 = tc * stdev(deltas_vs_kdw05) / math.sqrt(n_sub)

                arm_summaries[aname] = dict(
                    folded_acc=mean(fold_accs),
                    folded_ba=mean(fold_bas),
                    main_acc=mean(main_accs),
                    aux_acc=mean(aux_accs),
                    mean_kdw_ep20_50_100=[w_ep20, w_ep50, w_ep100],
                    delta_vs_ce=m_ce,
                    ci95_vs_ce=[m_ce - h_ce, m_ce + h_ce],
                    pzn_vs_ce=[
                        sum(x > 1e-10 for x in deltas_vs_ce),
                        sum(abs(x) <= 1e-10 for x in deltas_vs_ce),
                        sum(x < -1e-10 for x in deltas_vs_ce),
                    ],
                    delta_vs_fixed050=m_k5,
                    ci95_vs_fixed050=[m_k5 - h_k5, m_k5 + h_k5],
                )

            cells.append(
                dict(
                    pair=pair,
                    student=st,
                    dataset=ds,
                    teacher_ce=float(bs["teacher_ce"]["accuracy"]),
                    student_ce=float(bs["student_ce"]["accuracy"]),
                    direct_fc_kd=float(bs["direct_fc_kd_gated"]["accuracy"]),
                    aux_fc_folded=float(bs["aux_fc_kd_folded"]["accuracy"]),
                    wcc_default_c0=float(bs["wcc_no_cam_folded"]["accuracy"]),
                    wcc_manual_kdw035=float(w3_map[(pair, ds)]),
                    arms=arm_summaries,
                )
            )

    rep_dir = require_report_output(report_dir / "summary.json").parent
    rep_dir.mkdir(parents=True, exist_ok=True)

    rollups = {}
    for arm in ARMS:
        aname = arm["name"]
        rollups[aname] = dict(
            mean_9cells=mean(c["arms"][aname]["folded_acc"] for c in cells),
            by_student={st: mean(c["arms"][aname]["folded_acc"] for c in cells if c["student"] == st) for st in STUDENTS},
            mean_kdw_ep20_50_100=[
                mean(c["arms"][aname]["mean_kdw_ep20_50_100"][i] for c in cells) for i in range(3)
            ],
        )

    doc = dict(cells=cells, rollups=rollups, arms=list(ARMS))
    (rep_dir / "summary.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# Learnable Uncertainty (Scheme A) vs. Gradient-Norm Auto-Balance (Scheme B) for WCC `kdw`",
        "",
        "- **Zero Manual `kdw` & Zero Per-Dataset Parameters**: Every arm uses identical settings across all 9 cells (`cam_weight=0.0`, `head_lr_mult=20x`, `T=4.0`, `warmup/ramp=5/5`, `probe=(3e-4,0.10)`, `α=0.50`).",
        "- **Zero Extra Inference Cost**: All arms fold exactly (`<1e-4`) into the native single-layer student head (`0` extra params, `0` extra FLOPs).",
        "",
        "## 1. Overall 9-Cell & Per-Student Accuracy (%) + Learned/Auto `kdw` Trajectory",
        "",
        "| Method | `kdw` Mechanism | Mean `kdw` (Ep 20 / 50 / 100) | **9-Cell Mean** | `IFNet` (3) | `EEGNet` (3) | `ADFCNN` (3) |",
        "|---|---|---|---:|---:|---:|---:|",
        f"| `Student CE` | No KD | — | {mean(c['student_ce'] for c in cells):.2f} | {mean(c['student_ce'] for c in cells if c['student']=='ifnet'):.2f} | {mean(c['student_ce'] for c in cells if c['student']=='eegnet'):.2f} | {mean(c['student_ce'] for c in cells if c['student']=='adfcnn'):.2f} |",
        f"| `Direct fc KD` | Fixed `0.50` | `0.50 / 0.50 / 0.50` | {mean(c['direct_fc_kd'] for c in cells):.2f} | {mean(c['direct_fc_kd'] for c in cells if c['student']=='ifnet'):.2f} | {mean(c['direct_fc_kd'] for c in cells if c['student']=='eegnet'):.2f} | {mean(c['direct_fc_kd'] for c in cells if c['student']=='adfcnn'):.2f} |",
        f"| `Aux-FC Folded` | Fixed `0.50` | `0.50 / 0.50 / 0.50` | {mean(c['aux_fc_folded'] for c in cells):.2f} | {mean(c['aux_fc_folded'] for c in cells if c['student']=='ifnet'):.2f} | {mean(c['aux_fc_folded'] for c in cells if c['student']=='eegnet'):.2f} | {mean(c['aux_fc_folded'] for c in cells if c['student']=='adfcnn'):.2f} |",
        f"| `WCC Default (hlr=1x)` | Fixed `0.50` | `0.50 / 0.50 / 0.50` | {mean(c['wcc_default_c0'] for c in cells):.2f} | {mean(c['wcc_default_c0'] for c in cells if c['student']=='ifnet'):.2f} | {mean(c['wcc_default_c0'] for c in cells if c['student']=='eegnet'):.2f} | {mean(c['wcc_default_c0'] for c in cells if c['student']=='adfcnn'):.2f} |",
        f"| `WCC Manual (W3)` | Hand-set `0.35` | `0.35 / 0.35 / 0.35` | {mean(c['wcc_manual_kdw035'] for c in cells):.2f} | {mean(c['wcc_manual_kdw035'] for c in cells if c['student']=='ifnet'):.2f} | {mean(c['wcc_manual_kdw035'] for c in cells if c['student']=='eegnet'):.2f} | {mean(c['wcc_manual_kdw035'] for c in cells if c['student']=='adfcnn'):.2f} |",
    ]
    for arm in ARMS:
        aname = arm["name"]
        r = rollups[aname]
        w20, w50, w100 = r["mean_kdw_ep20_50_100"]
        md.append(
            f"| **`{aname}`** | {arm['desc']} | `{w20:.3f} / {w50:.3f} / {w100:.3f}` | **{r['mean_9cells']:.2f}** | "
            f"{r['by_student']['ifnet']:.2f} | {r['by_student']['eegnet']:.2f} | {r['by_student']['adfcnn']:.2f} |"
        )

    md.extend(["", "## 2. Per-Cell Breakdown Across All 9 Pairings", ""])
    for c in cells:
        md.append(
            f"### `{c['pair']} / {c['dataset']}` "
            f"(Teacher `{c['teacher_ce']:.2f}%` | Student CE `{c['student_ce']:.2f}%` | "
            f"WCC Default `{c['wcc_default_c0']:.2f}%` | Manual `kdw=0.35` `{c['wcc_manual_kdw035']:.2f}%`)"
        )
        md.append("")
        md.append("| Arm | Main Acc | `s_cam` Aux | **Folded (`α=0.50`)** | Learned/Auto `kdw` (Ep 20/50/100) | Δ vs `Student CE` [95% CI] (+/0/-) | Δ vs `Fixed_kdw050` [95% CI] |")
        md.append("|---|---:|---:|---:|---|---|---|")
        for arm in ARMS:
            aname = arm["name"]
            a = c["arms"][aname]
            w20, w50, w100 = a["mean_kdw_ep20_50_100"]
            pzn = "/".join(str(x) for x in a["pzn_vs_ce"])
            md.append(
                f"| `{aname}` | {a['main_acc']:.2f} | {a['aux_acc']:.2f} | **{a['folded_acc']:.2f}** | "
                f"`{w20:.3f} / {w50:.3f} / {w100:.3f}` | "
                f"{a['delta_vs_ce']:+.2f} [{a['ci95_vs_ce'][0]:+.2f}, {a['ci95_vs_ce'][1]:+.2f}] ({pzn}) | "
                f"{a['delta_vs_fixed050']:+.2f} [{a['ci95_vs_fixed050'][0]:+.2f}, {a['ci95_vs_fixed050'][1]:+.2f}] |"
            )
        md.append("")

    require_report_output(rep_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[REPORT] Exported learnable/adaptive kdw benchmark report to {rep_dir}", flush=True)
    return doc


def run_queue(ext_root: Path, report_dir: Path, workers: int = 4, poll_seconds: float = 10.0) -> None:
    if workers > 4 or poll_seconds < 10.0:
        raise ValueError("Shared server policy requires workers <= 4 and poll_seconds >= 10")

    pending = [u for u in all_units() if not unit_path(ext_root, *u).exists()]
    print(f"[QUEUE] Learnable/Auto kdw pending units: {len(pending)}/{len(all_units())} (workers={workers})", flush=True)

    log_dir = require_external_output(ext_root / "logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    active: list[tuple[tuple[str, int, int], int, subprocess.Popen, Path]] = []
    oom_retries: dict[tuple[str, int, int], int] = {}

    while pending or active:
        still = []
        for u, gpu, proc, lp in active:
            ret = proc.poll()
            if ret is None:
                still.append((u, gpu, proc, lp))
            elif ret != 0:
                tail = lp.read_text(encoding="utf-8", errors="replace")[-2000:] if lp.exists() else ""
                if "out of memory" in tail.lower() and oom_retries.get(u, 0) < 3:
                    oom_retries[u] = oom_retries.get(u, 0) + 1
                    print(f"[OOM-RETRY #{oom_retries[u]}] {u} on cuda:{gpu}, re-queuing...", flush=True)
                    pending.append(u)
                else:
                    for _, _, po, _ in active:
                        if po.poll() is None:
                            po.terminate()
                    raise RuntimeError(f"Worker failed on {u} (gpu={gpu}, code={ret}):\n{tail}")
            else:
                print(f"[COMPLETE] {u[0]}_s{u[1]}_seed{u[2]} (pending={len(pending)}, active={len(still)})", flush=True)
        active = still

        if pending and len(active) < workers:
            gpus = available_gpus()
            used = {g for _, g, _, _ in active}
            free_gpus = [g for g in gpus if g not in used]
            while pending and len(active) < workers and free_gpus:
                gpu = free_gpus.pop(0)
                ds, s, seed = pending.pop(0)
                lp = log_dir / f"{ds}_s{s}_seed{seed}.log"
                cmd = [
                    sys.executable, "-u", "-B", "-m", "diagnostics.wcc_learnable_kdw_experiment",
                    "--mode", "unit", "--dataset", ds, "--subject", str(s), "--seed", str(seed),
                    "--gpu", str(gpu), "--ext-root", str(ext_root),
                ]
                if os.getpriority(os.PRIO_PROCESS, 0) < 10:
                    cmd = ["nice", "-n", "10", *cmd]
                lf = lp.open("w", encoding="utf-8")
                proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
                lf.close()
                active.append(((ds, s, seed), gpu, proc, lp))
                print(f"[LAUNCH] {ds}_s{s}_seed{seed} on cuda:{gpu} (pid={proc.pid})", flush=True)

        if pending or active:
            time.sleep(poll_seconds)

    summarize_results(ext_root, report_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("unit", "queue", "report"), required=True)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--subject", type=int)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--poll-seconds", type=float, default=10.0)
    parser.add_argument("--ext-root", type=Path, default=RESULTS_ROOT / "diagnostics/wcc_learnable_kdw_v1")
    parser.add_argument("--report-dir", type=Path, default=REPORTS_ROOT / "wcc_learnable_kdw_v1")
    args = parser.parse_args()

    ext_root = require_external_output(args.ext_root)
    if args.mode == "unit":
        run_unit(args.dataset, args.subject, args.seed, args.gpu, ext_root)
    elif args.mode == "queue":
        run_queue(ext_root, args.report_dir, workers=args.workers, poll_seconds=args.poll_seconds)
    else:
        summarize_results(ext_root, args.report_dir)


if __name__ == "__main__":
    main()
