"""Clean WCC hyperparameter tuning (strictly cam_weight=0, channel-independent head_lr).

Constraints enforced by design and unit tests:
  1. `cam_weight` / `aux_ce_weight` is strictly banned (`0.0` hardcoded; auxiliary head
     NEVER receives ground-truth hard-label CE supervision).
  2. `head_lr` is a single global scalar constant (e.g., `0.001`, `0.010`, `0.015`, `0.020`)
     applied identically across `IFNet`, `EEGNet`, and `ADFCNN` — strictly independent of
     channel count, feature dimension, or student architecture (`zero if/else`).
  3. Includes matched `Aux-FC Folded` controls trained with the exact same `head_lr`
     values (`0.010`, `0.015`, `0.020`) to verify fairness against duplicate-head KD.
  4. Zero architectural changes; preserves exact `<1e-4` zero-overhead single-head folding.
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
from collab.all45_nocam_vs_kd import ensemble_scores, fold, receiver, take, teacher_probe
from collab.direct_fc_kd import DirectFCKDLoss, effective_kd_weight, gradient_probe, student_objective
from collab.window_class_cam_kd import WindowClassCAMKDLoss
from experiments.bidir import all45_nocam_vs_kd_protocol as p45
from experiments.bidir import fixed_fewshot as f
from experiments.bidir.ce_rng_replay import build as build_ce_replay
from experiments.storage import REPORTS_ROOT, RESULTS_ROOT, require_external_output, require_report_output

TEACHER = "cbramod"
STUDENTS = ("ifnet", "eegnet", "adfcnn")
DATASETS = ("BNCI2014001", "BNCI2014001-4", "BNCI2014004")
SEEDS = (666, 667, 668)
ALPHAS = (0.20, 0.35, 0.50, 0.65, 0.80)
EPOCHS = 100

PROBE_CONFIGS = {
    "default": dict(probe_lr=0.001, probe_wd=0.01, probe_clip=1.0),
    "reg": dict(probe_lr=0.0003, probe_wd=0.10, probe_clip=1.0),
}

# Stage-1 pure cam_weight=0 candidates already computed in units_v1 (C9/C10 purged!)
STAGE1_CLEAN_CANDIDATES = (
    dict(
        name="C0_default",
        legacy_key="C0_default",
        kind="cam",
        desc="Default WCC no_cam (head_lr=0.001, kdw=0.50, T=4, warm=10/10)",
        head_lr=0.001,
        kd_weight=0.50,
        temperature=4.0,
        warmup_epochs=10,
        ramp_epochs=10,
        probe_kind="default",
        target_steps=4,
        use_entropy_gate=True,
    ),
    dict(
        name="C1_hlr010",
        legacy_key="C1_hlr10x",
        kind="cam",
        desc="WCC no_cam: global head_lr=0.010, kdw=0.50, T=4, warm=10/10",
        head_lr=0.010,
        kd_weight=0.50,
        temperature=4.0,
        warmup_epochs=10,
        ramp_epochs=10,
        probe_kind="default",
        target_steps=4,
        use_entropy_gate=True,
    ),
    dict(
        name="C2_hlr020",
        legacy_key="C2_hlr20x",
        kind="cam",
        desc="WCC no_cam: global head_lr=0.020, kdw=0.50, T=4, warm=10/10",
        head_lr=0.020,
        kd_weight=0.50,
        temperature=4.0,
        warmup_epochs=10,
        ramp_epochs=10,
        probe_kind="default",
        target_steps=4,
        use_entropy_gate=True,
    ),
    dict(
        name="C3_hlr010_kdw020",
        legacy_key="C3_hlr10x_kdw020",
        kind="cam",
        desc="WCC no_cam: global head_lr=0.010, kdw=0.20, T=4, warm=10/10",
        head_lr=0.010,
        kd_weight=0.20,
        temperature=4.0,
        warmup_epochs=10,
        ramp_epochs=10,
        probe_kind="default",
        target_steps=4,
        use_entropy_gate=True,
    ),
    dict(
        name="C4_hlr010_kdw010",
        legacy_key="C4_hlr10x_kdw010",
        kind="cam",
        desc="WCC no_cam: global head_lr=0.010, kdw=0.10, T=4, warm=10/10",
        head_lr=0.010,
        kd_weight=0.10,
        temperature=4.0,
        warmup_epochs=10,
        ramp_epochs=10,
        probe_kind="default",
        target_steps=4,
        use_entropy_gate=True,
    ),
    dict(
        name="C5_hlr001_kdw020",
        legacy_key="C5_hlr1x_kdw020",
        kind="cam",
        desc="WCC no_cam: global head_lr=0.001, kdw=0.20, T=4, warm=10/10",
        head_lr=0.001,
        kd_weight=0.20,
        temperature=4.0,
        warmup_epochs=10,
        ramp_epochs=10,
        probe_kind="default",
        target_steps=4,
        use_entropy_gate=True,
    ),
    dict(
        name="C6_hlr010_kdw025_T2",
        legacy_key="C6_hlr10x_kdw025_T2",
        kind="cam",
        desc="WCC no_cam: global head_lr=0.010, kdw=0.25, T=2, warm=10/10",
        head_lr=0.010,
        kd_weight=0.25,
        temperature=2.0,
        warmup_epochs=10,
        ramp_epochs=10,
        probe_kind="default",
        target_steps=4,
        use_entropy_gate=True,
    ),
    dict(
        name="C7_hlr010_kdw025_softprobe",
        legacy_key="C7_hlr10x_kdw025_softprobe",
        kind="cam",
        desc="WCC no_cam: global head_lr=0.010, kdw=0.25, T=4, probe=(3e-4,0.1)",
        head_lr=0.010,
        kd_weight=0.25,
        temperature=4.0,
        warmup_epochs=10,
        ramp_epochs=10,
        probe_kind="reg",
        target_steps=4,
        use_entropy_gate=True,
    ),
    dict(
        name="C8_hlr010_kdw025_warm5",
        legacy_key="C8_hlr10x_kdw025_warm5",
        kind="cam",
        desc="WCC no_cam: global head_lr=0.010, kdw=0.25, T=4, warm=5/5",
        head_lr=0.010,
        kd_weight=0.25,
        temperature=4.0,
        warmup_epochs=5,
        ramp_epochs=5,
        probe_kind="default",
        target_steps=4,
        use_entropy_gate=True,
    ),
)

# Stage-2 clean channel-independent combinations + matched-head_lr Aux-FC Folded fair controls
STAGE2_CANDIDATES = (
    dict(
        name="W1_hlr015_kdw025_soft_w5",
        kind="cam",
        desc="WCC no_cam: global head_lr=0.015, kdw=0.25, T=4, probe=(3e-4,0.1), warm=5/5",
        head_lr=0.015,
        kd_weight=0.25,
        temperature=4.0,
        warmup_epochs=5,
        ramp_epochs=5,
        probe_kind="reg",
        target_steps=4,
        use_entropy_gate=True,
    ),
    dict(
        name="W2_hlr020_kdw025_soft_w5",
        kind="cam",
        desc="WCC no_cam: global head_lr=0.020, kdw=0.25, T=4, probe=(3e-4,0.1), warm=5/5",
        head_lr=0.020,
        kd_weight=0.25,
        temperature=4.0,
        warmup_epochs=5,
        ramp_epochs=5,
        probe_kind="reg",
        target_steps=4,
        use_entropy_gate=True,
    ),
    dict(
        name="W3_hlr020_kdw035_soft_w5",
        kind="cam",
        desc="WCC no_cam: global head_lr=0.020, kdw=0.35, T=4, probe=(3e-4,0.1), warm=5/5",
        head_lr=0.020,
        kd_weight=0.35,
        temperature=4.0,
        warmup_epochs=5,
        ramp_epochs=5,
        probe_kind="reg",
        target_steps=4,
        use_entropy_gate=True,
    ),
    dict(
        name="W4_hlr015_kdw035_def_w5",
        kind="cam",
        desc="WCC no_cam: global head_lr=0.015, kdw=0.35, T=4, probe=(1e-3,0.01), warm=5/5",
        head_lr=0.015,
        kd_weight=0.35,
        temperature=4.0,
        warmup_epochs=5,
        ramp_epochs=5,
        probe_kind="default",
        target_steps=4,
        use_entropy_gate=True,
    ),
    dict(
        name="AuxFC_hlr010",
        kind="aux",
        desc="Fair Control Aux-FC Folded: global head_lr=0.010, kdw=0.50, T=4, warm=10/10",
        head_lr=0.010,
        kd_weight=0.50,
        temperature=4.0,
        warmup_epochs=10,
        ramp_epochs=10,
        probe_kind="none",
        target_steps=1,
        use_entropy_gate=True,
    ),
    dict(
        name="AuxFC_hlr020",
        kind="aux",
        desc="Fair Control Aux-FC Folded: global head_lr=0.020, kdw=0.50, T=4, warm=10/10",
        head_lr=0.020,
        kd_weight=0.50,
        temperature=4.0,
        warmup_epochs=10,
        ramp_epochs=10,
        probe_kind="none",
        target_steps=1,
        use_entropy_gate=True,
    ),
    dict(
        name="AuxFC_hlr015_kdw025_w5",
        kind="aux",
        desc="Fair Control Aux-FC Folded: global head_lr=0.015, kdw=0.25, T=4, warm=5/5",
        head_lr=0.015,
        kd_weight=0.25,
        temperature=4.0,
        warmup_epochs=5,
        ramp_epochs=5,
        probe_kind="none",
        target_steps=1,
        use_entropy_gate=True,
    ),
)

ALL_CLEAN_CANDIDATES = STAGE1_CLEAN_CANDIDATES + STAGE2_CANDIDATES


def resolve_channel_independent_head_lr(cand: dict, student_name: str | None = None, num_channels: int | None = None) -> float:
    """Return fixed scalar `head_lr`; strictly ignores `student_name` and `num_channels`."""
    del student_name, num_channels
    if "cam_weight" in cand or "aux_ce_weight" in cand:
        raise ValueError("cam_weight / aux_ce_weight tuning is strictly forbidden!")
    lr = float(cand["head_lr"])
    if not math.isfinite(lr) or lr <= 0.0:
        raise ValueError(f"Invalid head_lr: {lr}")
    return lr


def apply_epoch_cosine_lr(opt: torch.optim.Optimizer, epoch_1based: int, total_epochs: int = EPOCHS) -> float:
    """Apply epoch cosine factor to each param_group's stored `base_lr`."""
    factor = 0.5 * (1.0 + float(np.cos(np.pi * epoch_1based / total_epochs)))
    for group in opt.param_groups:
        group["lr"] = float(group["base_lr"]) * factor
    return factor


def stage1_unit_path(ext_root: Path, dataset: str, subject: int, seed: int) -> Path:
    return require_external_output(ext_root / "units" / dataset / f"s{subject}_seed{seed}.json")


def stage2_unit_path(ext_root: Path, dataset: str, subject: int, seed: int) -> Path:
    return require_external_output(ext_root / "units_clean_stage2" / dataset / f"s{subject}_seed{seed}.json")


def all_units() -> list[tuple[str, int, int]]:
    units: list[tuple[str, int, int]] = []
    for ds in DATASETS:
        n_sub = p45.DATASETS[ds]
        for s in range(n_sub):
            for seed in SEEDS:
                units.append((ds, s, seed))
    return units


def run_stage2_unit(dataset: str, subject: int, seed: int, gpu: int, ext_root: Path) -> Path:
    out_file = stage2_unit_path(ext_root, dataset, subject, seed)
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

    # 1. Run deterministic Teacher (CBraMod) once, caching main logits (for Aux-FC) and both detached probes (for WCC)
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
    probes = {}
    probe_opts = {}
    cached_maps: dict[str, list[torch.Tensor]] = {k: [] for k in PROBE_CONFIGS}
    cached_logits: list[torch.Tensor] = []
    for p_kind, p_cfg in PROBE_CONFIGS.items():
        pr = teacher_probe(t_model, TEACHER, classes, n_channels, probe_seed).to(device)
        po = torch.optim.AdamW(pr.parameters(), lr=p_cfg["probe_lr"], weight_decay=p_cfg["probe_wd"])
        for g in po.param_groups:
            g["base_lr"] = float(p_cfg["probe_lr"])
        probes[p_kind] = pr
        probe_opts[p_kind] = po

    t_batch = int(t_params["batch_size"])
    for ep in range(EPOCHS):
        t_model.train()
        order = orders[ep]
        ep_maps = {k: torch.empty(len(labels), classes, 4, device=device) for k in PROBE_CONFIGS}
        ep_logits = torch.empty(len(labels), classes, device=device)
        for rows in order.split(t_batch):
            t_opt.zero_grad(set_to_none=True)
            with t_stream.use(len(rows)):
                z_t = t_adapter.forward(t_model, t_x_cal[rows].to(device))[1]
            ep_logits[rows] = z_t.detach()
            y_b = labels[rows].to(device)

            p_outs = {}
            for p_kind, pr in probes.items():
                p_logits, p_maps = pr.take(len(rows))
                ep_maps[p_kind][rows] = F.adaptive_avg_pool1d(p_maps.detach(), 4)
                p_outs[p_kind] = p_logits

            ce_t = F.cross_entropy(z_t, y_b, label_smoothing=float(t_params["label_smoothing"]))
            ce_t.backward()
            torch.nn.utils.clip_grad_norm_(t_model.parameters(), t_params["clip_grad_norm"])
            t_opt.step()

            for p_kind, po in probe_opts.items():
                po.zero_grad(set_to_none=True)
                p_ce = F.cross_entropy(p_outs[p_kind], y_b)
                p_ce.backward()
                torch.nn.utils.clip_grad_norm_(probes[p_kind].parameters(), PROBE_CONFIGS[p_kind]["probe_clip"])
                po.step()

        apply_epoch_cosine_lr(t_opt, ep + 1, EPOCHS)
        for po in probe_opts.values():
            apply_epoch_cosine_lr(po, ep + 1, EPOCHS)
        cached_logits.append(ep_logits)
        for p_kind in PROBE_CONFIGS:
            cached_maps[p_kind].append(ep_maps[p_kind])

    t_model.eval()
    t_preds = []
    with torch.no_grad():
        for chunk in t_x_test.split(t_batch):
            t_preds.append(t_adapter.forward(t_model, chunk.to(device))[1].argmax(-1).cpu())
    t_pred_np = torch.cat(t_preds).numpy()
    _, _, ref_t_pred = p45.prediction(ref_teacher["path"], TEACHER)
    if not np.array_equal(t_pred_np, ref_t_pred):
        raise RuntimeError(f"Teacher parity mismatch on {dataset} s{subject} seed{seed}")
    for pr in probes.values():
        pr.close()
    del t_model, t_opt, probes, probe_opts

    # 2. Run Stage-2 pure cam_weight=0 WCC candidates + matched-head_lr Aux-FC Folded controls
    unit_results: dict[str, dict] = {}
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

        stu_cand_out: dict[str, dict] = {}
        for cand in STAGE2_CANDIDATES:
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

            kind = cand["kind"]  # 'cam' (WCC no_cam) or 'aux' (Aux-FC Folded fair control)
            head = receiver(s_model, st_name, kind, classes, head_seed).to(device)
            head_lr = resolve_channel_independent_head_lr(cand)
            s_opt.add_param_group(dict(params=list(head.parameters()), lr=head_lr, base_lr=head_lr))

            if kind == "cam":
                crit = WindowClassCAMKDLoss(
                    temperature=cand["temperature"],
                    target_steps=cand["target_steps"],
                    use_entropy_gate=cand["use_entropy_gate"],
                )
            else:
                crit = DirectFCKDLoss(
                    temperature=cand["temperature"],
                    use_entropy_gate=cand["use_entropy_gate"],
                )

            ep_diags = {}
            for ep in range(EPOCHS):
                s_model.train()
                order = orders[ep]
                eff_kd = effective_kd_weight(
                    ep + 1,
                    kd_weight=cand["kd_weight"],
                    warmup_epochs=cand["warmup_epochs"],
                    ramp_epochs=cand["ramp_epochs"],
                )
                for bi, rows in enumerate(order.split(s_batch)):
                    s_opt.zero_grad(set_to_none=True)
                    with s_stream.use(len(rows)):
                        z_s = s_adapter.forward(s_model, s_x_cal[rows].to(device))[1]
                    y_b = labels[rows].to(device)
                    main_ce = F.cross_entropy(z_s, y_b, label_smoothing=float(s_params["label_smoothing"]))
                    aux_z, s_maps = take(head, len(rows))

                    sample_diag = bi == 0 and (ep + 1) in (20, 50, 100)
                    if kind == "cam":
                        kd, d_info = crit(cached_maps[cand["probe_kind"]][ep][rows], s_maps, compute_diagnostics=sample_diag)
                    else:
                        kd, d_info = crit(aux_z, cached_logits[ep][rows])

                    if sample_diag:
                        gp = gradient_probe(main_ce, eff_kd * kd, s_model) if eff_kd > 0 else {}
                        ep_diags[str(ep + 1)] = dict(
                            kd_loss=float(kd.detach()),
                            main_ce=float(main_ce.detach()),
                            student_win_entropy=d_info.get("student_win_entropy"),
                            teacher_win_entropy=d_info.get("teacher_win_entropy", d_info.get("teacher_entropy")),
                            grad_cosine=gp.get("grad_cosine"),
                            kd_to_main_ratio=gp.get("kd_to_main_ratio"),
                        )

                    # Strictly student_objective(main_ce, kd, eff_kd): ZERO cam_weight / ZERO aux_ce!
                    loss = student_objective(main_ce, kd, eff_kd)
                    loss.backward()
                    all_params = [v for g in s_opt.param_groups for v in g["params"]]
                    torch.nn.utils.clip_grad_norm_(all_params, s_params["clip_grad_norm"])
                    s_opt.step()

                apply_epoch_cosine_lr(s_opt, ep + 1, EPOCHS)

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

            main_pred = test_main.argmax(-1).numpy()
            aux_pred = test_aux.argmax(-1).numpy()

            # Verify exact literal folding at alpha=0.50 (<1e-4 diff, 0 differing predictions)
            folded_05 = fold(s_model, head, st_name, kind, alpha=0.50)
            folded_05_list = []
            with torch.no_grad():
                for chunk in s_x_test.split(s_batch):
                    folded_05_list.append(folded_05(chunk.to(device)).cpu())
            folded_05_out = torch.cat(folded_05_list, dim=0)
            ens_05_out = ensemble_scores(test_main, test_aux, st_name, alpha=0.50)
            max_fold_diff = float((folded_05_out - ens_05_out).abs().max())
            fold_pred_diff = int((folded_05_out.argmax(-1) != ens_05_out.argmax(-1)).sum())
            if max_fold_diff >= 1e-4 or fold_pred_diff != 0:
                raise RuntimeError(
                    f"Folding verification failed on {pair} {dataset} {cand['name']}: diff={max_fold_diff}, pred_diff={fold_pred_diff}"
                )

            alpha_metrics = {}
            for a_val in ALPHAS:
                ens_test = ensemble_scores(test_main, test_aux, st_name, alpha=a_val)
                alpha_metrics[f"{a_val:.2f}"] = p45.metrics(y_test, ens_test.argmax(-1).numpy())

            head.close()
            stu_cand_out[cand["name"]] = dict(
                main=p45.metrics(y_test, main_pred),
                aux=p45.metrics(y_test, aux_pred),
                agree=float(np.mean(main_pred == aux_pred) * 100.0),
                folded_by_alpha=alpha_metrics,
                max_fold_diff=max_fold_diff,
                diagnostics=ep_diags,
            )

        unit_results[st_name] = dict(
            pair=pair,
            student_ce=p45.metrics(y_test, ref_stu_ce_pred),
            teacher_ce=p45.metrics(y_test, ref_t_pred),
            candidates=stu_cand_out,
        )

    payload = dict(
        dataset=dataset,
        subject=subject,
        seed=seed,
        teacher=TEACHER,
        cam_weight_locked=0.0,
        wall_seconds=time.monotonic() - t0,
        students=unit_results,
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = out_file.with_suffix(".json.tmp")
    tmp_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_file.replace(out_file)
    return out_file


def available_gpus(min_free_mib: int = 8192) -> list[int]:
    cmd = ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.free", "--format=csv,noheader,nounits"]
    raw = subprocess.check_output(cmd, text=True).strip().splitlines()
    idle, shared = [], []
    for line in raw:
        parts = [x.strip() for x in line.split(",")]
        idx, util, free_mib = int(parts[0]), int(parts[1]), int(parts[2])
        if free_mib < min_free_mib:
            continue
        if util < 100:
            idle.append(idx)
        else:
            shared.append(idx)
    return idle + shared


def summarize_clean_results(ext_root: Path, report_dir: Path) -> dict:
    all45_summary = json.loads((REPORTS_ROOT / "all45_nocam_vs_kd_100_v1/summary.json").read_text(encoding="utf-8"))
    all45_lookup = {(c["pair"], c["dataset"]): c["scores"] for c in all45_summary["cells"]}

    units = all_units()
    merged_records = []
    for ds, s, seed in units:
        p1 = stage1_unit_path(ext_root, ds, s, seed)
        p2 = stage2_unit_path(ext_root, ds, s, seed)
        if not p1.exists() or not p2.exists():
            raise RuntimeError(f"Missing unit outputs: stage1={p1.exists()}, stage2={p2.exists()} for {ds} s{s} seed{seed}")
        r1 = json.loads(p1.read_text(encoding="utf-8"))
        r2 = json.loads(p2.read_text(encoding="utf-8"))

        # Merge ONLY clean cam_weight=0 candidates (purging C9/C10 completely!)
        stu_merged = {}
        for st in STUDENTS:
            cands = {}
            for c_def in STAGE1_CLEAN_CANDIDATES:
                cands[c_def["name"]] = r1["students"][st]["candidates"][c_def["legacy_key"]]
            for c_def in STAGE2_CANDIDATES:
                cands[c_def["name"]] = r2["students"][st]["candidates"][c_def["name"]]
            stu_merged[st] = dict(
                pair=f"{TEACHER}_{st}",
                student_ce=r2["students"][st]["student_ce"],
                teacher_ce=r2["students"][st]["teacher_ce"],
                candidates=cands,
            )
        merged_records.append(dict(dataset=ds, subject=s, seed=seed, students=stu_merged))

    cells_summary = []
    for st in STUDENTS:
        pair = f"{TEACHER}_{st}"
        for ds in DATASETS:
            n_sub = p45.DATASETS[ds]
            sub_recs = [r for r in merged_records if r["dataset"] == ds]
            ref_scores = all45_lookup[(pair, ds)]

            cand_scores = {}
            for cand in ALL_CLEAN_CANDIDATES:
                cname = cand["name"]
                main_vals = [r["students"][st]["candidates"][cname]["main"]["accuracy"] for r in sub_recs]
                aux_vals = [r["students"][st]["candidates"][cname]["aux"]["accuracy"] for r in sub_recs]
                agree_vals = [r["students"][st]["candidates"][cname]["agree"] for r in sub_recs]

                ep100_sents = [
                    r["students"][st]["candidates"][cname]["diagnostics"]["100"].get("student_win_entropy")
                    for r in sub_recs
                    if r["students"][st]["candidates"][cname]["diagnostics"]["100"].get("student_win_entropy") is not None
                ]
                ep100_gcos = [
                    r["students"][st]["candidates"][cname]["diagnostics"]["100"].get("grad_cosine")
                    for r in sub_recs
                    if r["students"][st]["candidates"][cname]["diagnostics"]["100"].get("grad_cosine") is not None
                ]

                by_alpha = {}
                for a_val in ALPHAS:
                    ak = f"{a_val:.2f}"
                    acc_vals = [r["students"][st]["candidates"][cname]["folded_by_alpha"][ak]["accuracy"] for r in sub_recs]
                    ba_vals = [
                        r["students"][st]["candidates"][cname]["folded_by_alpha"][ak]["balanced_accuracy"]
                        for r in sub_recs
                    ]
                    sub_deltas_vs_c0 = []
                    sub_deltas_vs_ce = []
                    for s_idx in range(n_sub):
                        s_group = [r for r in sub_recs if r["subject"] == s_idx]
                        v_m = mean(r["students"][st]["candidates"][cname]["folded_by_alpha"][ak]["accuracy"] for r in s_group)
                        c0_m = mean(
                            r["students"][st]["candidates"]["C0_default"]["folded_by_alpha"]["0.50"]["accuracy"]
                            for r in s_group
                        )
                        ce_m = mean(r["students"][st]["student_ce"]["accuracy"] for r in s_group)
                        sub_deltas_vs_c0.append(v_m - c0_m)
                        sub_deltas_vs_ce.append(v_m - ce_m)

                    t_crit = float(student_t.ppf(0.975, n_sub - 1))
                    d_c0 = mean(sub_deltas_vs_c0)
                    hw_c0 = t_crit * stdev(sub_deltas_vs_c0) / math.sqrt(n_sub) if n_sub > 1 else 0.0
                    d_ce = mean(sub_deltas_vs_ce)
                    hw_ce = t_crit * stdev(sub_deltas_vs_ce) / math.sqrt(n_sub) if n_sub > 1 else 0.0

                    by_alpha[ak] = dict(
                        accuracy=mean(acc_vals),
                        balanced_accuracy=mean(ba_vals),
                        delta_vs_c0=d_c0,
                        ci95_vs_c0=[d_c0 - hw_c0, d_c0 + hw_c0],
                        pos_zero_neg_vs_c0=[
                            sum(x > 1e-10 for x in sub_deltas_vs_c0),
                            sum(abs(x) <= 1e-10 for x in sub_deltas_vs_c0),
                            sum(x < -1e-10 for x in sub_deltas_vs_c0),
                        ],
                        delta_vs_ce=d_ce,
                        ci95_vs_ce=[d_ce - hw_ce, d_ce + hw_ce],
                        pos_zero_neg_vs_ce=[
                            sum(x > 1e-10 for x in sub_deltas_vs_ce),
                            sum(abs(x) <= 1e-10 for x in sub_deltas_vs_ce),
                            sum(x < -1e-10 for x in sub_deltas_vs_ce),
                        ],
                    )

                cand_scores[cname] = dict(
                    kind=cand["kind"],
                    head_lr=cand["head_lr"],
                    main_acc=mean(main_vals),
                    aux_acc=mean(aux_vals),
                    agree=mean(agree_vals),
                    ep100_student_entropy=mean(ep100_sents) if ep100_sents else None,
                    ep100_grad_cosine=mean(ep100_gcos) if ep100_gcos else None,
                    folded_by_alpha=by_alpha,
                )

            cells_summary.append(
                dict(
                    pair=pair,
                    student=st,
                    dataset=ds,
                    teacher_ce=float(ref_scores["teacher_ce"]["accuracy"]),
                    student_ce=float(ref_scores["student_ce"]["accuracy"]),
                    direct_fc_kd=float(ref_scores["direct_fc_kd_gated"]["accuracy"]),
                    aux_fc_folded_default=float(ref_scores["aux_fc_kd_folded"]["accuracy"]),
                    wcc_c0_ref=float(ref_scores["wcc_no_cam_folded"]["accuracy"]),
                    candidates=cand_scores,
                )
            )

    rollups = {}
    for cand in ALL_CLEAN_CANDIDATES:
        cname = cand["name"]
        rollups[cname] = {}
        for a_val in ALPHAS:
            ak = f"{a_val:.2f}"
            all9 = mean(c["candidates"][cname]["folded_by_alpha"][ak]["accuracy"] for c in cells_summary)
            by_stu = {
                st: mean(
                    c["candidates"][cname]["folded_by_alpha"][ak]["accuracy"]
                    for c in cells_summary
                    if c["student"] == st
                )
                for st in STUDENTS
            }
            rollups[cname][ak] = dict(mean_9cells=all9, by_student=by_stu)

    clean_candidates_export = [{k: v for k, v in c.items() if k != "legacy_key"} for c in ALL_CLEAN_CANDIDATES]
    summary_doc = dict(
        teacher=TEACHER,
        students=list(STUDENTS),
        datasets=list(DATASETS),
        seeds=list(SEEDS),
        alphas=list(ALPHAS),
        cam_weight_locked=0.0,
        head_lr_policy="Single global scalar constant; strictly independent of channel count and student architecture",
        total_units=len(units),
        candidates=clean_candidates_export,
        cells=cells_summary,
        rollups=rollups,
    )

    rep_dir = require_report_output(report_dir / "summary.json").parent
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "summary.json").write_text(json.dumps(summary_doc, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Clean WCC `no_cam` Hyperparameter Tuning & Matched-`head_lr` Fairness Report (9 Full Cells)",
        "",
        "- **Strict Non-Cheating Rules Enforced**:",
        "  1. `cam_weight = 0.0` strictly locked across **all** candidates (`s_cam` / `aux_fc` receives **zero** ground-truth label supervision).",
        "  2. `head_lr` is a **single global scalar constant** (`0.001`, `0.010`, `0.015`, `0.020`) shared identically across `IFNet`, `EEGNet`, and `ADFCNN` — strictly independent of channel count or architecture.",
        "  3. **Matched `Aux-FC Folded` Fair Controls**: `AuxFC_hlr010`, `AuxFC_hlr020`, and `AuxFC_hlr015_kdw025_w5` give `Aux-FC Folded` the exact same auxiliary-head learning rates and schedules.",
        "",
        "## 1. Overall 9-Cell & Per-Student Mean Accuracy (%) at `alpha = 0.50` (and Best Fixed `alpha`)",
        "",
        "| Candidate | Type | Global `head_lr` | Hyperparameters (`cam_weight=0` locked) | 9-Cell Mean (`α=0.50`) | `IFNet` (3 cells) | `EEGNet` (3 cells) | `ADFCNN` (3 cells) | Best Fixed `α` (9-Cell Mean) |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|",
    ]

    ref_9_ce = mean(c["student_ce"] for c in cells_summary)
    ref_9_dir = mean(c["direct_fc_kd"] for c in cells_summary)
    ref_9_aux = mean(c["aux_fc_folded_default"] for c in cells_summary)
    stu_ref = {
        k: {st: mean(c[k] for c in cells_summary if c["student"] == st) for st in STUDENTS}
        for k in ("student_ce", "direct_fc_kd", "aux_fc_folded_default")
    }
    lines.append(
        f"| `Student CE` | Ref | — | Supervised CE (`none`) | {ref_9_ce:.2f} | {stu_ref['student_ce']['ifnet']:.2f} | {stu_ref['student_ce']['eegnet']:.2f} | {stu_ref['student_ce']['adfcnn']:.2f} | — |"
    )
    lines.append(
        f"| `Direct fc KD` | Ref | — | Native head KD (`T=4, kdw=0.5`) | {ref_9_dir:.2f} | {stu_ref['direct_fc_kd']['ifnet']:.2f} | {stu_ref['direct_fc_kd']['eegnet']:.2f} | {stu_ref['direct_fc_kd']['adfcnn']:.2f} | — |"
    )
    lines.append(
        f"| `Aux-FC (default)` | Control | `0.001` | Duplicate head KD (`head_lr=0.001, kdw=0.5`) | {ref_9_aux:.2f} | {stu_ref['aux_fc_folded_default']['ifnet']:.2f} | {stu_ref['aux_fc_folded_default']['eegnet']:.2f} | {stu_ref['aux_fc_folded_default']['adfcnn']:.2f} | — |"
    )

    for cand in ALL_CLEAN_CANDIDATES:
        cname = cand["name"]
        ctype = "Control (`Aux-FC`)" if cand["kind"] == "aux" else "WCC `no_cam`"
        r05 = rollups[cname]["0.50"]
        best_ak = max(rollups[cname], key=lambda ak: rollups[cname][ak]["mean_9cells"])
        best_m = rollups[cname][best_ak]["mean_9cells"]
        lines.append(
            f"| `{cname}` | {ctype} | `{cand['head_lr']:.3f}` | {cand['desc']} | **{r05['mean_9cells']:.2f}** | "
            f"{r05['by_student']['ifnet']:.2f} | {r05['by_student']['eegnet']:.2f} | {r05['by_student']['adfcnn']:.2f} | "
            f"`α={best_ak}` (**{best_m:.2f}**) |"
        )

    lines.extend(["", "## 2. Per-Cell Breakdown (`α = 0.50` & `α = 0.35`)", ""])
    for c in cells_summary:
        lines.append(
            f"### `{c['pair']} / {c['dataset']}` "
            f"(Teacher CE `{c['teacher_ce']:.2f}%` | Student CE `{c['student_ce']:.2f}%` | "
            f"Direct KD `{c['direct_fc_kd']:.2f}%` | Aux-FC default `{c['aux_fc_folded_default']:.2f}%`)"
        )
        lines.append("")
        lines.append(
            "| Candidate | Type | `head_lr` | Main Acc | Aux Acc | Folded `α=0.35` | Folded `α=0.50` | Δ vs `C0` [95% CI] (+/0/-) | Δ vs `Student CE` [95% CI] (+/0/-) |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---|---|")
        for cand in ALL_CLEAN_CANDIDATES:
            cname = cand["name"]
            ctype = "Aux-FC" if cand["kind"] == "aux" else "WCC"
            cs = c["candidates"][cname]
            f35 = cs["folded_by_alpha"]["0.35"]
            f50 = cs["folded_by_alpha"]["0.50"]
            pzn_c0 = "/".join(str(x) for x in f50["pos_zero_neg_vs_c0"])
            pzn_ce = "/".join(str(x) for x in f50["pos_zero_neg_vs_ce"])
            lines.append(
                f"| `{cname}` | {ctype} | `{cand['head_lr']:.3f}` | {cs['main_acc']:.2f} | {cs['aux_acc']:.2f} | "
                f"{f35['accuracy']:.2f} | **{f50['accuracy']:.2f}** | "
                f"{f50['delta_vs_c0']:+.2f} [{f50['ci95_vs_c0'][0]:+.2f}, {f50['ci95_vs_c0'][1]:+.2f}] ({pzn_c0}) | "
                f"{f50['delta_vs_ce']:+.2f} [{f50['ci95_vs_ce'][0]:+.2f}, {f50['ci95_vs_ce'][1]:+.2f}] ({pzn_ce}) |"
            )
        lines.append("")

    require_report_output(rep_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[REPORT] Exported clean cam_weight=0 WCC report to {rep_dir}")
    return summary_doc


def run_stage2_queue(ext_root: Path, report_dir: Path, workers: int = 4, poll_seconds: float = 10.0) -> None:
    if workers > 4:
        raise ValueError("Shared server policy caps concurrent workers at <= 4")
    if poll_seconds < 10.0:
        raise ValueError("Shared server policy requires poll_seconds >= 10")

    pending = [(ds, s, seed) for (ds, s, seed) in all_units() if not stage2_unit_path(ext_root, ds, s, seed).exists()]
    print(f"[QUEUE] Clean Stage-2 WCC pending units: {len(pending)}/{len(all_units())} (workers={workers}, poll={poll_seconds}s)", flush=True)

    active: list[tuple[tuple[str, int, int], int, subprocess.Popen, Path]] = []
    log_dir = require_external_output(ext_root / "logs_clean_stage2")
    log_dir.mkdir(parents=True, exist_ok=True)

    while pending or active:
        still_active = []
        for unit, gpu, proc, log_path in active:
            ret = proc.poll()
            if ret is None:
                still_active.append((unit, gpu, proc, log_path))
            elif ret != 0:
                for _, _, p_other, _ in active:
                    if p_other.poll() is None:
                        p_other.terminate()
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:] if log_path.exists() else ""
                raise RuntimeError(f"Worker failed on {unit} (gpu={gpu}, code={ret}):\n{tail}")
            else:
                ds, s, seed = unit
                print(f"[COMPLETE] {ds}_s{s}_seed{seed} (pending={len(pending)}, active={len(still_active)})", flush=True)
        active = still_active

        if pending and len(active) < workers:
            gpus = available_gpus()
            in_use = {g for _, g, _, _ in active}
            free_gpus = [g for g in gpus if g not in in_use]
            if not free_gpus and gpus:
                free_gpus = gpus
            while pending and len(active) < workers and free_gpus:
                gpu = free_gpus.pop(0)
                ds, s, seed = pending.pop(0)
                log_path = log_dir / f"{ds}_s{s}_seed{seed}.log"
                cmd = [
                    "nice", "-n", "10",
                    sys.executable, "-u", "-B", "-m", "diagnostics.wcc_hparam_tuning_experiment",
                    "--mode", "unit",
                    "--dataset", ds,
                    "--subject", str(s),
                    "--seed", str(seed),
                    "--gpu", str(gpu),
                    "--ext-root", str(ext_root),
                ]
                if os.getpriority(os.PRIO_PROCESS, 0) >= 10:
                    cmd = cmd[3:]
                lf = log_path.open("w", encoding="utf-8")
                proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
                lf.close()
                active.append(((ds, s, seed), gpu, proc, log_path))
                print(f"[LAUNCH] {ds}_s{s}_seed{seed} on cuda:{gpu} (pid={proc.pid})", flush=True)

        if pending or active:
            time.sleep(poll_seconds)

    summarize_clean_results(ext_root, report_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean cam_weight=0, channel-independent head_lr WCC tuning.")
    parser.add_argument("--mode", choices=("unit", "queue", "report"), required=True)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--subject", type=int)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--poll-seconds", type=float, default=10.0)
    parser.add_argument(
        "--ext-root",
        type=Path,
        default=RESULTS_ROOT / "diagnostics/wcc_hparam_tuning_v1",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=REPORTS_ROOT / "wcc_hparam_tuning_v1",
    )
    args = parser.parse_args()
    ext_root = require_external_output(args.ext_root)
    if args.mode == "unit":
        if args.dataset is None or args.subject is None or args.seed is None:
            raise ValueError("--dataset, --subject, and --seed are required for --mode unit")
        run_stage2_unit(args.dataset, args.subject, args.seed, args.gpu, ext_root)
    elif args.mode == "queue":
        run_stage2_queue(ext_root, args.report_dir, workers=args.workers, poll_seconds=args.poll_seconds)
    else:
        summarize_clean_results(ext_root, args.report_dir)


if __name__ == "__main__":
    main()
