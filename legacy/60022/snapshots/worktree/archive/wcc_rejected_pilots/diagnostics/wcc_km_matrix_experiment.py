"""Empirical benchmark of arbitrary Kx6 and Kx12 auxiliary projection matrices vs WCC KxT.

Evaluates a clean 2x2x2 factorial matrix across all 9 full cells
(`CBraMod x {IFNet, EEGNet, ADFCNN} x {BNCI2014001, BNCI2014001-4, BNCI2014004}`,
seeds `666/667/668` = 81 units = 243 runs/arm):

  Factors:
    - Matrix width M in {6, 12} (comparing against WCC KxT with M=4 and Aux-FC Kx1)
    - Teacher KxM probe:
        * `FreeT`: Unrestricted single `nn.Linear(F_T -> K*M)` on flattened teacher features
        * `GrpT`:  Disjoint feature-group slices (`tensor_split(F_T, M)` -> M separate `Linear(chunk -> K)`)
    - Student KxM head (all `<1e-4` zero-overhead single-layer folded at `alpha=0.50`):
        * `FlatS` (`head_lr=1x`):  `nn.Linear(D_S*T_S -> K*M)` on exact native classifier input (generalizes Aux-FC)
        * `PoolS` (`head_lr=20x`): `mean_t(F_S) -> nn.Linear(D_S -> K*M)` (matches WCC D_S bottleneck & 20x lr)

All arms strictly enforce `aux_ce_weight = 0.0`, `kd_weight = 0.50` (untouched baseline default),
`T = 4.0`, `warmup/ramp = 5/5`, `probe = (3e-4, 0.10)`, `alpha = 0.50`, 1 CPU thread, `nice >= 10`.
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
import copy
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
from torch import nn
from torch.nn import functional as F

import config
from collab.all45_nocam_vs_kd import classifier, ensemble_scores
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

GLOBAL_KD_WEIGHT = 0.50
GLOBAL_TEMP = 4.0
GLOBAL_WARMUP = 5
GLOBAL_RAMP = 5
GLOBAL_PROBE_LR = 0.0003
GLOBAL_PROBE_WD = 0.10
GLOBAL_ALPHA = 0.50

TEACHER_PROBES = (
    dict(key="free_6", mode="free", m=6, seed_offset=931001),
    dict(key="free_12", mode="free", m=12, seed_offset=931002),
    dict(key="grp_6", mode="grouped", m=6, seed_offset=931003),
    dict(key="grp_12", mode="grouped", m=12, seed_offset=931004),
)

ARMS = (
    dict(name="FreeT_FlatS_K6", probe="free_6", student_mode="flat", m=6, head_lr_mult=1.0,
         desc="Free Linear Teacher Kx6 + Flat Linear Student Kx6 (hlr=1x)"),
    dict(name="FreeT_FlatS_K12", probe="free_12", student_mode="flat", m=12, head_lr_mult=1.0,
         desc="Free Linear Teacher Kx12 + Flat Linear Student Kx12 (hlr=1x)"),
    dict(name="FreeT_PoolS_K6", probe="free_6", student_mode="pool", m=6, head_lr_mult=20.0,
         desc="Free Linear Teacher Kx6 + Time-Pooled Linear Student Kx6 (hlr=20x)"),
    dict(name="FreeT_PoolS_K12", probe="free_12", student_mode="pool", m=12, head_lr_mult=20.0,
         desc="Free Linear Teacher Kx12 + Time-Pooled Linear Student Kx12 (hlr=20x)"),
    dict(name="GrpT_FlatS_K6", probe="grp_6", student_mode="flat", m=6, head_lr_mult=1.0,
         desc="Grouped Non-Degenerate Teacher Kx6 + Flat Linear Student Kx6 (hlr=1x)"),
    dict(name="GrpT_FlatS_K12", probe="grp_12", student_mode="flat", m=12, head_lr_mult=1.0,
         desc="Grouped Non-Degenerate Teacher Kx12 + Flat Linear Student Kx12 (hlr=1x)"),
    dict(name="GrpT_PoolS_K6", probe="grp_6", student_mode="pool", m=6, head_lr_mult=20.0,
         desc="Grouped Non-Degenerate Teacher Kx6 + Time-Pooled Linear Student Kx6 (hlr=20x)"),
    dict(name="GrpT_PoolS_K12", probe="grp_12", student_mode="pool", m=12, head_lr_mult=20.0,
         desc="Grouped Non-Degenerate Teacher Kx12 + Time-Pooled Linear Student Kx12 (hlr=20x)"),
)

EXT_ROOT = require_external_output(RESULTS_ROOT / "diagnostics/wcc_km_matrix_v1")
REPORT_DIR = require_report_output(REPORTS_ROOT / "wcc_km_matrix_v1/summary.json").parent


def apply_cosine_lr(opt: torch.optim.Optimizer, epoch_1based: int, total_epochs: int = EPOCHS) -> None:
    factor = 0.5 * (1.0 + float(np.cos(np.pi * epoch_1based / total_epochs)))
    for g in opt.param_groups:
        g["lr"] = float(g["base_lr"]) * factor


class DetachedKMTeacherProbe(nn.Module):
    """Detached CBraMod linear probe outputting [B, K, M] via either free or disjoint-grouped linear map."""

    def __init__(self, in_features: int, num_classes: int, m: int, mode: str, seed: int):
        super().__init__()
        if mode not in ("free", "grouped"):
            raise ValueError(f"Unsupported probe mode: {mode}")
        if m < 1 or in_features < m:
            raise ValueError(f"Invalid in_features={in_features} for m={m}")
        self.in_features = int(in_features)
        self.num_classes = int(num_classes)
        self.m = int(m)
        self.mode = mode
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            if mode == "free":
                self.proj = nn.Linear(in_features, num_classes * m)
            else:
                # Split F_T into M disjoint contiguous chunks; each chunk has its own Linear(chunk -> K)
                base, rem = divmod(in_features, m)
                self.chunk_sizes = [base + (1 if i < rem else 0) for i in range(m)]
                self.heads = nn.ModuleList([nn.Linear(sz, num_classes) for sz in self.chunk_sizes])

    def forward(self, feat_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = feat_flat.detach()
        b = x.shape[0]
        if self.mode == "free":
            maps = self.proj(x).view(b, self.num_classes, self.m)
        else:
            chunks = torch.split(x, self.chunk_sizes, dim=1)
            maps = torch.stack([hd(ch) for hd, ch in zip(self.heads, chunks)], dim=-1)
        return maps.mean(dim=-1), maps


class StudentKMHead(nn.Module):
    """Auxiliary linear projection outputting [B, K, M] from student penultimate features, with exact folding."""

    def __init__(self, model: nn.Module, architecture: str, num_classes: int, m: int, mode: str, seed: int):
        super().__init__()
        if architecture not in STUDENTS:
            raise ValueError(f"Unsupported student: {architecture}")
        if mode not in ("flat", "pool"):
            raise ValueError(f"Unsupported student head mode: {mode}")
        self.architecture = architecture
        self.num_classes = int(num_classes)
        self.m = int(m)
        self.mode = mode
        native = classifier(model, architecture)

        if architecture == "adfcnn":
            d_dim = int(native.in_channels)
            t_steps = int(native.kernel_size[1])
            flat_dim = d_dim * t_steps
            has_bias = native.bias is not None
        else:
            flat_dim = int(native.in_features)
            d_dim = int(model.stem.out_planes) if architecture == "ifnet" else 16
            if flat_dim % d_dim != 0:
                raise ValueError(f"Incompatible flat_dim={flat_dim}, d_dim={d_dim}")
            t_steps = flat_dim // d_dim
            has_bias = native.bias is not None

        self.d_dim = d_dim
        self.t_steps = t_steps
        self.flat_dim = flat_dim
        in_dim = flat_dim if mode == "flat" else d_dim

        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            self.linear = nn.Linear(in_dim, num_classes * m, bias=has_bias)

        self._feature = None
        if mode == "flat":
            # Exact input tensor feeding the native classifier (matches AuxFC / ADFReceiver)
            self._handle = native.register_forward_pre_hook(self._capture_pre)
        else:
            if architecture == "adfcnn":
                self._handle = native.register_forward_pre_hook(self._capture_pre)
            elif architecture == "ifnet":
                self._handle = model.stem.register_forward_hook(self._capture_post)
            else:
                self._handle = model.pooling3.register_forward_hook(self._capture_post)

    def _capture_pre(self, _module, inputs):
        self._feature = inputs[0]

    def _capture_post(self, _module, _inputs, output):
        self._feature = output

    def take(self, batch: int) -> tuple[torch.Tensor, torch.Tensor]:
        feat, self._feature = self._feature, None
        if feat is None or feat.shape[0] != batch:
            raise ValueError(f"StudentKMHead missing feature for batch={batch}")
        if self.mode == "flat":
            x = feat.reshape(batch, -1)
        else:
            if self.architecture in ("eegnet", "adfcnn"):
                if feat.ndim != 4 or feat.shape[2] != 1:
                    raise ValueError(f"Expected [B,D,1,T] for {self.architecture}, got {tuple(feat.shape)}")
                feat = feat.squeeze(2)
            if feat.ndim != 3 or feat.shape[1] != self.d_dim:
                raise ValueError(f"Expected [B,{self.d_dim},T], got {tuple(feat.shape)}")
            x = feat.mean(dim=-1)
        maps = self.linear(x).view(batch, self.num_classes, self.m)
        return maps.mean(dim=-1), maps

    def close(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self._feature = None


def fold_km_head(model: nn.Module, head: StudentKMHead, alpha: float = GLOBAL_ALPHA) -> nn.Module:
    """Fold StudentKMHead (flat or pool, KxM) with zero extra parameters/FLOPs into native single-layer head."""
    if any(m.training for m in model.modules()):
        raise ValueError("Folding requires model.eval()")
    if not (math.isfinite(alpha) and 0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")

    arch = head.architecture
    native = classifier(model, arch)
    merged = copy.deepcopy(model, {id(head): head})
    for m in merged.modules():
        m._forward_hooks.clear()
        m._forward_pre_hooks.clear()
        m._backward_hooks.clear()
    target = classifier(merged, arch)

    k, m_slots, d_dim, t_steps = head.num_classes, head.m, head.d_dim, head.t_steps
    with torch.no_grad():
        w_nat = native.weight.detach()
        if arch == "ifnet":
            w_nat = torch.renorm(w_nat, p=2, dim=0, maxnorm=native.max_norm)
            target.max_norm = float("inf")

        w_head = head.linear.weight.detach().to(w_nat)
        if head.mode == "flat":
            w_avg = w_head.view(k, m_slots, head.flat_dim).mean(dim=1).reshape_as(w_nat)
        else:
            w_d = w_head.view(k, m_slots, d_dim).mean(dim=1)  # [K, D]
            if arch == "adfcnn":
                w_avg = (w_d[:, :, None, None].expand_as(w_nat)) / float(t_steps)
            else:
                w_avg = ((w_d.unsqueeze(-1).expand(k, d_dim, t_steps)) / float(t_steps)).reshape_as(w_nat)

        target.weight.copy_((1.0 - alpha) * w_nat + alpha * w_avg)

        if target.bias is not None:
            b_avg = head.linear.bias.detach().to(target.bias).view(k, m_slots).mean(dim=1)
            target.bias.copy_((1.0 - alpha) * native.bias.detach() + alpha * b_avg)
    return merged.eval()


def _setup_device(gpu: int) -> torch.device:
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if torch.__version__ != "2.1.0+cu118" or os.getpriority(os.PRIO_PROCESS, 0) < 10:
        raise RuntimeError(f"Requires torch 2.1.0+cu118 and nice>=10, got {torch.__version__}, nice={os.getpriority(os.PRIO_PROCESS, 0)}")
    return device


def _run_teacher_with_all_probes(
    dataset: str,
    split: dict,
    classes: int,
    seed: int,
    device: torch.device,
    ref_teacher: dict,
    protocol: dict,
    orders: list[torch.Tensor],
) -> tuple[dict[str, list[torch.Tensor]], dict[str, dict], float]:
    """Run CBraMod ONCE for 100 epochs and train all 4 detached KxM probes simultaneously."""
    t_adapter, t_model, t_stream, _ = build_ce_replay(
        TEACHER, dataset, split, classes, seed, device, ref_teacher, protocol
    )
    t_x_cal, t_x_test, _ = f.prepare_input(TEACHER, dataset, split, t_adapter)
    t_native = ref_teacher["parameters"]
    t_cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[t_native["optimizer_type"]]
    t_lr = float(t_native["lr"])
    t_opt = t_cls(
        t_model.parameters(),
        lr=t_lr,
        weight_decay=float(t_native["weight_decay"]),
        eps=float(t_native["optimizer_eps"]),
        betas=tuple(t_native["optimizer_betas"]),
    )
    for g in t_opt.param_groups:
        g["base_lr"] = t_lr

    # Hook CBraMod backbone once to capture detached [B, C, 4, 200]
    captured = {"feat": None}
    handle = t_model.backbone.register_forward_hook(lambda _m, _inp, out: captured.__setitem__("feat", out.detach()))

    in_channels = int(split["x_cal_raw"].shape[1])
    flat_t_dim = in_channels * 4 * 200

    cpu_before = torch.get_rng_state().clone()
    cuda_before = torch.cuda.get_rng_state(device).clone()
    probes: dict[str, DetachedKMTeacherProbe] = {}
    probe_opts: dict[str, torch.optim.Optimizer] = {}
    for pc in TEACHER_PROBES:
        pr = DetachedKMTeacherProbe(
            in_features=flat_t_dim,
            num_classes=classes,
            m=pc["m"],
            mode=pc["mode"],
            seed=seed + int(pc["seed_offset"]) + int(protocol["model_seed_offsets"][TEACHER]),
        ).to(device)
        opt = torch.optim.AdamW(pr.parameters(), lr=GLOBAL_PROBE_LR, weight_decay=GLOBAL_PROBE_WD)
        for g in opt.param_groups:
            g["base_lr"] = GLOBAL_PROBE_LR
        probes[pc["key"]] = pr
        probe_opts[pc["key"]] = opt

    if not (torch.equal(cpu_before, torch.get_rng_state()) and torch.equal(cuda_before, torch.cuda.get_rng_state(device))):
        raise ValueError("Probe initialization altered native RNG!")

    labels = torch.as_tensor(split["y_cal"], dtype=torch.long)
    t_batch = int(t_native["batch_size"])
    maps_series: dict[str, list[torch.Tensor]] = {pc["key"]: [] for pc in TEACHER_PROBES}

    for ep in range(EPOCHS):
        t_model.train()
        order = orders[ep]
        ep_bufs = {
            pc["key"]: torch.empty(len(labels), classes, pc["m"], device=device)
            for pc in TEACHER_PROBES
        }
        for rows in order.split(t_batch):
            t_opt.zero_grad(set_to_none=True)
            with t_stream.use(len(rows)):
                z_t = t_adapter.forward(t_model, t_x_cal[rows].to(device))[1]
            feat = captured["feat"]
            captured["feat"] = None
            if feat is None or feat.ndim != 4 or feat.shape[2:] != (4, 200):
                raise ValueError(f"Expected CBraMod [B,C,4,200], got {None if feat is None else tuple(feat.shape)}")
            feat_flat = feat.reshape(len(rows), -1).detach()

            y_b = labels[rows].to(device)
            ce = F.cross_entropy(z_t, y_b, label_smoothing=float(t_native["label_smoothing"]))
            ce.backward()
            torch.nn.utils.clip_grad_norm_(t_model.parameters(), t_native["clip_grad_norm"])
            t_opt.step()

            for pc in TEACHER_PROBES:
                k_name = pc["key"]
                p_opt = probe_opts[k_name]
                p_opt.zero_grad(set_to_none=True)
                p_logits, p_maps = probes[k_name](feat_flat)
                ep_bufs[k_name][rows] = p_maps.detach()
                F.cross_entropy(p_logits, y_b).backward()
                torch.nn.utils.clip_grad_norm_(probes[k_name].parameters(), 1.0)
                p_opt.step()

        apply_cosine_lr(t_opt, ep + 1, EPOCHS)
        for p_opt in probe_opts.values():
            apply_cosine_lr(p_opt, ep + 1, EPOCHS)
        for k_name, buf in ep_bufs.items():
            maps_series[k_name].append(buf)

    # Verify teacher exact CE parity + compute epoch-100 probe diversity diagnostics
    t_model.eval()
    t_parts = []
    with torch.no_grad():
        for chunk in t_x_test.split(t_batch):
            t_parts.append(t_adapter.forward(t_model, chunk.to(device))[1].argmax(-1).cpu())
    t_pred = torch.cat(t_parts).numpy()
    _, y_ref, base_pred = p45.prediction(ref_teacher["path"], TEACHER)
    if not np.array_equal(t_pred, base_pred):
        raise ValueError(f"Teacher replay deviated from frozen CE ({int(np.count_nonzero(t_pred != base_pred))} diffs)")
    t_acc = p45.metrics(y_ref, t_pred)["accuracy"]

    probe_diags: dict[str, dict] = {}
    with torch.no_grad():
        for pc in TEACHER_PROBES:
            k_name = pc["key"]
            last_maps = maps_series[k_name][-1]  # [N_cal, K, M]
            p1 = F.softmax(last_maps, dim=1)
            col_std = float(p1.std(dim=-1).mean())
            ent = float((-(p1 * p1.clamp_min(1e-12).log()).sum(dim=1)).mean())
            # Also measure mean pairwise cosine similarity of column logit vectors
            normed = F.normalize(last_maps - last_maps.mean(dim=1, keepdim=True), dim=1, eps=1e-8)
            gram = torch.bmm(normed.transpose(1, 2), normed)  # [N, M, M]
            m_val = pc["m"]
            off_diag = (gram.sum(dim=(1, 2)) - gram.diagonal(dim1=1, dim2=2).sum(dim=1)) / (m_val * (m_val - 1))
            probe_diags[k_name] = dict(
                col_prob_std_ep100=col_std,
                col_entropy_ep100=ent,
                col_offdiag_cos_ep100=float(off_diag.mean()),
            )

    handle.remove()
    del t_model, t_opt, probes, probe_opts
    return maps_series, probe_diags, t_acc


def _run_student_arm(
    student_name: str,
    arm: dict,
    dataset: str,
    split: dict,
    classes: int,
    seed: int,
    device: torch.device,
    ref_student: dict,
    protocol: dict,
    orders: list[torch.Tensor],
    teacher_maps_series: list[torch.Tensor],
) -> dict:
    s_adapter, s_model, s_stream, _ = build_ce_replay(
        student_name, dataset, split, classes, seed, device, ref_student, protocol
    )
    s_x_cal, s_x_test, _ = f.prepare_input(student_name, dataset, split, s_adapter)
    s_native = ref_student["parameters"]
    s_cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[s_native["optimizer_type"]]
    base_lr = float(s_native["lr"])
    s_opt = s_cls(
        s_model.parameters(),
        lr=base_lr,
        weight_decay=float(s_native["weight_decay"]),
        eps=float(s_native["optimizer_eps"]),
        betas=tuple(s_native["optimizer_betas"]),
    )
    s_opt.param_groups[0]["base_lr"] = base_lr

    cpu_before = torch.get_rng_state().clone()
    cuda_before = torch.cuda.get_rng_state(device).clone()
    head = StudentKMHead(
        model=s_model,
        architecture=student_name,
        num_classes=classes,
        m=int(arm["m"]),
        mode=str(arm["student_mode"]),
        seed=seed + 910007 + int(protocol["model_seed_offsets"][student_name]),
    ).to(device)
    head_lr = base_lr * float(arm["head_lr_mult"])
    s_opt.add_param_group(dict(params=list(head.parameters()), lr=head_lr, base_lr=head_lr))
    if not (torch.equal(cpu_before, torch.get_rng_state()) and torch.equal(cuda_before, torch.cuda.get_rng_state(device))):
        raise ValueError("StudentKMHead initialization altered native RNG!")

    crit = WindowClassCAMKDLoss(
        temperature=GLOBAL_TEMP,
        target_steps=int(arm["m"]),
        use_entropy_gate=True,
    )
    labels = torch.as_tensor(split["y_cal"], dtype=torch.long)
    s_batch = int(s_native["batch_size"])

    for ep in range(EPOCHS):
        s_model.train()
        order = orders[ep]
        ep_maps = teacher_maps_series[ep]
        eff_kdw = effective_kd_weight(
            ep + 1,
            kd_weight=GLOBAL_KD_WEIGHT,
            warmup_epochs=GLOBAL_WARMUP,
            ramp_epochs=GLOBAL_RAMP,
        )
        for rows in order.split(s_batch):
            s_opt.zero_grad(set_to_none=True)
            with s_stream.use(len(rows)):
                z_s = s_adapter.forward(s_model, s_x_cal[rows].to(device))[1]
            y_b = labels[rows].to(device)
            main_ce = F.cross_entropy(z_s, y_b, label_smoothing=float(s_native["label_smoothing"]))
            _, s_maps = head.take(len(rows))
            kd, _ = crit(ep_maps[rows], s_maps, compute_diagnostics=False)
            loss = main_ce + eff_kdw * kd
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss on {student_name}/{arm['name']}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [v for g in s_opt.param_groups for v in g["params"]],
                s_native["clip_grad_norm"],
            )
            s_opt.step()
        apply_cosine_lr(s_opt, ep + 1, EPOCHS)

    # Exact zero-overhead single-head linear folding verification
    s_model.eval()
    native_folded = fold_km_head(s_model, head, alpha=GLOBAL_ALPHA)
    if sum(v.numel() for v in native_folded.parameters()) != sum(v.numel() for v in s_model.parameters()):
        raise ValueError("Folded parameter count mismatch!")

    raw_scores = {}
    raw_handles = []
    if student_name == "adfcnn":
        raw_handles = [
            classifier(s_model, student_name).register_forward_hook(
                lambda _m, _x, z: raw_scores.update(main=z.detach().flatten(1))
            ),
            classifier(native_folded, student_name).register_forward_hook(
                lambda _m, _x, z: raw_scores.update(folded=z.detach().flatten(1))
            ),
        ]

    main_parts, aux_parts, folded_parts = [], [], []
    max_diff = 0.0
    max_out_diff = 0.0
    diff_preds = 0
    with torch.no_grad():
        for chunk in s_x_test.split(s_batch):
            c_dev = chunk.to(device)
            z_main = s_adapter.forward(s_model, c_dev)[1]
            z_aux, _ = head.take(len(chunk))
            z_avg = ensemble_scores(z_main, z_aux, student_name, GLOBAL_ALPHA)
            z_fold = native_folded(c_dev)

            out_diff = float((z_fold - z_avg).abs().max())
            lin_avg = ((1.0 - GLOBAL_ALPHA) * raw_scores["main"] + GLOBAL_ALPHA * z_aux) if student_name == "adfcnn" else z_avg
            lin_fold = raw_scores["folded"] if student_name == "adfcnn" else z_fold
            lin_diff = float((lin_fold - lin_avg).abs().max())
            d_cnt = int((z_fold.argmax(-1) != z_avg.argmax(-1)).sum())
            if lin_diff >= 1e-4 or out_diff >= 1e-4 or d_cnt != 0:
                raise ValueError(f"Folding check failed: lin_diff={lin_diff}, out_diff={out_diff}, diff_preds={d_cnt}")
            max_diff = max(max_diff, lin_diff)
            max_out_diff = max(max_out_diff, out_diff)
            diff_preds += d_cnt

            main_parts.append(z_main.argmax(-1).cpu())
            aux_parts.append(z_aux.argmax(-1).cpu())
            folded_parts.append(z_fold.argmax(-1).cpu())

    for h in raw_handles:
        h.remove()
    head.close()

    y_test = split["y_test"]
    main_m = p45.metrics(y_test, torch.cat(main_parts).numpy())
    aux_m = p45.metrics(y_test, torch.cat(aux_parts).numpy())
    fold_m = p45.metrics(y_test, torch.cat(folded_parts).numpy())
    return dict(
        main_acc=main_m["accuracy"],
        main_ba=main_m["balanced_accuracy"],
        aux_acc=aux_m["accuracy"],
        folded_acc=fold_m["accuracy"],
        folded_ba=fold_m["balanced_accuracy"],
        max_abs_logit_diff=max_diff,
        max_abs_out_diff=max_out_diff,
        differing_predictions=diff_preds,
    )


def unit_path(dataset: str, subject: int, seed: int) -> Path:
    return require_external_output(EXT_ROOT / "units" / f"{dataset}_s{subject}_seed{seed}.json")


def run_unit(dataset: str, subject: int, seed: int, gpu: int) -> dict:
    out_path = unit_path(dataset, subject, seed)
    if out_path.exists():
        return json.loads(out_path.read_text(encoding="utf-8"))

    t0 = time.monotonic()
    device = _setup_device(gpu)
    frozen = p45.read(p45.ROOT / "frozen.json")
    protocol = frozen["protocol"]

    random.seed(seed)
    np.random.seed(seed)
    _, split, _, _ = f.data_for(dataset, subject, seed, protocol)
    classes = int(config.load_dataset_config(dataset)["num_classes"])
    gen = torch.Generator().manual_seed(seed + int(protocol["shuffle_seed_offset"]))
    orders = [torch.randperm(len(split["y_cal"]), generator=gen) for _ in range(EPOCHS)]

    ref_teacher = frozen["references"][p45.ref_key(f"{TEACHER}_{STUDENTS[0]}", dataset, subject, seed)]["ce"][TEACHER]
    maps_series, probe_diags, t_acc = _run_teacher_with_all_probes(
        dataset, split, classes, seed, device, ref_teacher, protocol, orders
    )

    students_res: dict[str, dict[str, dict]] = {}
    for st in STUDENTS:
        ref_student = frozen["references"][p45.ref_key(f"{TEACHER}_{st}", dataset, subject, seed)]["ce"][st]
        _, y_ref, base_pred = p45.prediction(ref_student["path"], st)
        stu_ce_acc = p45.metrics(y_ref, base_pred)["accuracy"]
        students_res[st] = dict(student_ce_acc=stu_ce_acc, arms={})
        for arm in ARMS:
            res = _run_student_arm(
                student_name=st,
                arm=arm,
                dataset=dataset,
                split=split,
                classes=classes,
                seed=seed,
                device=device,
                ref_student=ref_student,
                protocol=protocol,
                orders=orders,
                teacher_maps_series=maps_series[arm["probe"]],
            )
            students_res[st]["arms"][arm["name"]] = res

    doc = dict(
        dataset=dataset,
        subject=subject,
        seed=seed,
        teacher_acc=t_acc,
        probe_diagnostics=probe_diags,
        students=students_res,
        wall_seconds=time.monotonic() - t0,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=2), encoding="utf-8")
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


def all_units() -> list[tuple[str, int, int]]:
    return [(ds, s, z) for ds in DATASETS for s in range(p45.DATASETS[ds]) for z in SEEDS]


def run_queue(workers: int = 4, poll_seconds: float = 10.0) -> None:
    if workers > 4:
        raise ValueError("Shared server policy caps workers <= 4")
    if poll_seconds < 10.0:
        raise ValueError("Shared server policy requires poll_seconds >= 10")
    units = all_units()
    pending = [u for u in units if not unit_path(*u).exists()]
    print(f"[KM-QUEUE] Pending units: {len(pending)}/{len(units)} (workers={workers}, poll={poll_seconds}s)", flush=True)
    log_dir = require_external_output(EXT_ROOT / "logs/units")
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
                    print(f"[OOM-RETRY #{oom_retries[u]}] {u} on cuda:{gpu}", flush=True)
                    pending.append(u)
                else:
                    for _, _, po, _ in active:
                        if po.poll() is None:
                            po.terminate()
                    raise RuntimeError(f"Unit failed {u} on cuda:{gpu} (code={ret}):\n{tail}")
            else:
                if not unit_path(*u).exists():
                    raise RuntimeError(f"Unit exited 0 without saving json: {u}")
                print(f"[COMPLETE] {u[0]}_s{u[1]}_seed{u[2]} (pending={len(pending)}, active={len(still)})", flush=True)
        active = still

        if pending and len(active) < workers:
            gpus = available_gpus()
            used = {g for _, g, _, _ in active}
            free = [g for g in gpus if g not in used]
            while pending and len(active) < workers and free:
                gpu = free.pop(0)
                u = pending.pop(0)
                lp = log_dir / f"{u[0]}_s{u[1]}_seed{u[2]}.log"
                base = [
                    sys.executable, "-u", "-B", "-m", "diagnostics.wcc_km_matrix_experiment",
                    "--mode", "unit", "--dataset", u[0], "--subject", str(u[1]), "--seed", str(u[2]), "--gpu", str(gpu),
                ]
                cmd = base if os.getpriority(os.PRIO_PROCESS, 0) >= 10 else ["nice", "-n", "10", *base]
                lf = lp.open("w", encoding="utf-8")
                proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
                lf.close()
                active.append((u, gpu, proc, lp))
                print(f"[LAUNCH] {u[0]}_s{u[1]}_seed{u[2]} on cuda:{gpu} (pid={proc.pid})", flush=True)
        if pending or active:
            time.sleep(poll_seconds)

    print("[KM-QUEUE] All 81/81 units completed! Generating summary report...", flush=True)
    export_report()


def _paired_ci(deltas: list[float]) -> dict:
    n = len(deltas)
    m = mean(deltas)
    hw = float(student_t.ppf(0.975, n - 1)) * stdev(deltas) / math.sqrt(n) if n > 1 else 0.0
    return dict(
        mean=m,
        ci95=[m - hw, m + hw],
        pos=sum(d > 1e-10 for d in deltas),
        zero=sum(abs(d) <= 1e-10 for d in deltas),
        neg=sum(d < -1e-10 for d in deltas),
    )


def export_report() -> dict:
    docs = [json.loads(unit_path(*u).read_text(encoding="utf-8")) for u in all_units()]
    base45 = json.loads((REPORTS_ROOT / "all45_nocam_vs_kd_100_v1/summary.json").read_text(encoding="utf-8"))
    base_map = {(c["pair"], c["dataset"]): c for c in base45["cells"]}

    # Load exact per-subject 3-seed means of Fixed_kdw050 (WCC KxT, M=4) from wcc_learnable_kdw_v1
    kxt_ref_path = REPORTS_ROOT / "wcc_learnable_kdw_v1/summary.json"
    kxt_summary = json.loads(kxt_ref_path.read_text(encoding="utf-8")) if kxt_ref_path.exists() else None

    # Load Fixed_kdw050 per-unit results from wcc_fixed_kdw050_all45_v1 for exact subject deltas vs WCC KxT
    kxt_all45_path = REPORTS_ROOT / "wcc_fixed_kdw050_all45_100_v1/summary.json"
    kxt_all45 = json.loads(kxt_all45_path.read_text(encoding="utf-8")) if kxt_all45_path.exists() else None
    kxt_cell_acc = {}
    if kxt_all45:
        for c in kxt_all45["cells"]:
            if c["teacher"] == TEACHER:
                kxt_cell_acc[(c["student"], c["dataset"])] = float(c["scores"]["wcc_tuned_folded"]["accuracy"])

    # Aggregate probe diagnostics across 81 units
    probe_summary = {}
    for pc in TEACHER_PROBES:
        k_name = pc["key"]
        probe_summary[k_name] = dict(
            col_prob_std_ep100=mean(d["probe_diagnostics"][k_name]["col_prob_std_ep100"] for d in docs),
            col_entropy_ep100=mean(d["probe_diagnostics"][k_name]["col_entropy_ep100"] for d in docs),
            col_offdiag_cos_ep100=mean(d["probe_diagnostics"][k_name]["col_offdiag_cos_ep100"] for d in docs),
        )

    cells = []
    for st in STUDENTS:
        for ds in DATASETS:
            sub_docs = [d for d in docs if d["dataset"] == ds]
            n_sub = p45.DATASETS[ds]
            bc = base_map[(f"{TEACHER}_{st}", ds)]["scores"]
            ce_sub = {s: mean(d["students"][st]["student_ce_acc"] for d in sub_docs if d["subject"] == s) for s in range(n_sub)}

            arm_stats = {}
            for arm in ARMS:
                an = arm["name"]
                by_seed_fold = [mean(d["students"][st]["arms"][an]["folded_acc"] for d in sub_docs if d["seed"] == z) for z in SEEDS]
                by_seed_main = [mean(d["students"][st]["arms"][an]["main_acc"] for d in sub_docs if d["seed"] == z) for z in SEEDS]
                by_seed_aux = [mean(d["students"][st]["arms"][an]["aux_acc"] for d in sub_docs if d["seed"] == z) for z in SEEDS]
                arm_sub = {s: mean(d["students"][st]["arms"][an]["folded_acc"] for d in sub_docs if d["subject"] == s) for s in range(n_sub)}
                arm_stats[an] = dict(
                    folded_acc=mean(by_seed_fold),
                    main_acc=mean(by_seed_main),
                    aux_acc=mean(by_seed_aux),
                    vs_student_ce=_paired_ci([arm_sub[s] - ce_sub[s] for s in range(n_sub)]),
                    max_abs_logit_diff=max(d["students"][st]["arms"][an]["max_abs_logit_diff"] for d in sub_docs),
                )

            cells.append(dict(
                student=st,
                dataset=ds,
                teacher_ce=float(bc["teacher_ce"]["accuracy"]),
                student_ce=float(bc["student_ce"]["accuracy"]),
                direct_fc_kd=float(bc["direct_fc_kd_gated"]["accuracy"]),
                aux_fc_folded=float(bc["aux_fc_kd_folded"]["accuracy"]),
                wcc_default=float(bc["wcc_no_cam_folded"]["accuracy"]),
                wcc_fixed_kxt=kxt_cell_acc.get((st, ds)),
                arms=arm_stats,
            ))

    summary = dict(
        probe_diagnostics=probe_summary,
        cells=cells,
    )
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    require_report_output(REPORT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Build markdown report
    md = [
        "# Arbitrary `K×6` & `K×12` Auxiliary Matrix Distillation vs. WCC `K×T` (`M=4`)",
        "",
        "- **Matched Constraints**: All arms lock `aux_ce_weight = 0.0`, `kd_weight = 0.50` (untouched default), `T = 4.0`, `warmup/ramp = 5/5`, `probe = (3e-4, 0.10)`, `α = 0.50`, and exact `<1e-4` zero-overhead single-head folding (`0` extra params, `0` extra FLOPs).",
        "",
        "## 1. Teacher `K×M` Probe Diversity Diagnostics (Epoch 100 Mean Across 81 Units)",
        "",
        "| Teacher Probe | Construction | Col Prob Std (`↑` more diverse) | Col Mean Entropy | Col Off-Diag Cosine (`↓` less redundant) |",
        "|---|---|---:|---:|---:|",
    ]
    for pc in TEACHER_PROBES:
        ps = probe_summary[pc["key"]]
        desc = "Free `Linear(F_T -> K*M)`" if pc["mode"] == "free" else f"Disjoint {pc['m']}-Group `Linear(chunk -> K)`"
        md.append(
            f"| `{pc['key']}` | {desc} | `{ps['col_prob_std_ep100']:.4f}` | `{ps['col_entropy_ep100']:.4f}` | `{ps['col_offdiag_cos_ep100']:.4f}` |"
        )

    md.extend([
        "",
        "## 2. Overall 9-Cell & Per-Student Folded Accuracy (%) Comparison",
        "",
        "| Method | Matrix Shape | Teacher Probe | Student Head (`hlr`) | **9-Cell Mean** | `IFNet` (3) | `EEGNet` (3) | `ADFCNN` (3) | Δ vs `WCC K×T` | Δ vs `Aux-FC` |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    wcc_kxt_all = mean(c["wcc_fixed_kxt"] for c in cells)
    aux_all = mean(c["aux_fc_folded"] for c in cells)

    def _ref_row(name, shape, tp, sh, key):
        ov = mean(c[key] for c in cells)
        i_m = mean(c[key] for c in cells if c["student"] == "ifnet")
        e_m = mean(c[key] for c in cells if c["student"] == "eegnet")
        a_m = mean(c[key] for c in cells if c["student"] == "adfcnn")
        return f"| {name} | {shape} | {tp} | {sh} | **{ov:.2f}** | {i_m:.2f} | {e_m:.2f} | {a_m:.2f} | {ov - wcc_kxt_all:+.2f} | {ov - aux_all:+.2f} |"

    md.append(_ref_row("`Student CE`", "—", "No KD", "—", "student_ce"))
    md.append(_ref_row("`Aux-FC Folded`", "`K×1`", "Teacher Logits", "Flat `1x`", "aux_fc_folded"))
    md.append(_ref_row("`Direct fc KD`", "`K×1`", "Teacher Logits", "Direct", "direct_fc_kd"))
    md.append(_ref_row("`WCC Default`", "`K×T (4)`", "Temporal CAM", "Conv1d `1x`", "wcc_default"))
    md.append(_ref_row("**`WCC Fixed (K×T)`**", "**`K×4` (Time)**", "**Temporal CAM**", "**Conv1d `20x`**", "wcc_fixed_kxt"))

    for arm in ARMS:
        an = arm["name"]
        ov = mean(c["arms"][an]["folded_acc"] for c in cells)
        i_m = mean(c["arms"][an]["folded_acc"] for c in cells if c["student"] == "ifnet")
        e_m = mean(c["arms"][an]["folded_acc"] for c in cells if c["student"] == "eegnet")
        a_m = mean(c["arms"][an]["folded_acc"] for c in cells if c["student"] == "adfcnn")
        tp_s = "Free Linear" if arm["probe"].startswith("free") else "Disjoint Grouped"
        sh_s = f"Flat `{arm['head_lr_mult']:.0f}x`" if arm["student_mode"] == "flat" else f"TimePool `{arm['head_lr_mult']:.0f}x`"
        md.append(
            f"| **`{an}`** | `K×{arm['m']}` | {tp_s} | {sh_s} | **{ov:.2f}** | {i_m:.2f} | {e_m:.2f} | {a_m:.2f} | {ov - wcc_kxt_all:+.2f} | {ov - aux_all:+.2f} |"
        )

    md.extend(["", "## 3. Per-Cell Folded Accuracy (%) Breakdown Across All 9 Pairings", ""])
    md.append("| Student | Dataset | Student CE | Aux-FC (`K×1`) | **WCC `K×T`** | `FreeFlat6` | `FreeFlat12` | `FreePool6` | `FreePool12` | `GrpFlat6` | `GrpFlat12` | `GrpPool6` | `GrpPool12` |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c in cells:
        a = c["arms"]
        md.append(
            f"| `{c['student']}` | `{c['dataset']}` | {c['student_ce']:.2f} | {c['aux_fc_folded']:.2f} | **{c['wcc_fixed_kxt']:.2f}** | "
            f"{a['FreeT_FlatS_K6']['folded_acc']:.2f} | {a['FreeT_FlatS_K12']['folded_acc']:.2f} | "
            f"{a['FreeT_PoolS_K6']['folded_acc']:.2f} | {a['FreeT_PoolS_K12']['folded_acc']:.2f} | "
            f"{a['GrpT_FlatS_K6']['folded_acc']:.2f} | {a['GrpT_FlatS_K12']['folded_acc']:.2f} | "
            f"{a['GrpT_PoolS_K6']['folded_acc']:.2f} | {a['GrpT_PoolS_K12']['folded_acc']:.2f} |"
        )

    require_report_output(REPORT_DIR / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[REPORT] Wrote {REPORT_DIR / 'report.md'}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("unit", "queue", "report"), required=True)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--subject", type=int)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--poll-seconds", type=float, default=10.0)
    args = parser.parse_args()
    if args.mode == "unit":
        res = run_unit(args.dataset, args.subject, args.seed, args.gpu)
        print(f"[UNIT-OK] {args.dataset}_s{args.subject}_seed{args.seed} wall={res['wall_seconds']:.1f}s", flush=True)
    elif args.mode == "queue":
        run_queue(workers=args.workers, poll_seconds=args.poll_seconds)
    else:
        export_report()


if __name__ == "__main__":
    main()
