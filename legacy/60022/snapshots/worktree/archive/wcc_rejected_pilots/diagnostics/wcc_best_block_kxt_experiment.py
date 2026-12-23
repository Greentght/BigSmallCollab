"""Empirical benchmark of Best-Accuracy Teacher Blocks & Window-Concat KxT Probes in WCC Fixed.

Evaluates all 3 foundation teachers x 3 compact students (9 pairings) on `BNCI2014001`
(`9` subjects x `3` seeds `666/667/668` = 81 `(teacher, subject, seed)` units):

  1. `MIRepNet` (Best Block 1 `transformer.0`, 81.15% vs Last Block 6 `80.64%`):
     - `B1_Shared1x1`: Pure depth swap using identical shared `Conv1d(256 -> K, 1)` -> pool 4.
     - `B1_WinConcat`: Block 1 split into 4 contiguous temporal windows (`16/15/15/15` tokens),
       per-window `Linear(win*256 -> K)` -> `[B, K, 4]` (full Flatten capacity + temporal locality).
  2. `CBraMod` (Best Block 3 `backbone.encoder.layers.2`, 76.42% vs Last Block 12 `73.89%`):
     - `B3_Shared1x1`: Pure depth swap using identical shared `Conv1d(C*200 -> K, 1)` -> `[B, K, 4]`.
     - `B3_PerWinLinear`: Block 3 with 4 independent per-window `Linear(C*200 -> K)` -> `[B, K, 4]`.
  3. `NeuroGPT` (Best Block 1 `encoder.transformer.0`, 76.16% & Last Block 6 `76.05%` vs GAP `63.84%`):
     - `B1_Shared1x1`: Pure depth swap using original `Conv1d(40 -> K, 1)` -> pool 4.
     - `B1_WinConcat`: Block 1 split into 4 contiguous temporal windows (`14/14/13/13` tokens = `560/560/520/520` dims),
       per-window `Linear(win*40 -> K)` -> `[B, K, 4]` (recovers ~76% Flatten probe accuracy while keeping `K x 4`!).
     - `B6_WinConcat`: Last Block 6 with the same 4-window `WinConcat` probe -> `[B, K, 4]`.

Student side is 100% locked to `WCC Fixed (kdw=0.50)` (`aux_ce_weight=0.0`, `kd_weight=0.50`,
`head_lr_mult=20.0`, `warmup/ramp=5/5`, `T=4.0`, `probe=(3e-4, 0.10)`, `alpha=0.50`,
`<1e-4` exact zero-overhead single-head folding).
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
from torch import nn
from torch.nn import functional as F

import config
from collab.all45_nocam_vs_kd import classifier, ensemble_scores, fold, receiver, take
from collab.direct_fc_kd import effective_kd_weight
from collab.window_class_cam_kd import WindowClassCAMKDLoss
from diagnostics.teacher_all_blocks_probe import get_block_modules
from experiments.bidir import all45_nocam_vs_kd_protocol as p45
from experiments.bidir import fixed_fewshot as f
from experiments.bidir.ce_rng_replay import build as build_ce_replay
from experiments.storage import REPORTS_ROOT, RESULTS_ROOT, require_external_output, require_report_output

DATASET = "BNCI2014001"
TEACHERS = ("mirepnet", "cbramod", "neurogpt")
STUDENTS = ("ifnet", "eegnet", "adfcnn")
SEEDS = (666, 667, 668)
EPOCHS = 100
TARGET_STEPS = 4

GLOBAL_KD_WEIGHT = 0.50
GLOBAL_HEAD_LR_MULT = 20.0
GLOBAL_TEMP = 4.0
GLOBAL_WARMUP = 5
GLOBAL_RAMP = 5
GLOBAL_PROBE_LR = 0.0003
GLOBAL_PROBE_WD = 0.10
GLOBAL_ALPHA = 0.50

TEACHER_ARMS: dict[str, tuple[dict, ...]] = {
    "mirepnet": (
        dict(name="B1_Shared1x1", block_idx=0, probe_mode="shared_1x1", seed_offset=941001,
             desc="MIRepNet Block 1 (81.15%) shared Conv1d(256->K,1) -> Kx4"),
        dict(name="B1_WinConcat", block_idx=0, probe_mode="win_concat", seed_offset=941002,
             desc="MIRepNet Block 1 4-window token-concat Linear -> Kx4"),
    ),
    "cbramod": (
        dict(name="B3_Shared1x1", block_idx=2, probe_mode="shared_1x1", seed_offset=942001,
             desc="CBraMod Block 3 (76.42%) shared Conv1d(C*200->K,1) -> Kx4"),
        dict(name="B3_PerWinLinear", block_idx=2, probe_mode="win_concat", seed_offset=942002,
             desc="CBraMod Block 3 4 independent per-window Linear(C*200->K) -> Kx4"),
    ),
    "neurogpt": (
        dict(name="B1_Shared1x1", block_idx=0, probe_mode="shared_1x1", seed_offset=943001,
             desc="NeuroGPT Block 1 (76.16% flat / 61.9% gap) shared Conv1d(40->K,1) -> Kx4"),
        dict(name="B1_WinConcat", block_idx=0, probe_mode="win_concat", seed_offset=943002,
             desc="NeuroGPT Block 1 4-window token-concat Linear(14/14/13/13*40->K) -> Kx4"),
        dict(name="B6_WinConcat", block_idx=5, probe_mode="win_concat", seed_offset=943003,
             desc="NeuroGPT Block 6 (Last) 4-window token-concat Linear(14/14/13/13*40->K) -> Kx4"),
    ),
}

EXT_ROOT = require_external_output(RESULTS_ROOT / "diagnostics/wcc_best_block_kxt_v1")
REPORT_DIR = require_report_output(REPORTS_ROOT / "wcc_best_block_kxt_v1/summary.json").parent


def apply_cosine_lr(opt: torch.optim.Optimizer, epoch_1based: int, total_epochs: int = EPOCHS) -> None:
    factor = 0.5 * (1.0 + float(np.cos(np.pi * epoch_1based / total_epochs)))
    for g in opt.param_groups:
        g["lr"] = float(g["base_lr"]) * factor


def _split_lengths(total: int, n_windows: int = TARGET_STEPS) -> list[int]:
    base, rem = divmod(total, n_windows)
    return [base + (1 if i < rem else 0) for i in range(n_windows)]


class DetachedBlockKxTProbe(nn.Module):
    """Detached Kx4 temporal probe attached to any Transformer block of MIRepNet, CBraMod, or NeuroGPT."""

    def __init__(
        self,
        architecture: str,
        probe_mode: str,
        num_classes: int,
        seed: int,
        in_channels: int = 22,
        seq_tokens: int | None = None,
    ):
        super().__init__()
        if architecture not in TEACHERS:
            raise ValueError(f"Unsupported teacher: {architecture}")
        if probe_mode not in ("shared_1x1", "win_concat"):
            raise ValueError(f"Unsupported probe_mode: {probe_mode}")
        self.architecture = architecture
        self.probe_mode = probe_mode
        self.num_classes = int(num_classes)
        self.in_channels = int(in_channels)

        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            if architecture == "cbramod":
                d_win = self.in_channels * 200
                if probe_mode == "shared_1x1":
                    self.readout = nn.Conv1d(d_win, self.num_classes, kernel_size=1)
                else:
                    self.win_heads = nn.ModuleList([nn.Linear(d_win, self.num_classes) for _ in range(TARGET_STEPS)])
            elif architecture == "mirepnet":
                d_tok = 256
                n_tok = 61 if seq_tokens is None else int(seq_tokens)
                self.win_lens = _split_lengths(n_tok, TARGET_STEPS)
                if probe_mode == "shared_1x1":
                    self.readout = nn.Conv1d(d_tok, self.num_classes, kernel_size=1)
                else:
                    self.win_heads = nn.ModuleList([nn.Linear(wl * d_tok, self.num_classes) for wl in self.win_lens])
            else:  # neurogpt
                d_tok = 40
                n_tok = 54 if seq_tokens is None else int(seq_tokens)
                self.win_lens = _split_lengths(n_tok, TARGET_STEPS)
                if probe_mode == "shared_1x1":
                    self.readout = nn.Conv1d(d_tok, self.num_classes, kernel_size=1)
                else:
                    self.win_heads = nn.ModuleList([nn.Linear(wl * d_tok, self.num_classes) for wl in self.win_lens])

    def forward(self, raw_block_out: torch.Tensor, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = raw_block_out.detach()
        if self.architecture == "cbramod":
            if x.ndim != 4 or x.shape[0] != batch_size or x.shape[2:] != (TARGET_STEPS, 200):
                raise ValueError(f"Expected CBraMod [B,C,4,200], got {tuple(x.shape)}")
            if self.probe_mode == "shared_1x1":
                feat = x.permute(0, 1, 3, 2).flatten(1, 2)  # [B, C*200, 4]
                maps4 = self.readout(feat)  # [B, K, 4]
            else:
                cols = [self.win_heads[w](x[:, :, w, :].reshape(batch_size, -1)) for w in range(TARGET_STEPS)]
                maps4 = torch.stack(cols, dim=-1)  # [B, K, 4]
            return maps4.mean(dim=-1), maps4

        if self.architecture == "mirepnet":
            if x.ndim != 3 or x.shape[0] != batch_size:
                raise ValueError(f"Expected MIRepNet [B,T,256], got {tuple(x.shape)}")
            if self.probe_mode == "shared_1x1":
                maps = self.readout(x.transpose(1, 2))  # [B, K, T]
                maps4 = F.adaptive_avg_pool1d(maps, TARGET_STEPS)
                return maps.mean(dim=-1), maps4
            chunks = torch.split(x, self.win_lens, dim=1)
            cols = [hd(ch.reshape(batch_size, -1)) for hd, ch in zip(self.win_heads, chunks)]
            maps4 = torch.stack(cols, dim=-1)
            return maps4.mean(dim=-1), maps4

        # neurogpt
        if x.ndim != 3 or x.shape[0] != batch_size * 2:
            raise ValueError(f"Expected NeuroGPT [2*B,27,40], got {tuple(x.shape)}")
        seq = x.reshape(batch_size, 2, x.shape[1], x.shape[2]).flatten(1, 2)  # [B, 54, 40]
        if self.probe_mode == "shared_1x1":
            maps = self.readout(seq.transpose(1, 2))  # [B, K, 54]
            maps4 = F.adaptive_avg_pool1d(maps, TARGET_STEPS)
            return maps.mean(dim=-1), maps4
        chunks = torch.split(seq, self.win_lens, dim=1)
        cols = [hd(ch.reshape(batch_size, -1)) for hd, ch in zip(self.win_heads, chunks)]
        maps4 = torch.stack(cols, dim=-1)
        return maps4.mean(dim=-1), maps4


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


def _run_teacher_with_block_probes(
    teacher_name: str,
    split: dict,
    classes: int,
    seed: int,
    device: torch.device,
    ref_teacher: dict,
    protocol: dict,
    orders: list[torch.Tensor],
) -> tuple[dict[str, list[torch.Tensor]], dict[str, dict], float]:
    """Run teacher ONCE for 100 epochs and train all detached block Kx4 probes simultaneously."""
    t_adapter, t_model, t_stream, _ = build_ce_replay(
        teacher_name, DATASET, split, classes, seed, device, ref_teacher, protocol
    )
    t_x_cal, t_x_test, _ = f.prepare_input(teacher_name, DATASET, split, t_adapter)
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

    arms = TEACHER_ARMS[teacher_name]
    _, block_mods = get_block_modules(t_model, teacher_name)
    needed_indices = sorted({int(a["block_idx"]) for a in arms})
    captured: dict[int, torch.Tensor | None] = {idx: None for idx in needed_indices}
    handles = [
        block_mods[idx].register_forward_hook(
            lambda _m, _inp, out, i=idx: captured.__setitem__(i, out.detach())
        )
        for idx in needed_indices
    ]

    in_channels = int(split["x_cal_raw"].shape[1])
    cpu_before = torch.get_rng_state().clone()
    cuda_before = torch.cuda.get_rng_state(device).clone()

    probes: dict[str, DetachedBlockKxTProbe] = {}
    probe_opts: dict[str, torch.optim.Optimizer] = {}
    for arm in arms:
        pr = DetachedBlockKxTProbe(
            architecture=teacher_name,
            probe_mode=str(arm["probe_mode"]),
            num_classes=classes,
            seed=seed + int(arm["seed_offset"]) + int(protocol["model_seed_offsets"][teacher_name]),
            in_channels=in_channels,
        ).to(device)
        opt = torch.optim.AdamW(pr.parameters(), lr=GLOBAL_PROBE_LR, weight_decay=GLOBAL_PROBE_WD)
        for g in opt.param_groups:
            g["base_lr"] = GLOBAL_PROBE_LR
        probes[arm["name"]] = pr
        probe_opts[arm["name"]] = opt

    if not (torch.equal(cpu_before, torch.get_rng_state()) and torch.equal(cuda_before, torch.cuda.get_rng_state(device))):
        raise ValueError("Block probe initialization altered native RNG!")

    labels = torch.as_tensor(split["y_cal"], dtype=torch.long)
    t_batch = int(t_native["batch_size"])
    maps_series: dict[str, list[torch.Tensor]] = {arm["name"]: [] for arm in arms}

    for ep in range(EPOCHS):
        t_model.train()
        order = orders[ep]
        ep_bufs = {arm["name"]: torch.empty(len(labels), classes, TARGET_STEPS, device=device) for arm in arms}
        for rows in order.split(t_batch):
            t_opt.zero_grad(set_to_none=True)
            with t_stream.use(len(rows)):
                z_t = t_adapter.forward(t_model, t_x_cal[rows].to(device))[1]

            snap = {idx: captured[idx] for idx in needed_indices}
            for idx in needed_indices:
                captured[idx] = None

            y_b = labels[rows].to(device)
            ce = F.cross_entropy(z_t, y_b, label_smoothing=float(t_native["label_smoothing"]))
            ce.backward()
            torch.nn.utils.clip_grad_norm_(t_model.parameters(), t_native["clip_grad_norm"])
            t_opt.step()

            for arm in arms:
                an = arm["name"]
                raw_feat = snap[int(arm["block_idx"])]
                p_opt = probe_opts[an]
                p_opt.zero_grad(set_to_none=True)
                p_logits, p_maps4 = probes[an](raw_feat, len(rows))
                ep_bufs[an][rows] = p_maps4.detach()
                F.cross_entropy(p_logits, y_b).backward()
                torch.nn.utils.clip_grad_norm_(probes[an].parameters(), 1.0)
                p_opt.step()

        apply_cosine_lr(t_opt, ep + 1, EPOCHS)
        for p_opt in probe_opts.values():
            apply_cosine_lr(p_opt, ep + 1, EPOCHS)
        for an, buf in ep_bufs.items():
            maps_series[an].append(buf)

    # Evaluate teacher parity + test accuracy of every detached Kx4 probe!
    t_model.eval()
    for pr in probes.values():
        pr.eval()
    t_parts = []
    probe_test_parts: dict[str, list[torch.Tensor]] = {arm["name"]: [] for arm in arms}
    with torch.no_grad():
        for chunk in t_x_test.split(t_batch):
            z_t = t_adapter.forward(t_model, chunk.to(device))[1]
            t_parts.append(z_t.argmax(-1).cpu())
            for arm in arms:
                an = arm["name"]
                raw_feat = captured[int(arm["block_idx"])]
                p_logits, _ = probes[an](raw_feat, len(chunk))
                probe_test_parts[an].append(p_logits.argmax(-1).cpu())
            for idx in needed_indices:
                captured[idx] = None

    t_pred = torch.cat(t_parts).numpy()
    _, y_ref, base_pred = p45.prediction(ref_teacher["path"], teacher_name)
    if not np.array_equal(t_pred, base_pred):
        raise ValueError(f"Teacher replay deviated from frozen CE ({int(np.count_nonzero(t_pred != base_pred))} diffs)")
    t_acc = p45.metrics(y_ref, t_pred)["accuracy"]

    probe_diags: dict[str, dict] = {}
    with torch.no_grad():
        for arm in arms:
            an = arm["name"]
            p_pred = torch.cat(probe_test_parts[an]).numpy()
            p_test_acc = p45.metrics(y_ref, p_pred)["accuracy"]
            last_maps = maps_series[an][-1]
            p1 = F.softmax(last_maps, dim=1)
            ent = float((-(p1 * p1.clamp_min(1e-12).log()).sum(dim=1)).mean())
            win_std = float(p1.std(dim=-1).mean())
            probe_diags[an] = dict(
                probe_test_acc=p_test_acc,
                train_win_entropy_ep100=ent,
                train_win_prob_std_ep100=win_std,
            )

    for h in handles:
        h.remove()
    del t_model, t_opt, probes, probe_opts
    return maps_series, probe_diags, t_acc


def _run_student_wcc_fixed(
    student_name: str,
    split: dict,
    classes: int,
    seed: int,
    device: torch.device,
    ref_student: dict,
    protocol: dict,
    orders: list[torch.Tensor],
    teacher_maps_series: list[torch.Tensor],
) -> dict:
    """Exact WCC Fixed (kdw=0.50, head_lr=20x, warm=5/5, alpha=0.50, cam_weight=0.0) student run."""
    s_adapter, s_model, s_stream, _ = build_ce_replay(
        student_name, DATASET, split, classes, seed, device, ref_student, protocol
    )
    s_x_cal, s_x_test, _ = f.prepare_input(student_name, DATASET, split, s_adapter)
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
    head = receiver(
        s_model,
        student_name,
        "cam",
        classes,
        seed + 910007 + int(protocol["model_seed_offsets"][student_name]),
    ).to(device)
    head_lr = base_lr * GLOBAL_HEAD_LR_MULT
    s_opt.add_param_group(dict(params=list(head.parameters()), lr=head_lr, base_lr=head_lr))
    if not (torch.equal(cpu_before, torch.get_rng_state()) and torch.equal(cuda_before, torch.cuda.get_rng_state(device))):
        raise ValueError("Student receiver initialization altered native RNG!")

    crit = WindowClassCAMKDLoss(
        temperature=GLOBAL_TEMP,
        target_steps=TARGET_STEPS,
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
            _, s_maps = take(head, len(rows))
            kd, _ = crit(ep_maps[rows], s_maps, compute_diagnostics=False)
            loss = main_ce + eff_kdw * kd
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss on {student_name}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [v for g in s_opt.param_groups for v in g["params"]],
                s_native["clip_grad_norm"],
            )
            s_opt.step()
        apply_cosine_lr(s_opt, ep + 1, EPOCHS)

    s_model.eval()
    native_folded = fold(s_model, head, student_name, "cam", alpha=GLOBAL_ALPHA)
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
    diff_preds = 0
    with torch.no_grad():
        for chunk in s_x_test.split(s_batch):
            c_dev = chunk.to(device)
            z_main = s_adapter.forward(s_model, c_dev)[1]
            z_aux, _ = take(head, len(chunk))
            z_avg = ensemble_scores(z_main, z_aux, student_name, GLOBAL_ALPHA)
            z_fold = native_folded(c_dev)
            out_diff = float((z_fold - z_avg).abs().max())
            lin_avg = ((1.0 - GLOBAL_ALPHA) * raw_scores["main"] + GLOBAL_ALPHA * z_aux) if student_name == "adfcnn" else z_avg
            lin_fold = raw_scores["folded"] if student_name == "adfcnn" else z_fold
            lin_diff = float((lin_fold - lin_avg).abs().max())
            d_cnt = int((z_fold.argmax(-1) != z_avg.argmax(-1)).sum())
            if lin_diff >= 1e-4 or out_diff >= 1e-4 or d_cnt != 0:
                raise ValueError(f"Folding check failed: lin={lin_diff}, out={out_diff}, diff={d_cnt}")
            max_diff = max(max_diff, lin_diff, out_diff)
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
        aux_acc=aux_m["accuracy"],
        folded_acc=fold_m["accuracy"],
        folded_ba=fold_m["balanced_accuracy"],
        max_abs_diff=max_diff,
        differing_predictions=diff_preds,
    )


def unit_path(teacher: str, subject: int, seed: int) -> Path:
    return require_external_output(EXT_ROOT / "units" / f"{teacher}_s{subject}_seed{seed}.json")


def run_unit(teacher: str, subject: int, seed: int, gpu: int) -> dict:
    out_path = unit_path(teacher, subject, seed)
    if out_path.exists():
        return json.loads(out_path.read_text(encoding="utf-8"))

    t0 = time.monotonic()
    device = _setup_device(gpu)
    frozen = p45.read(p45.ROOT / "frozen.json")
    protocol = frozen["protocol"]

    random.seed(seed)
    np.random.seed(seed)
    _, split, _, _ = f.data_for(DATASET, subject, seed, protocol)
    classes = int(config.load_dataset_config(DATASET)["num_classes"])
    gen = torch.Generator().manual_seed(seed + int(protocol["shuffle_seed_offset"]))
    orders = [torch.randperm(len(split["y_cal"]), generator=gen) for _ in range(EPOCHS)]

    ref_teacher = frozen["references"][p45.ref_key(f"{teacher}_{STUDENTS[0]}", DATASET, subject, seed)]["ce"][teacher]
    maps_series, probe_diags, t_acc = _run_teacher_with_block_probes(
        teacher, split, classes, seed, device, ref_teacher, protocol, orders
    )

    students_res: dict[str, dict] = {}
    for st in STUDENTS:
        ref_student = frozen["references"][p45.ref_key(f"{teacher}_{st}", DATASET, subject, seed)]["ce"][st]
        _, y_ref, base_pred = p45.prediction(ref_student["path"], st)
        stu_ce_acc = p45.metrics(y_ref, base_pred)["accuracy"]
        students_res[st] = dict(student_ce_acc=stu_ce_acc, arms={})
        for arm in TEACHER_ARMS[teacher]:
            an = arm["name"]
            students_res[st]["arms"][an] = _run_student_wcc_fixed(
                student_name=st,
                split=split,
                classes=classes,
                seed=seed,
                device=device,
                ref_student=ref_student,
                protocol=protocol,
                orders=orders,
                teacher_maps_series=maps_series[an],
            )

    doc = dict(
        teacher=teacher,
        dataset=DATASET,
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
    return [(t, s, z) for t in TEACHERS for s in range(p45.DATASETS[DATASET]) for z in SEEDS]


def run_queue(workers: int = 4, poll_seconds: float = 10.0) -> None:
    if workers > 4:
        raise ValueError("Shared server policy caps workers <= 4")
    if poll_seconds < 10.0:
        raise ValueError("Shared server policy requires poll_seconds >= 10")
    units = all_units()
    pending = [u for u in units if not unit_path(*u).exists()]
    print(f"[BESTBLOCK-QUEUE] Pending units: {len(pending)}/{len(units)} (workers={workers}, poll={poll_seconds}s)", flush=True)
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
                    sys.executable, "-u", "-B", "-m", "diagnostics.wcc_best_block_kxt_experiment",
                    "--mode", "unit", "--teacher", u[0], "--subject", str(u[1]), "--seed", str(u[2]), "--gpu", str(gpu),
                ]
                cmd = base if os.getpriority(os.PRIO_PROCESS, 0) >= 10 else ["nice", "-n", "10", *base]
                lf = lp.open("w", encoding="utf-8")
                proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
                lf.close()
                active.append((u, gpu, proc, lp))
                print(f"[LAUNCH] {u[0]}_s{u[1]}_seed{u[2]} on cuda:{gpu} (pid={proc.pid})", flush=True)
        if pending or active:
            time.sleep(poll_seconds)

    print("[BESTBLOCK-QUEUE] All 81/81 units completed! Generating report...", flush=True)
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
    fixed45 = json.loads((REPORTS_ROOT / "wcc_fixed_kdw050_all45_100_v1/summary.json").read_text(encoding="utf-8"))
    fixed_lookup = {(c["teacher"], c["student"], c["dataset"]): c for c in fixed45["cells"]}

    # Also load per-subject 3-seed means of Last-Block WCC Fixed from wcc_fixed_kdw050_all45_v1 for exact paired CI
    from experiments.bidir import wcc_fixed_kdw050_all45_protocol as p_fix
    last_sub_means: dict[tuple[str, str], dict[int, float]] = {}
    for t in TEACHERS:
        for st in STUDENTS:
            sub_map = {}
            for s in range(9):
                vals = []
                for z in SEEDS:
                    sp = p_fix.job(f"{t}_{st}", DATASET, p_fix.ARM, s, z, False)
                    ev = p_fix.read(p_fix.folder(sp) / "evaluation.json")
                    vals.append(float(ev["models"][st]["folded"]["accuracy"]))
                sub_map[s] = mean(vals)
            last_sub_means[(t, st)] = sub_map

    teacher_probe_summary: dict[str, dict] = {}
    cells = []
    for t in TEACHERS:
        t_docs = [d for d in docs if d["teacher"] == t]
        teacher_probe_summary[t] = {}
        for arm in TEACHER_ARMS[t]:
            an = arm["name"]
            teacher_probe_summary[t][an] = dict(
                probe_test_acc=mean(d["probe_diagnostics"][an]["probe_test_acc"] for d in t_docs),
                train_win_entropy_ep100=mean(d["probe_diagnostics"][an]["train_win_entropy_ep100"] for d in t_docs),
                train_win_prob_std_ep100=mean(d["probe_diagnostics"][an]["train_win_prob_std_ep100"] for d in t_docs),
            )

        for st in STUDENTS:
            fc = fixed_lookup[(t, st, DATASET)]["scores"]
            ce_sub = {s: mean(d["students"][st]["student_ce_acc"] for d in t_docs if d["subject"] == s) for s in range(9)}
            last_sub = last_sub_means[(t, st)]
            arm_res = {}
            for arm in TEACHER_ARMS[t]:
                an = arm["name"]
                by_seed_fold = [mean(d["students"][st]["arms"][an]["folded_acc"] for d in t_docs if d["seed"] == z) for z in SEEDS]
                by_seed_main = [mean(d["students"][st]["arms"][an]["main_acc"] for d in t_docs if d["seed"] == z) for z in SEEDS]
                by_seed_aux = [mean(d["students"][st]["arms"][an]["aux_acc"] for d in t_docs if d["seed"] == z) for z in SEEDS]
                arm_sub = {s: mean(d["students"][st]["arms"][an]["folded_acc"] for d in t_docs if d["subject"] == s) for s in range(9)}
                arm_res[an] = dict(
                    folded_acc=mean(by_seed_fold),
                    main_acc=mean(by_seed_main),
                    aux_acc=mean(by_seed_aux),
                    vs_student_ce=_paired_ci([arm_sub[s] - ce_sub[s] for s in range(9)]),
                    vs_last_wcc_fixed=_paired_ci([arm_sub[s] - last_sub[s] for s in range(9)]),
                )
            cells.append(dict(
                teacher=t,
                student=st,
                teacher_ce=float(fc["teacher_ce"]["accuracy"]),
                student_ce=float(fc["student_ce"]["accuracy"]),
                direct_fc_kd=float(fc["direct_fc_kd_gated"]["accuracy"]),
                aux_fc_folded=float(fc["aux_fc_kd_folded"]["accuracy"]),
                wcc_default=float(fc["wcc_default_folded"]["accuracy"]),
                wcc_last_fixed=float(fc["wcc_tuned_folded"]["accuracy"]),
                arms=arm_res,
            ))

    summary = dict(dataset=DATASET, teacher_probes=teacher_probe_summary, cells=cells)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    require_report_output(REPORT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# Best-Accuracy Teacher Blocks & NeuroGPT Window-Concat `K×T` WCC Benchmark (`BNCI2014001`)",
        "",
        "- **Matched Student Recipe**: Exact `WCC Fixed (kdw=0.50)` (`aux_ce_weight=0.0`, `head_lr_mult=20.0`, `warmup/ramp=5/5`, `T=4.0`, `probe=(3e-4, 0.10)`, `α=0.50`, `<1e-4` zero-overhead single-head folding).",
        "",
        "## 1. Detached `K×4` Teacher Probe Test Accuracy (%) & Window Diversity",
        "",
        "| Teacher | Native Main Acc | Probe Arm | **Probe Test Acc (%)** | Ep100 Win Entropy | Ep100 Win Prob Std |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for t in TEACHERS:
        t_ce = next(c["teacher_ce"] for c in cells if c["teacher"] == t)
        for arm in TEACHER_ARMS[t]:
            an = arm["name"]
            ps = teacher_probe_summary[t][an]
            md.append(
                f"| `{t}` | {t_ce:.2f} | `{an}` | **{ps['probe_test_acc']:.2f}** | `{ps['train_win_entropy_ep100']:.4f}` | `{ps['train_win_prob_std_ep100']:.4f}` |"
            )

    md.extend(["", "## 2. Per-Teacher Rollup (3 Students Mean Accuracy % on `BNCI2014001`)", ""])
    for t in TEACHERS:
        sub = [c for c in cells if c["teacher"] == t]
        md.append(f"### Teacher: `{t}` (Native CE `{sub[0]['teacher_ce']:.2f}%`)")
        md.append("")
        md.append("| Method / Probe | **3-Student Mean** | `IFNet` | `EEGNet` | `ADFCNN` | Δ vs `Last-Block WCC Fixed` | Δ vs `Student CE` |")
        md.append("|---|---:|---:|---:|---:|---:|---:|")
        s_ce = mean(c["student_ce"] for c in sub)
        last_m = mean(c["wcc_last_fixed"] for c in sub)
        for label, key in (
            ("`Student CE`", "student_ce"),
            ("`Aux-FC Folded`", "aux_fc_folded"),
            ("`Direct fc KD`", "direct_fc_kd"),
            ("`WCC Default (Last, 1x)`", "wcc_default"),
            ("**`WCC Fixed (Last, 20x)`**", "wcc_last_fixed"),
        ):
            vals = {c["student"]: c[key] for c in sub}
            ov = mean(vals.values())
            md.append(
                f"| {label} | **{ov:.2f}** | {vals['ifnet']:.2f} | {vals['eegnet']:.2f} | {vals['adfcnn']:.2f} | {ov - last_m:+.2f} | {ov - s_ce:+.2f} |"
            )
        for arm in TEACHER_ARMS[t]:
            an = arm["name"]
            vals = {c["student"]: c["arms"][an]["folded_acc"] for c in sub}
            ov = mean(vals.values())
            md.append(
                f"| **`{an}`** | **{ov:.2f}** | {vals['ifnet']:.2f} | {vals['eegnet']:.2f} | {vals['adfcnn']:.2f} | **{ov - last_m:+.2f}** | **{ov - s_ce:+.2f}** |"
            )
        md.append("")

    md.extend(["## 3. Detailed Paired Subject Deltas vs. `Last-Block WCC Fixed` & `Student CE`", ""])
    md.append("| Teacher | Student | Arm | Folded Acc | Main / Aux | Δ vs `Last WCC Fixed` [95% CI] (+/0/-) | Δ vs `Student CE` [95% CI] (+/0/-) |")
    md.append("|---|---|---|---:|---|---|---|")
    for c in cells:
        for arm in TEACHER_ARMS[c["teacher"]]:
            an = arm["name"]
            r = c["arms"][an]
            dl = r["vs_last_wcc_fixed"]
            ds = r["vs_student_ce"]
            md.append(
                f"| `{c['teacher']}` | `{c['student']}` | `{an}` | **{r['folded_acc']:.2f}** | {r['main_acc']:.2f} / {r['aux_acc']:.2f} | "
                f"{dl['mean']:+.2f} [{dl['ci95'][0]:+.2f}, {dl['ci95'][1]:+.2f}] ({dl['pos']}/{dl['zero']}/{dl['neg']}) | "
                f"{ds['mean']:+.2f} [{ds['ci95'][0]:+.2f}, {ds['ci95'][1]:+.2f}] ({ds['pos']}/{ds['zero']}/{ds['neg']}) |"
            )

    require_report_output(REPORT_DIR / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[REPORT] Wrote {REPORT_DIR / 'report.md'}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("unit", "queue", "report"), required=True)
    parser.add_argument("--teacher", choices=TEACHERS)
    parser.add_argument("--subject", type=int)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--poll-seconds", type=float, default=10.0)
    args = parser.parse_args()
    if args.mode == "unit":
        res = run_unit(args.teacher, args.subject, args.seed, args.gpu)
        print(f"[UNIT-OK] {args.teacher}_s{args.subject}_seed{args.seed} wall={res['wall_seconds']:.1f}s probes={res['probe_diagnostics']}", flush=True)
    elif args.mode == "queue":
        run_queue(workers=args.workers, poll_seconds=args.poll_seconds)
    else:
        export_report()


if __name__ == "__main__":
    main()
