"""Active shared mechanics for the unified-pack4 WCC verification run."""
from __future__ import annotations

import os

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from collab.all45_nocam_vs_kd import classifier, ensemble_scores, fold, receiver, take
from collab.direct_fc_kd import effective_kd_weight
from collab.window_class_cam_kd import WindowClassCAMKDLoss
from experiments.bidir import all45_nocam_vs_kd_protocol as p45
from experiments.bidir import fixed_fewshot as f
from experiments.bidir.ce_rng_replay import build as build_ce_replay

DATASET = "BNCI2014001"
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
BLOCK_COUNTS = {"mirepnet": 6, "cbramod": 12, "neurogpt": 6}


def get_block_modules(model: nn.Module, architecture: str) -> tuple[list[str], list[nn.Module]]:
    """Return ordered names and module objects for each supported teacher block."""
    if architecture == "mirepnet":
        names = [f"transformer.{i}" for i in range(len(model.transformer))]
        modules = [model.transformer[i] for i in range(len(model.transformer))]
    elif architecture == "cbramod":
        layers = model.backbone.encoder.layers
        names = [f"backbone.encoder.layers.{i}" for i in range(len(layers))]
        modules = [layers[i] for i in range(len(layers))]
    elif architecture == "neurogpt":
        layers = model.encoder.transformer
        names = [f"encoder.transformer.{i}" for i in range(len(layers))]
        modules = [layers[i] for i in range(len(layers))]
    else:
        raise ValueError(f"Unsupported teacher architecture: {architecture!r}")
    expected = BLOCK_COUNTS[architecture]
    if len(modules) != expected:
        raise ValueError(f"Expected {expected} blocks for {architecture}, got {len(modules)}")
    return names, modules


def apply_cosine_lr(optimizer: torch.optim.Optimizer, epoch_1based: int,
                    total_epochs: int = EPOCHS) -> None:
    factor = 0.5 * (1.0 + float(np.cos(np.pi * epoch_1based / total_epochs)))
    for group in optimizer.param_groups:
        group["lr"] = float(group["base_lr"]) * factor


def setup_device(gpu: int) -> torch.device:
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if torch.__version__ != "2.1.0+cu118" or os.getpriority(os.PRIO_PROCESS, 0) < 10:
        raise RuntimeError(
            f"Requires torch 2.1.0+cu118 and nice>=10, got {torch.__version__}, "
            f"nice={os.getpriority(os.PRIO_PROCESS, 0)}")
    return device


def run_student_wcc_fixed(student_name: str, split: dict, classes: int, seed: int,
                          device: torch.device, ref_student: dict, protocol: dict,
                          orders: list[torch.Tensor],
                          teacher_maps_series: list[torch.Tensor]) -> dict:
    """Run the retained WCC Fixed student arm and verify exact head folding."""
    s_adapter, s_model, s_stream, _ = build_ce_replay(
        student_name, DATASET, split, classes, seed, device, ref_student, protocol)
    s_x_cal, s_x_test, _ = f.prepare_input(student_name, DATASET, split, s_adapter)
    s_native = ref_student["parameters"]
    s_cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[s_native["optimizer_type"]]
    base_lr = float(s_native["lr"])
    s_opt = s_cls(
        s_model.parameters(), lr=base_lr,
        weight_decay=float(s_native["weight_decay"]),
        eps=float(s_native["optimizer_eps"]),
        betas=tuple(s_native["optimizer_betas"]))
    s_opt.param_groups[0]["base_lr"] = base_lr

    cpu_before = torch.get_rng_state().clone()
    cuda_before = torch.cuda.get_rng_state(device).clone()
    head = receiver(
        s_model, student_name, "cam", classes,
        seed + 910007 + int(protocol["model_seed_offsets"][student_name])).to(device)
    head_lr = base_lr * GLOBAL_HEAD_LR_MULT
    s_opt.add_param_group(dict(params=list(head.parameters()), lr=head_lr, base_lr=head_lr))
    if not (torch.equal(cpu_before, torch.get_rng_state()) and
            torch.equal(cuda_before, torch.cuda.get_rng_state(device))):
        raise ValueError("Student receiver initialization altered native RNG!")

    crit = WindowClassCAMKDLoss(
        temperature=GLOBAL_TEMP, target_steps=TARGET_STEPS, use_entropy_gate=True)
    labels = torch.as_tensor(split["y_cal"], dtype=torch.long)
    s_batch = int(s_native["batch_size"])
    for ep in range(EPOCHS):
        s_model.train()
        ep_maps = teacher_maps_series[ep]
        eff_kdw = effective_kd_weight(
            ep + 1, kd_weight=GLOBAL_KD_WEIGHT,
            warmup_epochs=GLOBAL_WARMUP, ramp_epochs=GLOBAL_RAMP)
        for rows in orders[ep].split(s_batch):
            s_opt.zero_grad(set_to_none=True)
            with s_stream.use(len(rows)):
                z_s = s_adapter.forward(s_model, s_x_cal[rows].to(device))[1]
            y_b = labels[rows].to(device)
            main_ce = F.cross_entropy(
                z_s, y_b, label_smoothing=float(s_native["label_smoothing"]))
            _, s_maps = take(head, len(rows))
            kd, _ = crit(ep_maps[rows], s_maps, compute_diagnostics=False)
            loss = main_ce + eff_kdw * kd
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss on {student_name}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [parameter for group in s_opt.param_groups for parameter in group["params"]],
                s_native["clip_grad_norm"])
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
                lambda _module, _inputs, output: raw_scores.update(main=output.detach().flatten(1))),
            classifier(native_folded, student_name).register_forward_hook(
                lambda _module, _inputs, output: raw_scores.update(folded=output.detach().flatten(1))),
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
            lin_avg = (((1.0 - GLOBAL_ALPHA) * raw_scores["main"] + GLOBAL_ALPHA * z_aux)
                       if student_name == "adfcnn" else z_avg)
            lin_fold = raw_scores["folded"] if student_name == "adfcnn" else z_fold
            lin_diff = float((lin_fold - lin_avg).abs().max())
            differing = int((z_fold.argmax(-1) != z_avg.argmax(-1)).sum())
            if lin_diff >= 1e-4 or out_diff >= 1e-4 or differing != 0:
                raise ValueError(f"Folding check failed: lin={lin_diff}, out={out_diff}, diff={differing}")
            max_diff = max(max_diff, lin_diff, out_diff)
            diff_preds += differing
            main_parts.append(z_main.argmax(-1).cpu())
            aux_parts.append(z_aux.argmax(-1).cpu())
            folded_parts.append(z_fold.argmax(-1).cpu())
    for handle in raw_handles:
        handle.remove()
    head.close()

    y_test = split["y_test"]
    main_metrics = p45.metrics(y_test, torch.cat(main_parts).numpy())
    aux_metrics = p45.metrics(y_test, torch.cat(aux_parts).numpy())
    folded_metrics = p45.metrics(y_test, torch.cat(folded_parts).numpy())
    return dict(main_acc=main_metrics["accuracy"], aux_acc=aux_metrics["accuracy"],
                folded_acc=folded_metrics["accuracy"],
                folded_ba=folded_metrics["balanced_accuracy"],
                max_abs_diff=max_diff, differing_predictions=diff_preds)
