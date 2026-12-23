"""TKD baseline training and the shared teacher path for CG-TKD."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from collab.unified_pack4_probe import UnifiedPack4TeacherProbe
from collab.temporal_adfcnn import BranchAlignedADFReceiver
from collab.temporal_heads import receiver as temporal_receiver, take
from collab.temporal_schedule import effective_kd_weight
from collab.window_class_cam_kd import WindowClassCAMKDLoss

from .native_core import Native, fixed
from .optimization import make_optimizer, end_epoch


def receiver(model, architecture, kind, classes, seed, input_samples=1000, target_steps=4):
    if kind != "cam":
        raise ValueError("TKD supports the temporal class readout only")
    if architecture == "adfcnn":
        return BranchAlignedADFReceiver(model, classes, seed, input_samples, target_steps)
    return temporal_receiver(model, architecture, classes, seed)


def make_probe(task, native):
    parameters = task.p
    seed = task.seed + parameters["probe_head_seed_offset"]
    channels = task.split["x_cal_raw"].shape[1]
    return UnifiedPack4TeacherProbe(
        native.net,
        native.name,
        task.classes,
        channels,
        seed,
        target_steps=parameters["target_steps"],
    ).to(task.device)


def teacher(task):
    native = Native(task, task.names[0])
    parameters = task.p
    probe = make_probe(task, native)
    optimizer = make_optimizer(
        probe.parameters(),
        parameters["probe_optimizer"],
        lr=parameters["probe_lr"],
        weight_decay=parameters["probe_wd"],
    )
    native.trace["probe_lr"] = parameters["probe_lr"]
    series = []
    try:
        for epoch in range(1, native.epochs + 1):
            targets = torch.empty(
                len(task.y), task.classes, parameters["target_steps"], device=task.device
            )

            def objective(indices, _logits, ce):
                pooled, maps = probe.take(len(indices))
                maps = F.adaptive_avg_pool1d(maps, parameters["target_steps"])
                targets[indices] = maps.detach()
                optimizer.zero_grad(set_to_none=True)
                F.cross_entropy(pooled, task.y[indices], weight=task.weight).backward()
                torch.nn.utils.clip_grad_norm_(
                    probe.parameters(), parameters["probe_clip"], error_if_nonfinite=True
                )
                optimizer.step()
                return ce

            native.epoch(epoch, objective)
            end_epoch(optimizer, parameters["probe_lr_schedule"], epoch, native.epochs)
            series.append(targets)
    finally:
        probe.close()
    native.trace.update(
        probe_sha256=fixed.state_hash(probe),
        targets_sha256=fixed.array_sha(torch.stack(series).cpu().numpy()),
    )
    return series, native.scores(native.test)[0]


def heads(task):
    series, teacher_prediction = teacher(task)
    native = Native(task, task.names[1])
    parameters = task.p
    seed = task.seed + parameters["head_seed_offset"] + parameters["head_model_seed_offset"]
    head = receiver(
        native.net,
        native.name,
        "cam",
        task.classes,
        seed,
        native.train.shape[-1],
        parameters["target_steps"],
    ).to(task.device)
    native.attach(head.parameters(), parameters["aux_head_lr"])
    criterion = WindowClassCAMKDLoss(
        temperature=parameters["temperature"],
        target_steps=parameters["target_steps"],
        use_entropy_gate=parameters["use_entropy_gate"],
    )
    try:
        for epoch in range(1, native.epochs + 1):
            target = series[epoch - 1]
            strength = effective_kd_weight(
                epoch,
                parameters["kd_weight"],
                parameters["warmup_epochs"],
                parameters["ramp_epochs"],
            )

            def objective(indices, _logits, ce):
                _, maps = take(head, len(indices))
                kd, _ = criterion(target[indices], maps, compute_diagnostics=False)
                return ce + strength * kd

            native.epoch(epoch, objective)
        head.eval()
        native.net.eval()
        native.trace["head_sha256"] = fixed.state_hash(head)

        def auxiliary(batch):
            return take(head, batch)[0]

        def pair(values):
            return tuple(value.cpu().numpy() for value in native.scores(values, auxiliary))

        main_cal, aux_cal = pair(native.train)
        main_test, aux_test = pair(native.test)
        return (main_cal, aux_cal), (main_test, aux_test), teacher_prediction
    finally:
        head.close()


def run(task):
    _, (main, auxiliary), teacher_prediction = heads(task)
    mode = task.plan["fusion"]["mode"]
    if mode != "raw_equal":
        raise ValueError("Unverified TKD readout")
    task.trace["fusion"] = {"mode": mode}
    return {
        task.names[0]: teacher_prediction,
        "main": main,
        "aux": auxiliary,
        "fused": (main + auxiliary) * 0.5,
    }
