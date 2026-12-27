"""Temporal-CE structural control under the explicit LOSO protocol."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from collab.temporal_heads import take
from collab.temporal_schedule import effective_kd_weight, student_objective

from experiments import tkd, cg_tkd as native_cg
from experiments.native_core import Native


def run(task):
    p = task.p
    native = Native(task, task.names[1])
    head = tkd.receiver(
        native.net,
        native.name,
        "cam",
        task.classes,
        task.seed + p["head_seed_offset"] + p["head_model_seed_offset"],
        native.train.shape[-1],
        p["target_steps"],
    ).to(task.device)
    native.attach(head.parameters(), p["aux_head_lr"])
    try:
        for epoch in range(1, native.epochs + 1):
            weight = effective_kd_weight(
                epoch, p["kd_weight"], p["warmup_epochs"], p["ramp_epochs"]
            )

            def objective(indices, _logits, ce):
                _, maps = take(head, len(indices))
                maps = F.adaptive_avg_pool1d(maps, p["target_steps"])
                labels = task.y[indices, None].expand(-1, p["target_steps"])
                auxiliary = F.cross_entropy(maps, labels)
                return student_objective(ce, auxiliary, weight)

            native.epoch(epoch, objective)
        native.net.eval()
        head.eval()
        main, aux = native.scores(native.test, lambda size: take(head, size)[0])
        fused, error = native_cg.folded_scores(native, head, main, aux)
        task.trace["temporal_ce"] = {
            "auxiliary_supervision": "mean of four per-window label CE",
            "warmup_epochs": p["warmup_epochs"],
            "ramp_epochs": p["ramp_epochs"],
            "max_weight": p["kd_weight"],
            "folded_error": error,
        }
        task.trace["fusion"] = {"mode": "raw_equal", "alpha": 0.5}
        return {"main": main, "aux": aux, "fused": fused}
    finally:
        head.close()
