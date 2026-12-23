"""Optimizer construction and epoch-end updates shared by the active few-shot methods."""

import numpy as np

from .registry import require


def make_optimizer(parameters, settings, *, lr, weight_decay):
    import torch

    cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[settings["optimizer_type"]]
    opt = cls(
        parameters,
        lr=lr,
        weight_decay=weight_decay,
        eps=settings["optimizer_eps"],
        betas=tuple(settings["optimizer_betas"]),
    )
    opt.param_groups[0]["base_lr"] = lr
    return opt


def epoch_lr(base, schedule, epoch, total):
    """Rate after epoch 1..total. Epoch 1 starts at the configured base rate."""
    require(1 <= epoch <= total, "invalid epoch")
    if schedule["type"] == "constant" and schedule["update"] == "none":
        return base
    require(
        schedule["type"] == "epoch_cosine"
        and schedule["update"] == "epoch_end"
        and schedule["warmup_epochs"] == 0
        and schedule["min_lr"] == 0,
        "unsupported LR schedule",
    )
    # Same expression, order of operations and NumPy backend as the retained results.
    return base * 0.5 * (1 + np.cos(np.pi * epoch / total))


def end_epoch(optimizer, schedule, epoch, total):
    for group in optimizer.param_groups:
        group["lr"] = epoch_lr(group["base_lr"], schedule, epoch, total)
