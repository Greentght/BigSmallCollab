"""Optimizer construction and epoch-end updates shared by the active few-shot methods."""

import numpy as np

from .registry import require


def make_optimizer(parameters, settings, *, lr, weight_decay, named_parameters=None):
    import torch

    cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[settings["optimizer_type"]]
    optimizer_parameters = parameters
    default_weight_decay = weight_decay
    if settings.get("filter_bias_and_bn", False):
        if named_parameters is None:
            raise ValueError("filtered weight decay requires named model parameters")
        decay, no_decay = [], []
        for name, parameter in named_parameters:
            if not parameter.requires_grad:
                continue
            if parameter.ndim <= 1 or name.endswith(".bias"):
                no_decay.append(parameter)
            else:
                decay.append(parameter)
        optimizer_parameters = []
        if decay:
            optimizer_parameters.append({"params": decay, "weight_decay": weight_decay})
        if no_decay:
            optimizer_parameters.append({"params": no_decay, "weight_decay": 0.0})
        if not optimizer_parameters:
            raise ValueError("optimizer has no trainable parameters")
        default_weight_decay = 0.0

    opt = cls(
        optimizer_parameters,
        lr=lr,
        weight_decay=default_weight_decay,
        eps=settings["optimizer_eps"],
        betas=tuple(settings["optimizer_betas"]),
    )
    for group in opt.param_groups:
        group["base_lr"] = lr
    return opt


def epoch_lr(base, schedule, epoch, total, steps_per_epoch=1):
    """Rate set after epoch 1..total.

    The retained zero-warmup schedule keeps its original epoch-index formula.
    Warmup recipes use the benchmark's per-batch cosine table, sampled at the
    cumulative step count after each epoch because the reference updates only
    at epoch boundaries.
    """
    require(1 <= epoch <= total, "invalid epoch")
    if schedule["type"] == "constant" and schedule["update"] == "none":
        return base
    require(
        schedule["type"] == "epoch_cosine"
        and schedule["update"] == "epoch_end",
        "unsupported LR schedule",
    )
    warmup_epochs = int(schedule["warmup_epochs"])
    min_lr = float(schedule["min_lr"])
    if warmup_epochs == 0 and min_lr == 0:
        # Same expression, order of operations and NumPy backend as retained results.
        return base * 0.5 * (1 + np.cos(np.pi * epoch / total))

    steps_per_epoch = int(steps_per_epoch)
    require(steps_per_epoch > 0, "invalid steps per epoch")
    total_steps = total * steps_per_epoch
    warmup_steps = warmup_epochs * steps_per_epoch
    require(0 <= warmup_steps < total_steps, "invalid warmup duration")
    warmup = np.linspace(0.0, base, warmup_steps) if warmup_steps else np.array([])
    decay_steps = total_steps - warmup_steps
    decay = np.array(
        [
            min_lr + 0.5 * (base - min_lr) * (1 + np.cos(np.pi * step / decay_steps))
            for step in range(decay_steps)
        ]
    )
    values = np.concatenate((warmup, decay))
    step_index = min(epoch * steps_per_epoch, total_steps - 1)
    return float(values[step_index])


def end_epoch(optimizer, schedule, epoch, total, steps_per_epoch=1):
    for group in optimizer.param_groups:
        group["lr"] = epoch_lr(
            group["base_lr"], schedule, epoch, total, steps_per_epoch=steps_per_epoch
        )
