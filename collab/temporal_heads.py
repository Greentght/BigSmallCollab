"""Student temporal heads and the verified equal-weight readout."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .temporal_cam import TemporalCAM
from .window_class_cam_kd import reparameterize_student_cam


def classifier(model, architecture):
    if architecture == "adfcnn":
        head = model.classifier
        if (
            len(head) != 2
            or type(head[0]) is not nn.Conv2d
            or type(head[1]) is not nn.LogSoftmax
            or head[1].dim != 1
            or head[0].kernel_size != (1, model.time_out)
            or head[0].groups != 1
        ):
            raise ValueError("ADFCNN requires its native full-time Conv2d and LogSoftmax")
        return head[0]
    if architecture == "ifnet":
        return model.fc
    if architecture == "eegnet":
        return model.fc1
    raise ValueError(f"Unsupported student architecture: {architecture}")


def receiver(model, architecture, classes, seed):
    if architecture not in ("ifnet", "eegnet"):
        raise ValueError(f"Unsupported temporal CAM student: {architecture}")
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        return TemporalCAM(model, architecture, classes)


def take(head, batch):
    value = head.take(batch)
    return value if isinstance(value, tuple) else (value, None)


def ensemble_scores(main, auxiliary, architecture, alpha=0.5):
    value = (1 - alpha) * main + alpha * auxiliary
    return F.log_softmax(value, dim=1) if architecture == "adfcnn" else value


def fold(model, head, architecture, alpha=0.5):
    if architecture not in ("ifnet", "eegnet"):
        raise ValueError("Generic CAM folding supports IFNet and EEGNet")
    return reparameterize_student_cam(model, head, architecture, alpha)
