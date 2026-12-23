"""Linear whole-trial KL and native taps without dependencies on historical queues."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from collab.weighted_kd import trial_weights


def classifier(net, name):
    return net.get_submodule(
        dict(
            cbramod="classifier",
            neurogpt="final_layer",
            mirepnet="clshead",
            ifnet="fc",
            eegnet="fc1",
            adfcnn="classifier.0",
        )[name]
    )


class Aggregate(nn.Linear):
    """Initialize as the mean of four class-centered window scores."""

    def __init__(self, k):
        super().__init__(4 * k, k)
        with torch.no_grad():
            self.weight.copy_(torch.eye(k).repeat(1, 4) / 4)
            self.bias.zero_()

    def forward(self, maps):
        if maps.ndim != 3 or maps.shape[1:] != (self.out_features, 4):
            raise ValueError("expected four class score vectors")
        centered = maps - maps.mean(1, keepdim=True)
        return super().forward(centered.transpose(1, 2).reshape(len(maps), -1))


def post_loss(teacher_maps, student_maps, teacher_agg, student_agg, temp, sample_weight=None):
    with torch.no_grad():
        prob = teacher_maps.softmax(1)
        entropy = -(prob * prob.clamp_min(1e-12).log()).sum(1)
        weight = (1 - entropy / math.log(teacher_maps.shape[1])).clamp(0, 1).sum(-1)
        target = (teacher_agg(teacher_maps) / temp).softmax(1)
    logp = (student_agg(student_maps) / temp).log_softmax(1)
    divergence = F.kl_div(logp, target, reduction="none").sum(1) * temp**2
    sample_weight = trial_weights(sample_weight, divergence)
    if sample_weight is not None:
        weight = weight * sample_weight
    return (weight * divergence).sum() / (weight.sum() + 1e-8)
