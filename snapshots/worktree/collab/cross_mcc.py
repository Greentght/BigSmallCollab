"""Cross-model minimum class confusion for paired binary predictions."""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F


def cross_mcc(self_logits: torch.Tensor, peer_logits: torch.Tensor,
              temperature: float = 2.0):
    """Return one directional loss and detached batch diagnostics.

    Both inputs describe the same trials in the same order. The caller owns
    trial-ID alignment. The peer predictions and their entropy weights are
    constants for this direction.
    """
    if (self_logits.ndim != 2 or self_logits.shape[1] != 2
            or self_logits.shape[0] == 0 or self_logits.shape != peer_logits.shape):
        raise ValueError('Cross-MCC expects matching nonempty [batch, 2] logits')
    if self_logits.device != peer_logits.device:
        raise ValueError('Cross-MCC logits must be on the same device')
    if not math.isfinite(float(temperature)) or temperature <= 0:
        raise ValueError('temperature must be finite and positive')

    # Normalizing the weighted peer probabilities along the batch dimension
    # gives exactly the rows of the specified row-normalized confusion matrix.
    # The log-domain calculation keeps rare peer classes numerically meaningful.
    with torch.autocast(device_type=self_logits.device.type, enabled=False):
        self_prob = F.softmax(self_logits.float() / temperature, dim=1)
        peer_log_prob = F.log_softmax(peer_logits.detach().float() / temperature, dim=1)
        peer_prob = peer_log_prob.exp()
        entropy = -(peer_prob * peer_log_prob).sum(dim=1)
        weights = 1.0 + torch.exp(-entropy)
        weighted_log_peer = peer_log_prob + weights.log().unsqueeze(1)
        normalized_peer = F.softmax(weighted_log_peer, dim=0)
        normalized_confusion = normalized_peer.transpose(0, 1) @ self_prob
        loss = (normalized_confusion[0, 1] + normalized_confusion[1, 0]) / 2.0
        row_mass = torch.logsumexp(weighted_log_peer, dim=0).exp()

    if not torch.isfinite(loss):
        raise FloatingPointError('Cross-MCC loss is not finite')
    return loss, {
        'normalized_confusion': normalized_confusion.detach(),
        'row_mass': row_mass.detach(),
        'peer_predicted_classes': torch.bincount(peer_prob.argmax(dim=1), minlength=2).detach(),
    }
