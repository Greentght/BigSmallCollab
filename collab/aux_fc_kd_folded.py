"""Teacher-only flattened auxiliary KD and literal native-classifier folding."""
from __future__ import annotations

import copy
import math
import torch
from torch import nn

from collab.direct_fc_kd import (DirectFCKDLoss, effective_kd_weight,
                                 student_objective, gradient_probe)


class AuxFC(nn.Module):
    """Capture the exact native linear input, including native train dropout."""
    def __init__(self, model, architecture, seed):
        super().__init__()
        if architecture not in ('ifnet', 'eegnet'):
            raise ValueError('Only native IFNet/EEGNet classifiers are supported')
        self.architecture = architecture
        self.classifier = 'fc' if architecture == 'ifnet' else 'fc1'
        native = getattr(model, self.classifier)
        if not isinstance(native, nn.Linear):
            raise ValueError('Native classifier must be linear')
        # CPU initialization touches neither CUDA generator nor native CPU RNG.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            self.aux_fc = nn.Linear(native.in_features, native.out_features,
                                    bias=native.bias is not None)
        self._feature = None
        self._handle = native.register_forward_pre_hook(self._capture)

    def _capture(self, _module, inputs):
        self._feature = inputs[0]

    def take(self, batch):
        feature, self._feature = self._feature, None
        if feature is None or feature.ndim != 2 or feature.shape[0] != batch:
            raise ValueError('Aux-FC requires the current flattened native classifier input')
        return self.aux_fc(feature)

    def close(self):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self._feature = None


def fold_aux_fc(model, auxiliary, architecture, alpha=.5):
    """Copy the eval model, materialize its native constraint, then merge linears."""
    if (architecture not in ('ifnet', 'eegnet') or auxiliary.architecture != architecture
            or any(m.training for m in model.modules())
            or not math.isfinite(alpha) or not 0 <= alpha <= 1):
        raise ValueError('Matching eval model and finite alpha in [0,1] required')
    classifier = 'fc' if architecture == 'ifnet' else 'fc1'
    native, aux = getattr(model, classifier), auxiliary.aux_fc
    if (native.weight.shape != aux.weight.shape
            or (native.bias is None) != (aux.bias is None)):
        raise ValueError('Auxiliary and native classifier shapes differ')
    # The hook owner may hold a non-leaf feature; exclude it from deepcopy.
    folded = copy.deepcopy(model, {id(auxiliary): auxiliary})
    for module in folded.modules():
        module._forward_hooks.clear()
        module._forward_pre_hooks.clear()
        module._backward_hooks.clear()
    target = getattr(folded, classifier)
    with torch.no_grad():
        weight = native.weight.detach()
        if architecture == 'ifnet':
            weight = torch.renorm(weight, p=2, dim=0, maxnorm=native.max_norm)
            target.max_norm = float('inf')
        target.weight.copy_((1-alpha)*weight + alpha*aux.weight.detach().to(weight))
        if target.bias is not None:
            target.bias.copy_((1-alpha)*native.bias.detach() + alpha*aux.bias.detach().to(target.bias))
    return folded.eval()
