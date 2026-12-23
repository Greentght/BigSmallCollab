"""Training-only linear physiological heads and literal native-classifier folding.

ADFCNN's native LogSoftmax is retained: parity compares normalized mixtures.
No receiver, hook, auxiliary module, or extra operation survives folding.
"""
from __future__ import annotations

import copy
import math
import torch
from torch import nn
from torch.nn import functional as F

from collab.all45_nocam_vs_kd import classifier, ensemble_scores
from collab.direct_fc_kd import effective_kd_weight, student_objective, gradient_probe


class PhysioHead(nn.Module):
    def __init__(self, model, architecture, form, *, seed, columns=6, pi=None,
                 readout_weight=None, readout_bias=None,feature_scale=None,feature_offset=None):
        super().__init__()
        if form not in ('form1', 'form2'):
            raise ValueError(form)
        self.architecture, self.form = architecture, form
        native = classifier(model, architecture)
        self.classes = native.weight.shape[0]
        self.dimension = native.weight[0].numel()
        self.max_norm = getattr(native, 'max_norm', None)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(int(seed))
            if form == 'form1':
                self.columns = int(columns)
                weights = torch.ones(columns) / columns if pi is None else torch.as_tensor(pi).float()
                if (weights.shape != (columns,) or not torch.isfinite(weights).all()
                        or (weights < 0).any() or abs(float(weights.sum()) - 1) > 1e-5):
                    raise ValueError('Aggregation must be a probability simplex')
                self.register_buffer('pi', weights)
                self.projection = nn.Linear(self.dimension, self.classes * columns)
            else:
                v = torch.as_tensor(readout_weight).detach().float().clone()
                b = torch.as_tensor(readout_bias).detach().float().clone()
                if v.ndim != 2 or v.shape[0] != self.classes or b.shape != (self.classes,):
                    raise ValueError('Readout must be [K,P] plus [K]')
                self.register_buffer('readout_weight', v)
                self.register_buffer('readout_bias', b)
                scale=torch.ones(v.shape[1]) if feature_scale is None else torch.as_tensor(feature_scale).float().clone()
                offset=torch.zeros(v.shape[1]) if feature_offset is None else torch.as_tensor(feature_offset).float().clone()
                if (scale.shape!=(v.shape[1],) or offset.shape!=scale.shape or
                        not torch.isfinite(scale).all() or not torch.isfinite(offset).all() or (scale<=0).any()):
                    raise ValueError('Finite positive bottleneck scales and aligned offsets required')
                self.register_buffer('feature_scale',scale)
                self.register_buffer('feature_offset',offset)
                conditioned=v.double()*scale.double()[None,:]
                self.register_buffer('readout_pinv', torch.linalg.pinv(conditioned,rtol=1e-6).float())
                self.projection = nn.Linear(self.dimension, v.shape[1])
        self._feature = None
        self._handle = native.register_forward_pre_hook(self._capture)
        self.project_native_norm_()

    def _capture(self, _module, inputs):
        self._feature = inputs[0].flatten(1)

    def features(self, batch):
        value, self._feature = self._feature, None
        if value is None or value.shape != (batch, self.dimension):
            raise ValueError('Missing exact current native classifier input')
        return value

    def effective(self):
        w, b = self.projection.weight, self.projection.bias
        if self.form == 'form1':
            return ((w.reshape(self.classes, self.columns, -1) * self.pi[None, :, None]).sum(1),
                    (b.reshape(self.classes, self.columns) * self.pi[None, :]).sum(1))
        # Accumulate the composite in float64: constrained A may retain a large
        # nullspace of V, so multiplying two float32 matrices can cancel poorly.
        conditioned=self.readout_weight.double()*self.feature_scale.double()[None,:]
        return ((conditioned @ w.double()).to(w.dtype),
                (conditioned @ b.double()+self.readout_weight.double()@self.feature_offset.double()+
                 self.readout_bias.double()).to(b.dtype))

    @torch.no_grad()
    def project_native_norm_(self):
        """Project composite rows while retaining the frozen Form-2 readout.

        For Form 2, V^+(renorm(VA)-VA) is the minimum-norm correction to A.
        It gives the native row projection exactly when V has full row rank.
        The fallback common contraction also covers rank-deficient readouts.
        """
        if self.max_norm is None:
            return
        w, _ = self.effective()
        target = torch.renorm(w, p=2, dim=0, maxnorm=self.max_norm)
        if self.form == 'form1':
            scale = (target.norm(dim=1) / w.norm(dim=1).clamp_min(1e-20))
            self.projection.weight.mul_(scale[:, None].expand(-1, self.columns).reshape(-1, 1))
        else:
            self.projection.weight.add_(self.readout_pinv @ (target - w))
            largest = self.effective()[0].norm(dim=1).max()
            if largest > self.max_norm:
                self.projection.weight.mul_(self.max_norm / (largest + 1e-7))

    def forward(self, features):
        representation = self.projection(features)
        if self.form == 'form1':
            representation = representation.reshape(-1, self.classes, self.columns)
        else:
            # Return physical coordinates for the unchanged alignment loss.
            # The trainable affine map uses conditioned coordinates; V stays
            # exactly frozen. A_physical = diag(scale) A_parameterized.
            representation=representation*self.feature_scale+self.feature_offset
        # This is algebraically V(Af+c)+b / sum_m pi_m Z_m, evaluated as
        # one composite affine map to avoid unnecessary float32 cancellation.
        logits = F.linear(features, *self.effective())
        return representation, logits

    def take(self, batch, *, detach=False):
        value = self.features(batch)
        return self(value.detach() if detach else value)

    def close(self):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self._feature = None


def distillation_loss(head, representation, logits, target_representation, target_logits=None,
                      temperature=4.):
    """Pure teacher guidance; no auxiliary label CE or stochastic operations."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Positive finite temperature required')
    target = target_representation.detach()
    if representation.shape != target.shape:
        raise ValueError('Teacher/student representation shapes differ')
    if head.form == 'form1':
        per_column = F.kl_div(F.log_softmax(representation / temperature, dim=1),
                             F.softmax(target / temperature, dim=1), reduction='none').sum(1)
        return (per_column * head.pi[None, :]).sum(1).mean() * temperature ** 2
    if target_logits is None:
        target_logits = F.linear(target, head.readout_weight, head.readout_bias)
    feature = F.smooth_l1_loss(representation, target)
    kl = F.kl_div(F.log_softmax(logits / temperature, dim=1),
                  F.softmax(target_logits.detach() / temperature, dim=1), reduction='batchmean')
    return feature + temperature ** 2 * kl


def fold_physio_head(model, head, alpha=.5):
    if (any(m.training for m in model.modules()) or not math.isfinite(alpha) or not 0 <= alpha <= 1):
        raise ValueError('Eval model and alpha in [0,1] required')
    native = classifier(model, head.architecture)
    merged = copy.deepcopy(model, {id(head): head})
    for module in merged.modules():
        module._forward_hooks.clear()
        module._forward_pre_hooks.clear()
        module._backward_hooks.clear()
    target = classifier(merged, head.architecture)
    with torch.no_grad():
        w = native.weight.detach().flatten(1)
        if hasattr(native, 'max_norm'):
            w = torch.renorm(w, p=2, dim=0, maxnorm=native.max_norm)
            target.max_norm = float('inf')
        extra, bias = head.effective()
        if head.max_norm is not None and (extra.norm(dim=1) > head.max_norm + 1e-5).any():
            raise ValueError('Auxiliary effective weight escaped native max_norm')
        target.weight.copy_(((1-alpha)*w + alpha*extra).reshape_as(target.weight))
        if target.bias is None:
            if torch.count_nonzero(bias):
                raise ValueError('Cannot fold nonzero bias into a bias-free classifier')
        else:
            target.bias.copy_((1-alpha)*native.bias + alpha*bias)
    return merged.eval()


def freeze_teacher(model):
    model.eval()
    model.requires_grad_(False)
    return model
