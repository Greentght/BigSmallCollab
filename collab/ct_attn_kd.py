"""Signed static/dynamic C x T receivers; auxiliary heads receive KD only."""
from __future__ import annotations
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
from collab.window_class_cam_kd import WindowClassCAMKDLoss

MODES = {'real': 'window_cam_kd', 'uniform': 'uniform_smooth', 'shuffled': 'shuffled_window_kd'}


class CTAttentionReceiver(nn.Module):
    def __init__(self, model, architecture, route, seed):
        super().__init__()
        if architecture not in ('ifnet', 'eegnet') or route not in ('a', 'b'):
            raise ValueError('Only the two declared student architectures/routes are supported')
        self.architecture, self.route = architecture, route
        native = getattr(model, 'fc' if architecture == 'ifnet' else 'fc1')
        self.channels, self.steps = (64, 8) if architecture == 'ifnet' else (16, 31)
        if native.in_features != self.channels * self.steps:
            raise ValueError('Native flatten shape differs from fixed 4s receiver')
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            if route == 'a':
                self.A = nn.Parameter(torch.ones(self.channels, self.steps))
            else:
                self.gate = nn.Conv1d(self.channels, self.channels, 1)
            self.readout = nn.Conv1d(self.channels, native.out_features, 1)
        self._feature = None
        self._handle = getattr(model, 'stem' if architecture == 'ifnet' else 'pooling3').register_forward_hook(self._capture)

    def _capture(self, _module, _inputs, output):
        self._feature = output

    def forward(self, feature):
        if feature.ndim != 3 or tuple(feature.shape[1:]) != (self.channels, self.steps):
            raise ValueError('Expected fixed native [B,D,T] feature')
        attended = feature * (self.A.unsqueeze(0) if self.route == 'a' else 1. + torch.tanh(self.gate(feature)))
        maps = self.readout(attended)
        return maps.mean(-1), F.adaptive_avg_pool1d(maps, 4)

    def take(self, batch):
        feature, self._feature = self._feature, None
        if feature is None or feature.shape[0] != batch:
            raise ValueError('Receiver requires current native forward')
        if self.architecture == 'eegnet':
            feature = feature.squeeze(2)
        return self(feature)

    def temporal_statistics(self):
        if self.route != 'a':
            return None
        a = self.A.detach()
        return dict(negative_fraction=float((a < 0).float().mean()), zero_fraction=float((a == 0).float().mean()),
                    positive_fraction=float((a > 0).float().mean()), mean=float(a.mean()), std=float(a.std(unbiased=False)),
                    temporal_std_mean=float(a.std(-1, unbiased=False).mean()), min=float(a.min()), max=float(a.max()),
                    temporal_mean=a.mean(0).cpu().tolist(), temporal_negative_fraction=(a < 0).float().mean(0).cpu().tolist())

    def close(self):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self._feature = None


def fold_factorized(model, head, architecture, alpha=.5):
    """Materialize W[k,d]*A[d,t]/T in the original linear classifier."""
    if (head.route != 'a' or head.architecture != architecture or architecture not in ('ifnet', 'eegnet')
            or any(m.training for m in model.modules()) or not math.isfinite(alpha) or not 0 <= alpha <= 1):
        raise ValueError('Matching static receiver, eval model and alpha in [0,1] required')
    name = 'fc' if architecture == 'ifnet' else 'fc1'
    native = getattr(model, name)
    merged = copy.deepcopy(model, {id(head): head})
    for module in merged.modules():
        module._forward_hooks.clear()
        module._forward_pre_hooks.clear()
        module._backward_hooks.clear()
    target = getattr(merged, name)
    with torch.no_grad():
        weight = native.weight.detach()
        if architecture == 'ifnet':
            weight = torch.renorm(weight, p=2, dim=0, maxnorm=native.max_norm)
            target.max_norm = float('inf')
        effective = head.readout.weight.detach().squeeze(-1).unsqueeze(-1) * head.A.detach().unsqueeze(0) / head.steps
        target.weight.copy_((1-alpha)*weight + alpha*effective.flatten(1).to(weight))
        if target.bias is None:
            raise ValueError('Native bias required')
        target.bias.copy_((1-alpha)*native.bias.detach() + alpha*head.readout.bias.detach().to(target.bias))
    return merged.eval()


class CTAttentionKDLoss(nn.Module):
    def __init__(self, route, mode='real', temperature=4., use_entropy_gate=True, joint_weight=.5):
        super().__init__()
        if route not in ('a', 'b') or mode not in MODES or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError('Invalid route, target mode or temperature')
        self.route, self.mode, self.temperature = route, mode, temperature
        self.use_entropy_gate, self.joint_weight = use_entropy_gate, joint_weight
        self.wcc = WindowClassCAMKDLoss(temperature, 4, use_entropy_gate, MODES[mode])

    def targets(self, teacher, student):
        if student.ndim != 3 or student.shape[1] < 2 or student.shape[-1] != 4:
            raise ValueError('Expected student [B,K>=2,4] windows')
        if self.mode == 'uniform':
            target = torch.zeros_like(student).detach()
        else:
            if teacher is None or teacher.shape != student.shape:
                raise ValueError('Expected matching teacher windows')
            target = teacher.detach()
        p1 = target.softmax(1)
        entropy = -(p1*p1.clamp_min(1e-12).log()).sum(1)
        gate = ((1-entropy/math.log(student.shape[1])).clamp(0, 1)
                if self.use_entropy_gate and self.mode != 'uniform' else torch.ones_like(entropy))
        if self.mode == 'shuffled':
            target, gate = target.roll(1, 0), gate.roll(1, 0)
        return target, gate

    def forward(self, teacher, student, compute_diagnostics=True):
        wcc, diag = self.wcc(teacher, student, compute_diagnostics=compute_diagnostics)
        target, gate = self.targets(teacher, student)
        temp = self.temperature
        bins = F.kl_div(F.log_softmax(student.flatten(1)/temp, 1),
                        F.softmax(target.flatten(1)/temp, 1), reduction='none').sum(1)*temp**2
        trial_gate = gate.mean(1)
        joint = (trial_gate*bins).sum()/(trial_gate.sum()+1e-8)
        loss = wcc if self.route == 'a' else wcc+self.joint_weight*joint
        if compute_diagnostics:
            diag.update(wcc_loss=float(wcc.detach()), joint_ct_loss=float(joint.detach()), auxiliary_loss=float(loss.detach()))
        return loss, diag
