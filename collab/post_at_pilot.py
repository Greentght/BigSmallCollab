"""Full BD-KD divergences, symmetric PCGrad, and explicit EEG CAT-KD adaptation.

Sources: arxiv.org/html/2212.12965v2 (Eqs. 2,4 and entropy-gap rule);
github.com/tianheyu927/PCGrad (symmetric conflict projection, summed gradients);
github.com/GzyAftermath/CAT-KD (pool, class-wise L2 normalization, mean MSE).

CAT's original GAP/linear readout is unavailable for NeuroGPT's global MLP.
We therefore train a separate, uniformly defined pointwise class readout on
each full-trial terminal feature map. Its CE-only control is mandatory. This
is an EEG online adaptation, not a claim of unchanged-paper reproduction.
"""
from __future__ import annotations

import random

import torch
from torch import nn
from torch.nn import functional as F


def kl_per_sample(log_p, log_q):
    """KL(p || q), preserving the differentiation of either argument."""
    return (log_p.exp() * (log_p - log_q)).sum(-1)


def balanced_divergences(teacher, student, temperature, v=2.0):
    """Return independent teacher/student BD-KD terms and detached diagnostics.

    Keep the original unnormalized weighted sum. Forward/reverse divergence
    arguments are distinct from which network receives the gradient.
    """
    if temperature <= 0 or v <= 1:
        raise ValueError('BD-KD requires positive temperature and v > 1')
    lt, ls = [F.log_softmax(z / temperature, dim=-1) for z in (teacher, student)]
    with torch.no_grad():
        ht = -(lt.exp() * lt).sum(-1)
        hs = -(ls.exp() * ls).sum(-1)
        gap = hs - ht
        wf = torch.where(gap < 0, gap.new_tensor(v), gap.new_tensor(1.))
        wr = torch.where(gap < 0, gap.new_tensor(1.), gap.new_tensor(v))
    big = kl_per_sample(lt, ls.detach()).mean() * temperature ** 2
    forward = kl_per_sample(lt.detach(), ls)
    reverse = kl_per_sample(ls, lt.detach())
    small = (wf * forward + wr * reverse).mean() * temperature ** 2
    stats = dict(entropy_gap=float(gap.mean()), forward_preferred_fraction=float((gap < 0).float().mean()),
                 forward_kl=float(forward.mean().detach()), reverse_kl=float(reverse.mean().detach()))
    return (big, small), stats


def supervised_parts(outputs, labels, p):
    """Preserve the existing DS reduction and each receiving-side coefficient."""
    result = []
    for side, own in enumerate(outputs):
        weights = [1, 1] if side == 0 else p['student_aux_weights']
        terms = [F.cross_entropy(z, labels) for z in own[1:]]
        ds = torch.stack(terms).mean() if weights == [1, 1] else sum(w*t for w,t in zip(weights, terms))/sum(weights)
        alpha = p['alpha_teacher' if side == 0 else 'alpha_student']
        result.append([F.cross_entropy(own[0], labels), alpha * ds])
    return result


class SymmetricPCGrad:
    """Project each objective against randomly ordered original peer gradients.

    Only backbone gradients are replaced. Classifier and DS head gradients
    retain their ordinary summed objectives. A private Python RNG avoids
    changing model/dropout/sampler streams, and is saved for exact resume.
    """
    def __init__(self, parameters, seed):
        self.parameters = [p for p in parameters if p.requires_grad]
        self.rng = random.Random(seed)
        self.last = {}

    def state_dict(self):
        return {'rng': self.rng.getstate()}

    def load_state_dict(self, value):
        self.rng.setstate(value['rng'])

    def project(self, objectives):
        gradients, used = [], None
        for objective in objectives:
            values = torch.autograd.grad(objective, self.parameters, retain_graph=True, allow_unused=True)
            flags = [g is not None for g in values]
            used = flags if used is None else [a or b for a,b in zip(used, flags)]
            gradients.append(torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1)
                                        for p,g in zip(self.parameters, values)]))
        if any(not torch.isfinite(g).all() for g in gradients):
            raise FloatingPointError('Nonfinite PCGrad objective gradient')
        projected = [g.clone() for g in gradients]
        conflicts, comparisons = 0, 0
        for i, value in enumerate(projected):
            order = list(range(len(gradients))); self.rng.shuffle(order)
            for j in order:
                if i == j:
                    continue
                other = gradients[j]
                dot = value @ other
                norm = other @ other
                comparisons += 1
                if dot < 0 and norm > 0:
                    value.sub_(dot / norm * other)
                    conflicts += 1
        merged = torch.stack(projected).sum(0)
        self.last = dict(objectives=len(objectives), conflicts=conflicts, comparisons=comparisons,
                         original_norms=[float(g.norm()) for g in gradients], merged_norm=float(merged.norm()))
        return merged, used

    def assign(self, merged, used):
        pos = 0
        for parameter, active in zip(self.parameters, used):
            size = parameter.numel()
            parameter.grad = merged[pos:pos+size].reshape_as(parameter).clone() if active else None
            pos += size


def backbone_parameters(model, architecture):
    classifier_paths = {'cbramod': ('classifier',), 'mirepnet': ('clshead',),
                        'neurogpt': ('fc', 'final_layer'), 'ifnet': ('fc',), 'eegnet': ('fc1',)}
    excluded = {id(p) for path in classifier_paths[architecture] for p in getattr(model, path).parameters()}
    return [p for p in model.parameters() if id(p) not in excluded]


def terminal_module(model, architecture):
    return {'cbramod': lambda: model.backbone, 'mirepnet': lambda: model.transformer,
            'neurogpt': lambda: model.encoder, 'ifnet': lambda: model.stem,
            'eegnet': lambda: model.pooling3}[architecture]()


def temporal_features(value, architecture, batch):
    """Keep native terminal time positions; never classify cropped windows."""
    if architecture == 'cbramod':
        value = value.mean(1).transpose(1, 2)  # electrode mean, four native patches
    elif architecture == 'mirepnet':
        value = value.transpose(1, 2)
    elif architecture == 'neurogpt':
        if value.shape[0] != batch * 2:
            raise ValueError('NeuroGPT must retain both native chunks')
        value = value.reshape(batch, 2, value.shape[1], value.shape[2]).flatten(1, 2).transpose(1, 2)
    elif architecture == 'eegnet':
        value = value.squeeze(2)
    if value.ndim != 3 or value.shape[0] != batch:
        raise ValueError('Expected one full-trial terminal [B,features,time] map')
    return value


def class_attention_loss(own, peer, bins=4):
    """CAT-KD's pool/normalize/MSE, using a 1-D EEG time axis and all classes."""
    own = F.normalize(F.adaptive_avg_pool1d(own, bins), p=2, dim=-1, eps=1e-12)
    peer = F.normalize(F.adaptive_avg_pool1d(peer.detach(), bins), p=2, dim=-1, eps=1e-12)
    if own.shape != peer.shape:
        raise ValueError('CAT must match the same ordered class identities')
    return F.mse_loss(own, peer)


class AuxiliaryCAMs(nn.Module):
    """Pointwise class readouts; GAP yields one auxiliary prediction per trial."""
    def __init__(self, models, architectures, classes):
        super().__init__()
        self.architectures = tuple(architectures)
        channels = {'cbramod': lambda m: 200, 'mirepnet': lambda m: m.clshead.in_features,
                    'neurogpt': lambda m: 40, 'ifnet': lambda m: m.stem.out_planes,
                    'eegnet': lambda m: 16}
        self.readouts = nn.ModuleList(nn.Conv1d(channels[name](model), classes, 1)
                                      for model,name in zip(models,architectures))
        self.features = {}
        self.handles = []
        for i, (model, name) in enumerate(zip(models, architectures)):
            def capture(_module, _inputs, output, side=i):
                self.features[side] = output
            self.handles.append(terminal_module(model, name).register_forward_hook(capture))

    def take(self, batch):
        if set(self.features) != {0, 1}:
            raise ValueError('Missing current-forward CAM features')
        maps = [readout(temporal_features(self.features[i], name, batch))
                for i, (readout, name) in enumerate(zip(self.readouts, self.architectures))]
        self.features.clear()
        return [value.mean(-1) for value in maps], maps

    def clear(self):
        self.features.clear()

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear(); self.clear()
