"""Explicit receiving-side losses for the eight-setting DML-DS/AT search."""
from torch.nn import functional as F
import torch

from collab.dcm import mutual_losses
from collab.cross_domain_features import match_resolution


def linear_ramp(epoch, warmup, length):
    if length < 1 or warmup < 0:
        raise ValueError('Invalid loss schedule')
    return min(1., max(0., (epoch - warmup) / length))


def losses(outputs, labels, p, epoch):
    scale = linear_ramp(epoch, p['kl_warmup_epochs'], p['kl_ramp_epochs'])
    alphas = (p['alpha_teacher'], p['alpha_student'])
    weights = (p['lambda_teacher_from_student'], p['lambda_student_from_teacher'])
    result = [mutual_losses(outputs, labels, 'dml_ds', p['temperature'], alphas[i],
                            weights[i] * scale)[i] for i in range(2)]
    r = p['student_aux_weights']
    # Keep the old mean/reduction order exactly for the default candidate.
    if r != [1, 1]:
        own, peer = outputs[1], outputs[0]
        aux = [F.cross_entropy(x, labels) for x in own[1:]]
        ds = sum(a * b for a, b in zip(r, aux)) / sum(r)
        kl = F.kl_div(F.log_softmax(own[0] / p['temperature'], dim=-1),
                      F.softmax(peer[0].detach() / p['temperature'], dim=-1),
                      reduction='batchmean') * p['temperature'] ** 2
        result[1] = F.cross_entropy(own[0], labels) + alphas[1] * ds + weights[1] * scale * kl
    return result


def attention(source, target, weights):
    terms = []
    for own, peer in zip(source, target):
        own, peer = match_resolution(own, peer.detach())
        a = F.normalize(own.square().mean(1).flatten(1), dim=1, eps=1e-12)
        b = F.normalize(peer.square().mean(1).flatten(1), dim=1, eps=1e-12)
        terms.append((a - b).square().mean())
    terms = torch.stack(terms)
    if weights == [1, 1, 1]:
        return terms.sum(), terms.detach()
    return (terms * terms.new_tensor(weights)).sum(), terms.detach()
