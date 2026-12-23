"""DEFT-inspired frozen-token adapter and label-free target-only SFKD primitives.

This deliberately simplified one-step soft-gate adapter is not the paper's
recursive Gaussian model. All losses are means, with fixed weights in the runner.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def chronological_split(trial_uid):
    """Require canonical physical run/event order; never sort using label suffixes."""
    uids = np.asarray(trial_uid, dtype=str)
    if uids.ndim != 1 or len(uids) < 2 or len(set(uids.tolist())) != len(uids):
        raise ValueError("unique one-dimensional trial UIDs required")
    def key(uid):
        run = re.search(r"\|run-(\d+)\|", uid)
        event = re.search(r"\|event-(\d+)(?:\||$)", uid)
        if run is None or event is None:
            raise ValueError("UID must identify numeric recording run and event")
        return int(run[1]), int(event[1])
    keys = [key(u) for u in uids]
    if keys != sorted(keys) or len(set(keys)) != len(keys):
        raise ValueError("noncanonical chronological recording order")
    half = len(uids) // 2
    return np.arange(half), np.arange(half, len(uids))


def fit_inductive_ea(x_adapt):
    """Fit only the supplied unlabeled adapt trials (np.cov native EA convention)."""
    x = np.asarray(x_adapt, dtype=np.float64)
    if x.ndim != 3 or len(x) == 0 or not np.isfinite(x).all():
        raise ValueError("finite [trials,channels,time] adapt EEG required")
    covariance = np.mean([np.atleast_2d(np.cov(t)) for t in x], axis=0)
    eig, vectors = np.linalg.eigh(covariance)
    floor = max(float(eig.max()) * 1e-12, np.finfo(float).tiny)
    return (vectors * np.maximum(eig, floor) ** -0.5) @ vectors.T


def apply_inductive_ea(x, inverse_root):
    return np.einsum("cd,ndt->nct", inverse_root, np.asarray(x)).astype(np.float32)


def center_logits(logits, adapt_logits, source_mean=None):
    """Inductive when reference=adapt; eval reference is explicitly transductive."""
    z, a = np.asarray(logits), np.asarray(adapt_logits)
    if z.ndim != 2 or a.ndim != 2 or z.shape[1] != a.shape[1] or not len(a):
        raise ValueError("nonempty matching logit matrices required")
    return z - a.mean(axis=0) + (0 if source_mean is None else np.asarray(source_mean))


def sfkd_loss(student_logits, teacher_logits, temperature=2.0):
    """T² KL(p_student || p_teacher), exactly the requested reverse-KL direction.

    F.kl_div(log_student, teacher) would implement the opposite direction.
    No target label enters this operation; teacher targets always detach.
    """
    if temperature <= 0 or student_logits.shape != teacher_logits.shape:
        raise ValueError("positive T and matching logits required")
    log_s = F.log_softmax(student_logits / temperature, dim=-1)
    log_t = F.log_softmax(teacher_logits.detach() / temperature, dim=-1)
    return temperature ** 2 * (log_s.exp() * (log_s - log_t)).sum(-1).mean()


def temporal_variance_loss(content, style, margin=0.1):
    """Style variance + mean hinge(margin + var_style - var_content).

    Variance is over time (dim 2), averaged over channels and width per trial.
    The hinge discourages removal of all content dynamics; it does not prove
    disentanglement or guarantee preservation of task information.
    """
    vc = content.var(dim=2, unbiased=False).mean(dim=(1, 2))
    vs = style.var(dim=2, unbiased=False).mean(dim=(1, 2))
    return vs.mean() + F.relu(margin + vs - vc).mean()


def subject_contrastive_loss(style_vectors, subjects, temperature=0.1):
    """Mean supervised InfoNCE; exclude self and anchors without positives."""
    if temperature <= 0 or len(style_vectors) != len(subjects):
        raise ValueError("positive temperature and aligned subjects required")
    if len(style_vectors) < 2:
        return style_vectors.sum() * 0
    h = F.normalize(style_vectors, dim=-1)
    similarity = h @ h.T / temperature
    diagonal = torch.eye(len(h), dtype=torch.bool, device=h.device)
    positives = (subjects[:, None] == subjects[None, :]) & ~diagonal
    valid = positives.any(dim=1)
    if not valid.any():
        return style_vectors.sum() * 0
    log_probability = similarity - torch.logsumexp(similarity.masked_fill(diagonal, -torch.inf), dim=1, keepdim=True)
    anchor = -(log_probability.masked_fill(~positives, 0)).sum(1) / positives.sum(1).clamp_min(1)
    return anchor[valid].mean()


def reconstruction_loss(reconstructed, original):
    return F.mse_loss(reconstructed, original.detach())


class DeftAdapter(nn.Module):
    """Per-token residual bottlenecks; soft-gated style-mean subtraction once.

    Classifier reads time-averaged content with native electrodes preserved.
    Style affects the one-step refinement but is never concatenated to the head.
    """
    def __init__(self, channels, width=200, hidden=32, classes=2):
        super().__init__()
        self.channels, self.width = channels, width
        def projection():
            return nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden),
                                 nn.GELU(), nn.Linear(hidden, width))
        self.content_projection = projection()
        self.style_projection = projection()
        self.gate = nn.Linear(width, width)
        self.decoder = nn.Linear(width, width)
        self.classifier = nn.Linear(channels * width, classes)

    def decompose(self, z):
        if z.ndim != 4 or z.shape[1] != self.channels or z.shape[-1] != self.width:
            raise ValueError("expected [N,native_channels,time_patches,width]")
        content = z + self.content_projection(z)
        style = z + self.style_projection(z)
        style_bar = style.mean(dim=2, keepdim=True)
        content = content - torch.sigmoid(self.gate(z)) * style_bar
        return content, style

    def forward(self, z, return_parts=False):
        content, style = self.decompose(z)
        feature = content.mean(dim=2).flatten(1)
        logits = self.classifier(feature)
        if return_parts:
            return logits, content, style, self.decoder(content + style)
        return feature, logits


def deft_losses(model, z, y, subjects):
    logits, content, style, reconstruction = model(z, return_parts=True)
    return dict(cls=F.cross_entropy(logits, y),
                tvar=temporal_variance_loss(content, style),
                scon=subject_contrastive_loss(style.mean(dim=(1, 2)), subjects),
                rec=reconstruction_loss(reconstruction, z))


@dataclass(frozen=True)
class UnlabeledAdapt:
    """The student-training boundary: target-only inputs, opaque IDs, no labels."""
    x: torch.Tensor
    subjects: np.ndarray
    opaque_uid: np.ndarray
    held_out: int

    def validate(self):
        if (len(self.x) == 0 or len(self.x) != len(self.subjects)
                or len(self.x) != len(self.opaque_uid)
                or not np.all(np.asarray(self.subjects) == self.held_out)):
            raise ValueError("student may receive ONLY held-out adapt subject trials")
        uids = np.asarray(self.opaque_uid, dtype=str)
        if len(set(uids.tolist())) != len(uids) or any(re.fullmatch(r"[0-9a-f]{64}", u) is None for u in uids):
            raise ValueError("opaque unique SHA256 UIDs required; physical UIDs can expose class labels")
        if not torch.isfinite(self.x).all():
            raise ValueError("nonfinite adapt inputs")


def train_student(model, adapt, teacher_logits, *, epochs, batch_size, lr,
                  weight_decay, seed, temperature=2.0):
    """No source arrays, eval inputs, or target labels accepted by this API."""
    adapt.validate()
    if teacher_logits.shape != (len(adapt.x), 2) or not torch.isfinite(teacher_logits).all():
        raise ValueError("aligned finite binary teacher targets required")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    shuffle = torch.Generator().manual_seed(seed)
    history, random_evidence = [], []
    import hashlib
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(adapt.x), generator=shuffle)
        before = torch.get_rng_state().numpy().tobytes()
        if adapt.x.is_cuda:
            before += torch.cuda.get_rng_state().cpu().numpy().tobytes()
        total = 0.0
        for idx in order.split(batch_size):
            idx = idx.to(adapt.x.device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(adapt.x[idx], return_features=True)[1]
            loss = sfkd_loss(logits, teacher_logits[idx], temperature)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach()) * len(idx)
        schedule.step()
        after = torch.get_rng_state().numpy().tobytes()
        if adapt.x.is_cuda:
            after += torch.cuda.get_rng_state().cpu().numpy().tobytes()
        random_evidence.append(dict(order=hashlib.sha256(order.numpy().tobytes()).hexdigest(),
                                    before=hashlib.sha256(before).hexdigest(), after=hashlib.sha256(after).hexdigest()))
        history.append(dict(epoch=epoch+1, kl=total/len(adapt.x)))
    return history, random_evidence
