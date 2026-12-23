"""Inductive, label-free calibration and edge adaptation for the arena.

Fitting APIs accept adapt inputs only. Evaluation is a separate read-only step.
The label-aware stress-set constructor belongs to the benchmark coordinator,
never to an adaptation algorithm.
"""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_key] = "1"

import copy
import hashlib
import types
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.special import softmax
from collab.sfkd_deft_ablation import kl_distill_loss


def _matrix(x):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 2 or min(a.shape) == 0 or not np.isfinite(a).all():
        raise ValueError("finite nonempty [N,C] matrix required")
    return a


def fit_prior_align_shift(adapt_logits, tolerance=1e-10, max_iter=20000):
    """Zero-sum bias whose adapt softmax marginal is uniform (float64).

    Binary: monotone bisection of the log-odds intercept. Multiclass:
    iterative proportional fitting (one-dimensional column Sinkhorn scaling).
    No labels, source statistics, or eval logits enter this fit.
    """
    z = _matrix(adapt_logits)
    c = z.shape[1]
    if c < 2:
        raise ValueError("at least two classes required")
    if c == 2:
        gap = z[:, 0] - z[:, 1]
        lo, hi = float(gap.min()-80), float(gap.max()+80)
        for _ in range(256):
            mid = (lo+hi)/2
            marginal = softmax(np.column_stack((gap-mid, np.zeros(len(gap)))), axis=1)[:, 0].mean()
            if abs(marginal-0.5) < tolerance:
                return np.array([mid/2, -mid/2])
            if marginal > 0.5:
                lo = mid
            else:
                hi = mid
    else:
        delta = np.zeros(c)
        for _ in range(max_iter):
            marginal = softmax(z-delta, axis=1).mean(0)
            if np.max(np.abs(marginal-1/c)) < tolerance:
                return delta
            delta += np.log(np.maximum(marginal, np.finfo(float).tiny)*c)
            delta -= delta.mean()
    raise RuntimeError("prior alignment failed to converge")


def fit_logit_zscore(adapt_logits):
    z = _matrix(adapt_logits)
    return dict(mean=z.mean(0), std=z.std(0, ddof=0))


def apply_logit_zscore(logits, fitted):
    return (_matrix(logits)-fitted["mean"])/(fitted["std"]+1e-6)


def make_imbalanced_adapt_splits(adapt_indices, y_adapt, *, seed, key=""):
    """Maximal common-sized exact 3:1 subsets, one per majority polarity.

    Dedicated SHA256-keyed RNG; sampling without replacement; restore chronology.
    Only the coordinator uses labels to *construct* the prespecified stress set.
    Evaluation indices are intentionally not accepted or returned by this API.
    """
    indices, y = np.asarray(adapt_indices), np.asarray(y_adapt)
    if indices.ndim != 1 or indices.shape != y.shape or len(np.unique(indices)) != len(indices):
        raise ValueError("unique indices and aligned labels required")
    if set(y.tolist()) != {0, 1}:
        raise ValueError("binary adapt labels required for stress-set construction")
    pools = [np.flatnonzero(y == c) for c in (0, 1)]
    k = min(map(len, pools))//3
    if k < 1:
        raise ValueError("at least three adapt trials per class required")
    result = {}
    for majority in (0, 1):
        digest = hashlib.sha256(f"{key}|{seed}|majority={majority}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        counts = [3*k if c == majority else k for c in (0, 1)]
        relative = np.sort(np.concatenate([rng.choice(pools[c], counts[c], replace=False) for c in (0, 1)]))
        result[f"class{majority}_heavy"] = dict(indices=indices[relative], counts=counts,
            actual_ratios=[n/(4*k) for n in counts], majority=majority)
    return result


def classifier_module(model):
    """The actual affine readout, including ADFCNN's full-span Conv2d."""
    for attr in ("fc", "fc1", "classifier"):
        module = getattr(model, attr, None)
        if isinstance(module, nn.Sequential):
            module = module[0]
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            return module
    raise TypeError(f"unsupported readout: {type(model).__name__}")


def native_logits(model, x):
    output = model(x)
    return output[1] if isinstance(output, tuple) else output


@torch.no_grad()
def extract_penultimate_and_head(model, x, batch_size=32):
    """Capture the affine readout's input and return an immutable Linear copy.

    ADFCNN's terminal full-span Conv2d is exactly Linear(flatten(feature_map)).
    Its native output additionally applies LogSoftmax: this helper returns the
    *pre*-LogSoftmax affine logits. Probabilities/argmax are identical, but
    classwise z-score/centering of native log-probabilities need not be.
    Restore model state: native max-norm forwards mutate even in eval mode.
    """
    state, training = copy.deepcopy(model.state_dict()), model.training
    affine = classifier_module(model)
    captured, weights = [], []
    def capture(module, args, output):
        captured.append(args[0].detach().flatten(1).clone())
        if not weights:
            weights.extend([module.weight.detach().flatten(1).clone(),
                            None if module.bias is None else module.bias.detach().clone()])
    handle = affine.register_forward_hook(capture)
    try:
        model.eval()
        for chunk in x.split(batch_size):
            native_logits(model, chunk)
        h = torch.cat(captured)
        devices = [h.device.index] if h.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            head = nn.Linear(h.shape[1], weights[0].shape[0], bias=weights[1] is not None,
                             device=h.device, dtype=h.dtype)
        head.weight.copy_(weights[0])
        if head.bias is not None:
            head.bias.copy_(weights[1])
        head.requires_grad_(False)
        return h, head
    finally:
        handle.remove()
        model.load_state_dict(state)
        model.train(training)


def batchnorm_layers(model):
    return [(n, m) for n, m in model.named_modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]


@torch.no_grad()
def update_adabn(model, x_adapt):
    """One full-adapt pass, dropout disabled, exact batch statistics per BN.

    PyTorch stores unbiased running variance. Every BN is in training mode
    during the pass so downstream layers see normalized adapt activations.
    The adapted model is subsequently frozen in eval mode (inductive).
    """
    model.eval()
    layers = batchnorm_layers(model)
    momenta = [m.momentum for _, m in layers]
    try:
        for _, m in layers:
            if not m.track_running_stats:
                raise ValueError("inductive AdaBN requires running-stat buffers")
            m.reset_running_stats()
            m.momentum = None
            m.train()
        native_logits(model, x_adapt)
    finally:
        for (_, m), momentum in zip(layers, momenta):
            m.momentum = momentum
        model.eval()
    return len(layers)


def _entropy(logits):
    logp = F.log_softmax(logits, dim=1)
    return -(logp.exp()*logp).sum(1).mean()


def _adapt_unsupervised(original, x_adapt, *, mode, steps, lr):
    model = copy.deepcopy(original)
    model.eval()  # disable dropout; selectively enable normalization below
    model.requires_grad_(mode == "shot")
    head = classifier_module(model)
    if mode == "shot":
        head.requires_grad_(False)
    else:
        for m in model.modules():
            if isinstance(m, (nn.modules.batchnorm._BatchNorm, nn.LayerNorm)):
                for p in m.parameters(recurse=False):
                    p.requires_grad_(True)
    # Native IFNet/ADFCNN max-norm forwards mutate even frozen parameters.
    # Project once to the effective source inference weights, then freeze their
    # forward implementation too. SHOT must not keep changing its hypothesis.
    projected = []
    for name,m in model.named_modules():
        if (hasattr(m, 'max_norm') and isinstance(m,(nn.Linear,nn.Conv2d))
                and not any(p.requires_grad for p in m.parameters(recurse=False))):
            with torch.no_grad():
                m.weight.copy_(torch.renorm(m.weight,p=2,dim=0,maxnorm=m.max_norm))
            standard = nn.Linear.forward if isinstance(m,nn.Linear) else nn.Conv2d.forward
            m.forward = types.MethodType(standard,m)
            projected.append(name)
    for _, m in batchnorm_layers(model):
        m.reset_running_stats()
        m.momentum = None
        m.train()
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("no adaptable parameters")
    optimizer = torch.optim.Adam(params, lr=lr)
    history = []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        z = native_logits(model, x_adapt)
        loss = _entropy(z)
        if mode == "shot":
            pbar = F.softmax(z, dim=1).mean(0)
            loss += (pbar*pbar.clamp_min(1e-12).log()).sum()
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite adaptation objective")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        optimizer.step()
        history.append(float(loss.detach()))
    # Freeze statistics from a fresh full pass with terminal affine/features.
    update_adabn(model, x_adapt)
    model.eval()
    return model, dict(objective=mode, steps=steps, lr=lr, history=history,
                       bn_count=len(batchnorm_layers(model)), dropout=False,
                       frozen_native_constraints_projected_once=projected,
                       bn_refit="terminal_full_adapt_pass")


def run_tent(model, x_adapt, steps=10, lr=1e-3):
    """Inductive TENT variant: normalization affine entropy; eval uses frozen BN."""
    return _adapt_unsupervised(model, x_adapt, mode="tent", steps=steps, lr=lr)


def run_shot_im(model, x_adapt, steps=10, lr=5e-4):
    """SHOT-IM only, no pseudo-label term; freeze the affine classifier."""
    return _adapt_unsupervised(model, x_adapt, mode="shot", steps=steps, lr=lr)


def adapt_student_kd_warm(original, x_adapt, teacher_logits, *, seed,
                          epochs=30, lr=5e-4, weight_decay=1e-4,
                          batch_size=32, temperature=2., kl_mode="reverse"):
    """Copy weights in RAM; no source/eval arrays or target labels accepted."""
    if teacher_logits.shape != (len(x_adapt), 2) or not torch.isfinite(teacher_logits).all():
        raise ValueError("finite aligned binary teacher targets required")
    model = copy.deepcopy(original)
    model.requires_grad_(True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    generator = torch.Generator().manual_seed(seed)
    history = []
    for _ in range(epochs):
        model.train()
        total = 0.
        for idx in torch.randperm(len(x_adapt), generator=generator).split(batch_size):
            idx = idx.to(x_adapt.device)
            optimizer.zero_grad(set_to_none=True)
            loss = kl_distill_loss(native_logits(model, x_adapt[idx]), teacher_logits[idx],
                                   kl_mode=kl_mode, temperature=temperature)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach())*len(idx)
        schedule.step()
        history.append(total/len(x_adapt))
    model.eval()
    return model, dict(epochs=epochs, lr=lr, weight_decay=weight_decay, batch_size=batch_size,
        temperature=temperature, kl_mode=kl_mode, optimizer="AdamW", scheduler="epoch_cosine",
        history=history)
