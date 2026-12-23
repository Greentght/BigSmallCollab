"""Stage 1 identity collaboration. No foundation-model code is imported here."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def conditional_linear_cka(student, reference, labels, eps=1e-12):
    """Macro mean of within-class biased linear CKA, skipping singleton classes.

    The sample-Gram formula equals ||H.T Z||_F²/(||H.T H||_F
    ||Z.T Z||_F+eps) but avoids large feature-by-feature matrices. The
    reference is always detached. A degenerate class contributes zero.
    """
    if student.ndim != 2 or reference.ndim != 2 or labels.ndim != 1:
        raise ValueError("expected student/reference [B,D] and labels [B]")
    if len(student) != len(reference) or len(student) != len(labels):
        raise ValueError("unaligned CKA batch")
    reference = reference.detach()
    terms = []
    for label in labels.unique():
        keep = labels == label
        if int(keep.sum()) < 2:
            continue
        h, z = student[keep], reference[keep]
        h, z = h - h.mean(0), z - z.mean(0)
        kh, kz = h @ h.T, z @ z.T
        terms.append((kh * kz).sum() /
                     (torch.linalg.vector_norm(kh) * torch.linalg.vector_norm(kz) + eps))
    return torch.stack(terms).mean() if terms else student.sum() * 0


def cka_weight(epoch, maximum=0.2, warmup=5, ramp=5):
    """One-based epochs: 1..5 zero, 6..10 0.04..0.20, then 0.20."""
    return maximum * min(1.0, max(0.0, (epoch - warmup) / ramp))


class ZeroInitFiLM(nn.Module):
    def __init__(self, fingerprint_dim, channels, seed=100666):
        super().__init__()
        # All new Linear tensors are created on CPU; preserve CPU RNG. No CUDA
        # generator is touched, including a caller's current-device generator.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.net = nn.Sequential(nn.Linear(fingerprint_dim, 32), nn.ReLU(),
                                     nn.Linear(32, 2 * channels))
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)
        self.channels = channels

    def forward(self, feature_map, fingerprint):
        if feature_map.shape[1] != self.channels or len(feature_map) != len(fingerprint):
            raise ValueError("FiLM feature/fingerprint shape mismatch")
        gamma, beta = self.net(fingerprint).chunk(2, dim=1)
        shape = (len(feature_map), self.channels) + (1,) * (feature_map.ndim - 2)
        return feature_map * (1 + gamma.reshape(shape)) + beta.reshape(shape)


class FilmStudent(nn.Module):
    """Hook exactly the requested native terminal map; preserve native forward."""
    def __init__(self, student, name, fingerprint_dim, seed=100666):
        super().__init__()
        self.student = student
        name = name.lower()
        if name == "ifnet":
            terminal, channels = student.stem.power, 64
        elif name == "eegnet":
            terminal, channels = student.pooling3, 16
        elif name == "adfcnn":
            terminal, channels = student.backbone, 8
        else:
            raise ValueError(f"unsupported student {name}")
        self.film = ZeroInitFiLM(fingerprint_dim, channels, seed)
        self._fingerprint = None
        self._hook = terminal.register_forward_hook(self._modulate)

    def _modulate(self, module, inputs, output):
        if self._fingerprint is None:
            raise RuntimeError("FiLM forward requires an explicit fingerprint")
        return self.film(output, self._fingerprint)

    def forward(self, x, fingerprint, return_features=False):
        self._fingerprint = fingerprint
        try:
            return self.student(x, return_features=return_features)
        finally:
            self._fingerprint = None


def l2_normalize(x):
    x = np.asarray(x)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


class TrainingOnlyFingerprintPCA:
    """Explicit fit indices make accidental target inclusion a hard error."""
    def fit(self, features, subjects, train_indices, held_out):
        x, s, idx = np.asarray(features), np.asarray(subjects), np.asarray(train_indices)
        expected = np.flatnonzero(s != held_out)
        if not np.array_equal(idx, expected) or len(np.unique(s[idx])) != 8:
            raise ValueError("PCA must fit exactly the eight source subjects, in order")
        self.train_indices_ = idx.copy()
        self.training_subjects_ = np.unique(s[idx])
        self.scaler_ = StandardScaler().fit(x[idx])
        self.pca_ = PCA(n_components=min(64, len(idx) - 1, x.shape[1]),
                        svd_solver="full", random_state=666)
        self.pca_.fit(self.scaler_.transform(x[idx]))
        return self

    def transform(self, features):
        return l2_normalize(self.pca_.transform(self.scaler_.transform(features))).astype(np.float32)


def sample_other_trials(subjects, indices, rng, k=16):
    """Sample K distinct same-subject trials for every i, strictly excluding i."""
    s, indices = np.asarray(subjects), np.asarray(indices, dtype=np.int64)
    groups = {u: np.flatnonzero(s == u) for u in np.unique(s)}
    sampled = []
    for i in indices:
        candidates = groups[s[i]]
        candidates = candidates[candidates != i]
        if len(candidates) < k:
            raise ValueError("subject needs at least K+1 source trials")
        sampled.append(rng.choice(candidates, size=k, replace=False))
    return np.stack(sampled)


def training_fingerprints(projected_source, source_subjects, rng, k=16,
                          dropout=0.1, jitter=0.05):
    draws = sample_other_trials(source_subjects, np.arange(len(source_subjects)), rng, k)
    e = l2_normalize(projected_source[draws].mean(axis=1))
    e = e * (rng.random(e.shape) >= dropout) / (1 - dropout)
    e = e + rng.normal(0, jitter, size=e.shape)
    return l2_normalize(e).astype(np.float32), draws


def gradient_diagnostics(ce, auxiliary, parameters, effective_weight):
    parameters = [p for p in parameters if p.requires_grad]
    a = torch.autograd.grad(ce, parameters, retain_graph=True, allow_unused=True)
    b = torch.autograd.grad(auxiliary, parameters, retain_graph=True, allow_unused=True)
    zero = ce.new_zeros(())
    dot = sum(((x * y).sum() for x, y in zip(a, b) if x is not None and y is not None), zero)
    na = sum((x.square().sum() for x in a if x is not None), zero).sqrt()
    nb = sum((x.square().sum() for x in b if x is not None), zero).sqrt()
    return dict(grad_cosine_ce_cka=float((dot / (na * nb + 1e-12)).detach()),
                aux_to_main_grad_ratio=float((nb / (na + 1e-12)).detach()),
                effective_aux_to_main_grad_ratio=float((nb * effective_weight / (na + 1e-12)).detach()))
