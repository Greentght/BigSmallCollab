"""EEG_v1 building blocks for an explicitly adapted TSCSCD experiment.

The published abstract establishes the CSH/SSC/SSL components at a high level.
The exact formulas and implementation details in this module follow the fixed
EEG_v1 protocol documented in ``docs/tscscd_eeg_implementation_spec.md``.
"""
from __future__ import annotations

from collections.abc import Mapping
import copy
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


EPOCHS_FOR_CSH = tuple(range(1, 101))
EPS_SSC = 1e-6
CONDITIONS = (
    'KD_SINGLE_MATCHED',
    'SSC_SINGLE',
    'KD_MULTIHEAD',
    'SSC_MULTIHEAD_NO_REG',
    'SSC_SSL_FULL',
    'CSH_SHUFFLE_FULL',
)
MULTIHEAD_CONDITIONS = frozenset({
    'KD_MULTIHEAD', 'SSC_MULTIHEAD_NO_REG', 'SSC_SSL_FULL',
    'CSH_SHUFFLE_FULL',
})
SSC_CONDITIONS = frozenset({
    'SSC_SINGLE', 'SSC_MULTIHEAD_NO_REG', 'SSC_SSL_FULL',
    'CSH_SHUFFLE_FULL',
})
LEARNABLE_W_CONDITIONS = frozenset({
    'SSC_MULTIHEAD_NO_REG', 'SSC_SSL_FULL', 'CSH_SHUFFLE_FULL',
})
REGULARIZED_CONDITIONS = frozenset({'SSC_SSL_FULL', 'CSH_SHUFFLE_FULL'})


def _uid_rows(uids: Any) -> list[tuple[int, ...]]:
    values = np.asarray(uids, dtype=np.int64)
    if values.ndim != 2 or values.shape[1] < 1:
        raise ValueError('UIDs must be a two-dimensional integer array')
    return [tuple(int(v) for v in row) for row in values.tolist()]


def align_by_uid(source_uids: Any, expected_uids: Any, **arrays: Any) -> dict[str, np.ndarray]:
    """Align arrays by unique UIDs and reject missing, extra, or duplicate IDs."""
    source = _uid_rows(source_uids)
    expected = _uid_rows(expected_uids)
    if len(set(source)) != len(source) or len(set(expected)) != len(expected):
        raise ValueError('UIDs must be unique')
    if len(source) != len(expected) or set(source) != set(expected):
        raise ValueError('UID sets differ')
    position = {uid: index for index, uid in enumerate(source)}
    order = np.asarray([position[uid] for uid in expected], dtype=np.int64)
    aligned: dict[str, np.ndarray] = {}
    for name, values in arrays.items():
        values = np.asarray(values)
        if values.ndim == 0 or values.shape[0] != len(source):
            raise ValueError(f'{name} does not have one row per UID')
        aligned[name] = values[order]
    return aligned


def _validate_probabilities(probabilities: np.ndarray, n: int, name: str) -> np.ndarray:
    result = np.asarray(probabilities, dtype=np.float64)
    if result.ndim != 2 or result.shape[0] != n or result.shape[1] < 2:
        raise ValueError(f'{name} must have shape [n_uid, n_classes>=2]')
    if not np.isfinite(result).all() or (result < -1e-7).any():
        raise ValueError(f'{name} contains non-finite or negative probabilities')
    if not np.allclose(result.sum(axis=1), 1.0, rtol=1e-5, atol=1e-6):
        raise ValueError(f'{name} rows must sum to one')
    return result


def normalize_csh(c_raw: Any) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit EEG_v1 min-max normalization on the supplied source training rows."""
    values = np.asarray(c_raw, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError('c_raw must be a finite one-dimensional vector')
    minimum = float(values.min()) if len(values) else 0.0
    maximum = float(values.max()) if len(values) else 0.0
    degenerate = not len(values) or maximum == minimum
    normalized = np.ones_like(values) if degenerate else (values - minimum) / (maximum - minimum)
    summary = {
        'method': 'source_train_uid_min_max_v1',
        'fit_uid_count': int(len(values)),
        'c_raw_min': minimum,
        'c_raw_max': maximum,
        'degenerate': bool(degenerate),
        'degenerate_policy': 'all c_i=1; SSC remains equal to Teacher',
        'normalized_min': float(normalized.min()) if len(normalized) else None,
        'normalized_max': float(normalized.max()) if len(normalized) else None,
    }
    return normalized.astype(np.float32), summary


def compute_csh(
    train_uids: Any,
    train_labels: Any,
    kd_epochs: Mapping[int, Mapping[str, Any]],
    ce_epochs: Mapping[int, Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute fixed CSH from aligned ordinary-softmax probabilities at epochs 1–100.

    ``p`` is the true-class probability from the KD student (S); ``p_prime`` is
    the true-class probability from the CE student (S'). Epoch zero is never
    consumed. Each epoch is independently aligned so stored row order is not
    trusted.
    """
    uids = np.asarray(train_uids, dtype=np.int64)
    labels = np.asarray(train_labels, dtype=np.int64)
    uid_keys = _uid_rows(uids)
    if len(set(uid_keys)) != len(uid_keys) or labels.shape != (len(uids),):
        raise ValueError('training UIDs must be unique and labels must match')
    expected_epochs = set(EPOCHS_FOR_CSH)
    if set(int(e) for e in kd_epochs) != expected_epochs:
        raise ValueError('KD trajectory must contain exactly epochs 1 through 100')
    if set(int(e) for e in ce_epochs) != expected_epochs:
        raise ValueError('CE trajectory must contain exactly epochs 1 through 100')

    n, k = len(uids), None
    p = np.empty((n, 100), dtype=np.float64)
    p_prime = np.empty((n, 100), dtype=np.float64)
    for column, epoch in enumerate(EPOCHS_FOR_CSH):
        aligned: list[np.ndarray] = []
        for name, track, target in (
            ('KD', kd_epochs[epoch], p), ('CE', ce_epochs[epoch], p_prime),
        ):
            epoch_value = int(np.asarray(track.get('epoch', epoch)).item())
            if epoch_value != epoch:
                raise ValueError(f'{name} trajectory key/epoch mismatch at {epoch}')
            epoch_labels = np.asarray(track['y'], dtype=np.int64)
            probabilities = _validate_probabilities(track['probabilities'],
                                                     len(epoch_labels), name)
            if probabilities.shape[1] != len(np.unique(labels)):
                raise ValueError(f'{name} class column count differs from training labels')
            values = align_by_uid(
                track['uids'], uids, y=epoch_labels, probabilities=probabilities)
            if not np.array_equal(values['y'], labels):
                raise ValueError(f'{name} labels do not match the UID-aligned source labels')
            if k is None:
                k = values['probabilities'].shape[1]
            if values['probabilities'].shape[1] != k:
                raise ValueError('class columns changed between epochs')
            if (labels < 0).any() or (labels >= k).any():
                raise ValueError('labels must index the fixed probability columns')
            target[:, column] = values['probabilities'][np.arange(n), labels]
            aligned.append(target[:, column])

    weights = (100.0 - np.arange(1, 101, dtype=np.float64)) / 100.0
    difference = np.abs(p - p_prime).sum(axis=1)
    weighted_kd_true = (p * weights[None, :]).sum(axis=1)
    c_raw = difference * weighted_kd_true
    c_norm, normalization = normalize_csh(c_raw)
    return {
        'D': difference.astype(np.float32),
        'B': weighted_kd_true.astype(np.float32),
        'c_raw': c_raw.astype(np.float32),
        'c_norm': c_norm,
        'normalization': normalization,
        'epochs_used': [1, 100],
        'probability_order': 'p=DELAYED_KD_ALL (S); p_prime=BASE_CE (S\')',
    }


def shuffle_csh_within_source_class(
    uids: Any,
    subjects: Any,
    labels: Any,
    scores: Any,
    seed: int,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Shuffle fixed scores within source-subject × true-class groups.

    Destination rows receive scores from the UID listed in ``source_uid``.
    Groups are traversed in stable UID order, and nonconstant groups receive a
    non-identity permutation.
    """
    uids = np.asarray(uids, dtype=np.int64)
    subjects = np.asarray(subjects, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float32)
    n = len(uids)
    if subjects.shape != (n,) or labels.shape != (n,) or scores.shape != (n,):
        raise ValueError('UID, subject, label, and score row counts differ')
    if not np.isfinite(scores).all():
        raise ValueError('CSH scores must be finite')
    uid_rows = _uid_rows(uids)
    if len(set(uid_rows)) != n:
        raise ValueError('UIDs must be unique before shuffling')
    rng = np.random.default_rng(int(seed))
    shuffled = scores.copy()
    mapping: list[dict[str, Any]] = []
    for subject in sorted(np.unique(subjects).tolist()):
        for label in sorted(np.unique(labels).tolist()):
            indices = np.flatnonzero((subjects == subject) & (labels == label))
            indices = np.asarray(sorted(indices.tolist(), key=lambda i: uid_rows[i]), dtype=np.int64)
            group_scores = scores[indices]
            if len(indices) < 2:
                status = 'insufficient_group_size'
                permutation = np.arange(len(indices), dtype=np.int64)
            elif np.all(group_scores == group_scores[0]):
                status = 'constant_scores'
                permutation = np.arange(len(indices), dtype=np.int64)
            else:
                permutation = rng.permutation(len(indices))
                while np.array_equal(permutation, np.arange(len(indices))):
                    permutation = rng.permutation(len(indices))
                status = 'shuffled'
                shuffled[indices] = group_scores[permutation]
            for destination_position, source_position in enumerate(permutation.tolist()):
                destination = int(indices[destination_position])
                source = int(indices[source_position])
                mapping.append({
                    'subject': int(subject), 'label': int(label),
                    'destination_uid': uid_rows[destination],
                    'source_uid': uid_rows[source],
                    'score_before': float(scores[destination]),
                    'score_after': float(shuffled[destination]),
                    'group_status': status,
                })
    if not np.array_equal(np.sort(scores), np.sort(shuffled)):
        raise RuntimeError('fixed CSH shuffle changed the marginal distribution')
    return shuffled, mapping


def ssc_correct_probabilities(
    teacher_probabilities: torch.Tensor,
    c_scores: torch.Tensor,
    labels: torch.Tensor,
    eps: float = EPS_SSC,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """EEG_v1 nonnegative probability transfer, with raw-risk diagnostics."""
    q = teacher_probabilities
    c = c_scores.to(device=q.device, dtype=q.dtype).reshape(-1)
    y = labels.to(device=q.device, dtype=torch.long).reshape(-1)
    if q.ndim != 2 or q.shape[0] != len(y) or len(c) != len(y) or q.shape[1] < 2:
        raise ValueError('teacher probabilities, CSH, and labels have incompatible shapes')
    if not torch.isfinite(q).all() or (q < -1e-7).any():
        raise ValueError('teacher probabilities must be finite and nonnegative')
    if not torch.allclose(q.sum(1), torch.ones_like(c), atol=1e-6, rtol=1e-5):
        raise ValueError('teacher probability rows must sum to one')
    if not torch.isfinite(c).all() or (c < 0).any() or (c > 1).any():
        raise ValueError('CSH values must be finite and lie in [0,1]')
    if (y < 0).any() or (y >= q.shape[1]).any():
        raise ValueError('labels do not index the teacher probability columns')
    row = torch.arange(len(y), device=q.device)
    q_y = q[row, y]
    requested = 1.0 - c
    raw_target = q_y - requested
    raw_negative = raw_target < 0
    delta = torch.minimum(requested, torch.clamp(q_y - float(eps), min=0.0))
    onehot = F.one_hot(y, num_classes=q.shape[1]).to(dtype=q.dtype)
    corrected = q + (delta / (q.shape[1] - 1)).unsqueeze(1) * (1.0 - onehot)
    corrected = corrected - delta.unsqueeze(1) * onehot
    if (corrected < -1e-7).any() or not torch.allclose(
            corrected.sum(1), torch.ones_like(c), atol=1e-6, rtol=1e-5):
        raise RuntimeError('SSC correction violated nonnegativity or probability mass')
    truncated = delta + 1e-12 < requested
    entropy = -(q.clamp_min(1e-12) * q.clamp_min(1e-12).log()).sum(1)
    risk = {
        'requested_transfer_mean': float(requested.mean().detach().cpu()) if len(c) else 0.0,
        'delta_mean': float(delta.mean().detach().cpu()) if len(c) else 0.0,
        'delta_min': float(delta.min().detach().cpu()) if len(c) else 0.0,
        'delta_max': float(delta.max().detach().cpu()) if len(c) else 0.0,
        'truncated_rows': int(truncated.sum().detach().cpu()),
        'truncation_fraction': float(truncated.float().mean().detach().cpu()) if len(c) else 0.0,
        'raw_negative_target_rows': int(raw_negative.sum().detach().cpu()),
        'raw_negative_target_probability_entries': int(raw_negative.sum().detach().cpu()),
        'raw_negative_minimum': float(raw_target.min().detach().cpu()) if len(c) else 0.0,
        'teacher_true_probability_mean': float(q_y.mean().detach().cpu()) if len(c) else 0.0,
        'teacher_true_probability_after_mean': float((q_y - delta).mean().detach().cpu()) if len(c) else 0.0,
        'teacher_entropy_mean': float(entropy.mean().detach().cpu()) if len(c) else 0.0,
        'argmax_flip_count': int((q.argmax(1) != corrected.argmax(1)).sum().detach().cpu()),
        'argmax_flip_fraction': float((q.argmax(1) != corrected.argmax(1)).float().mean().detach().cpu()) if len(c) else 0.0,
        'eps': float(eps),
    }
    return corrected, risk


class IFNetHeadBank(nn.Module):
    """Read three genuine IFNet depths and add shallow/intermediate heads.

    Hooks observe ``stem.sconv`` and ``stem.interFre`` without changing the
    backbone. The existing ``fc`` remains the deepest head.
    """

    def __init__(
        self,
        backbone: nn.Module,
        num_classes: int,
        *,
        multihead: bool,
        learned_w: bool,
        auxiliary_seed: int,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.num_classes = int(num_classes)
        self.multihead = bool(multihead)
        self.learned_w = bool(learned_w)
        self._tap_paths = ('stem.sconv', 'stem.interFre', 'fc')
        if self.multihead:
            # Head construction uses its own RNG fork so the common warm-up
            # Student RNG and the later dropout stream remain untouched.
            with torch.random.fork_rng(devices=[], enabled=True):
                torch.random.default_generator.manual_seed(int(auxiliary_seed))
                self.shallow_head = nn.Linear(backbone.stem.sconv.conv.out_channels,
                                              self.num_classes)
                self.middle_head = nn.Linear(backbone.stem.tconv[0].conv.out_channels,
                                             self.num_classes)
            self.shallow_head.to(backbone.fc.weight.device)
            self.middle_head.to(backbone.fc.weight.device)
        else:
            self.shallow_head = None
            self.middle_head = None
        head_count = 3 if self.multihead else 1
        if self.learned_w:
            self.v = nn.Parameter(torch.zeros(head_count, self.num_classes,
                                               device=backbone.fc.weight.device))
            self.register_buffer('fixed_weights', torch.empty(0, device=backbone.fc.weight.device))
        else:
            self.register_parameter('v', None)
            self.register_buffer('fixed_weights', torch.ones(
                head_count, self.num_classes, device=backbone.fc.weight.device))
        self.tap_shapes: dict[str, tuple[int, ...]] = {}

    def weights(self) -> torch.Tensor:
        if self.v is None:
            return self.fixed_weights
        return 2.0 * torch.sigmoid(self.v)

    def auxiliary_parameters(self):
        if not self.multihead:
            return iter(())
        params = list(self.shallow_head.parameters()) + list(self.middle_head.parameters())
        if self.v is not None:
            params.append(self.v)
        return iter(params)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        if not self.multihead:
            _, deep_logits = self.backbone(x, return_features=True)
            self.tap_shapes = {'deep_feature': (int(x.shape[0]), int(self.backbone.feat_dim))}
            return [deep_logits]
        captures: dict[str, torch.Tensor] = {}

        def capture(name):
            def hook(_module, _inputs, output):
                captures[name] = output
            return hook

        handles = [
            self.backbone.stem.sconv.register_forward_hook(capture('shallow')),
            self.backbone.stem.interFre.register_forward_hook(capture('middle')),
        ]
        try:
            deep_feature, deep_logits = self.backbone(x, return_features=True)
        finally:
            for handle in handles:
                handle.remove()
        if set(captures) != {'shallow', 'middle'}:
            raise RuntimeError('IFNet feature taps did not both execute')
        shallow_feature = captures['shallow']
        middle_feature = captures['middle']
        if shallow_feature.ndim != 3 or middle_feature.ndim != 3:
            raise RuntimeError('shallow/intermediate taps must be temporal feature maps')
        z_shallow = self.shallow_head(shallow_feature.mean(dim=-1))
        z_middle = self.middle_head(middle_feature.mean(dim=-1))
        self.tap_shapes = {
            'stem.sconv': tuple(int(v) for v in shallow_feature.shape),
            'stem.interFre': tuple(int(v) for v in middle_feature.shape),
            'deep_feature': tuple(int(v) for v in deep_feature.shape),
        }
        return [z_shallow, z_middle, deep_logits]


def optimizer_from_warmup(
    bank: IFNetHeadBank,
    warmup: Mapping[str, Any],
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    """Restore base IFNet AdamW/scheduler state and append new heads to its group."""
    config = warmup['student_config']
    defaults = warmup['optimizer_defaults']['student']
    optimizer = torch.optim.AdamW(
        bank.backbone.parameters(), lr=float(config['lr']),
        weight_decay=float(config['weight_decay']),
        betas=tuple(defaults['betas']), eps=float(defaults['eps']),
        amsgrad=bool(defaults['amsgrad']), foreach=bool(defaults['foreach']),
        fused=bool(defaults['fused']))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=int(config['epochs']))
    optimizer.load_state_dict(warmup['optimizer'])
    scheduler.load_state_dict(warmup['scheduler'])
    existing = {id(parameter) for parameter in optimizer.param_groups[0]['params']}
    optimizer.param_groups[0]['params'].extend(
        parameter for parameter in bank.parameters() if id(parameter) not in existing)
    # The optimizer continues one shared cosine schedule across all parameter
    # tensors; newly added parameters start with empty Adam moments.
    return optimizer, scheduler


def corrected_kl_loss(
    student_logits: torch.Tensor,
    target_probabilities: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """Teacher-to-Student KL, summed over classes then averaged over the batch."""
    log_p_student = F.log_softmax(student_logits / float(temperature), dim=1)
    return F.kl_div(log_p_student, target_probabilities,
                    reduction='none').sum(dim=1).mean()


def tscscd_loss(
    raw_logits: list[torch.Tensor],
    labels: torch.Tensor,
    teacher_logits: torch.Tensor,
    c_scores: torch.Tensor | None,
    *,
    ssc: bool,
    temperature: float = 2.0,
    lambda_kd: float = 0.5,
    sigma1: float = 0.1,
    weights: torch.Tensor | None = None,
    use_regularizer: bool = False,
    sigma2: float = 0.6,
    sigma3: float = 0.3,
    eps: float = EPS_SSC,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute EEG_v1 CE+KD and optional bounded-W SSL objective."""
    if not raw_logits:
        raise ValueError('at least one classifier head is required')
    q = F.softmax(teacher_logits / float(temperature), dim=1).detach()
    ssc_stats = None
    if ssc:
        if c_scores is None:
            raise ValueError('SSC requires one fixed CSH score per batch row')
        q_target, ssc_stats = ssc_correct_probabilities(q, c_scores, labels, eps=eps)
    else:
        q_target = q
    if weights is None:
        weights = torch.ones(len(raw_logits), raw_logits[0].shape[1],
                             dtype=raw_logits[0].dtype,
                             device=raw_logits[0].device)
    if tuple(weights.shape) != (len(raw_logits), raw_logits[0].shape[1]):
        raise ValueError('W must have shape [n_heads, n_classes]')
    ces, kls, weighted_kls, effective_logits = [], [], [], []
    for head_index, raw in enumerate(raw_logits):
        effective = raw * weights[head_index].unsqueeze(0)
        ce = F.cross_entropy(effective, labels)
        kl = corrected_kl_loss(effective, q_target, temperature)
        weighted = float(lambda_kd) * float(temperature) ** 2 * kl
        ces.append(ce)
        kls.append(kl)
        weighted_kls.append(weighted)
        effective_logits.append(effective)
    cls = torch.stack([ce + kd for ce, kd in zip(ces, weighted_kls)]).mean()
    regularizer_shallow = raw_logits[0].new_zeros(())
    regularizer_deep = raw_logits[0].new_zeros(())
    if use_regularizer:
        if len(raw_logits) != 3:
            raise ValueError('the EEG_v1 SSL regularizer requires exactly three heads')
        regularizer_shallow = weights[:-1].abs().sum(dim=1).mean() / weights.shape[1]
        regularizer_deep = weights[-1].abs().sum() / weights.shape[1]
    total = (float(sigma1) * cls - float(sigma2) * regularizer_shallow
             + float(sigma3) * regularizer_deep)
    parts: dict[str, Any] = {
        'loss': total,
        'classification': cls,
        'ce': torch.stack(ces).mean(),
        'kl_unweighted': torch.stack(kls).mean(),
        'kl_weighted': torch.stack(weighted_kls).mean(),
        'regularizer_shallow': regularizer_shallow,
        'regularizer_deep': regularizer_deep,
        'ssc': ssc_stats,
        'weights': weights,
        'raw_logits': raw_logits,
        'effective_logits': effective_logits,
        'target_probabilities': q_target,
    }
    return total, parts


def probability_metrics(y: Any, probabilities: Any, bins: int = 15) -> dict[str, float]:
    """Small evaluation/calibration summary for one subject and one head."""
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score

    labels = np.asarray(y, dtype=np.int64)
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 2 or len(probs) != len(labels) or not len(labels):
        raise ValueError('probability and label rows differ or are empty')
    if not np.isfinite(probs).all() or (probs < 0).any():
        raise ValueError('predictions must be finite and nonnegative')
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-6, rtol=1e-5):
        raise ValueError('prediction rows must sum to one')
    prediction = probs.argmax(axis=1)
    clipped = np.clip(probs, 1e-12, 1.0)
    confidence = probs.max(axis=1)
    correct = (prediction == labels).astype(np.float64)
    ece = 0.0
    edges = np.linspace(0.0, 1.0, int(bins) + 1)
    for idx in range(int(bins)):
        mask = ((confidence >= edges[idx]) &
                (confidence <= edges[idx + 1] if idx == bins - 1
                 else confidence < edges[idx + 1]))
        if mask.any():
            ece += float(mask.mean()) * abs(float(correct[mask].mean())
                                            - float(confidence[mask].mean()))
    onehot = np.eye(probs.shape[1], dtype=np.float64)[labels]
    return {
        'accuracy': float(accuracy_score(labels, prediction)),
        'balanced_accuracy': float(balanced_accuracy_score(labels, prediction)),
        'kappa': float(cohen_kappa_score(labels, prediction)),
        'nll': float(-np.log(clipped[np.arange(len(labels)), labels]).mean()),
        'brier': float(np.square(probs - onehot).sum(axis=1).mean()),
        'ece': float(ece),
        'mean_confidence': float(confidence.mean()),
        'mean_entropy': float(-(clipped * np.log(clipped)).sum(axis=1).mean()),
    }


def probability_ece(y: Any, probabilities: Any, bins: int = 15) -> float:
    return probability_metrics(y, probabilities, bins=bins)['ece']


def validate_training_partition(train_uids: Any, feedback_uids: Any,
                               target_uids: Any, used_uids: Any) -> None:
    """Require every optimization epoch to use exactly the source train UID set."""
    train = set(_uid_rows(train_uids))
    feedback = set(_uid_rows(feedback_uids))
    target = set(_uid_rows(target_uids))
    used = _uid_rows(used_uids)
    if len(used) != len(set(used)):
        raise ValueError('one optimization epoch must visit each training UID once')
    if train & feedback or train & target or feedback & target:
        raise ValueError('train, feedback, and target UIDs must be disjoint')
    if set(used) != train:
        raise ValueError('optimization UIDs must exactly equal the source train UIDs')
    if set(used) & (feedback | target):
        raise ValueError('feedback or target UID entered the optimization schedule')


def frozen_teacher_forward(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Run one Teacher inference in eval/no-grad mode and verify state immutability."""
    model.eval()
    model.requires_grad_(False)
    before = copy.deepcopy(model.state_dict())
    with torch.no_grad():
        output = model(x)
    after = model.state_dict()
    if before.keys() != after.keys() or any(
            not torch.equal(before[key].cpu(), after[key].detach().cpu())
            for key in before):
        raise RuntimeError('Teacher parameters or BatchNorm buffers changed during inference')
    if any(parameter.grad is not None for parameter in model.parameters()):
        raise RuntimeError('frozen Teacher accumulated gradients')
    return output


def ensemble_probabilities(head_probabilities: Any) -> torch.Tensor:
    """Return the unweighted arithmetic mean of normalized head probabilities."""
    if torch.is_tensor(head_probabilities):
        values = head_probabilities
    else:
        values = torch.stack(list(head_probabilities), dim=0)
    if values.ndim != 3 or values.shape[0] < 1:
        raise ValueError('head probabilities must have shape [heads, batch, classes]')
    if not torch.isfinite(values).all() or (values < 0).any():
        raise ValueError('head probabilities must be finite and nonnegative')
    if not torch.allclose(values.sum(dim=2), torch.ones_like(values[:, :, 0]),
                          atol=1e-6, rtol=1e-5):
        raise ValueError('each head probability row must sum to one')
    result = values.mean(dim=0)
    if not torch.allclose(result.sum(dim=1), torch.ones_like(result[:, 0]),
                          atol=1e-6, rtol=1e-5):
        raise RuntimeError('equal-weight probability ensemble is not normalized')
    return result

