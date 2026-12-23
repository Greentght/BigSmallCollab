"""Multi-Block Temporal Attention Transfer (MBTA) for EEG teacher-student models.

Aggregates temporal self-attention (off-diagonal row-wise affinity distributions)
across multiple Transformer blocks of a large EEG teacher (CBraMod, MIRepNet,
NeuroGPT) and transfers it to a lightweight CNN student (IFNet, EEGNet, ADFCNN).

Supported student learning modes:
- ``affinity_kl``: Parameter-free feature-affinity KL (zero inference overhead;
  inspired by Feature Affinity KD / SPKD / MiniLM value-relation / CWD).
- ``proj_qk_kl``: Training-only lightweight Q/K linear projections on student
  temporal tokens (zero inference overhead; MiniLM / cross-architecture KD).
- ``explicit_attn``: Zero-initialized residual temporal self-attention adapter
  applied inside the student forward pass (requires a matched no-teacher control).
"""
from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


TEACHER_BLOCKS: dict[str, tuple[str, ...]] = {
    'cbramod': (
        'backbone.encoder.layers.3',
        'backbone.encoder.layers.5',
        'backbone.encoder.layers.7',
        'backbone.encoder.layers.9',
        'backbone.encoder.layers.11',
    ),
    'mirepnet': ('transformer.1', 'transformer.3', 'transformer.5'),
    'neurogpt': ('encoder.transformer.1', 'encoder.transformer.3', 'encoder.transformer.5'),
}

STUDENT_LAYERS: dict[str, tuple[str, ...]] = {
    'ifnet': ('stem.power',),
    'eegnet': ('pooling3',),
    'adfcnn': ('backbone.spatial_1', 'backbone.spatial_2', 'backbone'),
}


def canonical_teacher_blocks(architecture: str, features: Sequence[Tensor], batch: int) -> list[Tensor]:
    """Convert raw teacher block outputs to canonical ``[B, S, T, D]`` tensors."""
    if not features:
        raise ValueError('Teacher multi-block attention requires at least one block output')
    maps: list[Tensor] = []
    if architecture == 'cbramod':
        for x in features:
            if x.ndim != 4 or x.shape[0] != batch:
                raise ValueError(f'Unexpected CBraMod block shape {tuple(x.shape)} for batch {batch}')
            maps.append(x)  # [B, C, P, D]
    elif architecture == 'mirepnet':
        for x in features:
            if x.ndim != 3 or x.shape[0] != batch:
                raise ValueError(f'Unexpected MIRepNet block shape {tuple(x.shape)} for batch {batch}')
            maps.append(x.unsqueeze(1))  # [B, 1, T, D]
    elif architecture == 'neurogpt':
        for x in features:
            if x.ndim != 3 or x.shape[0] != batch * 2:
                raise ValueError(
                    f'Unexpected NeuroGPT block shape {tuple(x.shape)} for batch {batch} (expected 2 chunks)'
                )
            full_trial = x.reshape(batch, 2, x.shape[1], x.shape[2]).flatten(1, 2)
            maps.append(full_trial.unsqueeze(1))  # [B, 1, 54, 40]
    else:
        raise ValueError(f'Unsupported teacher architecture for MBTA: {architecture}')
    return maps


def canonical_student_temporal(architecture: str, features: Sequence[Tensor], batch: int) -> Tensor:
    """Convert student temporal hook outputs to canonical ``[B, 1, T, D]`` tensor."""
    if architecture == 'ifnet':
        if len(features) != 1:
            raise ValueError('IFNet MBTA expects exactly one temporal feature tensor')
        x = features[0]
        if x.ndim != 3 or x.shape[0] != batch:
            raise ValueError(f'Unexpected IFNet temporal shape {tuple(x.shape)} for batch {batch}')
        return x.transpose(1, 2).unsqueeze(1)  # [B, 1, T, D]
    if architecture == 'eegnet':
        if len(features) != 1:
            raise ValueError('EEGNet MBTA expects exactly one temporal feature tensor')
        x = features[0]
        if x.ndim != 4 or x.shape[0] != batch or x.shape[2] != 1:
            raise ValueError(f'Unexpected EEGNet temporal shape {tuple(x.shape)} for batch {batch}')
        return x.squeeze(2).transpose(1, 2).unsqueeze(1)  # [B, 1, T, D]
    if architecture == 'adfcnn':
        if len(features) != 3:
            raise ValueError('ADFCNN MBTA requires (spatial_1, spatial_2, backbone) outputs')
        branch1, branch2, fused = features
        if fused.ndim != 4 or fused.shape[0] != batch or fused.shape[2] != 1:
            raise ValueError(f'Unexpected ADFCNN fused shape {tuple(fused.shape)} for batch {batch}')
        w1, w2 = branch1.shape[-1], branch2.shape[-1]
        if fused.shape[-1] != w1 + w2:
            raise ValueError(f'ADFCNN fused width {fused.shape[-1]} != {w1} + {w2}')
        target_t = min(w1, w2)
        part1 = F.adaptive_avg_pool2d(fused[..., :w1], (1, target_t))
        part2 = F.adaptive_avg_pool2d(fused[..., w1:], (1, target_t))
        merged = torch.cat((part1, part2), dim=1)  # [B, 2*F2, 1, target_t]
        return merged.squeeze(2).transpose(1, 2).unsqueeze(1)  # [B, 1, target_t, 2*F2]
    raise ValueError(f'Unsupported student architecture for MBTA: {architecture}')


def pool_temporal(x: Tensor, target_steps: int) -> Tensor:
    """Downsample ``[B, S, T, D]`` along the time axis without upsampling."""
    if x.ndim != 4:
        raise ValueError(f'Expected 4D [B, S, T, D] tensor, got {tuple(x.shape)}')
    b, s, t, d = x.shape
    if target_steps < 1 or target_steps > t:
        raise ValueError(f'target_steps={target_steps} must be in [1, {t}] (no upsampling)')
    if t == target_steps:
        return x
    flat = x.reshape(b * s, t, d).transpose(1, 2)  # [B*S, D, T]
    pooled = F.adaptive_avg_pool1d(flat, target_steps)
    return pooled.transpose(1, 2).reshape(b, s, target_steps, d)


def _prepare_tokens(x: Tensor, target_steps: int, center_time: bool) -> Tensor:
    z = pool_temporal(x, target_steps)
    if center_time:
        z = z - z.mean(dim=2, keepdim=True)
    return z


def temporal_affinity_matrix(
    x: Tensor,
    target_steps: int,
    center_time: bool = True,
    eps: float = 1e-8,
) -> Tensor:
    """Compute spatial-averaged temporal cosine affinity ``[B, M, M]``."""
    z = _prepare_tokens(x, target_steps, center_time=center_time)
    z_norm = F.normalize(z, p=2, dim=-1, eps=eps)
    # [B, S, M, D] @ [B, S, D, M] -> [B, S, M, M], then average over S.
    sim = torch.matmul(z_norm, z_norm.transpose(-2, -1))
    return sim.mean(dim=1)


def temporal_saliency_scores(
    x: Tensor,
    target_steps: int,
    center_time: bool = True,
    eps: float = 1e-8,
) -> Tensor:
    """Compute spatial-averaged 1D temporal energy/deviation saliency ``[B, M]``."""
    z = _prepare_tokens(x, target_steps, center_time=center_time)
    energy = z.square().mean(dim=-1).mean(dim=1)  # [B, M]
    return energy / energy.mean(dim=-1, keepdim=True).clamp_min(eps)


def off_diagonal_attention(
    affinity: Tensor,
    temperature: float = 0.5,
    log_prob: bool = False,
) -> Tensor:
    """Row-wise softmax/log_softmax over off-diagonal entries of ``[B, M, M]``."""
    if affinity.ndim != 3 or affinity.shape[-1] != affinity.shape[-2]:
        raise ValueError(f'Expected square [B, M, M] affinity, got {tuple(affinity.shape)}')
    m = affinity.shape[-1]
    if m < 3:
        raise ValueError(f'Off-diagonal temporal attention requires M >= 3, got {m}')
    if temperature <= 0:
        raise ValueError(f'temperature must be positive, got {temperature}')
    eye = torch.eye(m, dtype=torch.bool, device=affinity.device).unsqueeze(0)
    scaled = (affinity / temperature).masked_fill(eye, float('-inf'))
    if log_prob:
        # Replace diagonal -inf with 0 after log_softmax so 0 * log_p never produces NaN.
        return F.log_softmax(scaled, dim=-1).masked_fill(eye, 0.0)
    return F.softmax(scaled, dim=-1).masked_fill(eye, 0.0)


def block_weights(num_blocks: int, scheme: str, device: torch.device, dtype: torch.dtype) -> Tensor:
    if num_blocks < 1:
        raise ValueError('num_blocks must be >= 1')
    if scheme == 'uniform':
        w = torch.ones(num_blocks, device=device, dtype=dtype)
    elif scheme == 'linear_deep':
        w = torch.arange(1, num_blocks + 1, device=device, dtype=dtype)
    else:
        raise ValueError(f'Unknown block_weighting scheme: {scheme}')
    return w / w.sum()


def aggregate_teacher_attention(
    teacher_blocks: Sequence[Tensor],
    target_steps: int,
    temperature: float = 0.5,
    center_time: bool = True,
    block_weighting: str = 'uniform',
    attention_type: str = 'matrix_2d',
    eps: float = 1e-8,
) -> tuple[Tensor, Tensor]:
    """Aggregate multi-block teacher features into a temporal attention target."""
    if not teacher_blocks:
        raise ValueError('teacher_blocks cannot be empty')
    ref = teacher_blocks[0]
    weights = block_weights(len(teacher_blocks), block_weighting, ref.device, ref.dtype)
    if attention_type == 'matrix_2d':
        per_block = torch.stack(
            [temporal_affinity_matrix(blk, target_steps, center_time=center_time, eps=eps)
             for blk in teacher_blocks],
            dim=0,
        )  # [L, B, M, M]
        raw = torch.tensordot(weights, per_block, dims=([0], [0]))  # [B, M, M]
        attn = off_diagonal_attention(raw, temperature=temperature, log_prob=False)
        return attn, raw
    if attention_type == 'saliency_1d':
        per_block = torch.stack(
            [temporal_saliency_scores(blk, target_steps, center_time=center_time, eps=eps)
             for blk in teacher_blocks],
            dim=0,
        )  # [L, B, M]
        raw = torch.tensordot(weights, per_block, dims=([0], [0]))  # [B, M]
        attn = F.softmax(raw / temperature, dim=-1)
        return attn, raw
    raise ValueError(f'Unknown attention_type: {attention_type}')


class StudentTemporalAttentionAdapter(nn.Module):
    """Zero-initialized residual temporal self-attention block for explicit learning.

    At initialization ``gamma == 0`` so the student's initial forward pass matches
    the unmodified CE model bit-for-bit. When used in experiments, a matched
    no-teacher control (``loss_weight = 0``) is required to separate architectural
    gains from teacher transfer.
    """

    def __init__(self, feature_dim: int, proj_dim: int | None = None,
                 temperature: float = 0.5, center_time: bool = True, seed: int | None = None):
        super().__init__()
        d_k = int(proj_dim or feature_dim)
        self.temperature = float(temperature)
        self.center_time = bool(center_time)
        if seed is not None:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                self.q_proj = nn.Linear(feature_dim, d_k, bias=False)
                self.k_proj = nn.Linear(feature_dim, d_k, bias=False)
                self.v_proj = nn.Linear(feature_dim, feature_dim, bias=False)
        else:
            self.q_proj = nn.Linear(feature_dim, d_k, bias=False)
            self.k_proj = nn.Linear(feature_dim, d_k, bias=False)
            self.v_proj = nn.Linear(feature_dim, feature_dim, bias=False)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.last_affinity: Tensor | None = None

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Apply residual temporal self-attention to ``[B, T, D]`` tokens."""
        z = x - x.mean(dim=1, keepdim=True) if self.center_time else x
        q = F.normalize(self.q_proj(z), p=2, dim=-1, eps=1e-8)
        k = F.normalize(self.k_proj(z), p=2, dim=-1, eps=1e-8)
        affinity = torch.matmul(q, k.transpose(-2, -1))  # [B, T, T]
        attn = off_diagonal_attention(affinity, temperature=self.temperature, log_prob=False)
        context = torch.matmul(attn, self.v_proj(x))
        self.last_affinity = affinity
        return x + self.gamma * context, affinity


def _row_kl_off_diagonal(target_prob: Tensor, student_log_prob: Tensor, temperature: float) -> Tensor:
    """Mean row-wise KL(target || student) * tau^2 over off-diagonal entries."""
    # target_prob has exact zeros on the diagonal; student_log_prob has 0 on diagonal.
    target_log = torch.where(
        target_prob > 0,
        target_prob.clamp_min(1e-12).log(),
        torch.zeros_like(target_prob),
    )
    kl_per_row = (target_prob * (target_log - student_log_prob)).sum(dim=-1)  # [B, M]
    return kl_per_row.mean() * (temperature ** 2)


def _saliency_kl(target_prob: Tensor, student_log_prob: Tensor, temperature: float) -> Tensor:
    target_log = target_prob.clamp_min(1e-12).log()
    return (target_prob * (target_log - student_log_prob)).sum(dim=-1).mean() * (temperature ** 2)


def _off_diag_corr(a: Tensor, b: Tensor) -> float:
    m = a.shape[-1]
    mask = ~torch.eye(m, dtype=torch.bool, device=a.device)
    va = a[:, mask].reshape(a.shape[0], -1)
    vb = b[:, mask].reshape(b.shape[0], -1)
    va = va - va.mean(dim=-1, keepdim=True)
    vb = vb - vb.mean(dim=-1, keepdim=True)
    denom = (va.norm(dim=-1) * vb.norm(dim=-1)).clamp_min(1e-12)
    return float(((va * vb).sum(dim=-1) / denom).mean())


def _entropy(prob: Tensor) -> float:
    return float(-(prob * prob.clamp_min(1e-12).log()).sum(dim=-1).mean())


class MultiBlockTemporalAttentionLoss(nn.Module):
    """Multi-block teacher temporal attention transfer loss and diagnostics."""

    def __init__(
        self,
        student_dim: int | None = None,
        student_mode: str = 'affinity_kl',
        attention_type: str = 'matrix_2d',
        temperature: float = 0.5,
        center_time: bool = True,
        block_weighting: str = 'uniform',
        target_steps: int | None = None,
        proj_dim: int | None = None,
        seed: int | None = None,
    ):
        super().__init__()
        if student_mode not in {'affinity_kl', 'proj_qk_kl', 'explicit_attn'}:
            raise ValueError(f'Unknown student_mode: {student_mode}')
        if attention_type not in {'matrix_2d', 'saliency_1d'}:
            raise ValueError(f'Unknown attention_type: {attention_type}')
        if student_mode != 'affinity_kl' and attention_type != 'matrix_2d':
            raise ValueError('proj_qk_kl and explicit_attn require attention_type="matrix_2d"')
        self.student_mode = student_mode
        self.attention_type = attention_type
        self.temperature = float(temperature)
        self.center_time = bool(center_time)
        self.block_weighting = block_weighting
        self.target_steps = target_steps

        self.q_proj: nn.Linear | None = None
        self.k_proj: nn.Linear | None = None
        if student_mode == 'proj_qk_kl':
            if student_dim is None or student_dim < 1:
                raise ValueError('proj_qk_kl requires positive student_dim')
            d_k = int(proj_dim or student_dim)
            if seed is not None:
                with torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(seed)
                    self.q_proj = nn.Linear(student_dim, d_k, bias=False)
                    self.k_proj = nn.Linear(student_dim, d_k, bias=False)
            else:
                self.q_proj = nn.Linear(student_dim, d_k, bias=False)
                self.k_proj = nn.Linear(student_dim, d_k, bias=False)

    def _resolve_steps(self, teacher_blocks: Sequence[Tensor], student_temporal: Tensor) -> int:
        t_teacher = min(blk.shape[2] for blk in teacher_blocks)
        t_student = student_temporal.shape[2]
        max_common = min(t_teacher, t_student)
        steps = max_common if self.target_steps is None else min(int(self.target_steps), max_common)
        if self.attention_type == 'matrix_2d' and steps < 3:
            raise ValueError(f'matrix_2d temporal attention needs >= 3 time steps, got {steps}')
        if steps < 2:
            raise ValueError(f'Temporal attention needs >= 2 time steps, got {steps}')
        return steps

    def _student_distribution(
        self,
        student_temporal: Tensor,
        steps: int,
        explicit_affinity: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if self.attention_type == 'saliency_1d':
            raw = temporal_saliency_scores(student_temporal, steps, center_time=self.center_time)
            log_p = F.log_softmax(raw / self.temperature, dim=-1)
            prob = log_p.exp()
            return log_p, prob, raw

        if self.student_mode == 'affinity_kl':
            raw = temporal_affinity_matrix(student_temporal, steps, center_time=self.center_time)
        elif self.student_mode == 'proj_qk_kl':
            assert self.q_proj is not None and self.k_proj is not None
            z = _prepare_tokens(student_temporal, steps, center_time=self.center_time).squeeze(1)
            q = F.normalize(self.q_proj(z), p=2, dim=-1, eps=1e-8)
            k = F.normalize(self.k_proj(z), p=2, dim=-1, eps=1e-8)
            raw = torch.matmul(q, k.transpose(-2, -1))
        else:  # explicit_attn
            if explicit_affinity is None:
                raise ValueError('explicit_attn mode requires explicit_affinity tensor [B, T, T]')
            if explicit_affinity.shape[-1] == steps:
                raw = explicit_affinity
            else:
                raw = F.adaptive_avg_pool2d(explicit_affinity.unsqueeze(1), (steps, steps)).squeeze(1)
        log_p = off_diagonal_attention(raw, temperature=self.temperature, log_prob=True)
        prob = off_diagonal_attention(raw, temperature=self.temperature, log_prob=False)
        return log_p, prob, raw

    def forward(
        self,
        teacher_blocks: Sequence[Tensor],
        student_temporal: Tensor,
        explicit_affinity: Tensor | None = None,
        detach_teacher: bool = True,
        compute_diagnostics: bool = True,
    ) -> tuple[Tensor, dict]:
        steps = self._resolve_steps(teacher_blocks, student_temporal)
        teacher_inputs = [blk.detach() for blk in teacher_blocks] if detach_teacher else list(teacher_blocks)
        target_prob, teacher_raw = aggregate_teacher_attention(
            teacher_inputs,
            target_steps=steps,
            temperature=self.temperature,
            center_time=self.center_time,
            block_weighting=self.block_weighting,
            attention_type=self.attention_type,
        )
        student_log_p, student_prob, student_raw = self._student_distribution(
            student_temporal, steps, explicit_affinity=explicit_affinity
        )

        if self.attention_type == 'matrix_2d':
            loss = _row_kl_off_diagonal(target_prob, student_log_p, self.temperature)
        else:
            loss = _saliency_kl(target_prob, student_log_p, self.temperature)

        diag: dict = {
            'matched_time_steps': steps,
            'real_loss': float(loss.detach()),
            'teacher_entropy': _entropy(target_prob.detach()),
            'student_entropy': _entropy(student_prob.detach()),
        }
        if compute_diagnostics:
            with torch.no_grad():
                if target_prob.shape[0] > 1:
                    shuffled_target = target_prob.roll(1, dims=0)
                    if self.attention_type == 'matrix_2d':
                        diag['sample_shuffled_loss'] = float(
                            _row_kl_off_diagonal(shuffled_target, student_log_p, self.temperature)
                        )
                    else:
                        diag['sample_shuffled_loss'] = float(
                            _saliency_kl(shuffled_target, student_log_p, self.temperature)
                        )
                else:
                    diag['sample_shuffled_loss'] = None

                shift = max(1, steps // 2)
                if self.attention_type == 'matrix_2d':
                    shifted_target = target_prob.roll(shifts=(shift, shift), dims=(-2, -1))
                    diag['time_shifted_loss'] = float(
                        _row_kl_off_diagonal(shifted_target, student_log_p, self.temperature)
                    )
                    diag['off_diag_cosine_corr'] = _off_diag_corr(
                        teacher_raw.detach(), student_raw.detach()
                    )
                else:
                    shifted_target = target_prob.roll(shifts=shift, dims=-1)
                    diag['time_shifted_loss'] = float(
                        _saliency_kl(shifted_target, student_log_p, self.temperature)
                    )
                    va = teacher_raw.detach() - teacher_raw.detach().mean(dim=-1, keepdim=True)
                    vb = student_raw.detach() - student_raw.detach().mean(dim=-1, keepdim=True)
                    denom = (va.norm(dim=-1) * vb.norm(dim=-1)).clamp_min(1e-12)
                    diag['off_diag_cosine_corr'] = float(((va * vb).sum(dim=-1) / denom).mean())
        return loss, diag


class TeacherBlockCapture:
    """Forward hooks capturing multiple teacher Transformer block outputs."""

    def __init__(self, model: nn.Module, architecture: str,
                 blocks: Sequence[str] | None = None):
        if architecture not in TEACHER_BLOCKS:
            raise ValueError(f'Unsupported teacher architecture: {architecture}')
        self.architecture = architecture
        self.paths = tuple(blocks) if blocks is not None else TEACHER_BLOCKS[architecture]
        self.values: dict[int, Tensor] = {}
        self.handles = []
        modules = dict(model.named_modules())
        for idx, path in enumerate(self.paths):
            if path not in modules:
                raise KeyError(f'Teacher module path not found for {architecture}: {path}')
            self.handles.append(modules[path].register_forward_hook(self._make_hook(idx)))

    def _make_hook(self, idx: int):
        def hook(_module, _inputs, output):
            self.values[idx] = output
        return hook

    def clear(self) -> None:
        self.values.clear()

    def take(self, batch: int) -> list[Tensor]:
        if set(self.values) != set(range(len(self.paths))):
            raise RuntimeError(
                f'Missing teacher block features for {self.architecture}: '
                f'got {sorted(self.values)} expected {list(range(len(self.paths)))}'
            )
        ordered = [self.values[i] for i in range(len(self.paths))]
        self.clear()
        return canonical_teacher_blocks(self.architecture, ordered, batch)

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.clear()


class StudentTemporalCapture:
    """Forward hooks capturing student temporal feature maps."""

    def __init__(self, model: nn.Module, architecture: str,
                 layers: Sequence[str] | None = None):
        if architecture not in STUDENT_LAYERS:
            raise ValueError(f'Unsupported student architecture: {architecture}')
        self.architecture = architecture
        self.paths = tuple(layers) if layers is not None else STUDENT_LAYERS[architecture]
        self.values: dict[int, Tensor] = {}
        self.handles = []
        modules = dict(model.named_modules())
        for idx, path in enumerate(self.paths):
            if path not in modules:
                raise KeyError(f'Student module path not found for {architecture}: {path}')
            self.handles.append(modules[path].register_forward_hook(self._make_hook(idx)))

    def _make_hook(self, idx: int):
        def hook(_module, _inputs, output):
            self.values[idx] = output
        return hook

    def clear(self) -> None:
        self.values.clear()

    def take(self, batch: int) -> Tensor:
        if set(self.values) != set(range(len(self.paths))):
            raise RuntimeError(
                f'Missing student temporal features for {self.architecture}: '
                f'got {sorted(self.values)} expected {list(range(len(self.paths)))}'
            )
        ordered = [self.values[i] for i in range(len(self.paths))]
        self.clear()
        return canonical_student_temporal(self.architecture, ordered, batch)

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.clear()
