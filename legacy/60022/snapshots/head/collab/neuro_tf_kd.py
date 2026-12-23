"""Unified 100% architecture-agnostic Neurophysiological Time-Frequency KD (NeuroTF-KD).

First-principles EEG signal-space distillation with ZERO student hooks, ZERO
teacher hooks, ZERO model-specific branches, and ZERO extra inference parameters:

1. Prichard-Theiler Multivariate Phase-Randomized Surrogates (Parseval-exact):
   - Randomizing Fourier phases identically across channels preserves every
     channel's exact power spectral density (PSD), exact variance/RMS, AND the
     exact cross-channel spatial covariance matrix, while destroying phase-locked
     temporal structure outside the preserved physiological band/window.
   - Because all 4-second EEG tensors share frequency spacing df = 1 / 4.0 = 0.25 Hz
     regardless of sampling rate (200 Hz CBraMod vs 250 Hz students), a single
     shared random phase vector aligns Teacher and Student surrogates bin-for-bin.

2. Three Orthogonal Neurophysiological Views:
   - Broadband X: full native EEG trial.
   - Induced Sensorimotor Rhythm X_ind: preserves exact 8-30 Hz (mu/beta ERD/ERS)
     and multivariate-phase-randomizes out-of-band frequencies (<8 Hz, >30 Hz).
   - Evoked Slow Potential X_evk: preserves exact 0.5-8 Hz (MRCP/ERP) and
     multivariate-phase-randomizes >8 Hz.
   - 4 Chronological Windows X^(0..3): preserves 1-second window m with smooth
     20 ms Hann crossfade and replaces outside windows with stationary
     PSD/covariance-matched multivariate surrogate background.

3. Strict BatchNorm Running-Stat Protection:
   - Auxiliary view forwards run under preserve_bn_running_stats so test-time
     broadband BN statistics are never polluted and zero-KD CE parity is exact.
"""
from __future__ import annotations

from contextlib import contextmanager
import math
import torch
from torch import nn
from torch.nn import functional as F

from collab.window_class_cam_kd import WindowClassCAMKDLoss


def _flatten_eeg(x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
    """Convert [B, C, T] or [B, C, P, L] into [B, C, T_total] plus original shape."""
    orig_shape = tuple(x.shape)
    if x.ndim == 3:
        return x, orig_shape
    if x.ndim == 4:
        b, c, p, l = x.shape
        return x.reshape(b, c, p * l), orig_shape
    raise ValueError(f'Expected 3D [B,C,T] or 4D [B,C,P,L] EEG tensor, got {orig_shape}')


def _restore_eeg(x3d: torch.Tensor, orig_shape: tuple[int, ...]) -> torch.Tensor:
    return x3d if len(orig_shape) == 3 else x3d.reshape(orig_shape)


def sample_shared_phases(
    batch: int,
    max_freq_bins: int,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample multivariate phase shifts [B, max_freq_bins] in [0, 2*pi) with DC=0."""
    phi = torch.rand((batch, max_freq_bins), device=device, generator=generator, dtype=torch.float32)
    phi = phi * (2.0 * math.pi)
    phi[:, 0] = 0.0
    return phi


def apply_spectral_band_surrogate(
    x: torch.Tensor,
    *,
    duration_sec: float = 4.0,
    keep_band_hz: tuple[float, float] | None = None,
    shared_phases: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Apply Prichard-Theiler multivariate phase randomization outside keep_band_hz.

    If keep_band_hz is None, randomizes all non-DC/non-Nyquist frequencies
    (stationary full-band surrogate with identical per-channel PSD and spatial covariance).
    If keep_band_hz=(f_lo, f_hi), preserves exact complex FFT coefficients in
    [f_lo, f_hi] Hz and randomizes all other frequencies.
    """
    x3d, orig_shape = _flatten_eeg(x)
    b, _c, t = x3d.shape
    orig_dtype = x3d.dtype
    xf = torch.fft.rfft(x3d.float(), dim=-1)
    n_bins = xf.shape[-1]

    if shared_phases is not None:
        if shared_phases.shape[0] != b or shared_phases.shape[1] < n_bins:
            raise ValueError(
                f'shared_phases shape {tuple(shared_phases.shape)} incompatible with B={b}, n_bins={n_bins}'
            )
        phi = shared_phases[:, :n_bins].to(device=x3d.device, dtype=torch.float32).clone()
    else:
        phi = sample_shared_phases(b, n_bins, x3d.device, generator=generator)

    phi[:, 0] = 0.0
    if t % 2 == 0:
        phi[:, -1] = 0.0

    if keep_band_hz is not None:
        f_lo, f_hi = float(keep_band_hz[0]), float(keep_band_hz[1])
        freqs = torch.arange(n_bins, device=x3d.device, dtype=torch.float32) / float(duration_sec)
        keep_mask = (freqs >= f_lo) & (freqs <= f_hi)
        phi[:, keep_mask] = 0.0

    rot = torch.polar(torch.ones_like(phi), phi).unsqueeze(1)  # [B, 1, n_bins] shared across C
    out = torch.fft.irfft(xf * rot, n=t, dim=-1).to(dtype=orig_dtype)
    return _restore_eeg(out, orig_shape)


def build_smooth_window_masks(
    length: int,
    num_windows: int = 4,
    taper_fraction: float = 0.04,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build smooth partition-of-unity masks [num_windows, length] summing to 1.0."""
    if num_windows < 1 or length < num_windows:
        raise ValueError(f'Invalid length={length} for num_windows={num_windows}')
    win_len = length / float(num_windows)
    half_taper = max(1, int(round(0.5 * taper_fraction * win_len)))
    edges = [int(round(i * win_len)) for i in range(num_windows + 1)]
    masks = torch.zeros((num_windows, length), device=device, dtype=torch.float32)

    for m in range(num_windows):
        masks[m, edges[m]:edges[m + 1]] = 1.0

    # Replace every interior boundary with a smooth raised-cosine crossfade preserving sum == 1.
    for m in range(1, num_windows):
        c = edges[m]
        lo = max(0, c - half_taper)
        hi = min(length, c + half_taper)
        span = hi - lo
        if span > 1:
            u = torch.linspace(0.0, 1.0, steps=span, device=device, dtype=torch.float32)
            fade_in = 0.5 * (1.0 - torch.cos(math.pi * u))
            masks[m - 1, lo:hi] = 1.0 - fade_in
            masks[m, lo:hi] = fade_in

    return masks


def make_temporal_window_surrogates(
    x: torch.Tensor,
    *,
    num_windows: int = 4,
    duration_sec: float = 4.0,
    shared_phases: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> list[torch.Tensor]:
    """Create num_windows chronological views preserving window m and surrogating outside."""
    x3d, orig_shape = _flatten_eeg(x)
    t = x3d.shape[-1]
    surr = _flatten_eeg(
        apply_spectral_band_surrogate(
            x,
            duration_sec=duration_sec,
            keep_band_hz=None,
            shared_phases=shared_phases,
            generator=generator,
        )
    )[0]
    masks = build_smooth_window_masks(t, num_windows=num_windows, device=x3d.device)
    views = []
    for m in range(num_windows):
        w = masks[m].view(1, 1, t).to(dtype=x3d.dtype)
        views.append(_restore_eeg(w * x3d + (1.0 - w) * surr, orig_shape))
    return views


def make_neuro_views(
    x_teacher: torch.Tensor,
    x_student: torch.Tensor,
    *,
    duration_sec: float = 4.0,
    num_windows: int = 4,
    evoked_band_hz: tuple[float, float] = (0.5, 8.0),
    induced_band_hz: tuple[float, float] = (8.0, 30.0),
    generator: torch.Generator | None = None,
) -> tuple[dict[str, torch.Tensor | list[torch.Tensor]], dict[str, torch.Tensor | list[torch.Tensor]]]:
    """Generate bin-aligned neurophysiological views for BOTH Teacher and Student."""
    xt3d, _ = _flatten_eeg(x_teacher)
    xs3d, _ = _flatten_eeg(x_student)
    if xt3d.shape[0] != xs3d.shape[0]:
        raise ValueError('Teacher and student batch sizes must match')
    b = xt3d.shape[0]
    max_bins = max(xt3d.shape[-1], xs3d.shape[-1]) // 2 + 1

    # Three independent shared phase vectors (induced, evoked, temporal background)
    # applied identically in physical frequency Hz to both Teacher and Student.
    phi_ind = sample_shared_phases(b, max_bins, xs3d.device, generator=generator)
    phi_evk = sample_shared_phases(b, max_bins, xs3d.device, generator=generator)
    phi_win = sample_shared_phases(b, max_bins, xs3d.device, generator=generator)

    t_views = dict(
        induced=apply_spectral_band_surrogate(
            x_teacher, duration_sec=duration_sec, keep_band_hz=induced_band_hz, shared_phases=phi_ind
        ),
        evoked=apply_spectral_band_surrogate(
            x_teacher, duration_sec=duration_sec, keep_band_hz=evoked_band_hz, shared_phases=phi_evk
        ),
        windows=make_temporal_window_surrogates(
            x_teacher, num_windows=num_windows, duration_sec=duration_sec, shared_phases=phi_win
        ),
    )
    s_views = dict(
        induced=apply_spectral_band_surrogate(
            x_student, duration_sec=duration_sec, keep_band_hz=induced_band_hz, shared_phases=phi_ind
        ),
        evoked=apply_spectral_band_surrogate(
            x_student, duration_sec=duration_sec, keep_band_hz=evoked_band_hz, shared_phases=phi_evk
        ),
        windows=make_temporal_window_surrogates(
            x_student, num_windows=num_windows, duration_sec=duration_sec, shared_phases=phi_win
        ),
    )
    return t_views, s_views


def apply_zero_phase_bandpass_rms_matched(
    x: torch.Tensor,
    band_hz: tuple[float, float],
    *,
    duration_sec: float = 4.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Deterministic zero-phase FFT bandpass rescaled to match original per-channel RMS."""
    x3d, orig_shape = _flatten_eeg(x)
    t = x3d.shape[-1]
    orig_dtype = x3d.dtype
    xf = torch.fft.rfft(x3d.float(), dim=-1)
    freqs = torch.arange(xf.shape[-1], device=x3d.device, dtype=torch.float32) / float(duration_sec)
    mask = ((freqs >= float(band_hz[0])) & (freqs <= float(band_hz[1]))).view(1, 1, -1)
    filt = torch.fft.irfft(xf * mask, n=t, dim=-1)
    rms_orig = x3d.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=eps)
    rms_filt = filt.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=eps)
    out = (filt * (rms_orig / rms_filt)).to(dtype=orig_dtype)
    return _restore_eeg(out, orig_shape)


@contextmanager
def preserve_bn_running_stats(model: nn.Module):
    """Disable BatchNorm running-buffer updates during auxiliary views without in-place copy."""
    saved = []
    for mod in model.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm) and mod.training and mod.track_running_stats:
            saved.append((mod, mod.track_running_stats))
            mod.track_running_stats = False
    try:
        yield
    finally:
        for mod, was_tracking in saved:
            mod.track_running_stats = was_tracking


@contextmanager
def temporary_eval(model: nn.Module):
    """Temporarily switch model to eval mode and restore exact per-module training flags."""
    flags = [(m, m.training) for m in model.modules()]
    model.eval()
    try:
        yield
    finally:
        for m, was_training in flags:
            m.train(was_training)


def entropy_gated_kl(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    temperature: float = 4.0,
    use_entropy_gate: bool = True,
) -> tuple[torch.Tensor, float]:
    """Sample-wise entropy-gated KL divergence at temperature T; returns (loss, mean_gate)."""
    t_logits = teacher_logits.detach().float()
    s_logits = student_logits.float()
    t = float(temperature)
    p_t = F.softmax(t_logits / t, dim=-1)
    log_p_s = F.log_softmax(s_logits / t, dim=-1)
    kl = F.kl_div(log_p_s, p_t, reduction='none').sum(dim=-1) * (t * t)
    if use_entropy_gate:
        k_cls = t_logits.shape[-1]
        p_raw = F.softmax(t_logits, dim=-1).clamp(min=1e-8)
        ent = -(p_raw * p_raw.log()).sum(dim=-1) / math.log(max(2, k_cls))
        gate = (1.0 - ent).clamp(min=0.0, max=1.0)
    else:
        gate = torch.ones_like(kl)
    return (kl * gate).mean(), float(gate.mean().item())


def compute_neuro_tf_kd_loss(
    *,
    t_broad: torch.Tensor,
    s_broad: torch.Tensor,
    t_ind: torch.Tensor,
    s_ind: torch.Tensor,
    t_evk: torch.Tensor,
    s_evk: torch.Tensor,
    t_wins: list[torch.Tensor],
    s_wins: list[torch.Tensor],
    temperature: float = 4.0,
    use_entropy_gate: bool = True,
    w_broad: float = 1.0 / 3.0,
    w_spec: float = 1.0 / 3.0,
    w_temp: float = 1.0 / 3.0,
) -> tuple[torch.Tensor, dict]:
    """Combine Broadband + Spectral (Induced/Evoked) + 4-Window Temporal black-box KL."""
    l_broad, g_broad = entropy_gated_kl(t_broad, s_broad, temperature, use_entropy_gate)
    l_ind, g_ind = entropy_gated_kl(t_ind, s_ind, temperature, use_entropy_gate)
    l_evk, g_evk = entropy_gated_kl(t_evk, s_evk, temperature, use_entropy_gate)
    l_spec = 0.5 * (l_ind + l_evk)

    # Stack [B, K, M] and reuse exact WindowClassCAMKDLoss temporal entropy-gated KL!
    t_maps = torch.stack([z.detach() for z in t_wins], dim=-1)
    s_maps = torch.stack(s_wins, dim=-1)
    win_crit = WindowClassCAMKDLoss(
        temperature=temperature,
        target_steps=len(t_wins),
        use_entropy_gate=use_entropy_gate,
    )
    l_temp, win_diag = win_crit(t_maps, s_maps, compute_diagnostics=True)

    total = float(w_broad) * l_broad + float(w_spec) * l_spec + float(w_temp) * l_temp
    diag = dict(
        loss_broad=float(l_broad.detach().item()),
        loss_ind=float(l_ind.detach().item()),
        loss_evk=float(l_evk.detach().item()),
        loss_spec=float(l_spec.detach().item()),
        loss_temp=float(l_temp.detach().item()),
        gate_broad=g_broad,
        gate_ind=g_ind,
        gate_evk=g_evk,
        real_loss=win_diag.get('real_loss'),
        shuffled_loss=win_diag.get('shuffled_loss'),
    )
    return total, diag


def ece_from_logits(logits: torch.Tensor, labels: torch.Tensor, n_bins: int = 10) -> float:
    probs = F.softmax(logits.float(), dim=1)
    conf, pred = probs.max(dim=1)
    correct = (pred == labels).float()
    ece = 0.0
    n = max(1, int(labels.numel()))
    edges = torch.linspace(0.0, 1.0, n_bins + 1, device=logits.device)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf >= lo) & (conf <= hi) if lo == 0.0 else (conf > lo) & (conf <= hi)
        count = int(mask.sum())
        if count > 0:
            ece += (count / n) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


__all__ = [
    'apply_spectral_band_surrogate',
    'apply_zero_phase_bandpass_rms_matched',
    'build_smooth_window_masks',
    'compute_neuro_tf_kd_loss',
    'ece_from_logits',
    'entropy_gated_kl',
    'make_neuro_views',
    'make_temporal_window_surrogates',
    'preserve_bn_running_stats',
    'sample_shared_phases',
    'temporary_eval',
]
