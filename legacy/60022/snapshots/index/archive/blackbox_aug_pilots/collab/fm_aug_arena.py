"""Three-route Large-Model-Driven EEG Data Augmentation Arena (fm_aug_arena_v1).

All 3 routes are 100% student-architecture-agnostic (zero student hooks, zero
if-arch branches, zero extra inference parameters/FLOPs), and every route is
paired with an exact matched no-teacher control:

- Route 1 (`r1_fm_hard_aug`): Teacher-safe, Student-hard phase-surrogate mining
  (keep top M/2 most Teacher-invariant candidates, pick hardest for Student;
  train with ground-truth hard label y).
  Controls: `c1_rand_aug` (random candidate from same M pool) and
  `c1_blind_hard_aug` (hardest for Student without Teacher safety filter).

- Route 2 (`r2_mae_recon`): Pretrained CBraMod 27k-hour masked EEG patch
  reconstruction (25% random channel-patch mask at pretrained operating RMS
  std=0.1; replace ONLY masked patches, smooth Hann blend, FFT resample to 250Hz).
  Control: `c2_mask_zero` (exact same 25% masks replaced by zeros).

- Route 3 (`r3_fm_mixup`): Fine-tuned Teacher soft-relabeled cross-trial Mixup
  (Beta(0.4, 0.4), entropy-gated KL at T=4.0 on mixed trials).
  Control: `c3_lin_mixup` (exact same mixed trials with standard linear labels).
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

from collab.neuro_tf_kd import (
    _flatten_eeg,
    _restore_eeg,
    apply_spectral_band_surrogate,
    ece_from_logits,
    entropy_gated_kl,
    preserve_bn_running_stats,
    sample_shared_phases,
    temporary_eval,
)
from models.cbramod.cbramod import CBraMod


def fft_resample_1d(x: torch.Tensor, target_len: int) -> torch.Tensor:
    """Exact band-limited real FFT resampling along the last dimension [B, C, T_in] -> [B, C, target_len]."""
    orig_dtype = x.dtype
    t_in = x.shape[-1]
    if t_in == target_len:
        return x.clone()
    xf = torch.fft.rfft(x.float(), dim=-1)
    n_in = xf.shape[-1]
    n_out = target_len // 2 + 1
    if n_out >= n_in:
        pad = torch.zeros(xf.shape[:-1] + (n_out - n_in,), dtype=xf.dtype, device=xf.device)
        yf = torch.cat([xf, pad], dim=-1)
    else:
        yf = xf[..., :n_out].clone()
        if target_len % 2 == 0:
            yf[..., -1] = yf[..., -1].real.clone()
    out = torch.fft.irfft(yf, n=target_len, dim=-1) * (float(target_len) / float(t_in))
    return out.to(dtype=orig_dtype)


def apply_scaled_phase_surrogate(
    x: torch.Tensor,
    *,
    shared_phases: torch.Tensor,
    magnitude: float = 1.0,
    duration_sec: float = 4.0,
    keep_band_hz: tuple[float, float] | None = None,
) -> torch.Tensor:
    """Multivariate phase perturbation with controllable magnitude in (0, 1] (centered in [-pi*mag, pi*mag])."""
    # Map uniform [0, 2*pi) phases to symmetric [-pi*mag, +pi*mag] around 0 so mag<1 is gentle jitter.
    centered = (shared_phases - math.pi) * float(magnitude)
    return apply_spectral_band_surrogate(
        x,
        duration_sec=duration_sec,
        keep_band_hz=keep_band_hz,
        shared_phases=centered,
    )


def sample_route1_pool(
    x_teacher: torch.Tensor | None,
    x_student: torch.Tensor,
    *,
    num_candidates: int = 8,
    duration_sec: float = 4.0,
    generator: torch.Generator | None = None,
) -> tuple[list[torch.Tensor] | None, list[torch.Tensor]]:
    """Build M bin-aligned multivariate FTSurrogate candidates spanning diverse magnitudes/bands."""
    xs3d, _ = _flatten_eeg(x_student)
    b = xs3d.shape[0]
    t_len = _flatten_eeg(x_teacher)[0].shape[-1] if x_teacher is not None else xs3d.shape[-1]
    max_bins = max(t_len, xs3d.shape[-1]) // 2 + 1

    # Diverse perturbation specs covering gentle-to-full phase randomization & band preservation.
    # For M=8: 4 full-band magnitudes (0.25, 0.5, 0.75, 1.0) + 2 keep-(8,30) + 2 keep-(0.5,8).
    specs = [
        (0.25, None),
        (0.50, None),
        (0.75, None),
        (1.00, None),
        (0.50, (8.0, 30.0)),
        (1.00, (8.0, 30.0)),
        (0.50, (0.5, 8.0)),
        (1.00, (0.5, 8.0)),
    ]
    if num_candidates != len(specs):
        specs = [(float(i + 1) / float(num_candidates), None) for i in range(num_candidates)]

    t_pool = [] if x_teacher is not None else None
    s_pool = []
    for mag, keep_band in specs:
        phi = sample_shared_phases(b, max_bins, xs3d.device, generator=generator)
        s_pool.append(
            apply_scaled_phase_surrogate(
                x_student, shared_phases=phi, magnitude=mag,
                duration_sec=duration_sec, keep_band_hz=keep_band,
            )
        )
        if x_teacher is not None:
            t_pool.append(
                apply_scaled_phase_surrogate(
                    x_teacher, shared_phases=phi, magnitude=mag,
                    duration_sec=duration_sec, keep_band_hz=keep_band,
                )
            )
    return t_pool, s_pool


@torch.no_grad()
def select_route1_indices(
    student_ce_matrix: torch.Tensor,
    teacher_kl_matrix: torch.Tensor | None = None,
    *,
    mode: str = 'fm_hard',
    safe_fraction: float = 0.5,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict]:
    """Select 1 candidate index [B] from [B, M] score matrices.

    - mode='rand': uniform random candidate index in [0, M).
    - mode='blind_hard': argmax_m student_ce[b, m] (no teacher safety constraint).
    - mode='fm_hard': restrict to top safe_fraction candidates with lowest
      teacher_kl[b, m], then pick argmax student_ce[b, m] within that safe set.
    """
    if student_ce_matrix.ndim != 2:
        raise ValueError(f'Expected [B, M] student_ce_matrix, got {tuple(student_ce_matrix.shape)}')
    b, m = student_ce_matrix.shape
    device = student_ce_matrix.device

    if mode == 'rand':
        idx = torch.randint(0, m, (b,), device=device, generator=generator)
        stats = dict(
            mean_selected_ce=float(student_ce_matrix[torch.arange(b, device=device), idx].mean()),
            mean_selected_kl=None if teacher_kl_matrix is None else float(
                teacher_kl_matrix[torch.arange(b, device=device), idx].mean()
            ),
        )
        return idx, stats

    if mode == 'blind_hard':
        idx = student_ce_matrix.argmax(dim=1)
        stats = dict(
            mean_selected_ce=float(student_ce_matrix[torch.arange(b, device=device), idx].mean()),
            mean_selected_kl=None if teacher_kl_matrix is None else float(
                teacher_kl_matrix[torch.arange(b, device=device), idx].mean()
            ),
        )
        return idx, stats

    if mode == 'fm_hard':
        if teacher_kl_matrix is None or teacher_kl_matrix.shape != (b, m):
            raise ValueError('fm_hard mode requires teacher_kl_matrix of shape [B, M]')
        k_safe = max(1, min(m, int(round(m * float(safe_fraction)))))
        safe_idx = torch.topk(teacher_kl_matrix, k=k_safe, dim=1, largest=False).indices  # [B, k_safe]
        safe_ce = torch.gather(student_ce_matrix, dim=1, index=safe_idx)  # [B, k_safe]
        best_in_safe = safe_ce.argmax(dim=1, keepdim=True)  # [B, 1]
        idx = torch.gather(safe_idx, dim=1, index=best_in_safe).squeeze(1)
        ar = torch.arange(b, device=device)
        stats = dict(
            mean_selected_ce=float(student_ce_matrix[ar, idx].mean()),
            mean_selected_kl=float(teacher_kl_matrix[ar, idx].mean()),
            mean_pool_kl=float(teacher_kl_matrix.mean()),
            mean_pool_ce=float(student_ce_matrix.mean()),
        )
        return idx, stats

    raise ValueError(f'Unknown Route 1 selection mode: {mode}')


def gather_selected_view(pool: list[torch.Tensor], indices: torch.Tensor) -> torch.Tensor:
    """Gather selected candidate [B, ...] from list of M tensors [B, ...] using indices [B]."""
    stacked = torch.stack(pool, dim=1)  # [B, M, ...]
    b = stacked.shape[0]
    ar = torch.arange(b, device=stacked.device)
    return stacked[ar, indices]


def _smooth_patch_blend_mask(mask_cp: torch.Tensor, patch_len: int, taper_samples: int = 10) -> torch.Tensor:
    """Expand binary patch mask [B, C, P] to smooth temporal mask [B, C, P*patch_len] in [0, 1]."""
    b, c, p = mask_cp.shape
    t = p * patch_len
    hard = mask_cp.float().unsqueeze(-1).expand(b, c, p, patch_len).reshape(b, c, t)
    if taper_samples <= 1:
        return hard
    # 1D boxcar smoothing of width taper_samples yields clean linear crossfade at patch boundaries.
    kernel = torch.ones((1, 1, taper_samples), device=mask_cp.device, dtype=torch.float32) / float(taper_samples)
    pad_l = taper_samples // 2
    pad_r = taper_samples - 1 - pad_l
    flat = hard.reshape(b * c, 1, t)
    smooth = F.conv1d(F.pad(flat, (pad_l, pad_r), mode='replicate'), kernel)
    return smooth.reshape(b, c, t).clamp(0.0, 1.0)


@torch.no_grad()
def generate_cbramod_mae_bank(
    x_student_cal: torch.Tensor,
    cbramod_weight_path: str,
    device: torch.device,
    *,
    num_copies: int = 16,
    mask_ratio: float = 0.25,
    operating_std: float = 0.1,
    batch_size: int = 32,
    seed: int = 666,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Generate K pretrained-CBraMod masked-reconstructed copies + exact matched zero-masked copies.

    Returns:
      recon_bank: [K, N, C, T_student] (CPU float32) — masked patches filled by pretrained CBraMod.
      zero_bank:  [K, N, C, T_student] (CPU float32) — exact same masks filled with 0.0 (control).
      diagnostics: dict with masked patch Pearson correlation and RMS match diagnostics.
    """
    n, c, t_student = x_student_cal.shape
    if t_student % 4 != 0:
        raise ValueError(f'Expected student length divisible by 4, got {t_student}')

    rec_model = CBraMod(
        in_dim=200, out_dim=200, d_model=200, dim_feedforward=800, seq_len=30, n_layer=12, nhead=8
    ).to(device)
    sd = torch.load(cbramod_weight_path, map_location=device, weights_only=False)
    rec_model.load_state_dict(sd, strict=True)
    rec_model.eval()

    # Band-limited FFT downsample student calibration data [N, C, 1000]@250Hz -> [N, C, 800]@200Hz
    x_200 = fft_resample_1d(x_student_cal.float(), 800).reshape(n, c, 4, 200)
    # Trial-wise scale to CBraMod's pretrained operating std (~0.1), strictly calibration-internal.
    trial_std = x_200.std(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
    scale = trial_std / float(operating_std)
    x_scaled = x_200 / scale  # [N, C, 4, 200] with std == 0.1

    gen = torch.Generator(device=device).manual_seed(int(seed) + 940007)
    recon_bank = torch.empty((num_copies, n, c, t_student), dtype=torch.float32)
    zero_bank = torch.empty((num_copies, n, c, t_student), dtype=torch.float32)

    corrs = []
    for k in range(num_copies):
        rec_chunks, zero_chunks = [], []
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            xb_s = x_student_cal[start:end].to(device=device, dtype=torch.float32)
            xb_200_scaled = x_scaled[start:end].to(device)
            sc = scale[start:end].to(device)

            # Random binary mask over (channel, 1-sec patch); ensure at least 1 masked patch per trial.
            mask = (torch.rand((end - start, c, 4), device=device, generator=gen) < float(mask_ratio)).long()
            empty_trials = mask.sum(dim=(1, 2)) == 0
            if empty_trials.any():
                mask[empty_trials, 0, 0] = 1

            ym_scaled = rec_model(xb_200_scaled, mask=mask)
            if k == 0:
                mb = mask.bool()
                a = xb_200_scaled[mb].flatten()
                b_v = ym_scaled[mb].flatten()
                if a.numel() > 2:
                    corrs.append(float(torch.corrcoef(torch.stack([a, b_v]))[0, 1].item()))

            # Rescale reconstructed patches back to original voltage amplitude and match masked-patch RMS
            # softly (prevents attenuation bias from MSE regression toward mean).
            ym_200 = (ym_scaled * sc).reshape(end - start, c, 800)
            ym_250 = fft_resample_1d(ym_200, t_student)

            # Match per-(trial, channel) RMS of reconstructed signal to original channel RMS
            rms_orig = xb_s.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
            rms_rec = ym_250.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
            ym_250_matched = ym_250 * (rms_orig / rms_rec).clamp(min=0.25, max=4.0)

            blend = _smooth_patch_blend_mask(mask, t_student // 4, taper_samples=12)
            x_recon = (1.0 - blend) * xb_s + blend * ym_250_matched
            x_zero = (1.0 - blend) * xb_s

            rec_chunks.append(x_recon.cpu())
            zero_chunks.append(x_zero.cpu())

        recon_bank[k] = torch.cat(rec_chunks, dim=0)
        zero_bank[k] = torch.cat(zero_chunks, dim=0)

    del rec_model
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    diag = dict(
        num_copies=int(num_copies),
        mask_ratio=float(mask_ratio),
        operating_std=float(operating_std),
        masked_patch_pearson_r=float(sum(corrs) / max(1, len(corrs))),
    )
    return recon_bank, zero_bank, diag


def make_paired_mixup(
    x_student: torch.Tensor,
    y: torch.Tensor,
    x_teacher: torch.Tensor | None = None,
    *,
    alpha: float = 0.4,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Paired Beta(alpha, alpha) Mixup across Teacher and Student using identical (perm, lam)."""
    b = x_student.shape[0]
    device = x_student.device
    perm = torch.randperm(b, device=device, generator=generator)

    # Sample Beta(alpha, alpha) cleanly on CPU/GPU via two Gamma draws using generator seed.
    seed_int = int(torch.randint(0, 2**31 - 1, (1,), device=device, generator=generator).item())
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed_int)
        dist = torch.distributions.Beta(float(alpha), float(alpha))
        lam = dist.sample((b,)).to(device=device, dtype=torch.float32)

    lam_s = lam.view([b] + [1] * (x_student.ndim - 1)).to(dtype=x_student.dtype)
    xs_mix = lam_s * x_student + (1.0 - lam_s) * x_student[perm]

    xt_mix = None
    if x_teacher is not None:
        lam_t = lam.view([b] + [1] * (x_teacher.ndim - 1)).to(dtype=x_teacher.dtype)
        xt_mix = lam_t * x_teacher + (1.0 - lam_t) * x_teacher[perm]

    return xs_mix, xt_mix, y[perm], lam


__all__ = [
    'apply_scaled_phase_surrogate',
    'ece_from_logits',
    'entropy_gated_kl',
    'fft_resample_1d',
    'gather_selected_view',
    'generate_cbramod_mae_bank',
    'make_paired_mixup',
    'preserve_bn_running_stats',
    'sample_route1_pool',
    'select_route1_indices',
    'temporary_eval',
]
