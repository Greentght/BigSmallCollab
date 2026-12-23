"""Route B: Nyquist-preserving Dual-Moment Envelope WCC (Envelope-WCC).

Addresses the physical root cause of WCC's failure on signed-oscillation (EEGNet)
and time-concatenated dual-branch (ADFCNN) students:
  1) Extracts temporal streams BEFORE aggressive boxcar downsampling (EEGNet
     batchnorm3 at 62.5 Hz; ADFCNN spatial_1[5] at 250 Hz + aligned post-attention
     branch 2; IFNet stem at 2 Hz log-power).
  2) Applies unified 4-window Dual-Moment Envelope pooling [Mean, LogPower],
     preserving both cue-locked phase-locked ERPs / already-logged envelopes (Mean)
     and non-phase-locked mu/beta ERD/ERS bandpower (LogPower) without phase
     cancellation.
  3) Feeds all 4 windows into ONE shared BatchNorm1d + pointwise Conv1d(D_env, K, 1),
     preserving WCC's 4x temporal weight-sharing regularization.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

from collab.all45_nocam_vs_kd import classifier as native_classifier, ensemble_scores


def dual_moment_window_pool(
    feat: torch.Tensor,
    target_steps: int = 4,
    eps: float = 1e-4,
    max_power: float = 1e4,
) -> torch.Tensor:
    """Pool [B, D, T] into 4 chronological windows of [Mean, LogPower] -> [B, 2D, M]."""
    if feat.ndim != 3 or feat.shape[2] < target_steps:
        raise ValueError(f'Expected [B, D, T>={target_steps}], got {tuple(feat.shape)}')
    win_mean = F.adaptive_avg_pool1d(feat, target_steps)
    win_power = F.adaptive_avg_pool1d(feat.pow(2), target_steps).clamp(min=eps, max=max_power)
    win_logpow = torch.log(win_power)
    return torch.cat([win_mean, win_logpow], dim=1)


def _centered_rms(logits: torch.Tensor) -> float:
    centered = logits.float() - logits.float().mean(dim=1, keepdim=True)
    return float(centered.pow(2).mean().sqrt())


def _ece_from_logits(logits: torch.Tensor, labels: torch.Tensor, n_bins: int = 10) -> float:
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


def _top2_margin(logits: torch.Tensor) -> torch.Tensor:
    top2 = logits.float().topk(2, dim=1).values
    return top2[:, 0] - top2[:, 1]


class EnvelopeWCCReceiver(nn.Module):
    """Shared 4-window Dual-Moment Envelope WCC receiver for IFNet / EEGNet / ADFCNN."""

    def __init__(
        self,
        model: nn.Module,
        architecture: str,
        classes: int,
        seed: int,
        *,
        target_steps: int = 4,
        eps: float = 1e-4,
    ):
        super().__init__()
        if architecture not in ('ifnet', 'eegnet', 'adfcnn'):
            raise ValueError(f'Unsupported student architecture: {architecture}')
        if target_steps < 1 or classes < 2:
            raise ValueError('Invalid target_steps or classes')
        self.architecture = architecture
        self.num_classes = int(classes)
        self.target_steps = int(target_steps)
        self.eps = float(eps)

        self._handles: list = []
        self._caps: dict[str, torch.Tensor | None] = {}

        if architecture == 'ifnet':
            d_base = int(model.stem.out_planes)
            self.env_channels = 2 * d_base
            self._handles.append(
                model.stem.register_forward_hook(self._make_capture('stem'))
            )
        elif architecture == 'eegnet':
            # Hook batchnorm3 (62.5 Hz, Nyquist 31.25 Hz) BEFORE pooling3 = AvgPool(8) (7.81 Hz null).
            d_base = int(model.conv3_pointwise.out_channels)
            self.env_channels = 2 * d_base
            self._handles.append(
                model.batchnorm3.register_forward_hook(self._make_capture('bn3'))
            )
        else:
            # ADFCNN:
            # 1) spatial_1[5] (BN at 250 Hz BEFORE AvgPool(32) 7.81 Hz null) -> [Mean, LogPower] (2*F2)
            # 2) spatial_1 output length -> exact dynamic split boundary T1
            # 3) classifier[0] pre-hook [:, :, 0, T1:] -> post-attention Branch-2 LogPower (F2)
            head = native_classifier(model, 'adfcnn')
            d_base = int(head.in_channels)
            self.env_channels = 3 * d_base
            self._handles.append(
                model.backbone.spatial_1[5].register_forward_hook(self._make_capture('s1_pre'))
            )
            self._handles.append(
                model.backbone.spatial_1.register_forward_hook(self._make_capture('s1_post'))
            )
            self._handles.append(
                head.register_forward_pre_hook(self._make_pre_capture('cls_in'))
            )

        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(int(seed))
            self.norm = nn.BatchNorm1d(self.env_channels)
            self.readout = nn.Conv1d(self.env_channels, self.num_classes, kernel_size=1)

    def _make_capture(self, key: str):
        def _hook(_module, _inputs, output):
            self._caps[key] = output
        return _hook

    def _make_pre_capture(self, key: str):
        def _hook(_module, inputs):
            self._caps[key] = inputs[0]
        return _hook

    def _pop(self, key: str) -> torch.Tensor:
        val = self._caps.pop(key, None)
        if val is None:
            raise ValueError(f'EnvelopeWCCReceiver missing captured tensor "{key}"')
        return val

    def extract_window_envelope(self, batch: int) -> torch.Tensor:
        """Build chronological [B, D_env, target_steps] envelope representation."""
        if self.architecture == 'ifnet':
            feat = self._pop('stem')
            if feat.ndim != 3 or feat.shape[0] != batch:
                raise ValueError(f'Expected IFNet stem [B,D,T], got {tuple(feat.shape)}')
            return dual_moment_window_pool(feat, self.target_steps, eps=self.eps)

        if self.architecture == 'eegnet':
            feat = self._pop('bn3')
            if feat.ndim != 4 or feat.shape[0] != batch or feat.shape[2] != 1:
                raise ValueError(f'Expected EEGNet bn3 [B,D,1,T], got {tuple(feat.shape)}')
            return dual_moment_window_pool(feat.squeeze(2), self.target_steps, eps=self.eps)

        # ADFCNN: branch-aligned chronological 4-window envelope
        s1_pre = self._pop('s1_pre')
        s1_post = self._pop('s1_post')
        cls_in = self._pop('cls_in')
        if (s1_pre.ndim != 4 or s1_pre.shape[0] != batch or s1_pre.shape[2] != 1
                or cls_in.ndim != 4 or cls_in.shape[0] != batch or cls_in.shape[2] != 1):
            raise ValueError('Unexpected ADFCNN feature shapes')
        t1 = int(s1_post.shape[3])
        if t1 <= 0 or t1 >= int(cls_in.shape[3]):
            raise ValueError(f'Invalid ADFCNN branch split boundary t1={t1}, total={cls_in.shape[3]}')
        b1_env = dual_moment_window_pool(s1_pre.squeeze(2), self.target_steps, eps=self.eps)  # [B, 2D, 4]
        b2_post = cls_in.squeeze(2)[:, :, t1:]  # [B, D, T2] post-attention LogPower branch 2
        b2_win = F.adaptive_avg_pool1d(b2_post, self.target_steps)  # [B, D, 4]
        return torch.cat([b1_env, b2_win], dim=1)  # [B, 3D, 4]

    def take(self, batch: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (trial_logits [B, K], window_maps [B, K, target_steps])."""
        env = self.extract_window_envelope(batch)
        maps = self.readout(self.norm(env))
        return maps.mean(dim=-1), maps

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._caps.clear()


@torch.no_grad()
def compute_envelope_mechanistic_summary(
    main_raw_logits: torch.Tensor,
    env_raw_logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    beta_scale: float = 1.0,
    alpha: float = 0.5,
) -> dict:
    """Mechanistic & calibration summary for Main, s_env, Dual, and Cal-Scaled Dual."""
    y = labels.long().cpu()
    zm = main_raw_logits.float().cpu()
    ze = env_raw_logits.float().cpu()
    zd = (1.0 - alpha) * zm + alpha * ze
    zcd = (1.0 - alpha) * zm + alpha * (float(beta_scale) * ze)

    pm, pe, pd, pcd = zm.argmax(1), ze.argmax(1), zd.argmax(1), zcd.argmax(1)
    cm, ce, cd, ccd = pm == y, pe == y, pd == y, pcd == y

    main_only = cm & (~ce)
    env_only = (~cm) & ce
    mm, me = _top2_margin(zm), _top2_margin(ze)
    me_cal = _top2_margin(float(beta_scale) * ze)

    def _mean_or_none(vals: torch.Tensor, mask: torch.Tensor) -> float | None:
        return None if int(mask.sum()) == 0 else float(vals[mask].mean())

    rms_m = _centered_rms(zm)
    rms_e = _centered_rms(ze)
    rms_ratio = rms_e / rms_m if rms_m > 1e-12 else None

    resc_d = int(((~cm) & cd).sum())
    harm_d = int((cm & (~cd)).sum())
    resc_cd = int(((~cm) & ccd).sum())
    harm_cd = int((cm & (~ccd)).sum())

    return dict(
        rms_main=rms_m,
        rms_env=rms_e,
        rms_ratio=rms_ratio,
        beta_scale=float(beta_scale),
        ece_main=_ece_from_logits(zm, y),
        ece_env=_ece_from_logits(ze, y),
        ece_dual=_ece_from_logits(zd, y),
        ece_cal_dual=_ece_from_logits(zcd, y),
        agree=float((pm == pe).float().mean() * 100.0),
        main_only_margin_main=_mean_or_none(mm, main_only),
        main_only_margin_env=_mean_or_none(me, main_only),
        main_only_margin_cal_env=_mean_or_none(me_cal, main_only),
        env_only_margin_main=_mean_or_none(mm, env_only),
        env_only_margin_env=_mean_or_none(me, env_only),
        env_only_margin_cal_env=_mean_or_none(me_cal, env_only),
        dual_rescued=resc_d,
        dual_harmed=harm_d,
        dual_net_rescue=resc_d - harm_d,
        cal_dual_rescued=resc_cd,
        cal_dual_harmed=harm_cd,
        cal_dual_net_rescue=resc_cd - harm_cd,
        n_samples=int(y.numel()),
    )


__all__ = [
    'EnvelopeWCCReceiver',
    'compute_envelope_mechanistic_summary',
    'dual_moment_window_pool',
    'ensemble_scores',
]
