"""DC-anchored low-rank signed temporal-basis receiver with exact native folding."""
from __future__ import annotations

import copy
import math
import torch
from torch import nn
from torch.nn import functional as F

from collab.all45_nocam_vs_kd import classifier as native_classifier, ensemble_scores


def adaptive_avg_pool_matrix(steps: int, target_steps: int) -> torch.Tensor:
    """Exact [target_steps, steps] matrix matching F.adaptive_avg_pool1d(..., target_steps)."""
    if steps < 1 or target_steps < 1:
        raise ValueError('steps and target_steps must be positive integers')
    eye = torch.eye(steps, dtype=torch.float32).unsqueeze(0)
    return F.adaptive_avg_pool1d(eye, target_steps).squeeze(0).transpose(0, 1).contiguous()


def dct_zero_mean_basis(steps: int, rank: int) -> torch.Tensor:
    """Deterministic [rank, steps] zero-mean orthonormal DCT-II basis (modes 1..rank)."""
    if steps < 2 or rank < 1 or rank >= steps:
        raise ValueError(f'Need 1 <= rank < steps (got rank={rank}, steps={steps})')
    t = torch.arange(steps, dtype=torch.float32) + 0.5
    k = torch.arange(1, rank + 1, dtype=torch.float32).unsqueeze(1)
    basis = torch.cos(math.pi * k * t.unsqueeze(0) / float(steps))
    basis = basis - basis.mean(dim=1, keepdim=True)
    norms = basis.norm(p=2, dim=1, keepdim=True).clamp_min(1e-12)
    return (basis / norms).contiguous()


def default_basis_rank(steps: int, max_rank: int = 4) -> int:
    """Architecture-agnostic low rank determined solely by feature temporal length T_s."""
    if steps < 2:
        raise ValueError(f'Temporal length must be >= 2 (got {steps})')
    return min(int(max_rank), steps - 1, max(1, steps // 4))


def student_feature_shape(model: nn.Module, architecture: str) -> tuple[int, int, int]:
    """Return (channels D, temporal_steps T_s, classes K) of pre-classifier features."""
    head = native_classifier(model, architecture)
    if architecture == 'adfcnn':
        return int(head.in_channels), int(head.kernel_size[1]), int(head.out_channels)
    if architecture == 'ifnet':
        channels = int(model.stem.out_planes)
    elif architecture == 'eegnet':
        channels = int(model.conv3_pointwise.out_channels)
    else:
        raise ValueError(f'Unsupported student architecture: {architecture}')
    if head.in_features % channels != 0:
        raise ValueError('Native classifier in_features not divisible by channel count')
    return channels, int(head.in_features // channels), int(head.out_features)


class WCCBasisReceiver(nn.Module):
    """DC-anchored low-rank signed temporal-basis receiver.

    Captures the exact input tensor entering the student's native linear/Conv2d
    classifier as [B, D, T_s] and computes M window logits via:
        S[b, k, m] = sum_d W_dc[k, d] * (H0[m] . F[b, d])
                   + sum_{r, d} U[k, d, r] * (V[m, r] . F[b, d])
                   + bias[k]
    The trial auxiliary logit is z_aux = S.mean(-1), which is strictly linear
    in F and therefore folds algebraically into native fc / fc1 / Conv2d with
    zero added inference parameters, FLOPs, or hooks.
    """

    def __init__(
        self,
        model: nn.Module,
        architecture: str,
        seed: int,
        *,
        target_steps: int = 4,
        max_rank: int = 4,
        match_native_max_norm: bool = True,
    ):
        super().__init__()
        if architecture not in ('ifnet', 'eegnet', 'adfcnn'):
            raise ValueError(f'Unsupported student architecture: {architecture}')
        if target_steps < 1:
            raise ValueError('target_steps must be >= 1')
        self.architecture = architecture
        self.target_steps = int(target_steps)
        channels, steps, classes = student_feature_shape(model, architecture)
        self.channels = channels
        self.steps = steps
        self.num_classes = classes
        self.rank = default_basis_rank(steps, max_rank=max_rank)

        head = native_classifier(model, architecture)
        native_max_norm = getattr(head, 'max_norm', None)
        if (match_native_max_norm and native_max_norm is not None
                and math.isfinite(float(native_max_norm))):
            self.max_norm: float | None = float(native_max_norm)
        else:
            self.max_norm = None

        h0 = adaptive_avg_pool_matrix(steps, self.target_steps)  # [M, T_s]
        self.register_buffer('h0', h0)
        self.register_buffer('h0_mean', h0.mean(dim=0))  # [T_s]

        # Deterministic zero-mean orthonormal DCT-II modes scaled to each window's H0 norm.
        dct = dct_zero_mean_basis(steps, self.rank)  # [R, T_s]
        win_norms = h0.norm(p=2, dim=1)  # [M]
        v_init = win_norms[:, None, None] * dct.unsqueeze(0)  # [M, R, T_s]

        # Initialize on CPU inside fork_rng so native CPU/CUDA streams are untouched.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(int(seed))
            ref_conv = nn.Conv1d(channels, classes, kernel_size=1, bias=head.bias is not None)
            dc_init = ref_conv.weight.detach().squeeze(-1).clone()
            bias_init = None if ref_conv.bias is None else ref_conv.bias.detach().clone()

        self.dc_weight = nn.Parameter(dc_init)  # [K, D]
        self.ac_u = nn.Parameter(torch.zeros(classes, channels, self.rank, dtype=dc_init.dtype))
        self.ac_v = nn.Parameter(v_init.to(dtype=dc_init.dtype))  # [M, R, T_s]
        if bias_init is not None:
            self.bias = nn.Parameter(bias_init)
        else:
            self.register_parameter('bias', None)

        self._feature: torch.Tensor | None = None
        self._handle = head.register_forward_pre_hook(self._capture)

    def _capture(self, _module, inputs):
        self._feature = inputs[0]

    def _as_temporal(self, value: torch.Tensor, batch: int) -> torch.Tensor:
        if self.architecture == 'adfcnn':
            if value.ndim != 4 or value.shape != (batch, self.channels, 1, self.steps):
                raise ValueError(f'Expected ADFCNN pre-classifier [B,{self.channels},1,{self.steps}]')
            return value.squeeze(2)
        if value.ndim != 2 or value.shape != (batch, self.channels * self.steps):
            raise ValueError(f'Expected flattened pre-classifier [B,{self.channels * self.steps}]')
        return value.reshape(batch, self.channels, self.steps)

    def _compute_effective_components(self) -> tuple[torch.Tensor, torch.Tensor]:
        # W_dc_eff[k, d, t] = W_dc[k, d] * h0_mean[t]
        w_dc_eff = self.dc_weight.unsqueeze(-1) * self.h0_mean[None, None, :]
        v_mean = self.ac_v.mean(dim=0)  # [R, T_s]
        w_ac_eff = torch.einsum('kdr,rt->kdt', self.ac_u, v_mean)
        return w_dc_eff, w_ac_eff

    @torch.no_grad()
    def project_norm(self) -> None:
        """Enforce native-matched row L2 max_norm on the effective folded weight."""
        if self.max_norm is None or not math.isfinite(self.max_norm):
            return
        w_dc_eff, w_ac_eff = self._compute_effective_components()
        w_eff = w_dc_eff + w_ac_eff
        norms = w_eff.reshape(self.num_classes, -1).norm(p=2, dim=1)
        if bool((norms > self.max_norm + 1e-6).any()):
            scale = (self.max_norm / norms.clamp_min(self.max_norm)).clamp_max(1.0)
            self.dc_weight.mul_(scale[:, None])
            self.ac_u.mul_(scale[:, None, None])

    def effective_weight(self) -> torch.Tensor:
        """Return exact [K, D, T_s] linear weight equivalent to take(...)[0]."""
        self.project_norm()
        w_dc_eff, w_ac_eff = self._compute_effective_components()
        return w_dc_eff + w_ac_eff

    def effective_components(self) -> tuple[torch.Tensor, torch.Tensor]:
        self.project_norm()
        return self._compute_effective_components()

    def ac_regularization(self) -> torch.Tensor:
        """Per-window, per-class mean squared Frobenius norm of the AC residual."""
        w_ac_win = torch.einsum('kdr,mrt->mkdt', self.ac_u, self.ac_v)
        return w_ac_win.pow(2).sum() / float(self.target_steps * self.num_classes)

    def dc_parameters(self) -> list[nn.Parameter]:
        params = [self.dc_weight]
        if self.bias is not None:
            params.append(self.bias)
        return params

    def ac_parameters(self) -> list[nn.Parameter]:
        return [self.ac_u, self.ac_v]

    def forward_features(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute (trial_logits [B, K], window_maps [B, K, M]) from [B, D, T_s]."""
        self.project_norm()
        f_dc = torch.einsum('mt,bdt->bdm', self.h0, feat)
        s_dc = torch.einsum('kd,bdm->bkm', self.dc_weight, f_dc)
        f_ac = torch.einsum('mrt,bdt->bdmr', self.ac_v, feat)
        s_ac = torch.einsum('kdr,bdmr->bkm', self.ac_u, f_ac)
        maps = s_dc + s_ac
        if self.bias is not None:
            maps = maps + self.bias[None, :, None]
        return maps.mean(dim=-1), maps

    def take(self, batch: int, *, detach_input: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        value, self._feature = self._feature, None
        if value is None:
            raise ValueError('WCCBasisReceiver has no feature from the current forward')
        feat = self._as_temporal(value, batch)
        if detach_input:
            feat = feat.detach()
        return self.forward_features(feat)

    def close(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self._feature = None


def materialize_native_weight(model: nn.Module, architecture: str) -> torch.Tensor:
    """Return effective [K, D, T_s] native classifier weight after any eval renorm."""
    head = native_classifier(model, architecture)
    channels, steps, classes = student_feature_shape(model, architecture)
    weight = head.weight.detach()
    if architecture == 'ifnet' and hasattr(head, 'max_norm') and math.isfinite(float(head.max_norm)):
        weight = torch.renorm(weight, p=2, dim=0, maxnorm=float(head.max_norm))
    if architecture == 'adfcnn':
        return weight.squeeze(2).clone()
    return weight.reshape(classes, channels, steps).clone()


def fold_wcc_basis(
    model: nn.Module,
    receiver: WCCBasisReceiver,
    architecture: str,
    alpha: float = 0.5,
) -> nn.Module:
    """Algebraically fold WCCBasisReceiver into the student's native eval head.

    Preserves module graph, module types, parameter count, and state_dict keys;
    clears all hooks; disables IFNet's post-fold max_norm projection after
    materializing the effective native weight.
    """
    if architecture not in ('ifnet', 'eegnet', 'adfcnn'):
        raise ValueError(f'Unsupported student architecture: {architecture}')
    if receiver.architecture != architecture:
        raise ValueError('Receiver architecture differs from student')
    if any(m.training for m in model.modules()) or receiver.training:
        raise ValueError('Folding requires both student and receiver in eval()')
    if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError('alpha must be finite and in [0, 1]')

    native = native_classifier(model, architecture)
    merged = copy.deepcopy(model, {id(receiver): receiver})
    for module in merged.modules():
        module._forward_hooks.clear()
        module._forward_pre_hooks.clear()
        module._backward_hooks.clear()

    target = native_classifier(merged, architecture)
    with torch.no_grad():
        w_main = materialize_native_weight(model, architecture)
        if architecture == 'ifnet':
            target.max_norm = float('inf')
        w_aux = receiver.effective_weight().detach().to(w_main)
        w_fold = (1.0 - alpha) * w_main + alpha * w_aux
        if architecture == 'adfcnn':
            target.weight.copy_(w_fold.unsqueeze(2))
        else:
            target.weight.copy_(w_fold.reshape_as(target.weight))

        if target.bias is None:
            if receiver.bias is not None and alpha != 0.0:
                raise ValueError('Native classifier has no bias to fold receiver bias into')
        else:
            b_aux = 0.0 if receiver.bias is None else receiver.bias.detach().to(target.bias)
            target.bias.copy_((1.0 - alpha) * native.bias.detach() + alpha * b_aux)
    return merged.eval()


def _ece_from_logits(logits: torch.Tensor, labels: torch.Tensor, n_bins: int = 10) -> float:
    probs = F.softmax(logits.float(), dim=1)
    conf, pred = probs.max(dim=1)
    correct = (pred == labels).float()
    ece = 0.0
    n = max(1, int(labels.numel()))
    edges = torch.linspace(0.0, 1.0, n_bins + 1, device=logits.device)
    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo == 0.0:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf > lo) & (conf <= hi)
        count = int(mask.sum())
        if count > 0:
            ece += (count / n) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def _top2_margin(logits: torch.Tensor) -> torch.Tensor:
    top2 = logits.float().topk(2, dim=1).values
    return top2[:, 0] - top2[:, 1]


def _centered_rms(logits: torch.Tensor) -> float:
    centered = logits.float() - logits.float().mean(dim=1, keepdim=True)
    return float(centered.pow(2).mean().sqrt())


@torch.no_grad()
def compute_mechanistic_summary(
    main_raw_logits: torch.Tensor,
    aux_raw_logits: torch.Tensor,
    folded_raw_logits: torch.Tensor,
    labels: torch.Tensor,
    w_main: torch.Tensor,
    w_dc_eff: torch.Tensor,
    w_ac_eff: torch.Tensor,
    *,
    alpha: float = 0.5,
) -> dict:
    """Compact Step-2-aligned mechanistic audit metrics for one evaluated fold."""
    y = labels.long().cpu()
    zm = main_raw_logits.float().cpu()
    za = aux_raw_logits.float().cpu()
    zf = folded_raw_logits.float().cpu()

    pm = zm.argmax(dim=1)
    pa = za.argmax(dim=1)
    pf = zf.argmax(dim=1)
    cm = pm == y
    ca = pa == y
    cf = pf == y

    disagree = pm != pa
    main_only = cm & (~ca)
    aux_only = (~cm) & ca
    mm = _top2_margin(zm)
    ma = _top2_margin(za)

    def _mean_or_none(vals: torch.Tensor, mask: torch.Tensor) -> float | None:
        return None if int(mask.sum()) == 0 else float(vals[mask].mean())

    wm = w_main.detach().float().cpu()
    wdc = w_dc_eff.detach().float().cpu()
    wac = w_ac_eff.detach().float().cpu()
    weff = wdc + wac
    wfold = (1.0 - alpha) * wm + alpha * weff

    wm_norm = float(wm.norm())
    weff_norm = float(weff.norm())
    weight_cosine = (
        float(F.cosine_similarity(wm.flatten()[None], weff.flatten()[None])[0])
        if wm_norm > 0 and weff_norm > 0 else None
    )

    dc_sq = float(wdc.pow(2).sum())
    ac_sq = float(wac.pow(2).sum())
    eff_sq = dc_sq + ac_sq
    fold_dc_sq = float(wfold.mean(dim=-1, keepdim=True).expand_as(wfold).pow(2).sum())
    fold_tot_sq = float(wfold.pow(2).sum())

    rms_main = _centered_rms(zm)
    rms_aux = _centered_rms(za)
    rms_ratio = rms_aux / rms_main if rms_main > 1e-12 else None

    rescued = int(((~cm) & cf).sum())
    harmed = int((cm & (~cf)).sum())

    return dict(
        weight_cosine=weight_cosine,
        main_weight_norm=wm_norm,
        aux_weight_norm=weff_norm,
        dc_weight_norm=float(wdc.norm()),
        ac_weight_norm=float(wac.norm()),
        ac_energy_fraction=(ac_sq / eff_sq) if eff_sq > 1e-12 else 0.0,
        folded_dc_energy_fraction=(fold_dc_sq / fold_tot_sq) if fold_tot_sq > 1e-12 else 0.0,
        rms_main=rms_main,
        rms_aux=rms_aux,
        rms_ratio=rms_ratio,
        ece_main=_ece_from_logits(zm, y),
        ece_aux=_ece_from_logits(za, y),
        ece_folded=_ece_from_logits(zf, y),
        disagree_count=int(disagree.sum()),
        main_only_count=int(main_only.sum()),
        aux_only_count=int(aux_only.sum()),
        main_only_margin_main=_mean_or_none(mm, main_only),
        main_only_margin_aux=_mean_or_none(ma, main_only),
        aux_only_margin_main=_mean_or_none(mm, aux_only),
        aux_only_margin_aux=_mean_or_none(ma, aux_only),
        rescued_count=rescued,
        harmed_count=harmed,
        net_rescue_count=rescued - harmed,
        n_samples=int(y.numel()),
    )


__all__ = [
    'WCCBasisReceiver',
    'adaptive_avg_pool_matrix',
    'compute_mechanistic_summary',
    'dct_zero_mean_basis',
    'default_basis_rank',
    'ensemble_scores',
    'fold_wcc_basis',
    'materialize_native_weight',
    'student_feature_shape',
]
