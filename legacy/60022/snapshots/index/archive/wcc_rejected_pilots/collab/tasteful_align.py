"""Detached CBraMod TASTEFUL extractor and student two-level alignment modules.

Captures CBraMod 12-layer pre-FFN residuals (``x_resi``) and student spatial /
temporal features purely through PyTorch hooks so native model code, weights,
and inference graphs remain completely unmodified.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F


TARGET_MODES = ('real', 'uniform', 'shuffled')
SUPPORTED_STUDENTS = ('eegnet', 'ifnet', 'adfcnn')


def _trunc_normal_(tensor: torch.Tensor, std: float = 0.02) -> torch.Tensor:
    return nn.init.trunc_normal_(tensor, mean=0.0, std=std, a=-2.0 * std, b=2.0 * std)


class CBraModLayerCapture:
    """Capture detached ``x_resi`` ([B, C, 4, 200]) before ``norm2`` in all layers."""

    def __init__(self, teacher: nn.Module):
        layers = getattr(getattr(getattr(teacher, 'backbone', None), 'encoder', None), 'layers', None)
        if layers is None or len(layers) == 0:
            raise ValueError('Expected CBraMod teacher with teacher.backbone.encoder.layers')
        self.depth = len(layers)
        self._captured: list[torch.Tensor | None] = [None] * self.depth
        self._handles = []
        for idx, layer in enumerate(layers):
            if not hasattr(layer, 'norm2'):
                raise ValueError(f'CBraMod layer {idx} is missing norm2')
            handle = layer.norm2.register_forward_pre_hook(self._make_hook(idx))
            self._handles.append(handle)

    def _make_hook(self, idx: int):
        def _hook(_module, inputs):
            x = inputs[0]
            if x.ndim != 4 or x.shape[2:] != (4, 200):
                raise ValueError(f'Expected CBraMod x_resi [B,C,4,200], got {tuple(x.shape)}')
            self._captured[idx] = x.detach()
        return _hook

    def take(self, batch: int) -> list[torch.Tensor]:
        out: list[torch.Tensor] = []
        for idx in range(self.depth):
            feat = self._captured[idx]
            self._captured[idx] = None
            if feat is None or feat.shape[0] != batch:
                raise ValueError(f'Missing or mismatched CBraMod capture at layer {idx}')
            out.append(feat)
        return out

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._captured = [None] * self.depth


class TASTEFULCrossAttention(nn.Module):
    """Asymmetric low-dim Cross-Attention with QK-Norm and proper head_dim scaling."""

    def __init__(self, q_dim: int, kv_dim: int, num_heads: int = 8,
                 attn_drop: float = 0.1, proj_drop: float = 0.1):
        super().__init__()
        if q_dim % num_heads != 0:
            raise ValueError(f'q_dim={q_dim} must be divisible by num_heads={num_heads}')
        self.num_heads = int(num_heads)
        self.head_dim = q_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q = nn.Linear(q_dim, q_dim, bias=False)
        self.k = nn.Linear(kv_dim, q_dim, bias=False)
        self.v = nn.Linear(kv_dim, q_dim, bias=False)
        self.q_norm = nn.LayerNorm(self.head_dim, eps=1e-6)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=1e-6)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(q_dim, q_dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, n_q, _ = x.shape
        _, n_kv, _ = context.shape
        q = self.q(x).reshape(bsz, n_q, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k(context).reshape(bsz, n_kv, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v(context).reshape(bsz, n_kv, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        q = self.q_norm(q)
        k = self.k_norm(k)
        # Explicit scale fix over the upstream ku-milab/TASTEFUL repo.
        q = q * self.scale
        attn_weights = (q @ k.transpose(-2, -1)).softmax(dim=-1)  # [B, H, K, M]
        attn = self.attn_drop(attn_weights)
        out = (attn @ v).transpose(1, 2).reshape(bsz, n_q, -1)
        out = self.proj_drop(self.proj(out))
        return out, attn_weights


class TASTEFULBlock(nn.Module):
    """Single TaKF Cross-Attention block with optional periodic spatial pos_embed."""

    def __init__(self, q_dim: int, kv_dim: int, num_heads: int, in_channels: int,
                 init_values: float = 0.1, dropout: float = 0.1, use_pos: bool = False):
        super().__init__()
        self.norm_q = nn.LayerNorm(q_dim)
        self.norm_kv = nn.LayerNorm(kv_dim)
        self.attn = TASTEFULCrossAttention(
            q_dim=q_dim, kv_dim=kv_dim, num_heads=num_heads,
            attn_drop=dropout, proj_drop=dropout,
        )
        self.gamma_1 = nn.Parameter(init_values * torch.ones(q_dim))
        self.use_pos = bool(use_pos)
        if self.use_pos:
            self.pos_embed = nn.Parameter(torch.zeros(1, in_channels, kv_dim))
            _trunc_normal_(self.pos_embed, std=0.02)
        else:
            self.register_parameter('pos_embed', None)

    def forward(self, x: torch.Tensor, content_4d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, n_ch, n_win, d_kv = content_4d.shape
        content = content_4d.reshape(bsz, n_ch * n_win, d_kv)
        if self.use_pos:
            pos = self.pos_embed.unsqueeze(2).expand(bsz, -1, n_win, -1).reshape(bsz, n_ch * n_win, d_kv)
            content = content + pos
        delta, attn_weights = self.attn(self.norm_q(x), self.norm_kv(content))
        x = x + self.gamma_1 * delta
        return x, attn_weights.reshape(bsz, self.attn.num_heads, x.shape[1], n_ch, n_win)


class CBraModTASTEFULHead(nn.Module):
    """Standalone TASTEFUL (TaKF) side extractor over frozen 12-layer CBraMod residuals."""

    def __init__(self, num_classes: int, in_channels: int, depth: int = 12,
                 kv_dim: int = 200, q_dim: int = 40, num_heads: int = 8,
                 num_prompts: int = 5, pos_interval: int = 4,
                 init_values: float = 0.1, dropout: float = 0.1):
        super().__init__()
        self.depth = int(depth)
        self.in_channels = int(in_channels)
        self.q_dim = int(q_dim)
        self.num_prompts = int(num_prompts)
        self.num_heads = int(num_heads)
        self.pos_interval = int(pos_interval)

        self.prompt_embeddings = nn.Parameter(torch.zeros(1, num_prompts, q_dim))
        _trunc_normal_(self.prompt_embeddings, std=0.02)

        self.blocks = nn.ModuleList([
            TASTEFULBlock(
                q_dim=q_dim, kv_dim=kv_dim, num_heads=num_heads,
                in_channels=in_channels, init_values=init_values,
                dropout=dropout, use_pos=(i % pos_interval == 0),
            )
            for i in range(depth)
        ])
        self.norm = nn.LayerNorm(q_dim)
        self.classifier = nn.Linear(q_dim, num_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                _trunc_normal_(mod.weight, std=0.02)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.LayerNorm):
                nn.init.ones_(mod.weight)
                nn.init.zeros_(mod.bias)
        for layer_id, block in enumerate(self.blocks, start=1):
            block.attn.proj.weight.data.div_(math.sqrt(2.0 * layer_id))

    def forward(self, layer_features: Sequence[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if len(layer_features) != self.depth:
            raise ValueError(f'Expected {self.depth} CBraMod layer tensors, got {len(layer_features)}')
        bsz = layer_features[0].shape[0]
        prompts = self.prompt_embeddings.expand(bsz, -1, -1)
        attn_layers = []
        for blk, feat in zip(self.blocks, layer_features):
            prompts, attn_w = blk(prompts, feat.detach())
            attn_layers.append(attn_w)
        prompts = self.norm(prompts)
        z_tf = prompts.mean(dim=1)  # [B, q_dim]
        logits = self.classifier(z_tf)
        attn_maps = torch.stack(attn_layers, dim=0)  # [L, B, H, K, C, 4]
        return logits, z_tf, attn_maps


def extract_tasteful_saliency(
    attn_maps: torch.Tensor,
    layer_indices: Sequence[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Marginalize [L, B, H, K, C, 4] Cross-Attention maps into (p_ct, p_ch, p_t)."""
    if attn_maps.ndim != 6:
        raise ValueError(f'Expected [L,B,H,K,C,T] attn_maps, got {tuple(attn_maps.shape)}')
    selected = attn_maps if layer_indices is None else attn_maps[list(layer_indices)]
    p_ct = selected.mean(dim=(0, 2, 3))  # [B, C, T], already sums to 1 over C*T
    p_ct = p_ct.clamp_min(1e-12)
    p_ct = p_ct / p_ct.sum(dim=(-2, -1), keepdim=True)
    p_ch = p_ct.sum(dim=-1)  # [B, C]
    p_t = p_ct.sum(dim=-2)   # [B, T]
    return p_ct, p_ch, p_t


class StudentSpatialSaliencyHook:
    """Zero-parameter differentiable electrode energy attribution on first spatial conv."""

    def __init__(self, model: nn.Module, architecture: str, n_channels: int, tau_s: float = 1.0):
        if architecture not in SUPPORTED_STUDENTS:
            raise ValueError(f'Unsupported student architecture: {architecture}')
        if n_channels < 1 or tau_s <= 0:
            raise ValueError('Invalid n_channels or tau_s')
        self.model = model
        self.architecture = architecture
        self.n_channels = int(n_channels)
        self.tau_s = float(tau_s)
        self._captured: dict[str, torch.Tensor | None] = {}
        self._handles = []

        if architecture == 'eegnet':
            self._captured['x_pre'] = None
            self._handles.append(model.conv2.register_forward_pre_hook(self._make_hook('x_pre')))
        elif architecture == 'ifnet':
            self._captured['x_in'] = None
            self._handles.append(model.stem.sconv.conv.register_forward_pre_hook(self._make_hook('x_in')))
        elif architecture == 'adfcnn':
            self._captured['x1'] = None
            self._captured['x2'] = None
            self._handles.append(model.backbone.spatial_1[0].register_forward_pre_hook(self._make_hook('x1')))
            self._handles.append(model.backbone.spatial_2[0].register_forward_pre_hook(self._make_hook('x2')))

    def _make_hook(self, key: str):
        def _hook(_module, inputs):
            self._captured[key] = inputs[0]
        return _hook

    def take_log_probs(self, batch: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (log_p_hat_ch [B, C], p_hat_ch [B, C]) with gradients into spatial conv."""
        if self.architecture == 'eegnet':
            x_pre = self._captured['x_pre']
            self._captured['x_pre'] = None
            if x_pre is None or x_pre.shape[0] != batch or x_pre.shape[2] != self.n_channels:
                raise ValueError('Missing or mismatched EEGNet conv2 pre-hook tensor')
            # conv2 weight: [F1*D=16, 1, C, 1], groups=F1=8
            w = self.model.conv2.weight.squeeze(1).squeeze(-1)  # [16, C]
            f_in = x_pre.shape[1]
            d_mult = w.shape[0] // f_in
            w_sq = (w.reshape(f_in, d_mult, self.n_channels) ** 2).mean(dim=1)  # [F1, C]
            x_sq = (x_pre ** 2).mean(dim=-1)  # [B, F1, C]
            energy = (x_sq * w_sq.unsqueeze(0)).mean(dim=1)  # [B, C]
        elif self.architecture == 'ifnet':
            x_in = self._captured['x_in']
            self._captured['x_in'] = None
            if x_in is None or x_in.shape[0] != batch:
                raise ValueError('Missing or mismatched IFNet sconv pre-hook tensor')
            conv = self.model.stem.sconv.conv
            radix = int(conv.groups)
            if x_in.shape[1] % radix != 0:
                raise ValueError(f'IFNet sconv input channels={x_in.shape[1]} not divisible by radix={radix}')
            in_per_group = x_in.shape[1] // radix
            # conv.weight: [radix*out_planes, in_per_group, 1]
            w = conv.weight.squeeze(-1).reshape(radix, -1, in_per_group)  # [radix, out_planes, in_per_group]
            w_sq = (w ** 2).mean(dim=1)  # [radix, in_per_group]
            x_sq = (x_in.reshape(batch, radix, in_per_group, -1) ** 2).mean(dim=-1)  # [B, radix, in_per_group]
            e_grouped = x_sq * w_sq.unsqueeze(0)  # [B, radix, in_per_group]
            if in_per_group == self.n_channels:
                # use_filter_bank=True: sum band energies per physical electrode
                energy = e_grouped.sum(dim=1)  # [B, C]
            elif radix * in_per_group == self.n_channels:
                # use_filter_bank=False: concatenate channel groups back to C physical electrodes
                energy = e_grouped.reshape(batch, self.n_channels)  # [B, C]
            else:
                raise ValueError(
                    f'Cannot map IFNet sconv channels={x_in.shape[1]} (radix={radix}) to n_channels={self.n_channels}'
                )
        else:  # adfcnn
            x1 = self._captured['x1']
            x2 = self._captured['x2']
            self._captured['x1'] = None
            self._captured['x2'] = None
            if x1 is None or x2 is None or x1.shape[0] != batch or x2.shape[0] != batch:
                raise ValueError('Missing or mismatched ADFCNN spatial pre-hook tensors')
            conv1 = self.model.backbone.spatial_1[0]
            conv2 = self.model.backbone.spatial_2[0]
            # Functional renorm matches Conv2dWithConstraint without in-place mutation.
            w1 = torch.renorm(conv1.weight, p=2, dim=0, maxnorm=conv1.max_norm).squeeze(1).squeeze(-1)  # [F2, C]
            x1_sq = (x1 ** 2).mean(dim=-1)  # [B, F2, C]
            e1 = (x1_sq * (w1 ** 2).unsqueeze(0)).mean(dim=1)  # [B, C]

            w2 = torch.renorm(conv2.weight, p=2, dim=0, maxnorm=conv2.max_norm).squeeze(-1)  # [F2_out, F2_in, C]
            w2_sq = (w2 ** 2).mean(dim=0)  # [F2_in, C]
            x2_sq = (x2 ** 2).mean(dim=-1)  # [B, F2_in, C]
            e2 = (x2_sq * w2_sq.unsqueeze(0)).mean(dim=1)  # [B, C]

            e1_norm = e1 / (e1.sum(dim=-1, keepdim=True) + 1e-8)
            e2_norm = e2 / (e2.sum(dim=-1, keepdim=True) + 1e-8)
            energy = 0.5 * (e1_norm + e2_norm)

        logits = torch.log(energy.clamp_min(1e-8)) / self.tau_s
        log_p = F.log_softmax(logits, dim=-1)
        return log_p, log_p.exp()

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        for key in list(self._captured):
            self._captured[key] = None


class StudentTemporalFeatureHead(nn.Module):
    """Training-only auxiliary temporal saliency + focused feature projector head.

    Discarded completely at inference: native student model has 0 extra params
    and 0 extra inference FLOPs.
    """

    def __init__(self, model: nn.Module, architecture: str, target_dim: int,
                 seed: int, target_steps: int = 4, hidden_dim: int = 64,
                 tau_t: float = 1.0):
        super().__init__()
        if architecture not in SUPPORTED_STUDENTS:
            raise ValueError(f'Unsupported student architecture: {architecture}')
        self.architecture = architecture
        self.target_steps = int(target_steps)
        self.tau_t = float(tau_t)
        self._feature: torch.Tensor | None = None
        self._branch1_steps: int | None = None
        self._branch2_steps: int | None = None
        self._handles = []

        if architecture == 'ifnet':
            self.feat_channels = int(model.stem.out_planes)
            self._handles.append(model.stem.register_forward_hook(self._capture_feat))
        elif architecture == 'eegnet':
            self.feat_channels = int(model.batchnorm3.num_features)
            self._handles.append(model.pooling3.register_forward_hook(self._capture_feat))
        else:  # adfcnn
            self.feat_channels = int(model.classifier[0].in_channels)
            self._handles.append(model.backbone.register_forward_hook(self._capture_feat))
            self._handles.append(model.backbone.spatial_1.register_forward_hook(self._capture_b1))
            self._handles.append(model.backbone.spatial_2.register_forward_hook(self._capture_b2))

        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(int(seed))
            self.temporal_scorer = nn.Conv1d(self.feat_channels, 1, kernel_size=1)
            self.projector = nn.Sequential(
                nn.Linear(self.feat_channels, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, target_dim),
            )

    def _capture_feat(self, _module, _inputs, output):
        self._feature = output

    def _capture_b1(self, _module, _inputs, output):
        self._branch1_steps = int(output.shape[-1])

    def _capture_b2(self, _module, _inputs, output):
        self._branch2_steps = int(output.shape[-1])

    def forward_from_feature(self, feat: torch.Tensor,
                             split_steps: tuple[int, int] | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if feat.ndim == 4:
            if feat.shape[2] != 1:
                raise ValueError(f'Expected singleton height dim, got {tuple(feat.shape)}')
            feat = feat.squeeze(2)
        if feat.ndim != 3 or feat.shape[1] != self.feat_channels:
            raise ValueError(f'Expected [B,{self.feat_channels},T], got {tuple(feat.shape)}')

        u_t = self.temporal_scorer(feat).squeeze(1)  # [B, T]
        if self.architecture == 'adfcnn':
            if split_steps is None:
                raise ValueError('ADFCNN requires exact (t1, t2) dual-branch split lengths')
            t1, t2 = split_steps
            if t1 + t2 != feat.shape[-1] or t1 < self.target_steps or t2 < self.target_steps:
                raise ValueError(f'Invalid ADFCNN branch split ({t1}, {t2}) for T={feat.shape[-1]}')
            u1, u2 = u_t[:, :t1], u_t[:, t1:]
            u4_1 = F.adaptive_avg_pool1d(u1.unsqueeze(1), self.target_steps).squeeze(1)
            u4_2 = F.adaptive_avg_pool1d(u2.unsqueeze(1), self.target_steps).squeeze(1)
            u4 = 0.5 * (u4_1 + u4_2)
            a1 = F.softmax(u1 / self.tau_t, dim=-1)
            a2 = F.softmax(u2 / self.tau_t, dim=-1)
            h1 = torch.einsum('bt,bdt->bd', a1, feat[:, :, :t1])
            h2 = torch.einsum('bt,bdt->bd', a2, feat[:, :, t1:])
            h_focus = 0.5 * (h1 + h2)
        else:
            u4 = F.adaptive_avg_pool1d(u_t.unsqueeze(1), self.target_steps).squeeze(1)
            alpha = F.softmax(u_t / self.tau_t, dim=-1)
            h_focus = torch.einsum('bt,bdt->bd', alpha, feat)

        log_p_t = F.log_softmax(u4 / self.tau_t, dim=-1)
        proj = self.projector(h_focus)
        return log_p_t, log_p_t.exp(), proj

    def take(self, batch: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat, self._feature = self._feature, None
        if feat is None or feat.shape[0] != batch:
            raise ValueError('Auxiliary head requires current native student forward')
        split_steps = None
        if self.architecture == 'adfcnn':
            if self._branch1_steps is None or self._branch2_steps is None:
                raise ValueError('ADFCNN dual-branch step lengths were not captured')
            split_steps = (self._branch1_steps, self._branch2_steps)
        return self.forward_from_feature(feat, split_steps=split_steps)

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._feature = None


def _rank_1d(values: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(values, dim=-1)
    ranks = torch.empty_like(values, dtype=torch.float32)
    idx = torch.arange(values.shape[-1], device=values.device, dtype=torch.float32)
    idx = idx.unsqueeze(0).expand_as(values)
    ranks.scatter_(-1, order, idx)
    return ranks


def batch_spearman(x: torch.Tensor, y: torch.Tensor) -> float:
    """Mean per-trial Spearman rank correlation across the last dimension."""
    rx = _rank_1d(x.detach().float())
    ry = _rank_1d(y.detach().float())
    rx = rx - rx.mean(dim=-1, keepdim=True)
    ry = ry - ry.mean(dim=-1, keepdim=True)
    denom = (rx.norm(dim=-1) * ry.norm(dim=-1)).clamp_min(1e-8)
    return float(((rx * ry).sum(dim=-1) / denom).mean().item())


class TwoLevelTASTEFULAlignLoss(nn.Module):
    """Confidence-gated Level-1 focused feature + Level-2 spatial/temporal KL loss."""

    def __init__(self, target_mode: str = 'real', use_entropy_gate: bool = True):
        super().__init__()
        if target_mode not in TARGET_MODES:
            raise ValueError(f'Unknown target_mode: {target_mode}')
        self.target_mode = target_mode
        self.use_entropy_gate = bool(use_entropy_gate)

    def _prepare_targets(
        self,
        z_tf: torch.Tensor,
        p_ch: torch.Tensor,
        p_t: torch.Tensor,
        gate: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z_t = z_tf.detach()
        ch_t = p_ch.detach()
        tm_t = p_t.detach()
        g_t = gate.detach() if self.use_entropy_gate else torch.ones_like(gate).detach()
        if self.target_mode == 'uniform':
            ch_t = torch.full_like(ch_t, 1.0 / ch_t.shape[-1])
            tm_t = torch.full_like(tm_t, 1.0 / tm_t.shape[-1])
            g_t = torch.ones_like(g_t)
        elif self.target_mode == 'shuffled':
            z_t = z_t.roll(1, dims=0)
            ch_t = ch_t.roll(1, dims=0)
            tm_t = tm_t.roll(1, dims=0)
            g_t = g_t.roll(1, dims=0)
        return z_t, ch_t, tm_t, g_t

    def forward(
        self,
        student_proj: torch.Tensor,
        student_log_p_ch: torch.Tensor,
        student_log_p_t: torch.Tensor,
        z_tf: torch.Tensor,
        p_ch: torch.Tensor,
        p_t: torch.Tensor,
        gate: torch.Tensor,
        lambda_feat: float,
        lambda_space: float,
        lambda_time: float,
        compute_diagnostics: bool = True,
    ) -> tuple[torch.Tensor, dict]:
        z_t, ch_t, tm_t, g_t = self._prepare_targets(z_tf, p_ch, p_t, gate)
        w_sum = g_t.sum() + 1e-8

        feat_per = 1.0 - F.cosine_similarity(student_proj, z_t, dim=-1)
        loss_feat = (g_t * feat_per).sum() / w_sum

        space_per = F.kl_div(student_log_p_ch, ch_t, reduction='none').sum(dim=-1)
        loss_space = (g_t * space_per).sum() / w_sum

        time_per = F.kl_div(student_log_p_t, tm_t, reduction='none').sum(dim=-1)
        loss_time = (g_t * time_per).sum() / w_sum

        total = None
        if lambda_feat > 0:
            total = lambda_feat * loss_feat
        if lambda_space > 0:
            term = lambda_space * loss_space
            total = term if total is None else total + term
        if lambda_time > 0:
            term = lambda_time * loss_time
            total = term if total is None else total + term
        if total is None:
            total = student_proj.new_zeros(())

        if not compute_diagnostics:
            return total, {}

        with torch.no_grad():
            real_cos = float(F.cosine_similarity(student_proj.detach(), z_tf.detach(), dim=-1).mean().item())
            shuf_cos = float(F.cosine_similarity(student_proj.detach(), z_tf.detach().roll(1, dims=0), dim=-1).mean().item())
            real_space_kl = float(F.kl_div(student_log_p_ch.detach(), p_ch.detach(), reduction='none').sum(-1).mean().item())
            shuf_space_kl = float(F.kl_div(student_log_p_ch.detach(), p_ch.detach().roll(1, dims=0), reduction='none').sum(-1).mean().item())
            real_time_kl = float(F.kl_div(student_log_p_t.detach(), p_t.detach(), reduction='none').sum(-1).mean().item())
            shuf_time_kl = float(F.kl_div(student_log_p_t.detach(), p_t.detach().roll(1, dims=0), reduction='none').sum(-1).mean().item())
            diag = dict(
                loss_feat=float(loss_feat.detach().item()),
                loss_space=float(loss_space.detach().item()),
                loss_time=float(loss_time.detach().item()),
                weighted_align_loss=float(total.detach().item()),
                mean_gate=float(g_t.mean().item()),
                real_feat_cos=real_cos,
                shuffled_feat_cos=shuf_cos,
                real_space_kl=real_space_kl,
                shuffled_space_kl=shuf_space_kl,
                real_time_kl=real_time_kl,
                shuffled_time_kl=shuf_time_kl,
                space_spearman=batch_spearman(student_log_p_ch.detach().exp(), p_ch.detach()),
            )
        return total, diag
