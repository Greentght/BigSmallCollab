"""Literal reproduction of ku-milab/TASTEFUL (CIKM 2025) for CBraMod.

Faithfully matches ``model/CBraMod/CBraMod_TASTEFUL.py``:
- Frozen pretrained CBraMod backbone; ``x_resi`` captured via ``norm2`` pre-hook.
- ``prompt_embeddings`` initialized to zeros ``[1, 5, d_q]``.
- ``CrossAttention`` with QK-Norm and NO ``1/sqrt(head_dim)`` rescaling by default
  (matching upstream lines 200-208; ``use_scale=True`` available for ablation).
- Periodic learnable channel ``pos_embed`` every 4 layers (``i % 4 == 0``),
  initialized with ``trunc_normal_(std=0.02)``.
- ``LayerScale`` ``gamma_1 = 0.1 * ones(d_q)``, no FFN, no final LayerNorm
  (``norm=None``), ``MeanPool`` over prompts -> ``Linear(d_q, out_dim)``.
- Upstream ``_weights_init`` (``kaiming_normal_(mode='fan_out', nonlinearity='relu')``
  on all ``nn.Linear`` layers) applied across TaKF and ``proj_out``.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import nn

from collab.tasteful_align import CBraModLayerCapture, extract_tasteful_saliency


OFFICIAL_CBRAMOD_BUDGETS = (
    dict(budget=0, dim_size=6, heads=3),
    dict(budget=1, dim_size=20, heads=4),
    dict(budget=2, dim_size=40, heads=8),
    dict(budget=3, dim_size=80, heads=8),
    dict(budget=4, dim_size=144, heads=12),
)


def _trunc_normal_(tensor: torch.Tensor, std: float = 0.02) -> torch.Tensor:
    return nn.init.trunc_normal_(tensor, mean=0.0, std=std, a=-std, b=std)


class OfficialCrossAttention(nn.Module):
    def __init__(self, q_dim: int, kv_dim: int, num_heads: int = 8,
                 attn_drop: float = 0.1, proj_drop: float = 0.1,
                 use_scale: bool = False):
        super().__init__()
        if q_dim % num_heads != 0:
            raise ValueError(f'q_dim={q_dim} not divisible by num_heads={num_heads}')
        self.num_heads = int(num_heads)
        self.head_dim = q_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.use_scale = bool(use_scale)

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
        if self.use_scale:
            q = q * self.scale
        attn_weights = (q @ k.transpose(-2, -1)).softmax(dim=-1)
        attn = self.attn_drop(attn_weights)
        out = (attn @ v).transpose(1, 2).reshape(bsz, n_q, -1)
        out = self.proj_drop(self.proj(out))
        return out, attn_weights


class OfficialTaKFBlock(nn.Module):
    def __init__(self, q_dim: int, kv_dim: int, num_heads: int, in_channels: int,
                 init_values: float = 0.1, dropout: float = 0.1,
                 pos_ture: bool = False, use_scale: bool = False):
        super().__init__()
        self.norm_q = nn.LayerNorm(q_dim)
        self.norm_kv = nn.LayerNorm(kv_dim)
        self.attn = OfficialCrossAttention(
            q_dim=q_dim, kv_dim=kv_dim, num_heads=num_heads,
            attn_drop=dropout, proj_drop=dropout, use_scale=use_scale,
        )
        self.gamma_1 = nn.Parameter(init_values * torch.ones(q_dim), requires_grad=True)
        self.pos_ture = bool(pos_ture)
        if self.pos_ture:
            self.pos_embed = nn.Parameter(torch.zeros(1, in_channels, kv_dim))
            _trunc_normal_(self.pos_embed, std=0.02)
        else:
            self.register_parameter('pos_embed', None)

    def forward(self, x: torch.Tensor, content_4d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, n_ch, n_win, d_kv = content_4d.shape
        content = content_4d.reshape(bsz, n_ch * n_win, d_kv)
        if self.pos_ture:
            pos = self.pos_embed.unsqueeze(2).expand(bsz, -1, n_win, -1).reshape(bsz, n_ch * n_win, d_kv)
            content = content + pos
        delta, attn_w = self.attn(self.norm_q(x), self.norm_kv(content))
        x = x + self.gamma_1 * delta
        return x, attn_w.reshape(bsz, self.attn.num_heads, x.shape[1], n_ch, n_win)


def _official_weights_init(m: nn.Module) -> None:
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')


class OfficialCBraModTASTEFUL(nn.Module):
    """Exact CBraMod_TASTEFUL side module matching ku-milab/TASTEFUL."""

    def __init__(self, out_dim: int, in_channels: int, dim_size: int = 40,
                 heads: int = 8, num_prompts: int = 5, depth: int = 12,
                 d_model: int = 200, init_values: float = 0.1, dropout: float = 0.1,
                 use_scale: bool = False):
        super().__init__()
        self.depth = int(depth)
        self.dim_size = int(dim_size)
        self.num_prompts = int(num_prompts)
        self.prompt_embeddings = nn.Parameter(torch.zeros(1, num_prompts, dim_size))
        self.TaKF = nn.ModuleList([
            OfficialTaKFBlock(
                q_dim=dim_size, kv_dim=d_model, num_heads=heads,
                in_channels=in_channels, init_values=init_values,
                dropout=dropout, pos_ture=(i % 4 == 0), use_scale=use_scale,
            )
            for i in range(depth)
        ])
        self.proj_out = nn.Sequential(nn.Linear(dim_size, out_dim))
        # Matches CBraMod.__init__: rescale then self.apply(_weights_init)
        for layer_id, layer in enumerate(self.TaKF, start=1):
            layer.attn.proj.weight.data.div_(math.sqrt(2.0 * layer_id))
        self.apply(_official_weights_init)

    def forward(self, layer_features: Sequence[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if len(layer_features) != self.depth:
            raise ValueError(f'Expected {self.depth} layers, got {len(layer_features)}')
        bsz = layer_features[0].shape[0]
        output_takf = self.prompt_embeddings.expand(bsz, -1, -1)
        attn_layers = []
        for blk, feat in zip(self.TaKF, layer_features):
            output_takf, attn_w = blk(output_takf, feat.detach())
            attn_layers.append(attn_w)
        z_tf = output_takf.mean(dim=1)
        logits = self.proj_out(z_tf)
        attn_maps = torch.stack(attn_layers, dim=0)  # [L, B, H, K, C, 4]
        return logits, z_tf, attn_maps


__all__ = [
    'OFFICIAL_CBRAMOD_BUDGETS',
    'OfficialCrossAttention',
    'OfficialTaKFBlock',
    'OfficialCBraModTASTEFUL',
    'CBraModLayerCapture',
    'extract_tasteful_saliency',
]
