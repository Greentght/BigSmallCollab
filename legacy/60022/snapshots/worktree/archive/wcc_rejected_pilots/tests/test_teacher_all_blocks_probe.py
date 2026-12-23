"""Unit tests for all-block detached linear probing across MIRepNet, CBraMod, and NeuroGPT."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from diagnostics.teacher_all_blocks_probe import (
    DetachedAllBlocksProbes,
    infer_probe_dims,
    summarize_head_logits,
)


class _IdentityBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale


class _DummyMIRepNet(nn.Module):
    def __init__(self, tokens: int = 61, dim: int = 256, classes: int = 2):
        super().__init__()
        self.tokens = tokens
        self.dim = dim
        self.proj = nn.Linear(10, dim)
        self.transformer = nn.ModuleList([_IdentityBlock(dim) for _ in range(6)])
        self.clshead = nn.Linear(dim, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 10] -> expand to [B, T, D]
        h = self.proj(x).unsqueeze(1).expand(-1, self.tokens, -1)
        for blk in self.transformer:
            h = blk(h)
        return self.clshead(h.mean(dim=1))


class _DummyCBraModEncoder(nn.Module):
    def __init__(self, dim: int = 200):
        super().__init__()
        self.layers = nn.ModuleList([_IdentityBlock(dim) for _ in range(12)])


class _DummyCBraModBackbone(nn.Module):
    def __init__(self, dim: int = 200):
        super().__init__()
        self.encoder = _DummyCBraModEncoder(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for blk in self.encoder.layers:
            h = blk(h)
        return h


class _DummyCBraMod(nn.Module):
    def __init__(self, channels: int = 22, patches: int = 4, dim: int = 200, classes: int = 2):
        super().__init__()
        self.backbone = _DummyCBraModBackbone(dim)
        self.head = nn.Linear(channels * patches * dim, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.backbone(x)
        return self.head(h.reshape(x.shape[0], -1))


class _DummyNeuroGPTEncoder(nn.Module):
    def __init__(self, dim: int = 40):
        super().__init__()
        self.transformer = nn.ModuleList([_IdentityBlock(dim) for _ in range(6)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for blk in self.transformer:
            h = blk(h)
        return h


class _DummyNeuroGPT(nn.Module):
    def __init__(self, tokens_per_chunk: int = 27, dim: int = 40, classes: int = 2):
        super().__init__()
        self.tokens_per_chunk = tokens_per_chunk
        self.dim = dim
        self.in_proj = nn.Linear(16, dim)
        self.encoder = _DummyNeuroGPTEncoder(dim)
        self.head = nn.Linear(2 * tokens_per_chunk * dim, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 2, T_chunk, 16] -> chunks [2*B, T_chunk, D]
        b = x.shape[0]
        chunks = self.in_proj(x).reshape(b * 2, self.tokens_per_chunk, self.dim)
        enc = self.encoder(chunks)
        flat = enc.reshape(b, 2 * self.tokens_per_chunk * self.dim)
        return self.head(flat)


def test_probe_init_preserves_cpu_rng_and_counts():
    model = _DummyCBraMod()
    torch.manual_seed(12345)
    before_state = torch.get_rng_state()
    probes = DetachedAllBlocksProbes(
        teacher=model,
        architecture='cbramod',
        num_classes=2,
        gap_dim=200,
        flat_dim=22 * 4 * 200,
        base_seed=666,
    )
    after_state = torch.get_rng_state()
    assert torch.equal(before_state, after_state), 'Probe initialization must not mutate global CPU RNG'
    assert probes.num_blocks == 12
    assert len(probes.gap_heads) == 12
    assert len(probes.flat_heads) == 12
    probes.close()


def test_all_three_architectures_shapes_and_zero_backbone_grad_leakage():
    # 1. MIRepNet (6 blocks)
    mi = _DummyMIRepNet(tokens=61, dim=256, classes=2)
    g_dim, f_dim = infer_probe_dims('mirepnet', torch.zeros(4, 1, 45, 1000))
    assert (g_dim, f_dim) == (256, 61 * 256)
    p_mi = DetachedAllBlocksProbes(mi, 'mirepnet', 2, g_dim, f_dim, 666)
    x_mi = torch.randn(4, 10)
    y = torch.tensor([0, 1, 0, 1])
    _ = mi(x_mi)
    g_out, f_out = p_mi.take_logits(4)
    assert len(g_out) == 6 and len(f_out) == 6
    assert all(t.shape == (4, 2) for t in g_out + f_out)
    loss = sum(F.cross_entropy(t, y) for t in g_out + f_out)
    loss.backward()
    assert all(param.grad is None for param in mi.parameters()), 'Probe backward leaked gradient into MIRepNet!'
    p_mi.close()

    # 2. CBraMod (12 blocks)
    cb = _DummyCBraMod(channels=22, patches=4, dim=200, classes=2)
    g_dim, f_dim = infer_probe_dims('cbramod', torch.zeros(3, 22, 4, 200))
    assert (g_dim, f_dim) == (200, 22 * 4 * 200)
    p_cb = DetachedAllBlocksProbes(cb, 'cbramod', 2, g_dim, f_dim, 666)
    x_cb = torch.randn(3, 22, 4, 200, requires_grad=True)
    _ = cb(x_cb)
    g_out, f_out = p_cb.take_logits(3)
    assert len(g_out) == 12 and len(f_out) == 12
    assert all(t.shape == (3, 2) for t in g_out + f_out)
    loss_cb = sum(F.cross_entropy(t, y[:3]) for t in g_out + f_out)
    loss_cb.backward()
    assert all(param.grad is None for param in cb.parameters()), 'Probe backward leaked gradient into CBraMod!'
    p_cb.close()

    # 3. NeuroGPT (6 blocks, 2*B chunks)
    ng = _DummyNeuroGPT(tokens_per_chunk=27, dim=40, classes=2)
    g_dim, f_dim = infer_probe_dims('neurogpt', torch.zeros(5, 22, 1000))
    assert (g_dim, f_dim) == (40, 54 * 40)
    p_ng = DetachedAllBlocksProbes(ng, 'neurogpt', 2, g_dim, f_dim, 666)
    x_ng = torch.randn(5, 2, 27, 16)
    _ = ng(x_ng)
    g_out, f_out = p_ng.take_logits(5)
    assert len(g_out) == 6 and len(f_out) == 6
    assert all(t.shape == (5, 2) for t in g_out + f_out)
    loss_ng = sum(F.cross_entropy(t, torch.tensor([0, 1, 0, 1, 0])) for t in g_out + f_out)
    loss_ng.backward()
    assert all(param.grad is None for param in ng.parameters()), 'Probe backward leaked gradient into NeuroGPT!'
    p_ng.close()


def test_independent_per_head_grad_clipping():
    mi = _DummyMIRepNet(tokens=61, dim=256, classes=2)
    probes = DetachedAllBlocksProbes(mi, 'mirepnet', 2, 256, 61 * 256, 666)
    for idx, head in enumerate(probes.gap_heads):
        head.weight.grad = torch.full_like(head.weight, 10.0 * (idx + 1))
        head.bias.grad = torch.zeros_like(head.bias)
    for idx, head in enumerate(probes.flat_heads):
        head.weight.grad = torch.full_like(head.weight, 100.0 * (idx + 1))
        head.bias.grad = torch.zeros_like(head.bias)
    probes.clip_each_head_grad_norm_(1.0)
    for head in list(probes.gap_heads) + list(probes.flat_heads):
        norm = torch.linalg.vector_norm(
            torch.cat([head.weight.grad.flatten(), head.bias.grad.flatten()])
        )
        assert abs(float(norm) - 1.0) < 1e-4
    probes.close()


def test_summarize_head_logits():
    import numpy as np
    logits = np.array([[2.0, -1.0], [-1.5, 2.5], [0.2, 0.8], [1.0, -0.5]], dtype=np.float32)
    y = np.array([0, 1, 0, 0], dtype=np.int64)
    res = summarize_head_logits(logits, y, logits)
    assert abs(res['accuracy'] - 75.0) < 1e-6
    assert abs(res['agree_with_main_pct'] - 100.0) < 1e-6
