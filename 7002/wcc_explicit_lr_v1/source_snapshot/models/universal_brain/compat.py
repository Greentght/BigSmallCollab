"""Torch 2.6 fallback for the released, noncausal/no-RoPE Titan EEG encoder.

neuraltrain 0.5.0 requires torch>=2.10 and torchtitan>=0.2.2,<0.3. The
provided environment lacks both varlen_attn and torchtitan. This narrow build
override implements the same Llama3 blocks and the upstream CPU SDPA path;
the official encoder loader still validates and loads every encoder tensor.
No site-packages, upstream files or persistent module imports are patched.

Reference: torchtitan 0.2.2 llama3/model/{model,args}.py and installed
neuraltrain/models/_titan.py. Restricted to pos_embed='none', causal=False.
"""
from contextlib import contextmanager
import importlib.util

import torch
from torch import nn
from torch.nn import functional as F


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.head_dim = dim // heads
        for name in ('wq', 'wk', 'wv', 'wo'):
            setattr(self, name, nn.Linear(dim, dim, bias=False))

    def forward(self, x):
        q, k, v = (layer(x).unflatten(-1, (-1, self.head_dim)).transpose(1, 2)
                   for layer in (self.wq, self.wk, self.wv))
        output = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        return self.wo(output.transpose(1, 2).flatten(-2))


class FeedForward(nn.Module):
    def __init__(self, dim):
        super().__init__()
        hidden = 256 * ((int(2 * (4 * dim) / 3) + 255) // 256)
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.attention = Attention(dim, heads)
        self.feed_forward = FeedForward(dim)
        self.attention_norm = nn.RMSNorm(dim, eps=1e-5)
        self.ffn_norm = nn.RMSNorm(dim, eps=1e-5)

    def forward(self, x):
        h = x + self.attention(self.attention_norm(x))
        return h + self.feed_forward(self.ffn_norm(h))


class CompatibleTitan(nn.Module):
    def __init__(self, config, dim):
        super().__init__()
        if config.causal or config.pos_embed != 'none' or dim % config.heads:
            raise ValueError('Torch 2.6 compatibility supports only noncausal no-position Titan')
        self.layers = nn.ModuleDict({str(i): Block(dim, config.heads) for i in range(config.depth)})
        self.norm = nn.RMSNorm(dim, eps=1e-5)

    def forward(self, x, mask=None):
        if mask is None or bool(mask.all()):
            tokens = x
            for block in self.layers.values():
                tokens = block(tokens)
            return self.norm(tokens).to(x.dtype)

        # Same per-sequence SDPA path as neuraltrain._titan on CPU. Selecting valid
        # tokens before attention also ensures zero tokens cannot alter real ones.
        outputs = []
        for row, keep in zip(x, mask):
            index = keep.nonzero().squeeze(1)
            if not len(index):
                outputs.append(torch.zeros_like(row))
                continue
            tokens = row.index_select(0, index)[None]
            for block in self.layers.values():
                tokens = block(tokens)
            tokens = self.norm(tokens[0]).to(x.dtype)
            outputs.append(torch.zeros_like(row).index_copy(0, index, tokens))
        return torch.stack(outputs)


def needs_compatibility():
    return (importlib.util.find_spec('torch.nn.attention.varlen') is None
            or importlib.util.find_spec('torchtitan') is None)


@contextmanager
def official_encoder_compatibility():
    from neuraltrain.models.transformer import TitanTransformer
    original = TitanTransformer.build
    needed = needs_compatibility()
    if needed:
        TitanTransformer.build = lambda self, dim: CompatibleTitan(self, dim)
    try:
        yield 'torch26_sdpa_compatible_titan' if needed else 'upstream_titan'
    finally:
        TitanTransformer.build = original
