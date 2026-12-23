"""Unit tests for DetachedBlockKxTProbe across MIRepNet, CBraMod, and NeuroGPT."""
from __future__ import annotations

import torch

from diagnostics.wcc_best_block_kxt_experiment import DetachedBlockKxTProbe


def test_detached_block_kxt_probe_shapes_and_detach() -> None:
    torch.manual_seed(0)
    # 1. MIRepNet [B, 61, 256]
    x_mi = torch.randn(4, 61, 256, requires_grad=True)
    for mode in ("shared_1x1", "win_concat"):
        pr = DetachedBlockKxTProbe("mirepnet", mode, num_classes=2, seed=11)
        logits, maps4 = pr(x_mi, batch_size=4)
        assert tuple(logits.shape) == (4, 2)
        assert tuple(maps4.shape) == (4, 2, 4)
        logits.sum().backward()
        assert x_mi.grad is None

    # 2. CBraMod [B, 22, 4, 200]
    x_cb = torch.randn(4, 22, 4, 200, requires_grad=True)
    for mode in ("shared_1x1", "win_concat"):
        pr = DetachedBlockKxTProbe("cbramod", mode, num_classes=2, seed=22, in_channels=22)
        logits, maps4 = pr(x_cb, batch_size=4)
        assert tuple(logits.shape) == (4, 2)
        assert tuple(maps4.shape) == (4, 2, 4)
        logits.sum().backward()
        assert x_cb.grad is None

    # 3. NeuroGPT [2*B, 27, 40] -> 54 tokens split into 4 contiguous windows (14+14+13+13=54)
    x_ng = torch.randn(8, 27, 40, requires_grad=True)
    for mode in ("shared_1x1", "win_concat"):
        pr = DetachedBlockKxTProbe("neurogpt", mode, num_classes=2, seed=33)
        logits, maps4 = pr(x_ng, batch_size=4)
        assert tuple(logits.shape) == (4, 2)
        assert tuple(maps4.shape) == (4, 2, 4)
        logits.sum().backward()
        assert x_ng.grad is None
