"""Temporal packing + detached shared linear teacher probe for WCC distillation.

Applies ONE identical 3-step transformation to every foundation teacher's final backbone output:
  1. Normalize detached teacher backbone output to `[B, T, D]`:
     - CBraMod:  `[B, C, 4, 200]` -> `[B, 4, C*200]`
     - MIRepNet: `[B, 61, 256]`   -> `[B, 61, 256]`
     - NeuroGPT: `[2*B, 27, 40]`  -> `[B, 54, 40]`
     - LaBraM: final normalized channel-major patch tokens, excluding CLS.
     - Universal Brain: `[B, C*P, emb_dim]` channel-major patch tokens -> `[B, P, C*emb_dim]`.
  2. For T>=4, pad right to `4 * ceil(T / 4)` and pack contiguous windows.
     A one-token ERP backbone retains one valid window without empty bins.
  3. Apply ONE shared `nn.Linear(L_w * D, K)` across all 4 temporal windows -> `[B, K, 4]`.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


def pack_4_windows(seq_btd: torch.Tensor, target_steps: int = 4) -> torch.Tensor:
    """Pack `[B, T, D]` into `[B, target_steps, ceil(T/target_steps) * D]` via right zero-padding."""
    if seq_btd.ndim != 3:
        raise ValueError(f"Expected [B, T, D], got {tuple(seq_btd.shape)}")
    b, t, d = seq_btd.shape
    l_w = math.ceil(t / target_steps)
    pad_t = l_w * target_steps - t
    if pad_t > 0:
        seq_btd = F.pad(seq_btd, (0, 0, 0, pad_t))
    return seq_btd.reshape(b, target_steps, l_w * d)


class UnifiedPack4TeacherProbe(nn.Module):
    """Detached packed shared-linear probe; native MI, ERP/LaBraM, and Universal Brain support."""

    def __init__(
        self,
        teacher: nn.Module,
        architecture: str,
        num_classes: int,
        in_channels: int,
        seed: int,
        target_steps: int = 4,
        seq_tokens: int | None = None,
    ):
        super().__init__()
        self.architecture = architecture
        self.num_classes = int(num_classes)
        self.in_channels = int(in_channels)
        self.target_steps = int(target_steps)
        self.emb_dim = None

        if architecture in ("cbramod", "labram"):
            if self.in_channels < 1:
                raise ValueError("CBraMod requires positive spatial channels")
            win_dim = self.in_channels * 200
            # LaBraM fc_norm sees final channel-major tokens, including CLS,
            # when the native flattened downstream readout is enabled.
            layer = teacher.backbone if architecture == "cbramod" else teacher.fc_norm
        elif architecture == "mirepnet":
            d_tok = int(teacher.clshead.in_features)
            n_tok = 61 if seq_tokens is None else int(seq_tokens)
            win_dim = math.ceil(n_tok / self.target_steps) * d_tok
            layer = teacher.transformer
        elif architecture == "neurogpt":
            n_tok = 54 if seq_tokens is None else int(seq_tokens)
            win_dim = math.ceil(n_tok / self.target_steps) * 40
            layer = teacher.encoder
        elif architecture == "universal_brain":
            if self.in_channels < 1:
                raise ValueError("Universal Brain requires positive spatial channels")
            emb_dim = int(getattr(teacher, "emb_dim", 768))
            n_patches = 8 if seq_tokens is None else int(seq_tokens)
            if n_patches < 1:
                raise ValueError("Universal Brain requires positive temporal patches")
            self.emb_dim = emb_dim
            win_dim = math.ceil(n_patches / self.target_steps) * self.in_channels * emb_dim
            layer = teacher.encoder
        else:
            raise ValueError(f"Unsupported teacher architecture: {architecture!r}")

        self.win_dim = int(win_dim)
        # CPU initialization with fork_rng leaves native CPU and CUDA RNG streams untouched.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            self.readout = nn.Linear(self.win_dim, self.num_classes)

        self._feature = None
        self._handle = layer.register_forward_hook(self._capture)

    def _capture(self, _module, _inputs, output):
        self._feature = output.detach()

    def _to_btd(self, feature: torch.Tensor, batch: int) -> torch.Tensor:
        x = feature.detach()
        if self.architecture == "universal_brain":
            x = x.float()
            if (
                x.ndim != 3
                or x.shape[0] != batch
                or x.shape[-1] != self.emb_dim
                or x.shape[1] % self.in_channels != 0
            ):
                raise ValueError(
                    f"Expected Universal Brain [B,C*P,{self.emb_dim}], got {tuple(x.shape)}"
                )
            patches = x.shape[1] // self.in_channels
            if patches < 1:
                raise ValueError("Universal Brain requires at least one temporal patch")
            return (
                x.reshape(batch, self.in_channels, patches, self.emb_dim)
                .permute(0, 2, 1, 3)
                .reshape(batch, patches, -1)
            )
        if self.architecture == "labram":
            if x.ndim != 3 or x.shape[0] != batch or x.shape[-1] != 200:
                raise ValueError(f"Expected LaBraM final [B,1+C*P,200], got {tuple(x.shape)}")
            patches = (x.shape[1] - 1) // self.in_channels
            if patches not in (1, self.target_steps) or x.shape[1] != 1 + self.in_channels * patches:
                raise ValueError("LaBraM requires CLS plus C*{1,4} patch tokens")
            return x[:, 1:].reshape(batch, self.in_channels, patches, 200).permute(0, 2, 1, 3).reshape(batch, patches, -1)
        if self.architecture == "cbramod":
            if x.ndim != 4 or x.shape[0] != batch or x.shape[2] not in (1, self.target_steps) or x.shape[3] != 200:
                raise ValueError(f"Expected CBraMod [B,C,{self.target_steps},200], got {tuple(x.shape)}")
            return x.permute(0, 2, 1, 3).reshape(batch, x.shape[2], -1)
        if self.architecture == "mirepnet":
            if x.ndim != 3 or x.shape[0] != batch:
                raise ValueError(f"Expected MIRepNet [B,T,D], got {tuple(x.shape)}")
            return x
        if x.ndim != 3 or x.shape[0] not in (batch, batch * 2) or x.shape[2] != 40:
            raise ValueError(f"Expected NeuroGPT [2*B,27,40], got {tuple(x.shape)}")
        return x.reshape(batch, x.shape[0] // batch, x.shape[1], x.shape[2]).flatten(1, 2)

    def take(self, batch: int) -> tuple[torch.Tensor, torch.Tensor]:
        feature, self._feature = self._feature, None
        if feature is None:
            raise ValueError("UnifiedPack4TeacherProbe missing captured teacher feature")
        seq = self._to_btd(feature, batch)
        # A single physical temporal token is one valid window. In particular,
        # P300 must never acquire three empty, bias-only teacher windows.
        packed = seq if seq.shape[1] == 1 else pack_4_windows(seq, self.target_steps)
        maps = self.readout(packed).transpose(1, 2)  # [B, K, 4]
        return maps.mean(dim=-1), maps

    def close(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self._feature = None
