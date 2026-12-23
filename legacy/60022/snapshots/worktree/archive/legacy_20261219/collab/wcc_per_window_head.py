"""Per-window independent 4-window WCC heads with exact zero-overhead folding.

Eliminates forced cross-window weight sharing (W_0 = W_1 = W_2 = W_3):
  - Teacher (`PerWindowPack4TeacherProbe`): packs detached teacher backbone tokens
    `[B, T, D]` into 4 chronological windows `[B, 4, L_w * D]` and applies 4
    INDEPENDENT linear readouts `W_0, W_1, W_2, W_3` -> `[B, K, 4]`.
    Its trial logit `maps.mean(-1)` has the exact same expressive power as the
    teacher's native flattened linear classifier (no SSVEP phase cancellation or
    P300 ERP peak dilution).
  - Student (`PerWindowStudentHead`):
    * `mode="pack"` (recommended): partitions student temporal steps `0..T-1` into
      4 contiguous chronological windows WITHOUT temporal averaging and applies 4
      independent block linear readouts -> `[B, K, 4]`. For ADFCNN, partitions each
      of its two spatial branches (`L1`, `L2`) independently into 4 contiguous windows
      so branch 1 and branch 2 stay strictly aligned to the same 4 time quarters.
    * `mode="pool"`: averages within each of the 4 windows (`adaptive_avg_pool1d`
      or branch-aligned interval overlap for ADFCNN) and applies 4 independent
      linear readouts `W_0..W_3` -> `[B, K, 4]`.
  - Folding (`fold_per_window_student`): algebraically folds `(1 - alpha) * main +
    alpha * aux` directly into the native classifier (`IFNet.fc`, `EEGNet.fc1`,
    `ADFCNN.classifier[0]`) with 0 extra parameters, 0 extra inference FLOPs, and
    0 hooks.
"""
from __future__ import annotations

import copy
import math
import torch
from torch import nn
from torch.nn import functional as F

from collab.all45_nocam_vs_kd import classifier
from collab.unified_pack4_probe import pack_4_windows


def _contiguous_slices(length: int, target_steps: int = 4) -> list[tuple[int, int]]:
    """Disjoint exhaustive chronological partition of [0, length) into target_steps bins."""
    if length < target_steps:
        raise ValueError(f"Need length >= {target_steps} for contiguous partition, got {length}")
    edges = [int(round(w * length / target_steps)) for w in range(target_steps + 1)]
    edges[0], edges[-1] = 0, length
    for w in range(1, target_steps):
        if edges[w] <= edges[w - 1]:
            edges[w] = edges[w - 1] + 1
    for w in range(target_steps - 1, 0, -1):
        if edges[w] >= edges[w + 1]:
            edges[w] = edges[w + 1] - 1
    return [(edges[w], edges[w + 1]) for w in range(target_steps)]


def _pool_matrix(length: int, target_steps: int = 4) -> torch.Tensor:
    """Exact [target_steps, length] linear matrix matching F.adaptive_avg_pool1d."""
    eye = torch.eye(length, dtype=torch.float32).unsqueeze(0)
    return F.adaptive_avg_pool1d(eye, target_steps)[0].transpose(0, 1).contiguous()


def _adfcnn_branch_lengths(model: nn.Module, samples: int) -> tuple[int, int]:
    lengths = []
    for idx in (1, 2):
        branch = getattr(model.backbone, f"spatial_{idx}")
        pools = [m for m in branch.modules() if isinstance(m, nn.AvgPool2d)]
        if len(pools) != 1:
            raise ValueError("ADFCNN branch must have exactly one AvgPool2d")
        pool = pools[0]
        k = pool.kernel_size[-1] if isinstance(pool.kernel_size, (tuple, list)) else pool.kernel_size
        s = pool.stride[-1] if isinstance(pool.stride, (tuple, list)) else pool.stride
        lengths.append((samples - k) // s + 1)
    if sum(lengths) != model.time_out:
        raise ValueError(f"ADFCNN branch sum {sum(lengths)} != time_out {model.time_out}")
    return lengths[0], lengths[1]


class PerWindowPack4TeacherProbe(nn.Module):
    """Detached 4-window teacher probe with 4 INDEPENDENT linear readouts W_0..W_3."""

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
                raise ValueError(f"{architecture} requires positive spatial channels")
            n_tok = self.target_steps if seq_tokens is None else int(seq_tokens)
            win_dim = math.ceil(n_tok / self.target_steps) * self.in_channels * 200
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
            self.emb_dim = emb_dim
            win_dim = math.ceil(n_patches / self.target_steps) * self.in_channels * emb_dim
            layer = teacher.encoder
        else:
            raise ValueError(f"Unsupported teacher architecture: {architecture!r}")

        self.win_dim = int(win_dim)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            self.readouts = nn.ModuleList(
                [nn.Linear(self.win_dim, self.num_classes) for _ in range(self.target_steps)]
            )

        self._feature = None
        self._handle = layer.register_forward_hook(self._capture)

    def _capture(self, _module, _inputs, output):
        self._feature = output.detach()

    def _to_btd(self, feature: torch.Tensor, batch: int) -> torch.Tensor:
        x = feature.detach()
        if self.architecture == "universal_brain":
            x = x.float()
            patches = x.shape[1] // self.in_channels
            return x.reshape(batch, self.in_channels, patches, self.emb_dim).permute(0, 2, 1, 3).reshape(batch, patches, -1)
        if self.architecture == "labram":
            if x.ndim != 3 or x.shape[0] != batch or x.shape[-1] != 200:
                raise ValueError(f"Expected LaBraM [B,1+C*P,200], got {tuple(x.shape)}")
            patches = (x.shape[1] - 1) // self.in_channels
            if patches < 1 or x.shape[1] != 1 + self.in_channels * patches:
                raise ValueError(f"LaBraM invalid token count {tuple(x.shape)} for C={self.in_channels}")
            return x[:, 1:].reshape(batch, self.in_channels, patches, 200).permute(0, 2, 1, 3).reshape(batch, patches, -1)
        if self.architecture == "cbramod":
            if x.ndim != 4 or x.shape[0] != batch or x.shape[3] != 200:
                raise ValueError(f"Expected CBraMod [B,C,P,200], got {tuple(x.shape)}")
            return x.permute(0, 2, 1, 3).reshape(batch, x.shape[2], -1)
        if self.architecture == "mirepnet":
            if x.ndim != 3 or x.shape[0] != batch:
                raise ValueError(f"Expected MIRepNet [B,T,D], got {tuple(x.shape)}")
            return x
        if x.ndim != 3 or x.shape[0] not in (batch, batch * 2) or x.shape[2] != 40:
            raise ValueError(f"Expected NeuroGPT [chunks*B,T,40], got {tuple(x.shape)}")
        return x.reshape(batch, x.shape[0] // batch, x.shape[1], x.shape[2]).flatten(1, 2)

    def take(self, batch: int) -> tuple[torch.Tensor, torch.Tensor]:
        feature, self._feature = self._feature, None
        if feature is None:
            raise ValueError("PerWindowPack4TeacherProbe missing captured teacher feature")
        seq = self._to_btd(feature, batch)
        if seq.shape[1] < self.target_steps:
            raise ValueError(
                f"Expected at least {self.target_steps} temporal tokens for {self.architecture}, got {seq.shape[1]}"
            )
        packed = pack_4_windows(seq, self.target_steps)  # [B, target_steps, win_dim]
        cols = [self.readouts[w](packed[:, w, :]) for w in range(self.target_steps)]
        maps = torch.stack(cols, dim=-1)  # [B, K, target_steps]
        return maps.mean(dim=-1), maps

    def close(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self._feature = None


class PerWindowStudentHead(nn.Module):
    """Per-window independent 4-window student receiver (`pack` or `pool`), exactly foldable."""

    def __init__(
        self,
        model: nn.Module,
        architecture: str,
        num_classes: int,
        seed: int,
        input_samples: int,
        mode: str = "pack",
        target_steps: int = 4,
    ):
        super().__init__()
        if architecture not in ("ifnet", "eegnet", "adfcnn"):
            raise ValueError(f"Unsupported student architecture: {architecture!r}")
        if mode not in ("pack", "pool"):
            raise ValueError(f"Unsupported mode: {mode!r}")

        self.architecture = architecture
        self.num_classes = int(num_classes)
        self.input_samples = int(input_samples)
        self.mode = mode
        self.target_steps = int(target_steps)

        native = classifier(model, architecture)
        if architecture == "adfcnn":
            self.feat_dim = int(native.in_channels)
            self.time_steps = int(native.kernel_size[1])
            self.branch_lengths = _adfcnn_branch_lengths(model, self.input_samples)
        else:
            if architecture == "ifnet":
                self.feat_dim = int(model.stem.out_planes)
                hook_mod = model.stem
            else:
                self.feat_dim = 16
                hook_mod = model.pooling3
            if native.in_features % self.feat_dim != 0:
                raise ValueError("Incompatible native linear in_features and feature channels")
            self.time_steps = int(native.in_features // self.feat_dim)
            self.branch_lengths = None

        # Precompute exact per-window extraction geometry so forward and folding agree bit-for-bit.
        self._window_slices: list[list[tuple[int, int]]] = []
        self._pool_mat: torch.Tensor | None = None

        if mode == "pack":
            if architecture == "adfcnn":
                l1, l2 = self.branch_lengths
                if l1 >= target_steps and l2 >= target_steps:
                    s1 = _contiguous_slices(l1, target_steps)
                    s2 = [(a + l1, b + l1) for a, b in _contiguous_slices(l2, target_steps)]
                    self._window_slices = [[s1[w], s2[w]] for w in range(target_steps)]
                else:
                    # Fallback to exact branch-aligned interval pool when a short ERP branch has < 4 steps.
                    self.mode = "pool"
            else:
                if self.time_steps >= target_steps:
                    s = _contiguous_slices(self.time_steps, target_steps)
                    self._window_slices = [[s[w]] for w in range(target_steps)]
                else:
                    self.mode = "pool"

        if self.mode == "pool":
            if architecture == "adfcnn":
                l1, l2 = self.branch_lengths
                m1 = _pool_matrix(l1, target_steps)
                m2 = _pool_matrix(l2, target_steps)
                mat = 0.5 * torch.cat([m1, m2], dim=1)  # [4, L1+L2], each row sums to 1
            else:
                mat = _pool_matrix(self.time_steps, target_steps)  # [4, T]
            self.register_buffer("pool_mat", mat)
            win_dims = [self.feat_dim] * target_steps
        else:
            self.register_buffer("pool_mat", None)
            win_dims = [
                self.feat_dim * sum(b - a for a, b in spans) for spans in self._window_slices
            ]

        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            self.readouts = nn.ModuleList(
                [nn.Linear(wd, self.num_classes) for wd in win_dims]
            )

        self._feature = None
        if architecture == "adfcnn":
            self._handle = native.register_forward_pre_hook(self._capture_pre)
        else:
            self._handle = hook_mod.register_forward_hook(self._capture_post)

    def _capture_post(self, _module, _inputs, output):
        self._feature = output

    def _capture_pre(self, _module, inputs):
        self._feature = inputs[0]

    def _to_bdt(self, value: torch.Tensor, batch: int) -> torch.Tensor:
        if self.architecture in ("eegnet", "adfcnn"):
            if value.ndim != 4 or value.shape[2] != 1:
                raise ValueError(f"Expected [B,D,1,T] for {self.architecture}, got {tuple(value.shape)}")
            value = value.squeeze(2)
        if value.ndim != 3 or value.shape != (batch, self.feat_dim, self.time_steps):
            raise ValueError(
                f"Expected [{batch},{self.feat_dim},{self.time_steps}], got {tuple(value.shape)}"
            )
        return value

    def take(self, batch: int) -> tuple[torch.Tensor, torch.Tensor]:
        raw, self._feature = self._feature, None
        if raw is None:
            raise ValueError("PerWindowStudentHead missing captured feature")
        feat = self._to_bdt(raw, batch)  # [B, D, T]
        cols = []
        if self.mode == "pack":
            for w, spans in enumerate(self._window_slices):
                parts = [feat[:, :, a:b] for a, b in spans]
                block = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]  # [B, D, L_w]
                cols.append(self.readouts[w](block.reshape(batch, -1)))
        else:
            pooled = torch.einsum("bdt,wt->bdw", feat, self.pool_mat)  # [B, D, 4]
            for w in range(self.target_steps):
                cols.append(self.readouts[w](pooled[:, :, w]))
        maps = torch.stack(cols, dim=-1)  # [B, K, 4]
        return maps.mean(dim=-1), maps

    def effective_dense_weights(self, dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Return exact equivalent [K, D, T] weight and [K] bias for `maps.mean(-1)`."""
        k, d, t = self.num_classes, self.feat_dim, self.time_steps
        w_eff = torch.zeros(k, d, t, dtype=dtype, device=device)
        b_eff = torch.zeros(k, dtype=dtype, device=device)
        scale = 1.0 / float(self.target_steps)
        if self.mode == "pack":
            for w, spans in enumerate(self._window_slices):
                lin = self.readouts[w]
                lw = sum(b - a for a, b in spans)
                w_blk = lin.weight.detach().to(device=device, dtype=dtype).reshape(k, d, lw)
                offset = 0
                for a, b in spans:
                    span_len = b - a
                    w_eff[:, :, a:b] += scale * w_blk[:, :, offset : offset + span_len]
                    offset += span_len
                if lin.bias is not None:
                    b_eff += scale * lin.bias.detach().to(device=device, dtype=dtype)
        else:
            pmat = self.pool_mat.to(device=device, dtype=dtype)  # [4, T]
            for w in range(self.target_steps):
                lin = self.readouts[w]
                w_w = lin.weight.detach().to(device=device, dtype=dtype)  # [K, D]
                w_eff += scale * w_w.unsqueeze(-1) * pmat[w].view(1, 1, t)
                if lin.bias is not None:
                    b_eff += scale * lin.bias.detach().to(device=device, dtype=dtype)
        return w_eff, b_eff

    def close(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self._feature = None


def fold_per_window_student(
    model: nn.Module,
    head: PerWindowStudentHead,
    architecture: str,
    alpha: float = 0.5,
) -> nn.Module:
    """Fold `(1-alpha) * native + alpha * PerWindowStudentHead` with zero inference overhead."""
    if architecture not in ("ifnet", "eegnet", "adfcnn"):
        raise ValueError(f"Unsupported student architecture: {architecture!r}")
    if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be finite in [0, 1]")
    if any(m.training for m in model.modules()):
        raise ValueError("Folding requires model.eval()")
    if head.architecture != architecture:
        raise ValueError("Head architecture mismatch")

    merged = copy.deepcopy(model, {id(head): head})
    for module in merged.modules():
        module._forward_hooks.clear()
        module._forward_pre_hooks.clear()
        module._backward_hooks.clear()

    native = classifier(model, architecture)
    target = classifier(merged, architecture)
    k, d, t = head.num_classes, head.feat_dim, head.time_steps

    with torch.no_grad():
        w_eff, b_eff = head.effective_dense_weights(dtype=native.weight.dtype, device=native.weight.device)
        if architecture == "adfcnn":
            target.weight.copy_((1.0 - alpha) * native.weight.detach() + alpha * w_eff.unsqueeze(2))
            if target.bias is not None:
                target.bias.copy_((1.0 - alpha) * native.bias.detach() + alpha * b_eff)
        else:
            w_nat = native.weight.detach()
            if architecture == "ifnet":
                w_nat = torch.renorm(w_nat, p=2, dim=0, maxnorm=native.max_norm)
                target.max_norm = float("inf")
            w_merged = (1.0 - alpha) * w_nat.reshape(k, d, t) + alpha * w_eff
            target.weight.copy_(w_merged.reshape(k, d * t))
            if target.bias is not None:
                target.bias.copy_((1.0 - alpha) * native.bias.detach() + alpha * b_eff)
    return merged.eval()
