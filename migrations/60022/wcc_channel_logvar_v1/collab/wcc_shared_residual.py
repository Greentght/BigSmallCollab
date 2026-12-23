"""Shared base plus zero-initialized per-window residual WCC heads.

Student heads observe the same native pre-classifier features as the existing
4-window heads. Their temporal-average output is a linear function of those
features and can therefore be folded into the native readout without adding
inference parameters, operations, or hooks.
"""
from __future__ import annotations

import copy
import math

import torch
from torch import nn

from collab.all45_nocam_vs_kd import classifier
from collab.unified_pack4_probe import pack_4_windows


def _contiguous_slices(length: int, target_steps: int) -> list[tuple[int, int]]:
    if length < target_steps:
        raise ValueError(f"Need at least {target_steps} positions, got {length}")
    edges = [round(i * length / target_steps) for i in range(target_steps + 1)]
    edges[0], edges[-1] = 0, length
    for i in range(1, target_steps):
        edges[i] = max(edges[i], edges[i - 1] + 1)
    for i in range(target_steps - 1, 0, -1):
        edges[i] = min(edges[i], edges[i + 1] - 1)
    return [(edges[i], edges[i + 1]) for i in range(target_steps)]


def _branch_lengths(model: nn.Module, samples: int) -> tuple[int, int]:
    result = []
    for idx in (1, 2):
        branch = getattr(model.backbone, f"spatial_{idx}")
        pools = [module for module in branch.modules() if isinstance(module, nn.AvgPool2d)]
        if len(pools) != 1:
            raise ValueError("ADFCNN branches must each contain one temporal AvgPool2d")
        pool = pools[0]
        kernel = pool.kernel_size[-1] if isinstance(pool.kernel_size, (tuple, list)) else pool.kernel_size
        stride = pool.stride[-1] if isinstance(pool.stride, (tuple, list)) else pool.stride
        result.append((samples - kernel) // stride + 1)
    lengths = (int(result[0]), int(result[1]))
    if sum(lengths) != int(model.time_out):
        raise ValueError(f"ADFCNN branch lengths {lengths} do not sum to time_out={model.time_out}")
    return lengths


def _student_geometry(model: nn.Module, architecture: str, input_samples: int, target_steps: int):
    native = classifier(model, architecture)
    if architecture == "adfcnn":
        feat_dim = int(native.in_channels)
        branch_lengths = _branch_lengths(model, input_samples)
        spans = [_contiguous_slices(n, target_steps) for n in branch_lengths]
        windows = [[spans[0][w], spans[1][w]] for w in range(target_steps)]
        return feat_dim, sum(branch_lengths), windows, branch_lengths
    if architecture == "ifnet":
        feat_dim = int(model.stem.out_planes)
        hook = model.stem
    elif architecture == "eegnet":
        feat_dim = 16
        hook = model.pooling3
    else:
        raise ValueError(f"Unsupported student architecture {architecture!r}")
    if native.in_features % feat_dim:
        raise ValueError("Native classifier dimensions are incompatible with captured channels")
    steps = int(native.in_features // feat_dim)
    return feat_dim, steps, [[span] for span in _contiguous_slices(steps, target_steps)], hook


def _initialize_linear(in_features: int, out_features: int, seed: int, device=None, dtype=None):
    # Isolate CPU RNG so adding a receiver never moves the model's RNG stream.
    with torch.random.fork_rng(devices=[]):
        # torch.manual_seed also seeds CUDA generators; only seed the CPU
        # generator because this layer is initialized on CPU before .to(device).
        torch.default_generator.manual_seed(int(seed))
        return nn.Linear(in_features, out_features, device=device, dtype=dtype)


class DisjointSharedStudentHead(nn.Module):
    """One shared linear classifier over disjoint chronological window means."""

    def __init__(self, model, architecture, num_classes, seed, input_samples, target_steps=4):
        super().__init__()
        if architecture not in ("ifnet", "eegnet", "adfcnn"):
            raise ValueError(f"Unsupported student architecture {architecture!r}")
        self.architecture = architecture
        self.num_classes = int(num_classes)
        self.target_steps = int(target_steps)
        self.input_samples = int(input_samples)
        self.feat_dim, self.time_steps, self.window_spans, extra = _student_geometry(
            model, architecture, self.input_samples, self.target_steps
        )
        if architecture == "adfcnn":
            self.branch_lengths = extra
            self._handle = classifier(model, architecture).register_forward_pre_hook(self._capture_pre)
        else:
            self.branch_lengths = None
            hook = extra
            self._handle = hook.register_forward_hook(self._capture_post)
        self.shared = _initialize_linear(self.feat_dim, self.num_classes, seed)
        self._feature = None

    def _capture_post(self, _module, _inputs, output):
        self._feature = output

    def _capture_pre(self, _module, inputs):
        self._feature = inputs[0]

    def _take_feature(self, batch):
        feature, self._feature = self._feature, None
        if feature is None:
            raise ValueError("Student head did not capture a native feature")
        if self.architecture in ("eegnet", "adfcnn"):
            if feature.ndim != 4 or feature.shape[2] != 1:
                raise ValueError(f"Expected [B,D,1,T], got {tuple(feature.shape)}")
            feature = feature.squeeze(2)
        if feature.ndim != 3 or feature.shape != (batch, self.feat_dim, self.time_steps):
            raise ValueError(
                f"Expected [{batch},{self.feat_dim},{self.time_steps}], got {tuple(feature.shape)}"
            )
        return feature

    def _window_parts(self, feature, w):
        if self.architecture == "adfcnn":
            l1 = self.branch_lengths[0]
            (a1, b1), (a2, b2) = self.window_spans[w]
            return feature[:, :, a1:b1], feature[:, :, l1 + a2:l1 + b2]
        (start, end), = self.window_spans[w]
        return (feature[:, :, start:end],)

    def take(self, batch):
        feature = self._take_feature(batch)
        outputs = []
        for w in range(self.target_steps):
            parts = self._window_parts(feature, w)
            if self.architecture == "adfcnn":
                shared_input = 0.5 * parts[0].mean(-1) + 0.5 * parts[1].mean(-1)
            else:
                shared_input = parts[0].mean(-1)
            outputs.append(self.shared(shared_input))
        maps = torch.stack(outputs, dim=-1)
        return maps.mean(-1), maps

    def effective_dense_weights(self, dtype, device):
        """Equivalent [K,D,T] weights and bias for the averaged window logits."""
        k, d, t = self.num_classes, self.feat_dim, self.time_steps
        weights = torch.zeros(k, d, t, dtype=dtype, device=device)
        bias = torch.zeros(k, dtype=dtype, device=device)
        ws = self.shared.weight.detach().to(device=device, dtype=dtype)
        bs = self.shared.bias.detach().to(device=device, dtype=dtype)
        scale = 1.0 / self.target_steps
        for spans in self.window_spans:
            if self.architecture == "adfcnn":
                l1 = self.branch_lengths[0]
                for branch_i, (start, end) in enumerate(spans):
                    branch_start = start if branch_i == 0 else l1 + start
                    length = end - start
                    weights[:, :, branch_start:branch_start + length] += (
                        scale * 0.5 * ws.unsqueeze(-1) / length
                    )
            else:
                (start, end), = spans
                weights[:, :, start:end] += scale * ws.unsqueeze(-1) / (end - start)
            bias += scale * bs
        return weights, bias

    def close(self):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self._feature = None


class SharedResidualStudentHead(DisjointSharedStudentHead):
    """Shared window-mean readout plus zero-initialized per-window residuals."""

    def __init__(self, model, architecture, num_classes, seed, input_samples, target_steps=4):
        super().__init__(model, architecture, num_classes, seed, input_samples, target_steps)
        residual_dims = []
        for w in range(self.target_steps):
            parts = self.window_spans[w]
            positions = sum(end - start for start, end in parts)
            residual_dims.append(self.feat_dim * positions)
        self.residuals = nn.ModuleList(
            [_initialize_linear(dim, self.num_classes, seed + 104729 + w) for w, dim in enumerate(residual_dims)]
        )
        with torch.no_grad():
            for layer in self.residuals:
                layer.weight.zero_()
                layer.bias.zero_()

    def take(self, batch):
        feature = self._take_feature(batch)
        outputs = []
        for w in range(self.target_steps):
            parts = self._window_parts(feature, w)
            if self.architecture == "adfcnn":
                shared_input = 0.5 * parts[0].mean(-1) + 0.5 * parts[1].mean(-1)
            else:
                shared_input = parts[0].mean(-1)
            residual_input = torch.cat([part.flatten(1) for part in parts], dim=1)
            outputs.append(self.shared(shared_input) + self.residuals[w](residual_input))
        maps = torch.stack(outputs, dim=-1)
        return maps.mean(-1), maps

    def residual_reg_loss(self):
        return sum(layer.weight.square().sum() for layer in self.residuals)

    def residual_norm_stats(self):
        shared_norm = float(self.shared.weight.detach().norm().cpu())
        per_window = [float(layer.weight.detach().norm().cpu()) for layer in self.residuals]
        residual_norm = math.sqrt(sum(value * value for value in per_window))
        return dict(
            shared_norm=shared_norm,
            residual_norm=residual_norm,
            res_to_shared_ratio=residual_norm / max(shared_norm, torch.finfo(torch.float32).eps),
            per_window_res_norms=per_window,
        )

    def effective_dense_weights(self, dtype, device):
        """Equivalent [K,D,T] weights and bias for ``maps.mean(-1)``."""
        k, d, t = self.num_classes, self.feat_dim, self.time_steps
        weights = torch.zeros(k, d, t, dtype=dtype, device=device)
        bias = torch.zeros(k, dtype=dtype, device=device)
        scale = 1.0 / self.target_steps
        ws = self.shared.weight.detach().to(device=device, dtype=dtype)
        bs = self.shared.bias.detach().to(device=device, dtype=dtype)
        for w in range(self.target_steps):
            spans = self.window_spans[w]
            layer = self.residuals[w]
            offset = 0
            if self.architecture == "adfcnn":
                l1 = self.branch_lengths[0]
                for branch_i, (start, end) in enumerate(spans):
                    length = end - start
                    target_start = start if branch_i == 0 else l1 + start
                    shared_scale = scale * 0.5 / length
                    flat = layer.weight.detach().to(device=device, dtype=dtype)
                    if branch_i == 0:
                        wr = flat[:, :d * (spans[0][1] - spans[0][0])].reshape(k, d, -1)
                    else:
                        first_len = spans[0][1] - spans[0][0]
                        wr = flat[:, d * first_len:].reshape(k, d, -1)
                    weights[:, :, target_start:target_start + length] += shared_scale * ws.unsqueeze(-1)
                    weights[:, :, target_start:target_start + length] += scale * wr
            else:
                (start, end), = spans
                length = end - start
                wr = layer.weight.detach().to(device=device, dtype=dtype).reshape(k, d, length)
                weights[:, :, start:end] += scale * ws.unsqueeze(-1) / length
                weights[:, :, start:end] += scale * wr
            bias += scale * (bs + layer.bias.detach().to(device=device, dtype=dtype))
        return weights, bias


class PooledSharedStudentHead(DisjointSharedStudentHead):
    """Shared readout over adaptive-average-pooled windows (the original Shared-W geometry)."""

    def __init__(self, model, architecture, num_classes, seed, input_samples, target_steps=4):
        super().__init__(model, architecture, num_classes, seed, input_samples, target_steps)
        self.register_buffer("pool_matrix", self._make_pool_matrix(self.time_steps, target_steps))
        if architecture == "adfcnn":
            for index, length in enumerate(self.branch_lengths):
                self.register_buffer(f"branch_pool_matrix_{index}", self._make_pool_matrix(length, target_steps))

    @staticmethod
    def _make_pool_matrix(length, target_steps):
        # Each row exactly reproduces adaptive_avg_pool1d's interval overlaps.
        eye = torch.eye(length, dtype=torch.float32).unsqueeze(0)
        return torch.nn.functional.adaptive_avg_pool1d(eye, target_steps)[0].transpose(0, 1).contiguous()

    def take(self, batch):
        feature = self._take_feature(batch)
        if self.architecture == "adfcnn":
            l1 = self.branch_lengths[0]
            f1, f2 = feature[:, :, :l1], feature[:, :, l1:]
            p1 = torch.einsum("bdt,wt->bdw", f1, self.branch_pool_matrix_0.to(feature))
            p2 = torch.einsum("bdt,wt->bdw", f2, self.branch_pool_matrix_1.to(feature))
            pooled = 0.5 * (p1 + p2)
        else:
            pooled = torch.einsum("bdt,wt->bdw", feature, self.pool_matrix.to(feature))
        maps = self.shared(pooled.transpose(1, 2)).transpose(1, 2)
        return maps.mean(-1), maps

    def effective_dense_weights(self, dtype, device):
        k, d, t = self.num_classes, self.feat_dim, self.time_steps
        weights = torch.zeros(k, d, t, dtype=dtype, device=device)
        bias = self.shared.bias.detach().to(device=device, dtype=dtype)
        scale = 1.0 / self.target_steps
        ws = self.shared.weight.detach().to(device=device, dtype=dtype)
        if self.architecture == "adfcnn":
            l1 = self.branch_lengths[0]
            for w in range(self.target_steps):
                m1 = self.branch_pool_matrix_0[w].to(device=device, dtype=dtype)
                m2 = self.branch_pool_matrix_1[w].to(device=device, dtype=dtype)
                weights[:, :, :l1] += scale * 0.5 * ws.unsqueeze(-1) * m1.view(1, 1, -1)
                weights[:, :, l1:] += scale * 0.5 * ws.unsqueeze(-1) * m2.view(1, 1, -1)
        else:
            matrix = self.pool_matrix.to(device=device, dtype=dtype)
            for w in range(self.target_steps):
                weights += scale * ws.unsqueeze(-1) * matrix[w].view(1, 1, t)
        return weights, bias


def fold_shared_residual_student(model, head, architecture, alpha=0.5):
    """Fold ``(1-alpha)*native + alpha*shared_residual`` into the native readout."""
    if architecture not in ("ifnet", "eegnet", "adfcnn"):
        raise ValueError(f"Unsupported student architecture {architecture!r}")
    if head.architecture != architecture or not 0 <= float(alpha) <= 1 or not math.isfinite(float(alpha)):
        raise ValueError("Matching head and finite alpha in [0,1] required")
    if any(module.training for module in model.modules()):
        raise ValueError("Folding requires model.eval()")
    merged = copy.deepcopy(model)
    for module in merged.modules():
        module._forward_hooks.clear()
        module._forward_pre_hooks.clear()
        module._backward_hooks.clear()
    native = classifier(model, architecture)
    target = classifier(merged, architecture)
    native_weight = native.weight.detach()
    max_norm = getattr(native, "max_norm", None)
    if max_norm is not None and math.isfinite(float(max_norm)):
        native_weight = torch.renorm(native_weight, p=2, dim=0, maxnorm=float(max_norm))
    extra_weight, extra_bias = head.effective_dense_weights(native.weight.dtype, native.weight.device)
    alpha = float(alpha)
    with torch.no_grad():
        if architecture == "adfcnn":
            target.weight.copy_((1 - alpha) * native_weight + alpha * extra_weight.unsqueeze(2))
            if target.bias is not None:
                target.bias.copy_((1 - alpha) * native.bias.detach() + alpha * extra_bias)
        else:
            fused = (1 - alpha) * native_weight.reshape(head.num_classes, head.feat_dim, head.time_steps)
            fused = fused + alpha * extra_weight
            target.weight.copy_(fused.reshape_as(target.weight))
            if target.bias is not None:
                target.bias.copy_((1 - alpha) * native.bias.detach() + alpha * extra_bias)
        if hasattr(target, "max_norm"):
            target.max_norm = float("inf")
    return merged.eval()


class SharedResidualPack4TeacherProbe(nn.Module):
    """Detached teacher probe with a shared flattened readout and residuals.

    Each packed window has width ``L_w * D``. The shared readout and every
    per-window residual use that same flattened representation, so zero
    residuals reproduce ``UnifiedPack4TeacherProbe`` exactly and unconstrained
    residuals span the same functions as ``PerWindowPack4TeacherProbe``.
    """

    def __init__(self, teacher, architecture, num_classes, in_channels, seed,
                 target_steps=4, seq_tokens=None):
        super().__init__()
        if architecture not in ("cbramod", "mirepnet", "neurogpt", "labram"):
            raise ValueError(f"Unsupported teacher architecture {architecture!r}")
        self.architecture = architecture
        self.num_classes = int(num_classes)
        self.in_channels = int(in_channels)
        self.target_steps = int(target_steps)
        self.seq_tokens = seq_tokens
        if architecture == "cbramod":
            self.feature_dim = self.in_channels * 200
            self.window_tokens = 1
            self._layer = teacher.backbone
        elif architecture == "labram":
            self.feature_dim = self.in_channels * 200
            self.window_tokens = 1
            self._layer = teacher.fc_norm
        elif architecture == "mirepnet":
            self.feature_dim = int(teacher.clshead.in_features)
            tokens = int(seq_tokens if seq_tokens is not None else 61)
            self.window_tokens = math.ceil(tokens / self.target_steps)
            self._layer = teacher.transformer
        else:
            self.feature_dim = 40
            tokens = int(seq_tokens if seq_tokens is not None else 54)
            self.window_tokens = math.ceil(tokens / self.target_steps)
            self._layer = teacher.encoder
        self.window_dim = self.feature_dim * self.window_tokens
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(int(seed))
            self.shared = nn.Linear(self.window_dim, self.num_classes)
            self.residuals = nn.ModuleList(
                [nn.Linear(self.window_dim, self.num_classes) for _ in range(self.target_steps)]
            )
        with torch.no_grad():
            for layer in self.residuals:
                layer.weight.zero_()
                layer.bias.zero_()
        self._feature = None
        self._handle = self._layer.register_forward_hook(self._capture)

    def _capture(self, _module, _inputs, output):
        self._feature = output.detach()

    def _to_btd(self, feature, batch):
        x = feature.detach()
        if self.architecture == "cbramod":
            if x.ndim != 4 or x.shape[0] != batch or x.shape[-1] != 200 or x.shape[1] != self.in_channels:
                raise ValueError(f"Expected CBraMod [B,C,P,200], got {tuple(x.shape)}")
            return x.permute(0, 2, 1, 3).reshape(batch, x.shape[2], -1)
        if self.architecture == "labram":
            if x.ndim != 3 or x.shape[0] != batch or x.shape[-1] != 200:
                raise ValueError(f"Expected LaBraM [B,1+C*P,200], got {tuple(x.shape)}")
            tokens = x[:, 1:]
            if tokens.shape[1] % self.in_channels:
                raise ValueError("LaBraM patch token count is not channel divisible")
            p = tokens.shape[1] // self.in_channels
            return tokens.reshape(batch, self.in_channels, p, 200).permute(0, 2, 1, 3).reshape(batch, p, -1)
        if self.architecture == "mirepnet":
            if x.ndim != 3 or x.shape[0] != batch:
                raise ValueError(f"Expected MIRepNet [B,T,D], got {tuple(x.shape)}")
            return x
        if x.ndim != 3 or x.shape[0] not in (batch, batch * 2) or x.shape[-1] != 40:
            raise ValueError(f"Expected NeuroGPT [chunks*B,T,40], got {tuple(x.shape)}")
        return x.reshape(batch, x.shape[0] // batch, x.shape[1], x.shape[2]).flatten(1, 2)

    def take(self, batch):
        feature, self._feature = self._feature, None
        if feature is None:
            raise ValueError("Shared residual teacher probe did not capture a backbone feature")
        seq = self._to_btd(feature, batch)
        # Match UnifiedPack4TeacherProbe's single-token ERP behavior: a lone
        # physical token remains one valid window rather than creating three
        # empty, bias-only windows.
        windows = seq if seq.shape[1] == 1 else pack_4_windows(seq, self.target_steps)
        if windows.shape[-1] != self.window_dim:
            raise ValueError(
                f"Expected packed teacher window width {self.window_dim}, got {windows.shape[-1]}"
            )
        outputs = []
        for w in range(windows.shape[1]):
            window = windows[:, w]
            outputs.append(self.shared(window) + self.residuals[w](window))
        maps = torch.stack(outputs, dim=-1)
        return maps.mean(-1), maps

    def residual_reg_loss(self):
        return sum(layer.weight.square().sum() for layer in self.residuals)

    def residual_norm_stats(self):
        shared_norm = float(self.shared.weight.detach().norm().cpu())
        per_window = [float(layer.weight.detach().norm().cpu()) for layer in self.residuals]
        residual_norm = math.sqrt(sum(value * value for value in per_window))
        return dict(shared_norm=shared_norm, residual_norm=residual_norm,
                    res_to_shared_ratio=residual_norm / max(shared_norm, torch.finfo(torch.float32).eps),
                    per_window_res_norms=per_window)

    def close(self):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self._feature = None
