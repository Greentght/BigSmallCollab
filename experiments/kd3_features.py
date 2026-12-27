"""Real layer taps for baseline distillation. Hooks clear each batch."""
from __future__ import annotations

import torch
from torch.nn import functional as F


def teacher_layers(model, architecture):
    if architecture == "cbramod":
        return list(model.backbone.encoder.layers)
    if architecture == "mirepnet":
        return list(model.transformer.children())
    if architecture == "neurogpt":
        return list(model.encoder.transformer.children())
    raise ValueError("Unsupported teacher: " + architecture)


class TeacherFeatureTap:
    def __init__(self, model, architecture):
        self.architecture = architecture
        self.layers = teacher_layers(model, architecture)
        if len(self.layers) < 2:
            raise ValueError("DLink requires at least two distinct teacher layers")
        self.outputs = [None] * len(self.layers)
        self.handles = []

    def __enter__(self):
        if self.handles:
            raise RuntimeError("Teacher tap already active")
        for i, layer in enumerate(self.layers):
            def capture(_module, _args, output, i=i):
                value = output[0] if isinstance(output, tuple) else output
                if not isinstance(value, torch.Tensor):
                    raise ValueError("Teacher block did not return a tensor")
                self.outputs[i] = value.detach()
            self.handles.append(layer.register_forward_hook(capture))
        return self

    def take(self, batch):
        outputs, self.outputs = self.outputs, [None] * len(self.layers)
        if any(v is None for v in outputs):
            raise ValueError("Missing teacher block output")
        values = []
        for value in outputs:
            if self.architecture == "cbramod":
                if value.ndim != 4 or value.shape[0] != batch:
                    raise ValueError("Expected CBraMod [B,C,P,D]")
                value = value.permute(0, 2, 1, 3).reshape(batch, value.shape[2], -1)
            elif self.architecture == "neurogpt":
                if value.ndim != 3 or value.shape[0] % batch:
                    raise ValueError("Expected NeuroGPT [B*chunks,N,D]")
                value = value.reshape(batch, -1, value.shape[-1])
            elif value.ndim != 3 or value.shape[0] != batch:
                raise ValueError("Expected MIRepNet [B,N,D]")
            values.append(value)
        return torch.stack(values, dim=1)

    def __exit__(self, *_):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self.outputs = [None] * len(self.layers)


def teacher_feature_tap(model, architecture):
    return TeacherFeatureTap(model, architecture)


class StudentFeatureTap:
    def __init__(self, model, architecture):
        self.architecture = architecture
        if architecture == "eegnet":
            self.layer = model.pooling2
        elif architecture == "adfcnn":
            self.layer = model.backbone
            self.first_branch = model.backbone.spatial_1
        else:
            raise ValueError("Unsupported student: " + architecture)
        self.value = self.width = None
        self.handles = []

    def __enter__(self):
        if self.handles:
            raise RuntimeError("Student tap already active")
        def capture(_module, _args, value):
            self.value = value
        self.handles.append(self.layer.register_forward_hook(capture))
        if self.architecture == "adfcnn":
            def branch(_module, _args, value):
                self.width = value.shape[-1]
            self.handles.append(self.first_branch.register_forward_hook(branch))
        return self

    def take(self, batch):
        value, self.value = self.value, None
        width, self.width = self.width, None
        if value is None or value.shape[0] != batch:
            raise ValueError("Missing student feature")
        if value.ndim != 4 or value.shape[2] != 1:
            raise ValueError("Expected student [B,D,1,N]")
        value = value.squeeze(2)
        if self.architecture == "eegnet":
            return value.transpose(1, 2)
        if width is None or not 0 < width < value.shape[-1]:
            raise ValueError("Missing ADFCNN branch boundary")
        left, right = value[..., :width], value[..., width:]
        # Align separate pooled branches before concatenating feature axes.
        n = max(left.shape[-1], right.shape[-1])
        left = F.interpolate(left, size=n, mode="linear", align_corners=False)
        right = F.interpolate(right, size=n, mode="linear", align_corners=False)
        return torch.cat((left, right), dim=1).transpose(1, 2)

    def __exit__(self, *_):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self.value = self.width = None


def student_feature_tap(model, architecture):
    return StudentFeatureTap(model, architecture)
