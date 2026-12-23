"""Readouts of frozen CE student features for temporal sensitivity analysis.

All native contributions sum to the pre-activation class scores. Shared
projection fits only a calibration-label logistic probe on pooled features.
"""
from __future__ import annotations
import warnings
import numpy as np
import torch
from torch.nn import functional as F
from collab.wcc_final_adfcnn import adfcnn_branch_alignment


def _layout(architecture, model, head_input, input_samples):
    """Return native features [B,D,T], weights [K,D,T], WCC matrix [4,T]."""
    if architecture == "adfcnn":
        layer = model.classifier[0]
        if head_input.ndim != 4 or head_input.shape[2] != 1:
            raise ValueError("ADFCNN native input must be [B,D,1,T]")
        h = head_input[:, :, 0, :]
        w = layer.weight[:, :, 0, :]
        geo = adfcnn_branch_alignment(model, input_samples, 4)
        a = .5 * torch.cat((geo["A1"], geo["A2"]), dim=1)
        a = a.to(device=h.device, dtype=h.dtype)
    elif architecture in ("ifnet", "eegnet"):
        layer = model.fc if architecture == "ifnet" else model.fc1
        d = model.stem.out_planes if architecture == "ifnet" else model.conv3_pointwise.out_channels
        if head_input.ndim != 2 or head_input.shape[1] % d:
            raise ValueError("Native linear input must flatten [B,D,T]")
        h = head_input.reshape(head_input.shape[0], d, -1)
        w = layer.weight.reshape(layer.out_features, d, -1)
        t = h.shape[-1]
        eye = torch.eye(t, dtype=h.dtype, device=h.device)
        a = F.adaptive_avg_pool1d(eye[None], 4)[0].T
    else:
        raise ValueError(architecture)
    if w.shape[1:] != h.shape[1:] or a.shape != (4, h.shape[-1]):
        raise ValueError("Native weight, feature and WCC geometry disagree")
    if layer.bias is None or layer.bias.shape != (w.shape[0],):
        raise ValueError("Expected native classifier bias")
    return h.detach(), w.detach(), layer.bias.detach(), a


@torch.no_grad()
def native_contributions(architecture, model, head_input, input_samples=1000):
    """Allocate each native linear position's contribution across four groups.

    Columns of the WCC averaging matrix are normalized to sum to one, so
    overlapping adaptive-pooling bins preserve the original native score.
    A quarter of the native bias is assigned to each group.
    """
    h, w, b, a = _layout(architecture, model, head_input, input_samples)
    mass = a.sum(dim=0, keepdim=True)
    if (mass <= 0).any():
        raise ValueError("Uncovered native feature position")
    allocation = a / mass
    positions = torch.einsum("bdt,kdt->bkt", h, w)
    return torch.einsum("bkt,gt->bkg", positions, allocation) + b[None, :, None] / 4


@torch.no_grad()
def shared_features(architecture, model, head_input, input_samples=1000):
    """Use the P receiver's exact grouping geometry on frozen native features."""
    h, _, _, a = _layout(architecture, model, head_input, input_samples)
    return torch.einsum("bdt,gt->bdg", h, a)


def fit_shared_projection(cal_features, y_cal):
    """Fit a binary linear probe on clean, four-group-averaged features only."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    if cal_features.ndim != 3 or cal_features.shape[-1] != 4:
        raise ValueError("Expected clean [B,D,4] features")
    x = cal_features.detach().double().mean(-1).cpu().numpy()
    y = np.asarray(y_cal.detach().cpu() if isinstance(y_cal, torch.Tensor) else y_cal)
    if y.shape != (len(x),) or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Expected both binary labels 0 and 1")
    scaler = StandardScaler().fit(x)
    probe = LogisticRegression(C=1., penalty="l2", solver="lbfgs",
                               max_iter=2000, tol=1e-8)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        probe.fit(scaler.transform(x), y)
    if not np.array_equal(probe.classes_, [0, 1]):
        raise ValueError("Unexpected logistic class order")
    return scaler, probe


@torch.no_grad()
def shared_projection(fitted, features):
    """Return class scores [B,2,4], whose difference is logit(0)-logit(1)."""
    if features.ndim != 3 or features.shape[-1] != 4:
        raise ValueError("Expected [B,D,4] features")
    scaler, probe = fitted
    b, d, g = features.shape
    x = features.detach().double().permute(0, 2, 1).reshape(b*g, d).cpu().numpy()
    decision = probe.decision_function(scaler.transform(x)).reshape(b, g)
    # sklearn's binary decision score is log odds of class 1 vs class 0.
    scores = np.stack((-decision / 2, decision / 2), axis=1)
    return torch.as_tensor(scores, device=features.device, dtype=features.dtype)


@torch.no_grad()
def check_native(contributions, preactivation, atol=1e-4, rtol=1e-5):
    """Verify against the native classifier's raw pre-activation scores."""
    raw = preactivation.detach().reshape(contributions.shape[0], contributions.shape[1])
    summed = contributions.sum(-1)
    torch.testing.assert_close(summed, raw, atol=atol, rtol=rtol)
    margin_error = ((summed[:, 0] - summed[:, 1]) - (raw[:, 0] - raw[:, 1])).abs()
    return float(margin_error.max())
