"""Unit tests verifying strict cam_weight=0 and channel-independent head_lr."""
from __future__ import annotations

import pytest
import torch

from diagnostics.wcc_hparam_tuning_experiment import (
    ALL_CLEAN_CANDIDATES,
    ALPHAS,
    STAGE2_CANDIDATES,
    apply_epoch_cosine_lr,
    resolve_channel_independent_head_lr,
)


def test_no_cam_weight_and_channel_independent_head_lr():
    names = [c["name"] for c in ALL_CLEAN_CANDIDATES]
    assert len(names) == len(set(names))
    assert 0.50 in ALPHAS

    # Verify zero candidates contain cam_weight or aux_ce_weight, and head_lr is identical
    # regardless of student architecture or channel count (16 vs 64 vs 128).
    for cand in ALL_CLEAN_CANDIDATES:
        assert "cam_weight" not in cand
        assert "aux_ce_weight" not in cand
        lr_ifnet_64 = resolve_channel_independent_head_lr(cand, student_name="ifnet", num_channels=64)
        lr_eegnet_16 = resolve_channel_independent_head_lr(cand, student_name="eegnet", num_channels=16)
        lr_adfcnn_32 = resolve_channel_independent_head_lr(cand, student_name="adfcnn", num_channels=32)
        assert lr_ifnet_64 == lr_eegnet_16 == lr_adfcnn_32 == cand["head_lr"]

    # Attempting to pass cam_weight must raise ValueError
    with pytest.raises(ValueError, match="strictly forbidden"):
        resolve_channel_independent_head_lr({"head_lr": 0.01, "cam_weight": 0.5})

    # Verify matched Aux-FC controls exist at exact same head_lr as WCC candidates
    aux_lrs = {c["head_lr"] for c in STAGE2_CANDIDATES if c["kind"] == "aux"}
    assert {0.010, 0.015, 0.020}.issubset(aux_lrs)


def test_per_group_base_lr_cosine_decay():
    p_backbone = torch.nn.Parameter(torch.ones(2, 2))
    p_head = torch.nn.Parameter(torch.ones(2, 2))
    opt = torch.optim.AdamW([
        {"params": [p_backbone], "lr": 0.001, "base_lr": 0.001},
        {"params": [p_head], "lr": 0.015, "base_lr": 0.015},
    ])
    factor = apply_epoch_cosine_lr(opt, 50, 100)
    assert abs(factor - 0.5) < 1e-9
    assert abs(opt.param_groups[0]["lr"] - 0.0005) < 1e-9
    assert abs(opt.param_groups[1]["lr"] - 0.0075) < 1e-9
