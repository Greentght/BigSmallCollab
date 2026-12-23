"""Unit and anti-leakage tests for SEED & EEGMAT baseline reproduction."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from data.seed_eegmat_source import (
    EEGMAT_CH_NAMES,
    SEED_CH_NAMES,
    load_source,
    split_fewshot,
    verify_no_leakage,
)
from experiments.finetune import seed_eegmat_baselines_protocol as p
from experiments.finetune.run_seed_eegmat_baselines import build


def test_seed_source_and_zero_video_leakage():
    src = load_source("SEED")
    assert src.sampling_rate == 200
    assert src.num_classes == 3
    assert src.channel_names == SEED_CH_NAMES
    assert len(src.channel_names) == 62
    assert src.eeg_data.shape[1:] == (62, 200)
    assert set(src.metadata["session"].unique()) == {1}

    splits = split_fewshot(src)
    assert len(splits) == 15
    audit = verify_no_leakage(src, splits)
    assert audit["all_passed"] is True
    for sp in splits:
        a = sp["leakage_audit"]
        assert a["train_videos"] == [1, 2, 3]
        assert a["test_videos"] == list(range(4, 16))
        assert a["video_overlap"] == []
        assert a["n_train"] == int(sp["train_mask"].sum()) >= 600
        assert a["n_test"] == int(sp["test_mask"].sum()) >= 2500


def test_eegmat_source_and_chronological_split():
    src = load_source("EEGMAT")
    assert src.sampling_rate == 500
    assert src.num_classes == 2
    assert src.channel_names == EEGMAT_CH_NAMES
    assert len(src.channel_names) == 19
    assert "ECG" not in src.channel_names
    assert "A2-A1" not in src.channel_names
    assert src.eeg_data.shape == (36 * 30, 19, 2000)
    # Verify microvolt scale (not Volts ~3e-5)
    std_uv = float(np.std(src.eeg_data[:30]))
    assert 1.0 < std_uv < 500.0, f"Unexpected EEGMAT scale: std={std_uv}"

    splits = split_fewshot(src)
    assert len(splits) == 36
    audit = verify_no_leakage(src, splits)
    assert audit["all_passed"] is True
    for sp in splits:
        a = sp["leakage_audit"]
        assert a["n_train"] == 18
        assert a["n_test"] == 12
        for lbl in ("0", "1"):
            assert a["class_segment_bounds"][lbl]["train_segments"] == [0, 8]
            assert a["class_segment_bounds"][lbl]["test_segments"] == [9, 14]


@pytest.mark.parametrize("dataset", ["SEED", "EEGMAT"])
@pytest.mark.parametrize("model", p.MODELS)
def test_preprocessing_zero_cross_segment_leakage(dataset, model):
    """Corrupting test segments must leave train preprocessed tensors bit-for-bit identical."""
    src = load_source(dataset)
    sp = split_fewshot(src)[0]
    x_tr = np.array(src.eeg_data[sp["train_mask"]][:4], dtype=np.float32, copy=True)
    x_te = np.array(src.eeg_data[sp["test_mask"]][:4], dtype=np.float32, copy=True)

    joined_clean = np.concatenate([x_tr, x_te], axis=0)
    joined_corrupt = np.concatenate([x_tr, x_te * 1e5 + 9999.0], axis=0)

    out_clean = p.preprocess(joined_clean, model, dataset)[:4]
    out_corrupt = p.preprocess(joined_corrupt, model, dataset)[:4]
    out_tr_only = p.preprocess(x_tr, model, dataset)

    assert torch.equal(out_clean, out_corrupt), f"Cross-segment leakage detected in {dataset}/{model}"
    assert torch.equal(out_clean, out_tr_only), f"Batch-dependent preprocessing in {dataset}/{model}"


@pytest.mark.parametrize("dataset", ["SEED", "EEGMAT"])
@pytest.mark.parametrize("model_name", p.MODELS)
def test_all_five_models_forward_backward_cpu(dataset, model_name):
    torch.set_num_threads(1)
    src = load_source(dataset)
    sp = split_fewshot(src)[0]
    x_raw = np.array(src.eeg_data[sp["train_mask"]][:2], dtype=np.float32, copy=True)
    y = torch.as_tensor(src.labels[sp["train_mask"]][:2], dtype=torch.long)

    x = p.preprocess(x_raw, model_name, dataset)
    model, forward = build(model_name, dataset, 666, torch.device("cpu"), p.RECIPE)
    logits = forward(model, x)
    assert logits.shape == (2, p.DATASET_SPECS[dataset]["classes"])
    assert torch.isfinite(logits).all()
    loss = torch.nn.functional.cross_entropy(logits, y)
    loss.backward()
    assert torch.isfinite(loss)
