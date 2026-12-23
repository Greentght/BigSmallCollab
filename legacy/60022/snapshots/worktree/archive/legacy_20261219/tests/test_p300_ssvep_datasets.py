"""Contract, real-source integrity and exact reference split parity checks.

Run with the external MOABB overlay, nice -n 10, and a /tmp pytest cache.
Real-source tests deliberately fail if a requested export is missing.
"""
from experiments.finetune.p300_ssvep_runtime import configure
configure()

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

import config
from data import channels
from data.p300_ssvep_source import (SOURCE_ROOTS, file_record, load_dataset_config,
                                   load_source, split_dataset_cross,
                                   split_dataset_fewshot, verify_manifest)
from experiments.storage import (BNCI14008_SOURCE_ROOT, BNCI14009_SOURCE_ROOT,
                                 NAKANISHI2015_SOURCE_ROOT, PROJECT_ROOT,
                                 require_report_output)

REFERENCE = Path("/home/lixinli/EEG-FM-Benchmark")


def reference_splits():
    spec = importlib.util.spec_from_file_location("eegfm_split_contract", REFERENCE / "utils/dataset_split.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module", params=list(SOURCE_ROOTS))
def source(request):
    return load_source(request.param)


@pytest.mark.parametrize("name,root,subjects,nchannels,nclasses,fraction", [
    ("BNCI2014008", BNCI14008_SOURCE_ROOT, 8, 8, 2, .05),
    ("BNCI2014009", BNCI14009_SOURCE_ROOT, 10, 16, 2, .10),
    ("Nakanishi2015", NAKANISHI2015_SOURCE_ROOT, 10, 8, 12, .80),
])
def test_config_storage_channels(name, root, subjects, nchannels, nclasses, fraction):
    cfg = load_dataset_config(name)
    assert cfg == config.load_dataset_config(name)
    assert root == Path("/data1/llx") / name / "wide_fre_band" == SOURCE_ROOTS[name]
    assert not root.resolve().is_relative_to(PROJECT_ROOT)
    assert cfg["source_directory"] == str(root)
    assert cfg["num_subjects"] == subjects
    assert cfg["channels"] == nchannels
    assert cfg["num_classes"] == nclasses
    assert cfg["fewshot_train_fraction"] == fraction
    assert cfg["primary_metric"] == "balanced_accuracy"
    assert cfg["sample_rate"] == 256
    assert getattr(channels, f"{name}_chn_names") == cfg["channel_names"]
    assert cfg["paradigm"] == ("SSVEP" if name == "Nakanishi2015" else "P300")
    if name.startswith("BNCI"):
        assert cfg["loso"]["selected_session"] == "0train"
        assert cfg["class_mapping"] == {"Target": 0, "NonTarget": 1}
    else:
        assert cfg["alias"] == "Dial"
        assert list(cfg["class_mapping"]) == sorted(cfg["class_mapping"])
        assert list(cfg["class_mapping"].values()) == list(range(12))


def test_real_integrity_counts_and_variance(source):
    cfg = load_dataset_config(source.dataset_name)
    root = SOURCE_ROOTS[source.dataset_name]
    assert source.eeg_data.dtype == np.load("/data1/llx/BNCI2014001/wide_fre_band/X.npy", mmap_mode="r").dtype
    assert source.eeg_data.ndim == 3
    assert source.eeg_data.shape[1] == cfg["channels"]
    assert set(source.subject_ids) == set(range(1, cfg["num_subjects"] + 1))
    assert set(source.labels) == set(range(cfg["num_classes"]))
    for start in range(0, len(source.labels), 256):
        block = source.eeg_data[start:start + 256]
        assert np.isfinite(block).all()
        assert np.all(block.var(axis=-1) > 0)
    meta = source.metadata
    assert not meta.trial_uid.duplicated().any()
    assert not meta[["subject", "session", "run", "event_ordinal"]].duplicated().any()
    for _, group in meta.groupby(["subject", "session", "run"]):
        np.testing.assert_array_equal(group.event_ordinal, np.arange(len(group)))
    verification = json.loads((root / "verification.json").read_text())
    actual = meta.groupby(["subject", "session", "class_name"]).size().reset_index(name="count").to_dict("records")
    assert verification["per_subject_session_class_counts"] == actual
    assert verification["passed"] and verification["all_finite"]
    assert source.manifest["channels"] == cfg["channel_names"]
    assert source.manifest["resource_policy"]["device"] == "cpu"
    assert all(p["num_threads"] == 1 for p in source.manifest["resource_policy"]["threadpools"])
    if source.dataset_name == "BNCI2014008":
        assert source.eeg_data.shape == (33600, 8, 257)
        assert set(meta.session) == {"0"}
        assert set(meta.groupby("subject").size()) == {4200}
    elif source.dataset_name == "Nakanishi2015":
        assert len(source.labels) == 1800
        assert set(meta.groupby(["subject", "class_name"]).size()) == {15}
        raw_shape = source.manifest["raw_moabb_shape"]
        if len(raw_shape) == 4:
            assert raw_shape == [1800, 8, source.eeg_data.shape[2], 1]
            assert source.manifest["squeezed_axis"] == -1
        else:
            assert raw_shape == list(source.eeg_data.shape)
            assert source.manifest["squeezed_axis"] is None
    else:
        assert source.eeg_data.shape == (17280, 16, 206)
        assert set(meta.session) == {"0", "1", "2"}
        assert set(meta.groupby(["subject", "session"]).size()) == {576}


def test_session_filtering_and_exact_reference_splits(source):
    cfg = load_dataset_config(source.dataset_name)
    selected = cfg["loso"]["selected_session"]
    # Subset an already verified source here; load_source's actual filter is
    # independently exercised below against the complete all-session array.
    benchmark = source if selected is None else load_source(source.dataset_name, selected_session=selected)
    if selected is not None:
        mask = source.metadata.session == "0"
        np.testing.assert_array_equal(benchmark.eeg_data, source.eeg_data[mask])
        np.testing.assert_array_equal(benchmark.labels, source.labels[mask])
        np.testing.assert_array_equal(benchmark.metadata.source_row, source.metadata.source_row[mask])
        assert set(benchmark.metadata.session) == {"0"}
    cross = split_dataset_cross(benchmark)
    fewshot = split_dataset_fewshot(benchmark)
    reference = reference_splits()
    expected = [reference.split_dataset_cross(benchmark, "LOSO"),
                reference.split_dataset_fewshot(benchmark, cfg["fewshot_train_fraction"])]
    for ours, theirs in zip([cross, fewshot], expected):
        assert len(ours) == len(theirs) == cfg["num_subjects"]
        test_coverage = np.zeros(len(benchmark.labels), dtype=int)
        for a, b in zip(ours, theirs):
            for key in ["train_mask", "test_mask"]:
                np.testing.assert_array_equal(a[key], b[key])
            train, test = a["train_mask"], a["test_mask"]
            assert not np.any(train & test)
            assert not set(benchmark.metadata.trial_uid[train]) & set(benchmark.metadata.trial_uid[test])
            test_coverage += test
            if "test_subject" in a:
                assert train.sum() + test.sum() == len(benchmark.labels)
                assert set(benchmark.subject_ids[train]).isdisjoint(benchmark.subject_ids[test])
            else:
                subject = a["subject_id"]
                assert set(benchmark.subject_ids[train | test]) == {subject}
                for label in range(cfg["num_classes"]):
                    indices = np.flatnonzero((benchmark.subject_ids == subject) & (benchmark.labels == label))
                    count = max(1, int(len(indices) * cfg["fewshot_train_fraction"]))
                    np.testing.assert_array_equal(np.flatnonzero(train & (benchmark.labels == label)), indices[:count])
                    assert (test & (benchmark.labels == label)).sum() == len(indices) - count
                if source.dataset_name == "Nakanishi2015":
                    assert train.sum() == 144 and test.sum() == 36
                elif source.dataset_name == "BNCI2014008":
                    assert train.sum() == 210 and test.sum() == 3990
                else:
                    assert train.sum() == 57 and test.sum() == 519
        assert np.all(test_coverage == 1) if ours is cross else np.all(test_coverage <= 1)


def test_loader_rejects_missing_session():
    with pytest.raises(ValueError, match="Unavailable session"):
        load_source("BNCI2014008", selected_session="nonexistent")


@pytest.mark.parametrize("target,kind", [("X.npy", "hash"), ("raw/file.mat", "hash"),
                                         ("meta.csv", "missing")])
def test_corruption_is_rejected_before_array_loading(tmp_path, target, kind):
    # Tiny bytes suffice: the reader must reject integrity errors before np.load.
    from data.p300_ssvep_source import REQUIRED_FILES
    files = {}
    for name in REQUIRED_FILES | {"raw/file.mat"}:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"tiny verified fixture")
        files[name] = file_record(path)
    raw = {"path": "raw/file.mat", **files.pop("raw/file.mat")}
    (tmp_path / "manifest.json").write_text(json.dumps({"schema_version": 1,
        "dataset": "BNCI2014008", "files": files, "raw_files": [raw]}))
    if kind == "missing":
        (tmp_path / target).unlink()
    else:
        original = (tmp_path / target).read_bytes()
        (tmp_path / target).write_bytes(bytes([original[0] ^ 1]) + original[1:])
    with pytest.raises(ValueError, match="mismatch|Missing"):
        load_source("BNCI2014008", root=tmp_path)


def test_manifest_cannot_omit_required_identity(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"schema_version": 1,
        "dataset": "BNCI2014008", "files": {}, "raw_files": []}))
    with pytest.raises(ValueError, match="missing required"):
        verify_manifest(tmp_path, "BNCI2014008")


def test_storage_and_fraction_fail_closed():
    with pytest.raises(ValueError, match="checkout"):
        verify_manifest(PROJECT_ROOT, "BNCI2014008")
    with pytest.raises(ValueError, match="Unsupported"):
        load_dataset_config("unregistered")
    for fraction in [0, 1, -0.1]:
        with pytest.raises(ValueError, match="strictly"):
            split_dataset_fewshot(SimpleNamespace(), fraction)
    assert require_report_output("results/p300_ssvep_dataset_repro_v1/summary.json").parent == PROJECT_ROOT / "results/p300_ssvep_dataset_repro_v1"
