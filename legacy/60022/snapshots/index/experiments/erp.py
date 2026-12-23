"""Weighted ERP and SSVEP few-shot inputs and model construction."""

from contextlib import contextmanager

import numpy as np
import torch
from scipy.signal import butter, resample_poly, sosfiltfilt

import config
from data.p300_ssvep_source import load_source, split_dataset_fewshot

from .registry import STUDENTS


def load_split(spec, cfg):
    entry = cfg["datasets"][spec["dataset"]]
    source = load_source(spec["dataset"], selected_session=entry["selected_session"])
    split = next(
        x
        for x in split_dataset_fewshot(source, entry["fraction"])
        if int(x["subject_id"]) == spec["subject"]
    )
    cal, test = split["train_mask"], split["test_mask"]
    return source, dict(
        x_cal=source.eeg_data[cal],
        x_test=source.eeg_data[test],
        y_cal=source.labels[cal],
        y_test=source.labels[test],
        uids_cal=source.metadata.trial_uid[cal].tolist(),
        uids_test=source.metadata.trial_uid[test].tolist(),
    )


def class_weights(labels, classes, weighted):
    count = np.bincount(labels, minlength=classes)
    if len(count) != classes or np.any(count == 0):
        raise ValueError("Calibration must contain all and only task classes")
    return len(labels) / (classes * count.astype(np.float64)) if weighted else None


def preprocess(raw, model, dataset, cfg):
    """Every operation is trial-local, along time or the same trial's channels."""
    entry = cfg["datasets"][dataset]
    fs = 200 if model == "cbramod" else 250
    length = entry["samples_250"] * fs // 250
    x = resample_poly(np.asarray(raw, dtype=np.float64), fs, 256, axis=-1)[..., :length]
    if x.shape[-1] != length:
        raise ValueError("Source too short for declared physical crop")
    bands = None
    if model in STUDENTS:
        bands = (
            ([(0.5, 8), (8, 24)] if entry["classes"] == 2 else [(4, 16), (16, 40)])
            if model == "ifnet"
            else ([(0.5, 24)] if entry["classes"] == 2 else [(4, 40)])
        )
    elif entry["classes"] == 2:
        bands = [(0.5, 40)]
    if bands:
        order = 5 if model == "ifnet" else 4
        x = np.concatenate(
            [
                sosfiltfilt(butter(order, band, fs=fs, btype="bandpass", output="sos"), x, axis=-1)
                for band in bands
            ],
            axis=1,
        )
    if model == "cbramod":
        x = (x - x.mean(axis=1, keepdims=True)) / 100.0
    elif model == "neurogpt":
        x = (x - x.mean(axis=-1, keepdims=True)) / np.maximum(x.std(axis=-1, keepdims=True), 1e-6)
    if fs == 200:
        if length == 160:
            x = np.pad(x, ((0, 0), (0, 0), (0, 40)))
        x = x.reshape(len(x), x.shape[1], -1, 200)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite model input")
    return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))


@contextmanager
def seeded(seed, device):
    with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
        torch.default_generator.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed(seed)
        yield


def build(name, dataset, seed, device, cfg, native):
    entry = cfg["datasets"][dataset]
    channels, classes, samples = (entry[k] for k in ("channels", "classes", "samples_250"))
    arch = cfg["architecture"][name]
    with seeded(seed + native["randomness"]["model_seed_offset"], device):
        if name == "cbramod":
            from models.cbramod.adapter import _CBraModModel

            model = _CBraModModel(
                classes,
                channels,
                n_patch=4 if classes == 12 else 1,
                dropout=native["head_dropout"],
                feature_head=arch["feature_head"],
                pretrain=config.weight_path(name),
            ).to(device)

            def forward(m, x):
                return m(x)[1]
        elif name == "neurogpt":
            from models.neurogpt.adapter import NeuroGPTAdapter

            adapter = NeuroGPTAdapter(
                device=device,
                input_channels=channels,
                samples=samples,
                head_dropout=native["head_dropout"],
            )
            model = adapter.build(classes)

            def forward(m, x):
                return m(x)[1]
        elif name == "ifnet":
            from models.ifnet.ifnet import IFNet

            model = IFNet(
                channels,
                samples,
                classes,
                use_filter_bank=True,
                patch_size=arch["ssvep_patch_size"] if classes == 12 else arch["erp_patch_size"],
            ).to(device)

            def forward(m, x):
                return m(x)
        elif name == "eegnet":
            from models.eegnet.residual_eegnet import ResidualEEGNet

            model = ResidualEEGNet(channels, samples, classes).to(device)

            def forward(m, x):
                return m(x)
        elif name == "adfcnn":
            from models.adfcnn.adfcnn import ADFCNN_Net

            model = ADFCNN_Net(channels, samples, classes).to(device)

            def forward(m, x):
                return m(x)
        else:
            raise ValueError(name)
    return model, forward
