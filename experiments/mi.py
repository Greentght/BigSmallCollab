"""MI splits, channel preparation, initialization and numerical identity."""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from scipy.linalg import fractional_matrix_power

import config
from data import split as split_utils
from data.mi_source import load_alexmi_broadband, load_dataset_subjects
from data.preproc import bandpass
from experiments.storage import PROJECT_ROOT, resolve_local_file
from models import get_adapter

ROOT = PROJECT_ROOT
DEFAULT_CONFIG = ROOT / "configs/protocols/neurogpt_input.yaml"


EXPECTED_CHANNELS_22 = (
    "FZ",
    "FC3",
    "FC1",
    "FCZ",
    "FC2",
    "FC4",
    "C5",
    "C3",
    "C1",
    "CZ",
    "C2",
    "C4",
    "C6",
    "CP3",
    "CP1",
    "CPZ",
    "CP2",
    "CP4",
    "P1",
    "PZ",
    "P2",
    "POZ",
)


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(resolve_local_file(path)).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_spec(config_path: Path, dataset: str):
    exp = yaml.safe_load(Path(resolve_local_file(config_path)).read_text())
    model_path = PROJECT_ROOT / "configs/models/neurogpt.yaml"
    model_spec = yaml.safe_load(model_path.read_text())
    ds_spec = config.load_dataset_config(dataset)
    if dataset not in exp["datasets"]:
        raise ValueError(f"dataset {dataset!r} is not enabled in {config_path}")
    if dataset not in {"AlexMI"}:
        current = config.load_loso_dataset_config(dataset)
        if current.get("source_directory", "").split("/")[-1] != "wide_fre_band":
            raise RuntimeError(f"{dataset}: LOSO source is not wide_fre_band")
    return exp, model_spec, ds_spec


def _source_channel_order_verified(dataset: str) -> bool:
    if dataset not in {"BNCI2014001", "BNCI2014001-4"}:
        return False
    from data.channels import BNCI2014001_chn_names

    actual = tuple(str(name).upper() for name in BNCI2014001_chn_names)
    if actual != EXPECTED_CHANNELS_22:
        raise RuntimeError(
            "current BNCI2014001 channel order no longer matches the author matrix input order"
        )
    return True


def _adapter_for(dataset, input_channels, device, exp, head_dropout):
    matrix_path = os.environ.get(
        "NEUROGPT_CHANNEL_MATRIX", config.NEUROGPT_CHANNEL_MATRIX
    )
    matrix_sha = exp["channel_adaptation"]["fixed_official_matrix"]["sha256"]
    channel_order_verified = _source_channel_order_verified(dataset)
    adapter_cfg = {
        "dataset_name": dataset,
        "input_channels": int(input_channels),
        "channel_matrix": matrix_path,
        "channel_order_verified": channel_order_verified,
        "head_dropout": float(head_dropout),
    }
    if channel_order_verified:
        if _sha256_file(matrix_path) != matrix_sha:
            raise RuntimeError(f"official NeuroGPT montage matrix SHA-256 mismatch: {matrix_path}")
    return get_adapter("neurogpt", device=device, **adapter_cfg), adapter_cfg


def _fit_ea(calibration: np.ndarray) -> np.ndarray:
    """Fit Euclidean alignment from calibration trials only."""
    x = np.asarray(calibration, dtype=np.float64)
    if x.ndim != 3:
        raise ValueError("EA calibration data must have shape (trials, channels, samples)")
    if x.shape[0] < 2:
        raise ValueError("EA requires at least two calibration trials")
    if x.shape[1] < 2 or x.shape[2] < 2:
        raise ValueError("EA calibration trials need at least two channels and samples")

    covariance = np.mean([np.cov(trial) for trial in x], axis=0)
    transform = fractional_matrix_power(covariance, -0.5)
    if np.iscomplexobj(transform):
        if float(np.max(np.abs(transform.imag))) > 1e-6:
            raise ValueError("EA whitening matrix has a non-negligible imaginary component")
        transform = transform.real
    return np.asarray(transform, dtype=np.float64)


def _apply_ea(raw: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Apply one calibration-fitted EA transform to trials, returning float32."""
    x = np.asarray(raw, dtype=np.float64)
    matrix = np.asarray(transform, dtype=np.float64)
    if x.ndim != 3:
        raise ValueError("EA input data must have shape (trials, channels, samples)")
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("EA transform must be a square channel matrix")
    if x.shape[1] != matrix.shape[1]:
        raise ValueError(
            f"EA transform has {matrix.shape[1]} channels but input has {x.shape[1]}"
        )
    return np.einsum("ij,njt->nit", matrix, x, optimize=True).astype(np.float32)


def _sha256_array(value: np.ndarray) -> str:
    """Use the project's canonical dtype/shape/contiguous-bytes array identity."""
    return array_sha(value)


def _prepare_mirepnet_input(
    dataset: str, raw_cal: np.ndarray, raw_test: np.ndarray, adapter
) -> tuple[np.ndarray, np.ndarray, str]:
    # MIRepNet's legacy adapter refits EA for every supplied array. Fit once on
    # calibration and explicitly apply that transform to the held-out trials.
    ea = _fit_ea(raw_cal)
    cal_ea, test_ea = _apply_ea(raw_cal, ea), _apply_ea(raw_test, ea)
    channels = adapter._src_channels[dataset]
    cal = adapter._pad(cal_ea, adapter._template, channels).astype(np.float32)
    test = adapter._pad(test_ea, adapter._template, channels).astype(np.float32)
    return cal, test, _sha256_array(ea)


def _split_subject(
    source,
    dataset: str,
    key: int,
    seed: int,
    calibration_fraction: float,
    test_fraction: float,
    *,
    protocol: dict,
):
    mask = np.asarray(source.subjects, dtype=np.int64) == int(key)
    indices = np.flatnonzero(mask)
    y_subject = np.asarray(source.y[mask], dtype=np.int64)
    if len(indices) < 2 or len(np.unique(y_subject)) != int(
        config.load_dataset_config(dataset)["num_classes"]
    ):
        raise ValueError(f"{dataset} subject={key + 1}: incomplete class/trial coverage")
    if not np.isclose(calibration_fraction + test_fraction, 1.0):
        raise ValueError("calibration and test fractions must sum to one")
    if not np.isclose(test_fraction, 0.7):
        raise ValueError("this frozen experiment requires a 30/70 calibration/test split")
    policy = protocol.get("split")
    local_indices = np.arange(len(indices), dtype=np.int64)
    if policy == split_utils.ORDERED_FEWSHOT_SPLIT_POLICY:
        local_train, local_test = split_utils.split_indices_by_label_ordered(
            local_indices, y_subject, calibration_fraction
        )
    elif policy == split_utils.LEGACY_FEWSHOT_PROTOCOL:
        local_train, local_test = split_utils.split_indices_with_val_ratio(
            local_indices, y_subject, test_fraction, int(seed)
        )
    else:
        raise ValueError(f"unsupported MI few-shot split policy: {policy!r}")
    global_train = indices[np.asarray(local_train, dtype=np.int64)]
    global_test = indices[np.asarray(local_test, dtype=np.int64)]
    return {
        "x_cal_raw": np.asarray(source.x[global_train], dtype=np.float32),
        "y_cal": np.asarray(source.y[global_train], dtype=np.int64),
        "uid_cal": np.asarray(source.sample_uid[global_train], dtype=np.int64),
        "trial_uid_cal": np.asarray(source.trial_uid[global_train]).astype(str),
        "x_test_raw": np.asarray(source.x[global_test], dtype=np.float32),
        "y_test": np.asarray(source.y[global_test], dtype=np.int64),
        "uid_test": np.asarray(source.sample_uid[global_test], dtype=np.int64),
        "trial_uid_test": np.asarray(source.trial_uid[global_test]).astype(str),
    }


def prepare_teacher(dataset, split, adapter):
    """Preserve the historical filter, dtype, and adapter preparation order."""
    cal = bandpass(np.asarray(split["x_cal_raw"], dtype=np.float64), 250, 8, 30).astype(np.float32)
    test = bandpass(np.asarray(split["x_test_raw"], dtype=np.float64), 250, 8, 30).astype(
        np.float32
    )
    return _prepare_mirepnet_input(dataset, cal, test, adapter)


def uid_hash(uids):
    return hashlib.sha256(json.dumps(list(uids), ensure_ascii=False).encode()).hexdigest()


def state_hash(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        data = value.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(data.dtype).encode())
        digest.update(str(tuple(data.shape)).encode())
        digest.update(data.numpy().tobytes())
    return digest.hexdigest()


class ModelRNG:
    """Independent and resumable dropout streams for each backbone and head."""

    def __init__(self, seed, device):
        self.device = device
        self.cpu = torch.Generator(device="cpu").manual_seed(seed).get_state()
        self.cuda = (
            torch.Generator(device=device).manual_seed(seed).get_state()
            if device.type == "cuda"
            else None
        )

    @contextmanager
    def use(self):
        devices = [self.device.index] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.set_rng_state(self.cpu)
            if self.cuda is not None:
                torch.cuda.set_rng_state(self.cuda, self.device)
            try:
                yield
            finally:
                self.cpu = torch.get_rng_state()
                if self.cuda is not None:
                    self.cuda = torch.cuda.get_rng_state(self.device)

    def save(self):
        return {"cpu": self.cpu, "cuda": self.cuda}

    def load(self, state):
        self.cpu, self.cuda = state["cpu"], state["cuda"]


def data_for(dataset, subject, seed, cfg):
    if dataset == "AlexMI":
        from mne.filter import resample

        source = load_alexmi_broadband()
        x = resample(source.x, up=125, down=256, axis=2)[..., :750].astype(np.float32)
        source.x = np.concatenate([x, x[..., :250]], axis=2)
    else:
        source = load_dataset_subjects(dataset, [subject])
    split = _split_subject(
        source,
        dataset,
        subject,
        seed,
        cfg["calibration_fraction"],
        cfg["test_fraction"],
        protocol=cfg,
    )
    train, test = split["trial_uid_cal"].tolist(), split["trial_uid_test"].tolist()
    if len(set(train)) != len(train) or len(set(test)) != len(test) or set(train) & set(test):
        raise ValueError("Duplicate or overlapping calibration/test trials")
    return source, split, train, test


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    temporary.replace(path)


@contextmanager
def initialization_rng(seed, device):
    """Restore CPU and the current CUDA generator; never reseed other GPUs."""
    devices = [device.index] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.default_generator.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed(seed)
        yield


def build_model(name, dataset, channels, classes, seed, device, native):
    from models import get_adapter

    rng_spec = native["randomness"]
    model_seed = seed + rng_spec["model_seed_offset"]
    with initialization_rng(model_seed, device):
        if name == "neurogpt":
            exp, _, _ = _load_spec(DEFAULT_CONFIG, dataset)
            adapter, _ = _adapter_for(dataset, channels, device, exp, native["head_dropout"])
        else:
            cfg = config.load_model_config(name, dataset, "fewshot")
            if name == "cbramod":
                cfg["dropout"] = native["head_dropout"]
            cfg.update(
                in_channels=45 if name == "mirepnet" else channels,
                samples=1000,
                skip_preprocess=name == "mirepnet",
            )
            adapter = get_adapter(name, device=device, dataset_name=dataset, **cfg)
        model = adapter.build(classes)
    rng = ModelRNG(model_seed + rng_spec["model_dropout_seed_offset"], device)
    identity = dict(rng_spec, initial_model_sha256=state_hash(model))
    return adapter, model, rng, identity


def prepare_input(name, dataset, split, adapter):
    if name == "mirepnet":
        cal, test, ea = prepare_teacher(dataset, split, adapter)
        details = dict(
            policy="broadband_250Hz_8_30Hz_order4_filtfilt_calibration_EA_pad45",
            ea_sha256=ea,
            fit_trials="calibration_only",
        )
    else:
        cal, test = split["x_cal_raw"], split["x_test_raw"]
        details = dict(policy="configured_native_adapter", config=adapter.cfg)
    return adapter.preprocess(cal), adapter.preprocess(test), details


def array_sha(value):
    array = np.ascontiguousarray(value)
    hasher = hashlib.sha256()
    hasher.update(str(array.dtype).encode())
    hasher.update(str(array.shape).encode())
    hasher.update(array.tobytes())
    return hasher.hexdigest()
