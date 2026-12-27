"""WCC-Final-only exact retained CBraMod and MIRepNet input numerics.

The native 0.3--75 Hz transfer-function filter is ill conditioned at DC.
Its filtfilt initial-state linear solve differs between the retained NumPy
1.24.4/SciPy 1.11.4 environment and labram's NumPy 1.24.3/SciPy 1.15.3.
Freeze the label-independent coefficients AND initial state from the retained
implementation; execute the identical odd-padding/two lfilter passes in labram.
No historical adapter, global SciPy function, dataset or model is modified.
MIRepNet uses a content-validated external input cache prepared on CPU in the
original environment, including its calibration-only EA matrix numerics.
"""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, filtfilt, lfilter

from experiments.storage import DATA_CACHE_ROOT, require_external_output

from . import mi as f
from .mi import prepare_teacher

VERSION = "retained_cbramod_filtfilt_initial_state_v1"
REFERENCE_PACKAGES = dict(numpy="1.24.4", scipy="1.11.4", mne="1.6.1")
MIREPNET_VERSION = "retained_mirepnet_cpu_inputs_v1"
MIREPNET_PYTHON = os.environ.get("MIREPNET_PYTHON", sys.executable)
SMALL_STUDENT_INPUT_VERSION = "benchmark_5001_student_input_v1"


def _mirepnet_request(dataset, split, adapter):
    dependencies = (
        "experiments/preprocessing.py",
        "experiments/mi.py",
        "models/mirepnet/adapter.py",
        "data/preproc.py",
        "data/channels.py",
    )
    return dict(
        implementation=MIREPNET_VERSION,
        dataset=dataset,
        config=adapter.cfg,
        raw_cal_sha256=f.array_sha(split["x_cal_raw"]),
        raw_test_sha256=f.array_sha(split["x_test_raw"]),
        reference_packages=REFERENCE_PACKAGES,
        code_sha256={name: f.sha(f.ROOT / name) for name in dependencies},
    )


def build_retained_mirepnet_inputs(directory):
    """CPU-only helper; no model construction, training, labels or test fitting."""
    import mne
    import scipy

    from models import get_adapter

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    packages = dict(numpy=np.__version__, scipy=scipy.__version__, mne=mne.__version__)
    if packages != REFERENCE_PACKAGES or os.getpriority(os.PRIO_PROCESS, 0) < 10:
        raise ValueError("Retained preprocessing packages and nice>=10 required")
    directory = require_external_output(directory)
    request = json.loads((directory / "request.json").read_text())
    adapter = get_adapter("mirepnet", device="cpu", **request["config"])
    with np.load(directory / "raw.npz", allow_pickle=False) as raw:
        split = dict(x_cal_raw=raw["cal"], x_test_raw=raw["test"])
        if request != _mirepnet_request(request["dataset"], split, adapter):
            raise ValueError("Retained preprocessing request/source mismatch")
        cal, test, ea = prepare_teacher(request["dataset"], split, adapter)
    cal, test = adapter.preprocess(cal).numpy(), adapter.preprocess(test).numpy()
    output = directory / "model_inputs.npz"
    np.savez(output, cal=cal, test=test)
    f.write_json(
        directory / "manifest.json",
        dict(
            request=request,
            packages=packages,
            CPU_threads=torch.get_num_threads(),
            interop_threads=torch.get_num_interop_threads(),
            dataloader_workers=0,
            effective_nice=os.getpriority(os.PRIO_PROCESS, 0),
            input_file_sha256=f.sha(output),
            cal_input_sha256=f.array_sha(cal),
            test_input_sha256=f.array_sha(test),
            ea_sha256=ea,
        ),
    )


def retained_mirepnet_inputs(dataset, split, adapter):
    request = _mirepnet_request(dataset, split, adapter)
    directory = require_external_output(
        DATA_CACHE_ROOT / "wcc-final/model_inputs" / MIREPNET_VERSION / f.digest(request)
    )
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "cache.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = directory / "manifest.json"
        if not manifest.exists():
            f.write_json(directory / "request.json", request)
            np.savez(directory / "raw.npz", cal=split["x_cal_raw"], test=split["x_test_raw"])
            environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
            for key in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
                "BLIS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "BIGSMALLCOLLAB_CPU_THREADS",
            ):
                environment[key] = "1"
            subprocess.run(
                [
                    MIREPNET_PYTHON,
                    "-B",
                    "-m",
                    "experiments.preprocessing",
                    "--build-mirepnet-inputs",
                    str(directory),
                ],
                cwd=f.ROOT,
                env=environment,
                check=True,
            )
            (directory / "raw.npz").unlink()  # This helper's temporary duplicate only.
        record = json.loads(manifest.read_text())
        if (
            record["request"] != request
            or record["packages"] != REFERENCE_PACKAGES
            or (record["CPU_threads"], record["interop_threads"], record["dataloader_workers"])
            != (1, 1, 0)
            or record["effective_nice"] < 10
            or record["input_file_sha256"] != f.sha(directory / "model_inputs.npz")
        ):
            raise ValueError("Retained input cache manifest/resource/content mismatch")
        with np.load(directory / "model_inputs.npz", allow_pickle=False) as data:
            cal, test = data["cal"], data["test"]
        if record["cal_input_sha256"] != f.array_sha(cal) or record[
            "test_input_sha256"
        ] != f.array_sha(test):
            raise ValueError("Retained input tensor hashes differ")
    details = dict(
        policy="broadband_250Hz_8_30Hz_order4_filtfilt_calibration_EA_pad45",
        ea_sha256=record["ea_sha256"],
        fit_trials="calibration_only",
        numeric_implementation=MIREPNET_VERSION,
        reference_packages=REFERENCE_PACKAGES,
        cal_input_sha256=record["cal_input_sha256"],
        test_input_sha256=record["test_input_sha256"],
        cache_manifest=str(manifest),
        cache_manifest_sha256=f.sha(manifest),
    )
    return torch.as_tensor(cal), torch.as_tensor(test), details


COEFFICIENTS = {
    "bandpass": [
        [
            0.34215228173578044,
            0.0,
            -1.3686091269431218,
            0.0,
            2.0529136904146825,
            0.0,
            -1.3686091269431218,
            0.0,
            0.34215228173578044,
        ],
        [
            1.0,
            -2.0092935719624543,
            -0.15610863144266657,
            1.5573506330401719,
            0.7739946563484987,
            -1.081077973311382,
            -0.4357328000788071,
            0.2336867427365695,
            0.1171809882043158,
        ],
    ],
    "notch": [
        [0.9695312529087462, 0.5992032674528754, 0.9695312529087462],
        [1.0, 0.5992032674528754, 0.9390625058174924],
    ],
}
INITIAL_STATE = {
    "bandpass": [
        -0.34215227842368223,
        -0.3421522850786597,
        1.0264568413474149,
        1.026456846505513,
        -1.0264568413456232,
        -1.0264568449262597,
        0.34215228057367186,
        0.34215228134766545,
    ],
    "notch": [0.030468747091253794, 0.0304687470912538],
}


def retained_filtfilt(x, key):
    """Native default padlen=3*max(len(a),len(b)), odd extension, last axis."""
    b, a = COEFFICIENTS[key]
    zi = np.asarray(INITIAL_STATE[key], dtype=np.float64)
    edge = 3 * max(len(b), len(a))
    if x.shape[-1] <= edge:
        raise ValueError("Native filtfilt padding requires a longer input")
    extended = np.concatenate(
        (2 * x[..., :1] - x[..., edge:0:-1], x, 2 * x[..., -1:] - x[..., -2 : -edge - 2 : -1]),
        axis=-1,
    )
    y, _ = lfilter(b, a, extended, axis=-1, zi=zi * extended[..., :1])
    reverse = y[..., ::-1]
    y, _ = lfilter(b, a, reverse, axis=-1, zi=zi * reverse[..., :1])
    return y[..., ::-1][..., edge:-edge]


def _benchmark_small_student_input(raw, spec):
    """Apply the public 5001 EEGNet Few-shot input recipe to canonical data.

    The shared runner has already selected the four-second, 250-Hz epoch.
    This reproduces the remaining benchmark operations in order: a fourth
    order Butterworth bandpass with zero-phase filtfilt, followed by CAR.
    No EA or per-trial scaling is performed.
    """
    if not isinstance(spec, dict):
        raise TypeError("input_preprocessing must be a mapping")
    target_fs = int(spec.get("target_fs", -1))
    time_length = float(spec.get("time_length", -1))
    low = float(spec.get("l_freq", -1))
    high = float(spec.get("h_freq", -1))
    order = int(spec.get("filter_order", -1))
    zero_phase = spec.get("zero_phase")
    norm_method = str(spec.get("norm_method", "")).lower()
    apply_ea = spec.get("apply_EA")
    if (target_fs, time_length, order, zero_phase, norm_method, apply_ea) != (
        250, 4.0, 4, True, "car", False
    ):
        raise ValueError("Unsupported 5001 student input recipe")
    if not (0.0 < low < high < target_fs / 2):
        raise ValueError("Bandpass frequencies must be ordered below Nyquist")
    data = np.asarray(raw)
    if data.ndim != 3 or data.shape[1:] != (13, 1000):
        raise ValueError(
            f"Expected canonical 5001 input (N, 13, 1000), got {data.shape}"
        )
    data = np.asarray(data, dtype=np.float64)
    b, a = butter(
        order,
        [low / (target_fs / 2), high / (target_fs / 2)],
        btype="band",
    )
    data = filtfilt(b, a, data, axis=-1)
    data -= np.mean(data, axis=1, keepdims=True)
    return torch.as_tensor(data.astype(np.float32))


def prepare_input(name, dataset, split, adapter, input_preprocessing=None):
    if name == "mirepnet":
        return retained_mirepnet_inputs(dataset, split, adapter)
    if input_preprocessing is not None:
        if dataset != "BNCI2015001" or name not in {"eegnet", "adfcnn"}:
            raise ValueError("The benchmark student recipe is only for 5001 EEGNet/ADFCNN")
        cal_raw, test_raw = split["x_cal_raw"], split["x_test_raw"]
        cal = _benchmark_small_student_input(cal_raw, input_preprocessing)
        test = _benchmark_small_student_input(test_raw, input_preprocessing)
        details = dict(
            policy=SMALL_STUDENT_INPUT_VERSION,
            operations=["butterworth_bandpass_filtfilt", "common_average_reference"],
            configuration=input_preprocessing,
            fit_trials="none",
            cal_raw_sha256=f.array_sha(cal_raw),
            test_raw_sha256=f.array_sha(test_raw),
            cal_input_sha256=f.array_sha(cal.numpy()),
            test_input_sha256=f.array_sha(test.numpy()),
        )
        return cal, test, details
    if name != "cbramod":
        return f.prepare_input(name, dataset, split, adapter)
    cfg = adapter.cfg
    filtered = cfg.get("l_freq") is not None or cfg.get("h_freq") is not None
    if filtered and (
        float(cfg["l_freq"]),
        float(cfg["h_freq"]),
        float(cfg["notch_freq"]),
        int(cfg["target_fs"]),
    ) != (0.3, 75.0, 60.0, 200):
        raise ValueError("Outside retained CBraMod filter recipe")

    def transform(raw):
        if not filtered:
            return adapter.preprocess(raw)
        x = np.asarray(raw, dtype=np.float32)[..., :1000]
        x = adapter._resample_to_target(x, 200)
        x = retained_filtfilt(retained_filtfilt(x, "bandpass"), "notch").astype(np.float32)
        if adapter._as_bool(cfg.get("apply_EA", False)):
            raise ValueError("Frozen CBraMod CE does not use EA")
        x = adapter._normalize(x)
        x = (x / float(cfg["scale"])).astype(np.float32)
        return torch.as_tensor(x.reshape(len(x), x.shape[1], 4, 200))

    cal, test = transform(split["x_cal_raw"]), transform(split["x_test_raw"])
    details = dict(
        policy="configured_native_adapter",
        config=cfg,
        numeric_implementation=VERSION,
        filter_reference_packages=REFERENCE_PACKAGES,
        cal_input_sha256=f.array_sha(cal.numpy()),
        test_input_sha256=f.array_sha(test.numpy()),
    )
    return cal, test, details


def numeric_backend():
    import mne
    import scipy

    return dict(
        cbramod_preprocessing=VERSION,
        reference_packages=REFERENCE_PACKAGES,
        mirepnet_preprocessing=MIREPNET_VERSION,
        mirepnet_preprocessing_python=MIREPNET_PYTHON,
        retained_filter_state_sha256=f.digest(
            dict(coefficients=COEFFICIENTS, initial_state=INITIAL_STATE)
        ),
        runtime_packages=dict(numpy=np.__version__, scipy=scipy.__version__, mne=mne.__version__),
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-mirepnet-inputs", required=True, type=Path)
    build_retained_mirepnet_inputs(parser.parse_args().build_mirepnet_inputs)
