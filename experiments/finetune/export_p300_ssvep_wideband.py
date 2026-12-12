"""Export all native sessions using the reference MOABB paradigms, CPU only.

Run with the external dependency overlay, e.g.:
  PYTHONPATH=/data1/llx/BigSmallcollab/cache/moabb_overlay \
    nice -n 10 /home/lixinli/anaconda3/envs/cbramod/bin/python -B -m \
    experiments.finetune.export_p300_ssvep_wideband --direct

Completed exports are verified and reused. A manifest is the completion marker;
partial exports resume from raw downloads and atomically replace output files.
No existing completed source can be overwritten by this entry point.
"""
from __future__ import annotations

from experiments.finetune.p300_ssvep_runtime import configure
configure()

import argparse
from datetime import datetime, timezone
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import mne
import moabb
from moabb.datasets import BNCI2014_008, BNCI2014_009, Nakanishi2015
from moabb.datasets import download as dl
from moabb.paradigms import P300, FilterBankSSVEP
import numpy as np
import pandas as pd
import requests

from data.p300_ssvep_source import SOURCE_ROOTS, file_record, sha256, verify_manifest
from experiments.finetune.p300_ssvep_runtime import configure_torch, resource_record
from experiments.storage import PROJECT_ROOT, require_external_output

REFERENCE = Path("/home/lixinli/EEG-FM-Benchmark")
REFERENCE_FILES = ["datasets/BNCI2014008/Preprocess_Dataset.py",
                   "datasets/BNCI2014009/Preprocess_Dataset.py",
                   "datasets/Dial/Preprocess_Dial.py", "utils/dataset_split.py",
                   "utils/preprocessing.py", "utils/metrics.py"]
DATASETS = {"BNCI2014008": BNCI2014_008, "BNCI2014009": BNCI2014_009,
            "Nakanishi2015": Nakanishi2015}


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    def scalar(item):
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(f"Unsupported JSON value: {type(item)}")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=scalar,
                                    allow_nan=False) + "\n")
    os.replace(temporary, path)


def atomic_npy(path, value):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, value, allow_pickle=False)
    os.replace(temporary, path)


def atomic_csv(path, frame):
    temporary = path.with_name(path.name + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


class AtomicDownloader:
    """Keep MOABB's native paths; use live official mirrors for retired URLs."""
    def __init__(self, root, direct):
        self.root = root.resolve()
        self.session = requests.Session()
        self.session.trust_env = not direct
        self.records = {}

    def __call__(self, url, sign, path=None, force_update=False, verbose=None):
        from mne.utils import _url_to_local_path
        base = self.root / "raw/mne_data"
        destination = Path(_url_to_local_path(url, base / f"MNE-{sign.lower()}-data"))
        destination = Path(str(destination).translate({ord(c): "-" for c in ':*?"<>|'}))
        if not destination.resolve().is_relative_to(base):
            raise ValueError("Download destination escapes raw storage")
        resolved_url = url.replace("http://bnci-horizon-2020.eu/database/data-sets/",
                                   "https://lampx.tugraz.at/~bci/database/")
        resolved_url = resolved_url.replace("https://github.com/mnakanishi/12JFPM_SSVEP/raw/master/",
                                             "https://raw.githubusercontent.com/mnakanishi/12JFPM_SSVEP/master/")
        if force_update:
            raise ValueError("Do not replace existing raw data; use a new source variant")
        if not destination.is_file():
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(destination.name + ".tmp")
            # curl's low-speed timeout also bounds stalled streaming responses.
            # GitHub requires the configured proxy on this host; the BNCI mirror
            # was tested faster directly. Both are official, HTTPS endpoints.
            command = ["curl", "--fail", "--location", "--silent", "--show-error",
                       "--connect-timeout", "15", "--max-time", "180",
                       "--speed-time", "30", "--speed-limit", "1024",
                       "--retry", "2", "--output", str(temporary)]
            direct_host = not self.session.trust_env and "lampx.tugraz.at" in resolved_url
            if direct_host:
                command += ["--noproxy", "*"]
            print(f"Downloading {resolved_url}", flush=True)
            subprocess.run(command + [resolved_url], check=True)
            os.replace(temporary, destination)
        key = str(destination.relative_to(self.root))
        if key not in self.records:
            self.records[key] = {"path": key, "moabb_url": url,
                                 "download_url": resolved_url, **file_record(destination)}
        return str(destination)


def reference_identity():
    return {"root": str(REFERENCE),
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"],
                                               cwd=REFERENCE, text=True).strip(),
            "files": {n: file_record(REFERENCE / n) for n in REFERENCE_FILES}}


def export_dataset(name, direct=False):
    start = time.monotonic()
    root = require_external_output(SOURCE_ROOTS[name])
    root.mkdir(parents=True, exist_ok=True)
    if (root / "manifest.json").exists():
        verify_manifest(root, name)
        print(f"{name}: existing complete export verified; no writes", flush=True)
        return
    for key in ("MNE_DATA", "MNE_DATASETS_BNCI_PATH", "MNE_DATASETS_NAKANISHI_PATH"):
        os.environ[key] = str(root / "raw/mne_data")
    (root / "raw/mne_data").mkdir(parents=True, exist_ok=True)
    downloader = AtomicDownloader(root, direct)
    dl.data_dl = downloader  # transport only; the MOABB signal pipeline is unchanged
    dataset = DATASETS[name]()
    corrections = []
    if name == "Nakanishi2015" and dataset.subject_list == list(range(1, 10)):
        # MOABB <=1.4.3 omits s10 through range(1, 10). Upstream fixed this to
        # range(1, 11). Do not change any installed source or signal processing.
        dataset.subject_list = list(range(1, 11))
        corrections.append({"operation": "include_subject_10", "before": list(range(1, 10)),
                            "after": dataset.subject_list,
                            "evidence": "https://github.com/NeuroTechX/moabb/blob/develop/moabb/datasets/ssvep_nakanishi.py"})
    paradigm = (FilterBankSSVEP(filters=[[1, 70]], baseline=None) if name == "Nakanishi2015"
                else P300(fmin=0.1, fmax=75))
    stage = root / ".export_tmp"
    stage.mkdir(exist_ok=True)
    parts, frames, string_parts, raw_shapes, raw_info = [], [], [], [], []
    channels = None
    offset = 0
    for subject in dataset.subject_list:
        raws = dataset.get_data(subjects=[subject])
        for session, runs in raws[subject].items():
            for run, raw in runs.items():
                actual = [raw.ch_names[i] for i in mne.pick_types(raw.info, eeg=True, stim=False)]
                if channels is None:
                    channels = actual
                if actual != channels or raw.info["sfreq"] != 256:
                    raise ValueError(f"Inconsistent channels/rate at {subject}/{session}/{run}")
                raw_info.append({"subject": subject, "session": session, "run": run,
                                 "channels": actual, "sfreq": raw.info["sfreq"],
                                 "samples": raw.n_times})
        del raws, raw
        gc.collect()
        X, strings, meta = paradigm.get_data(dataset, subjects=[subject],
                                              cache_config={"save_raw": False,
                                                            "save_epochs": False,
                                                            "save_array": False})
        raw_shapes.append(list(X.shape))
        if X.ndim == 4 and X.shape[-1] == 1:
            X = np.squeeze(X, axis=-1)
        if X.ndim != 3 or X.shape[1] != len(channels):
            raise ValueError(f"Unsupported MOABB array shape: {X.shape}")
        dtype = np.load("/data1/llx/BNCI2014001/wide_fre_band/X.npy",
                        mmap_mode="r", allow_pickle=False).dtype
        part = stage / f"subject_{subject:02d}.npy"
        atomic_npy(part, X.astype(dtype, copy=False))
        parts.append(part)
        strings = np.asarray(strings, dtype=str)
        string_parts.append(strings)
        meta = meta.reset_index(drop=True)
        meta["session"] = meta["session"].astype(str)
        meta["run"] = meta["run"].astype(str)
        meta["native_session"] = meta["session"]
        meta["benchmark_session"] = meta["session"].replace({"0": "0train"}) if name.startswith("BNCI") else meta["session"]
        meta["event_ordinal"] = meta.groupby(["subject", "session", "run"], sort=False).cumcount()
        meta["source_row"] = np.arange(offset, offset + len(X))
        meta["class_name"] = strings
        meta["native_fs_hz"] = 256
        meta["n_channels"] = X.shape[1]
        meta["n_samples"] = X.shape[2]
        # These datasets have exactly one downloaded MAT file per subject.
        records = list(downloader.records.values())
        subject_record = next(r for r in records if Path(r["path"]).name == (
            f"s{subject}.mat" if name == "Nakanishi2015" else
            f"A{subject:02d}{'S' if name == 'BNCI2014009' else ''}.mat"))
        meta["raw_file"] = subject_record["path"]
        meta["raw_file_sha256"] = subject_record["sha256"]
        meta["trial_uid"] = [f"{name}|{subject_record['sha256']}|sub-{subject:02d}|session-{s}|run-{r}|event-{e:06d}"
                             for s, r, e in zip(meta.session, meta.run, meta.event_ordinal)]
        frames.append(meta)
        offset += len(X)
        print(f"{name} subject {subject}: {X.shape}, native sessions {meta.session.unique().tolist()}", flush=True)
        del X
        gc.collect()
    labels = np.concatenate(string_parts)
    class_map = ({str(s): i for i, s in enumerate(sorted(np.unique(labels)))} if name == "Nakanishi2015"
                 else {"Target": 0, "NonTarget": 1})
    y = np.array([class_map[s] for s in labels], dtype=np.int64)
    meta = pd.concat(frames, ignore_index=True)
    meta["label_id"] = y
    tail = np.load(parts[0], mmap_mode="r").shape[1:]
    shape = (offset, *tail)
    temporary = root / "X.npy.tmp"
    output = np.lib.format.open_memmap(temporary, mode="w+", dtype=dtype, shape=shape)
    pos = 0
    finite, zero_variance = True, 0
    for part in parts:
        chunk = np.load(part, mmap_mode="r", allow_pickle=False)
        output[pos:pos + len(chunk)] = chunk
        for begin in range(0, len(chunk), 256):
            block = chunk[begin:begin + 256]
            finite = finite and bool(np.isfinite(block).all())
            zero_variance += int(np.count_nonzero(np.var(block, axis=-1) == 0))
        pos += len(chunk)
    output.flush()
    del output, chunk
    if not finite or zero_variance:
        raise ValueError(f"Invalid EEG: finite={finite}, zero variance trial/channels={zero_variance}")
    os.replace(temporary, root / "X.npy")
    atomic_npy(root / "y.npy", y)
    atomic_npy(root / "labels.npy", labels)
    atomic_csv(root / "trials.csv", meta)
    atomic_csv(root / "meta.csv", meta)
    counts = meta.groupby(["subject", "session", "class_name"], sort=True).size().reset_index(name="count").to_dict("records")
    verification = {"all_finite": finite, "zero_variance_trial_channels": zero_variance,
                    "unique_trial_uids": not bool(meta.trial_uid.duplicated().any()),
                    "per_subject_session_class_counts": counts,
                    "subject_count": meta.subject.nunique(),
                    "session_counts": meta.groupby("session").size().to_dict(),
                    "class_counts": meta.groupby("class_name").size().to_dict(),
                    "shape": list(shape), "passed": True}
    atomic_json(root / "verification.json", verification)
    layout = (f"# {name} data layout\n\nActive reusable broadband source: `wide_fre_band/`.\n\n"
              f"MOABB {moabb.__version__}; {type(paradigm).__name__}; native 256 Hz, "
              f"all native sessions, {dtype.name} microvolt epochs, shape {shape}.\n\n"
              "`X.npy`: trials/channels/time; `y.npy`: integer IDs; `labels.npy`: MOABB strings.\n"
              "`trials.csv` and `meta.csv`: identical complete row identity and native session/run metadata.\n"
              "`raw/mne_data/`: original MAT downloads in MOABB paths. `manifest.json`: parameters, "
              "versions, raw/exported SHA-256 and sizes, raw/canonical shapes and reference identity.\n"
              "`verification.json`: finite/variance/identity and count checks.\n\n"
              "Native numeric sessions are preserved. The P300 benchmark selection `0train` "
              "is an explicit alias of native `0`, recorded in the manifest; no sessions are dropped.\n"
              "The Nakanishi subject-10 inclusion correction is recorded when needed.\n"
              "See the checkout's docs/p300_ssvep_dataset_reproduction.md for commands and limitations.\n")
    layout_path = root.parent / "DATA_LAYOUT.md"
    layout_path.with_suffix(".md.tmp").write_text(layout)
    os.replace(layout_path.with_suffix(".md.tmp"), layout_path)
    exports = ["X.npy", "y.npy", "labels.npy", "trials.csv", "meta.csv", "verification.json"]
    manifest = {"schema_version": 1, "dataset": name, "alias": "Dial" if name == "Nakanishi2015" else None,
                "created_utc": datetime.now(timezone.utc).isoformat(), "all_sessions": True,
                "shape": list(shape), "dtype": dtype.name, "units": "microvolt",
                "channels": channels, "channel_count": len(channels), "native_fs_hz": 256,
                "dataset_event_interval_s": dataset.interval,
                "paradigm": type(paradigm).__name__,
                "paradigm_parameters": ({"filters": [[1, 70]], "baseline": None} if name == "Nakanishi2015"
                                         else {"fmin": 0.1, "fmax": 75}),
                "paradigm_tmin_s": paradigm.tmin, "paradigm_tmax_s": paradigm.tmax,
                "baseline": paradigm.baseline, "resample": paradigm.resample,
                "raw_moabb_shape": [offset, *raw_shapes[0][1:]], "per_subject_raw_shapes": raw_shapes,
                "canonical_shape": list(shape), "squeezed_axis": -1 if len(raw_shapes[0]) == 4 else None,
                "class_map": class_map, "session_counts": verification["session_counts"],
                "benchmark_session_aliases": {"0train": "0"} if name.startswith("BNCI") else {},
                "raw_run_info": raw_info, "compatibility_corrections": corrections,
                "moabb_version": moabb.__version__, "mne_version": mne.__version__,
                "versions": {n: importlib.metadata.version(n) for n in
                             ["numpy", "scipy", "scikit-learn", "pandas", "torch", "pyriemann", "mne-bids"]},
                "files": {n: file_record(root / n) for n in exports},
                "raw_files": list(downloader.records.values()), "data_layout": file_record(layout_path),
                "reference": reference_identity(), "export_script_sha256": sha256(Path(__file__)),
                "resource_policy": resource_record(), "command": sys.argv,
                "network_mode": "BNCI_direct_GitHub_proxy" if direct else "environment_proxy",
                "elapsed_seconds": time.monotonic() - start}
    atomic_json(root / "manifest.json", manifest)
    verify_manifest(root, name)
    for part in parts:
        part.unlink()
    stage.rmdir()
    print(f"{name}: verified {shape}; manifest {sha256(root / 'manifest.json')}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=list(DATASETS), default=list(DATASETS))
    parser.add_argument("--direct", action="store_true", help="Bypass proxy for official raw mirrors")
    args = parser.parse_args()
    configure_torch()
    mne.set_log_level("ERROR")
    for name in args.datasets:
        export_dataset(name, args.direct)


if __name__ == "__main__":
    main()
