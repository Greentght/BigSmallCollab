"""Verified, leak-free SEED (Session 1) and EEGMAT loaders aligned with EEG-FM-Compass.

Raw files under /data1/zchen/SEED and /data1/hust_bciml_eegdata/mental-arithmetic
are read strictly read-only. Cached broadband numpy exports and SHA-256 manifests
are written strictly under external storage (/data1/llx/BigSmallcollab/...).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re

import mne
import numpy as np
import pandas as pd
import scipy.io as sio

from experiments.storage import DATA_CACHE_ROOT, PROJECT_ROOT, require_external_output

mne.set_log_level("ERROR")

SEED_RAW_DIR = Path("/data1/zchen/SEED/Preprocessed_EEG")
SEED_CHANNEL_XLSX = Path("/data1/zchen/SEED/channel-order.xlsx")
EEGMAT_RAW_DIR = Path(
    "/data1/hust_bciml_eegdata/mental-arithmetic/physionet.org/files/eegmat/1.0.0"
)

SOURCE_CACHE_ROOT = require_external_output(
    DATA_CACHE_ROOT / "seed_eegmat_baselines_v1/sources"
)

SEED_CH_NAMES = [
    "FP1", "FPZ", "FP2", "AF3", "AF4", "F7", "F5", "F3", "F1", "FZ", "F2", "F4", "F6", "F8",
    "FT7", "FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6", "FT8", "T7", "C5", "C3", "C1",
    "CZ", "C2", "C4", "C6", "T8", "TP7", "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6",
    "TP8", "P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8", "PO7", "PO5", "PO3", "POZ",
    "PO4", "PO6", "PO8", "CB1", "O1", "OZ", "O2", "CB2",
]
SEED_FIXED_LABELS = [1, 0, -1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 0, 1, -1]
SEED_LABEL_MAP = {-1: 0, 0: 1, 1: 2}  # negative=0, neutral=1, positive=2
SEED_CLASS_NAMES = {0: "negative", 1: "neutral", 2: "positive"}

EEGMAT_CH_NAMES = [
    "Fp1", "Fp2", "F3", "F4", "F7", "F8", "T3", "T4", "C3", "C4",
    "T5", "T6", "P3", "P4", "O1", "O2", "Fz", "Cz", "Pz",
]
EEGMAT_CLASS_NAMES = {0: "rest", 1: "arithmetic"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    )
    tmp.replace(path)


def _extract_trial_number(key: str) -> int:
    nums = re.findall(r"\d+", key)
    if not nums:
        raise ValueError(f"Cannot parse trial index from SEED key: {key!r}")
    return int(nums[0])


@dataclass
class BenchmarkSource:
    dataset_name: str
    eeg_data: np.ndarray        # (N, C, T) float32 in microvolts (uV)
    labels: np.ndarray          # (N,) int64
    metadata: pd.DataFrame      # subject, session, trial, segment, usage, trial_uid, source_row
    channel_names: list[str]
    sampling_rate: int
    duration_seconds: float
    num_classes: int
    manifest: dict
    manifest_sha256: str

    @property
    def subject_ids(self) -> np.ndarray:
        return self.metadata["subject"].to_numpy(dtype=np.int64)

    @property
    def usage(self) -> np.ndarray | None:
        if "usage" not in self.metadata.columns:
            return None
        vals = self.metadata["usage"].to_numpy()
        if pd.isna(vals).all():
            return None
        return vals.astype(str)


def _export_seed(cache_dir: Path) -> Path:
    """Export SEED Session 1 (15 subjects x 15 movie clips, 1s @ 200Hz, uV)."""
    cache_dir = require_external_output(cache_dir)
    manifest_path = cache_dir / "manifest.json"
    if manifest_path.is_file() and (cache_dir / "X.npy").is_file():
        return cache_dir

    if not SEED_RAW_DIR.is_dir():
        raise FileNotFoundError(f"SEED raw directory not found: {SEED_RAW_DIR}")

    # Verify channel order against channel-order.xlsx when available
    if SEED_CHANNEL_XLSX.is_file():
        import openpyxl
        wb = openpyxl.load_workbook(SEED_CHANNEL_XLSX, data_only=True)
        ws = wb.active
        xlsx_ch = [str(r[0]).strip().upper() for r in ws.iter_rows(values_only=True) if r and r[0] is not None]
        if xlsx_ch != SEED_CH_NAMES:
            raise ValueError(f"SEED channel-order.xlsx mismatch: {xlsx_ch[:10]} vs {SEED_CH_NAMES[:10]}")

    # Verify label.mat matches SEED_FIXED_LABELS
    label_mat = SEED_RAW_DIR / "label.mat"
    if label_mat.is_file():
        mat_labels = sio.loadmat(label_mat)["label"].reshape(-1).astype(int).tolist()
        if mat_labels != SEED_FIXED_LABELS:
            raise ValueError(f"SEED label.mat mismatch: {mat_labels} != {SEED_FIXED_LABELS}")

    subject_files: dict[int, list[tuple[str, str]]] = {}
    for f in sorted(SEED_RAW_DIR.glob("*.mat")):
        m = re.match(r"^(\d+)_(\d{8})\.mat$", f.name)
        if m:
            subject_files.setdefault(int(m.group(1)), []).append((f.name, m.group(2)))
    if sorted(subject_files.keys()) != list(range(1, 16)):
        raise ValueError(f"Expected SEED subjects 1..15, got {sorted(subject_files.keys())}")

    fs = 200
    seg_samples = 200  # 1 second, matching EEG-FM-Benchmark SEED/Preprocess_Dataset.py
    all_segments = []
    rows = []
    raw_records = []

    for sid in sorted(subject_files.keys()):
        files_sorted = sorted(subject_files[sid], key=lambda pair: pair[1])
        if len(files_sorted) != 3:
            raise ValueError(f"SEED subject {sid} expected 3 sessions, got {len(files_sorted)}")
        mat_name, date_str = files_sorted[0]  # Session 1 (chronologically earliest)
        mat_path = SEED_RAW_DIR / mat_name
        raw_records.append({"subject": sid, "file": str(mat_path), "date": date_str, "bytes": mat_path.stat().st_size})
        mat = sio.loadmat(mat_path)
        eeg_keys = [
            k for k, v in mat.items()
            if not k.startswith("__") and isinstance(v, np.ndarray) and v.ndim == 2
            and (v.shape[0] == 62 or v.shape[1] == 62)
        ]
        eeg_keys = sorted(eeg_keys, key=_extract_trial_number)
        if len(eeg_keys) != 15:
            raise ValueError(f"SEED {mat_name}: expected 15 trials, got {len(eeg_keys)}")

        # Exact EEG-FM-Benchmark usage rule: per subject, per emotion class,
        # first trial (trials 1, 2, 3) = train; remaining 12 trials (4..15) = test.
        seen_class_train: set[int] = set()
        for trial_idx, key in enumerate(eeg_keys, start=1):
            arr = np.asarray(mat[key], dtype=np.float32)
            if arr.shape[0] != 62:
                arr = arr.T
            if arr.shape[0] != 62:
                raise ValueError(f"Unexpected SEED shape {arr.shape} in {mat_name}:{key}")
            raw_lbl = SEED_FIXED_LABELS[trial_idx - 1]
            lbl = SEED_LABEL_MAP[raw_lbl]
            if lbl not in seen_class_train:
                seen_class_train.add(lbl)
                usage = "train"
            else:
                usage = "test"
            n_seg = arr.shape[1] // seg_samples
            trimmed = arr[:, : n_seg * seg_samples].reshape(62, n_seg, seg_samples).transpose(1, 0, 2)
            all_segments.append(np.ascontiguousarray(trimmed, dtype=np.float32))
            for seg_idx in range(n_seg):
                rows.append({
                    "subject": sid,
                    "session": 1,
                    "date": date_str,
                    "trial": trial_idx,
                    "segment": seg_idx,
                    "label_id": lbl,
                    "original_label": raw_lbl,
                    "class_name": SEED_CLASS_NAMES[lbl],
                    "usage": usage,
                    "trial_uid": f"SEED_s{sid:02d}_sess1_t{trial_idx:02d}_seg{seg_idx:04d}",
                })

    X = np.concatenate(all_segments, axis=0).astype(np.float32, copy=False)
    meta = pd.DataFrame(rows)
    meta["source_row"] = np.arange(len(meta), dtype=np.int64)
    y = meta["label_id"].to_numpy(dtype=np.int64)

    if not np.isfinite(X).all():
        raise ValueError("Non-finite values in exported SEED array")
    if X.shape[1:] != (62, 200) or len(X) != len(meta):
        raise ValueError(f"Unexpected SEED export shape: {X.shape}")

    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(cache_dir / "X.npy", X)
    np.save(cache_dir / "y.npy", y)
    meta.to_csv(cache_dir / "trials.csv", index=False)

    manifest = {
        "schema_version": 1,
        "dataset": "SEED",
        "raw_root": str(SEED_RAW_DIR),
        "sessions": [1],
        "channels": SEED_CH_NAMES,
        "native_fs_hz": fs,
        "duration_seconds": 1.0,
        "num_subjects": 15,
        "num_classes": 3,
        "units": "uV",
        "shape": list(X.shape),
        "dtype": X.dtype.name,
        "class_names": SEED_CLASS_NAMES,
        "split_protocol": "EEG-FM-Compass few-shot: Session 1, first video per class (trials 1,2,3) train, remaining 12 videos (trials 4..15) test",
        "raw_files": raw_records,
        "files": {
            name: {"bytes": (cache_dir / name).stat().st_size, "sha256": sha256(cache_dir / name)}
            for name in ("X.npy", "y.npy", "trials.csv")
        },
    }
    _atomic_write_json(manifest_path, manifest)
    return cache_dir


def _export_eegmat(cache_dir: Path) -> Path:
    """Export EEGMAT (36 subjects x 30 segments, 4s @ 500Hz, 19 EEG channels, uV)."""
    cache_dir = require_external_output(cache_dir)
    manifest_path = cache_dir / "manifest.json"
    if manifest_path.is_file() and (cache_dir / "X.npy").is_file():
        return cache_dir

    if not EEGMAT_RAW_DIR.is_dir():
        raise FileNotFoundError(f"EEGMAT raw directory not found: {EEGMAT_RAW_DIR}")

    fs = 500
    seg_duration = 4
    seg_samples = fs * seg_duration  # 2000 samples
    all_segments = []
    rows = []
    raw_records = []

    for sid in range(36):
        for suffix, lbl in (("_1", 0), ("_2", 1)):
            fp = EEGMAT_RAW_DIR / f"Subject{sid:02d}{suffix}.edf"
            if not fp.is_file():
                raise FileNotFoundError(f"Missing EEGMAT EDF file: {fp}")
            raw_records.append({"subject": sid, "file": str(fp), "bytes": fp.stat().st_size})
            raw = mne.io.read_raw_edf(str(fp), preload=True, verbose=False)
            if int(round(raw.info["sfreq"])) != fs:
                raise ValueError(f"Expected 500Hz in {fp}, got {raw.info['sfreq']}")
            raw.rename_channels({ch: ch.replace("EEG ", "") for ch in raw.ch_names})
            raw.pick(EEGMAT_CH_NAMES)
            # Reorder strictly to EEGMAT_CH_NAMES
            raw.reorder_channels(EEGMAT_CH_NAMES)
            if raw.ch_names != EEGMAT_CH_NAMES:
                raise ValueError(f"Channel order mismatch in {fp}: {raw.ch_names}")

            # Exact EEG-FM-Benchmark Preprocess_EEGMAT.py windowing:
            # _1 (rest): last 60s; _2 (arithmetic): first 60s.
            if suffix == "_1":
                start_idx = int((raw.n_times / fs - 60) * fs)
                data_v = raw.get_data(start=start_idx)
            else:
                data_v = raw.get_data(stop=int(60 * fs))

            # Convert Volts -> microvolts (uV) to match canonical BigSmallCollab units
            data_uv = (data_v * 1e6).astype(np.float32)
            n_seg = data_uv.shape[1] // seg_samples
            if n_seg != 15:
                raise ValueError(f"Expected 15 segments in {fp}, got {n_seg}")
            segs = data_uv[:, : n_seg * seg_samples].reshape(19, n_seg, seg_samples).transpose(1, 0, 2)
            all_segments.append(np.ascontiguousarray(segs, dtype=np.float32))
            for seg_idx in range(n_seg):
                rows.append({
                    "subject": sid,
                    "session": 1,
                    "trial": lbl + 1,  # 1=rest recording, 2=arithmetic recording
                    "segment": seg_idx,
                    "label_id": lbl,
                    "class_name": EEGMAT_CLASS_NAMES[lbl],
                    "usage": "",
                    "trial_uid": f"EEGMAT_s{sid:02d}_c{lbl}_seg{seg_idx:02d}",
                })

    X = np.concatenate(all_segments, axis=0).astype(np.float32, copy=False)
    meta = pd.DataFrame(rows)
    meta["source_row"] = np.arange(len(meta), dtype=np.int64)
    y = meta["label_id"].to_numpy(dtype=np.int64)

    if not np.isfinite(X).all():
        raise ValueError("Non-finite values in exported EEGMAT array")
    if X.shape != (36 * 30, 19, 2000):
        raise ValueError(f"Unexpected EEGMAT export shape: {X.shape}")

    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(cache_dir / "X.npy", X)
    np.save(cache_dir / "y.npy", y)
    meta.to_csv(cache_dir / "trials.csv", index=False)

    manifest = {
        "schema_version": 1,
        "dataset": "EEGMAT",
        "raw_root": str(EEGMAT_RAW_DIR),
        "channels": EEGMAT_CH_NAMES,
        "native_fs_hz": fs,
        "duration_seconds": 4.0,
        "num_subjects": 36,
        "num_classes": 2,
        "units": "uV",
        "unit_scale_from_edf_volts": 1e6,
        "shape": list(X.shape),
        "dtype": X.dtype.name,
        "class_names": EEGMAT_CLASS_NAMES,
        "split_protocol": "EEG-FM-Compass few-shot: chronological contiguous 60% per class (segments 0..8 train, 9..14 test; no shuffle)",
        "raw_files": raw_records,
        "files": {
            name: {"bytes": (cache_dir / name).stat().st_size, "sha256": sha256(cache_dir / name)}
            for name in ("X.npy", "y.npy", "trials.csv")
        },
    }
    _atomic_write_json(manifest_path, manifest)
    return cache_dir


def verify_manifest(cache_dir: Path, dataset: str) -> dict:
    cache_dir = Path(cache_dir).resolve()
    if cache_dir.is_relative_to(PROJECT_ROOT):
        raise ValueError(f"Dataset cache inside checkout is forbidden: {cache_dir}")
    manifest = json.loads((cache_dir / "manifest.json").read_text())
    if manifest.get("dataset") != dataset or manifest.get("schema_version") != 1:
        raise ValueError(f"Unexpected manifest identity for {dataset}")
    for name in ("X.npy", "y.npy", "trials.csv"):
        rec = manifest["files"][name]
        fp = cache_dir / name
        if fp.stat().st_size != rec["bytes"] or sha256(fp) != rec["sha256"]:
            raise ValueError(f"Manifest integrity mismatch: {fp}")
    return manifest


def load_source(dataset: str, *, cache_root: Path | None = None) -> BenchmarkSource:
    if dataset not in ("SEED", "EEGMAT"):
        raise ValueError(f"Unsupported dataset: {dataset}")
    root = require_external_output((cache_root or SOURCE_CACHE_ROOT) / dataset)
    if not (root / "manifest.json").is_file():
        if dataset == "SEED":
            _export_seed(root)
        else:
            _export_eegmat(root)
    manifest = verify_manifest(root, dataset)
    X = np.load(root / "X.npy", mmap_mode="r", allow_pickle=False)
    y = np.load(root / "y.npy", allow_pickle=False)
    meta = pd.read_csv(root / "trials.csv", keep_default_na=False)
    if list(X.shape) != manifest["shape"] or len(X) != len(y) or len(y) != len(meta):
        raise ValueError("Exported array/metadata length mismatch")
    if not np.array_equal(y, meta["label_id"].to_numpy(dtype=np.int64)):
        raise ValueError("y.npy and trials.csv label_id disagree")
    if meta["trial_uid"].duplicated().any():
        raise ValueError("Duplicate trial_uid detected")
    return BenchmarkSource(
        dataset_name=dataset,
        eeg_data=X,
        labels=y,
        metadata=meta,
        channel_names=list(manifest["channels"]),
        sampling_rate=int(manifest["native_fs_hz"]),
        duration_seconds=float(manifest["duration_seconds"]),
        num_classes=int(manifest["num_classes"]),
        manifest=manifest,
        manifest_sha256=sha256(root / "manifest.json"),
    )


def split_fewshot(source: BenchmarkSource) -> list[dict]:
    """Exact EEG-FM-Compass few-shot split with strict zero-leakage verification."""
    meta = source.metadata
    ids = source.subject_ids
    labels = source.labels
    splits = []

    for fold_idx, subject in enumerate(sorted(np.unique(ids).tolist())):
        subj_mask = ids == subject
        if source.dataset_name == "SEED":
            usage = meta["usage"].to_numpy(dtype=str)
            train_mask = subj_mask & (usage == "train")
            test_mask = subj_mask & (usage == "test")
            split_method = "Fewshot-by-usage"
        elif source.dataset_name == "EEGMAT":
            train_mask = np.zeros(len(ids), dtype=bool)
            test_mask = np.zeros(len(ids), dtype=bool)
            subj_indices = np.flatnonzero(subj_mask)
            for lbl in sorted(np.unique(labels[subj_indices]).tolist()):
                grp = subj_indices[labels[subj_indices] == lbl]
                n_tr = max(1, int(len(grp) * 0.6))
                if n_tr >= len(grp):
                    raise ValueError(f"EEGMAT subject {subject} class {lbl} has no test trials")
                train_mask[grp[:n_tr]] = True
                test_mask[grp[n_tr:]] = True
            split_method = "Fewshot-60%"
        else:
            raise ValueError(source.dataset_name)

        splits.append({
            "subject_id": int(subject),
            "fold_idx": int(fold_idx),
            "train_mask": train_mask,
            "test_mask": test_mask,
            "split_method": split_method,
        })

    audit = verify_no_leakage(source, splits)
    for sp in splits:
        sp["leakage_audit"] = audit["per_subject"][int(sp["subject_id"])]
    return splits


def verify_no_leakage(source: BenchmarkSource, splits: list[dict]) -> dict:
    """Hard programmatic verification of zero trial/video/session/chronological leakage."""
    meta = source.metadata
    per_subject = {}
    for sp in splits:
        sid = int(sp["subject_id"])
        tr = sp["train_mask"]
        te = sp["test_mask"]
        if np.any(tr & te):
            raise ValueError(f"LEAKAGE: train/test mask overlap on {source.dataset_name} s{sid}")
        subj_mask = source.subject_ids == sid
        if not np.array_equal(tr | te, subj_mask):
            raise ValueError(f"Incomplete/cross-subject mask on {source.dataset_name} s{sid}")
        tr_meta = meta.loc[tr]
        te_meta = meta.loc[te]
        if set(tr_meta["subject"].unique()) != {sid} or set(te_meta["subject"].unique()) != {sid}:
            raise ValueError(f"Cross-subject contamination on {source.dataset_name} s{sid}")
        if set(tr_meta["label_id"].unique()) != set(range(source.num_classes)):
            raise ValueError(f"Missing class in train split on {source.dataset_name} s{sid}")
        if set(te_meta["label_id"].unique()) != set(range(source.num_classes)):
            raise ValueError(f"Missing class in test split on {source.dataset_name} s{sid}")

        if source.dataset_name == "SEED":
            if set(tr_meta["session"].unique()) != {1} or set(te_meta["session"].unique()) != {1}:
                raise ValueError(f"SEED multi-session leakage on s{sid}")
            tr_trials = sorted(int(x) for x in tr_meta["trial"].unique())
            te_trials = sorted(int(x) for x in te_meta["trial"].unique())
            overlap = sorted(set(tr_trials) & set(te_trials))
            if overlap or tr_trials != [1, 2, 3] or te_trials != list(range(4, 16)):
                raise ValueError(
                    f"SEED video leakage or split mismatch on s{sid}: "
                    f"train={tr_trials}, test={te_trials}, overlap={overlap}"
                )
            per_subject[sid] = {
                "n_train": int(tr.sum()),
                "n_test": int(te.sum()),
                "train_videos": tr_trials,
                "test_videos": te_trials,
                "video_overlap": overlap,
                "sessions": [1],
                "passed": True,
            }
        elif source.dataset_name == "EEGMAT":
            class_bounds = {}
            for lbl in (0, 1):
                tr_segs = sorted(int(x) for x in tr_meta.loc[tr_meta["label_id"] == lbl, "segment"])
                te_segs = sorted(int(x) for x in te_meta.loc[te_meta["label_id"] == lbl, "segment"])
                if not tr_segs or not te_segs or max(tr_segs) >= min(te_segs):
                    raise ValueError(
                        f"EEGMAT chronological leakage on s{sid} class {lbl}: "
                        f"train={tr_segs}, test={te_segs}"
                    )
                class_bounds[str(lbl)] = {
                    "train_segments": [min(tr_segs), max(tr_segs)],
                    "test_segments": [min(te_segs), max(te_segs)],
                    "strictly_chronological": True,
                }
            per_subject[sid] = {
                "n_train": int(tr.sum()),
                "n_test": int(te.sum()),
                "class_segment_bounds": class_bounds,
                "passed": True,
            }
    return {
        "dataset": source.dataset_name,
        "num_subjects_checked": len(per_subject),
        "all_passed": True,
        "per_subject": per_subject,
    }


if __name__ == "__main__":
    for ds in ("SEED", "EEGMAT"):
        src = load_source(ds)
        sps = split_fewshot(src)
        print(
            f"{ds}: shape={tuple(src.eeg_data.shape)} fs={src.sampling_rate}Hz "
            f"subjects={len(sps)} s0=(train={int(sps[0]['train_mask'].sum())}, "
            f"test={int(sps[0]['test_mask'].sum())}) std={float(np.std(src.eeg_data[:32])):.2f}uV "
            f"leakage_audit=PASS"
        )
