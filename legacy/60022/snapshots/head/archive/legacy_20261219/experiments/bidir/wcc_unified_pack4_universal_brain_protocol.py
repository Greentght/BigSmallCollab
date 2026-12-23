"""Frozen 15-pairing Universal Brain WCC Unified-Pack4 v4 & baseline comparison protocol.

Decouples Stage 1 (Universal Brain teacher + dual detached UnifiedPack4 probes in
`universal_brain` env, PyTorch 2.6) from Stage 2 (IFNet/EEGNet/ADFCNN distillation
in retained `labram` env, PyTorch 2.1.0+cu118) via SHA256-verified NumPy target caches,
guaranteeing exact 0-KD parity against the frozen MI Student CE reference registry.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

import config
from experiments.storage import DATA_CACHE_ROOT, REPORTS_ROOT, RESULTS_ROOT, require_external_output, require_report_output

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TAG = "wcc_unified_pack4_universal_brain_v1"
PARAMETERS = PROJECT_ROOT / "configs/methods/wcc_unified_pack4_universal_brain_v1.yaml"
PROTOCOL_YAML = PROJECT_ROOT / "configs/protocols/fewshot_fixed.yaml"
REGISTRY = REPORTS_ROOT / "fixed_ce_reference_v1/source_registry.json"
CE_PARAMETERS = PROJECT_ROOT / "configs/experiments/fewshot_ce_fixed.yaml"
STUDENT_NAMES = {"ifnet": "IFNet", "eegnet": "EEGNet", "adfcnn": "ADFCNN"}
V4_45_SUMMARY = REPORTS_ROOT / "wcc_unified_pack4_all45_100_v4/summary.json"

ROOT = require_external_output(RESULTS_ROOT / "bidir" / TAG)
CACHE = require_external_output(DATA_CACHE_ROOT / TAG)
REPORT = require_report_output(REPORTS_ROOT / TAG / "summary.json").parent

TEACHER = "universal_brain"
STUDENTS = ("ifnet", "eegnet", "adfcnn")
DATASETS = {
    "BNCI2014001": 9,
    "BNCI2014001-4": 9,
    "BNCI2014004": 9,
    "BNCI2015001": 12,
    "AlexMI": 8,
}
SEEDS = (666, 667, 668)
ARMS = (
    "direct_fc_kd_gated",
    "aux_fc_kd_folded",
    "wcc_default_folded",
    "wcc_unified_pack4_v4_folded",
)
DIAGNOSTIC_EPOCHS = (1, 10, 20, 50, 100)
THREAD_KEYS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BIGSMALLCOLLAB_CPU_THREADS",
)
CODE = (
    "collab/unified_pack4_probe.py",
    "experiments/bidir/wcc_unified_pack4_universal_brain_protocol.py",
    "experiments/bidir/run_ubm_teacher_targets.py",
    "experiments/bidir/run_wcc_unified_pack4_universal_brain.py",
)


def sha(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read(path: str | Path):
    return json.loads(Path(path).read_text())


def write_json(path: str | Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def uid_hash(uids) -> str:
    return digest([str(u) for u in uids])


def load_parameters() -> dict:
    doc = yaml.safe_load(PARAMETERS.read_text())
    banned = {"results", "scores", "accuracy", "balanced_accuracy", "history",
              "search_history", "provenance", "source_registry", "output_root", "report_root"}

    def walk(node):
        if isinstance(node, dict):
            if banned.intersection(node):
                raise ValueError(f"Banned keys in parameter YAML: {banned.intersection(node)}")
            for child in node.values():
                walk(child)
        elif isinstance(node, list):
            for child in node:
                walk(child)

    walk(doc)
    if doc["teacher_name"] != TEACHER or tuple(doc["students"]) != STUDENTS:
        raise ValueError("Unexpected teacher or student list in YAML")
    if doc["datasets"] != DATASETS or tuple(doc["seeds"]) != SEEDS:
        raise ValueError("Unexpected dataset or seed list in YAML")
    if tuple(doc["arms"].keys()) != ARMS:
        raise ValueError("Unexpected arm list in YAML")
    return doc


def load_protocol() -> dict:
    p = yaml.safe_load(PROTOCOL_YAML.read_text())
    if (
        p["seeds"] != list(SEEDS)
        or p["calibration_fraction"] != 0.3
        or p["test_fraction"] != 0.7
        or p["cpu_threads"] != 1
        or p["dataloader_workers"] != 0
        or p["sample_rate"] != 250
        or p["time_seconds"] != 4.0
    ):
        raise ValueError("Unsupported fixed fewshot protocol")
    return p


def map_teacher_epoch(student_epoch_0based: int, teacher_epochs: int = 40, student_epochs: int = 100) -> int:
    if teacher_epochs < 1 or student_epochs < 1:
        raise ValueError("Positive epoch counts required")
    if not (0 <= student_epoch_0based < student_epochs):
        raise ValueError(f"student_epoch {student_epoch_0based} out of range [0, {student_epochs})")
    return min(teacher_epochs - 1, (student_epoch_0based * teacher_epochs) // student_epochs)


def groups() -> list[dict]:
    return [
        dict(dataset=ds, subject=s, seed=sd)
        for ds, n_sub in DATASETS.items()
        for s in range(n_sub)
        for sd in SEEDS
    ]


def ref_key(student: str, dataset: str, subject: int, seed: int) -> str:
    return f"{student}:{dataset}:{subject}:{seed}"


def target_base(dataset: str, subject: int, seed: int) -> Path:
    return require_external_output(CACHE / "targets" / dataset / f"s{subject}_seed{seed}")


def target_npz(dataset: str, subject: int, seed: int) -> Path:
    return target_base(dataset, subject, seed).with_suffix(".npz")


def target_manifest(dataset: str, subject: int, seed: int) -> Path:
    return target_base(dataset, subject, seed).with_suffix(".json")


def job_dir(student: str, dataset: str, arm: str, subject: int, seed: int, parity: bool = False) -> Path:
    kind = "parity" if parity else "runs"
    return require_external_output(ROOT / kind / f"{TEACHER}_{student}" / dataset / arm / f"s{subject}_seed{seed}")


def metrics(y_true, y_pred) -> dict:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_pred, dtype=np.int64)
    if len(y) == 0 or y.shape != p.shape:
        raise ValueError("Nonempty matching labels and predictions required")
    acc = float(np.mean(y == p) * 100.0)
    classes = np.unique(y)
    ba = float(np.mean([np.mean(p[y == c] == c) for c in classes]) * 100.0)
    # Cohen's kappa (exact)
    k = int(max(int(y.max()), int(p.max())) + 1)
    cm = np.zeros((k, k), dtype=np.float64)
    np.add.at(cm, (y, p), 1.0)
    n = float(len(y))
    po = float(np.trace(cm) / n)
    pe = float(np.sum(cm.sum(axis=0) * cm.sum(axis=1)) / (n * n))
    kappa = 0.0 if abs(1.0 - pe) < 1e-12 else float((po - pe) / (1.0 - pe))
    return dict(accuracy=acc, balanced_accuracy=ba, kappa=kappa)


def student_ce_prediction(eval_path: str | Path, student: str):
    with np.load(Path(eval_path).with_name("predictions.npz"), allow_pickle=False) as z:
        key = student if student in z.files else "small"
        return z["uids"].astype(str), z["y"], z[key]


def build_frozen() -> dict:
    params = load_parameters()
    protocol = load_protocol()
    reg_raw = read(REGISTRY)
    ce_params = yaml.safe_load(CE_PARAMETERS.read_text())
    if reg_raw["parameter_sha256"] != digest(ce_params):
        raise ValueError("Frozen CE registry/parameters hash mismatch")
    reg_records = reg_raw["records"]
    student_refs = {}
    for rec in reg_records:
        model = rec["model"]
        ds = rec["dataset"]
        if model not in STUDENTS or ds not in DATASETS:
            continue
        ev_path = Path(rec["path"])
        pred_path = ev_path.with_name("predictions.npz")
        if sha(ev_path) != rec["evaluation_sha256"] or sha(pred_path) != rec["predictions_sha256"]:
            raise ValueError(f"Frozen Student CE record changed: {ev_path}")
        s_params = ce_params[ds][STUDENT_NAMES[model]]
        if rec["parameter_sha256"] != digest(s_params):
            raise ValueError(f"Student CE recipe mismatch: {ev_path}")
        ev = read(ev_path)
        key = ref_key(model, ds, int(rec["subject"]), int(rec["seed"]))
        student_refs[key] = dict(
            path=str(ev_path),
            evaluation_sha256=rec["evaluation_sha256"],
            predictions_sha256=rec["predictions_sha256"],
            parameters=s_params,
            identity=ev["identity"],
        )
    expected_refs = sum(DATASETS.values()) * len(SEEDS) * len(STUDENTS)
    if len(student_refs) != expected_refs:
        raise ValueError(f"Expected {expected_refs} frozen Student CE refs, found {len(student_refs)}")

    weight_dir = Path(config.weight_path(TEACHER))
    weight_file = weight_dir / "model.safetensors"
    config_file = weight_dir / "config.json"
    if not weight_file.is_file() or not config_file.is_file():
        raise FileNotFoundError(f"Universal Brain weights missing under {weight_dir}")

    frozen = dict(
        tag=TAG,
        parameters=params,
        parameters_sha256=sha(PARAMETERS),
        protocol=protocol,
        protocol_sha256=sha(PROTOCOL_YAML),
        registry_sha256=sha(REGISTRY),
        pretrained_weight_path=str(weight_file),
        pretrained_weight_sha256=sha(weight_file),
        pretrained_config_sha256=sha(config_file),
        code_sha256={rel: sha(PROJECT_ROOT / rel) for rel in CODE},
        stage1_origin_frozen_sha256="653e99743544492e74441a4400b9d62f1b2ca2af0986fe87677657f3b5b2c31e",
        student_ce_refs=student_refs,
    )
    return frozen


def freeze(overwrite: bool = False) -> dict:
    path = ROOT / "frozen.json"
    if path.is_file() and not overwrite:
        frozen = read(path)
        verify_frozen(frozen)
        return frozen
    frozen = build_frozen()
    write_json(path, frozen)
    return frozen


def verify_frozen(frozen: dict) -> str:
    if frozen.get("tag") != TAG:
        raise ValueError("Frozen tag mismatch")
    if frozen["parameters_sha256"] != sha(PARAMETERS):
        raise ValueError("Parameter YAML changed since freeze")
    if frozen["protocol_sha256"] != sha(PROTOCOL_YAML):
        raise ValueError("Fewshot protocol YAML changed since freeze")
    if frozen["registry_sha256"] != sha(REGISTRY):
        raise ValueError("Student CE source registry changed since freeze")
    for rel, expected in frozen["code_sha256"].items():
        if sha(PROJECT_ROOT / rel) != expected:
            raise ValueError(f"Code changed since freeze: {rel}")
    return digest(frozen)


def validate_target(frozen: dict, dataset: str, subject: int, seed: int) -> dict | None:
    mpath = target_manifest(dataset, subject, seed)
    npath = target_npz(dataset, subject, seed)
    if not mpath.is_file() or not npath.is_file():
        return None
    manifest = read(mpath)
    valid_stage1_hashes = {digest(frozen)}
    if frozen.get("stage1_origin_frozen_sha256"):
        valid_stage1_hashes.add(frozen["stage1_origin_frozen_sha256"])
    if (
        manifest.get("frozen_sha256") not in valid_stage1_hashes
        or manifest.get("dataset") != dataset
        or manifest.get("subject") != subject
        or manifest.get("seed") != seed
        or manifest.get("npz_sha256") != sha(npath)
    ):
        return None
    ref = frozen["student_ce_refs"][ref_key("ifnet", dataset, subject, seed)]
    if (
        manifest.get("cal_uid_sha256") != ref["identity"]["train_uid_sha256"]
        or manifest.get("test_uid_sha256") != ref["identity"]["test_uid_sha256"]
    ):
        return None
    return manifest


def validate_job(frozen: dict, student: str, dataset: str, arm: str, subject: int, seed: int, parity: bool = False) -> dict | None:
    out = job_dir(student, dataset, arm, subject, seed, parity=parity)
    comp = out / "completion.json"
    ev_path = out / "evaluation.json"
    pred_path = out / "predictions.npz"
    if not (comp.is_file() and ev_path.is_file() and pred_path.is_file()):
        return None
    c = read(comp)
    if c.get("evaluation_sha256") != sha(ev_path) or c.get("predictions_sha256") != sha(pred_path):
        return None
    ev = read(ev_path)
    if ev.get("frozen_sha256") != digest(frozen) or ev.get("arm") != arm or ev.get("parity") != parity:
        return None
    return ev
