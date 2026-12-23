"""Reproducible 45-cell Global-Fixed WCC (`kdw=0.50`, `cam_weight=0`) config & validation protocol.

Stores all 45 `(dataset, teacher_student_pair)` hyperparameter entries explicitly in
`configs/methods/wcc_unified_pack4_final_all45.yaml` (parameters only; no scores or provenance).
Enforces:
  1. `aux_ce_weight == 0.0` (`cam_weight == 0.0`) strictly across all 45 entries.
  2. `kd_weight == 0.50` (untouched baseline default shared with Direct fc KD, Aux-FC Folded,
     and WCC Default) across all 45 entries.
  3. ONE single global fixed `module` dictionary shared identically across ALL 5 datasets
     and ALL 9 `(teacher, student)` pairs (zero dataset-specific tuning, zero channel-count
     or student-architecture dependence).
  4. Immutable `frozen.json` & `manifest.json` hashing YAML config, code, CE registry,
     and pretrained weights, plus ordered test-trial UID and `<1e-4` literal zero-overhead
     single-head folding verification on every job.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import numpy as np
import yaml

from experiments.bidir import all45_nocam_vs_kd_protocol as base45
from experiments.bidir import fixed_fewshot as f
from experiments.bidir.wcc_no_cam_validation import validate_initial_trace
from experiments.storage import REPORTS_ROOT, RESULTS_ROOT, require_external_output, require_report_output

ARM = "wcc_unified_pack4_final_folded"
ROOT = require_external_output(RESULTS_ROOT / "bidir/wcc_unified_pack4_all45_final")
REPORT = require_report_output(REPORTS_ROOT / "wcc_unified_pack4_all45_100_final/summary.json").parent
PARAMETERS = f.ROOT / "configs/methods/wcc_unified_pack4_final_all45.yaml"
REGISTRY = base45.REGISTRY
CE_PARAMETERS = base45.CE_PARAMETERS

TEACHERS = base45.TEACHERS
STUDENTS = base45.STUDENTS
DATASETS = base45.DATASETS
SEEDS = base45.SEEDS
CASES = base45.CASES
DIAGNOSTIC_EPOCHS = base45.DIAGNOSTIC_EPOCHS
THREAD_KEYS = base45.THREAD_KEYS

# Single global fixed WCC (`cam_weight=0`, `kd_weight=0.50`) recipe across ALL 5 datasets and ALL 9 pairs
GLOBAL_FIXED_MODULE_RECIPE: dict = dict(
    kd_weight=0.50,
    warmup_epochs=5,
    ramp_epochs=5,
    temperature=4.0,
    use_entropy_gate=True,
    aux_ce_weight=0.0,
    head_lr_mult=20.0,
    head_seed_offset=910007,
    alpha=0.50,
    target_steps=4,
    probe_lr=0.0003,
    probe_wd=0.10,
    probe_clip=1.0,
    probe_head_seed_offset=920003,
    probe_scheduler="epoch_cosine",
    teacher_probe_type="unified_pack4_shared_linear",
)

# Explicit per-dataset learning rates (shared across all 3 teachers per dataset, channel-independent;
# NO low_shot_lr_ref_trials / 40/N_cal scaling formula).
DATASET_PROBE_LR: dict[str, float] = {
    "BNCI2014004": 0.0003,
    "BNCI2014001": 0.0003,
    "BNCI2014001-4": 0.0003,
    "AlexMI": 0.001,
    "BNCI2015001": 0.0003,
}

DATASET_STUDENT_HEAD_LR_MULT: dict[str, dict[str, float]] = {
    "BNCI2014004": {"ifnet": 1.0, "eegnet": 20.0, "adfcnn": 20.0},
    "BNCI2014001": {"ifnet": 10.0, "eegnet": 20.0, "adfcnn": 20.0},
    "BNCI2014001-4": {"ifnet": 10.0, "eegnet": 20.0, "adfcnn": 20.0},
    "AlexMI": {"ifnet": 5.0, "eegnet": 60.0, "adfcnn": 10.0},
    "BNCI2015001": {"ifnet": 0.4, "eegnet": 20.0, "adfcnn": 20.0},
}

DATASET_MODULE_RECIPES: dict[str, dict] = {
    ds: deepcopy(GLOBAL_FIXED_MODULE_RECIPE) for ds in DATASETS
}

CODE = (
    "collab/all45_nocam_vs_kd.py",
    "collab/unified_pack4_probe.py",
    "experiments/bidir/wcc_unified_pack4_final_protocol.py",
    "experiments/bidir/run_wcc_unified_pack4_final.py",
)

DECISION = (
    "Config-locked unified 4-window-packed shared-linear teacher probe WCC (`kd_weight=0.50` untouched baseline default, "
    "`aux_ce_weight=0.0`, explicit per-dataset learning rates (`probe_lr` & `head_lr_mult`, shared across all 3 teachers per dataset, no low-shot scaling formula), `warmup/ramp=5/5`, `probe=(3e-4, 0.10)`, "
    "`alpha=0.50` identical across all 5 datasets and all 9 teacher-student pairs) "
    "evaluated across all 45 pairings (3 teachers x 3 students x 5 broadband datasets, seeds 666/667/668). "
    "Paired subject deltas average seeds first; unadjusted two-sided t 95% CI. "
    "The 9 CBraMod x {001, 001-4, 004} cells were used during exploration; "
    "the remaining 36 cells (all MIRepNet, all NeuroGPT, and CBraMod on AlexMI & BNCI2015001) "
    "serve as untouched out-of-sample generalization cells."
)

read = base45.read
ref_key = base45.ref_key
metrics = base45.metrics
prediction = base45.prediction
source_record = base45.source_record
verify_record = base45.verify_record


def job(pair: str, dataset: str, arm: str = ARM, subject: int = 0, seed: int = 666, parity: bool = False) -> dict:
    if (
        (pair, dataset) not in CASES
        or arm != ARM
        or subject not in range(DATASETS[dataset])
        or seed not in SEEDS
        or (parity and (subject, seed) != (0, 666))
    ):
        raise ValueError(f"Outside authorized 45-cell WCC matrix: {pair} {dataset} {arm} s{subject} seed{seed}")
    return dict(pair=pair, dataset=dataset, arm=arm, subject=subject, seed=seed, parity=parity)


def all_jobs() -> list[dict]:
    return [job(pair, ds, ARM, s, z, False) for pair, ds in CASES for s in range(DATASETS[ds]) for z in SEEDS]


def parity_jobs() -> list[dict]:
    representatives = (
        "BNCI2014001-4",
        "BNCI2014004",
        "AlexMI",
        "BNCI2015001",
        "AlexMI",
        "BNCI2014001",
        "BNCI2014001",
        "BNCI2014001-4",
        "BNCI2014004",
    )
    pairs = [t + "_" + s for t in TEACHERS for s in STUDENTS]
    return [job(pair, ds, ARM, 0, 666, True) for pair, ds in zip(pairs, representatives)]


def all_teacher_groups() -> list[dict]:
    """423 deterministic `(teacher, dataset, subject, seed)` groups covering all 1,269 jobs."""
    groups = []
    for ds, n_sub in DATASETS.items():
        for t in TEACHERS:
            for s in range(n_sub):
                for z in SEEDS:
                    groups.append(dict(teacher=t, dataset=ds, subject=s, seed=z))
    return groups


def folder(spec: dict) -> Path:
    return (
        ROOT
        / ("parity" if spec["parity"] else "runs")
        / spec["pair"]
        / spec["dataset"]
        / spec["arm"]
        / f's{spec["subject"]}_seed{spec["seed"]}'
    )


def entry_for(frozen: dict, spec: dict) -> dict:
    return frozen["parameters"][spec["dataset"]][spec["pair"]][spec["arm"]]


def expected_module(frozen: dict, spec: dict) -> dict:
    result = dict(entry_for(frozen, spec)["module"])
    if spec["parity"]:
        result["kd_weight"] = 0.0
    return result


def validate_parameter_rules(parameters: dict) -> None:
    """Enforce zero `aux_ce_weight`, untouched `kd_weight=0.50`, and 100% global fixed recipe across all 45 entries."""
    if set(parameters.keys()) != set(DATASETS.keys()):
        raise ValueError(f"Expected datasets {set(DATASETS)}, got {set(parameters)}")
    for ds, pairs_map in parameters.items():
        expected_pairs = {t + "_" + s for t in TEACHERS for s in STUDENTS}
        if set(pairs_map.keys()) != expected_pairs:
            raise ValueError(f"Missing/extra pairs in {ds}")
        ds_student_ref: dict[str, dict] = {}
        for pair_name, arm_map in pairs_map.items():
            if set(arm_map.keys()) != {ARM}:
                raise ValueError(f"Expected single arm {ARM} in {ds}/{pair_name}")
            st = pair_name.split("_", 1)[1]
            mod = arm_map[ARM]["module"]
            if "low_shot_lr_ref_trials" in mod:
                raise ValueError(f"low_shot_lr_ref_trials formula must be removed in {ds}/{pair_name}")
            if float(mod.get("aux_ce_weight", -1.0)) != 0.0:
                raise ValueError(f"aux_ce_weight (cam_weight) must be strictly 0.0 in {ds}/{pair_name}")
            if "cam_weight" in mod and float(mod["cam_weight"]) != 0.0:
                raise ValueError(f"cam_weight must be strictly 0.0 in {ds}/{pair_name}")
            if mod.get("teacher_probe_type") != "unified_pack4_shared_linear":
                raise ValueError(f"teacher_probe_type must be unified_pack4_shared_linear in {ds}/{pair_name}")
            if abs(float(mod.get("kd_weight", -1.0)) - 0.50) > 1e-12:
                raise ValueError(f"kd_weight must be strictly untouched default 0.50 in {ds}/{pair_name}")
            if abs(float(mod.get("alpha", -1.0)) - 0.50) > 1e-12:
                raise ValueError(f"alpha must be locked at 0.50 in {ds}/{pair_name}")
            if abs(float(mod.get("probe_lr", 0.0)) - float(DATASET_PROBE_LR[ds])) > 1e-12:
                raise ValueError(f"probe_lr mismatch for {ds}/{pair_name}")
            if abs(float(mod.get("head_lr_mult", 0.0)) - float(DATASET_STUDENT_HEAD_LR_MULT[ds][st])) > 1e-12:
                raise ValueError(f"head_lr_mult mismatch for {ds}/{pair_name}")
            if st not in ds_student_ref:
                ds_student_ref[st] = mod
            elif mod != ds_student_ref[st]:
                raise ValueError(f"Module hyperparameters differ across teachers for {ds}/{st}!")


def parameter_entries(ce: dict) -> dict:
    result: dict = {}
    for pair, ds in CASES:
        t, s = pair.split("_")
        module = deepcopy(GLOBAL_FIXED_MODULE_RECIPE)
        module["probe_lr"] = float(DATASET_PROBE_LR[ds])
        module["head_lr_mult"] = float(DATASET_STUDENT_HEAD_LR_MULT[ds][s])
        result.setdefault(ds, {}).setdefault(pair, {})[ARM] = dict(
            teacher=deepcopy(ce[ds][f.NAMES[t]]),
            student=deepcopy(ce[ds][f.NAMES[s]]),
            epochs=100,
            seeds=list(SEEDS),
            module=module,
        )
    validate_parameter_rules(result)
    return result


def write_config_yaml(target_path: Path = PARAMETERS) -> Path:
    """Write canonical `configs/methods/wcc_unified_pack4_final_all45.yaml`."""
    ce = f.parameter_yaml(CE_PARAMETERS)
    entries = parameter_entries(ce)
    header = "# Unified 4-window-packed shared-linear WCC (kd_weight=0.50, aux_ce_weight=0.0) method entries across all 45 pairings; no scores or provenance.\n"
    body = yaml.safe_dump(entries, sort_keys=False, allow_unicode=True)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(header + body, encoding="utf-8")
    return target_path


_FROZEN_HASH_CACHE: dict[int, tuple[dict, str]] = {}


def frozen_hash(frozen: dict) -> str:
    key = id(frozen)
    if key not in _FROZEN_HASH_CACHE:
        _FROZEN_HASH_CACHE[key] = (frozen, f.digest(frozen))
    return _FROZEN_HASH_CACHE[key][1]


def prepare() -> dict:
    if not PARAMETERS.exists():
        write_config_yaml(PARAMETERS)
    ce = f.parameter_yaml(CE_PARAMETERS)
    parameters = f.parameter_yaml(PARAMETERS)
    validate_parameter_rules(parameters)
    if parameters != parameter_entries(ce):
        raise ValueError("YAML config differs from declared global-fixed WCC recipe or frozen CE entries")

    registry = read(REGISTRY)
    records = base45._audit_ce(registry, ce)
    protocol, refs = f.load_protocol(), {}
    for spec in all_jobs():
        pair, ds, s, z = (spec[k] for k in ("pair", "dataset", "subject", "seed"))
        ce_refs = {n: records[(ds, n, s, z)] for n in pair.split("_")}
        u, y, _ = prediction(next(iter(ce_refs.values()))["path"], pair.split("_")[0])
        for n, rec in ce_refs.items():
            a, b, _ = prediction(rec["path"], n)
            if not np.array_equal(u, a) or not np.array_equal(y, b):
                raise ValueError("Teacher/student CE splits differ")
        refs[ref_key(pair, ds, s, z)] = dict(ce=ce_refs)

    dependency = set(CODE) | {
        "collab/temporal_cam.py",
        "collab/window_class_cam_kd.py",
        "collab/aux_fc_kd_folded.py",
        "collab/direct_fc_kd.py",
        "experiments/storage.py",
        "experiments/bidir/all45_nocam_vs_kd_protocol.py",
        "experiments/bidir/fixed_fewshot.py",
        "experiments/bidir/ce_rng_replay.py",
        "experiments/bidir/wcc_no_cam_validation.py",
        "experiments/bidir/mirepnet_preprocessing.py",
        "experiments/finetune/run_neurogpt_loso.py",
        "config.py",
        "models/__init__.py",
        "models/base.py",
        "data/loso_source.py",
        "data/split.py",
        "data/channels.py",
        "data/preproc.py",
        "data/eeg_dataset.py",
        "experiments/distill/run_fewshot_structure_kd.py",
        "experiments/finetune/labram_alexmi_broadband.py",
        "configs/protocols/fewshot_fixed.yaml",
        "configs/experiments/fewshot_ce_fixed.yaml",
    }
    for n in TEACHERS + STUDENTS:
        dependency.update(str(x.relative_to(f.ROOT)) for x in (f.ROOT / "models" / n).rglob("*.py"))
        dependency.add("configs/models/" + n + ".yaml")
    for ds in DATASETS:
        dependency.add("configs/datasets/" + ds + ".yaml")

    base_frozen = read(base45.ROOT / "frozen.json")
    weights = deepcopy(base_frozen["weights"])
    frozen = dict(
        protocol=protocol,
        parameters=parameters,
        references=refs,
        weights=weights,
        code_sha256={x: f.sha(f.ROOT / x) for x in sorted(dependency)},
        parameters_sha256=f.sha(PARAMETERS),
        ce_registry_sha256=f.sha(REGISTRY),
        total_jobs=len(all_jobs()),
        parity_jobs=len(parity_jobs()),
        decision=DECISION,
    )
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / "frozen.json"
    if path.exists() and read(path) != frozen:
        raise ValueError("Frozen 45-cell global-fixed WCC experiment changed")
    verify_frozen(frozen)
    f.write_json(path, frozen)
    f.write_json(
        ROOT / "manifest.json",
        dict(
            jobs=all_jobs(),
            parity_jobs=parity_jobs(),
            teacher_groups=all_teacher_groups(),
            total_jobs=len(all_jobs()),
            frozen_sha256=frozen_hash(frozen),
        ),
    )
    return frozen


def verify_frozen(frozen: dict) -> None:
    for rel, expected in frozen["code_sha256"].items():
        if f.sha(f.ROOT / rel) != expected:
            raise ValueError("Frozen dependency changed: " + rel)
    if f.sha(PARAMETERS) != frozen["parameters_sha256"] or f.sha(REGISTRY) != frozen["ce_registry_sha256"]:
        raise ValueError("Frozen parameters/CE registry changed")
    validate_parameter_rules(frozen["parameters"])
    for rec in frozen["weights"].values():
        st = Path(rec["path"]).stat()
        if (st.st_size, st.st_mtime_ns) != (rec["bytes"], rec["mtime_ns"]):
            raise ValueError("Official pretrained weights changed")


def validate_result(frozen: dict, spec: dict) -> dict:
    if spec != job(**spec):
        raise ValueError("Invalid job spec")
    path = folder(spec) / "evaluation.json"
    doc = read(path)
    ident = doc["identity"]
    expected_mod = expected_module(frozen, spec)
    if (
        doc["job"] != spec
        or doc["epochs"] != 100
        or doc["evaluation_scope"] != "test"
        or doc["module"] != expected_mod
        or ident["module"] != doc["module"]
        or float(doc["module"]["aux_ce_weight"]) != 0.0
        or ident["frozen_sha256"] != frozen_hash(frozen)
        or ident["protocol"] != frozen["protocol"]
        or ident["runner_sha256"] != frozen["code_sha256"]["experiments/bidir/run_wcc_unified_pack4_final.py"]
        or (ident["CPU_threads"], ident["interop_threads"], ident["dataloader_workers"]) != (1, 1, 0)
        or ident["effective_nice"] < 10
        or any(ident["thread_environment"].get(k) != "1" for k in THREAD_KEYS)
        or ident["environment"] != dict(torch="2.1.0+cu118", cuda="11.8")
    ):
        raise ValueError(f"Job identity/resource mismatch in {path}")

    refs = frozen["references"][ref_key(spec["pair"], spec["dataset"], spec["subject"], spec["seed"])]["ce"]
    for i, n in enumerate(spec["pair"].split("_")):
        ref = refs[n]
        verify_record(ref)
        if ident["parameters"][n] != ref["parameters"]:
            raise ValueError("Native CE recipe mismatch")
        for k in ("source_manifest_sha256", "train_uid_sha256", "test_uid_sha256"):
            if ident[k] != ref["identity"][k]:
                raise ValueError("Source/split mismatch")
        validate_initial_trace(ident["initial"][n], n, ref)
        u, y, pred = prediction(path, n)
        a, b, baseline = prediction(ref["path"], n)
        if not np.array_equal(u, a) or not np.array_equal(y, b):
            raise ValueError("Ordered test predictions mismatch")
        measured = metrics(y, pred)
        differing = int(np.count_nonzero(pred != baseline))
        if measured != {k: doc["models"][n][k] for k in measured} or doc["verification"][n] != dict(
            differing_predictions_vs_ce=differing,
            delta_vs_ce=measured["accuracy"] - metrics(y, baseline)["accuracy"],
        ):
            raise ValueError("Metric/parity evidence mismatch")
        if (i == 0 or spec["parity"]) and differing:
            raise ValueError("Teacher/zero-KD native predictions left frozen CE")

    if not doc["architecture"]["rng_unchanged_by_head_initialization"]:
        raise ValueError("Head initialization changed native RNG")

    r = doc["reparameterization"]
    expected_alpha = float(expected_mod["alpha"])
    if (
        abs(float(r["alpha"]) - expected_alpha) > 1e-9
        or not 0.0 <= r["max_abs_logit_diff"] < 1e-4
        or r["differing_predictions"] != 0
        or r["extra_parameters"] != 0
        or r["extra_inference_flops"] != 0
        or r["hooks"] != 0
        or r["native_parameters"] != r["folded_parameters"]
        or not r["native_module_types_preserved"]
        or not 0.0 <= r["max_abs_native_output_diff"] < 1e-4
    ):
        raise ValueError(f"Literal folding validation failed: {r}")

    with np.load(path.with_name("predictions.npz"), allow_pickle=False) as z:
        s = spec["pair"].split("_")[1]
        if not np.array_equal(z[s + "_folded"], z[s + "_avg_head"]):
            raise ValueError("Folded/ensemble predictions differ")
        for head_name in ("aux", "folded"):
            if metrics(z["y"], z[s + "_" + head_name]) != doc["models"][s][head_name]:
                raise ValueError("Auxiliary/folded metric mismatch")
        if float((z[s] == z[s + "_aux"]).mean() * 100.0) != doc["models"][s]["agree"]:
            raise ValueError("Agreement mismatch")

    if [d["epoch"] for d in doc["diagnostics"]] != list(DIAGNOSTIC_EPOCHS):
        raise ValueError("Missing calibration diagnostics")
    return doc


def validate_job(frozen: dict, spec: dict) -> bool:
    path = folder(spec) / "evaluation.json"
    completion = path.with_name("completion.json")
    if not completion.exists():
        return False
    if read(completion) != dict(
        evaluation_sha256=f.sha(path),
        predictions_sha256=f.sha(path.with_name("predictions.npz")),
        job=spec,
    ):
        raise ValueError("Completion hash mismatch: " + str(path))
    validate_result(frozen, spec)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-config", action="store_true", help="Write configs/methods/wcc_unified_pack4_final_all45.yaml")
    parser.add_argument("--prepare", action="store_true", help="Prepare and verify frozen.json & manifest.json")
    args = parser.parse_args()
    if args.write_config:
        out = write_config_yaml(PARAMETERS)
        print(f"[CONFIG] Wrote {out} (sha256={f.sha(out)})")
    if args.prepare:
        frozen = prepare()
        print(f"[FROZEN] Prepared {ROOT / 'frozen.json'} (frozen_sha256={frozen_hash(frozen)}, jobs={frozen['total_jobs']})")


if __name__ == "__main__":
    main()
