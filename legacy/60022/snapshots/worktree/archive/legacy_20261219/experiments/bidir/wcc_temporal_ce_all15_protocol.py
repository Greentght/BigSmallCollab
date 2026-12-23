"""Frozen all-15-cell WCC Temporal-CE protocol and retained-reference audit."""
from __future__ import annotations

import os
for _key in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS",
    "LOKY_MAX_CPU_COUNT", "BIGSMALLCOLLAB_CPU_THREADS",
):
    os.environ[_key] = "1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

from copy import deepcopy
from pathlib import Path
import json
import numpy as np
import yaml

from experiments.bidir import fixed_fewshot as fixed
from experiments.bidir import wcc_final_protocol as wcc
from experiments.storage import (
    REPORTS_ROOT, RESULTS_ROOT, require_external_output, require_report_output,
)

METHOD = "wcc_temporal_ce"
ROOT = require_external_output(RESULTS_ROOT / "bidir/wcc_temporal_ce_all15_v1")
REPORT = require_report_output(REPORTS_ROOT / "wcc_temporal_ce_all15_100_v1/report.md").parent
PARAMETERS = fixed.ROOT / "configs/methods/wcc_temporal_ce_all15.yaml"
WCC_FROZEN = wcc.ROOT / "frozen.json"
WCC_REPORT = wcc.REPORT / "summary.json"
BASELINE_REPORT = wcc.base45.REPORT / "summary.json"

DATASETS = wcc.DATASETS
TEACHERS = wcc.TEACHERS
STUDENTS = wcc.STUDENTS
SEEDS = wcc.SEEDS
THREAD_KEYS = (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BIGSMALLCOLLAB_CPU_THREADS",
)
EXTENDED_THREAD_KEYS = THREAD_KEYS + ("NUMBA_NUM_THREADS", "LOKY_MAX_CPU_COUNT")
ALPHA = 0.5
TARGET_STEPS = 4
HEAD_SEED_OFFSET = 910007
LOW_SHOT_LR_REF_TRIALS = 40
STUDENT_HEAD_LR_MULT = {"ifnet": 0.4, "eegnet": 20.0, "adfcnn": 20.0}

# These exact source pairs are already present in the checkout. The only
# differences from the WCC-Final frozen dependency list are a docstring-only
# TemporalCAM edit and validation/preprocessing reader maintenance. The
# frozen WCC student runner itself and the student CE replay sources match.
WCC_SOURCE_DRIFT = {
    "experiments/bidir/fixed_fewshot.py": {
        "frozen": "40eb6205c43bbda6c1b2929789110f8b23adc31a5243895e3608ecb62b9df449",
        "current": "7d7a91b3477219dabac4e00432b58f8cedaea082f7fc728ba5ff3610865cdd13",
        "reason": "shared helper extraction during archive decoupling; identical runtime behavior",
    },
    "collab/temporal_cam.py": {
        "frozen": "c54e11498581c31fbb5fea0e5b1072f6f89dd48ca0f626d693075fcd81602099",
        "current": "0ebf681e2ce42860e7f252659e6ac35b436d1d51ef08929f05c74b8647b98525",
        "reason": "module docstring only; TemporalCAM implementation is unchanged",
    },
    "experiments/bidir/wcc_final_protocol.py": {
        "frozen": "6d24269a105df7c7b58051966ec609fe13321982c9a908143ca59007ab2b2739",
        "current": "545a18a2a36e49f234aae9864e737e70da55ce67d1c4ad7d9979438ccb290fc7",
        "reason": "historical validation and completion-reader maintenance only",
    },
    "experiments/bidir/wcc_final_preprocessing.py": {
        "frozen": "8c9fdc6285a640f7f3ae351a8f7948f31b73c72cfba00bcb0841c55fc5ed0e5a",
        "current": "c6251883483cfd4ee965f635545f706e36e74afad03941feaf6cea1ac712b84c",
        "reason": "MIRepNet teacher-preprocessing import moved; student preprocessing delegates unchanged",
    },
}

TRAINING_FILES = (
    "experiments/bidir/wcc_temporal_ce_all15_protocol.py",
    "experiments/bidir/run_wcc_temporal_ce_all15.py",
    "experiments/bidir/run_wcc_final.py",
    "experiments/bidir/wcc_final_protocol.py",
    "experiments/bidir/wcc_final_preprocessing.py",
    "experiments/bidir/fixed_fewshot.py",
    "experiments/bidir/ce_rng_replay.py",
    "collab/all45_nocam_vs_kd.py",
    "collab/temporal_cam.py",
    "collab/wcc_final_adfcnn.py",
    "configs/protocols/fewshot_fixed.yaml",
    "configs/methods/wcc_final_all45.yaml",
)
WCC_ANCHOR_FILES = (
    "experiments/bidir/run_wcc_final.py",
    "experiments/bidir/fixed_fewshot.py",
    "experiments/bidir/ce_rng_replay.py",
    "collab/all45_nocam_vs_kd.py",
    "collab/temporal_cam.py",
    "collab/wcc_final_adfcnn.py",
)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return fixed.sha(path)


def reference_key(dataset, student, subject, seed):
    return f"{student}:{dataset}:{subject}:{seed}"


def wcc_reference_key(teacher, student, dataset, subject, seed):
    return wcc.ref_key(f"{teacher}_{student}", dataset, subject, seed)


def job(dataset, student, subject=0, seed=666, parity=False):
    if (
        dataset not in DATASETS or student not in STUDENTS
        or subject not in range(DATASETS[dataset]) or seed not in SEEDS
        or (parity and (subject, seed) != (0, 666))
    ):
        raise ValueError(f"Outside the all-15 Temporal-CE matrix: {dataset}/{student}/s{subject}/seed{seed}")
    return dict(dataset=dataset, student=student, subject=subject, seed=seed, parity=bool(parity))


def all_jobs():
    return [
        job(dataset, student, subject, seed)
        for dataset, n_subjects in DATASETS.items()
        for student in STUDENTS
        for subject in range(n_subjects)
        for seed in SEEDS
    ]


def parity_jobs():
    return [
        job("BNCI2014001", "ifnet", 0, 666, True),
        job("BNCI2014001", "eegnet", 0, 666, True),
        job("BNCI2014004", "adfcnn", 0, 666, True),
    ]


def folder(spec):
    stage = "parity" if spec["parity"] else "runs"
    return ROOT / stage / spec["dataset"] / spec["student"] / f"s{spec['subject']}_seed{spec['seed']}"


def expected_module(parameters, spec):
    module = deepcopy(parameters[spec["dataset"]][spec["student"]][METHOD]["module"])
    if spec["parity"]:
        module["kd_weight"] = 0.0
    return module


def parameter_entries(wcc_parameters):
    """Project WCC-Final's frozen student and shared-head values to 15 cells."""
    result = {}
    for dataset in DATASETS:
        for student in STUDENTS:
            pair_entries = [
                wcc_parameters[dataset][f"{teacher}_{student}"][wcc.ARM]
                for teacher in TEACHERS
            ]
            first = pair_entries[0]
            if any(entry["student"] != first["student"] for entry in pair_entries[1:]):
                raise ValueError(f"WCC student CE recipes differ across teachers: {dataset}/{student}")
            if any(entry["module"] != first["module"] for entry in pair_entries[1:]):
                raise ValueError(f"WCC shared-head/module recipes differ across teachers: {dataset}/{student}")
            source = first["module"]
            multiplier = float(source["student_head_lr_mult"][student])
            if multiplier != STUDENT_HEAD_LR_MULT[student] or float(source["head_lr_mult"]) != multiplier:
                raise ValueError(f"WCC head LR multiplier changed: {dataset}/{student}")
            module = dict(
                kd_weight=0.50,
                warmup_epochs=5,
                ramp_epochs=5,
                temperature=1.0,
                teacher_free=True,
                auxiliary_objective="per_window_label_cross_entropy",
                head_lr_mult=multiplier,
                head_seed_offset=HEAD_SEED_OFFSET,
                alpha=ALPHA,
                target_steps=TARGET_STEPS,
                low_shot_lr_ref_trials=LOW_SHOT_LR_REF_TRIALS,
                student_head_lr_mult=deepcopy(source["student_head_lr_mult"]),
                adfcnn_receiver=source["adfcnn_receiver"],
            )
            result.setdefault(dataset, {})[student] = dict(
                **{METHOD: dict(
                    student=deepcopy(first["student"]),
                    epochs=100,
                    seeds=list(SEEDS),
                    module=module,
                )}
            )
    validate_parameter_rules(result)
    return result


def validate_parameter_rules(parameters):
    if set(parameters) != set(DATASETS):
        raise ValueError("Expected exact five MI datasets in Temporal-CE parameters")
    wcc_parameters = fixed.parameter_yaml(wcc.PARAMETERS)
    expected = parameter_entries_unchecked(wcc_parameters)
    if parameters != expected:
        raise ValueError("Temporal-CE YAML differs from the derived fixed WCC-Final student/head recipe")


def parameter_entries_unchecked(wcc_parameters):
    # The public builder calls validation, so provide the direct construction
    # body here to avoid recursive validation.
    result = {}
    for dataset in DATASETS:
        for student in STUDENTS:
            entries = [wcc_parameters[dataset][f"{teacher}_{student}"][wcc.ARM] for teacher in TEACHERS]
            first = entries[0]
            if any(x["student"] != first["student"] or x["module"] != first["module"] for x in entries[1:]):
                raise ValueError(f"WCC student/module recipes differ across teachers: {dataset}/{student}")
            source = first["module"]
            multiplier = float(source["student_head_lr_mult"][student])
            if multiplier != STUDENT_HEAD_LR_MULT[student] or float(source["head_lr_mult"]) != multiplier:
                raise ValueError(f"WCC head LR multiplier changed: {dataset}/{student}")
            result.setdefault(dataset, {})[student] = {METHOD: dict(
                student=deepcopy(first["student"]), epochs=100, seeds=list(SEEDS), module=dict(
                    kd_weight=0.50, warmup_epochs=5, ramp_epochs=5, temperature=1.0,
                    teacher_free=True, auxiliary_objective="per_window_label_cross_entropy",
                    head_lr_mult=multiplier, head_seed_offset=HEAD_SEED_OFFSET, alpha=ALPHA,
                    target_steps=TARGET_STEPS, low_shot_lr_ref_trials=LOW_SHOT_LR_REF_TRIALS,
                    student_head_lr_mult=deepcopy(source["student_head_lr_mult"]),
                    adfcnn_receiver=source["adfcnn_receiver"],
                ),
            )}
    return result


def write_config_yaml(target=PARAMETERS):
    wcc_parameters = fixed.parameter_yaml(wcc.PARAMETERS)
    entries = parameter_entries_unchecked(wcc_parameters)
    header = (
        "# Teacher-free temporal ground-truth label control for the WCC-Final "
        "shared-linear 4-window student head; fixed parameters only.\n"
    )
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(header + yaml.safe_dump(entries, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return target


def _audit_wcc_anchor_sources(wcc_frozen):
    for relative in WCC_ANCHOR_FILES:
        expected = wcc_frozen["code_sha256"].get(relative)
        current = sha(fixed.ROOT / relative)
        if expected == current:
            continue
        drift = WCC_SOURCE_DRIFT.get(relative)
        if not drift or expected != drift["frozen"] or current != drift["current"]:
            raise ValueError(f"WCC-Final anchor source differs without an exact documented allowance: {relative}")
    for relative, drift in WCC_SOURCE_DRIFT.items():
        expected = wcc_frozen["code_sha256"].get(relative)
        if expected != drift["frozen"] or sha(fixed.ROOT / relative) != drift["current"]:
            raise ValueError(f"Known WCC source-drift allowlist no longer matches: {relative}")


def _audit_student_registry(wcc_frozen, ce_parameters, registry):
    if registry.get("parameter_sha256") != fixed.digest(ce_parameters):
        raise ValueError("Retained CE registry and fixed CE parameters differ")
    selected = {}
    for record in registry.get("records", []):
        dataset, model, subject, seed = (record[k] for k in ("dataset", "model", "subject", "seed"))
        if dataset not in DATASETS or model not in STUDENTS:
            continue
        key = (dataset, model, subject, seed)
        if key in selected:
            raise ValueError(f"Duplicate retained student CE record: {key}")
        params = ce_parameters[dataset][fixed.NAMES[model]]
        if record.get("parameter_sha256") != fixed.digest(params):
            raise ValueError(f"Retained CE parameter hash differs: {key}")
        wcc.verify_record(record)
        source = wcc.read(record["path"])
        uids, labels, _ = wcc.prediction(record["path"], model)
        if len(set(uids.tolist())) != len(uids) or fixed.uid_hash(list(uids)) != source["identity"]["test_uid_sha256"]:
            raise ValueError(f"Retained CE ordered test UIDs are invalid: {key}")
        if not np.array_equal(labels, wcc.prediction(record["path"], model)[1]):
            raise ValueError(f"Retained CE labels differ: {key}")
        if wcc.metrics(labels, wcc.prediction(record["path"], model)[2])["accuracy"] != record.get("accuracy_percent", source.get("accuracy_percent")):
            reported = source.get("accuracy_percent")
            if isinstance(reported, dict):
                reported = reported.get(model)
            if reported is not None and wcc.metrics(labels, wcc.prediction(record["path"], model)[2])["accuracy"] != reported:
                raise ValueError(f"Retained CE accuracy differs from predictions: {key}")
        selected[key] = dict(record, parameters=params, identity=source["identity"])

    expected = {
        (dataset, student, subject, seed)
        for dataset, n_subjects in DATASETS.items()
        for student in STUDENTS
        for subject in range(n_subjects)
        for seed in SEEDS
    }
    if set(selected) != expected:
        raise ValueError(f"Retained student CE coverage differs: {len(selected)}/{len(expected)}")

    references = {}
    for dataset, student, subject, seed in sorted(expected):
        record = selected[(dataset, student, subject, seed)]
        candidates = []
        for teacher in TEACHERS:
            reference = wcc_frozen["references"][wcc_reference_key(teacher, student, dataset, subject, seed)]["ce"][student]
            wcc.verify_record(reference)
            signature = tuple(reference[k] for k in ("path", "evaluation_sha256", "predictions_sha256"))
            record_signature = tuple(record[k] for k in ("path", "evaluation_sha256", "predictions_sha256"))
            if signature != record_signature or reference["parameters"] != record["parameters"]:
                raise ValueError(f"Student CE source differs across WCC teacher cells: {dataset}/{student}/{subject}/{seed}")
            candidates.append(reference)
        references[reference_key(dataset, student, subject, seed)] = deepcopy(candidates[0])
    return references


def prepare():
    """Freeze the 15 student cells and their retained CE prediction sources."""
    if not PARAMETERS.exists():
        write_config_yaml()
    ce_parameters = fixed.parameter_yaml(wcc.CE_PARAMETERS)
    parameters = fixed.parameter_yaml(PARAMETERS)
    validate_parameter_rules(parameters)

    wcc_frozen = read(WCC_FROZEN)
    wcc_summary = read(WCC_REPORT)
    baseline_summary = read(BASELINE_REPORT)
    _audit_wcc_anchor_sources(wcc_frozen)
    if wcc_summary.get("release") != "WCC-Final" or wcc_summary.get("complete_cells") != 45 or wcc_summary.get("completed_runs") != 1269:
        raise ValueError("The frozen WCC-Final 45-cell comparison table is incomplete")
    if len(wcc_summary.get("cells", [])) != 45:
        raise ValueError("WCC-Final report is missing matched cells")
    expected_baseline = wcc_summary.get("baseline_summary", {})
    if expected_baseline.get("path") != str(BASELINE_REPORT) or expected_baseline.get("sha256") != sha(BASELINE_REPORT):
        raise ValueError("WCC-Final report's direct-KD/Aux-FC baseline source changed")
    registry_path = wcc.base45.REGISTRY
    registry = read(registry_path)
    references = _audit_student_registry(wcc_frozen, ce_parameters, registry)

    dependency_hashes = {relative: sha(fixed.ROOT / relative) for relative in TRAINING_FILES}
    frozen = dict(
        name="WCC Temporal-CE all15",
        scope="30/70 outer test; calibration-only training; teacher-free",
        datasets={name: n for name, n in DATASETS.items()},
        students=list(STUDENTS),
        seeds=list(SEEDS),
        total_subjects=sum(DATASETS.values()),
        total_jobs=len(all_jobs()),
        parity_jobs=parity_jobs(),
        protocol=deepcopy(wcc_frozen["protocol"]),
        parameters=parameters,
        parameters_sha256=sha(PARAMETERS),
        references=references,
        source_registry_path=str(registry_path),
        source_registry_sha256=sha(registry_path),
        ce_parameters_sha256=fixed.digest(ce_parameters),
        wcc_final_frozen_path=str(WCC_FROZEN),
        wcc_final_frozen_sha256=sha(WCC_FROZEN),
        wcc_final_report_path=str(WCC_REPORT),
        wcc_final_report_sha256=sha(WCC_REPORT),
        wcc_final_report_summary_sha256=fixed.digest(wcc_summary),
        direct_kd_aux_fc_report_path=str(BASELINE_REPORT),
        direct_kd_aux_fc_report_sha256=sha(BASELINE_REPORT),
        wcc_source_drift=deepcopy(WCC_SOURCE_DRIFT),
        wcc_anchor_source_sha256={relative: sha(fixed.ROOT / relative) for relative in WCC_ANCHOR_FILES},
        code_sha256=dependency_hashes,
        input=dict(
            source="fixed_fewshot broadband source loaders; BNCI active wide_fre_band and AlexMI broadband",
            student_preprocessing="verified_broadband_canonical_4s_250Hz",
            student_EA=False,
            calibration_fraction=0.30,
            test_fraction=0.70,
        ),
        method=dict(
            objective="main CE plus lambda times equal-weight per-window ground-truth CE",
            temperature=1.0,
            kd_weight=0.50,
            warmup_epochs=5,
            ramp_epochs=5,
            alpha=ALPHA,
            target_steps=TARGET_STEPS,
            inference="WCC-Final shared-linear head folded into native classifier",
        ),
        resource_policy=dict(CPU_threads=1, interop_threads=1, dataloader_workers=0, allow_tf32=False),
    )
    frozen_path = ROOT / "frozen.json"
    if frozen_path.exists() and read(frozen_path) != frozen:
        raise ValueError("Frozen Temporal-CE identity changed; refusing to overwrite")
    ROOT.mkdir(parents=True, exist_ok=True)
    fixed.write_json(frozen_path, frozen)
    manifest = dict(
        jobs=all_jobs(),
        parity_jobs=parity_jobs(),
        total_jobs=len(all_jobs()),
        total_subjects=sum(DATASETS.values()),
        frozen_sha256=fixed.digest(frozen),
        queue_stage_order=["parity", "formal"],
    )
    manifest_path = ROOT / "manifest.json"
    if manifest_path.exists() and read(manifest_path) != manifest:
        raise ValueError("Existing Temporal-CE job manifest changed")
    fixed.write_json(manifest_path, manifest)
    verify_frozen(frozen)
    return frozen


def frozen_hash(frozen):
    return fixed.digest(frozen)


def verify_frozen(frozen=None):
    if frozen is None:
        frozen = read(ROOT / "frozen.json")
    if sha(WCC_FROZEN) != frozen["wcc_final_frozen_sha256"]:
        raise ValueError("WCC-Final frozen input changed")
    if sha(WCC_REPORT) != frozen["wcc_final_report_sha256"]:
        raise ValueError("WCC-Final comparison summary changed")
    if sha(BASELINE_REPORT) != frozen["direct_kd_aux_fc_report_sha256"]:
        raise ValueError("Direct-KD/Aux-FC source report changed")
    if sha(PARAMETERS) != frozen["parameters_sha256"]:
        raise ValueError("Temporal-CE method parameters changed")
    if fixed.digest(fixed.parameter_yaml(PARAMETERS)) != fixed.digest(frozen["parameters"]):
        raise ValueError("Temporal-CE frozen parameters changed")
    for relative, expected in frozen["code_sha256"].items():
        if sha(fixed.ROOT / relative) != expected:
            raise ValueError(f"Temporal-CE training source changed: {relative}")
    for relative, expected in frozen["wcc_anchor_source_sha256"].items():
        if sha(fixed.ROOT / relative) != expected:
            raise ValueError(f"WCC student anchor source changed: {relative}")
    validate_parameter_rules(frozen["parameters"])
    return frozen


def reference_for(frozen, spec):
    reference = frozen["references"][reference_key(spec["dataset"], spec["student"], spec["subject"], spec["seed"])]
    wcc.verify_record(reference)
    return reference


def metrics(labels, prediction):
    return wcc.metrics(labels, prediction)


def temporal_ce_loss(window_logits, labels):
    """Equal-weight CE over four windows; z is [B, K, 4] and tau is one."""
    import torch.nn.functional as F
    if window_logits.ndim != 3 or window_logits.shape[-1] != TARGET_STEPS:
        raise ValueError("Expected four-window logits shaped [batch, classes, 4]")
    expanded = labels[:, None].expand(-1, TARGET_STEPS)
    return F.cross_entropy(window_logits, expanded)


def result_source_record(path):
    path = Path(path)
    return dict(
        evaluation_sha256=sha(path),
        predictions_sha256=sha(path.with_name("predictions.npz")),
    )


def validate_result(frozen, spec):
    if spec != job(**spec):
        raise ValueError("Invalid Temporal-CE job specification")
    out = folder(spec)
    evaluation_path = out / "evaluation.json"
    prediction_path = out / "predictions.npz"
    doc = read(evaluation_path)
    if doc.get("job") != spec or doc.get("evaluation_scope") != "test" or doc.get("epochs") != 100:
        raise ValueError("Temporal-CE run identity or scope differs")
    module = expected_module(frozen["parameters"], spec)
    if doc.get("module") != module or doc["identity"].get("module") != module:
        raise ValueError("Temporal-CE method parameters differ")
    identity = doc["identity"]
    if (
        identity.get("frozen_sha256") != frozen_hash(frozen)
        or identity.get("runner_sha256") != frozen["code_sha256"]["experiments/bidir/run_wcc_temporal_ce_all15.py"]
        or identity.get("protocol") != frozen["protocol"]
        or identity.get("effective_nice", -1) < 10
        or (identity.get("CPU_threads"), identity.get("interop_threads"), identity.get("dataloader_workers")) != (1, 1, 0)
        or identity.get("environment") != dict(torch="2.1.0+cu118", cuda="11.8")
        or any(identity.get("thread_environment", {}).get(key) != "1" for key in EXTENDED_THREAD_KEYS)
        or identity.get("allow_tf32") is not False
    ):
        raise ValueError("Temporal-CE training resources or frozen identity differ")
    reference = reference_for(frozen, spec)
    for field in ("source_manifest_sha256", "train_uid_sha256", "test_uid_sha256"):
        if identity.get(field) != reference["identity"].get(field):
            raise ValueError(f"Temporal-CE source/split mismatch: {field}")
    if identity.get("parameters") != reference["parameters"]:
        raise ValueError("Temporal-CE native student optimizer recipe differs from retained CE")
    if identity.get("input_preprocessing") != "verified_broadband_canonical_4s_250Hz" or identity.get("student_EA") is not False:
        raise ValueError("Temporal-CE student preprocessing must be broadband canonical with no EA")
    initial = identity.get("initial", {})
    if initial.get("source_protocol") != reference["parameters"]["randomness"]:
        raise ValueError("Temporal-CE initialization/dropout replay recipe differs")
    if initial.get("runtime") != "independent_replay_of_retained_pair_rng" or not initial.get("native_forward_parity"):
        if reference["parameters"]["randomness"]["implementation"] != "model_isolated_streams_v1":
            raise ValueError("Temporal-CE retained native-forward replay evidence is missing")

    folding = doc["folding"]
    if not (
        0 <= folding["max_abs_logit_diff"] < 1e-4
        and folding["differing_predictions"] == 0
        and folding["extra_parameters"] == 0
        and folding["extra_flops"] == 0
        and folding["hooks"] == 0
        and folding["native_parameters"] == folding["folded_parameters"]
        and folding["native_module_types_preserved"]
        and folding["max_abs_output_diff"] < 1e-4
    ):
        raise ValueError("WCC shared-head folding failed the zero-overhead contract")

    with np.load(prediction_path, allow_pickle=False) as arrays:
        uids = arrays["uids"].astype(str)
        labels = arrays["y"]
        if len(set(uids.tolist())) != len(uids) or fixed.uid_hash(list(uids)) != identity["test_uid_sha256"]:
            raise ValueError("Temporal-CE ordered outer-test UIDs differ")
        expected_labels = wcc.prediction(reference["path"], spec["student"])[1]
        if not np.array_equal(labels, expected_labels):
            raise ValueError("Temporal-CE outer-test labels differ from retained CE")
        for key in ("main", "aux", "folded"):
            pred = arrays[key]
            if pred.shape != labels.shape or not np.issubdtype(pred.dtype, np.integer):
                raise ValueError(f"Invalid compact {key} predictions")
            measured = metrics(labels, pred)
            if measured != doc["metrics"][key]:
                raise ValueError(f"Stored {key} metrics differ from compact predictions")
        if spec["parity"] and doc["parity"]["differing_predictions_vs_ce"] != 0:
            raise ValueError("Zero-aux parity gate prediction differs from retained Student CE")
    if doc["parity"]["differing_predictions_vs_ce"] != int(doc["parity"]["differing_predictions_vs_ce"]):
        raise ValueError("Invalid parity count")
    return doc


def validate_job(frozen, spec):
    out = folder(spec)
    completion = out / "completion.json"
    if not completion.exists():
        return False
    expected = dict(
        evaluation_sha256=sha(out / "evaluation.json"),
        predictions_sha256=sha(out / "predictions.npz"),
        job=spec,
    )
    if read(completion) != expected:
        raise ValueError(f"Temporal-CE completion hash mismatch: {out}")
    validate_result(frozen, spec)
    return True


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="freeze source identity and job manifest")
    args = parser.parse_args()
    if not args.prepare:
        parser.error("use --prepare")
    frozen = prepare()
    print(f"[FROZEN] jobs={frozen['total_jobs']} subjects={frozen['total_subjects']} sha256={frozen_hash(frozen)}")


if __name__ == "__main__":
    main()
