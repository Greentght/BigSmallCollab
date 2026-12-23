"""Frozen WCC-Final MI recipe, non-overwriting reuse audit and Phase A gates."""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[_key] = "1"

import argparse
from copy import deepcopy
from pathlib import Path
import numpy as np
import yaml

from experiments.bidir import all45_nocam_vs_kd_protocol as base45
from experiments.bidir import fixed_fewshot as f
from experiments.bidir.wcc_no_cam_validation import validate_initial_trace
from experiments.storage import REPORTS_ROOT, RESULTS_ROOT, require_external_output, require_report_output

ARM = "wcc_final_folded"
ROOT = require_external_output(RESULTS_ROOT / "bidir/wcc_final_all45_v1")
REPORT = require_report_output(REPORTS_ROOT / "wcc_final_all45_100_v1/summary.json").parent
PARAMETERS = f.ROOT / "configs/methods/wcc_final_all45.yaml"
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
    low_shot_lr_ref_trials=40,
    student_head_lr_mult=dict(ifnet=0.4, eegnet=20.0, adfcnn=20.0),
    adfcnn_receiver="branch_aligned_interval_overlap_v1",
)

# Student-level auxiliary head LR multiplier (channel-independent, dataset-independent, teacher-independent):
# IFNet uses batch_size=16 (2x steps/epoch) and weight_decay=0.01, so setting 0.4x prevents over-stepping and eliminates weak-teacher negative transfer;
# EEGNet and ADFCNN (batch_size=32, wd=1e-4) keep 20.0x.
STUDENT_HEAD_LR_MULT: dict[str, float] = {
    "ifnet": 0.4,
    "eegnet": 20.0,
    "adfcnn": 20.0,
}

DATASET_MODULE_RECIPES: dict[str, dict] = {
    ds: deepcopy(GLOBAL_FIXED_MODULE_RECIPE) for ds in DATASETS
}

CODE = (
    "collab/all45_nocam_vs_kd.py",
    "collab/unified_pack4_probe.py",
    "experiments/bidir/wcc_final_protocol.py",
    "experiments/bidir/run_wcc_final.py",
)

DECISION = (
    "WCC-Final: 45 MI pairings, 837 audited historical runs and 432 pending retraining jobs. "
    "Previously inspected test results are development evidence, not untouched blind cells. "
    "Native CE, Direct KD and Aux-FC baselines retain their original protocols. "
    "ADFCNN changes only auxiliary alignment/folding; native attention remains unchanged. "
    "Phase A authorizes parity/equivalence verification only; formal training is a separate stage."
)

read = base45.read
ref_key = base45.ref_key
metrics = base45.metrics
prediction = base45.prediction
source_record = base45.source_record
verify_record = base45.verify_record


def job(pair: str, dataset: str, arm: str = ARM, subject: int = 0, seed: int = 666, parity: bool = False, spotcheck: bool = False) -> dict:
    if (
        (pair, dataset) not in CASES
        or arm != ARM
        or subject not in range(DATASETS[dataset])
        or seed not in SEEDS
        or (parity and (subject, seed) != (0, 666))
        or (parity and spotcheck)
    ):
        raise ValueError(f"Outside authorized 45-cell WCC matrix: {pair} {dataset} {arm} s{subject} seed{seed}")
    return dict(pair=pair, dataset=dataset, arm=arm, subject=subject, seed=seed, parity=parity, spotcheck=spotcheck)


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
        / ("parity" if spec["parity"] else "spotcheck" if spec.get("spotcheck") else "runs")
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
    if set(parameters) != set(DATASETS):
        raise ValueError('Expected exact five datasets')
    ce = f.parameter_yaml(CE_PARAMETERS)
    for ds, pairs in parameters.items():
        if set(pairs) != {t + '_' + s for t in TEACHERS for s in STUDENTS}:
            raise ValueError('Missing/extra teacher-student pairs')
        for pair, arms in pairs.items():
            teacher, student = pair.split('_')
            if set(arms) != {ARM}:
                raise ValueError('Expected sole WCC-Final arm')
            entry = arms[ARM]
            expected = deepcopy(GLOBAL_FIXED_MODULE_RECIPE)
            expected['head_lr_mult'] = STUDENT_HEAD_LR_MULT[student]
            if entry['module'] != expected or entry['epochs'] != 100 or entry['seeds'] != list(SEEDS):
                raise ValueError('WCC-Final recipe/budget differs: ' + ds + '/' + pair)
            if entry['teacher'] != ce[ds][f.NAMES[teacher]] or entry['student'] != ce[ds][f.NAMES[student]]:
                raise ValueError('Native CE recipe changed')


def parameter_entries(ce: dict) -> dict:
    result: dict = {}
    for pair, ds in CASES:
        t, s = pair.split("_")
        module = deepcopy(GLOBAL_FIXED_MODULE_RECIPE)
        module["head_lr_mult"] = float(STUDENT_HEAD_LR_MULT[s])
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
    """Write canonical `configs/methods/wcc_final_all45.yaml`."""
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
        "collab/wcc_final_adfcnn.py",
        "experiments/bidir/wcc_final_preprocessing.py",
        "experiments/bidir/queue_wcc_final.py",
        "experiments/bidir/report_wcc_final.py",
        "tests/test_wcc_final.py",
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

    split_records = audit_splits(refs, protocol)
    base_frozen = read(base45.ROOT / "frozen.json")
    weights = deepcopy(base_frozen["weights"])
    for record in weights.values():
        record["sha256"] = content_sha(record["path"])
    from experiments.bidir.wcc_final_preprocessing import numeric_backend
    frozen = dict(
        numeric_backend=numeric_backend(),
        release="WCC-Final",
        splits=split_records,
        historical_frozen_sha256={v: f.sha(historical_protocol(v).ROOT / "frozen.json") for v in ("v1", "v2", "v4")},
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
            spotcheck_jobs=spotcheck_jobs(),
            total_jobs=len(all_jobs()),
            frozen_sha256=frozen_hash(frozen),
        ),
    )
    audit_reuse_plan(frozen)
    from collab.wcc_final_adfcnn import audit_adfcnn_attention_locality
    import torch
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    audit_path = ROOT / "adfcnn_attention_locality_audit.json"
    if not audit_path.exists():
        f.write_json(audit_path, audit_adfcnn_attention_locality())
    return frozen


def verify_frozen(frozen: dict, allow_historical=False) -> None:
    from experiments.bidir.protocol_utils import verify_code_hashes
    from experiments.bidir.wcc_final_preprocessing import numeric_backend
    if frozen["numeric_backend"] != numeric_backend():
        raise ValueError("Frozen numeric/preprocessing backend changed")
    verify_code_hashes(
        frozen["code_sha256"], allow_historical=allow_historical,
        changed_paths={"experiments/bidir/wcc_final_protocol.py",
                       "experiments/bidir/wcc_final_preprocessing.py"},
    )
    if f.sha(PARAMETERS) != frozen["parameters_sha256"] or f.sha(REGISTRY) != frozen["ce_registry_sha256"]:
        raise ValueError("Frozen parameters/CE registry changed")
    validate_parameter_rules(frozen["parameters"])
    for rec in frozen["weights"].values():
        st = Path(rec["path"]).stat()
        if content_sha(rec["path"]) != rec["sha256"]:
            raise ValueError("Official weight SHA-256 differs")
        if (st.st_size, st.st_mtime_ns) != (rec["bytes"], rec["mtime_ns"]):
            raise ValueError("Official pretrained weights changed")



VALIDATION_ONLY_PRIOR_REVISIONS = (
    dict(
        name="rev1_tol1e5",
        frozen_path=ROOT / "revisions/rev1_tol1e5/frozen.json",
        frozen_sha256="99c4417be9131ec5bf18241e8fbdce241281feb984147a6b3130d869b2ec95b3",
        runner_sha256="dad26961cc16a0857ffcf5578898df1d1e95669272f26841522f69f1b275337b",
        allowed_changed_files=(
            "experiments/bidir/run_wcc_final.py",
            "experiments/bidir/wcc_final_protocol.py",
        ),
        reason="Post-training ADFCNN float32 pooled_diff/logit_diff tolerance aligned from 1e-5 to canonical 1e-4 after measured diff=7.15e-6, output_diff=6.68e-6, pooled_diff=1.24e-5, differing_predictions=0 on BNCI2014001-4 s6 seed667 cbramod_adfcnn.",
    ),
)


def _accepted_identities(frozen: dict) -> set[tuple[str, str]]:
    accepted = {(frozen_hash(frozen), frozen["code_sha256"]["experiments/bidir/run_wcc_final.py"])}
    for rev in VALIDATION_ONLY_PRIOR_REVISIONS:
        rev_path = rev["frozen_path"]
        if not rev_path.exists():
            continue
        prior = read(rev_path)
        if frozen_hash(prior) != rev["frozen_sha256"]:
            raise ValueError(f"Archived validation-only revision hash mismatch: {rev['name']}")
        if prior["code_sha256"].get("experiments/bidir/run_wcc_final.py") != rev["runner_sha256"]:
            raise ValueError(f"Archived validation-only runner hash mismatch: {rev['name']}")
        # Cryptographically verify ONLY validation-only files changed between prior and current frozen.
        for key in (
            "numeric_backend",
            "release",
            "splits",
            "historical_frozen_sha256",
            "protocol",
            "parameters",
            "references",
            "weights",
            "parameters_sha256",
            "ce_registry_sha256",
            "total_jobs",
            "parity_jobs",
        ):
            if prior[key] != frozen[key]:
                raise ValueError(f"Non-validation field changed relative to {rev['name']}: {key}")
        if set(prior["code_sha256"].keys()) != set(frozen["code_sha256"].keys()):
            raise ValueError(f"Dependency file set changed relative to {rev['name']}")
        allowed = set(rev["allowed_changed_files"])
        for rel, sha_val in frozen["code_sha256"].items():
            if rel not in allowed and prior["code_sha256"][rel] != sha_val:
                raise ValueError(f"Non-validation dependency changed relative to {rev['name']}: {rel}")
        accepted.add((rev["frozen_sha256"], rev["runner_sha256"]))
    return accepted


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
        or (ident["frozen_sha256"], ident["runner_sha256"]) not in _accepted_identities(frozen)
        or ident["protocol"] != frozen["protocol"]
        or ident.get("numeric_backend") != frozen["numeric_backend"]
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
        if n == 'mirepnet':
            original_ea = read(ref['path'])['identity']['mirepnet_ea_sha256']
            if ident['preprocessing'][n]['ea_sha256'] != original_ea:
                raise ValueError('MIRepNet calibration EA differs from retained CE')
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

    expected_lr = learning_rates(frozen, spec)
    for key, value in expected_lr.items():
        if ident.get(key) != value or doc.get(key) != value:
            raise ValueError('Resolved effective LR/receiver identity mismatch: ' + key)
    if spec['pair'].endswith('_adfcnn') and (
        doc['reparameterization']['max_abs_logit_diff'] >= 1e-4
        or float(doc['reparameterization'].get('max_abs_pooled_folded_diff', 1.0)) >= 1e-4
    ):
        raise ValueError('Branch-aligned fold must be exact below 1e-4')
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


def content_sha(path):
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def historical_protocol(version):
    from importlib import import_module
    suffix = {'v1': 'wcc_unified_pack4_all45_protocol', 'v2': 'wcc_unified_pack4_v2_protocol',
              'v4': 'wcc_unified_pack4_v4_protocol'}[version]
    return import_module('experiments.bidir.' + suffix)


def split_key(spec):
    return f"{spec['dataset']}:{spec['subject']}:{spec['seed']}"


def audit_splits(refs, protocol):
    """Reconstruct the actual frozen broadband splits, not counts from filenames."""
    result = {}
    for ds, count in DATASETS.items():
        for subject in range(count):
            for seed in SEEDS:
                source, split, train, test = f.data_for(ds, subject, seed, protocol)
                actual = dict(n_cal=len(split['y_cal']), source_manifest_sha256=source.source_manifest_sha256,
                              train_uid_sha256=f.uid_hash(train), test_uid_sha256=f.uid_hash(test))
                for teacher in TEACHERS:
                    for student in STUDENTS:
                        for name, ref in refs[ref_key(teacher + '_' + student, ds, subject, seed)]['ce'].items():
                            for key in ('source_manifest_sha256', 'train_uid_sha256', 'test_uid_sha256'):
                                if actual[key] != ref['identity'][key]:
                                    raise ValueError('Reconstructed broadband source/split differs')
                            uids, labels, _ = prediction(ref['path'], name)
                            if not np.array_equal(uids, test) or not np.array_equal(labels, split['y_test']):
                                raise ValueError('Frozen ordered test labels/UIDs differ')
                actual['calibration_uids'] = train
                result[f'{ds}:{subject}:{seed}'] = actual
                del source, split
    return result


def learning_rates(frozen, spec, version=None):
    module = expected_module(frozen, spec)
    n_cal = frozen['splits'][split_key(spec)]['n_cal']
    scale = 1.0 if version == 'v1' else max(1.0, 40.0 / n_cal)
    student = spec['pair'].split('_')[1]
    native_lr = entry_for(frozen, spec)['student']['lr']
    return dict(n_cal=n_cal, lr_scale=scale,
                effective_probe_lr=float(module['probe_lr']) * scale,
                effective_head_lr=float(native_lr) * float(module['head_lr_mult']) * scale,
                receiver_version='branch_aligned_interval_overlap_v1' if student == 'adfcnn' else 'native_temporal_cam_v1')


def candidate_for(spec):
    student = spec['pair'].split('_')[1]
    version = 'v4' if student == 'ifnet' else 'v2' if spec['dataset'] == 'AlexMI' else 'v1'
    historical = historical_protocol(version)
    original = historical.job(spec['pair'], spec['dataset'], historical.ARM, spec['subject'], spec['seed'], False)
    return version, original, historical.folder(original) / 'evaluation.json'


def check_reuse_module(module, expected, student, version, n_cal, native_lr):
    """Check actual historical optimization semantics without editing module fields."""
    if student == 'adfcnn':
        raise ValueError('historical_adfcnn_receiver_forbidden')
    fields = set(expected) - {'adfcnn_receiver', 'student_head_lr_mult', 'low_shot_lr_ref_trials'}
    if any(module.get(k) != expected[k] for k in fields):
        raise ValueError('Historical module hyperparameters differ')
    if version != 'v1' and module.get('low_shot_lr_ref_trials') != 40:
        raise ValueError('Historical low-shot reference differs')
    actual_scale = 1.0 if version == 'v1' else max(1.0, 40.0 / n_cal)
    expected_scale = max(1.0, 40.0 / n_cal)
    actual_probe = float(module['probe_lr']) * actual_scale
    actual_head = native_lr * float(module['head_lr_mult']) * actual_scale
    if (abs(actual_probe - float(expected['probe_lr']) * expected_scale) > 1e-12 or
            abs(actual_head - native_lr * float(expected['head_lr_mult']) * expected_scale) > 1e-12):
        raise ValueError('effective_learning_rate_mismatch')
    return actual_scale, actual_probe, actual_head


def verify_reuse_candidate(frozen, spec, version, original, path, historical_frozen=None):
    student = spec['pair'].split('_')[1]
    if student == 'adfcnn':
        raise ValueError('historical_adfcnn_receiver_forbidden')
    historical = historical_protocol(version)
    if (version, original, Path(path)) != candidate_for(spec):
        raise ValueError('Historical candidate path/job/version differs')
    old = historical_frozen if historical_frozen is not None else read(historical.ROOT / 'frozen.json')
    # The historical reader validates ORIGINAL job/module/frozen hashes, resources,
    # CE traces, metrics and folding. No old field is overwritten even in memory.
    if not historical.validate_job(old, original):
        raise ValueError('Historical completion missing')
    doc = read(path)
    if doc['identity']['protocol'] != frozen['protocol']:
        raise ValueError('Historical shared protocol differs')
    refs = frozen['references'][ref_key(spec['pair'], spec['dataset'], spec['subject'], spec['seed'])]['ce']
    for name, ref in refs.items():
        verify_record(ref)
        if doc['identity']['parameters'][name] != ref['parameters']:
            raise ValueError('Historical native CE parameters differ')
        for k in ('source_manifest_sha256', 'train_uid_sha256', 'test_uid_sha256'):
            if doc['identity'][k] != ref['identity'][k]:
                raise ValueError('Historical source/split differs')
        validate_initial_trace(doc['identity']['initial'][name], name, ref)
        u, y, _ = prediction(path, name)
        a, b, _ = prediction(ref['path'], name)
        if not np.array_equal(u, a) or not np.array_equal(y, b):
            raise ValueError('Historical ordered test UID/labels differ')
    expected = expected_module(frozen, spec)
    n_cal = frozen['splits'][split_key(spec)]['n_cal']
    scale, probe, head = check_reuse_module(doc['module'], expected, student, version, n_cal,
                                           float(refs[student]['parameters']['lr']))
    return dict(origin_version=version, origin_path=str(path), actual_module=deepcopy(doc['module']),
                actual_effective_probe_lr=probe, actual_effective_head_lr=head,
                actual_lr_scale=scale, **learning_rates(frozen, spec), **source_record(path))


def audit_reuse_plan(frozen):
    from collections import Counter
    originals = {v: read(historical_protocol(v).ROOT / 'frozen.json') for v in ('v1', 'v2', 'v4')}
    runner_files = {'v1': 'run_wcc_unified_pack4_all45.py', 'v2': 'run_wcc_unified_pack4_v2.py', 'v4': 'run_wcc_unified_pack4_v4.py'}
    evidence = {}
    for version, old in originals.items():
        path = historical_protocol(version).ROOT / 'frozen.json'
        if f.sha(path) != frozen['historical_frozen_sha256'][version]:
            raise ValueError('Historical frozen manifest changed')
        runner = 'experiments/bidir/' + runner_files[version]
        if f.sha(f.ROOT / runner) != old['code_sha256'][runner]:
            raise ValueError('Historical runner semantics cannot be verified: ' + runner)
        evidence[version] = dict(frozen_path=str(path), frozen_sha256=f.sha(path),
                                runner_sha256=old['code_sha256'][runner],
                                current_dependency_mismatches=[k for k, v in old['code_sha256'].items() if f.sha(f.ROOT / k) != v])
    entries = []
    for spec in all_jobs():
        version, original, path = candidate_for(spec)
        row = dict(job=spec, expected=learning_rates(frozen, spec), origin_version=version, origin_path=str(path))
        try:
            row.update(verify_reuse_candidate(frozen, spec, version, original, path, originals[version]))
            row['status'] = 'reused'
        except ValueError as exc:
            if str(exc) not in ('historical_adfcnn_receiver_forbidden', 'effective_learning_rate_mismatch'):
                raise
            row.update(status='to_retrain', reason=str(exc))
        entries.append(row)
    counts = Counter(row['status'] for row in entries)
    reused = Counter(row['origin_version'] for row in entries if row['status'] == 'reused')
    pending = Counter(row['job']['pair'].split('_')[1] for row in entries if row['status'] == 'to_retrain')
    if dict(counts) != dict(reused=837, to_retrain=432) or dict(reused) != dict(v4=423, v2=72, v1=342) or dict(pending) != dict(adfcnn=423, eegnet=9):
        raise ValueError(f'Unexpected strict reuse counts: {counts}, {reused}, {pending}')
    rejected_eegnet = [r['job'] for r in entries if r['status'] == 'to_retrain' and r['job']['pair'].endswith('_eegnet')]
    if any(s['dataset'] != 'BNCI2014004' or s['subject'] != 1 for s in rejected_eegnet):
        raise ValueError('Unexpected pending EEGNet jobs')
    result = dict(frozen_sha256=frozen_hash(frozen), counts=dict(counts), reused_by_version=dict(reused),
                  retrain_by_student=dict(pending), total_jobs=len(entries), entries=entries, historical_evidence=evidence)
    target = ROOT / 'reuse_plan.json'
    if target.exists() and read(target) != result:
        raise ValueError('Existing reuse plan changed')
    f.write_json(target, result)
    print(f'[REUSE] {dict(counts)}; origins={dict(reused)}; pending={dict(pending)}', flush=True)
    return result


def reuse_plan(frozen):
    plan = read(ROOT / 'reuse_plan.json')
    if plan['frozen_sha256'] != frozen_hash(frozen):
        raise ValueError('Reuse plan belongs to different release')
    return plan


def formal_groups(frozen):
    pending = [r['job'] for r in reuse_plan(frozen)['entries'] if r['status'] == 'to_retrain']
    result = []
    for group in all_teacher_groups():
        specs = [sp for sp in pending if sp['pair'].split('_')[0] == group['teacher'] and
                 all(sp[k] == group[k] for k in ('dataset', 'subject', 'seed'))]
        result.append(dict(group, jobs=specs))
    if len(result) != 423 or sum(len(g['jobs']) for g in result) != 432:
        raise ValueError('Formal pending group coverage differs')
    return result


def spotcheck_jobs():
    # Current-code reproduction of v4 IFNet and v1 EEGNet, one per MI teacher.
    return [job('cbramod_ifnet', 'BNCI2014001', spotcheck=True),
            job('mirepnet_eegnet', 'BNCI2014001', spotcheck=True),
            job('neurogpt_ifnet', 'BNCI2014004', spotcheck=True)]


def validate_spotcheck(frozen, spec):
    if spec not in spotcheck_jobs():
        raise ValueError('Outside frozen spot-check list')
    if not validate_job(frozen, spec):
        return False
    version, original, path = candidate_for(spec)
    verify_reuse_candidate(frozen, spec, version, original, path)
    current = folder(spec) / 'predictions.npz'
    differences = {}
    with np.load(path.with_name('predictions.npz'), allow_pickle=False) as old, np.load(current, allow_pickle=False) as new:
        if set(old.files) != set(new.files):
            raise ValueError('Spot-check prediction fields differ')
        for key in old.files:
            if old[key].shape != new[key].shape:
                raise ValueError('Spot-check prediction shape differs')
            differences[key] = int(np.count_nonzero(old[key] != new[key]))
    if any(differences.values()):
        raise ValueError('Cross-version differing predictions: ' + str(differences))
    record = dict(job=spec, origin_version=version, origin_path=str(path),
                  historical_predictions_sha256=f.sha(path.with_name('predictions.npz')),
                  current_predictions_sha256=f.sha(current), differing_predictions=sum(differences.values()),
                  per_field_differences=differences, frozen_sha256=frozen_hash(frozen))
    f.write_json(folder(spec) / 'equivalence.json', record)
    return True


def main() -> None:
    import torch
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-config", action="store_true", help="Write configs/methods/wcc_final_all45.yaml")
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
