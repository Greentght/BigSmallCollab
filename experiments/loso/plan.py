"""Full, deterministic paper LOSO plan generation and key-index checks."""
from __future__ import annotations

import hashlib

from experiments.records import identity as code_identity
from experiments.registry import MI, TEACHERS, STUDENTS, digest, require

from . import recipe
from .data import SEEDS, SUBJECTS

SCHEMA = "bsc.paper-plan.v1"
MAIN_SUITE = "cgtkd-loso-main-v1"
TKD_SUITE = "tkd-loso-control-v1"
EXPECTED_MAIN_KEYS = 7661
EXPECTED_MAIN_KEY_SHA256 = "696981291ff1cb6c1da4f6a376cc497753fc3eb49e33b5fad75ed8382013a3fe"

TEACHER_LABELS = {
    "cbramod": "CBraMod",
    "mirepnet": "MIRepNet",
    "neurogpt": "NeuroGPT",
}
STUDENT_LABELS = {
    "ifnet": "IFNet",
    "eegnet": "EEGNet",
    "adfcnn": "ADFCNN",
}
METHODS = {
    "Student Only": ("student_ce", "native"),
    "Teacher 100": ("teacher_ce_100", "native"),
    "Temporal-CE": ("temporal_ce", "fused"),
    "Vanilla KD": ("vanilla_kd", "native"),
    "Logit-std": ("logit_std", "native"),
    "FitNets": ("fitnets", "native"),
    "DLink": ("dlink", "native"),
    "CG-TKD": ("cg_tkd", "fused"),
}
PAIR_LABELS = ("Vanilla KD", "Logit-std", "FitNets", "DLink", "CG-TKD")
METHOD_SLUGS = {
    "Student Only": "student",
    "Teacher 100": "teacher100",
    "Temporal-CE": "temporal-ce",
    "Vanilla KD": "vanilla-kd",
    "Logit-std": "logit-std",
    "FitNets": "fitnets",
    "DLink": "dlink",
    "CG-TKD": "cg-tkd",
    "CSP+LDA": "csp-lda",
    "TKD": "tkd",
}


def key_tuple(row):
    return (
        row["dataset"],
        "" if row["held_out_subject"] is None else str(row["held_out_subject"]),
        "" if row["seed"] is None else str(row["seed"]),
        row["teacher"],
        row["student"],
        row["method"],
        row["primary_output"],
    )


def key_line(row):
    values = key_tuple(row)
    require(all("," not in value and "\n" not in value for value in values),
            "LOSO index field contains a CSV delimiter")
    return ",".join(values)


def key_sha256(rows):
    payload = "".join(line + "\n" for line in sorted(key_line(row) for row in rows))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _base_key(dataset, subject, seed, teacher="", student="", method="", output=""):
    return {
        "dataset": dataset,
        "held_out_subject": subject,
        "seed": seed,
        "teacher": teacher,
        "student": student,
        "method": method,
        "primary_output": output,
    }


def main_rows():
    rows = []
    for dataset in MI:
        for subject in range(1, SUBJECTS[dataset] + 1):
            rows.append(_base_key(dataset, subject, None, method="CSP+LDA", output="lda"))
            for seed in SEEDS:
                for student, student_label in STUDENT_LABELS.items():
                    rows.append(_base_key(
                        dataset, subject, seed, student=student_label,
                        method="Student Only", output="native"
                    ))
                    rows.append(_base_key(
                        dataset, subject, seed, student=student_label,
                        method="Temporal-CE", output="fused"
                    ))
                for teacher, teacher_label in TEACHER_LABELS.items():
                    rows.append(_base_key(
                        dataset, subject, seed, teacher=teacher_label,
                        method="Teacher 100", output="native"
                    ))
                for teacher, teacher_label in TEACHER_LABELS.items():
                    for student, student_label in STUDENT_LABELS.items():
                        for method_label in PAIR_LABELS:
                            rows.append(_base_key(
                                dataset, subject, seed, teacher=teacher_label,
                                student=student_label, method=method_label,
                                output=METHODS[method_label][1]
                            ))
    return rows


def tkd_rows():
    rows = []
    for dataset in MI:
        for subject in range(1, SUBJECTS[dataset] + 1):
            for seed in SEEDS:
                for teacher, teacher_label in TEACHER_LABELS.items():
                    for student, student_label in STUDENT_LABELS.items():
                        rows.append(_base_key(
                            dataset, subject, seed, teacher=teacher_label,
                            student=student_label, method="TKD", output="fused"
                        ))
    return rows


def _run_id(row):
    dataset = row["dataset"].lower()
    subject = int(row["held_out_subject"])
    seed = "na" if row["seed"] in (None, "") else str(row["seed"])
    teacher = next((k for k, value in TEACHER_LABELS.items() if value == row["teacher"]), "none")
    student = next((k for k, value in STUDENT_LABELS.items() if value == row["student"]), "none")
    method = METHOD_SLUGS[row["method"]]
    return f"losov1-{dataset}-s{subject:02d}-z{seed}-{method}-{teacher}-{student}"


def _csp_plan(row):
    dataset = row["dataset"]
    base = {
        "method": "csp_lda",
        "dataset": dataset,
        "key": "csp-lda",
        "subject": row["held_out_subject"],
        "seed": None,
        "protocol": {
            "split": "wcc_p_loso_v1_subject_holdout",
            "split_version": "wcc_p_loso_v1",
            "num_subjects": SUBJECTS[dataset],
            "classes": 4 if dataset == "BNCI2014001-4" else 2,
            "metric": "accuracy",
            "seeds": [],
            "few_shot": False,
            "loso": True,
            "input_samples": 1000,
            "sampling_rate_hz": 250,
        },
        "params": {
            "filter": "4th-order Butterworth 8-32 Hz, zero-phase per trial",
            "csp": "mne.decoding.CSP defaults",
            "lda": "sklearn LinearDiscriminantAnalysis defaults",
            "support_cache_seed": 666,
        },
        "source": "wcc_p_loso_v1 broadband raw data + verified held-out UID/label order",
        "source_config_sha256": "csp-mne-default-lda-default-v1",
    }
    base["config_sha256"] = digest(base)
    base["display_method"] = "CSP+LDA"
    base["primary_output"] = "lda"
    base["main_table_key"] = key_tuple(row)
    return base


def _resolved_plan(row, suite_id):
    method_label = row["method"]
    if method_label == "CSP+LDA":
        resolved = _csp_plan(row)
    else:
        if method_label == "TKD":
            technical_method = "tkd"
        else:
            technical_method = METHODS[method_label][0]
        if method_label == "Student Only":
            key = next(k for k, value in STUDENT_LABELS.items() if value == row["student"])
        elif method_label == "Teacher 100":
            key = next(k for k, value in TEACHER_LABELS.items() if value == row["teacher"])
        elif method_label == "Temporal-CE":
            student = next(k for k, value in STUDENT_LABELS.items() if value == row["student"])
            key = "mirepnet_" + student
        else:
            teacher = next(k for k, value in TEACHER_LABELS.items() if value == row["teacher"])
            student = next(k for k, value in STUDENT_LABELS.items() if value == row["student"])
            key = teacher + "_" + student
        resolved = recipe.plan(
            technical_method, row["dataset"], key, int(row["held_out_subject"]), int(row["seed"])
        )
        resolved["display_method"] = method_label
        resolved["primary_output"] = row["primary_output"]
        resolved["main_table_key"] = key_tuple(row)
    resolved["suite_id"] = suite_id
    return resolved


def build_plan(suite_id=MAIN_SUITE):
    if suite_id == MAIN_SUITE:
        rows = main_rows()
        require(len(rows) == EXPECTED_MAIN_KEYS, "main LOSO row count changed")
        require(key_sha256(rows) == EXPECTED_MAIN_KEY_SHA256,
                "main LOSO index differs from the approved expected key digest")
    elif suite_id == TKD_SUITE:
        rows = tkd_rows()
    else:
        raise ValueError(f"unknown LOSO suite: {suite_id}")

    rows.sort(key=key_line)
    entries = []
    for row in rows:
        resolved = _resolved_plan(row, suite_id)
        entry_hash = digest(resolved)
        entries.append({
            "run_id": _run_id(row),
            "resolved_plan": resolved,
            "entry_sha256": entry_hash,
        })
    require(len({entry["run_id"] for entry in entries}) == len(entries),
            "duplicate run ID in LOSO plan")
    identity = code_identity()
    envelope = {
        "schema_version": SCHEMA,
        "protocol": "loso",
        "suite_id": suite_id,
        "code_identity": {
            "git_head": identity.get("git_head"),
            "source_sha256": identity.get("source_sha256"),
            "archive_sha256": identity.get("archive_sha256"),
        },
        "key_count": len({key_line(row) for row in rows}),
        "key_manifest_sha256": key_sha256(rows),
        "entries": entries,
    }
    envelope["plan_sha256"] = digest(envelope)
    return envelope



def validate_entry_recipe(entry, suite_id):
    # Check one queued entry against its versioned canonical recipe.
    require(
        isinstance(entry, dict)
        and isinstance(entry.get("resolved_plan"), dict)
        and entry.get("entry_sha256") == digest(entry["resolved_plan"]),
        "selected plan entry checksum mismatch",
    )
    resolved = entry["resolved_plan"]
    key = resolved.get("main_table_key")
    require(isinstance(key, (list, tuple)) and len(key) == 7,
            "selected plan entry has an invalid main-table key")
    dataset, subject, seed, teacher, student, method, output = key
    row = {
        "dataset": dataset,
        "held_out_subject": None if subject in (None, "") else int(subject),
        "seed": None if seed in (None, "") else int(seed),
        "teacher": teacher,
        "student": student,
        "method": method,
        "primary_output": output,
    }
    require(entry.get("run_id") == _run_id(row),
            "selected run ID differs from its resolved key")
    expected = _resolved_plan(row, suite_id)
    require(digest(expected) == digest(resolved),
            f"selected resolved recipe differs from the pinned registry: {entry['run_id']}")
    return expected

def validate_envelope(value, *, require_current_code=False):
    require(isinstance(value, dict), "plan envelope must be an object")
    require(value.get("schema_version") == SCHEMA, "unsupported plan envelope")
    require(value.get("protocol") == "loso", "plan protocol is not LOSO")
    stored = value.get("plan_sha256")
    body = {k: v for k, v in value.items() if k != "plan_sha256"}
    require(stored == digest(body), "plan envelope checksum mismatch")
    entries = value.get("entries")
    require(isinstance(entries, list) and entries, "plan has no entries")
    ids = set()
    for entry in entries:
        require(
            isinstance(entry, dict)
            and set(entry) == {"run_id", "resolved_plan", "entry_sha256"},
            "malformed LOSO plan entry",
        )
        resolved = entry["resolved_plan"]
        require(entry["entry_sha256"] == digest(resolved), "entry checksum mismatch")
        row = dict(zip(
            ("dataset", "held_out_subject", "seed", "teacher", "student", "method", "primary_output"),
            resolved["main_table_key"],
        ))
        require(entry["run_id"] == _run_id(row), "run ID differs from the resolved key")
        require(entry["run_id"] not in ids, "duplicate run ID")
        ids.add(entry["run_id"])
    rows = [dict(zip(
        ("dataset", "held_out_subject", "seed", "teacher", "student", "method", "primary_output"),
        entry["resolved_plan"]["main_table_key"],
    )) for entry in entries]
    require(value.get("key_count") == len({key_line(row) for row in rows}),
            "plan key count mismatch")
    require(value.get("key_manifest_sha256") == key_sha256(rows),
            "plan key manifest mismatch")
    if value.get("suite_id") == MAIN_SUITE:
        require(len(rows) == EXPECTED_MAIN_KEYS, "main suite expected row count mismatch")
        require(len({key_line(row) for row in rows}) == EXPECTED_MAIN_KEYS,
                "main suite has duplicate expected keys")
        require(key_sha256(rows) == EXPECTED_MAIN_KEY_SHA256,
                "main suite expected-key digest mismatch")
    if require_current_code:
        identity = code_identity()
        expected_code_identity = {
            "git_head": identity.get("git_head"),
            "source_sha256": identity.get("source_sha256"),
            "archive_sha256": identity.get("archive_sha256"),
        }
        require(value.get("code_identity") == expected_code_identity,
                "plan code identity differs from this checkout")
    return value
