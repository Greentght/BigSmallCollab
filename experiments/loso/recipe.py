"""Verified LOSO task recipes built on the retained native model registry."""
from __future__ import annotations

import copy
from functools import lru_cache
from pathlib import Path

from experiments.registry import MI, Registry, digest, require

from .data import SEEDS, SUBJECTS

LOSO_FINAL = Path(__file__).resolve().parents[2] / "configs/paper_loso_40c4e44/final"
PROFILE = "wcc_p_loso_v1_subject_holdout"
PAIR_METHODS = ("vanilla_kd", "logit_std", "fitnets", "dlink")
REGISTRY_METHODS = ("student_ce", "teacher_ce_100", "cg_tkd", "tkd")
LOSO_METHODS = ("student_ce", "teacher_ce_100", "temporal_ce", "cg_tkd", "tkd") + PAIR_METHODS


def _loso_protocol(protocol, dataset):
    out = copy.deepcopy(protocol)
    out.update(
        split=PROFILE,
        split_version="wcc_p_loso_v1",
        calibration_fraction=None,
        test_fraction=None,
        num_subjects=SUBJECTS[dataset],
        seeds=list(SEEDS),
        classes=int(protocol["classes"]),
        metric="accuracy",
        few_shot=False,
        loso=True,
    )
    return out


def _native_pair(dataset, teacher, student):
    teacher_row = Registry(directory=LOSO_FINAL, paper_scope=False, selection=("teacher_ce_100", dataset, teacher)).plan(
        "teacher_ce_100", dataset, teacher, 1, SEEDS[0]
    )
    student_row = Registry(directory=LOSO_FINAL, paper_scope=False, selection=("student_ce", dataset, student)).plan(
        "student_ce", dataset, student, 1, SEEDS[0]
    )
    require(
        teacher_row["protocol"]["numerics"] == student_row["protocol"]["numerics"],
        "teacher and student backend recipes disagree",
    )
    native = {
        teacher: copy.deepcopy(teacher_row["native"][teacher]),
        student: copy.deepcopy(student_row["native"][student]),
    }
    sources = {
        "teacher": teacher_row["config_sha256"],
        "student": student_row["config_sha256"],
    }
    return native, teacher_row["protocol"], sources


def _resolve(method, dataset, key):
    require(dataset in MI, "unknown LOSO dataset")
    if method in REGISTRY_METHODS:
        if method == "student_ce":
            require(key in ("ifnet", "eegnet", "adfcnn"), "unknown student")
        elif method == "teacher_ce_100":
            require(key in ("mirepnet", "cbramod", "neurogpt"), "unknown teacher")
        else:
            require(
                len(key.split("_")) == 2
                and key.split("_")[0] in ("mirepnet", "cbramod", "neurogpt")
                and key.split("_")[1] in ("ifnet", "eegnet", "adfcnn"),
                "unknown teacher/student pair",
            )
        base = Registry(directory=LOSO_FINAL, paper_scope=False, selection=(method, dataset, key)).plan(
            method, dataset, key, 1, SEEDS[0]
        )
        row = {
            k: copy.deepcopy(v)
            for k, v in base.items()
            if k not in ("subject", "seed", "config_sha256")
        }
        row["protocol"] = _loso_protocol(row["protocol"], dataset)
        row["source_config_sha256"] = base["config_sha256"]
        row["source"] = "verified native recipe + wcc_p_loso_v1 subject holdout"
        return row

    if method == "temporal_ce":
        require(key.startswith("mirepnet_"), "Temporal-CE uses its retained pair recipe")
        student = key.split("_", 1)[1]
        require(student in ("ifnet", "eegnet", "adfcnn"), "unknown student")
        base = Registry(directory=LOSO_FINAL, paper_scope=False, selection=("cg_tkd", dataset, key)).plan(
            "cg_tkd", dataset, key, 1, SEEDS[0]
        )
        params = base["params"]
        keep = (
            "kd_weight",
            "warmup_epochs",
            "ramp_epochs",
            "head_seed_offset",
            "target_steps",
            "aux_head_lr",
            "head_model_seed_offset",
        )
        row = {
            k: copy.deepcopy(v)
            for k, v in base.items()
            if k not in ("subject", "seed", "config_sha256", "fusion")
        }
        row["method"] = "temporal_ce"
        row["params"] = {k: copy.deepcopy(params[k]) for k in keep}
        row["protocol"] = _loso_protocol(row["protocol"], dataset)
        row["source_config_sha256"] = base["config_sha256"]
        row["source"] = "verified CG-TKD native recipe + Temporal-CE objective + wcc_p_loso_v1"
        return row

    require(method in PAIR_METHODS, f"unsupported LOSO method: {method}")
    parts = key.split("_")
    require(len(parts) == 2, "pair key must be teacher_student")
    teacher, student = parts
    require(teacher in ("mirepnet", "cbramod", "neurogpt"), "unknown teacher")
    require(student in ("ifnet", "eegnet", "adfcnn"), "unknown student")
    native, protocol, source_hashes = _native_pair(dataset, teacher, student)
    params = {
        "temperature": 4.0,
        "kd_weight": 0.5,
        "warmup_epochs": 5,
        "ramp_epochs": 5,
        "hint_epochs": 20,
        "dlink_temperature": 2.0,
        "dlink_weight": 0.8 if dataset == "BNCI2014001-4" else 0.2,
    }
    return {
        "method": method,
        "dataset": dataset,
        "key": key,
        "native": native,
        "params": params,
        "protocol": _loso_protocol(protocol, dataset),
        "source": "verified teacher_ce_100 + student_ce recipes + LOSO method settings",
        "source_config_sha256": digest(source_hashes),
    }


@lru_cache(maxsize=None)
def _base_plan(method, dataset, key):
    resolved = _resolve(method, dataset, key)
    resolved["config_sha256"] = digest(
        {k: v for k, v in resolved.items() if k != "config_sha256"}
    )
    return resolved


def plan(method, dataset, key, subject, seed):
    require(method in LOSO_METHODS, "unknown LOSO method")
    require(dataset in SUBJECTS, "unknown LOSO dataset")
    require(type(subject) is int and 1 <= subject <= SUBJECTS[dataset],
            "subject is 1-based and must be in range")
    require(type(seed) is int and seed in SEEDS, "invalid LOSO seed")
    return dict(copy.deepcopy(_base_plan(method, dataset, key)), subject=subject, seed=seed)


def checked_plan(value):
    expected = plan(
        value["method"], value["dataset"], value["key"], value["subject"], value["seed"]
    )
    require(digest(expected) == digest(value), "LOSO plan differs from its canonical recipe")
    return expected
