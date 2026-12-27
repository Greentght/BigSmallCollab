"""Ordered whole-segment KD controls for the four within-subject MI tasks."""
from pathlib import Path
from functools import lru_cache
import copy

from . import kd3_final
from .registry import FINAL, Registry, digest, require

DATASETS = ("BNCI2014001", "BNCI2014001-4", "BNCI2014004", "BNCI2015001")
TEACHERS = ("mirepnet", "cbramod", "neurogpt")
STUDENTS = ("ifnet", "eegnet", "adfcnn")
METHODS = kd3_final.METHODS


def _directory(directory):
    return FINAL if directory is None else Path(directory)


@lru_cache(maxsize=None)
def _registry(directory, method, dataset, key, paper_scope=None):
    return Registry(
        directory=Path(directory), selection=(method, dataset, key), paper_scope=paper_scope
    )


@lru_cache(maxsize=None)
def _method_params(method):
    return kd3_final.method_params(method)


def seeds(dataset, student, directory=None):
    registry = _registry(
        _directory(directory), "student_ce", dataset, student
    )
    plan = registry.resolve("student_ce", dataset, student)
    return tuple(plan["protocol"]["seeds"])


def plan(method, dataset, key, subject, seed, directory=None, paper_scope=None):
    require(method in METHODS and dataset in DATASETS, "unsupported ordered KD")
    names = key.split("_")
    require(
        len(names) == 2 and names[0] in TEACHERS and names[1] in STUDENTS,
        "invalid ordered KD pair",
    )
    teacher, student = names
    directory = _directory(directory)
    sr = _registry(directory, "student_ce", dataset, student, paper_scope).plan(
        "student_ce", dataset, student, subject, seed
    )
    tr = _registry(directory, "teacher_ce_100", dataset, teacher, paper_scope).resolve(
        "teacher_ce_100", dataset, teacher
    )
    params = copy.deepcopy(_method_params(method))
    if method == "dlink":
        params["dlink_weight"] = 0.8 if dataset == "BNCI2014001-4" else 0.2
    protocol = dict(sr["protocol"], split="ordered_per_class_subject_30_70")
    result = dict(
        method=method,
        dataset=dataset,
        key=key,
        native={teacher: tr["native"][teacher], student: sr["native"][student]},
        params=params,
        protocol=protocol,
        fusion={"mode": "native_main"},
        source="ordered_bnci_kd4_v1",
        source_config_sha256=digest([tr["config_sha256"], sr["config_sha256"], params]),
    )
    result["config_sha256"] = digest(result)
    return dict(result, subject=subject, seed=seed)


def checked_plan(p):
    current = plan(*(p[k] for k in ("method", "dataset", "key", "subject", "seed")))
    require(digest(current) == digest(p), "ordered KD plan changed")
    return current


run = kd3_final.run
