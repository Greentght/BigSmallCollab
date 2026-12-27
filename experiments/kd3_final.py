"""Final BNCI2015001 whole-segment KD controls using verified CE recipes."""
from __future__ import annotations

import argparse
import copy
import json

from .registry import Registry, digest, read_yaml, require, ROOT

DATASET = "BNCI2015001"
TEACHERS = ("cbramod", "mirepnet", "neurogpt")
STUDENTS = ("eegnet", "adfcnn")
METHODS = ("vanilla_kd", "logit_std", "fitnets", "dlink")
RECIPE = ROOT / "configs/protocols/kd3_final_15001.yaml"
PARAMS = {"temperature", "kd_weight", "warmup_epochs", "ramp_epochs",
          "hint_epochs", "dlink_temperature", "dlink_weight"}
_CACHE = None


def method_params(method):
    cfg = read_yaml(RECIPE)
    require(set(cfg) == {"schema", "dataset", "teachers", "students", "methods"}
            and cfg["schema"] == "bsc.kd3_final_15001.v1" and cfg["dataset"] == DATASET
            and tuple(cfg["teachers"]) == TEACHERS and tuple(cfg["students"]) == STUDENTS
            and set(cfg["methods"]) == set(METHODS), "invalid KD3 recipe")
    p = cfg["methods"][method]
    require(set(p) == PARAMS and p["temperature"] > 0 and p["kd_weight"] > 0
            and p["dlink_temperature"] > 0 and p["dlink_weight"] > 0
            and type(p["hint_epochs"]) is int and p["hint_epochs"] == 20
            and type(p["warmup_epochs"]) is int and p["warmup_epochs"] >= 0
            and type(p["ramp_epochs"]) is int and p["ramp_epochs"] > 0,
            "invalid KD3 objective")
    return copy.deepcopy(p)



def plan(method, dataset, key, subject, seed):
    require(method in METHODS and dataset == DATASET, "unsupported KD3 method or dataset")
    names = key.split("_")
    require(len(names) == 2 and names[0] in TEACHERS and names[1] in STUDENTS,
            "unsupported KD3 pair")
    teacher, student = names
    sr = Registry(selection=("student_ce", dataset, student)).plan(
        "student_ce", dataset, student, subject, seed)
    tr = Registry(selection=("teacher_ce_100", dataset, teacher)).resolve(
        "teacher_ce_100", dataset, teacher)
    require(sr["protocol"]["split"] == "ordered_per_class_subject_30_70"
            and sr["protocol"]["seeds"] == ([0, 1, 2] if student == "eegnet" else [666, 667, 668]),
            "final student split or seeds changed")
    require(sr["native"][student]["epochs"] == (50 if student == "eegnet" else 100)
            and tr["native"][teacher]["epochs"] == 100, "final training budget changed")
    require(sr["protocol"]["numerics"] == tr["protocol"]["numerics"]
            and sr["protocol"]["cudnn_deterministic"] == tr["protocol"]["cudnn_deterministic"]
            and sr["protocol"]["cudnn_benchmark"] == tr["protocol"]["cudnn_benchmark"],
            "teacher/student numerical policy mismatch")
    p = method_params(method)
    require(p["hint_epochs"] < sr["native"][student]["epochs"], "invalid hint budget")
    result = dict(method=method, dataset=dataset, key=key,
                  native={teacher: tr["native"][teacher], student: sr["native"][student]},
                  params=p, protocol=sr["protocol"], fusion={"mode": "native_main"},
                  source="final_15001_kd3_v1",
                  source_config_sha256=digest([tr["config_sha256"], sr["config_sha256"], p]))
    result["config_sha256"] = digest(result)
    return dict(result, subject=subject, seed=seed)


def checked_plan(p):
    current = plan(*(p[k] for k in ("method", "dataset", "key", "subject", "seed")))
    require(digest(current) == digest(p), "KD3 configuration changed")
    return current


def teacher_targets(task):
    """Retained KD3 native teacher and layer taps, shared within one process."""
    import torch
    from .native_core import Native
    from .kd3_features import teacher_feature_tap
    from . import records

    global _CACHE
    name = task.names[0]
    identity = digest([name, task.seed, task.plan["native"][name],
                       task.trace["arrays"], task.trace["source"], records.identity()["source_sha256"]])
    if _CACHE is not None and _CACHE[0] == identity:
        _, logits, features, test, trace = _CACHE
        task.trace["models"][name] = copy.deepcopy(trace)
        return logits.to(task.device), features.to(task.device), test.to(task.device)
    n = Native(task, name)
    for epoch in range(1, n.epochs + 1):
        n.epoch(epoch)
    logits, features = [], []
    with torch.no_grad(), teacher_feature_tap(n.net, name) as tap:
        for chunk in n.train.split(n.batch):
            z = n.scores(chunk)[0]
            features.append(tap.take(len(chunk)).detach())
            logits.append(z.detach())
    logits, features = torch.cat(logits), torch.cat(features)
    test = n.scores(n.test)[0]
    require(logits.shape == (len(task.y), task.classes) and features.ndim == 4
            and len(features) == len(task.y) and torch.isfinite(logits).all()
            and torch.isfinite(features).all() and torch.isfinite(test).all(),
            "invalid teacher targets")
    _CACHE = (identity, logits.cpu(), features.cpu(), test.cpu(), copy.deepcopy(n.trace))
    return logits, features, test


def run(task):
    from .kd3_methods import train_student
    from . import mi as fixed
    logits, features, test = teacher_targets(task)
    task.trace["teacher_targets"] = dict(
        calibration_logits_sha256=fixed.array_sha(logits.cpu().numpy()),
        calibration_features_sha256=fixed.array_sha(features.cpu().numpy()),
        test_logits_sha256=fixed.array_sha(test.cpu().numpy()),
        feature_shape=list(features.shape))
    student = train_student(task, task.method, logits,
                            features if task.method in ("fitnets", "dlink") else None)
    return {task.names[0]: test, task.names[1]: student}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("plan", "train"))
    p.add_argument("--teacher", choices=TEACHERS, required=True)
    p.add_argument("--student", choices=STUDENTS, required=True)
    p.add_argument("--method", choices=METHODS + ("all",), required=True)
    p.add_argument("--subject", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--run-id")
    p.add_argument("--gpu", type=int)
    p.add_argument("--confirm-train", action="store_true")
    args = p.parse_args()
    methods = METHODS if args.method == "all" else (args.method,)
    plans = [plan(m, DATASET, args.teacher + "_" + args.student, args.subject, args.seed)
             for m in methods]
    if args.action == "plan":
        print(json.dumps(plans, indent=2, ensure_ascii=False))
        return
    require(args.run_id and args.confirm_train, "train requires --run-id and --confirm-train")
    from .runtime import execute
    for item in plans:
        rid = args.run_id + "." + item["method"] if len(plans) > 1 else args.run_id
        execute(item, rid, args.gpu, args.confirm_train)


if __name__ == "__main__":
    main()
