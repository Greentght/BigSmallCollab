"""Unified, explicit plan/run/verify entry point for the within-subject paper suite."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

from .registry import FINAL, Registry, digest, require

ROOT = Path(__file__).resolve().parents[1]
PAPER_FINAL = ROOT / "configs/paper_20261225/final"
PAPER_RECIPE = "paper-ordered-20261225-v1"
PLAN_SCHEMA = "bsc.paper-plan.v1"
PLAN_SUITE = "within-paper-ordered-20261225"
DATASETS = ("BNCI2014001", "BNCI2014001-4", "BNCI2014004", "BNCI2015001")
TEACHERS = ("mirepnet", "cbramod", "neurogpt")
STUDENTS = ("ifnet", "eegnet", "adfcnn")
SEEDS = (666, 667, 668)
KD_LABELS = {
    "Vanilla KD": "vanilla_kd",
    "Logit-std": "logit_std",
    "FitNets": "fitnets",
    "DLink": "dlink",
}
ABLATION_LABELS = ("B", "C", "S", "R", "P-Shuffle")
EXPECTED_KEY_COUNT = 11622
EXPECTED_KEY_SHA256 = "c11813306b4b3c4402fb9ef9986fd562bca2d11bb599cef8ad0f19353c1efec0"


def _key_row(entry):
    values = (
        entry["method"],
        entry["dataset"],
        str(entry["subject"]),
        "" if entry.get("seed") is None else str(entry["seed"]),
        entry.get("teacher", ""),
        entry.get("student", ""),
    )
    return ",".join(values)


def key_manifest_sha256(entries):
    rows = sorted(_key_row(entry) for entry in entries)
    payload = ("\n".join(rows) + ("\n" if rows else "")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _run_id(method, dataset, subject, seed, teacher, student):
    slug = re.sub(r"[^a-z0-9]+", "-", method.lower()).strip("-")
    return "paper25_{}_{}_s{:02d}_z{}_{}_{}".format(
        slug,
        dataset.lower(),
        int(subject),
        "na" if seed is None else int(seed),
        teacher or "none",
        student or "none",
    )


@lru_cache(maxsize=None)
def _registry(method, dataset, key):
    return Registry(
        directory=PAPER_FINAL,
        selection=(method, dataset, key),
        paper_scope=True,
    )


def resolve_registry_plan(method, dataset, key, subject, seed):
    """Return a raw resolved plan from the versioned within-paper Registry."""
    return _registry(method, dataset, key).plan(
        method, dataset, key, int(subject), int(seed)
    )


def _csp_plan(dataset, subject):
    resolved = {
        "method": "csp_lda",
        "dataset": dataset,
        "key": "csp_lda",
        "subject": int(subject),
        "seed": None,
        "protocol": {
            "split": "ordered_per_class_subject_30_70",
            "calibration_fraction": 0.3,
            "test_fraction": 0.7,
            "metric": "accuracy",
            "outer_test": "remaining ordered trials per class",
        },
        "recipe": {
            "filter": {"type": "butter_bandpass", "order": 4, "hz": [8.0, 32.0], "zero_phase": True},
            "csp": {"implementation": "mne.decoding.CSP", "n_components": "min(10, channels, rank)"},
            "classifier": {"implementation": "sklearn.discriminant_analysis.LinearDiscriminantAnalysis"},
            "fit_scope": "calibration trials only",
        },
        "source": "paper_compass_csp_lda_ordered_v1",
    }
    resolved["config_sha256"] = digest(resolved)
    return resolved


def resolve_plan(method, dataset, subject, seed, teacher="", student=""):
    """Resolve one canonical paper row to its native, reproducible runner plan."""
    require(dataset in DATASETS, f"unsupported within-subject dataset: {dataset}")
    require(1 <= int(subject) <= 12, "subject is 1-based")
    if method == "CSP+LDA":
        require(seed is None and not teacher and not student, "invalid CSP+LDA key")
        plan = _csp_plan(dataset, subject)
    elif method == "Student Only":
        require(student in STUDENTS and not teacher, "invalid Student Only key")
        plan = _registry("student_ce", dataset, student).plan(
            "student_ce", dataset, student, int(subject), int(seed)
        )
    elif method == "Teacher":
        require(teacher in TEACHERS and not student, "invalid Teacher key")
        plan = _registry("teacher_ce_100", dataset, teacher).plan(
            "teacher_ce_100", dataset, teacher, int(subject), int(seed)
        )
    elif method == "Temporal-CE":
        require(student in STUDENTS and not teacher, "invalid Temporal-CE key")
        key = "mirepnet_" + student
        plan = _registry("cg_tkd", dataset, key).plan(
            "cg_tkd", dataset, key, int(subject), int(seed)
        )
    elif method == "CG-TKD" or method in ABLATION_LABELS:
        require(teacher in TEACHERS and student in STUDENTS, f"invalid {method} key")
        key = teacher + "_" + student
        plan = _registry("cg_tkd", dataset, key).plan(
            "cg_tkd", dataset, key, int(subject), int(seed)
        )
    elif method in KD_LABELS:
        require(teacher in TEACHERS and student in STUDENTS, f"invalid {method} key")
        from .kd4_ordered import plan as kd_plan

        plan = kd_plan(
            KD_LABELS[method],
            dataset,
            teacher + "_" + student,
            int(subject),
            int(seed),
            directory=PAPER_FINAL,
            paper_scope=True,
        )
    else:
        raise ValueError(f"unknown paper method: {method}")
    return dict(plan, paper_recipe=PAPER_RECIPE, paper_method=method)


def _iter_keys(datasets=DATASETS):
    for dataset in datasets:
        n_subjects = _registry("student_ce", dataset, "ifnet").protocols[dataset]["num_subjects"]
        for subject in range(1, n_subjects + 1):
            for seed in SEEDS:
                for student in STUDENTS:
                    yield dict(method="Student Only", dataset=dataset, subject=subject, seed=seed,
                               teacher="", student=student)
                    yield dict(method="Temporal-CE", dataset=dataset, subject=subject, seed=seed,
                               teacher="", student=student)
                for teacher in TEACHERS:
                    yield dict(method="Teacher", dataset=dataset, subject=subject, seed=seed,
                               teacher=teacher, student="")
                for teacher in TEACHERS:
                    for student in STUDENTS:
                        yield dict(method="CG-TKD", dataset=dataset, subject=subject, seed=seed,
                                   teacher=teacher, student=student)
                        for label in KD_LABELS:
                            yield dict(method=label, dataset=dataset, subject=subject, seed=seed,
                                       teacher=teacher, student=student)
                        for label in ABLATION_LABELS:
                            yield dict(method=label, dataset=dataset, subject=subject, seed=seed,
                                       teacher=teacher, student=student)
            yield dict(method="CSP+LDA", dataset=dataset, subject=subject, seed=None,
                       teacher="", student="")


def validate_resolved_plan(plan):
    label = plan.get("paper_method")
    key = plan.get("key", "")
    teacher = ""
    student = ""
    if label == "Student Only":
        student = key
    elif label == "Teacher":
        teacher = key
    elif label == "Temporal-CE":
        student = key.removeprefix("mirepnet_")
    elif label == "CSP+LDA":
        pass
    elif label == "CG-TKD" or label in ABLATION_LABELS or label in KD_LABELS:
        parts = key.split("_")
        require(len(parts) == 2, "invalid paper pair plan key")
        teacher, student = parts
    else:
        raise ValueError(f"unknown paper method in resolved plan: {label}")
    expected = resolve_plan(
        label, plan["dataset"], plan["subject"], plan.get("seed"), teacher, student
    )
    require(digest(expected) == digest(plan), "paper resolved plan changed")
    return expected


def _entry(key):
    resolved = resolve_plan(
        key["method"], key["dataset"], key["subject"], key.get("seed"),
        key.get("teacher", ""), key.get("student", ""),
    )
    entry = dict(key, run_id=_run_id(
        key["method"], key["dataset"], key["subject"], key.get("seed"),
        key.get("teacher", ""), key.get("student", ""),
    ), resolved_plan=resolved)
    entry["entry_sha256"] = digest(entry)
    return entry


def code_identity():
    from .records import identity

    current = identity()
    return {
        "git_head": current.get("git_head"),
        "source_sha256": current["source_sha256"],
        "archive_sha256": current["archive_sha256"],
    }


def build_plan(dataset=None):
    datasets = DATASETS if dataset is None else (dataset,)
    require(all(item in DATASETS for item in datasets), "unknown dataset filter")
    entries = [_entry(key) for key in _iter_keys(datasets)]
    entries.sort(key=lambda item: _key_row(item).encode("utf-8"))
    manifest = key_manifest_sha256(entries)
    if dataset is None:
        require(len(entries) == EXPECTED_KEY_COUNT, "paper key count changed")
        require(manifest == EXPECTED_KEY_SHA256, "paper key fingerprint changed")
    envelope = {
        "schema_version": PLAN_SCHEMA,
        "protocol": "within",
        "suite_id": PLAN_SUITE,
        "recipe_version": PAPER_RECIPE,
        "code_identity": code_identity(),
        "key_count": len(entries),
        "key_manifest_sha256": manifest,
        "entries": entries,
    }
    if dataset is not None:
        envelope["filters"] = {"dataset": dataset}
    envelope["plan_sha256"] = digest(envelope)
    return envelope


def _without_plan_sha(plan):
    body = dict(plan)
    body.pop("plan_sha256", None)
    return body


def validate_plan(plan, *, verify_resolved=False):
    require(isinstance(plan, dict) and plan.get("schema_version") == PLAN_SCHEMA,
            "unsupported paper plan schema")
    require(plan.get("protocol") == "within" and plan.get("recipe_version") == PAPER_RECIPE,
            "plan protocol or recipe version mismatch")
    require(plan.get("plan_sha256") == digest(_without_plan_sha(plan)), "paper plan checksum mismatch")
    entries = plan.get("entries")
    require(isinstance(entries, list), "paper plan entries must be a list")
    require(plan.get("key_count") == len(entries), "paper plan key count mismatch")
    require(plan.get("key_manifest_sha256") == key_manifest_sha256(entries),
            "paper plan key fingerprint mismatch")
    run_ids = set()
    for entry in entries:
        body = dict(entry)
        entry_sha = body.pop("entry_sha256", None)
        require(entry_sha == digest(body), f"entry checksum mismatch: {entry.get('run_id')}")
        rid = entry.get("run_id")
        require(isinstance(rid, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}", rid),
                "invalid planned run id")
        require(rid not in run_ids, f"duplicate run id: {rid}")
        run_ids.add(rid)
        if verify_resolved:
            expected = validate_resolved_plan(entry["resolved_plan"])
            require(digest(expected) == digest(entry["resolved_plan"]),
                    f"resolved plan changed: {rid}")
    require(plan.get("code_identity") == code_identity(), "paper plan code identity differs from checkout")
    return plan


def _load_plan(path, *, verify_resolved=False):
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    return validate_plan(plan, verify_resolved=verify_resolved)


def _write_plan(plan, output):
    data = json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if output == "-":
        print(data, end="")
        return
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(data)


def _write_queue(plan, output):
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for entry in plan["entries"]:
            stream.write(entry["run_id"] + "\n")


def _read_queue(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    require(lines and all(line.strip() for line in lines), "queue must contain nonempty run IDs")
    run_ids = [line.strip() for line in lines]
    require(len(run_ids) == len(set(run_ids)), "queue contains duplicate run IDs")
    return run_ids


def _selected_entries(plan, run_id=None, queue=None):
    by_id = {entry["run_id"]: entry for entry in plan["entries"]}
    if run_id is not None:
        ids = [run_id]
    elif queue is not None:
        ids = _read_queue(queue)
    else:
        ids = []
    if not ids:
        raise ValueError("select a planned --run-id or nonempty --queue")
    missing = [rid for rid in ids if rid not in by_id]
    require(not missing, f"run IDs are not in this plan: {missing[:5]}")
    return [by_id[rid] for rid in ids]


def dispatch_entry(entry, gpu=None):
    """Dispatch one explicitly selected entry; training starts only here."""
    plan = entry["resolved_plan"]
    label = entry["method"]
    if label == "CSP+LDA":
        from .paper_csp import run

        return run(plan, entry["run_id"])
    from . import runtime

    old_method, old_reserve = runtime.run_method, runtime.reserve
    arm_map = {
        "Temporal-CE": "Temporal-CE",
        "CG-TKD": "P",
        "B": "B",
        "C": "C",
        "S": "S",
        "R": "R",
        "P-Shuffle": "P-Shuffle",
    }
    try:
        if label in arm_map:
            from . import wcc_paper_ordered as wcc

            runtime.reserve = wcc.reserve(entry.get("teacher") or "mirepnet")
            arm = arm_map[label]
            runtime.run_method = lambda task: wcc.method(task, arm)
        return runtime.execute(plan, entry["run_id"], gpu, True)
    finally:
        runtime.run_method, runtime.reserve = old_method, old_reserve


def _attempt_entry(entry, suffix):
    if suffix is None:
        return entry
    require(
        isinstance(suffix, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,19}", suffix),
        "attempt suffix must be a short alphanumeric run tag",
    )
    run_id = f"{entry['run_id']}-attempt-{suffix}"
    require(len(run_id) <= 100, "retry run ID exceeds 100 characters")
    return dict(entry, run_id=run_id)


def _attempt_entries(entries, suffix):
    selected = [_attempt_entry(entry, suffix) for entry in entries]
    run_ids = [entry["run_id"] for entry in selected]
    require(len(run_ids) == len(set(run_ids)), "attempt run IDs are not unique")
    return selected


def _preflight_run_entries(entries, *, resume=False):
    """Validate every selected plan and existing artifact before any dispatch."""
    from .records import ARTIFACTS, REPORTS

    pending, completed = [], []
    for entry in entries:
        expected = validate_resolved_plan(entry["resolved_plan"])
        require(digest(expected) == digest(entry["resolved_plan"]),
                f"resolved plan changed: {entry['run_id']}")
        folder = ARTIFACTS / "runs" / entry["run_id"]
        report_path = REPORTS / "runs" / (entry["run_id"] + ".json")
        if folder.exists() or report_path.exists():
            state = _verify_one(entry)
            require(
                state["state"] == "completed",
                f"existing run cannot be resumed or overwritten: {entry['run_id']} ({state['state']})",
            )
            require(
                resume,
                f"verified run already exists: {entry['run_id']}; pass --resume to skip it",
            )
            completed.append(entry["run_id"])
        else:
            pending.append(entry)
    return pending, completed


def run_plan(path, run_id=None, queue=None, gpu=None, attempt_suffix=None, resume=False):
    plan = _load_plan(path, verify_resolved=False)
    selected = _attempt_entries(_selected_entries(plan, run_id, queue), attempt_suffix)
    pending, completed = _preflight_run_entries(selected, resume=resume)
    results = [dispatch_entry(entry, gpu) for entry in pending]
    return {
        "selected": len(selected),
        "attempt_suffix": attempt_suffix,
        "resume": resume,
        "skipped_completed": completed,
        "results": results,
    }


def _verify_one(entry):
    from . import records
    from .records import ARTIFACTS, REPORTS

    rid = entry["run_id"]
    folder = ARTIFACTS / "runs" / rid
    report_path = REPORTS / "runs" / (rid + ".json")
    if not folder.exists():
        if report_path.exists():
            return {"run_id": rid, "state": "invalid", "reason": "report exists without run folder"}
        return {"run_id": rid, "state": "missing"}
    try:
        record = records.read_run_record(folder)
        state = record.get("status", "unknown")
        if state != "succeeded":
            return {"run_id": rid, "state": state}
        completed = json.loads((folder / "completed.json").read_text(encoding="utf-8"))
        resolved = record.get("configuration", {}).get("resolved_plan")
        if resolved is None:
            resolved = record.get("configuration")
        require(digest(resolved) == digest(entry["resolved_plan"]),
                "run_record resolved plan differs from paper plan")
        require(completed.get("config_sha256") == entry["resolved_plan"]["config_sha256"],
                "completed config digest differs")
        require(report_path.is_file(), "external report is missing")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        require(report == completed, "external report differs from completed result")
        return {"run_id": rid, "state": "completed", "record_sha256": records.file_sha(folder / "run_record.json")}
    except Exception as exc:
        return {"run_id": rid, "state": "invalid", "reason": f"{type(exc).__name__}: {exc}"}


def verify_plan(path, run_id=None, queue=None, all_runs=False, attempt_suffix=None):
    plan = _load_plan(path, verify_resolved=True)
    selected = []
    if run_id is not None or queue is not None:
        selected = _selected_entries(plan, run_id, queue)
    elif all_runs:
        selected = plan["entries"]
    selected = _attempt_entries(selected, attempt_suffix)
    run_states = [_verify_one(entry) for entry in selected]
    summary = {}
    for item in run_states:
        summary[item["state"]] = summary.get(item["state"], 0) + 1
    all_complete = bool(run_states) and all(item["state"] == "completed" for item in run_states)
    return {
        "status": "PLAN_VALID" if not run_states else ("PASS" if all_complete else "FAIL"),
        "verification_scope": "plan" if not run_states else "runs",
        "attempt_suffix": attempt_suffix,
        "protocol": plan["protocol"],
        "suite_id": plan["suite_id"],
        "plan_sha256": plan["plan_sha256"],
        "key_count": plan["key_count"],
        "key_manifest_sha256": plan["key_manifest_sha256"],
        "run_count_checked": len(run_states),
        "run_states": summary,
        "runs": run_states,
    }


def probe_split(dataset, subject):
    """Read-only source/split fingerprint for cross-machine environment checks."""
    require(dataset in DATASETS, "unsupported within-subject dataset")
    require(1 <= int(subject) <= 12, "subject is 1-based")
    import numpy as np

    from data.mi_source import load_dataset_subjects
    from data.split import split_indices_by_label_ordered

    source = load_dataset_subjects(dataset, [int(subject) - 1])
    subject_rows = np.flatnonzero(np.asarray(source.subjects) == int(subject) - 1)
    calibration, test = split_indices_by_label_ordered(
        subject_rows,
        np.asarray(source.y)[subject_rows],
        0.3,
    )
    calibration = np.asarray(calibration, dtype=np.int64)
    test = np.asarray(test, dtype=np.int64)
    x = np.asarray(source.x)
    uids = np.asarray(source.trial_uid).astype(str)
    def array_sha(value):
        array = np.asarray(value)
        return hashlib.sha256(
            str(array.dtype).encode("utf-8")
            + str(array.shape).encode("utf-8")
            + np.ascontiguousarray(array).tobytes()
        ).hexdigest()
    def uid_sha(values, *, sort=False, compact=True):
        items = sorted(values) if sort else list(values)
        kwargs = {"ensure_ascii": False}
        if compact:
            kwargs["separators"] = (",", ":")
        payload = json.dumps(items, **kwargs).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()
    cal_uids = uids[calibration].tolist()
    test_uids = uids[test].tolist()
    return {
        "dataset": dataset,
        "subject": int(subject),
        "split": "ordered_per_class_subject_30_70",
        "source_x_shape": list(x.shape),
        "source_x_dtype": str(x.dtype),
        "source_x_sha256": array_sha(x),
        "calibration_n": int(len(calibration)),
        "test_n": int(len(test)),
        "calibration_x_sha256": array_sha(x[calibration]),
        "test_x_sha256": array_sha(x[test]),
        "calibration_trial_uids": cal_uids,
        "test_trial_uids": test_uids,
        "calibration_uid_sha256_ordered": uid_sha(cal_uids),
        "test_uid_sha256_ordered": uid_sha(test_uids),
        "calibration_uid_sha256_sorted": uid_sha(cal_uids, sort=True),
        "test_uid_sha256_sorted": uid_sha(test_uids, sort=True),
        "calibration_uid_sha256_ordered_json_default": uid_sha(cal_uids, compact=False),
        "test_uid_sha256_ordered_json_default": uid_sha(test_uids, compact=False),
        "calibration_uid_sha256_sorted_json_default": uid_sha(cal_uids, sort=True, compact=False),
        "test_uid_sha256_sorted_json_default": uid_sha(test_uids, sort=True, compact=False),
    }


def make_parser():
    parser = argparse.ArgumentParser(
        prog="python -m experiments.paper",
        allow_abbrev=False,
        description="Unified paper plans, explicit runs and read-only verification.",
        epilog="Use --protocol within for the within-subject matrix, --protocol loso for the independent LOSO suite, or the tune command for calibration-only selection.",
    )
    sub = parser.add_subparsers(dest="action", required=True)
    plan = sub.add_parser("plan", allow_abbrev=False)
    plan.add_argument("--protocol", choices=("within", "loso"), required=True)
    plan.add_argument("--dataset", choices=DATASETS)
    plan.add_argument("--output", default="-", help="plan JSON path; use - for stdout")
    plan.add_argument("--queue-out", help="write every planned run ID, one per line, without overwriting")
    run = sub.add_parser("run", allow_abbrev=False)
    run.add_argument("--protocol", choices=("within", "loso"), required=True)
    run.add_argument("--plan", required=True)
    selection = run.add_mutually_exclusive_group(required=True)
    selection.add_argument("--run-id")
    selection.add_argument("--queue")
    run.add_argument("--confirm-train", action="store_true", required=True)
    run.add_argument("--attempt-suffix", help="run selected failures under new IDs, preserving old records")
    run.add_argument("--resume", action="store_true", help="skip only fully verified completed runs in this namespace")
    run.add_argument("--gpu", type=int)
    verify = sub.add_parser("verify", allow_abbrev=False)
    verify.add_argument("--protocol", choices=("within", "loso"), required=True)
    verify.add_argument("--plan", required=True)
    selection = verify.add_mutually_exclusive_group(required=False)
    selection.add_argument("--run-id")
    selection.add_argument("--queue")
    selection.add_argument("--all-runs", action="store_true")
    verify.add_argument("--attempt-suffix", help="verify only the explicitly selected retry IDs")
    probe = sub.add_parser("probe-split", allow_abbrev=False)
    probe.add_argument("--protocol", choices=("within",), default="within")
    probe.add_argument("--dataset", choices=DATASETS, required=True)
    probe.add_argument("--subject", type=int, required=True)
    return parser


def _loso_route(argv):
    if not argv or argv[0] not in ("plan", "run", "verify"):
        return None
    for index, value in enumerate(argv):
        if value == "--protocol" and index + 1 < len(argv) and argv[index + 1] == "loso":
            return argv[:index] + argv[index + 2:]
        if value == "--protocol=loso":
            return argv[:index] + argv[index + 1:]
    return None


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "tune":
        from .paper_tune import main as tune_main
        return tune_main(argv[1:])
    loso = _loso_route(argv)
    if loso is not None:
        from .loso import main as loso_main

        return loso_main(loso)
    args = make_parser().parse_args(argv)
    if args.action == "plan":
        plan = build_plan(args.dataset)
        if args.queue_out is not None:
            require(args.output != "-", "--queue-out requires a plan --output path")
            require(Path(args.output).resolve() != Path(args.queue_out).resolve(),
                    "plan and queue outputs must use different paths")
            for output_path in (Path(args.output), Path(args.queue_out)):
                output_path.parent.mkdir(parents=True, exist_ok=True)
                require(not output_path.exists(), f"output already exists: {output_path}")
            _write_plan(plan, args.output)
            _write_queue(plan, args.queue_out)
            return {
                "key_count": plan["key_count"],
                "key_manifest_sha256": plan["key_manifest_sha256"],
                "plan_output": args.output,
                "queue_output": args.queue_out,
            }
        _write_plan(plan, args.output)
        return None
    if args.action == "run":
        return run_plan(args.plan, args.run_id, args.queue, args.gpu, args.attempt_suffix, args.resume)
    if args.action == "verify":
        return verify_plan(args.plan, args.run_id, args.queue, args.all_runs, args.attempt_suffix)
    if args.action == "probe-split":
        return probe_split(args.dataset, args.subject)
    raise ValueError(f"unsupported action: {args.action}")


def entrypoint():
    try:
        result = main()
        if isinstance(result, int):
            raise SystemExit(result)
        if result is not None:
            print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
            if isinstance(result, dict) and result.get("status") == "FAIL":
                raise SystemExit(2)
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    entrypoint()
