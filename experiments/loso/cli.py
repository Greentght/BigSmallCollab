"""CLI for full-plan generation, explicit one-fold/queue execution and verify."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from experiments.records import write
from experiments.registry import require
from experiments.storage import require_external_output

from .plan import MAIN_SUITE, TKD_SUITE, build_plan, validate_envelope


def _parser():
    parser = argparse.ArgumentParser(prog="python -m experiments.loso")
    sub = parser.add_subparsers(dest="command", required=True)

    plan = sub.add_parser("plan", help="resolve every task without training")
    plan.add_argument("--suite", choices=(MAIN_SUITE, TKD_SUITE), default=MAIN_SUITE)
    plan.add_argument("--output", "--out", dest="output")
    plan.add_argument("--summary", action="store_true")

    run = sub.add_parser("run", help="execute an explicitly selected task or queue")
    run.add_argument("--plan", required=True)
    selection = run.add_mutually_exclusive_group(required=True)
    selection.add_argument("--run-id")
    selection.add_argument("--queue")
    run.add_argument("--confirm-train", action="store_true", required=True)
    run.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    run.add_argument("--gpu", type=int)

    verify = sub.add_parser("verify", help="verify a plan and optionally completed runs")
    verify.add_argument("--plan", required=True)
    selection = verify.add_mutually_exclusive_group()
    selection.add_argument("--run-id")
    selection.add_argument("--queue")
    verify.add_argument("--require-complete", action="store_true")
    return parser


def _read_plan(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    return validate_envelope(value, require_current_code=True)


def _entry_index(plan):
    result = {}
    for entry in plan["entries"]:
        require(entry["run_id"] not in result, "plan contains duplicate run IDs")
        result[entry["run_id"]] = entry
    return result


def _queue(path):
    lines = [
        line.strip()
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    require(lines, "queue selection is empty")
    require(len(lines) == len(set(lines)), "queue has duplicate run IDs")
    return lines


def _plan_summary(plan):
    return {
        "schema_version": plan["schema_version"],
        "protocol": plan["protocol"],
        "suite_id": plan["suite_id"],
        "plan_sha256": plan["plan_sha256"],
        "key_count": plan["key_count"],
        "unique_key_count": plan["key_count"],
        "key_manifest_sha256": plan["key_manifest_sha256"],
        "code_source_sha256": plan["code_identity"]["source_sha256"],
        "git_head": plan["code_identity"].get("git_head"),
    }


def _write_or_print(value, output):
    text = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
    if output:
        destination = require_external_output(output)
        write(destination, value)
        print(json.dumps({
            "written": str(destination),
            "sha256": __import__("hashlib").sha256(
                destination.read_bytes()
            ).hexdigest(),
        }, ensure_ascii=False, sort_keys=True))
    else:
        sys.stdout.write(text + "\n")


def _selected_ids(args, *, required):
    ids = []
    if getattr(args, "run_id", None):
        ids = [args.run_id]
    elif getattr(args, "queue", None):
        ids = _queue(args.queue)
    elif required:
        raise ValueError("select exactly one --run-id or nonempty --queue")
    return ids


def _verify_runs(plan, ids):
    entries = _entry_index(plan)
    from .runner import verify_entry

    verified, missing = [], []
    for run_id in ids:
        require(run_id in entries, f"run ID is absent from plan: {run_id}")
        try:
            verified.append(verify_entry(entries[run_id]))
        except FileNotFoundError:
            missing.append(run_id)
        except ValueError as error:
            missing.append({"run_id": run_id, "error": str(error)})
    return verified, missing


def main(argv=None):
    args = _parser().parse_args(argv)
    if args.command == "plan":
        value = build_plan(args.suite)
        if args.summary:
            result = _plan_summary(value)
            if args.output:
                raise ValueError("--summary cannot be combined with --output")
            _write_or_print(result, None)
        elif args.output:
            _write_or_print(value, args.output)
        else:
            _write_or_print(value, None)
        return 0

    if args.command == "run":
        plan = _read_plan(args.plan)
        ids = _selected_ids(args, required=True)
        entries = _entry_index(plan)
        absent = [run_id for run_id in ids if run_id not in entries]
        require(not absent, "run selection is absent from plan: " + ", ".join(absent))
        from .runner import run_entry

        results = []
        for run_id in ids:
            results.append(run_entry(
                entries[run_id],
                confirm=args.confirm_train,
                device_kind=args.device,
                requested_gpu=args.gpu,
            ))
        _write_or_print({"runs": results}, None)
        return 0

    plan = _read_plan(args.plan)
    ids = _selected_ids(args, required=False)
    if args.require_complete and not ids:
        ids = [entry["run_id"] for entry in plan["entries"]]
    if ids:
        verified, missing = _verify_runs(plan, ids)
    else:
        verified, missing = [], []
    result = {
        "plan": _plan_summary(plan),
        "selected_run_count": len(ids),
        "verified_run_count": len(verified),
        "missing_or_invalid_run_count": len(missing),
        "verified": verified,
        "missing_or_invalid": missing,
    }
    _write_or_print(result, None)
    if args.require_complete and missing:
        raise SystemExit(2)
    return 0
