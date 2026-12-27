"""CLI for full-plan generation, explicit one-fold/queue execution and verify."""
from __future__ import annotations

import argparse
import json
import os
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
    plan.add_argument("--queue-out", help="write all canonical run IDs to a new queue file")
    plan.add_argument("--summary", action="store_true")

    run = sub.add_parser("run", help="execute an explicitly selected task or queue")
    run.add_argument("--plan", required=True)
    selection = run.add_mutually_exclusive_group(required=True)
    selection.add_argument("--run-id")
    selection.add_argument("--queue")
    selection.add_argument(
        "--all",
        dest="all_entries",
        action="store_true",
        help="select every entry in the plan as one explicit queue",
    )
    run.add_argument("--confirm-train", action="store_true", required=True)
    run.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    run.add_argument("--gpu", type=int)
    run.add_argument("--resume", action="store_true",
                     help="skip only existing runs that verify as succeeded")
    run.add_argument("--attempt-suffix",
                     help="new independent run-ID prefix for retry attempts")

    verify = sub.add_parser("verify", help="verify a plan and optionally completed runs")
    verify.add_argument("--plan", required=True)
    selection = verify.add_mutually_exclusive_group()
    selection.add_argument("--run-id")
    selection.add_argument("--queue")
    verify.add_argument("--attempt-suffix",
                        help="verify a prefixed retry attempt namespace")
    verify.add_argument("--require-complete", "--all-runs", dest="require_complete", action="store_true")
    verify.add_argument("--queue-out", help="write missing/invalid canonical IDs to a new retry queue")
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


def _exclusive_outputs(items):
    """Create all requested external files with x-mode; never clobber outputs."""
    normalized = [(require_external_output(path), content) for path, content in items]
    destinations = [path for path, _ in normalized]
    require(len(destinations) == len(set(destinations)), "output and queue paths must differ")
    opened = []
    try:
        for destination, content in normalized:
            destination.parent.mkdir(parents=True, exist_ok=True)
            handle = destination.open("x", encoding="utf-8", newline="")
            stat = os.fstat(handle.fileno())
            opened.append((destination, handle, (stat.st_dev, stat.st_ino)))
        for (_, content), (_, handle, _) in zip(normalized, opened):
            handle.write(content)
            handle.flush()
        for _, handle, _ in opened:
            handle.close()
    except BaseException:
        for _, handle, _ in opened:
            if not handle.closed:
                handle.close()
        for destination, _, identity in opened:
            try:
                stat = destination.stat()
                if (stat.st_dev, stat.st_ino) == identity:
                    destination.unlink()
            except FileNotFoundError:
                pass
        raise
    return [str(path) for path, _ in normalized]


def _queue_content(run_ids):
    if not run_ids:
        return "# No missing or invalid runs; queue intentionally empty.\n"
    require(len(run_ids) == len(set(run_ids)), "queue output contains duplicate run IDs")
    return "".join(run_id + "\n" for run_id in run_ids)


def _write_plan_outputs(value, output, queue_out):
    items = []
    if output:
        items.append((output, json.dumps(value, ensure_ascii=False, indent=2,
                                         sort_keys=True, allow_nan=False) + "\n"))
    if queue_out:
        items.append((queue_out, _queue_content([entry["run_id"] for entry in value["entries"]])))
    if not items:
        _write_or_print(value, None)
        return
    written = _exclusive_outputs(items)
    print(json.dumps({"written": written, "plan_sha256": value["plan_sha256"]},
                     ensure_ascii=False, sort_keys=True))


def _selected_ids(args, *, required, plan=None):
    ids = []
    if getattr(args, "run_id", None):
        ids = [args.run_id]
    elif getattr(args, "queue", None):
        ids = _queue(args.queue)
    elif getattr(args, "all_entries", False):
        require(plan is not None, "--all requires a verified plan")
        ids = [entry["run_id"] for entry in plan["entries"]]
    elif required:
        raise ValueError("select exactly one --run-id, --queue or --all")
    return ids


def _verify_runs(entries):
    from .runner import verify_entry

    verified, missing = [], []
    for entry in entries:
        try:
            verified.append(verify_entry(entry))
        except Exception as error:
            missing.append({
                "run_id": entry["run_id"],
                "error": f"{type(error).__name__}: {error}",
            })
    return verified, missing


def main(argv=None):
    args = _parser().parse_args(argv)
    if args.command == "plan":
        value = build_plan(args.suite)
        if args.summary:
            result = _plan_summary(value)
            if args.output or args.queue_out:
                raise ValueError("--summary cannot be combined with --output or --queue-out")
            _write_or_print(result, None)
        else:
            _write_plan_outputs(value, args.output, args.queue_out)
        return 0

    if args.command == "run":
        plan = _read_plan(args.plan)
        ids = _selected_ids(args, required=True, plan=plan)
        entries = _entry_index(plan)
        absent = [run_id for run_id in ids if run_id not in entries]
        require(not absent, "run selection is absent from plan: " + ", ".join(absent))
        selected = [entries[run_id] for run_id in ids]
        from .runner import QueuePreflightError, prepare_run_batch, run_entry

        try:
            prepared = prepare_run_batch(
                selected,
                confirm=args.confirm_train,
                device_kind=args.device,
                requested_gpu=args.gpu,
                resume=args.resume,
                attempt_suffix=args.attempt_suffix,
            )
        except QueuePreflightError as error:
            _write_or_print(error.summary, None)
            return 2

        skipped = prepared["skipped_verified"]
        runnable = prepared["entries"]
        completed = []
        for index, entry in enumerate(runnable):
            try:
                run_entry(
                    entry,
                    confirm=args.confirm_train,
                    device_kind=args.device,
                    requested_gpu=args.gpu,
                    packages=prepared["packages"],
                )
                completed.append(entry["run_id"])
            except KeyboardInterrupt:
                summary = {
                    "status": "interrupted",
                    "selected_run_count": len(selected),
                    "completed_run_ids": completed,
                    "skipped_verified": skipped,
                    "interrupted_run_id": entry["run_id"],
                    "not_started_run_ids": [
                        item["run_id"] for item in runnable[index + 1:]
                    ],
                    "attempt_suffix": args.attempt_suffix,
                    "hint": "Use --resume for verified successes; retry failed IDs with a new --attempt-suffix.",
                }
                print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True),
                      file=sys.stderr)
                return 130
            except Exception as error:
                summary = {
                    "status": "stopped",
                    "selected_run_count": len(selected),
                    "completed_run_ids": completed,
                    "skipped_verified": skipped,
                    "failed": {
                        "run_id": entry["run_id"],
                        "type": type(error).__name__,
                        "error": str(error),
                    },
                    "not_started_run_ids": [
                        item["run_id"] for item in runnable[index + 1:]
                    ],
                    "attempt_suffix": args.attempt_suffix,
                    "hint": "Use --resume for verified successes; retry failed IDs with a new --attempt-suffix.",
                }
                print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True),
                      file=sys.stderr)
                return 2
        _write_or_print(
            {
                "status": "complete",
                "selected_run_count": len(selected),
                "started_run_count": len(completed),
                "skipped_verified": skipped,
                "completed_run_ids": completed,
                "attempt_suffix": args.attempt_suffix,
            },
            None,
        )
        return 0

    plan = _read_plan(args.plan)
    ids = _selected_ids(args, required=False, plan=plan)
    if (args.require_complete or args.queue_out) and not ids:
        ids = [entry["run_id"] for entry in plan["entries"]]
    entries = _entry_index(plan)
    absent = [run_id for run_id in ids if run_id not in entries]
    require(not absent, "verification selection is absent from plan: " + ", ".join(absent))
    selected = [entries[run_id] for run_id in ids]
    from .plan import validate_entry_recipe

    for entry in selected:
        validate_entry_recipe(entry, plan["suite_id"])
    canonical_by_effective = {entry["run_id"]: entry["run_id"] for entry in selected}
    if args.attempt_suffix:
        from .runner import _effective_entry

        effective = [_effective_entry(entry, args.attempt_suffix) for entry in selected]
        canonical_by_effective = {
            effective_entry["run_id"]: canonical_entry["run_id"]
            for canonical_entry, effective_entry in zip(selected, effective)
        }
        selected = effective
    if selected:
        verified, missing = _verify_runs(selected)
    else:
        verified, missing = [], []
    retry_queue_ids = [canonical_by_effective[item["run_id"]] for item in missing]
    result = {
        "status": (
            "PLAN_VALID" if not selected else ("INCOMPLETE" if missing else "COMPLETE")
        ),
        "plan": _plan_summary(plan),
        "selected_run_count": len(ids),
        "verified_run_count": len(verified),
        "missing_or_invalid_run_count": len(missing),
        "verified": verified,
        "missing_or_invalid": missing,
        "attempt_suffix": args.attempt_suffix,
        "retry_queue_ids": retry_queue_ids,
    }
    if args.queue_out:
        _exclusive_outputs([(args.queue_out, _queue_content(retry_queue_ids))])
    _write_or_print(result, None)
    if args.require_complete and missing:
        raise SystemExit(2)
    return 0
