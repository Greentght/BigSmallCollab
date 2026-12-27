"""Plan, run, and verify isolated CG-TKD calibration tuning campaigns."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.registry import digest, require
from experiments.records import write

from .plan import (
    STAGES,
    build_campaign_plan,
    select_aux_lr_screen,
    select_inner_grid,
    summarize_aux_lr_review,
    validate_campaign_plan,
)
from .runner import campaign_dir, load_exact_results, run_campaign


def _read(path):
    path = Path(path).expanduser()
    require(path.is_file() and not path.is_symlink(), f"missing or linked JSON file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _write_same(path, value):
    path = Path(path)
    if path.exists():
        require(path.is_file() and not path.is_symlink(), f"unsafe existing output: {path}")
        existing = _read(path)
        require(digest(existing) == digest(value), f"refusing to overwrite different output: {path}")
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    write(path, value)
    return True


def _seal_selection(value):
    value.pop("selection_sha256", None)
    value["selection_sha256"] = digest(value)
    return value


def _seal_report(value):
    value.pop("report_sha256", None)
    value["report_sha256"] = digest(value)
    return value


def _parser():
    parser = argparse.ArgumentParser(prog="paper tune", description="CG-TKD calibration-only tuning")
    sub = parser.add_subparsers(dest="action", required=True)
    plan = sub.add_parser("plan", help="build a new, immutable campaign plan")
    plan.add_argument("--stage", choices=STAGES, required=True)
    plan.add_argument("--campaign-run-id", required=True)
    plan.add_argument("--selection", help="verified upstream selection JSON for a locked stage")
    run = sub.add_parser("run", help="execute or resume exact fit run-ids")
    run.add_argument("--plan", required=True)
    run.add_argument("--gpu", type=int, default=0)
    run.add_argument("--confirm-train", action="store_true", required=True)
    verify = sub.add_parser("verify", help="verify exact run records and create selection/report")
    verify.add_argument("--plan", required=True)
    verify.add_argument("--selection", help="screen selection JSON required for aux_lr_review")
    return parser


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.action == "plan":
            selection = _read(args.selection) if args.selection else None
            plan = build_campaign_plan(args.stage, args.campaign_run_id, selection)
            folder = campaign_dir(args.campaign_run_id)
            folder.mkdir(parents=True, exist_ok=False)
            out = folder / "campaign.json"
            write(out, plan)
            print(json.dumps({"campaign_run_id": args.campaign_run_id, "stage": args.stage,
                              "fit_count": plan["fit_count"], "plan_sha256": plan["plan_sha256"],
                              "plan": str(out)}, ensure_ascii=False))
            return 0
        plan = _read(args.plan)
        validate_campaign_plan(plan)
        if args.action == "run":
            result = run_campaign(plan, gpu=args.gpu, confirm=args.confirm_train)
            print(json.dumps(result, ensure_ascii=False))
            return 0
        metrics, audit = load_exact_results(plan)
        folder = campaign_dir(plan["campaign_run_id"])
        require(folder.is_dir(), f"campaign directory missing: {folder}")
        if plan["stage"] == "inner_grid":
            result = select_inner_grid(plan, metrics)
            result["fit_records"] = audit
            _seal_selection(result)
            out = folder / "selection.json"
        elif plan["stage"] == "aux_lr_screen":
            result = select_aux_lr_screen(plan, metrics)
            result["fit_records"] = audit
            _seal_selection(result)
            out = folder / "selection.json"
        elif plan["stage"] == "aux_lr_review":
            require(args.selection, "aux_lr_review verify requires --selection from a completed screen")
            selection = _read(args.selection)
            result = summarize_aux_lr_review(plan, metrics, selection)
            result["fit_records"] = audit
            _seal_report(result)
            out = folder / "review.json"
        else:
            per_pair = {}
            for job in plan["jobs"]:
                key = f"{job['dataset']}|{job['teacher']}|{job['student']}"
                per_pair.setdefault(key, []).append({"run_id": job["run_id"], "subject": job["subject"],
                                                     "seed": job["seed"], "metrics": metrics[job["run_id"]]})
            result = {"schema": "paper_cg_tkd_tune_outer_report_v1", "kind": "outer_locked",
                      "plan_sha256": plan["plan_sha256"], "selection_sha256": plan["selection_sha256"],
                      "outer_test_used_for_final_reporting": True, "outer_test_used_for_selection": False,
                      "pairs": per_pair, "fit_records": audit}
            _seal_report(result)
            out = folder / "outer_report.json"
        created = _write_same(out, result)
        print(json.dumps({"stage": plan["stage"], "output": str(out), "created": created,
                          "sha256": result.get("selection_sha256", result.get("report_sha256"))}, ensure_ascii=False))
        return 0
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f"paper tune: {exc}", file=__import__("sys").stderr)
        return 2
