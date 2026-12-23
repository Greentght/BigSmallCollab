"""Synthetic, data-free tests for provenance records and run lifecycle."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from experiments import records, runtime

ROOT = Path(__file__).resolve().parents[1]


def _plan():
    return {
        "method": "student_ce",
        "dataset": "BNCI2014001",
        "key": "ifnet",
        "subject": 1,
        "seed": 666,
        "params": {},
        "config_sha256": "c" * 64,
        "protocol": {
            "split": "stratified_random_subject_30_70",
            "calibration_fraction": 0.3,
            "test_fraction": 0.7,
            "num_subjects": 9,
            "seeds": [666, 667, 668],
            "metric": "accuracy",
            "cudnn_deterministic": True,
            "cudnn_benchmark": False,
            "numerics": {"cudnn_allow_tf32": True, "matmul_allow_tf32": False},
        },
        "fusion": {},
    }


def _task(plan):
    return SimpleNamespace(
        d=plan["dataset"],
        p={},
        classes=2,
        protocol=plan["protocol"],
        split={"y_test": np.asarray([0, 1, 0, 1], dtype=np.int64)},
        trace={
            "source": "d" * 64,
            "calibration_uids": ["cal-1", "cal-2", "cal-3"],
            "test_uids": ["test-1", "test-2", "test-3", "test-4"],
            "arrays": {
                "x_cal_raw": "1" * 64,
                "x_test_raw": "2" * 64,
                "y_cal": "3" * 64,
                "y_test": "4" * 64,
            },
            "models": {},
        },
    )


def _code_identity():
    rel = "experiments/records.py"
    files = {rel: records.file_sha(ROOT / rel)}
    return {
        "git_head": "a1a9f973f82fcf5741f048cdf6965e0026372c4a",
        "git": {
            "available": True,
            "state": "ok",
            "version": "git version 2.55.0",
            "commit": "a1a9f973f82fcf5741f048cdf6965e0026372c4a",
            "branch": "feature/reproducibility",
            "detached": False,
            "dirty": True,
            "staged_count": 0,
            "unstaged_count": 2,
            "untracked_count": 1,
            "status_sha256": "e" * 64,
        },
        "files": files,
        "source_sha256": records.digest(files),
        "archive_sha256": records.digest(files),
    }


class RunProvenanceTests(TestCase):
    def test_git_missing_and_detached_state_are_explicit(self):
        with patch.dict(os.environ, {}, clear=True), patch(
            "experiments.records.shutil.which", return_value=None
        ):
            missing = records.git_identity(ROOT)
        self.assertFalse(missing["available"])
        self.assertEqual(missing["state"], "missing")
        self.assertIsNone(missing["dirty"])
        self.assertIsNone(missing["commit"])
        self.assertIsNone(missing["branch"])

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            executable = root / "fake-git"
            script = f"""#!/usr/bin/env python3
import sys
args = sys.argv[1:]
if args == ['--version']:
    print('git version 2.55.0')
elif args == ['rev-parse', '--show-toplevel']:
    print({str(root)!r})
elif args == ['rev-parse', '--verify', 'HEAD']:
    print('a' * 40)
elif args == ['symbolic-ref', '--quiet', '--short', 'HEAD']:
    raise SystemExit(1)
elif args == ['status', '--porcelain=v1', '-z', '--untracked-files=all']:
    sys.stdout.buffer.write(b' M changed.py\\0A  staged.py\\0?? private_name.txt\\0')
else:
    raise SystemExit(2)
"""
            executable.write_text(script, encoding="utf-8")
            executable.chmod(0o755)
            with patch.dict(os.environ, {"BSC_GIT_EXECUTABLE": str(executable)}):
                state = records.git_identity(root)
        self.assertTrue(state["available"])
        self.assertEqual(state["state"], "ok")
        self.assertTrue(state["detached"])
        self.assertIsNone(state["branch"])
        self.assertEqual(state["commit"], "a" * 40)
        self.assertTrue(state["dirty"])
        self.assertEqual(state["staged_count"], 1)
        self.assertEqual(state["unstaged_count"], 1)
        self.assertEqual(state["untracked_count"], 1)
        self.assertNotIn("private_name.txt", json.dumps(state))

    def test_status_parser_counts_staged_unstaged_untracked_and_rename(self):
        status = (
            b"M  staged.py\0"
            b" M unstaged.py\0"
            b"?? new.py\0"
            b"R  renamed.py\0old.py\0"
        )
        self.assertEqual(
            records._status_counts(status),
            {"staged_count": 2, "unstaged_count": 1, "untracked_count": 1},
        )

    def test_source_snapshot_reuse_validates_member_hashes(self):
        code = _code_identity()
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(records, "ARTIFACTS", Path(directory)):
                first = records.archive_sources(code)
                second = records.archive_sources(code)
                self.assertEqual(first, second)
                path = Path(first["path"])
                replacement = path.with_suffix(".replacement.zip")
                with ZipFile(replacement, "w", ZIP_DEFLATED) as archive:
                    archive.writestr("experiments/records.py", b"tampered")
                replacement.replace(path)
                with self.assertRaisesRegex(ValueError, "source archive hash mismatch"):
                    records.archive_sources(code)

    def test_data_record_hashes_ordered_uids_and_marks_supported_scope(self):
        plan = _plan()
        trace = _task(plan).trace
        value = records.data_record(trace, plan)
        self.assertEqual(value["source"]["manifest_sha256"], "d" * 64)
        self.assertEqual(
            value["source"]["source_directory_config"],
            "BNCI2014001/wide_fre_band",
        )
        split = value["split"]
        self.assertEqual(split["scope"], "within_subject_calibration_test")
        self.assertFalse(split["few_shot"])
        self.assertFalse(split["loso"])
        self.assertEqual(split["calibration_trial_count"], 3)
        self.assertEqual(split["test_trial_count"], 4)
        self.assertEqual(
            split["calibration_trial_uid_sha256"],
            hashlib.sha256(json.dumps(trace["calibration_uids"], ensure_ascii=False).encode()).hexdigest(),
        )

    def _execute_synthetic(self, *, fail=False):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        artifacts = root / "artifacts"
        checkout = root / "checkout"
        (checkout / ".git").mkdir(parents=True)
        reports = checkout / "results"
        plan = _plan()
        task = _task(plan)
        code = _code_identity()
        env = {
            "python": "3.10 synthetic",
            "platform": "synthetic-test",
            "packages": {"torch": "2.synthetic", "numpy": "1.synthetic"},
            "cuda": None,
            "cudnn": None,
        }
        predictions = {
            "main": np.asarray(
                [[4.0, 0.0], [0.0, 4.0], [4.0, 0.0], [0.0, 4.0]], dtype=np.float32
            )
        }
        patches = ExitStack()
        patches.enter_context(patch.object(runtime, "ARTIFACTS", artifacts))
        patches.enter_context(patch.object(runtime, "REPORTS", reports))
        patches.enter_context(patch.object(records, "ARTIFACTS", artifacts))
        patches.enter_context(patch.object(records, "REPORTS", reports))
        patches.enter_context(patch.object(runtime, "require_external_output", side_effect=lambda p: Path(p)))
        patches.enter_context(patch.object(runtime, "require_report_output", side_effect=lambda p: Path(p)))
        patches.enter_context(patch.object(runtime, "checked_plan", side_effect=lambda p: p))
        patches.enter_context(patch.object(runtime, "identity", side_effect=[code, code, code]))
        patches.enter_context(patch.object(runtime, "environment", return_value=env))
        patches.enter_context(patch.object(runtime, "reserve", return_value=torch.device("cpu")))
        patches.enter_context(
            patch.object(
                runtime,
                "run_method",
                side_effect=RuntimeError("synthetic trainer failure") if fail else None,
                return_value=None if fail else predictions,
            )
        )
        patches.enter_context(
            patch("experiments.native_core.load_task", side_effect=lambda current, device: task)
        )
        patches.enter_context(patch("torch.cuda.get_device_name", return_value="synthetic-cpu"))
        patches.enter_context(
            patch.dict(os.environ, {"TMUX": "synthetic-session", "CUDA_VISIBLE_DEVICES": ""})
        )
        patches.__enter__()
        self.addCleanup(patches.close)
        if fail:
            with self.assertRaisesRegex(RuntimeError, "synthetic trainer failure"):
                runtime.execute(plan, "synthetic-failure", None, True)
            run_id = "synthetic-failure"
        else:
            result = runtime.execute(plan, "synthetic-success", None, True)
            self.assertEqual(result["config_sha256"], plan["config_sha256"])
            run_id = "synthetic-success"
        folder = artifacts / "runs" / run_id
        return artifacts, reports, folder, run_id

    def test_successful_synthetic_execute_records_and_verifies(self):
        artifacts, reports, folder, run_id = self._execute_synthetic()
        record = records.read_run_record(folder)
        self.assertEqual(record["status"], "succeeded")
        self.assertEqual(record["execution"]["student"], "ifnet")
        self.assertEqual(record["execution"]["seed"], 666)
        self.assertEqual(record["configuration"]["resolved_plan"]["config_sha256"], "c" * 64)
        self.assertEqual(record["runtime"]["dependencies"]["torch"], "2.synthetic")
        self.assertIsNotNone(record["data"]["source"]["manifest_sha256"])
        self.assertEqual(
            record["source"]["archive_relative_path"],
            f"source_snapshots/{record['source']['archive_manifest_sha256']}.zip",
        )
        self.assertIn("trace.json", record["artifacts"])
        self.assertTrue((folder / "run_record.json.sha256").is_file())
        source_report = reports / "runs" / f"{run_id}.json"
        self.assertTrue(source_report.is_file())
        self.assertTrue(records.verify(run_id, run_id)["matches"])

        relocated_checkout = reports.parent.parent / "relocated-checkout"
        (relocated_checkout / ".git").mkdir(parents=True)
        relocated_reports = relocated_checkout / "results"
        relocated_report = relocated_reports / "runs" / f"{run_id}.json"
        relocated_report.parent.mkdir(parents=True)
        source_report.replace(relocated_report)
        relocated_artifacts = artifacts.parent / "relocated-artifacts"
        artifacts.replace(relocated_artifacts)
        folder = relocated_artifacts / "runs" / run_id
        with patch.object(records, "ARTIFACTS", relocated_artifacts), patch.object(
            records, "REPORTS", relocated_reports
        ):
            self.assertTrue(records.verify(run_id, run_id)["matches"])
            invalid_location = json.loads(json.dumps(record))
            outside_report = folder.parent.parent / "outside" / f"{run_id}.json"
            invalid_location["output"]["report_path"] = str(outside_report)
            invalid_location["external_artifacts"]["report"]["path"] = str(outside_report)
            with self.assertRaisesRegex(ValueError, "outside checkout results/runs"):
                records.validate_run_record(folder, invalid_location)

            outside_checkout = reports.parent.parent / "outside-checkout"
            (outside_checkout / ".git").mkdir(parents=True)
            outside_report = outside_checkout / "results" / "runs" / f"{run_id}.json"
            outside_report.parent.mkdir(parents=True)
            outside_report.write_bytes(relocated_report.read_bytes())
            missing_current_checkout = reports.parent.parent / "empty-checkout"
            (missing_current_checkout / ".git").mkdir(parents=True)
            outside_record = json.loads(json.dumps(record))
            outside_record["output"]["report_path"] = str(outside_report)
            outside_record["external_artifacts"]["report"]["path"] = str(outside_report)
            with patch.object(records, "REPORTS", missing_current_checkout / "results"):
                with self.assertRaisesRegex(ValueError, "external report is missing"):
                    records.validate_run_record(folder, outside_record)

            trace_path = folder / "trace.json"
            trace_path.write_bytes(trace_path.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "run artifact hash mismatch: trace.json"):
                records.verify(run_id, run_id)

    def test_legacy_completed_runs_without_run_record_remain_verifiable(self):
        from experiments.mi import array_sha

        predictions = np.asarray([[2.0, 0.0], [0.0, 2.0]], dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            artifact_root = Path(directory)
            folder = artifact_root / "runs" / "legacy-run"
            folder.mkdir(parents=True)
            np.savez_compressed(folder / "predictions.npz", main=predictions)
            prediction_sha = records.digest({"main": array_sha(predictions)})
            completed = {
                "config_sha256": "c" * 64,
                "subject": 1,
                "seed": 666,
                "runtime_sha256": "r" * 64,
                "data_sha256": "d" * 64,
                "prediction_sha256": prediction_sha,
                "metrics": {"main": 100.0},
            }
            (folder / "completed.json").write_text(json.dumps(completed), encoding="utf-8")
            (folder / "trace.json").write_text("{}", encoding="utf-8")
            with patch.object(records, "ARTIFACTS", artifact_root):
                self.assertTrue(records.verify("legacy-run", "legacy-run")["matches"])
                self.assertFalse((folder / "run_record.json").exists())

    def test_failed_synthetic_execute_has_terminal_failure_record(self):
        artifacts, _, folder, _ = self._execute_synthetic(fail=True)
        record = records.read_run_record(folder)
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["failure"]["type"], "RuntimeError")
        self.assertIsNotNone(record["finished_at_utc"])
        self.assertGreaterEqual(record["duration_seconds"], 0)
        self.assertIn("failure.json", record["artifacts"])
        self.assertTrue(records.validate_run_record(folder))
