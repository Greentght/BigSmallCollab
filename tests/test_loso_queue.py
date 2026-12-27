import json
from pathlib import Path

import pytest

from experiments.loso import cli, plan as loso_plan, runner
from experiments.registry import digest


def _entry(subject=1):
    row = {
        "dataset": "BNCI2014001",
        "held_out_subject": subject,
        "seed": None,
        "teacher": "",
        "student": "",
        "method": "CSP+LDA",
        "primary_output": "lda",
    }
    resolved = loso_plan._resolved_plan(row, loso_plan.MAIN_SUITE)
    return {
        "run_id": loso_plan._run_id(row),
        "resolved_plan": resolved,
        "entry_sha256": digest(resolved),
    }


def _prepare_context(monkeypatch, tmp_path):
    monkeypatch.setenv("TMUX", "paper-test")
    monkeypatch.setenv("BSC_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("BSC_ARTIFACT_ROOT", str(tmp_path / "artifacts"))
    monkeypatch.setenv("BSC_PRETRAINED_WEIGHTS", str(tmp_path / "weights"))
    monkeypatch.setattr(runner, "ARTIFACTS", tmp_path / "artifacts")
    monkeypatch.setattr(runner, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(runner, "require_external_output", lambda path: Path(path))
    monkeypatch.setattr(runner, "require_report_output", lambda path: Path(path))
    monkeypatch.setattr(runner, "_require_run_context", lambda run_id, confirm: None)
    monkeypatch.setattr(runner, "preflight_many", lambda plans, device_kind: {"numpy": "test"})


def test_preflight_many_probes_mirepnet_interpreter_once(monkeypatch):
    monkeypatch.setattr(runner.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(runner.importlib.metadata, "version", lambda name: "test")
    monkeypatch.setenv("MIREPNET_PYTHON", "mirepnet-test-python")
    calls = []
    helper_info = {
        "python": "mirepnet-test-python",
        "numpy": "1.24.4",
        "scipy": "1.11.4",
        "mne": "1.6.1",
    }

    def check_output(command, **kwargs):
        calls.append(command)
        return json.dumps(helper_info)

    monkeypatch.setattr(runner.subprocess, "check_output", check_output)
    plans = [
        {"native": {"mirepnet": {}}, "method": "vanilla_kd"},
        {"native": {"mirepnet": {}}, "method": "cg_tkd"},
        {"native": {}, "method": "student_ce"},
    ]
    versions = runner.preflight_many(plans, "cpu")

    assert len(calls) == 1
    assert versions["mirepnet_helper_mne"] == "1.6.1"


def test_choose_gpu_waits_for_eligible_card_and_can_be_interrupted(monkeypatch):
    waiting = {index: 1000 for index in range(7)}
    ready = dict(waiting, **{})
    ready[2] = runner.GPU_MIN_FREE_MIB
    snapshots = iter([waiting, ready])
    pauses = []
    monkeypatch.setattr(runner, "_gpu_snapshot", lambda: next(snapshots))
    monkeypatch.setattr(runner.time, "sleep", lambda duration: pauses.append(duration))

    chosen, schedule = runner.choose_gpu(poll_seconds=3)

    assert chosen == 2
    assert schedule["free_memory_mib_at_dispatch"] == runner.GPU_MIN_FREE_MIB
    assert pauses == [3]

    monkeypatch.setattr(runner, "_gpu_snapshot", lambda: waiting)
    monkeypatch.setattr(runner.time, "sleep", lambda duration: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        runner.choose_gpu(poll_seconds=1)


def test_batch_validates_every_entry_before_preflight(monkeypatch, tmp_path):
    _prepare_context(monkeypatch, tmp_path)
    second = _entry(2)
    second["entry_sha256"] = "bad-checksum"
    calls = []
    monkeypatch.setattr(runner, "preflight_many", lambda plans, device_kind: calls.append(1))

    with pytest.raises(ValueError, match="checksum mismatch"):
        runner.prepare_run_batch(
            [_entry(1), second], confirm=True, device_kind="cpu"
        )

    assert calls == []


def test_batch_blocks_occupied_failure_before_any_run(monkeypatch, tmp_path):
    _prepare_context(monkeypatch, tmp_path)
    first, second = _entry(1), _entry(2)
    occupied = tmp_path / "artifacts" / "runs" / second["run_id"]
    occupied.mkdir(parents=True)
    (occupied / "failure.json").write_text("preserve", encoding="utf-8")

    with pytest.raises(runner.QueuePreflightError) as error:
        runner.prepare_run_batch([first, second], confirm=True, device_kind="cpu")

    assert error.value.summary["status"] == "blocked-before-run"
    assert (occupied / "failure.json").read_text(encoding="utf-8") == "preserve"


def test_resume_skips_only_verified_success_in_suffix_namespace(monkeypatch, tmp_path):
    _prepare_context(monkeypatch, tmp_path)
    entry = _entry()
    attempt_id = entry["run_id"] + "-attempt-retry1"
    occupied = tmp_path / "artifacts" / "runs" / attempt_id
    occupied.mkdir(parents=True)
    monkeypatch.setattr(
        runner,
        "verify_entry",
        lambda item: {"run_id": item["run_id"], "primary_accuracy_percent": 62.5},
    )

    result = runner.prepare_run_batch(
        [entry], confirm=True, device_kind="cpu", resume=True,
        attempt_suffix="retry1",
    )

    assert result["entries"] == []
    assert result["skipped_verified"] == [
        {"run_id": attempt_id, "state": "verified-success", "primary_accuracy_percent": 62.5}
    ]


def test_resume_preserves_and_blocks_failed_attempt(monkeypatch, tmp_path):
    _prepare_context(monkeypatch, tmp_path)
    entry = _entry()
    occupied = tmp_path / "artifacts" / "runs" / entry["run_id"]
    occupied.mkdir(parents=True)
    marker = occupied / "failure.json"
    marker.write_text("keep", encoding="utf-8")
    monkeypatch.setattr(runner, "verify_entry", lambda item: (_ for _ in ()).throw(ValueError("failed")))

    with pytest.raises(runner.QueuePreflightError) as error:
        runner.prepare_run_batch(
            [entry], confirm=True, device_kind="cpu", resume=True
        )

    assert error.value.summary["blocked"][0]["state"] == "occupied-invalid-or-incomplete"
    assert marker.read_text(encoding="utf-8") == "keep"


def test_plan_and_verify_queue_outputs_are_exclusive_and_canonical(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "require_external_output", lambda path: Path(path))
    entry = _entry()
    destination = tmp_path / "plan.json"
    queue = tmp_path / "all.txt"
    value = {"entries": [entry], "plan_sha256": "plan-hash"}
    cli._write_plan_outputs(value, str(destination), str(queue))
    assert json.loads(destination.read_text(encoding="utf-8")) == json.loads(json.dumps(value))
    assert queue.read_text(encoding="utf-8") == entry["run_id"] + "\n"

    new_file = tmp_path / "must-not-remain.txt"
    existing = tmp_path / "existing.txt"
    existing.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        cli._exclusive_outputs([(str(new_file), "new\n"), (str(existing), "overwrite\n")])
    assert not new_file.exists()
    assert existing.read_text(encoding="utf-8") == "keep"

    retry_queue = tmp_path / "retry.txt"
    monkeypatch.setattr(cli, "_read_plan", lambda path: {
        "entries": [entry],
        "suite_id": loso_plan.MAIN_SUITE,
        "schema_version": loso_plan.SCHEMA,
        "protocol": "loso",
        "plan_sha256": "plan-hash",
        "key_count": 1,
        "key_manifest_sha256": "manifest-hash",
        "code_identity": {"source_sha256": "source-hash", "git_head": "head"},
    })
    monkeypatch.setattr(
        cli, "_verify_runs",
        lambda selected: ([], [{"run_id": selected[0]["run_id"], "error": "missing"}]),
    )
    result_code = cli.main([
        "verify", "--plan", "input.json", "--attempt-suffix", "retry1",
        "--queue-out", str(retry_queue),
    ])

    assert result_code == 0
    assert retry_queue.read_text(encoding="utf-8") == entry["run_id"] + "\n"


def test_queue_cli_supports_all_and_suffix_options():
    args = cli._parser().parse_args([
        "run", "--plan", "plan.json", "--all", "--confirm-train",
        "--resume", "--attempt-suffix", "retry1",
    ])
    assert args.all_entries is True
    assert args.resume is True
    assert args.attempt_suffix == "retry1"
    verify = cli._parser().parse_args([
        "verify", "--plan", "plan.json", "--require-complete", "--queue-out", "retry.txt",
    ])
    assert verify.queue_out == "retry.txt"
