from collections import Counter

import pytest

from experiments import paper


def test_complete_within_key_manifest():
    entries = list(paper._iter_keys())
    assert len(entries) == paper.EXPECTED_KEY_COUNT == 11622
    assert paper.key_manifest_sha256(entries) == paper.EXPECTED_KEY_SHA256
    assert Counter(item["dataset"] for item in entries) == {
        "BNCI2014001": 2682,
        "BNCI2014001-4": 2682,
        "BNCI2014004": 2682,
        "BNCI2015001": 3576,
    }


def test_versioned_15001_recipes_resolve_paper_values():
    single = paper.resolve_plan(
        "Student Only", "BNCI2015001", 12, 666, student="eegnet"
    )
    assert single["protocol"]["seeds"] == [666, 667, 668]
    assert single["protocol"]["split"] == "ordered_per_class_subject_30_70"
    assert single["native"]["eegnet"]["epochs"] == 100
    assert single["native"]["eegnet"]["input_preprocessing"] == {
        "target_fs": 250,
        "time_length": 4.0,
        "l_freq": 8.0,
        "h_freq": 32.0,
        "filter_order": 4,
        "zero_phase": True,
        "norm_method": "car",
        "apply_EA": False,
    }
    kd = paper.resolve_plan(
        "Vanilla KD", "BNCI2015001", 12, 666, "mirepnet", "eegnet"
    )
    assert kd["protocol"]["seeds"] == [666, 667, 668]
    assert kd["protocol"]["split"] == "ordered_per_class_subject_30_70"
    assert kd["native"]["eegnet"]["epochs"] == 100


def test_run_parser_requires_explicit_selection():
    with pytest.raises(SystemExit):
        paper.make_parser().parse_args(
            ["run", "--protocol", "within", "--plan", "plan.json", "--confirm-train"]
        )


def test_queue_rejects_empty_and_duplicate_ids(tmp_path):
    path = tmp_path / "queue.txt"
    path.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="nonempty"):
        paper._read_queue(path)
    path.write_text("run-a\nrun-a\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        paper._read_queue(path)


def test_dispatch_reaches_each_native_runner_boundary(monkeypatch):
    from experiments import paper_csp, runtime, wcc_paper_ordered

    original_run_method = runtime.run_method
    original_reserve = runtime.reserve
    monkeypatch.setattr(wcc_paper_ordered, "reserve", lambda teacher: ("reserve", teacher))
    monkeypatch.setattr(
        wcc_paper_ordered, "method", lambda task, arm: ("method", task, arm)
    )
    calls = []

    def fake_execute(plan, run_id, gpu, confirm):
        route = runtime.run_method("sentinel") if runtime.run_method is not original_run_method else runtime.run_method
        calls.append((plan, run_id, gpu, confirm, route, runtime.reserve))
        return {"run_id": run_id, "plan": plan}

    monkeypatch.setattr(runtime, "execute", fake_execute)
    csp_calls = []
    monkeypatch.setattr(
        paper_csp,
        "run",
        lambda plan, run_id: csp_calls.append((plan, run_id)) or "csp-boundary",
    )

    regular = (
        "Student Only", "Teacher", "Vanilla KD", "Logit-std", "FitNets", "DLink"
    )
    arms = {
        "Temporal-CE": "Temporal-CE",
        "CG-TKD": "P",
        "B": "B",
        "C": "C",
        "S": "S",
        "R": "R",
        "P-Shuffle": "P-Shuffle",
    }
    for index, label in enumerate(regular + tuple(arms)):
        plan = {"method": "native-" + label}
        entry = {
            "method": label,
            "run_id": f"dispatch-{index}",
            "teacher": "neurogpt",
            "student": "eegnet",
            "resolved_plan": plan,
        }
        assert paper.dispatch_entry(entry, gpu=2) == {"run_id": entry["run_id"], "plan": plan}
        recorded_plan, recorded_id, gpu, confirm, route, reserve = calls[-1]
        assert recorded_plan is plan
        assert recorded_id == entry["run_id"]
        assert (gpu, confirm) == (2, True)
        if label in arms:
            assert route == ("method", "sentinel", arms[label])
            assert reserve == ("reserve", "neurogpt")
        else:
            assert route is original_run_method
            assert reserve is original_reserve

    csp_plan = {"method": "csp_lda", "paper_method": "CSP+LDA"}
    assert paper.dispatch_entry(
        {"method": "CSP+LDA", "run_id": "dispatch-csp", "resolved_plan": csp_plan}
    ) == "csp-boundary"
    assert csp_calls == [(csp_plan, "dispatch-csp")]
    assert runtime.run_method is original_run_method
    assert runtime.reserve is original_reserve


def test_plan_output_does_not_overwrite_existing_file(tmp_path):
    output = tmp_path / "plan.json"
    output.write_text("preserve me\n", encoding="utf-8")
    with pytest.raises(FileExistsError):
        paper._write_plan({"test": True}, str(output))
    assert output.read_text(encoding="utf-8") == "preserve me\n"


def test_loso_route_passes_one_action_for_both_protocol_forms(monkeypatch):
    from experiments import loso

    calls = []
    monkeypatch.setattr(loso, "main", lambda argv: calls.append(argv) or 19)
    assert paper.main(["plan", "--protocol", "loso", "--summary"]) == 19
    assert calls.pop() == ["plan", "--summary"]
    assert paper.main(["plan", "--protocol=loso", "--summary"]) == 19
    assert calls.pop() == ["plan", "--summary"]


def test_registry_scope_keeps_legacy_within_and_loso_separate():
    from experiments.loso.recipe import plan as loso_plan
    from experiments.registry import FINAL, Registry

    legacy = Registry(
        directory=FINAL,
        selection=("student_ce", "BNCI2015001", "eegnet"),
    ).plan("student_ce", "BNCI2015001", "eegnet", 1, 0)
    within = paper.resolve_plan(
        "Student Only", "BNCI2015001", 1, 666, student="eegnet"
    )
    loso = loso_plan("student_ce", "BNCI2015001", "eegnet", 1, 666)

    assert legacy["native"]["eegnet"]["epochs"] == 50
    assert legacy["protocol"]["seeds"] == [0, 1, 2]
    assert within["native"]["eegnet"]["epochs"] == 100
    assert within["protocol"]["seeds"] == [666, 667, 668]
    assert within["protocol"]["split"] == "ordered_per_class_subject_30_70"
    assert loso["native"]["eegnet"]["epochs"] == 100
    assert loso["protocol"]["seeds"] == [666, 667, 668]
    assert loso["protocol"]["split"] == "wcc_p_loso_v1_subject_holdout"
    assert "input_preprocessing" not in loso["native"]["eegnet"]


def test_loso_full_plan_fingerprint_matches_40c4_baseline():
    import hashlib
    import json

    from experiments.loso.plan import EXPECTED_MAIN_KEY_SHA256, build_plan

    plan = build_plan()
    rows = [
        {"run_id": entry["run_id"], "resolved_plan": entry["resolved_plan"]}
        for entry in plan["entries"]
    ]
    rows.sort(key=lambda row: row["run_id"])
    payload = json.dumps(
        rows,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    assert len(rows) == 7661
    assert plan["key_manifest_sha256"] == EXPECTED_MAIN_KEY_SHA256
    assert hashlib.sha256(payload).hexdigest() == (
        "fc96a6cabb4486ee8973a068b91f13c12ae6c6f140a6006d6b775b1feb047c12"
    )


def test_run_preflights_all_entries_before_dispatch(monkeypatch, tmp_path):
    from experiments import records

    monkeypatch.setattr(records, "ARTIFACTS", tmp_path / "artifacts")
    monkeypatch.setattr(records, "REPORTS", tmp_path / "reports")
    entries = [
        {"run_id": "preflight-a", "resolved_plan": {"id": "a"}},
        {"run_id": "preflight-b", "resolved_plan": {"id": "b"}},
    ]
    monkeypatch.setattr(paper, "_load_plan", lambda path, verify_resolved=False: {"entries": entries})
    monkeypatch.setattr(paper, "_selected_entries", lambda plan, run_id=None, queue=None: entries)
    dispatches = []

    def validate(plan):
        if plan["id"] == "b":
            raise ValueError("second resolved plan is invalid")
        return plan

    monkeypatch.setattr(paper, "validate_resolved_plan", validate)
    monkeypatch.setattr(paper, "dispatch_entry", lambda entry, gpu: dispatches.append(entry))
    with pytest.raises(ValueError, match="second resolved plan"):
        paper.run_plan("unused-plan.json", queue="unused-queue.txt")
    assert dispatches == []


def test_run_skips_verified_success_and_dispatches_only_pending(monkeypatch, tmp_path):
    from experiments import records

    artifacts = tmp_path / "artifacts"
    reports = tmp_path / "reports"
    (artifacts / "runs" / "already-done").mkdir(parents=True)
    (reports / "runs").mkdir(parents=True)
    (reports / "runs" / "already-done.json").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(records, "ARTIFACTS", artifacts)
    monkeypatch.setattr(records, "REPORTS", reports)
    entries = [
        {"run_id": "already-done", "resolved_plan": {"id": "done"}},
        {"run_id": "pending-run", "resolved_plan": {"id": "pending"}},
    ]
    monkeypatch.setattr(paper, "_load_plan", lambda path, verify_resolved=False: {"entries": entries})
    monkeypatch.setattr(paper, "_selected_entries", lambda plan, run_id=None, queue=None: entries)
    monkeypatch.setattr(paper, "validate_resolved_plan", lambda plan: plan)
    monkeypatch.setattr(
        paper,
        "_verify_one",
        lambda entry: {"run_id": entry["run_id"], "state": "completed"},
    )
    dispatched = []
    monkeypatch.setattr(
        paper,
        "dispatch_entry",
        lambda entry, gpu: dispatched.append(entry["run_id"]) or entry["run_id"],
    )
    with pytest.raises(ValueError, match="pass --resume"):
        paper.run_plan("unused-plan.json", queue="unused-queue.txt", gpu=0)
    assert dispatched == []
    result = paper.run_plan(
        "unused-plan.json", queue="unused-queue.txt", gpu=0, resume=True
    )
    assert result == {
        "selected": 2,
        "attempt_suffix": None,
        "resume": True,
        "skipped_completed": ["already-done"],
        "results": ["pending-run"],
    }
    assert dispatched == ["pending-run"]


def test_all_runs_verification_fails_for_missing_and_exits_nonzero(monkeypatch, capsys):
    plan = {
        "entries": [{"run_id": "missing-run"}],
        "protocol": "within",
        "suite_id": "test-suite",
        "plan_sha256": "plan-hash",
        "key_count": 1,
        "key_manifest_sha256": "key-hash",
    }
    monkeypatch.setattr(paper, "_load_plan", lambda path, verify_resolved=False: plan)
    monkeypatch.setattr(
        paper,
        "_verify_one",
        lambda entry: {"run_id": entry["run_id"], "state": "missing"},
    )
    result = paper.verify_plan("unused-plan.json", all_runs=True)
    assert result["verification_scope"] == "runs"
    assert result["status"] == "FAIL"
    monkeypatch.setattr(paper, "main", lambda argv=None: result)
    with pytest.raises(SystemExit) as exc:
        paper.entrypoint()
    assert exc.value.code == 2
    assert '"status": "FAIL"' in capsys.readouterr().out


def test_plan_only_verification_is_labeled_separately(monkeypatch):
    plan = {
        "entries": [],
        "protocol": "within",
        "suite_id": "test-suite",
        "plan_sha256": "plan-hash",
        "key_count": 0,
        "key_manifest_sha256": "key-hash",
    }
    monkeypatch.setattr(paper, "_load_plan", lambda path, verify_resolved=False: plan)
    result = paper.verify_plan("unused-plan.json")
    assert result["status"] == "PLAN_VALID"
    assert result["verification_scope"] == "plan"
    assert result["run_count_checked"] == 0


def test_attempt_suffix_is_safe_and_verifies_exact_namespace(monkeypatch):
    entry = {"run_id": "paper25_run", "resolved_plan": {"same": "recipe"}}
    attempted = paper._attempt_entry(entry, "retry02")
    assert attempted["run_id"] == "paper25_run-attempt-retry02"
    assert entry["run_id"] == "paper25_run"
    with pytest.raises(ValueError, match="suffix"):
        paper._attempt_entry(entry, "../escape")
    with pytest.raises(ValueError, match="100 characters"):
        paper._attempt_entry({"run_id": "x" * 95}, "r1")

    plan = {
        "entries": [entry],
        "protocol": "within",
        "suite_id": "test-suite",
        "plan_sha256": "plan-hash",
        "key_count": 1,
        "key_manifest_sha256": "key-hash",
    }
    monkeypatch.setattr(paper, "_load_plan", lambda path, verify_resolved=False: plan)
    checked = []
    monkeypatch.setattr(
        paper,
        "_verify_one",
        lambda candidate: checked.append(candidate["run_id"])
        or {"run_id": candidate["run_id"], "state": "completed"},
    )
    original = paper.verify_plan("plan.json", run_id="paper25_run")
    retry = paper.verify_plan(
        "plan.json", run_id="paper25_run", attempt_suffix="retry02"
    )
    assert checked == ["paper25_run", "paper25_run-attempt-retry02"]
    assert original["status"] == retry["status"] == "PASS"


def test_plan_queue_out_writes_complete_ids_without_overwrite(monkeypatch, tmp_path):
    plan = {
        "key_count": 2,
        "key_manifest_sha256": "manifest",
        "entries": [{"run_id": "run-a"}, {"run_id": "run-b"}],
    }
    monkeypatch.setattr(paper, "build_plan", lambda dataset=None: plan)
    plan_path = tmp_path / "plans" / "within.json"
    queue_path = tmp_path / "queues" / "within.txt"
    result = paper.main(
        [
            "plan", "--protocol", "within", "--output", str(plan_path),
            "--queue-out", str(queue_path),
        ]
    )
    assert result["key_count"] == 2
    assert plan_path.is_file()
    assert queue_path.read_text(encoding="utf-8") == "run-a\nrun-b\n"
    with pytest.raises(FileExistsError):
        paper._write_queue(plan, str(queue_path))


def test_within_runner_cache_is_external_and_versioned():
    from experiments import wcc_paper_ordered
    from experiments.storage import DATA_CACHE_ROOT

    assert wcc_paper_ordered.CACHE == DATA_CACHE_ROOT / "paper-within-20261225"
    assert wcc_paper_ordered.CACHE != wcc_paper_ordered.ROOT / "cache"
