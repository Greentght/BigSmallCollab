"""Unit tests for the all-15 WCC Temporal-CE ground-truth label control."""
from __future__ import annotations

import torch
import torch.nn.functional as F
import pytest

from collab.all45_nocam_vs_kd import ensemble_scores, take
from collab.direct_fc_kd import effective_kd_weight
from experiments.bidir import fixed_fewshot as fixed
from experiments.bidir import queue_wcc_temporal_ce_all15 as queue
from experiments.bidir import report_wcc_temporal_ce_all15 as report
from experiments.bidir import wcc_temporal_ce_all15_protocol as p
from experiments.bidir.run_wcc_final import fold, receiver
from models import get_adapter


def test_config_matches_wcc_final_across_all_15_cells():
    assert p.PARAMETERS.exists(), "configs/methods/wcc_temporal_ce_all15.yaml must exist"
    params = fixed.parameter_yaml(p.PARAMETERS)
    p.validate_parameter_rules(params)
    wcc_params = fixed.parameter_yaml(p.wcc.PARAMETERS)
    assert len(p.all_jobs()) == 423
    assert len(p.parity_jobs()) == 3
    for ds in p.DATASETS:
        for student in p.STUDENTS:
            entry = params[ds][student][p.METHOD]
            assert entry["epochs"] == 100
            assert entry["seeds"] == [666, 667, 668]
            mod = entry["module"]
            assert mod["teacher_free"] is True
            assert mod["temperature"] == 1.0
            assert mod["kd_weight"] == 0.50
            assert mod["warmup_epochs"] == 5
            assert mod["ramp_epochs"] == 5
            assert mod["alpha"] == 0.5
            assert mod["target_steps"] == 4
            assert mod["auxiliary_objective"] == "per_window_label_cross_entropy"
            for teacher in p.TEACHERS:
                wcc_entry = wcc_params[ds][f"{teacher}_{student}"][p.wcc.ARM]
                assert entry["student"] == wcc_entry["student"]
                assert mod["head_lr_mult"] == wcc_entry["module"]["head_lr_mult"]
                assert mod["student_head_lr_mult"] == wcc_entry["module"]["student_head_lr_mult"]
                assert mod["adfcnn_receiver"] == wcc_entry["module"]["adfcnn_receiver"]


def test_parity_module_sets_kd_weight_zero():
    params = fixed.parameter_yaml(p.PARAMETERS)
    for spec in p.parity_jobs():
        mod = p.expected_module(params, spec)
        assert mod["kd_weight"] == 0.0
    formal = p.expected_module(params, p.job("BNCI2014001", "ifnet", 0, 666, parity=False))
    assert formal["kd_weight"] == 0.50


def test_temporal_ce_loss_and_schedule():
    torch.manual_seed(123)
    z = torch.randn(6, 4, 4, requires_grad=True)
    y = torch.tensor([0, 1, 2, 3, 1, 0], dtype=torch.long)
    loss = p.temporal_ce_loss(z, y)
    manual = sum(F.cross_entropy(z[:, :, t], y) for t in range(4)) / 4.0
    assert torch.allclose(loss, manual, atol=1e-6)
    loss.backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()
    assert effective_kd_weight(1, kd_weight=0.5, warmup_epochs=5, ramp_epochs=5) == 0.0
    assert effective_kd_weight(5, kd_weight=0.5, warmup_epochs=5, ramp_epochs=5) == 0.0
    assert 0.0 < effective_kd_weight(7, kd_weight=0.5, warmup_epochs=5, ramp_epochs=5) < 0.5
    assert effective_kd_weight(10, kd_weight=0.5, warmup_epochs=5, ramp_epochs=5) == pytest.approx(0.5)
    assert effective_kd_weight(100, kd_weight=0.5, warmup_epochs=5, ramp_epochs=5) == pytest.approx(0.5)


def _build_student(arch, channels=22, classes=2, samples=1000):
    adapter = get_adapter(arch, device="cpu", dataset_name="BNCI2014001", in_channels=channels, samples=samples)
    return adapter, adapter.build(classes)


@pytest.mark.parametrize("arch", ("ifnet", "eegnet", "adfcnn"))
def test_exact_zero_overhead_folding_after_temporal_ce_step(arch):
    torch.manual_seed(7)
    classes = 2
    adapter, model = _build_student(arch, channels=22, classes=classes, samples=1000)
    head = receiver(model, arch, "cam", classes, seed=910673, input_samples=1000, target_steps=4)
    opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=1e-3)
    x = torch.randn(4, 22, 1000)
    y = torch.tensor([0, 1, 0, 1], dtype=torch.long)

    model.train()
    head.train()
    opt.zero_grad()
    main = adapter.forward(model, x)[1]
    _, maps = take(head, len(x))
    z = F.adaptive_avg_pool1d(maps, 4)
    loss = F.cross_entropy(main, y) + 0.5 * p.temporal_ce_loss(z, y)
    loss.backward()
    opt.step()

    model.eval()
    head.eval()
    folded = fold(model, head, arch, "cam", alpha=0.5)
    with torch.no_grad():
        x_eval = torch.randn(5, 22, 1000)
        main_eval = adapter.forward(model, x_eval)[1]
        aux_eval, _ = take(head, len(x_eval))
        fold_eval = adapter.forward(folded, x_eval)[1]
        expected = ensemble_scores(main_eval, aux_eval, arch, 0.5)
    head.close()

    diff = float((fold_eval - expected).abs().max())
    assert diff < 1e-4
    assert torch.equal(fold_eval.argmax(-1), expected.argmax(-1))
    assert sum(param.numel() for param in folded.parameters()) == sum(param.numel() for param in model.parameters())
    assert sum(len(m._forward_hooks) + len(m._forward_pre_hooks) + len(m._backward_hooks) for m in folded.modules()) == 0


def test_queue_command_and_stage_specs(tmp_path):
    assert len(queue.stage_specs("parity")) == 3
    assert len(queue.stage_specs("formal")) == 423
    spec = p.job("BNCI2014001", "ifnet", 0, 666, parity=True)
    cmd = queue.worker_command(spec, gpu=7, out=tmp_path)
    assert cmd[:4] == ["nice", "-n", "10", queue.PYTHON]
    assert "--parity" in cmd
    assert "--gpu" in cmd and "7" in cmd


def test_report_aggregation_ci_and_workbook(tmp_path, monkeypatch):
    rows = [
        {"seed": 666, "v": 60.0}, {"seed": 666, "v": 80.0},
        {"seed": 667, "v": 70.0}, {"seed": 667, "v": 90.0},
        {"seed": 668, "v": 65.0}, {"seed": 668, "v": 85.0},
    ]
    assert report.aggregate_seed_subject(rows, lambda r: r["v"]) == pytest.approx(75.0)
    ci = report.paired_ci([1.0, 2.0, 3.0, 0.0, -1.0])
    assert ci["positive"] == 3 and ci["zero"] == 1 and ci["negative"] == 1
    assert ci["ci95"][0] < ci["mean"] < ci["ci95"][1]

    # Smoke test workbook export and markdown rendering with synthetic complete doc
    cells_15 = []
    cells_45 = []
    for ds in p.DATASETS:
        for s in p.STUDENTS:
            cells_15.append(dict(
                dataset=ds, student=s, student_name=fixed.NAMES[s], complete=True,
                completed_runs=p.DATASETS[ds] * 3, expected_runs=p.DATASETS[ds] * 3,
                student_ce=65.0, student_ce_ba=65.0, direct_kd_mean3=66.0, aux_fc_mean3=66.5,
                wcc_final_mean3=68.5, tce_main=66.2, tce_aux=67.0, tce_folded=68.0,
                tce_main_ba=66.2, tce_aux_ba=67.0, tce_folded_ba=68.0,
                paired_vs_ce=ci, paired_wcc_mean3_minus_tce=ci, wall_seconds=12.0,
            ))
            for t in p.TEACHERS:
                cells_45.append(dict(
                    pair=f"{t}_{s}", teacher=t, teacher_name=fixed.NAMES[t],
                    student=s, student_name=fixed.NAMES[s], dataset=ds, complete=True,
                    completed_runs=p.DATASETS[ds] * 3, expected_runs=p.DATASETS[ds] * 3,
                    teacher_ce=72.0, student_ce=65.0, direct_kd=66.0, aux_fc=66.5,
                    wcc_final=68.5, tce_main=66.2, tce_aux=67.0, tce_folded=68.0,
                    tce_folded_ba=68.0, paired_tce_vs_ce=ci, paired_wcc_minus_tce=ci,
                ))
    doc = dict(
        release="WCC Temporal-CE All-15 Control",
        method="Arm I",
        frozen_sha256="abc",
        wcc_final_frozen_sha256="def",
        aggregation="Accuracy (%)",
        completed_runs=423, total_runs=423, complete_cells_15=15, total_cells_15=15,
        complete_cells_45=45, total_cells_45=45,
        parity=dict(passed=3, total=3, rows=[]),
        folding=dict(verified_runs=423, total_runs=423, max_abs_logit_diff=1e-5, max_abs_output_diff=1e-5,
                     differing_predictions=0, extra_parameters=0, extra_flops=0, hooks=0),
        rollup=[dict(student="All", complete_cells=45, total_cells=45, student_ce=65.0, direct_kd=66.0,
                     aux_fc=66.5, wcc_final=68.5, tce_main=66.2, tce_aux=67.0, tce_folded=68.0)],
        cells_15=cells_15, cells_45=cells_45,
    )
    monkeypatch.setattr(report, "require_report_output", lambda path: path)
    report.write_reports(doc, report_dir=tmp_path)
    assert (tmp_path / "report.md").exists()
    assert (tmp_path / "summary.json").exists()
    assert (tmp_path / "summary.csv").exists()
    assert (tmp_path / "summary_15cell.csv").exists()
    assert (tmp_path / "paired_deltas.csv").exists()
    assert (tmp_path / "wcc_temporal_ce_all15_accuracy_3seed_colored.xlsx").exists()
