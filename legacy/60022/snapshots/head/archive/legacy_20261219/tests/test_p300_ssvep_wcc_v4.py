"""Leakage, locked-transfer, native-shape, RNG and literal-folding contracts."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
import yaml

torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

from experiments.bidir import p300_ssvep_wcc_v4_protocol as p
from experiments.bidir.run_p300_ssvep_wcc_v4 import build, evaluate, optimizer, seeded
from experiments.bidir.report_p300_ssvep_wcc_v4 import comparison_fill, interval
from collab.all45_nocam_vs_kd import receiver
from collab.unified_pack4_probe import UnifiedPack4TeacherProbe
from collab.window_class_cam_kd import WindowClassCAMKDLoss
from models.labram.adapter import LaBraMAdapter
from models.labram.montage import get_input_chans
from models.neurogpt.neurogpt import NeuroGPTClassifier, NeuroGPTEncoder


def test_locked_transfer_and_matrix():
    cfg = p.settings()
    assert {k:cfg["module"][k] for k in ("kd_weight","temperature","warmup_epochs","ramp_epochs","alpha","probe_lr","probe_wd","low_shot_lr_ref_trials")} == dict(
        kd_weight=.5,temperature=4.,warmup_epochs=5,ramp_epochs=5,alpha=.5,probe_lr=.0003,probe_wd=.1,low_shot_lr_ref_trials=40)
    assert len(p.groups()) == 84
    assert sum(len(p.records(s)) for s in p.groups()) == 2772
    assert cfg["methods"]["aux_fc_folded"]["module"]["head_lr_mult"] == 1
    assert cfg["methods"]["teacher_ce"]["models"]["labram"]["lr"] == .0003
    assert not p.ROOT.is_relative_to(p.PROJECT_ROOT)
    assert p.REPORT.is_relative_to(p.PROJECT_ROOT/"results")
    assert p.CACHE.is_relative_to(p.DATA_CACHE_ROOT)


@pytest.mark.skipif(not (p.PROJECT_ROOT/"configs/methods/wcc_unified_pack4_v4_all45.yaml").exists(),
                    reason="Historical MI parameter archive is optional in a clean published checkout")
def test_transfer_matches_local_historical_mi_archive():
    mi = yaml.safe_load((p.PROJECT_ROOT/"configs/methods/wcc_unified_pack4_v4_all45.yaml").read_text())
    for ds in mi.values():
        for pair, arms in ds.items():
            entry = arms["wcc_unified_pack4_v4_folded"]["module"]
            assert all(entry[k] == v for k,v in p.MODULE.items())
            assert entry["head_lr_mult"] == p.HEAD_LR[pair.split("_")[1]]


@pytest.mark.parametrize("name",p.TEACHERS+p.STUDENTS)
def test_resolved_native_optimizer_can_take_a_step(name):
    cfg = p.settings()
    arm = "teacher_ce" if name in p.TEACHERS else "student_ce"
    model = nn.Linear(3,2)
    opt = optimizer(model,cfg["methods"][arm]["models"][name],cfg)
    before = model.weight.detach().clone()
    nn.functional.cross_entropy(model(torch.ones(2,3)),torch.tensor([0,1])).backward()
    opt.step()
    assert not torch.equal(before,model.weight)
    assert opt.param_groups[0]["eps"] == 1e-8


@pytest.mark.parametrize("dataset,length", [("BNCI2014008",257), ("BNCI2014009",206), ("Nakanishi2015",1064)])
@pytest.mark.parametrize("model", p.TEACHERS+p.STUDENTS)
def test_trial_local_preprocessing_and_shapes(dataset, length, model):
    cfg = p.settings()
    channels = cfg["datasets"][dataset]["channels"]
    raw = np.random.default_rng(17).normal(size=(3,channels,length))
    result = p.preprocess(raw, model, dataset, cfg)
    single = p.preprocess(raw[:1], model, dataset, cfg)
    torch.testing.assert_close(result[:1], single, rtol=0, atol=0)
    samples = cfg["datasets"][dataset]["samples_250"]
    if model in ("cbramod", "labram"):
        assert result.shape == (3,channels,4 if samples==1000 else 1,200)
        if dataset=="BNCI2014009":
            assert torch.count_nonzero(result[...,160:]) == 0
    else:
        assert result.shape == (3,channels*(2 if model=="ifnet" else 1),samples)
    assert torch.isfinite(result).all()


def test_erp_retains_low_frequencies_and_latency():
    cfg = p.settings()
    time = np.arange(206)/256
    signal = np.exp(-((time-.35)/.06)**2)
    raw = np.broadcast_to(signal, (2,16,206)).copy()
    # Non-CAR model checks time preservation; no stretching the .8s ERP to 1s.
    processed = p.preprocess(raw, "labram", "BNCI2014009", cfg).numpy()[0,0,0]
    assert abs(np.argmax(processed)/200-.35) < .015
    assert np.max(np.abs(processed[:160])) > .001
    assert np.count_nonzero(processed[160:]) == 0
    weights = p.class_weights(np.array([0]*9+[1]*48), 2, True)
    np.testing.assert_allclose(weights, [57/18,57/96])
    assert p.class_weights(np.tile(np.arange(12),12),12,False) is None
    with pytest.raises(ValueError):
        p.class_weights(np.zeros(5, dtype=int),2,True)


@pytest.mark.parametrize("architecture", ["cbramod", "labram"])
@pytest.mark.parametrize("patches", [1,4])
def test_final_patch_probe_single_valid_window(architecture, patches):
    teacher = SimpleNamespace(backbone=nn.Identity(), fc_norm=nn.Identity())
    probe = UnifiedPack4TeacherProbe(teacher, architecture, 2, 8, 15)
    x = torch.randn(2,8,patches,200,requires_grad=True)
    if architecture=="cbramod":
        teacher.backbone(x)
    else:
        teacher.fc_norm(torch.cat([torch.zeros(2,1,200),x.reshape(2,-1,200)],1))
    logits, maps = probe.take(2)
    assert maps.shape == (2,2,patches)
    logits.sum().backward()
    assert x.grad is None
    s = torch.randn(2,2,8,requires_grad=True)
    criterion = WindowClassCAMKDLoss()
    loss, diag = criterion(maps.detach(), s)
    if patches==1:
        broadcast_loss, _ = criterion(maps.detach().expand(-1,-1,4), s)
        torch.testing.assert_close(loss, broadcast_loss, rtol=0, atol=0)
    loss.backward()
    assert s.grad is not None and len(diag["window_kl_per_bin"])==4
    probe.close()


@pytest.mark.parametrize("samples,tokens,chunks", [(250,11,1),(200,7,1),(1000,27,2)])
def test_neurogpt_physical_chunks_and_probe(samples, tokens, chunks):
    model = NeuroGPTClassifier(2,8,samples=samples).eval()
    probe = UnifiedPack4TeacherProbe(model,"neurogpt",2,8,5,seq_tokens=tokens*chunks)
    features, logits = model(torch.randn(2,8,samples))
    assert features.shape == (2,tokens*chunks*40)
    assert logits.shape == (2,2)
    _, maps = probe.take(2)
    assert maps.shape == (2,2,4)
    probe.close()
    if samples != 1000:
        with pytest.raises(ValueError):
            NeuroGPTEncoder()(torch.randn(2,22,samples))


@pytest.mark.parametrize("dataset", p.DATASETS)
def test_labram_actual_channel_montage(dataset):
    adapter = LaBraMAdapter(dataset_name=dataset)
    indices = get_input_chans(adapter._ch_names())
    assert len(indices) == p.settings()["datasets"][dataset]["channels"]+1
    assert len(set(indices)) == len(indices)


def test_neurogpt_default_matches_original_two_chunk_forward():
    model = NeuroGPTClassifier(4,8).eval()
    x = torch.randn(2,8,1000)
    with torch.no_grad():
        features, logits = model(x)
        projected = model.channel_projection(x)
        chunks = projected.reshape(2,22,2,500).permute(0,2,1,3)
        original = model.encoder(chunks.reshape(4,22,500)).flatten(1).reshape(2,2,1080).reshape(2,2160)
        original_logits = model.final_layer(model.fc(original))
    torch.testing.assert_close(features,original,rtol=0,atol=0)
    torch.testing.assert_close(logits,original_logits,rtol=0,atol=0)


@pytest.mark.parametrize("dataset", p.DATASETS)
@pytest.mark.parametrize("student", p.STUDENTS)
@pytest.mark.parametrize("kind", ["aux","cam"])
def test_native_student_shapes_literal_fold_and_rng(dataset,student,kind):
    cfg = p.settings()
    device = torch.device("cpu")
    before = torch.get_rng_state().clone()
    model, forward = build(student,dataset,666,device,cfg)
    assert torch.equal(before,torch.get_rng_state())
    head = receiver(model,student,kind,cfg["datasets"][dataset]["classes"],91)
    assert torch.equal(before,torch.get_rng_state())
    n = dict(BNCI2014008=257,BNCI2014009=206,Nakanishi2015=1064)[dataset]
    x = p.preprocess(np.random.default_rng(5).normal(size=(2,cfg["datasets"][dataset]["channels"],n)),student,dataset,cfg)
    _, _, gate = evaluate(model,forward,x,2,device,student,head,kind)
    assert gate["max_abs_logit_diff"] < 1e-4
    assert gate["differing_predictions"] == gate["extra_parameters"] == gate["extra_inference_flops"] == gate["hooks"] == 0
    head.close()


def test_metric_label_mapping_ci_and_strict_colors():
    labels = np.array([0,0,1,1,1,1])
    scores = np.array([[2,1],[2,1],[2,1],[1,2],[1,2],[1,2]])
    measured = p.metrics(labels,scores)
    assert measured["balanced_accuracy"] == 87.5
    assert measured["accuracy"] == pytest.approx(100*5/6)
    assert measured["auroc"] == 87.5
    ci = interval([1,2,3,4,5,6,7,8])
    assert ci["low"] < ci["mean"] == 4.5 < ci["high"]
    assert comparison_fill(80,70,75)=="FFC7CE"
    assert comparison_fill(80,70,80)=="C6EFCE"
    assert comparison_fill(80,80,70)=="FFF2CC"
    assert comparison_fill(80,80,80) is None
    assert comparison_fill(80,None,70) is None


def test_pruned_results_do_not_trigger_retraining(tmp_path):
    out = tmp_path/"result"
    out.mkdir()
    p.write(out/"evaluation.json", {})
    with pytest.raises(ValueError,match="do not silently retrain"):
        p.validate_run(out,{},p.groups()[0],"ifnet","student_ce")


def test_incomplete_reporting_is_blank_and_workbook_matches_legend(monkeypatch,tmp_path):
    from experiments.bidir import report_p300_ssvep_wcc_v4 as report
    from openpyxl import load_workbook
    monkeypatch.setattr(p,"ROOT",tmp_path)
    summary = report.collect({"parameters":p.settings()})
    assert not summary["complete"] and summary["completed_trainings"] == 0
    assert len(summary["cells"]) == 27
    assert all(v is None for c in summary["cells"] for a in c["arms"].values() for v in a["metrics"].values())
    path = tmp_path/"summary.xlsx"
    report.workbook(summary,path)
    book = load_workbook(path)
    assert len(book.sheetnames) == 9
    sheet = book["CBraMod_BCA"]
    assert [sheet.cell(1,c).value for c in (1,2)] == ["student","method"]
    assert sheet["C2"].value is None and sheet["B3"].value == "none"
    assert sheet["A1"].fill.fgColor.rgb.endswith("1F4E78")
    assert sheet["A2"].fill.fgColor.rgb.endswith("FAC090")
    assert sheet["C3"].fill.fgColor.rgb.endswith("93CDDD")
    assert not sheet.sheet_view.showGridLines and sheet["C4"].number_format == "0.00"
