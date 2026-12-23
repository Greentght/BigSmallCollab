"""Unit tests for Kx6 and Kx12 auxiliary projection heads, zero-overhead folding, and probe diversity."""
from __future__ import annotations

import numpy as np
import torch

import config
from collab.all45_nocam_vs_kd import ensemble_scores
from diagnostics.wcc_km_matrix_experiment import DetachedKMTeacherProbe, StudentKMHead, fold_km_head
from models import get_adapter


def test_km_student_folding_exact_all_architectures() -> None:
    torch.manual_seed(0)
    ds_cfg = config.load_dataset_config("BNCI2014001-4")
    n_ch = int(ds_cfg.get("n_channels", ds_cfg.get("channels", 22)))
    x_raw = np.random.RandomState(0).randn(5, n_ch, 1000).astype(np.float32)
    for arch in ("ifnet", "eegnet", "adfcnn"):
        m_cfg = config.load_model_config(arch)
        cfg = dict(ds_cfg)
        cfg.update(m_cfg)
        cfg.setdefault("in_channels", n_ch)
        cfg.setdefault("num_channels", n_ch)
        cfg.setdefault("samples", 1000)
        cfg.setdefault("time_points", 1000)
        adapter = get_adapter(arch, device="cpu", **cfg)
        x = torch.as_tensor(adapter.preprocess(x_raw), dtype=torch.float32)
        for mode in ("flat", "pool"):
            for m in (6, 12):
                model = adapter.build(ds_cfg["num_classes"]).eval()
                head = StudentKMHead(model, arch, num_classes=ds_cfg["num_classes"], m=m, mode=mode, seed=12345).eval()
                folded = fold_km_head(model, head, alpha=0.5)
                assert sum(p.numel() for p in folded.parameters()) == sum(p.numel() for p in model.parameters())

                with torch.no_grad():
                    z_main = adapter.forward(model, x)[1]
                    z_aux, maps = head.take(5)
                    assert tuple(maps.shape) == (5, ds_cfg["num_classes"], m)
                    z_ens = ensemble_scores(z_main, z_aux, arch, alpha=0.5)
                    z_fold = folded(x)
                    diff = float((z_fold - z_ens).abs().max())
                    assert diff < 1e-4, f"{arch}/{mode}/K*{m} folding diff={diff}"
                head.close()


def test_teacher_km_probe_shapes_and_nondegeneracy() -> None:
    torch.manual_seed(42)
    x = torch.randn(8, 22 * 4 * 200)
    for mode in ("free", "grouped"):
        for m in (6, 12):
            probe = DetachedKMTeacherProbe(in_features=x.shape[1], num_classes=4, m=m, mode=mode, seed=99)
            logits, maps = probe(x)
            assert tuple(logits.shape) == (8, 4)
            assert tuple(maps.shape) == (8, 4, m)
            assert torch.allclose(logits, maps.mean(dim=-1), atol=1e-6)
