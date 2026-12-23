"""Unit tests for reproducible 45-pairing Unified-Pack4 v4 (IFNet=0.4x, EEGNet/ADFCNN=20x)."""
from experiments.bidir import fixed_fewshot as f
from experiments.bidir import wcc_unified_pack4_v4_protocol as p


def test_v4_protocol_and_lr_rules():
    ce = f.parameter_yaml(p.CE_PARAMETERS)
    entries = p.parameter_entries(ce)
    p.validate_parameter_rules(entries)
    frozen_stub = {"parameters": entries}
    for ds in p.DATASETS:
        m_if = p.expected_module(frozen_stub, p.job("mirepnet_ifnet", ds, p.ARM, 0, 666, False))
        m_eg = p.expected_module(frozen_stub, p.job("mirepnet_eegnet", ds, p.ARM, 0, 666, False))
        m_ad = p.expected_module(frozen_stub, p.job("mirepnet_adfcnn", ds, p.ARM, 0, 666, False))
        assert m_if["head_lr_mult"] == 0.4
        assert m_eg["head_lr_mult"] == 20.0
        assert m_ad["head_lr_mult"] == 20.0
        for m in (m_if, m_eg, m_ad):
            assert m["aux_ce_weight"] == 0.0
            assert m["kd_weight"] == 0.50
            assert m["alpha"] == 0.50
            assert m["probe_lr"] == 0.0003
            assert m["low_shot_lr_ref_trials"] == 40
    m_par = p.expected_module(frozen_stub, p.job("neurogpt_ifnet", "BNCI2015001", p.ARM, 0, 666, True))
    assert m_par["kd_weight"] == 0.0
