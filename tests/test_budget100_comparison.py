"""Matched comparisons must distinguish a student's input from its teacher EA."""
import pytest

from experiments.bidir.report_budget100_comparison import Results, validate_preprocessing


def test_standalone_student_does_not_require_an_absent_teacher_ea():
    standalone={'kind':'student','student':'eegnet','mirepnet_ea_sha256':None}
    paired={'kind':'dml_ds','student':'eegnet','mirepnet_ea_sha256':'calibration_EA'}
    validate_preprocessing(standalone,paired,'eegnet')
    with pytest.raises(ValueError,match='mirepnet_ea_sha256'):
        validate_preprocessing(standalone,paired,'mirepnet')


def test_joint_student_comparisons_still_require_matching_teacher_ea():
    first={'kind':'dml_ds','mirepnet_ea_sha256':'calibration_A'}
    second={'kind':'ds_only','mirepnet_ea_sha256':'calibration_B'}
    with pytest.raises(ValueError,match='mirepnet_ea_sha256'):
        validate_preprocessing(first,second,'eegnet')


def test_different_neurogpt_normalization_is_not_merged():
    with pytest.raises(ValueError,match='normalization'):
        validate_preprocessing({'normalization':'channel_zscore'},
                               {'normalization':'trial_zscore'},'ifnet')


def test_incomplete_subject_seed_group_is_not_reported():
    result=object.__new__(Results)
    ref=('family','teacher_student','student','none','BNCI2014004')
    result.groups={ref:{(s,z):{} for s in range(9) for z in (666,667,668)
                        if (s,z)!=(8,668)}}
    with pytest.raises(ValueError,match='Incomplete cohort'):
        result.cohort(ref)
