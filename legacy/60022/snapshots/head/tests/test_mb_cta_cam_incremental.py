"""Reporting and completion gates for the bounded CAM incremental experiment."""
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from experiments.bidir import report_mb_cta_cam_incremental as report
from experiments.bidir import mb_cta_cam_incremental as protocol


def rows(deltas):
    return [dict(subject=s, seed=z, student=dict(accuracy=50 + deltas[s] + (z - 667) * .5))
            for s in range(9) for z in (666, 667, 668)]


def test_paired_ci_uses_nine_seed_averaged_subjects():
    shifts = list(range(-4, 5))
    result = report.paired(rows(shifts), rows([0] * 9))
    expected = 2.306004 * np.std(shifts, ddof=1) / 3
    assert result['subject_deltas'] == shifts
    assert result['ci95'] == pytest.approx([-expected, expected])
    assert (result['pos'], result['zero'], result['neg']) == (4, 1, 4)


def test_report_refuses_incomplete_sweep_before_export():
    with tempfile.TemporaryDirectory() as directory:
        destination = Path(directory) / 'report'
        with patch.object(protocol, 'verify_parity', return_value={'passed': True}), \
                patch.object(protocol, 'validate_job', return_value=False), \
                patch.object(protocol, 'REPORT', destination):
            with pytest.raises(ValueError, match='requires all 162 jobs; missing 162'):
                report.report({'code_sha256': {}})
        assert not destination.exists()


def test_diagnostic_nulls_are_not_replaced_by_zero():
    values = report.aggregate_diagnostics([dict(probes=[dict(epoch=10, model='ifnet',
                     real_loss=0., cosine=None, auxiliary_to_main_ratio=0.)])])
    assert values['10']['real_loss'] == 0.
    assert values['10']['grad_cosine'] is None
    assert values['50']['real_loss'] is None
    assert values['50']['batches'] == 0


def test_equal_aggregate_is_not_labeled_as_a_positive_gain():
    differences = [.1, .2, -.3, 0., 0., 0., 0., 0., 0.]
    result = report.paired(rows(differences), rows([0] * 9))
    assert result['delta'] == 0.
