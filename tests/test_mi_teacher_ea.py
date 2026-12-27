import numpy as np
import pytest
from scipy.linalg import fractional_matrix_power

from experiments.mi import (
    _apply_ea,
    _fit_ea,
    _prepare_mirepnet_input,
    _sha256_array,
    array_sha,
)


def _raw(seed, trials=4, channels=5, samples=80):
    return np.random.default_rng(seed).normal(size=(trials, channels, samples)).astype(np.float32)


def test_fit_uses_mean_trial_channel_covariance_and_returns_float64():
    calibration = _raw(10)
    expected_covariance = np.mean([np.cov(trial) for trial in calibration], axis=0)
    expected = fractional_matrix_power(expected_covariance, -0.5)

    actual = _fit_ea(calibration)

    assert actual.dtype == np.float64
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


def test_held_out_trials_use_the_calibration_transform():
    calibration = _raw(11)
    held_out = _raw(12, trials=2)
    transform = _fit_ea(calibration)
    expected_cal = _apply_ea(calibration, transform)
    expected_test = _apply_ea(held_out, transform)

    class Adapter:
        _src_channels = {"dataset": tuple(range(calibration.shape[1]))}
        _template = object()

        def __init__(self):
            self.padded = []

        def _pad(self, values, _template, channels):
            self.padded.append((values.copy(), channels))
            return values

    adapter = Adapter()
    actual_cal, actual_test, actual_hash = _prepare_mirepnet_input(
        "dataset", calibration, held_out, adapter
    )

    np.testing.assert_array_equal(actual_cal, expected_cal)
    np.testing.assert_array_equal(actual_test, expected_test)
    assert len(adapter.padded) == 2
    assert actual_hash == _sha256_array(transform)


def test_ea_provenance_hash_matches_project_array_identity():
    transform = _fit_ea(_raw(13))
    assert _sha256_array(transform) == array_sha(transform)


@pytest.mark.parametrize(
    "calibration",
    [np.zeros((2, 5)), np.zeros((1, 5, 80)), np.zeros((2, 1, 80)), np.zeros((2, 5, 1))],
)
def test_fit_rejects_invalid_calibration_dimensions(calibration):
    with pytest.raises(ValueError, match="EA"):
        _fit_ea(calibration)


def test_apply_rejects_channel_mismatch():
    with pytest.raises(ValueError, match="channels"):
        _apply_ea(np.zeros((2, 4, 80)), np.eye(5))


def test_apply_returns_float32():
    result = _apply_ea(_raw(14), np.eye(5, dtype=np.float64))
    assert result.dtype == np.float32
    assert result.shape == (4, 5, 80)
