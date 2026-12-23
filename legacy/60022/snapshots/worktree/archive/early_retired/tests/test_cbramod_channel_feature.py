import numpy as np
import pytest
import torch

from collab.cbramod_channel_feature import (
    channel_cosine_loss, mean_pool_temporal_patches,
)


def test_mean_pool_keeps_channel_axis_and_averages_only_temporal_patches():
    raw = np.arange(2 * 3 * 4 * 200, dtype=np.float32).reshape(2, 3 * 4 * 200)
    observed = mean_pool_temporal_patches(raw, channels=3)
    expected = raw.reshape(2, 3, 4, 200).mean(axis=2)
    assert observed.shape == (2, 3, 200)
    np.testing.assert_allclose(observed, expected)


def test_one_student_projection_is_compared_with_every_teacher_channel():
    student = torch.tensor([[1.0, 0.0]], requires_grad=True)
    channels = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]])
    loss = channel_cosine_loss(student, channels)
    # The three channel distances are 0, 1, and 2; their average is 1.
    assert float(loss) == pytest.approx(1.0)
    loss.backward()
    assert student.grad is not None
    assert torch.isfinite(student.grad).all()


def test_channel_alignment_rejects_wrong_feature_width():
    with pytest.raises(ValueError, match='expected flattened CBraMod width'):
        mean_pool_temporal_patches(np.zeros((2, 100), dtype=np.float32), channels=3)
