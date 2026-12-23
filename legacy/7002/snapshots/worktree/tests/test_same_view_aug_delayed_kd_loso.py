import numpy as np
import pytest
import torch
from torch import nn

from collab.sample_utility import student_loss
from collab.same_view_augmentation import (array_uid_sha256,
                                           augment_batch_by_uid,
                                           augmentation_seed,
                                           relative_std_gaussian_noise)


def test_alpha_zero_is_identity_without_mutating_input():
    x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    original = x.copy()
    augmented, noise = relative_std_gaussian_noise(x, alpha=0.0, seed=44)
    assert augmented is not x
    assert np.array_equal(augmented, x)
    assert np.count_nonzero(noise) == 0
    assert np.array_equal(x, original)


def test_keyed_views_reproduce_and_change_with_uid_or_visit():
    x = np.arange(48, dtype=np.float32).reshape(2, 3, 8)
    uids = np.asarray([[0, 100], [1, 200]], dtype=np.int64)
    augmented_a, _ = augment_batch_by_uid(x, uids, [0, 0], outer_fold=2, epoch=11)
    augmented_b, _ = augment_batch_by_uid(x, uids, [0, 0], outer_fold=2, epoch=11)
    augmented_c, _ = augment_batch_by_uid(x, uids, [0, 1], outer_fold=2, epoch=11)
    assert np.array_equal(augmented_a, augmented_b)
    assert not np.array_equal(augmented_a[1], augmented_c[1])
    assert augmentation_seed(dataset='D', session='S', outer_fold=0,
                             seed=666, epoch=11, sample_uid=[0, 1],
                             occurrence=0) != augmentation_seed(
                                 dataset='D', session='S', outer_fold=0,
                                 seed=666, epoch=12, sample_uid=[0, 1],
                                 occurrence=0)


def test_zero_variance_and_padding_channels_remain_unchanged():
    x = np.ones((2, 4, 32), dtype=np.float32)
    t = np.linspace(-1, 1, 32, dtype=np.float32)
    x[0, 0] = t
    x[0, 1] = 2 * t
    valid = np.asarray([True, True, True, False])
    augmented, noise = relative_std_gaussian_noise(
        x, alpha=0.05, seed=9, valid_channel_mask=valid)
    assert np.array_equal(augmented[:, 2], x[:, 2])
    assert np.array_equal(augmented[:, 3], x[:, 3])
    assert np.count_nonzero(noise[:, 2:]) == 0
    assert not np.array_equal(augmented[0, :2], x[0, :2])


def test_augmentation_does_not_advance_global_rngs_and_hashes_same_view():
    x = np.random.default_rng(7).normal(size=(2, 3, 20)).astype(np.float32)
    uids = np.asarray([[2, 5], [3, 9]], dtype=np.int64)
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state().clone()
    a, _ = augment_batch_by_uid(x, uids, [0, 0], outer_fold=1, epoch=11)
    b, _ = augment_batch_by_uid(x, uids, [0, 0], outer_fold=1, epoch=11)
    assert np.random.get_state()[2:] == np_state[2:]
    assert torch.equal(torch.get_rng_state(), torch_state)
    assert array_uid_sha256(uids, [a]) == array_uid_sha256(uids, [b])


def test_ce_remains_unmasked_when_kd_is_off():
    labels = torch.tensor([0, 1, 0])
    teacher = torch.tensor([[2.0, 0.0], [0.0, 2.0], [2.0, 0.0]])
    logits = torch.zeros((3, 2), requires_grad=True)
    loss, parts = student_loss(logits, labels, teacher, torch.zeros(3),
                               lam_kd=0.5, temperature=2.0)
    assert parts['ce'].item() == pytest.approx(np.log(2.0))
    assert parts['kd'].item() == pytest.approx(0.0)
    loss.backward()
    assert torch.count_nonzero(logits.grad).item() == 6


def test_teacher_eval_forward_does_not_change_batchnorm_or_create_gradients():
    teacher = nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4), nn.Linear(4, 2))
    teacher.train()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    teacher.eval()
    buffers = {name: value.clone() for name, value in teacher.named_buffers()}
    x = torch.randn(5, 3, requires_grad=True)
    with torch.no_grad():
        logits = teacher(x)
    assert not logits.requires_grad
    assert all(parameter.grad is None for parameter in teacher.parameters())
    assert all(torch.equal(value, buffers[name])
               for name, value in teacher.named_buffers())


def test_train_fitted_teacher_ea_matches_canonical_mirepnet_preprocessing():
    from experiments.distill.run_same_view_aug_delayed_kd_loso import TeacherInputTransform
    from experiments.finetune import run_loso_five_datasets as canonical
    from models import get_adapter

    rng = np.random.default_rng(15)
    x = rng.normal(size=(8, 3, 1000)).astype(np.float32)
    subjects = np.repeat([1, 4], 4)
    adapter = get_adapter('mirepnet', device='cpu', dataset_name='BNCI2014004',
                          in_channels=3, samples=1000, skip_preprocess=True)
    transform = TeacherInputTransform(adapter, x, subjects)
    actual = transform.transform_array(x, subjects)
    expected = canonical._prepare_mirepnet(x, subjects, adapter)
    assert actual.shape == expected.shape == (8, 45, 1000)
    assert np.allclose(actual, expected, atol=2e-6, rtol=2e-6)


def test_bad_shapes_and_nonfinite_inputs_are_rejected():
    with pytest.raises(ValueError, match='shape'):
        relative_std_gaussian_noise(np.ones((2, 3, 4, 5), dtype=np.float32))
    broken = np.ones((2, 10), dtype=np.float32)
    broken[0, 0] = np.nan
    with pytest.raises(ValueError, match='NaN or Inf'):
        relative_std_gaussian_noise(broken)
