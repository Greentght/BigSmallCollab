import pytest
import torch
import numpy as np
from dataclasses import dataclass

from collab.cross_mcc import cross_mcc
from experiments.distill.mirepnet_t2s_data import ensure_uid_alignment


@dataclass
class TrialView:
    x: np.ndarray
    y: np.ndarray
    subjects: np.ndarray
    trial_uid: np.ndarray
    sample_uid: np.ndarray
    class_mapping: dict
    source_manifest_sha256: str
    identity: dict


def test_cross_mcc_agreement_disagreement_and_batch_permutation():
    probabilities = torch.tensor([[0.99, 0.01], [0.01, 0.99]])
    logits = 2.0 * probabilities.log()
    agreement, _ = cross_mcc(logits, logits)
    disagreement, _ = cross_mcc(logits, logits.flip(1))
    permuted, _ = cross_mcc(logits.flip(0), logits.flip(0))

    assert agreement.item() == pytest.approx(0.0198, abs=1e-6)
    assert disagreement.item() == pytest.approx(0.9802, abs=1e-6)
    assert agreement < disagreement
    torch.testing.assert_close(agreement, permuted)


def test_each_direction_stops_peer_gradient():
    big = torch.tensor([[1.5, -0.2], [-0.7, 0.8]], requires_grad=True)
    small = torch.tensor([[0.2, 0.4], [-0.4, 1.0]], requires_grad=True)
    big_loss, _ = cross_mcc(big, small)
    small_loss, _ = cross_mcc(small, big)

    big_grads = torch.autograd.grad(big_loss, (big, small), allow_unused=True)
    small_grads = torch.autograd.grad(small_loss, (big, small), allow_unused=True)
    assert big_grads[0] is not None and big_grads[0].abs().sum() > 0
    assert big_grads[1] is None
    assert small_grads[0] is None
    assert small_grads[1] is not None and small_grads[1].abs().sum() > 0


def test_matches_weighted_confusion_definition():
    own = torch.tensor([[1.3, -0.7], [0.1, 0.8], [0.2, -0.3]])
    peer = torch.tensor([[2.0, -1.5], [-0.2, 0.9], [0.0, 0.0]])
    actual, diagnostics = cross_mcc(own, peer)
    own_prob = torch.softmax(own / 2, dim=1)
    peer_prob = torch.softmax(peer / 2, dim=1)
    entropy = -(peer_prob * peer_prob.log()).sum(dim=1)
    weights = 1 + torch.exp(-entropy)
    confusion = peer_prob.T @ (weights[:, None] * own_prob)
    normalized = confusion / confusion.sum(dim=1, keepdim=True)
    expected = (normalized[0, 1] + normalized[1, 0]) / 2
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(diagnostics['normalized_confusion'], normalized)


def test_log_domain_preserves_rare_class_and_finite_loss():
    peer = torch.tensor([[1000.0, -1000.0], [999.0, -999.0]])
    own = torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)
    loss, diagnostics = cross_mcc(own, peer)
    assert torch.isfinite(loss)
    torch.testing.assert_close(diagnostics['normalized_confusion'].sum(dim=1), torch.ones(2))
    loss.backward()
    assert torch.isfinite(own.grad).all()


def test_invalid_shapes_and_temperature_are_rejected():
    logits = torch.ones(2, 2)
    with pytest.raises(ValueError):
        cross_mcc(logits, logits[:1])
    with pytest.raises(ValueError):
        cross_mcc(logits, logits, temperature=0)


def test_trial_uid_alignment_reorders_and_rejects_bad_pairing():
    first = TrialView(np.array([[10], [20]]), np.array([0, 1]), np.array([0, 0]),
                      np.array(['a', 'b']), np.array([[0, 0], [0, 1]]),
                      {'left_hand': 0, 'right_hand': 1}, 'source', {})
    second = TrialView(first.x[::-1], first.y[::-1], first.subjects[::-1],
                       first.trial_uid[::-1], first.sample_uid[::-1],
                       first.class_mapping, 'source', {})
    aligned, _ = ensure_uid_alignment(first, second)
    np.testing.assert_array_equal(aligned.trial_uid, second.trial_uid)
    np.testing.assert_array_equal(aligned.y, second.y)
    second.y = second.y[::-1]
    with pytest.raises(ValueError, match='differ after physical UID alignment'):
        ensure_uid_alignment(first, second)
    second.trial_uid = np.array(['b', 'b'])
    with pytest.raises(ValueError, match='duplicated'):
        ensure_uid_alignment(first, second)
