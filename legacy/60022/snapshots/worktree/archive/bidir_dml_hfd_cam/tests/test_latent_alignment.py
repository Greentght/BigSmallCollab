import numpy as np
import pytest
import torch

from collab.latent_alignment import LatentAlignment, position_relation, off_diagonal
from experiments.bidir.audit_input_attention import RawPreprocessor


def maps(widths=(64, 40), positions=(12, 8)):
    return [[torch.randn(3, d, 1, t, requires_grad=True) for _ in range(3)]
            for d, t in zip(widths, positions)]


@pytest.mark.parametrize('method', ['projected_dp', 'position_relation', 'position_attention'])
def test_alignment_own_gradients_and_peer_detachment(method):
    features = maps()
    state = torch.get_rng_state().clone()
    module = LatentAlignment(['ifnet', 'neurogpt'], 3, method)
    assert torch.equal(state, torch.get_rng_state())
    losses, info = module(features)
    assert info['positions'] == 8 and not info['physical_electrode_map']
    for i in range(2):
        g = torch.autograd.grad(losses[i], [features[i][1], features[1-i][1]], retain_graph=True, allow_unused=True)
        assert g[0] is not None and g[0].abs().sum() > 0 and g[1] is None
    if method == 'projected_dp':
        assert all(not value.requires_grad for name, value in module.named_buffers())
        own = module.receivers[0].weight
        initial = own.detach().clone()
        opt = torch.optim.AdamW(module.parameters(), lr=.001)
        sum(losses).backward(); opt.step()
        assert not torch.equal(initial, own)


def test_projection_keeps_electrodes_until_learned_mapping_and_resumes_exactly():
    features = [[torch.randn(2, 200, 3, 4, requires_grad=True)] * 3,
                [torch.randn(2, 64, 1, 1000, requires_grad=True)] * 3]
    a = LatentAlignment(['cbramod', 'ifnet'], 3, 'projected_dp', dimension=16)
    loss, info = a(features)
    assert a.receivers[0].in_channels == 600 and info['positions'] == 4 and info['projected_dimension'] == 16
    b = LatentAlignment(['cbramod', 'ifnet'], 3, 'projected_dp', dimension=16, seed=9)
    b.load_state_dict(a.state_dict())
    for x, y in zip(loss, b(features)[0]):
        torch.testing.assert_close(x, y, rtol=0, atol=0)


def test_position_relations_are_per_trial_and_feature_basis_invariant():
    x = torch.randn(3, 12, 8, dtype=torch.float64)
    rotation = torch.linalg.qr(torch.randn(12, 12, dtype=torch.float64)).Q
    relation = position_relation(x)
    torch.testing.assert_close(relation, position_relation(rotation @ x))
    assert relation.shape == (3, 8, 8) and off_diagonal(relation).shape == (3, 8, 7)
    torch.testing.assert_close(relation, relation.transpose(1, 2))
    assert not torch.equal(relation[0], relation[1])


def test_raw_preprocessing_matrix_adjoint_and_second_derivative():
    torch.manual_seed(666)
    matrix = np.random.default_rng(666).normal(size=(10, 10))
    prep = RawPreprocessor('ifnet', [matrix, matrix * 2])
    raw = torch.randn(2, 3, 10, dtype=torch.float64, requires_grad=True)
    weight = torch.randn(6, 10, dtype=torch.float64, requires_grad=True)
    output = prep(raw)
    objective = (output.double() * weight).sum()
    gradient = torch.autograd.grad(objective, raw, create_graph=True)[0]
    expected = weight[:3] @ torch.tensor(matrix).T + weight[3:] @ torch.tensor(matrix * 2).T
    torch.testing.assert_close(gradient[0], expected, rtol=2e-6, atol=2e-6)
    second = torch.autograd.grad(gradient.square().sum(), weight)[0]
    assert torch.isfinite(second).all() and second.abs().sum() > 0


def test_neurogpt_preprocessor_forward_matches_numpy_and_gradient_finite_difference():
    rng = np.random.default_rng(666)
    raw = rng.normal(size=(2, 3, 1000)).astype(np.float32)
    prep = RawPreprocessor('neurogpt')
    x = torch.tensor(raw, requires_grad=True)
    y = prep(x)
    expected = (raw - raw.mean(-1, keepdims=True, dtype=np.float64).astype(np.float32)) / raw.std(-1, keepdims=True, dtype=np.float64).astype(np.float32)
    np.testing.assert_allclose(y.detach().numpy(), expected, atol=5e-7, rtol=5e-7)
    direction = torch.randn_like(x); weight = torch.randn_like(y)
    g = torch.autograd.grad((y * weight).sum(), x)[0]
    eps = .01
    finite = ((prep(x.detach() + eps * direction) - prep(x.detach() - eps * direction)) * weight).sum() / (2 * eps)
    torch.testing.assert_close((g * direction).sum(), finite, rtol=.002, atol=.002)
