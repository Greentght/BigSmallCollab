"""Reproducibility and data-boundary checks for temporal CAM supervision."""
from pathlib import Path
import tempfile
import unittest
import torch
from torch import nn
from torch.nn import functional as F

from collab.temporal_cam import TemporalCAM, temporal_features
from experiments.bidir import fixed_fewshot as fixed
from experiments.bidir import cam_ce_protocol as protocol


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv1d(3, 4, 3, padding=1)
        self.stem.out_planes = 4
        self.fc = nn.Linear(4, 2)

    def forward(self, value):
        return self.fc(self.stem(value).mean(-1))


class CAMFixedChecks(unittest.TestCase):
    def test_auxiliary_initialization_preserves_backbone_rng(self):
        device = torch.device('cpu')
        with fixed.initialization_rng(666, device):
            model = TinyModel()
        before = torch.get_rng_state().clone()
        weights = fixed.state_hash(model)
        with fixed.initialization_rng(910673, device):
            cam = TemporalCAM(model, 'ifnet', 2)
        assert torch.equal(before, torch.get_rng_state())
        assert weights == fixed.state_hash(model)
        cam.close()


    def test_cam_is_trial_local_and_updates_only_its_own_model(self):
        own, peer = TinyModel(), TinyModel()
        cam = TemporalCAM(own, 'ifnet', 2)
        x = torch.randn(2, 3, 1000)
        own(x)
        logits, maps = cam.take(2)
        own(x[:1])
        one, one_map = cam.take(1)
        assert logits.shape == (2, 2)
        assert maps.shape == (2, 2, 1000)
        torch.testing.assert_close(logits[:1], one)
        torch.testing.assert_close(maps[:1], one_map)
        F.cross_entropy(logits, torch.tensor([0, 1])).backward()
        assert own.stem.weight.grad.abs().sum() > 0
        assert cam.readout.weight.grad.abs().sum() > 0
        assert all(p.grad is None for p in peer.parameters())
        with self.assertRaisesRegex(ValueError, 'current forward'):
            cam.take(2)
        cam.close()


    def test_neurogpt_maps_preserve_trial_chunk_boundaries(self):
        tokens = torch.arange(4 * 3 * 40).reshape(4, 3, 40).float()
        values = temporal_features(tokens, 'neurogpt', batch=2)
        assert values.shape == (2, 40, 6)
        torch.testing.assert_close(values[0], tokens[:2].reshape(6, 40).T)
        torch.testing.assert_close(values[1], tokens[2:].reshape(6, 40).T)


    def test_model_dropout_stream_is_independent_of_peer_and_resumable(self):
        device = torch.device('cpu')
        own = fixed.ModelRNG(41676, device)
        peer = fixed.ModelRNG(777, device)
        drop = nn.Dropout(.5)
        x = torch.ones(5, 8)
        with own.use(): first = drop(x)
        saved = own.save()
        with peer.use(): drop(x)
        with own.use(): second = drop(x)
        clone = fixed.ModelRNG(41676, device)
        with clone.use(): expected_first = drop(x)
        clone.load(saved)
        with clone.use(): expected_second = drop(x)
        assert torch.equal(first, expected_first)
        assert torch.equal(second, expected_second)


    def test_parameter_yaml_rejects_duplicate_entries_and_result_fields(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        path = Path(temporary.name) / 'parameters.yaml'
        path.write_text('BNCI2014004:\n  pair: {lr: 0.001}\n  pair: {lr: 0.01}\n')
        with self.assertRaisesRegex(ValueError, 'Duplicate YAML'):
            fixed.parameter_yaml(path)
        path.write_text('BNCI2014004:\n  pair: {accuracy: 99.0}\n')
        with self.assertRaisesRegex(ValueError, 'Parameter YAML'):
            fixed.parameter_yaml(path)


    def test_cam_recipes_have_one_complete_entry_and_do_not_inherit_dml(self):
        document = protocol.load_parameters()
        for pair, dataset, _ in protocol.CASES:
            p = document[dataset][protocol.label(pair)]
            assert p['epochs'] == 100
            assert p['student']['batch_size'] == 8
            assert p['cam']['teacher_ce_weight'] == p['cam']['student_ce_weight'] == 1.
            assert not any(k in p for k in ('base_recipe', 'base_method', 'kl_weight', 'at_weight'))
