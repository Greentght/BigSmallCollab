import unittest

import torch

from collab.cross_domain_features import AttentionDirection
from experiments.bidir.run_standalone_modules import kl
from experiments.bidir.ce_rng_replay import ReferenceStream
from experiments.bidir import standalone_modules_protocol as p


class StandaloneChecks(unittest.TestCase):
    def test_prediction_transfer_is_receiving_side_only(self):
        own = torch.tensor([[1., -1.], [-.4, .9]], requires_grad=True)
        peer = torch.tensor([[-.1, .3], [.2, -.5]], requires_grad=True)
        loss = kl(own, peer, 2.)
        receiving, target = torch.autograd.grad(loss, [own, peer], allow_unused=True)
        self.assertGreater(float(receiving.abs().sum()), 0.)
        self.assertIsNone(target)

    def test_attention_transfer_is_receiving_side_only(self):
        own = [torch.randn(2, 3, 1, 9, requires_grad=True) for _ in range(3)]
        peer = [torch.randn(2, 5, 1, 4, requires_grad=True) for _ in range(3)]
        loss, stats = AttentionDirection()(own, peer)
        gradients = torch.autograd.grad(loss, own + peer, allow_unused=True)
        self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients[:3]))
        self.assertTrue(all(g is None for g in gradients[3:]))
        self.assertEqual(tuple(stats['layer_mse'].shape), (3,))

    def test_reference_rng_rejects_changed_batch_schedule(self):
        stream = ReferenceStream(666, torch.device('cuda:0'), torch.get_rng_state(), 0,
                                 {'16': [16, 4], '2': [4, 4]}, 1, 34, 16)
        with self.assertRaisesRegex(ValueError, 'native batch schedule changed'):
            with stream.use(8): pass

    def test_four_modules_copy_current_CE_settings(self):
        params, ce = p.settings(), p.f.parameter_yaml(p.CE_PARAMETERS)
        for pair, dataset, _ in p.CASES:
            methods = params[dataset][p.label(pair)]
            self.assertEqual(set(methods), set(p.METHODS))
            for entry in methods.values():
                for role, model in zip(('teacher', 'student'), pair.split('_')):
                    expected = ce[dataset][p.f.NAMES[model]]
                    for key, value in entry[role].items(): self.assertEqual(value, expected[key])


if __name__ == '__main__': unittest.main()
