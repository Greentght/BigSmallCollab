"""Check fixed classifier type, optimizer parity and persistent layer LR ratios."""
import copy
import numpy as np
import pytest
import torch
from experiments.finetune.tune_labram_regularization import spec, build_optimizer, apply_lr, choose


class SmallTransformer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cls_token = torch.nn.Parameter(torch.zeros(1, 2))
        self.time_embed = torch.nn.Parameter(torch.zeros(1, 2))
        self.patch_embed = torch.nn.Linear(2, 2)
        self.blocks = torch.nn.ModuleList([torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)])
        self.fc_norm = torch.nn.LayerNorm(2)
        self.head = torch.nn.Linear(2, 2)

    def get_num_layers(self):
        return len(self.blocks)


def test_candidates_keep_classifier_type_and_only_vary_allowed_factors():
    cfg = spec()
    assert cfg['readout'] == 'flatten' and cfg['epochs'] == 20 and cfg['lr'] == .001
    assert len(cfg['candidates']) == 8
    assert cfg['candidates']['baseline'] == dict(dropout_rate=.5, weight_decay=.01, batch_size=16, layer_decay=1.)
    for candidate in cfg['candidates'].values():
        assert set(candidate) == {'dropout_rate','weight_decay','batch_size','layer_decay'}


def test_layer_decay_applies_and_survives_schedule_update():
    model = SmallTransformer()
    optimizer = build_optimizer(model, .001, .01, .75)
    rates = {id(p): group['lr'] for group in optimizer.param_groups for p in group['params']}
    assert rates[id(model.patch_embed.weight)] < rates[id(model.blocks[0].weight)] < rates[id(model.blocks[1].weight)] < rates[id(model.head.weight)]
    assert rates[id(model.time_embed)] == rates[id(model.patch_embed.weight)]
    apply_lr(optimizer, .0001)
    for group in optimizer.param_groups:
        assert group['lr'] == pytest.approx(.0001 * group['lr_scale'])
    assert sum(len(g['params']) for g in optimizer.param_groups) == len(list(model.parameters()))


def test_no_layer_decay_matches_baseline_adamw_including_norm_and_bias():
    model = SmallTransformer()
    other = copy.deepcopy(model)
    grouped = build_optimizer(model, .001, .01, 1.)
    plain = torch.optim.AdamW(other.parameters(), lr=.001, weight_decay=.01, eps=1e-8)
    for a, b in zip(model.parameters(), other.parameters()):
        a.grad = torch.ones_like(a)
        b.grad = torch.ones_like(b)
    grouped.step()
    plain.step()
    for a, b in zip(model.parameters(), other.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_selection_uses_final_validation_accuracy_only_then_loss():
    def rec(accuracy, loss, early, test):
        return dict(accuracy_pct=test, history=[dict(validation_accuracy_pct=early, validation_loss=.01),
                                               dict(validation_accuracy_pct=accuracy, validation_loss=loss)])
    results = {'a': [rec(60, .6, 100, 100), rec(40, .6, 100, 100)],
               'b': [rec(70, 1., 0, 0), rec(50, 1., 0, 0)]}
    assert choose(results)['candidate'] == 'b'
    results['b'][0]['history'][-1]['validation_loss'] = np.nan
    with pytest.raises(ValueError):
        choose(results)
