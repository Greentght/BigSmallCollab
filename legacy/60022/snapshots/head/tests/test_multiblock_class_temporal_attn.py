"""Unit tests for Multi-Block Class-Specific Temporal Attention Transfer (MB-CTA)."""
from __future__ import annotations

import unittest
import copy

import torch

from collab.multiblock_class_temporal_attn import (
    DetachedMultiBlockCAMProbes,
    MultiBlockClassTemporalAttentionLoss,
    NativeStudentLogitCAM,
)
from experiments.bidir.run_multiblock_class_temporal_attn import (
    argument_parser, build_student_attention, take_student_attention, student_objective,
)
from collab.temporal_cam import TemporalCAM
from experiments.bidir.fixed_fewshot import initialization_rng
from models.adfcnn.adfcnn import ADFCNN_Net
from models.cbramod.cbramod import CBraMod
from models.eegnet.residual_eegnet import ResidualEEGNet
from models.ifnet.ifnet import IFNet
from models.mirepnet.mlm import mlm_mask
from models.neurogpt.neurogpt import NeuroGPTClassifier


class _CBraModWrapper(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = CBraMod(
            in_dim=200, out_dim=200, d_model=200, dim_feedforward=200, seq_len=4, n_layer=12, nhead=4
        )

    def forward(self, x):
        return self.backbone(x)


def _build_teacher(name: str):
    if name == 'cbramod':
        return _CBraModWrapper()
    if name == 'mirepnet':
        return mlm_mask(emb_size=128, depth=6, n_classes=2, pretrain=None, pretrainmode=False)
    if name == 'neurogpt':
        return NeuroGPTClassifier(num_classes=2, input_channels=22)
    raise ValueError(name)


def _teacher_input(name: str, batch: int):
    if name == 'cbramod':
        return torch.randn(batch, 22, 4, 200)
    if name == 'mirepnet':
        return torch.randn(batch, 45, 1000)
    if name == 'neurogpt':
        return torch.randn(batch, 22, 1000)
    raise ValueError(name)


def _build_student(name: str):
    if name == 'ifnet':
        return IFNet(in_channels=22, samples=1000, num_classes=2)
    if name == 'eegnet':
        return ResidualEEGNet(in_channels=22, samples=1000, num_classes=2)
    if name == 'adfcnn':
        return ADFCNN_Net(in_channels=22, samples=1000, num_classes=2)
    raise ValueError(name)


class MultiBlockClassTemporalAttentionTests(unittest.TestCase):
    def test_cli_defaults_and_exact_cam_options(self):
        required = ['--pair', 'cbramod_ifnet', '--dataset', 'BNCI2014001', '--subject', '0']
        default = argument_parser().parse_args(required)
        self.assertEqual((default.student_mode, default.cam_weight, default.cam_head_seed_offset),
                         ('native_logit_cam', .5, 520009))
        explicit = argument_parser().parse_args(required + [
            '--student-mode', 'native_logit_cam_with_cam', '--cam-weight', '1.0',
            '--cam-head-seed-offset', '910007'])
        self.assertEqual((explicit.cam_weight, explicit.cam_head_seed_offset), (1., 910007))

    def test_zero_transfer_matches_cam_only_update_in_both_modes(self):
        protocol = {'model_seed_offsets': {'ifnet': 19}}
        device = torch.device('cpu')
        torch.manual_seed(17)
        original = _build_student('ifnet').eval()
        x, y = torch.randn(4, 22, 1000), torch.tensor([0, 1, 0, 1])
        states = []
        for mode in ('student_cam_head', 'native_logit_cam_with_cam'):
            model = copy.deepcopy(original)
            before = torch.get_rng_state().clone()
            native, cam = build_student_attention(model, 'ifnet', 2, 666, device, protocol, mode, 910007)
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
            with initialization_rng(666 + 910007 + 19, device):
                reference = TemporalCAM(original, 'ifnet', 2)
            try:
                for key, value in reference.state_dict().items():
                    self.assertTrue(torch.equal(value, cam.state_dict()[key]))
                opt = torch.optim.AdamW(list(model.parameters()) + list(cam.parameters()), lr=.001, weight_decay=.01)
                logits = model(x)
                cam_logits, maps = take_student_attention(native, cam, len(y))
                if native is not None:
                    self.assertTrue(torch.allclose(maps.mean(-1) + model.fc.bias, logits, atol=1e-4))
                else:
                    self.assertTrue(torch.equal(maps.mean(-1), cam_logits))
                main, cam_ce = torch.nn.functional.cross_entropy(logits, y), torch.nn.functional.cross_entropy(cam_logits, y)
                auxiliary = MultiBlockClassTemporalAttentionLoss()([torch.randn(4, 2, 4)], maps, y)[0]
                expected = main + cam_ce
                loss = student_objective(main, cam_ce, 1., auxiliary, 0.)
                self.assertTrue(torch.equal(expected, loss))
                loss.backward()
                self.assertIsNotNone(cam.readout.weight.grad)
                torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(cam.parameters()), 1.)
                opt.step()
                states.append({**model.state_dict(), **{'cam.' + k: v for k, v in cam.state_dict().items()}})
            finally:
                reference.close(); cam.close()
                if native is not None: native.close()
        for key in states[0]:
            self.assertTrue(torch.equal(states[0][key], states[1][key]), key)

    def test_native_with_cam_routes_transfer_to_fc_and_aux_ce_to_cam(self):
        model = _build_student('ifnet').eval()
        native, cam = build_student_attention(model, 'ifnet', 2, 666, torch.device('cpu'),
                                              {'model_seed_offsets': {'ifnet': 0}},
                                              'native_logit_cam_with_cam', 910007)
        try:
            model(torch.randn(4, 22, 1000))
            logits, maps = take_student_attention(native, cam, 4)
            loss, _ = MultiBlockClassTemporalAttentionLoss()([torch.randn(4, 2, 4)], maps)
            fc_grad, cam_grad = torch.autograd.grad(loss, [model.fc.weight, cam.readout.weight],
                                                   retain_graph=True, allow_unused=True)
            self.assertGreater(float(fc_grad.abs().sum()), 0.)
            self.assertIsNone(cam_grad)
            cam_ce = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 0, 1]))
            self.assertGreater(float(torch.autograd.grad(cam_ce, cam.readout.weight)[0].abs().sum()), 0.)
        finally:
            native.close(); cam.close()

    def test_native_student_logit_cam_exact_eval_decomposition(self):
        torch.manual_seed(0)
        for name in ('ifnet', 'eegnet'):
            with self.subTest(student=name):
                model = _build_student(name).eval()
                cap = NativeStudentLogitCAM(model, name)
                try:
                    x = torch.randn(4, 22, 1000)
                    logits = model(x)
                    maps = cap.take_class_maps(4)  # [B, K, T] mean-scaled
                    bias = model.fc.bias if name == 'ifnet' else model.fc1.bias
                    reconstructed = maps.mean(dim=-1) + bias.unsqueeze(0)
                    self.assertTrue(torch.allclose(reconstructed, logits, atol=1e-4))
                finally:
                    cap.close()

    def test_all_nine_pairs_detached_teacher_and_student_grad(self):
        teachers = [('cbramod', 4), ('mirepnet', 61), ('neurogpt', 54)]
        students = [('ifnet', 8), ('eegnet', 31), ('adfcnn', 31)]
        for t_name, expected_t in teachers:
            for s_name, expected_s in students:
                with self.subTest(teacher=t_name, student=s_name):
                    torch.manual_seed(1)
                    batch = 4
                    teacher = _build_teacher(t_name).train()
                    student = _build_student(s_name).train()
                    probes = DetachedMultiBlockCAMProbes(
                        teacher, t_name, num_classes=2, in_channels=22, seed=42
                    )
                    s_cap = NativeStudentLogitCAM(student, s_name)
                    crit = MultiBlockClassTemporalAttentionLoss(temperature=1.0)
                    try:
                        _ = teacher(_teacher_input(t_name, batch))
                        _ = student(torch.randn(batch, 22, 1000))
                        labels = torch.tensor([0, 1, 0, 1])

                        p_logits, t_maps = probes.take_detached_maps(batch)
                        self.assertTrue(all(m.shape == (batch, 2, expected_t) for m in t_maps))
                        p_loss, p_accs = probes.probe_loss(p_logits, labels)
                        self.assertEqual(len(p_accs), len(t_maps))

                        # Probe backward must NOT touch teacher backbone!
                        teacher.zero_grad(set_to_none=True)
                        probes.zero_grad(set_to_none=True)
                        p_loss.backward()
                        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
                        self.assertGreater(
                            sum(p.grad.abs().sum().item() for p in probes.parameters() if p.grad is not None), 0.0
                        )

                        # Student MB-CTA backward updates student (both backbone & classifier) and NOT teacher.
                        s_maps = s_cap.take_class_maps(batch)
                        self.assertEqual(s_maps.shape, (batch, 2, expected_s))
                        loss, diag = crit(t_maps, s_maps, labels=labels)
                        self.assertTrue(bool(torch.isfinite(loss)))
                        self.assertEqual(diag['matched_time_steps'], min(expected_t, expected_s))

                        teacher.zero_grad(set_to_none=True)
                        student.zero_grad(set_to_none=True)
                        loss.backward()
                        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
                        self.assertGreater(
                            sum(p.grad.abs().sum().item() for p in student.parameters() if p.grad is not None), 0.0
                        )
                    finally:
                        probes.close()
                        s_cap.close()


if __name__ == '__main__':
    unittest.main()
