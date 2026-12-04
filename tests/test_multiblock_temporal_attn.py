"""Unit tests for Multi-Block Temporal Attention Transfer (MBTA)."""
from __future__ import annotations

import unittest

import torch

from collab.multiblock_temporal_attn import (
    MultiBlockTemporalAttentionLoss,
    StudentTemporalAttentionAdapter,
    StudentTemporalCapture,
    TeacherBlockCapture,
    aggregate_teacher_attention,
    off_diagonal_attention,
)
from experiments.bidir import fixed_fewshot as f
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


class MultiBlockTemporalAttentionTests(unittest.TestCase):
    def test_all_nine_pairs_shapes_detach_and_student_grad(self):
        teachers = [('cbramod', 4), ('mirepnet', 61), ('neurogpt', 54)]
        students = [('ifnet', 8), ('eegnet', 31), ('adfcnn', 31)]
        for teacher_name, expected_t in teachers:
            for student_name, expected_student_t in students:
                with self.subTest(teacher=teacher_name, student=student_name):
                    torch.manual_seed(0)
                    batch = 4
                    teacher = _build_teacher(teacher_name).eval()
                    student = _build_student(student_name).train()

                    t_cap = TeacherBlockCapture(teacher, teacher_name)
                    s_cap = StudentTemporalCapture(student, student_name)
                    criterion = MultiBlockTemporalAttentionLoss(student_mode='affinity_kl', temperature=0.5)
                    try:
                        _ = teacher(_teacher_input(teacher_name, batch))
                        _ = student(torch.randn(batch, 22, 1000))
                        t_blocks = t_cap.take(batch)
                        s_feat = s_cap.take(batch)

                        for blk in t_blocks:
                            self.assertEqual(blk.shape[0], batch)
                            self.assertEqual(blk.shape[2], expected_t)
                        self.assertEqual(s_feat.shape[:3], (batch, 1, expected_student_t))

                        loss, diag = criterion(t_blocks, s_feat, detach_teacher=True)
                        self.assertTrue(bool(torch.isfinite(loss)))
                        self.assertGreaterEqual(float(loss.item()), 0.0)
                        self.assertEqual(diag['matched_time_steps'], min(expected_t, expected_student_t))
                        self.assertIsNotNone(diag['sample_shuffled_loss'])
                        self.assertIsNotNone(diag['time_shifted_loss'])

                        teacher.zero_grad(set_to_none=True)
                        student.zero_grad(set_to_none=True)
                        loss.backward()

                        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
                        student_grads = [
                            p.grad.abs().sum().item() for p in student.parameters() if p.grad is not None
                        ]
                        self.assertTrue(student_grads and sum(student_grads) > 0.0)
                    finally:
                        t_cap.close()
                        s_cap.close()

    def test_off_diagonal_attention_properties(self):
        sim = torch.randn(3, 8, 8)
        prob = off_diagonal_attention(sim, temperature=0.5, log_prob=False)
        log_p = off_diagonal_attention(sim, temperature=0.5, log_prob=True)
        eye = torch.eye(8, dtype=torch.bool).unsqueeze(0).expand(3, -1, -1)
        self.assertTrue(torch.allclose(prob[eye], torch.zeros_like(prob[eye])))
        self.assertTrue(torch.allclose(log_p[eye], torch.zeros_like(log_p[eye])))
        self.assertTrue(torch.allclose(prob.sum(dim=-1), torch.ones(3, 8), atol=1e-5))
        self.assertTrue(bool(torch.isfinite(log_p).all()))

    def test_cbramod_per_channel_affinity_avoids_opposite_sign_cancellation(self):
        torch.manual_seed(7)
        base = torch.randn(2, 1, 4, 16)
        blocks = [torch.cat([base, -base], dim=1)]
        attn, raw = aggregate_teacher_attention(blocks, target_steps=4, temperature=0.5)
        self.assertTrue(bool(torch.isfinite(attn).all()))
        self.assertFalse(torch.allclose(raw, torch.zeros_like(raw)))

    def test_ifnet_negative_log_power_does_not_invert_affinity(self):
        torch.manual_seed(11)
        v = torch.randn(2, 1, 1, 64)
        s = torch.cat([-5.0 + v, -5.0 + v, -5.0 - v, -5.0 - v], dim=2)
        attn, raw = aggregate_teacher_attention([s], target_steps=4, temperature=0.5, center_time=True)
        self.assertGreater(float(raw[:, 0, 1].mean()), float(raw[:, 0, 2].mean()))
        self.assertGreater(float(attn[:, 0, 1].mean()), float(attn[:, 0, 2].mean()))

    def test_proj_qk_kl_and_explicit_attn_zero_init_parity(self):
        torch.manual_seed(3)
        t_blocks = [torch.randn(4, 1, 8, 40) for _ in range(3)]
        s_feat = torch.randn(4, 1, 8, 64, requires_grad=True)

        state_before = torch.random.get_rng_state()
        proj_loss_fn = MultiBlockTemporalAttentionLoss(
            student_dim=64, student_mode='proj_qk_kl', proj_dim=32, temperature=0.5, seed=12345
        )
        self.assertTrue(torch.equal(state_before, torch.random.get_rng_state()))
        loss, diag = proj_loss_fn(t_blocks, s_feat)
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertEqual(diag['matched_time_steps'], 8)
        loss.backward()
        self.assertIsNotNone(s_feat.grad)
        self.assertGreater(float(s_feat.grad.abs().sum()), 0.0)

        tokens = torch.randn(4, 8, 64, requires_grad=True)
        adapter = StudentTemporalAttentionAdapter(feature_dim=64, proj_dim=32, temperature=0.5, seed=99)
        out, affinity = adapter(tokens)
        self.assertTrue(torch.equal(out, tokens))
        explicit_loss_fn = MultiBlockTemporalAttentionLoss(student_mode='explicit_attn', temperature=0.5)
        loss_e, _ = explicit_loss_fn(t_blocks, tokens.unsqueeze(1), explicit_affinity=affinity)
        self.assertTrue(bool(torch.isfinite(loss_e)))
        loss_e.backward()
        self.assertIsNotNone(adapter.q_proj.weight.grad)
        self.assertGreater(float(adapter.q_proj.weight.grad.abs().sum()), 0.0)

    def test_saliency_1d_mode(self):
        torch.manual_seed(5)
        t_blocks = [torch.randn(4, 22, 4, 32) for _ in range(2)]
        s_feat = torch.randn(4, 1, 8, 64, requires_grad=True)
        loss_fn = MultiBlockTemporalAttentionLoss(
            student_mode='affinity_kl', attention_type='saliency_1d', temperature=0.5
        )
        loss, diag = loss_fn(t_blocks, s_feat)
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertEqual(diag['matched_time_steps'], 4)
        loss.backward()
        self.assertIsNotNone(s_feat.grad)
        self.assertGreater(float(s_feat.grad.abs().sum()), 0.0)

    def test_method_parameter_yaml_is_valid(self):
        cfg = f.parameter_yaml(f.ROOT / 'configs/methods/multiblock_temporal_attn.yaml')
        self.assertEqual(cfg['method'], 'mbta_t2s')
        self.assertEqual(cfg['module']['direction'], 'teacher_to_student')
        self.assertEqual(cfg['module']['student_mode'], 'affinity_kl')
        self.assertEqual(len(cfg['cases']), 5)


if __name__ == '__main__':
    unittest.main()
