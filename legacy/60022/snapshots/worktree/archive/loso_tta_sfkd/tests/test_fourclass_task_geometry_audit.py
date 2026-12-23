import unittest
import numpy as np

from diagnostics.fourclass_task_geometry_audit import (
    apply_compact_rotation,
    centered_class_vectors,
    evaluate_geometry,
    orthogonal_procrustes_align,
    pairwise_angles_deg,
)


class TestFourClassTaskGeometryAudit(unittest.TestCase):
    def test_centering_zero_sum(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(9 * 40, 32))
        s = np.repeat(np.arange(9), 40)
        y = np.tile(np.repeat(np.arange(4), 10), 9)
        _, T, _, _ = centered_class_vectors(X, y, s, num_classes=4)
        self.assertTrue(np.allclose(T.sum(axis=1), 0.0, atol=1e-10))

    def test_procrustes_exact_recovery_and_wrong_perm_discrimination(self):
        rng = np.random.default_rng(42)
        D = 64
        base = np.zeros((4, D))
        base[0, 0] = 2.0
        base[1, 0] = -1.8
        base[1, 1] = 0.4
        base[2, 2] = 1.5
        base[2, 0] = 0.2
        base[3] = -(base[0] + base[1] + base[2])
        xs, ys, ss = [], [], []
        for u in range(6):
            Q, _ = np.linalg.qr(rng.normal(size=(D, D)))
            shift = rng.normal(scale=10.0, size=(1, D))
            rot_centers = base @ Q + shift
            for c in range(4):
                trials = rot_centers[c:c + 1] + rng.normal(scale=0.02, size=(20, D))
                xs.append(trials)
                ys.append(np.full(20, c))
                ss.append(np.full(20, u))
        X = np.vstack(xs)
        y = np.concatenate(ys)
        s = np.concatenate(ss)

        g = evaluate_geometry(X, y, s, seed=666)
        self.assertLess(g["shape_angle_mae_deg"], 2.0)
        self.assertGreater(g["shape_angle_corr"], 0.98)
        self.assertLess(g["procrustes_correct_angle_deg"], 2.0)
        self.assertGreater(g["procrustes_wrong_perm_mean_deg"], 15.0)
        self.assertLess(g["procrustes_correct_rank_mean"], 2.0)

        U0 = base / np.linalg.norm(base, axis=1, keepdims=True)
        Q_rand, _ = np.linalg.qr(rng.normal(size=(D, D)))
        U1 = U0 @ Q_rand
        res = orthogonal_procrustes_align(U1, U0)
        U1_aligned = apply_compact_rotation(U1, res["Q"], res["Rq"])
        self.assertTrue(np.allclose(U1_aligned, U0, atol=1e-10))
        ang0, _ = pairwise_angles_deg(U0)
        ang1, _ = pairwise_angles_deg(U1_aligned)
        self.assertTrue(np.allclose(ang0, ang1, atol=1e-8))


if __name__ == "__main__":
    unittest.main()
