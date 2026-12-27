"""Plan-only checks for the final 15001 KD controls. No data or training."""
import unittest

from experiments import kd3_final as kd
from experiments import runtime


class KD3FinalPlans(unittest.TestCase):
    def test_all_pairs_methods_and_seeds(self):
        for teacher in kd.TEACHERS:
            for student in kd.STUDENTS:
                seeds = (0, 1, 2) if student == "eegnet" else (666, 667, 668)
                for seed in seeds:
                    for method in kd.METHODS:
                        with self.subTest(teacher=teacher, student=student, seed=seed, method=method):
                            p = kd.plan(method, kd.DATASET, teacher + "_" + student, 1, seed)
                            n = p["native"][student]
                            self.assertEqual(p["protocol"]["split"], "ordered_per_class_subject_30_70")
                            self.assertEqual(p["protocol"]["seeds"], list(seeds))
                            self.assertEqual(n["epochs"], 50 if student == "eegnet" else 100)
                            self.assertEqual(n["optimizer_type"], "adam" if student == "eegnet" else "adamw")
                            self.assertEqual(n["lr"], .01 if student == "eegnet" else .001)
                            self.assertEqual(n["input_preprocessing"]["h_freq"], 32)
                            self.assertEqual(n["input_preprocessing"]["norm_method"], "car")
                            self.assertEqual(p["params"]["hint_epochs"], 20)
                            self.assertEqual(p["native"][teacher]["epochs"], 100)
                            self.assertEqual(runtime.HANDLERS[method], "kd3_final")
                            self.assertEqual(runtime.checked_plan(p), p)

    def test_reject_wrong_seed_pair_and_changed_plan(self):
        with self.assertRaises(ValueError):
            kd.plan("fitnets", kd.DATASET, "neurogpt_eegnet", 1, 666)
        with self.assertRaises(ValueError):
            kd.plan("fitnets", "BNCI2014001", "neurogpt_eegnet", 1, 0)
        with self.assertRaises(ValueError):
            kd.plan("fitnets", kd.DATASET, "neurogpt_ifnet", 1, 666)
        p = kd.plan("fitnets", kd.DATASET, "neurogpt_eegnet", 1, 0)
        p["native"]["eegnet"]["epochs"] = 100
        with self.assertRaises(ValueError):
            runtime.checked_plan(p)


if __name__ == "__main__":
    unittest.main()
