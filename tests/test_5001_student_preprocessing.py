from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import yaml
from scipy.signal import butter, filtfilt

from experiments.preprocessing import prepare_input
from experiments.native_core import Native
from experiments.records import protocol_scope
from experiments.registry import Registry


SPEC = {
    "target_fs": 250,
    "time_length": 4.0,
    "l_freq": 8.0,
    "h_freq": 32.0,
    "filter_order": 4,
    "zero_phase": True,
    "norm_method": "car",
    "apply_EA": False,
}


class IdentityAdapter:
    cfg = {}

    def preprocess(self, raw):
        return torch.as_tensor(raw, dtype=torch.float32)


class Benchmark5001StudentPreprocessingTests(unittest.TestCase):
    def test_ordered_plans_are_recorded_as_within_subject(self):
        registry = Registry()
        for method, key, seed in (
            ("student_ce", "eegnet", 0),
            ("cg_tkd", "cbramod_adfcnn", 666),
            ("tkd", "neurogpt_eegnet", 0),
            ("kd_offline", "mirepnet_adfcnn", 666),
        ):
            plan = registry.plan(method, "BNCI2015001", key, 1, seed)
            self.assertEqual(protocol_scope(plan), dict(
                scope="within_subject_calibration_test",
                split="ordered_per_class_subject_30_70", few_shot=False, loso=False,
            ))
        self.assertEqual(protocol_scope({"protocol": {"split": "unknown"}})["scope"],
                         "registry_declared")

    def test_bandpass_then_car_matches_reference(self):
        rng = np.random.default_rng(41)
        cal = rng.normal(size=(3, 13, 1000)).astype(np.float32)
        test = rng.normal(size=(2, 13, 1000)).astype(np.float32)
        split = {"x_cal_raw": cal, "x_test_raw": test}
        for name in ("eegnet", "adfcnn"):
            with self.subTest(model=name):
                out_cal, out_test, trace = prepare_input(
                    name, "BNCI2015001", split, IdentityAdapter(), SPEC
                )
                b, a = butter(4, [8 / 125, 32 / 125], btype="band")
                expected_cal = filtfilt(b, a, cal.astype(np.float64), axis=-1)
                expected_test = filtfilt(b, a, test.astype(np.float64), axis=-1)
                expected_cal -= expected_cal.mean(axis=1, keepdims=True)
                expected_test -= expected_test.mean(axis=1, keepdims=True)
                np.testing.assert_allclose(
                    out_cal.numpy(), expected_cal.astype(np.float32), rtol=0, atol=0
                )
                np.testing.assert_allclose(
                    out_test.numpy(), expected_test.astype(np.float32), rtol=0, atol=0
                )
                self.assertEqual(tuple(out_cal.shape), (3, 13, 1000))
                self.assertEqual(tuple(out_test.shape), (2, 13, 1000))
                self.assertEqual(out_cal.dtype, torch.float32)
                self.assertEqual(trace["fit_trials"], "none")
                self.assertEqual(
                    trace["operations"],
                    ["butterworth_bandpass_filtfilt", "common_average_reference"],
                )
                np.testing.assert_allclose(
                    out_cal.numpy().mean(axis=1), 0.0, atol=2e-7
                )

    def test_identity_path_is_preserved_when_unconfigured(self):
        raw = np.zeros((1, 13, 1000), dtype=np.float32)
        cal, test, trace = prepare_input(
            "eegnet",
            "BNCI2015001",
            {"x_cal_raw": raw, "x_test_raw": raw.copy()},
            IdentityAdapter(),
        )
        np.testing.assert_array_equal(cal.numpy(), raw)
        np.testing.assert_array_equal(test.numpy(), raw)
        self.assertEqual(trace["policy"], "configured_native_adapter")

    def test_final_config_and_native_forward_the_recipe_for_both_students(self):
        root = Path(__file__).resolve().parents[1]
        final = yaml.safe_load((root / "configs/final/student_ce.yaml").read_text())
        entries = final["entries"]["BNCI2015001"]
        for name in ("eegnet", "adfcnn"):
            self.assertEqual(entries[name]["input_preprocessing"], SPEC)
            native_cfg = {
                "epochs": 1,
                "batch_size": 32,
                "lr": 0.01,
                "weight_decay": 0.5,
                "clip_grad_norm": 0.0,
                "input_preprocessing": entries[name]["input_preprocessing"],
                "randomness": {"initialization_order": [], "shuffle_seed_offset": 0},
            }
            net = torch.nn.Linear(1, 1)
            optimizer = SimpleNamespace(
                param_groups=[{"weight_decay": 0.0, "params": list(net.parameters())}]
            )
            adapter = SimpleNamespace(forward=lambda model, x: (x, x))
            task = SimpleNamespace(
                plan={"native": {name: native_cfg}},
                d="BNCI2015001",
                seed=0,
                device=torch.device("cpu"),
                split={},
                classes=2,
                trace={"models": {}},
            )
            expected_inputs = (
                torch.zeros((1, 13, 1000), dtype=torch.float32),
                torch.zeros((1, 13, 1000), dtype=torch.float32),
                {"policy": "test"},
            )
            with (
                patch(
                    "experiments.native_core.replay.build",
                    return_value=(adapter, net, object(), {}),
                ),
                patch(
                    "experiments.native_core.prep.prepare_input",
                    return_value=expected_inputs,
                ) as prepare,
                patch("experiments.native_core.make_optimizer", return_value=optimizer),
            ):
                Native(task, name)
            self.assertEqual(
                prepare.call_args.kwargs["input_preprocessing"], SPEC
            )

    def test_rejects_ea_and_noncanonical_epochs(self):
        raw = np.zeros((1, 13, 1000), dtype=np.float32)
        split = {"x_cal_raw": raw, "x_test_raw": raw}
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            prepare_input(
                "eegnet",
                "BNCI2015001",
                split,
                IdentityAdapter(),
                {**SPEC, "apply_EA": True},
            )
        with self.assertRaisesRegex(ValueError, "Expected canonical"):
            prepare_input(
                "adfcnn",
                "BNCI2015001",
                {**split, "x_test_raw": np.zeros((1, 13, 999), dtype=np.float32)},
                IdentityAdapter(),
                SPEC,
            )


if __name__ == "__main__":
    unittest.main()
