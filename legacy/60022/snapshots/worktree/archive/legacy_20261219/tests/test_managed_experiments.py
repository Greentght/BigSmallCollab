"""Data-free checks. No real loaders, training loops or optimizer steps."""

import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from experiments.managed import baselines, csp, readouts, records, runtime, wcc
from experiments.managed import config as cfg
from experiments.managed.__main__ import main
from experiments.managed.native_core import Task

D = "BNCI2014001"
K = "mirepnet_ifnet"


class ManagedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = cfg.Registry()

    def test_matrix(self):
        n = 0
        for m, doc in self.r.docs.items():
            for d, rows in doc["entries"].items():
                for k in rows:
                    plan = self.r.plan(m, d, k, 1, 666)
                    self.assertEqual(set(plan["native"]), set(k.split("_")))
                    self.assertEqual(plan["protocol"]["seeds"], [666, 667, 668])
                    self.assertNotIn("labram", json.dumps(plan).lower())
                    n += 1
        self.assertEqual(n, 417)
        self.assertEqual(set(runtime.HANDLERS), set(cfg.METHODS))

    def test_wcc_modes_and_aliases(self):
        self.assertEqual(self.r.resolve("wcc", D, K)["fusion"]["mode"], "scaled_equal")
        for d in cfg.MI + cfg.ERP:
            for key in cfg.PAIR:
                hashes = set()
                base = self.r.entry("wcc", d, key, "raw_equal")["params"]
                for mode, alias in cfg.MODES.items():
                    plan = self.r.resolve("wcc", d, key, fusion=mode)
                    self.assertEqual(plan, self.r.resolve(alias, d, key))
                    self.assertEqual(plan["fusion"], {"mode": mode})
                    self.assertEqual({k: plan["params"][k] for k in base}, base)
                    self.assertEqual(
                        set(plan["params"]) - base.keys(), set(cfg.FUSION_FIELDS[mode])
                    )
                    hashes.add(plan["config_sha256"])
                self.assertEqual(len(hashes), 4)
        for m, mode in [
            ("teacher_ft", "dynamic"),
            ("wcc_equal", "fixed"),
            ("wcc", "other"),
            ("wcc_linear_post", "scaled_equal"),
        ]:
            with self.assertRaises(ValueError):
                self.r.resolve(m, D, K, fusion=mode)
        args = [
            "--method",
            "wcc",
            "--dataset",
            D,
            "--key",
            K,
            "--subject",
            "1",
            "--seed",
            "666",
            "--fusion",
            "fixed",
        ]
        self.assertEqual(main(["plan", *args]), self.r.plan("wcc_fixed", D, K, 1, 666))
        self.assertEqual(
            main(["list", "--method", "wcc", "--fusion", "dynamic"])["wcc"][D][K], "candidate"
        )

    def test_wcc_promotion(self):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "final"
            shutil.copytree(cfg.FINAL, target)
            before = self.r.resolve("wcc_fixed", D, K)
            params = dict(before["params"], folds=4)
            cfg.promote(
                target,
                Path(td) / "history",
                "wcc",
                D,
                K,
                params,
                before["config_sha256"],
                True,
                fusion="fixed",
            )
            new = cfg.Registry(target)
            self.assertEqual(new.resolve("wcc_fixed", D, K)["params"]["folds"], 4)
            self.assertEqual(new.resolve("wcc_dynamic", D, K), self.r.resolve("wcc_dynamic", D, K))
            self.assertEqual(
                new.resolve("wcc_fixed", D, "cbramod_ifnet"),
                self.r.resolve("wcc_fixed", D, "cbramod_ifnet"),
            )
            raw = new.resolve("wcc_equal", D, K)
            cfg.promote(
                target,
                Path(td) / "history",
                "wcc_equal",
                D,
                K,
                dict(raw["params"], temperature=5.0),
                raw["config_sha256"],
                True,
            )
            updated = cfg.Registry(target)
            for name in cfg.ALIASES:
                self.assertEqual(updated.resolve(name, D, K)["params"]["temperature"], 5.0)
            self.assertTrue(updated.resolve("wcc_fixed", D, K)["candidate"])
            self.assertFalse((target / "wcc_equal.yaml").exists())

    def test_modes_calibrate_only_when_needed(self):
        a = np.array([[1.0, -1.0], [-1.0, 1.0]])
        for mode in cfg.MODES:
            plan = self.r.plan("wcc", D, K, 1, 666, fusion=mode)
            task = Task(plan, dict(y_cal=[0, 1]), torch.device("cpu"))
            fit = dict(
                scale=1.0,
                n_classes=2,
                alpha=0.5,
                feature_mean=[0.0] * 5,
                feature_std=[1.0] * 5,
                theta=[0.0] * 6,
            )
            with (
                patch.object(readouts, "calibrate", return_value=fit) as cal,
                patch.object(wcc, "heads", return_value=((a, a), (a, a), torch.eye(2))) as h,
            ):
                out = runtime.run_method(task)
                h.assert_called_once_with(task)
                self.assertEqual(cal.call_count, int(mode in ("fixed", "dynamic")))
                np.testing.assert_allclose(out["fused"], a)

    def test_protocol(self):
        self.assertEqual(
            self.r.resolve("kd_offline", D, K)["params"], dict(temperature=2.0, lam_kd=0.5)
        )
        for d in cfg.ERP:
            p = self.r.resolve("student_ce", d, "ifnet")["protocol"]
            self.assertEqual(p["datasets"][d]["weighted_ce"], d != "Nakanishi2015")
            self.assertEqual(p["metric"], "balanced_accuracy")
        for d, k, s, z in [
            (D, K, 0, 666),
            (D, K, 10, 666),
            (D, K, 1, 123),
            (D, "labram_ifnet", 1, 666),
        ]:
            with self.assertRaises(ValueError):
                self.r.plan("kd_offline", d, k, s, z)
        with self.assertRaises(ValueError):
            self.r.resolve("csp_transfer", "BNCI2014008", K)
        with self.assertRaises(ValueError):
            self.r.resolve("wcc_linear_pre", D, K)
        with self.assertRaises(ValueError):
            self.r.resolve("wcc_equal", D, K, "A")

    def test_guards(self):
        with patch("experiments.managed.runtime.reserve", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "confirm"):
                main(
                    [
                        "train",
                        "--method",
                        "teacher_ft",
                        "--dataset",
                        D,
                        "--key",
                        "mirepnet",
                        "--subject",
                        "1",
                        "--seed",
                        "666",
                        "--run-id",
                        "forbidden",
                    ]
                )
        plan = self.r.resolve("wcc_dynamic", D, K)
        with self.assertRaisesRegex(ValueError, "candidate"):
            runtime.guard(plan, "x", True, False)
        with self.assertRaises(ValueError):
            runtime.guard(plan, "../x", True, True)

    def test_promotion_isolation(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            directory = root / "final"
            shutil.copytree(cfg.FINAL, directory)
            method = "kd_offline"
            before = self.r.resolve(method, D, K)
            params = dict(before["params"], temperature=3.75)
            history = root / "history"

            def update(params, apply):
                return cfg.promote(
                    directory, history, method, D, K, params, before["config_sha256"], apply
                )

            self.assertIn("3.75", update(params, False))
            self.assertFalse(history.exists())
            self.assertEqual(cfg.Registry(directory).docs, self.r.docs)
            with self.assertRaises(ValueError):
                update(dict(params, accuracy=99), True)
            with self.assertRaises(ValueError):
                update(dict(params, temperature=0), True)
            update(params, True)
            with self.assertRaisesRegex(ValueError, "stale"):
                update(params, True)
            expected = copy.deepcopy(self.r.docs)
            expected[method]["entries"][D][K] = dict(status="selected", params=params)
            self.assertEqual(cfg.Registry(directory).docs, expected)
            self.assertEqual(cfg.read_yaml(next(history.iterdir())), self.r.docs[method])
            duplicate = root / "duplicate.yaml"
            duplicate.write_text("a: 0\na: 1\n")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                cfg.read_yaml(duplicate)

    def test_csp_arms(self):
        for arm in "ABCDEF":
            self.assertEqual(
                self.r.resolve("csp_transfer", D, K, arm)["params"]["default_arm"], arm
            )
        x = torch.tensor([[0.8, 0.4, 1.0], [0.1, 0.9, 0.8]])
        y = torch.tensor([[0.2, 0.4, 0.9], [0.4, 0.2, 0.7]])
        b = torch.full_like(x, 0.6)
        self.assertTrue(
            torch.equal(csp.weights(x, y, b, 1.0e-8), csp.csp._direction_weights(x, y, b))
        )
        self.assertFalse((csp.weights(x, y, b, 1.0e-8) * csp.weights(y, x, b, 1.0e-8)).any())

    def test_no_outer_labels_in_folds(self):
        row = self.r.plan("wcc_dynamic", "BNCI2014008", K, 1, 666)
        fake = dict(
            x_cal_raw=np.arange(12),
            y_cal=np.array([0, 1, 0, 1] + [1] * 8),
            x_test_raw=np.array([999]),
            y_test=np.array([99]),
        )
        t = Task(row, fake, torch.device("cpu"))
        torch.testing.assert_close(t.weight, torch.tensor([3.0, 0.6]))
        inner = t.inner(np.arange(4), np.arange(4, 12))
        self.assertNotIn("y_test", inner.split)
        self.assertNotIn(999, inner.split["x_test_raw"])
        torch.testing.assert_close(inner.weight, torch.ones(2))
        self.assertNotEqual(t.weight.tolist(), inner.weight.tolist())

    def test_wcc_and_kd_math(self):
        a = torch.tensor([[2.0, -1.0], [-1.0, 2.0]])
        b = a / 4
        y = np.array([0, 1])
        scale = readouts.fit_scale(a, b)
        self.assertEqual(scale["scale"], 4.0)
        np.testing.assert_allclose(readouts.fuse(a, b, scale), a.numpy())
        fit = readouts.fit_fixed(a.numpy(), b.numpy(), y, [0.0, 0.5, 1.0])
        self.assertIn(fit["alpha"], [0.0, 0.5, 1.0])
        self.assertLess(float(baselines.kl(a, a, 2.0).abs().max()), 1.0e-6)
        maps = a[:, :, None].expand(-1, -1, 4)
        agg = wcc.Aggregate(2)
        self.assertLess(float(wcc.post_loss(maps, maps, agg, agg, 4.0).abs()), 1.0e-5)
        self.assertGreater(float(wcc.post_loss(maps, -maps, agg, agg, 4.0)), 0.0)

    def test_summary_repeats_and_missing(self):
        rows = [
            dict(
                method="student_ce",
                dataset=D,
                key="ifnet",
                arm="",
                metric="accuracy",
                config_sha256="x",
                runtime_sha256="r",
                subject=s,
                seed=z,
                subjects=2,
                seeds=[666, 667],
                prediction_sha256="a",
                data_sha256="d",
                metrics={"ifnet": v},
            )
            for s, z, v in ((1, 666, 60.0), (2, 666, 80.0), (1, 667, 90.0), (2, 667, 70.0))
        ]
        self.assertIsNone(next(records.summarize(rows[:-1]))["mean_pct"])
        self.assertEqual(next(records.summarize(rows + [rows[0]]))["mean_pct"], 75.0)
        self.assertEqual(
            len(list(records.summarize(rows + [dict(rows[0], runtime_sha256="other")]))), 2
        )
        with self.assertRaisesRegex(ValueError, "conflicting"):
            list(records.summarize(rows + [dict(rows[0], prediction_sha256="b")]))

    def test_predictions_and_replay(self):
        row = self.r.plan("student_ce", D, "ifnet", 1, 666)
        t = Task(row, dict(y_cal=[0, 1], y_test=[0, 1]), torch.device("cpu"))
        t.trace["test_uids"] = ["x", "y"]
        with tempfile.TemporaryDirectory() as td, patch.object(records, "ARTIFACTS", Path(td)):
            for name in ("first", "second"):
                dest = Path(td) / "runs" / name
                dest.mkdir(parents=True)
                scores, h = records.measure(t, dict(ifnet=torch.eye(2)), dest)
                self.assertEqual(scores["ifnet"], 100.0)
                records.write(dest / "trace.json", t.trace)
                records.write(
                    dest / "completed.json",
                    dict(
                        row,
                        runtime_sha256="runtime",
                        data_sha256="data",
                        metrics=scores,
                        prediction_sha256=h,
                    ),
                )
            self.assertTrue(records.verify("first", "second")["matches"])
            np.savez(dest / "predictions.npz", y=[0, 0])
            with self.assertRaisesRegex(ValueError, "prediction file"):
                records.verify("first", "second")

    def test_single_parameter_export_and_listing(self):
        import yaml

        for m, k in (("teacher_ft", "mirepnet"), ("wcc_equal", K)):
            args = ["--method", m, "--dataset", D]
            exported = main(
                ["plan", *args, "--key", k, "--seed", "666", "--subject", "1", "--params-only"]
            )
            self.assertEqual(yaml.safe_load(exported), self.r.entry(m, D, k)["params"])
            self.assertIn(k, main(["list", *args])[m][D])

    def test_merge_uses_shared_baselines(self):
        for m in cfg.METHODS:
            if m in cfg.SINGLE:
                continue
            p = self.r.resolve(m, D, K)
            for method, k in (("teacher_ft", "mirepnet"), ("student_ce", "ifnet")):
                self.assertEqual(p["native"][k], self.r.resolve(method, D, k)["native"][k])
        self.assertNotEqual(
            self.r.resolve("wcc_equal", D, K)["config_sha256"],
            self.r.resolve("wcc_scaled_equal", D, K)["config_sha256"],
        )

    def test_pure_evaluation_pipeline(self):
        from experiments.managed import native_core

        for method in ("wcc_equal", "wcc_scaled_equal", "wcc_linear_post"):
            p = self.r.plan(method, D, K, 1, 666)
            t = Task(p, dict(y_cal=[0, 1]), torch.device("cpu"))
            main_scores = np.array([[2.0, -2.0], [-2.0, 2.0]])
            aux = -main_scores / 4.0
            with patch.object(
                wcc, "heads", return_value=((main_scores, aux), (main_scores, aux), torch.eye(2))
            ):
                out = wcc.run(t)
            np.testing.assert_allclose(
                out["fused"], main_scores * 0.375 if method == "wcc_equal" else 0.0
            )
            if method == "wcc_linear_post":
                self.assertIn("original_scaled", out)
                self.assertIn("original_raw", out)
        with patch.object(
            native_core.fixed,
            "data_for",
            return_value=(type("Source", (), {"source_manifest_sha256": "x"}), {}, ["id"], ["id"]),
        ) as data:
            with self.assertRaisesRegex(ValueError, "overlapping"):
                native_core.load_task(p, torch.device("cpu"))
            self.assertEqual(data.call_args.args[1], 0)

    def test_gate_evaluation(self):
        fit = dict(scale=2.0, feature_mean=[0.0] * 5, feature_std=[1.0] * 5, theta=[0.0] * 6)
        main = np.array([[1.0, -1.0], [2.0, -2.0]])
        aux = -main / 2.0
        fused, weights = readouts.gate_apply(main, aux, fit)
        np.testing.assert_allclose(fused, 0.0)
        np.testing.assert_allclose(weights, 0.5)

    def test_code_archive(self):
        import zipfile

        with tempfile.TemporaryDirectory() as td, patch.object(records, "ARTIFACTS", Path(td)):
            code = records.identity()
            self.assertIn("experiments/managed/config.py", code["files"])
            records.archive_sources(code)
            records.archive_sources(code)
            archive = next(Path(td).rglob("*.zip"))
            with zipfile.ZipFile(archive) as z:
                self.assertIsNone(z.testzip())
                self.assertEqual(set(z.namelist()), set(code["files"]))


if __name__ == "__main__":
    unittest.main()
