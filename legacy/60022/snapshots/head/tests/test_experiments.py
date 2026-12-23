"""Data-free checks. No real loaders, training loops or optimizer steps."""

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from experiments import baselines, csp, offline, records, runtime, wcc
from experiments import registry as cfg
from experiments.__main__ import main
from experiments.native_core import Task

D = "BNCI2014001"
K = "mirepnet_ifnet"


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = cfg.Registry()

    def test_evidence(self):
        self.assertEqual(
            main(["check"]),
            {
                "fusion_gate": 45,
                "fusion_concat": 45,
                "kd_offline": 45,
                "teacher_ft": 21,
                "teacher_ce_100": 15,
                "student_ce": 24,
                "wcc": 63,
                "wcc_linear_post": 27,
                "wcc_p": 45,
                "csp_transfer": 9,
            },
        )
        self.assertEqual(set(runtime.HANDLERS), set(cfg.METHODS))
        for (m, d, k), row in self.r.sources.items():
            self.assertEqual(row["config_sha256"], self.r.resolve(m, d, k)["config_sha256"])
            self.assertTrue(row["source"])
        self.assertIn("mirepnet", self.r.resolve("wcc_linear_post", "BNCI2014008", K)["native"])

    def test_final_drives_learning_rates(self):
        from experiments.optimization import epoch_lr

        for m, d, k in self.r.sources:
            plan = self.r.resolve(m, d, k)
            p = plan["params"]
            self.assertFalse(
                {"scheduler", "scheduler_update", "warmup_epochs", "model_seed_offsets"}
                & plan["protocol"].keys()
            )
            for model, a in plan["native"].items():
                self.assertEqual(a["weighted_ce"], d in ("BNCI2014008", "BNCI2014009"))
                self.assertEqual("head_dropout" in a, model in ("neurogpt", "cbramod"))
                for epoch in range(1, a["epochs"] + 1):
                    expected = a["lr"] * 0.5 * (1 + np.cos(np.pi * epoch / a["epochs"]))
                    self.assertEqual(
                        epoch_lr(a["lr"], a["lr_schedule"], epoch, a["epochs"]),
                        expected,
                    )
            if m == "fusion_concat":
                self.assertEqual(p["optimizer_type"], "adamw")
                self.assertEqual(
                    [epoch_lr(p["lr"], p["lr_schedule"], e, 100) for e in range(1, 101)],
                    [0.001] * 100,
                )
            elif m == "fusion_gate":
                self.assertEqual(p["lr_schedule"], {"type": "none"})
                self.assertNotIn("lr", p)
            elif m == "kd_offline":
                self.assertEqual(p["lr_schedule"], {"type": "inherit_student"})
            elif m.startswith("wcc"):
                self.assertEqual(p["head_lr_schedule"], {"type": "inherit_student"})
                self.assertEqual(
                    p["probe_lr_schedule"],
                    plan["native"][k.split("_")[0]]["lr_schedule"],
                )
                self.assertEqual(
                    p["head_model_seed_offset"],
                    dict(ifnet=1009, eegnet=2017, adfcnn=3019)[k.split("_")[1]],
                )
            elif m == "csp_transfer":
                self.assertEqual(p["head_lr_schedule"], {"type": "inherit_native"})

    def test_backend_flags_are_explicit(self):
        for m, d, k in self.r.sources:
            protocol = self.r.resolve(m, d, k)["protocol"]
            self.assertIs(protocol["cudnn_deterministic"], True)
            self.assertIs(protocol["cudnn_benchmark"], False)
            flags = protocol["numerics"]
            self.assertIs(flags["matmul_allow_tf32"], False)
            self.assertIs(flags["cudnn_allow_tf32"], d in cfg.MI and m != "wcc_linear_post")
            self.assertEqual(
                self.r.entry(m, d, k)["numerics"],
                dict(flags, cudnn_deterministic=True, cudnn_benchmark=False),
            )

    def test_training_overrides_are_rejected(self):
        p = self.r.plan("fusion_concat", D, K, 1, 666)
        p["native"]["ifnet"]["lr"] = 0.8
        with self.assertRaisesRegex(ValueError, "differs from final"):
            runtime.checked_plan(p)
        self.assertEqual(self.r.entry("student_ce", D, "ifnet")["lr"], 0.001)
        for m, key in [
            ("teacher_ft", "mirepnet"),
            ("fusion_concat", K),
            ("fusion_gate", K),
            ("kd_offline", K),
            ("wcc", K),
        ]:
            data = self.r.entry(m, D, key)
            if m in cfg.SINGLE:
                data["lr_schedule"] = {"type": "unknown"}
            elif m == "kd_offline":
                data["student"]["lr_schedule"] = {"type": "unknown"}
            else:
                data["params"]["probe_lr_schedule" if m == "wcc" else "lr_schedule"] = {
                    "type": "unknown"
                }
            with self.assertRaises(ValueError):
                cfg.decode_entry(m, D, key, data)

    def test_model_input_settings_do_not_train(self):
        import config
        from models.cbramod.adapter import CBraModAdapter

        training_keys = {
            "epochs",
            "lr",
            "optimizer",
            "weight_decay",
            "batch_size",
            "min_lr",
            "warmup_epochs",
            "label_smoothing",
            "dropout",
        }
        for d in cfg.MI:
            for m in ("cbramod", "mirepnet", *cfg.STUDENTS):
                opts = config.load_model_config(m, d, "fewshot")
                self.assertFalse(training_keys & opts.keys())
                self.assertTrue({"epochs", "lr"} <= config.load_model_config(m, d, "loso").keys())
            native = self.r.entry("teacher_ft", d, "cbramod")
            a = CBraModAdapter(
                **config.load_model_config("cbramod", d, "fewshot"),
                dropout=native["head_dropout"],
            )
            self.assertNotIn("epochs", a.cfg)
            self.assertEqual(a.cfg["dropout"], native["head_dropout"])
        data = config.load_model_yaml("ifnet")
        data["finetune"][D]["fewshot_inputs"]["lr"] = 0.3
        with self.assertRaisesRegex(ValueError, "preprocessing only"):
            config.resolve_finetune_config(data, D, "fewshot")

    def test_environment_uses_loaded_modules(self):
        import scipy, yaml, sklearn

        with patch("importlib.metadata.version", return_value="wrong-metadata-version"):
            env = runtime.environment()
        for k, m in (
            ("numpy", np),
            ("scipy", scipy),
            ("pyyaml", yaml),
            ("scikit-learn", sklearn),
            ("torch", torch),
        ):
            self.assertEqual(env["packages"][k], str(m.__version__))
            self.assertEqual(env["module_files"][k], str(Path(m.__file__).resolve()))

    def test_optimizer_groups_and_constant_rate(self):
        from experiments.optimization import make_optimizer, end_epoch
        from types import SimpleNamespace

        spec = self.r.entry("fusion_concat", D, K)["params"]
        with patch("torch.optim.AdamW", return_value=SimpleNamespace(param_groups=[{}])) as factory:
            opt = make_optimizer([], spec, lr=spec["lr"], weight_decay=spec["weight_decay"])
            factory.assert_called_once_with(
                [], lr=0.001, weight_decay=1.0e-4, eps=1.0e-8, betas=(0.9, 0.999)
            )
            end_epoch(opt, spec["lr_schedule"], 1, 100)
            self.assertEqual(opt.param_groups[0]["lr"], 0.001)
        opt = SimpleNamespace(param_groups=[dict(base_lr=0.001), dict(base_lr=0.02)])
        schedule = self.r.entry("student_ce", D, "eegnet")["lr_schedule"]
        end_epoch(opt, schedule, 50, 100)
        self.assertEqual([g["lr"] for g in opt.param_groups], [0.0005, 0.01])

    def test_replay_uses_recorded_anchor_dropout(self):
        from experiments import rng

        for d in cfg.MI:
            for student in cfg.STUDENTS:
                native = self.r.entry("student_ce", d, student)
                anchor = native["randomness"]["initialization_order"][0].lower()
                rate = native["randomness"]["anchor_head_dropout"]
                with (
                    patch("models.get_adapter") as get,
                    patch.object(rng.fixed, "get_adapter", get),
                ):
                    rng.adapter(anchor, d, 22, torch.device("cpu"), native)
                    field = "dropout" if anchor == "cbramod" else "head_dropout"
                    self.assertEqual(get.call_args.kwargs[field], rate)

    def test_every_recipe_owns_the_native_optimizer_settings(self):
        for method, d, key in self.r.sources:
            entry = self.r.entry(method, d, key)
            plan = self.r.resolve(method, d, key)
            if method in cfg.SINGLE:
                entry.pop("numerics")
                self.assertEqual(plan["native"], {key: entry})
                continue
            for role, name in zip(("teacher", "student"), key.split("_")):
                local = entry[role]
                self.assertEqual(local.pop("model"), name)
                self.assertEqual(plan["native"][name], local)
                if d in cfg.MI:
                    self.assertEqual(
                        local["epochs"], 10 if role == "teacher" and method in cfg.OFFLINE else 100
                    )
            if method in cfg.OFFLINE:
                self.assertEqual(runtime.HANDLERS[method], "offline")
        for d in cfg.ERP:
            with self.assertRaisesRegex(ValueError, "no final configuration"):
                self.r.resolve("teacher_ce_100", d, "cbramod")

    def test_selected_recipe_needs_no_other_final_files(self):
        with tempfile.TemporaryDirectory() as td:
            final = Path(td) / "final"
            final.mkdir()
            shutil.copy(cfg.FINAL.parent / "verified.csv", final.parent)
            shutil.copy(cfg.FINAL.parent / "wcc_p_recipes.csv", final.parent)
            for m in cfg.METHODS:
                path = final / (m + ".yaml")
                shutil.copy(cfg.FINAL / path.name, path)
                key = next(k for k in self.r.sources if k[0] == m)
                one = cfg.Registry(final, selection=key)
                self.assertEqual(one.resolve(*key), self.r.resolve(*key))
                path.unlink()

    def test_each_role_is_local_after_an_edit(self):
        # A changed recipe must still need new evidence. Its siblings remain usable.
        import yaml

        pair = "neurogpt_eegnet"
        with tempfile.TemporaryDirectory() as td:
            final = Path(td) / "final"
            shutil.copytree(cfg.FINAL, final)
            shutil.copy(cfg.FINAL.parent / "verified.csv", final.parent)
            shutil.copy(cfg.FINAL.parent / "wcc_p_recipes.csv", final.parent)
            for method, key, role, field in [
                ("student_ce", "eegnet", None, "lr"),
                ("teacher_ft", "neurogpt", None, "lr"),
                ("teacher_ce_100", "neurogpt", None, "batch_size"),
                ("kd_offline", pair, "student", "lr"),
                ("wcc", pair, "teacher", "weight_decay"),
            ]:
                path = final / (method + ".yaml")
                doc = cfg.read_yaml(path)
                e = doc["entries"][D][key]
                target = e if role is None else e[role]
                target[field] *= 2
                path.write_text(yaml.safe_dump(doc, sort_keys=False))
                with self.assertRaisesRegex(ValueError, "unverified recipe"):
                    cfg.Registry(final, selection=(method, D, key))
            for method, key in [
                ("kd_offline", "cbramod_eegnet"),
                ("wcc", "mirepnet_eegnet"),
                ("wcc_linear_post", pair),
                ("csp_transfer", pair),
                ("fusion_gate", pair),
                ("fusion_concat", pair),
                ("student_ce", "ifnet"),
            ]:
                selected = (method, D, key)
                self.assertEqual(
                    cfg.Registry(final, selection=selected).resolve(*selected),
                    self.r.resolve(*selected),
                )

    def test_pair_rejects_missing_settings_and_aliases(self):
        import yaml

        for field in ("teacher", "student", "numerics", "params"):
            entry = self.r.entry("wcc", D, K)
            del entry[field]
            with self.assertRaises((KeyError, ValueError)):
                cfg.decode_entry("wcc", D, K, entry)
        entry = self.r.entry("wcc", D, K)
        del entry["student"]["lr"]
        with self.assertRaises(ValueError):
            cfg.decode_entry("wcc", D, K, entry)
        entry = self.r.entry("wcc", D, K)
        entry["teacher"]["model"] = "neurogpt"
        with self.assertRaisesRegex(ValueError, "wrong teacher"):
            cfg.decode_entry("wcc", D, K, entry)
        with self.assertRaisesRegex(ValueError, "anchors"):
            yaml.load("a: &one [1,2]\nb: *one", Loader=cfg.FinalLoader)

    def test_gate_uses_train_accuracy_and_test_confidence(self):
        p = self.r.resolve("fusion_gate", D, K)["params"]
        b = dict(train_logits=np.eye(2), test_logits=np.log([[0.8, 0.2], [0.3, 0.7]]))
        a = dict(
            train_logits=np.array([[1.0, 0.0], [1.0, 0.0]]),
            test_logits=np.log([[0.4, 0.6], [0.8, 0.2]]),
        )
        scores, meta = offline.gate(b, a, np.array([0, 1]), p)
        w = np.array([0.8 / (0.8 + 0.3), 0.7 / (0.7 + 0.4)])[:, None]
        expected = w * np.exp(b["test_logits"]) + (1 - w) * np.exp(a["test_logits"])
        np.testing.assert_allclose(scores.numpy(), expected, atol=1e-7)
        self.assertAlmostEqual(meta["mean_teacher_weight"], w.mean())

    def test_offline_kd_detaches_teacher(self):
        p = self.r.resolve("kd_offline", D, K)["params"]
        t = p["temperature"]
        u = torch.tensor([[1.0, -2.0], [1.0, 0.0]], requires_grad=True)
        v = torch.tensor([[0.0, 1.0], [0.0, 3.0]], requires_grad=True)
        loss = p["lam_kd"] * baselines.kl(u, v, t).mean()
        expected = (v / 2).softmax(1) * ((v / 2).log_softmax(1) - (u / 2).log_softmax(1))
        torch.testing.assert_close(loss, 2 * expected.sum(1).mean())
        loss.backward()
        self.assertIsNone(v.grad)
        self.assertGreater(float(u.grad.norm()), 0)

    @patch.object(offline, "check_runtime", return_value={})
    def test_kd_dispatch_uses_only_training_targets(self, _check_runtime):
        from unittest.mock import patch

        r = self.r.plan("kd_offline", D, K, 1, 666)
        t = Task(r, dict(y_cal=np.array([0, 1]), y_test=np.array([1])), torch.device("cpu"))
        train = np.eye(2)
        with (
            patch.object(offline, "teacher_export", return_value=({"train_logits": train}, {})),
            patch.object(offline, "match", side_effect=AssertionError("KD requested student CE")),
            patch.object(offline, "Native", return_value="base"),
            patch.object(offline, "fit_student", return_value=(torch.eye(2), {})) as fit,
        ):
            self.assertEqual(list(runtime.run_method(t)), ["kd_offline"])
            fit.assert_called_once_with("base", train, t.p)

    def test_fresh_group_resource_limits(self):
        policy = {"shared_workers_limit": 10}
        options = [
            dict(utilization_percent=79, free_mb=12288),
            dict(utilization_percent=80, free_mb=20000),
            dict(utilization_percent=5, free_mb=12287),
        ]
        self.assertEqual(runtime.available_slots(options, policy, None), (options, 10))
        self.assertEqual(runtime.available_slots(options, policy, 15), (options[:1], 15))
        for bad in (0, 16, True):
            with self.assertRaises(ValueError):
                runtime.available_slots([], policy, bad)
        with self.assertRaisesRegex(ValueError, "needs a fresh group"):
            runtime.execute({}, "test", None, False, shared_worker_limit=15)

    def test_fresh_group_run_ids(self):
        args = [
            "train",
            "--fresh-group",
            "pair01",
            "--dataset",
            D,
            "--key",
            "eegnet",
            "--subject",
            "1",
            "--seed",
            "666",
            "--method",
            "student_ce",
        ]
        with patch.object(runtime, "execute") as call:
            main(args)
            self.assertIsNone(call.call_args.args[1])
            self.assertEqual(call.call_args.kwargs["fresh_group"], "pair01")
        p = self.r.plan("student_ce", D, "eegnet", 1, 666)
        with self.assertRaisesRegex(ValueError, "invalid fresh group"):
            runtime.execute(p, None, None, False, fresh_group="../old")

    @patch.object(offline, "check_runtime", return_value={})
    @patch.object(offline, "baseline_index", side_effect=AssertionError("legacy index accessed"))
    def test_fresh_pair_only_uses_its_own_exports(self, _, __):
        pair = "neurogpt_eegnet"
        data = dict(y_cal=np.array([0, 1]), y_test=np.array([1]))

        def build_task(m):
            p = self.r.plan(m, D, pair, 1, 666)
            t = Task(p, data, torch.device("cpu"))
            t.trace.update(
                fresh_group="test",
                source_archive="sha",
                source_code="shared-code",
                source="broadband",
                arrays={"x": "h"},
                calibration_uids=["c0", "c1"],
                test_uids=["t"],
            )
            return t

        with tempfile.TemporaryDirectory() as tmp, patch.object(offline, "ARTIFACTS", Path(tmp)):
            task = build_task("fusion_gate")
            with self.assertRaises(FileNotFoundError):
                offline.run(task)
            for method, name in [("teacher_ft", "neurogpt"), ("student_ce", "eegnet")]:
                folder = Path(tmp) / "runs" / ("test." + method)
                plan = self.r.plan(method, D, name, 1, 666)
                records.write(folder / "plan.json", plan)
                records.write(
                    folder / "completed.json",
                    dict(
                        run_id=folder.name,
                        data_sha256=cfg.digest(task.trace["arrays"]),
                        config_sha256=plan["config_sha256"],
                    ),
                )
                task.ce_export = dict(
                    train_h=torch.ones(2, 3),
                    test_h=torch.ones(1, 3),
                    train_logits=torch.eye(2),
                    test_logits=torch.tensor([[0.0, 1.0]]),
                )
                baselines.save_export(task, folder)
                records.write(folder / "trace.json", task.trace)
                if method == "teacher_ft":
                    kd = build_task("kd_offline")
                    arrays, ref = offline.group_export(kd, name, method)
                    self.assertEqual(list(arrays), ["train_logits"])
                    with (
                        patch.object(offline, "Native", return_value="student"),
                        patch.object(
                            offline, "fit_student", return_value=(torch.eye(1), {})
                        ) as fit,
                    ):
                        offline.run(kd)
                        fit.assert_called_once()
                    with self.assertRaises(FileNotFoundError):
                        offline.run(task)
            changed = build_task("fusion_gate")
            changed.plan["native"]["eegnet"]["lr"] *= 2
            with self.assertRaisesRegex(ValueError, "plan or source"):
                offline.run(changed)
            gate = build_task("fusion_gate")
            gate.trace["source_archive"] = "unrelated-config-changed"
            self.assertEqual(offline.run(gate)["fusion_gate"].argmax().item(), 1)
            self.assertEqual(gate.trace["student"]["run_id"], "test.student_ce")
            changed = build_task("fusion_concat")
            changed.trace["arrays"] = {"x": "changed"}
            with self.assertRaisesRegex(ValueError, "split mismatch"):
                offline.run(changed)
            changed = build_task("fusion_gate")
            changed.trace["source_code"] = "changed"
            with self.assertRaisesRegex(ValueError, "plan or source"):
                offline.run(changed)
            (folder / "ce_features.npz").write_bytes(b"bad export")
            with self.assertRaisesRegex(ValueError, "Invalid artifact"):
                offline.run(build_task("fusion_gate"))

    def test_teacher_exports_are_split_specific(self):
        from types import SimpleNamespace

        task = SimpleNamespace(
            classes=2,
            trace={"calibration_uids": ["c1", "c2"], "test_uids": ["t1"]},
            split={"y_cal": [1, 0], "y_test": [1]},
            ce_export={
                "train_h": torch.ones(2, 4),
                "train_logits": torch.eye(2),
                "test_h": torch.ones(1, 4),
                "test_logits": torch.tensor([[1.0, 2.0]]),
            },
        )
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "ce_features.npz"
            baselines.save_export(task, path.parent)
            self.assertEqual(cfg.file_sha(path), task.trace["ce_export_sha256"])
            with np.load(path, allow_pickle=False) as a:
                self.assertEqual(a["train_uids"].tolist(), ["c1", "c2"])
                self.assertEqual(a["test_uids"].tolist(), ["t1"])
                np.testing.assert_array_equal(a["test_logits"], task.ce_export["test_logits"])
            with self.assertRaises(FileExistsError):
                baselines.save_export(task, path.parent)
            task.ce_export["test_h"][0, 0] = float("nan")
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                baselines.save_export(task, path.parent)

    def test_absences(self):
        for m, d, k in (
            ("wcc", "BNCI2014008", K),
            ("teacher_ft", "BNCI2014008", "mirepnet"),
            ("teacher_ft", "BNCI2014009", "mirepnet"),
            ("wcc_linear_post", "BNCI2014009", K),
            ("fusion_gate", "BNCI2014008", K),
            ("fusion_concat", "BNCI2014008", K),
            ("kd_offline", "BNCI2014008", K),
        ):
            with self.assertRaisesRegex(ValueError, "no final configuration"):
                self.r.resolve(m, d, k)
        for mode in ("fixed", "dynamic", "scaled_equal"):
            with self.assertRaises(ValueError):
                self.r.resolve("wcc", D, K, fusion=mode)
        with self.assertRaises(ValueError):
            self.r.plan("wcc", D, K, 0, 666)
        with self.assertRaises(ValueError):
            self.r.plan("wcc", D, K, 1, 669)
        with self.assertRaisesRegex(ValueError, "confirm-train"):
            runtime.guard({}, "unused", False)

    def test_no_implicit_configuration(self):
        import yaml

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shutil.copytree(cfg.FINAL, root / "final")
            shutil.copy(cfg.FINAL.parent / "verified.csv", root)
            shutil.copy(cfg.FINAL.parent / "wcc_p_recipes.csv", root)
            path = root / "final" / "wcc.yaml"
            doc = cfg.read_yaml(path)
            doc["entries"][D][K]["params"]["temperature"] += 1
            path.write_text(yaml.safe_dump(doc))
            with self.assertRaisesRegex(ValueError, "unverified recipe"):
                cfg.Registry(path.parent)
            doc["entries"]["BNCI2014009"][K] = yaml.safe_load(yaml.safe_dump(doc["entries"][D][K]))
            path.write_text(yaml.safe_dump(doc))
            with self.assertRaisesRegex(ValueError, "unmatched evidence"):
                cfg.Registry(path.parent)
            shutil.copyfile(cfg.FINAL / "wcc.yaml", path)
            (root / "verified.csv").write_text(
                (root / "verified.csv").read_text().splitlines()[0] + "\n"
            )
            with self.assertRaisesRegex(ValueError, "unmatched evidence"):
                cfg.Registry(path.parent)

    def test_protocol_inputs(self):
        from experiments import dispatch, erp, mi

        self.assertEqual(dispatch.settings()["shared_workers_limit"], 10)
        for d in cfg.MI:
            mi._load_spec(mi.DEFAULT_CONFIG, d)
        self.assertIsNone(erp.class_weights(np.array([0, 1]), 2, False))
        self.assertTrue(mi._source_channel_order_verified(D))

    def test_csp_arms(self):
        for arm in "ABCDEF":
            self.assertEqual(
                self.r.resolve("csp_transfer", D, K, arm)["params"]["default_arm"], arm
            )
        x = torch.tensor([[0.8, 0.4, 1.0], [0.1, 0.9, 0.8]])
        y = torch.tensor([[0.2, 0.4, 0.9], [0.4, 0.2, 0.7]])
        b = torch.full_like(x, 0.6)
        self.assertTrue(
            torch.allclose(
                csp.weights(x, y, b, 1.0e-8),
                torch.tensor([[0.6, 0.0, 0.0], [0.0, 7 / 11, 0.0]]),
            )
        )
        self.assertFalse((csp.weights(x, y, b, 1.0e-8) * csp.weights(y, x, b, 1.0e-8)).any())

    def test_no_outer_labels_in_folds(self):
        row = self.r.plan("wcc", "BNCI2014008", "cbramod_ifnet", 1, 666)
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
        scale = wcc.fit_scale(a, b)
        self.assertEqual(scale["scale"], 4.0)
        np.testing.assert_allclose(wcc.fuse(a, b, scale), a.numpy())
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
            for s, z, v in (
                (1, 666, 60.0),
                (2, 666, 80.0),
                (1, 667, 90.0),
                (2, 667, 70.0),
            )
        ]
        self.assertIsNone(next(records.summarize(rows[:-1]))["mean_pct"])
        self.assertEqual(next(records.summarize(rows + [rows[0]]))["mean_pct"], 75.0)
        self.assertEqual(
            len(list(records.summarize(rows + [dict(rows[0], runtime_sha256="other")]))),
            2,
        )
        with self.assertRaisesRegex(ValueError, "conflicting"):
            list(records.summarize(rows + [dict(rows[0], prediction_sha256="b")]))

    def test_predictions_and_replay(self):
        row = self.r.plan("student_ce", D, "ifnet", 1, 666)
        t = Task(row, dict(y_cal=[0, 1], y_test=[0, 1]), torch.device("cpu"))
        t.trace["test_uids"] = ["x", "y"]
        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(records, "ARTIFACTS", Path(td)),
        ):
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

        for m, k in (
            ("teacher_ft", "mirepnet"),
            ("wcc", K),
            *((m, K) for m in cfg.OFFLINE),
        ):
            args = ["--method", m, "--dataset", D]
            exported = main(
                [
                    "plan",
                    *args,
                    "--key",
                    k,
                    "--seed",
                    "666",
                    "--subject",
                    "1",
                    "--params-only",
                ]
            )
            self.assertEqual(yaml.safe_load(exported), self.r.entry(m, D, k))
            self.assertIn(k, main(["list", *args])[m][D])

    def test_pure_evaluation_pipeline(self):
        from experiments import native_core

        for method in ("wcc", "wcc_linear_post"):
            p = self.r.plan(method, D, K, 1, 666)
            t = Task(p, dict(y_cal=[0, 1]), torch.device("cpu"))
            main_scores = np.array([[2.0, -2.0], [-2.0, 2.0]])
            aux = -main_scores / 4.0
            with patch.object(
                wcc,
                "heads",
                return_value=((main_scores, aux), (main_scores, aux), torch.eye(2)),
            ):
                out = wcc.run(t)
            np.testing.assert_allclose(
                out["fused"], main_scores * 0.375 if method == "wcc" else 0.0
            )
            if method == "wcc_linear_post":
                self.assertIn("original_scaled", out)
                self.assertIn("original_raw", out)
        with patch.object(
            native_core.fixed,
            "data_for",
            return_value=(
                type("Source", (), {"source_manifest_sha256": "x"}),
                {},
                ["id"],
                ["id"],
            ),
        ) as data:
            with self.assertRaisesRegex(ValueError, "overlapping"):
                native_core.load_task(p, torch.device("cpu"))
            self.assertEqual(data.call_args.args[1], 0)

    def test_code_archive(self):
        import zipfile

        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(records, "ARTIFACTS", Path(td)),
        ):
            code = records.identity()
            self.assertIn("experiments/registry.py", code["files"])
            records.archive_sources(code)
            records.archive_sources(code)
            archive = next(Path(td).rglob("*.zip"))
            with zipfile.ZipFile(archive) as z:
                self.assertIsNone(z.testzip())
                self.assertEqual(set(z.namelist()), set(code["files"]))


if __name__ == "__main__":
    unittest.main()
