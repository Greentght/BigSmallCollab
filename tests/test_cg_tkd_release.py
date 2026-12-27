"""Data-free regression checks for the compact release configuration set."""

import csv
import re
import unittest
from collections import Counter
from pathlib import Path

from experiments import registry, storage
from experiments.__main__ import main

EXPECTED_METHODS = {"cg_tkd", "tkd", "student_ce", "teacher_ce_100", "kd_offline"}
EXPECTED_COUNTS = {
    "cg_tkd": 45,
    "tkd": 45,
    "student_ce": 15,
    "teacher_ce_100": 15,
    "kd_offline": 45,
}
EXPECTED_DATASETS = {"AlexMI", "BNCI2014001", "BNCI2014001-4", "BNCI2014004", "BNCI2015001"}
ROOT = Path(__file__).resolve().parents[1]


class ReleaseConfigurationTests(unittest.TestCase):
    def test_compact_registry_and_cli_check(self):
        summary = main(["check"])
        self.assertEqual(summary, EXPECTED_COUNTS)
        self.assertEqual(set(registry.METHODS), EXPECTED_METHODS)
        self.assertEqual(
            {p.stem for p in (ROOT / "configs/final").glob("*.yaml")},
            EXPECTED_METHODS | {"wcc", "wcc_p"},
        )
        self.assertEqual(
            {p.stem for p in (ROOT / "configs/datasets").glob("*.yaml")},
            EXPECTED_DATASETS,
        )
        self.assertEqual(
            {p.stem for p in (ROOT / "configs/models").glob("*.yaml")},
            {"adfcnn", "cbramod", "eegnet", "ifnet", "mirepnet", "neurogpt"},
        )
        self.assertEqual(
            {p.stem for p in (ROOT / "configs/protocols").glob("*.yaml")},
            {"fewshot_fixed", "gpu_dispatch", "neurogpt_input", "kd3_final_15001"},
        )

    def test_all_165_entries_are_evidence_aligned(self):
        r = registry.Registry()
        counts = Counter(method for method, _, _ in r.sources)
        self.assertEqual(dict(counts), EXPECTED_COUNTS)
        self.assertEqual(len(r.sources), 165)
        for method, dataset, key in sorted(r.sources):
            resolved = r.resolve(method, dataset, key)
            self.assertEqual(resolved["config_sha256"], r.sources[method, dataset, key]["config_sha256"])
            self.assertRegex(resolved["source_config_sha256"], r"^[0-9a-f]{64}$")
            expected_seeds = [0, 1, 2] if (
                dataset == "BNCI2015001" and key.endswith("eegnet")
                and method in ("student_ce", "cg_tkd", "tkd", "kd_offline")
            ) else [666, 667, 668]
            self.assertEqual(resolved["protocol"]["seeds"], expected_seeds)
            self.assertIn(dataset, EXPECTED_DATASETS)

    def test_cg_tkd_matches_its_no_csp_control_and_student_recipes(self):
        r = registry.Registry()
        for dataset in sorted(EXPECTED_DATASETS):
            p_entries = r.docs["cg_tkd"]["entries"][dataset]
            w_entries = r.docs["tkd"]["entries"][dataset]
            self.assertEqual(set(p_entries), set(w_entries))
            for key in sorted(p_entries):
                p = r.resolve("cg_tkd", dataset, key)
                w = r.resolve("tkd", dataset, key)
                self.assertEqual(p["native"], w["native"])
                self.assertEqual(p["protocol"], w["protocol"])
                self.assertEqual(p["fusion"], w["fusion"])
                p_params = dict(p["params"])
                self.assertEqual(p_params.pop("csp_strength"), 2.0)
                self.assertEqual(p_params, w["params"])
                self.assertEqual(p["native"][key.split("_")[0]]["epochs"], 100)
                self.assertEqual(
                    p["native"][key.split("_")[1]]["epochs"],
                    50 if dataset == "BNCI2015001" and key.endswith("eegnet") else 100,
                )

                kd = r.resolve("kd_offline", dataset, key)
                student = key.split("_")[1]
                supervised = r.resolve("student_ce", dataset, student)
                self.assertEqual(kd["native"][student], supervised["native"][student])
                self.assertEqual(kd["native"][key.split("_")[0]]["epochs"], 10)
                self.assertEqual(
                    kd["native"][student]["epochs"],
                    50 if dataset == "BNCI2015001" and student == "eegnet" else 100,
                )

    def test_report_guard_resolves_relative_paths_without_writing(self):
        expected = (storage.REPORTS_ROOT / "wcc_p_beta30_outer_v1/accuracy.csv").resolve(strict=False)
        for value in (
            "wcc_p_beta30_outer_v1/accuracy.csv",
            "results/wcc_p_beta30_outer_v1/accuracy.csv",
        ):
            with self.subTest(path=value):
                self.assertEqual(storage.require_report_output(value), expected)
        with self.assertRaises(ValueError):
            storage.require_report_output("../outside.csv")
        with self.assertRaises(ValueError):
            storage.require_report_output("/tmp/outside.csv")

    def test_configuration_files_have_no_machine_specific_paths(self):
        paths = [p for p in (ROOT / "configs").rglob("*") if p.is_file() and p.suffix in {".yaml", ".yml", ".csv"}]
        forbidden = ("/data1/", "/data/", "/home/lixinli/", "/Users/")
        for path in paths:
            content = path.read_text(encoding="utf-8")
            for token in forbidden:
                self.assertNotIn(token, content, f"{token} in {path.relative_to(ROOT)}")
        for path in (ROOT / "configs/datasets").glob("*.yaml"):
            import yaml
            doc = yaml.safe_load(path.read_text(encoding="utf-8"))
            if "loso" in doc:
                self.assertFalse(Path(doc["loso"]["source_directory"]).is_absolute())
                self.assertFalse({"input_root", "teacher_target_root", "result_root"} & set(doc["loso"]))
        matrix = __import__("yaml").safe_load((ROOT / "configs/protocols/neurogpt_input.yaml").read_text(encoding="utf-8"))
        def find_path(value):
            if isinstance(value, dict):
                for key, child in value.items():
                    if key == "path": return child
                    found = find_path(child)
                    if found is not None: return found
            elif isinstance(value, list):
                for child in value:
                    found = find_path(child)
                    if found is not None: return found
            return None
        self.assertEqual(find_path(matrix), "${NEUROGPT_CHANNEL_MATRIX}")

    def test_evidence_files_keep_provenance_without_machine_paths(self):
        with (ROOT / "configs/verified.csv").open(newline="", encoding="utf-8") as f:
            verified = list(csv.DictReader(f))
        self.assertEqual(len(verified), 120)
        self.assertEqual(
            Counter(row["method"] for row in verified),
            Counter({"tkd": 45, "student_ce": 15, "teacher_ce_100": 15, "kd_offline": 45}),
        )
        with (ROOT / "configs/cg_tkd_recipes.csv").open(newline="", encoding="utf-8") as f:
            recipes = list(csv.DictReader(f))
        self.assertEqual(len(recipes), 45)
        self.assertTrue(all(row["method"] == "cg_tkd" for row in recipes))
        self.assertEqual({row["dataset"] for row in recipes}, EXPECTED_DATASETS)
        for row in verified + recipes:
            self.assertRegex(row["config_sha256"], r"^[0-9a-f]{64}$")
            self.assertRegex(row["source_config_sha256"], r"^[0-9a-f]{64}$")
            source = row["source"]
            self.assertFalse(source.startswith("/"), source)
            self.assertFalse(any(token in source for token in ("/data1/", "/home/", "/Users/")), source)
            self.assertNotIn("wcc_linear_post", source)
        for row in recipes:
            self.assertRegex(row["strength_source_sha256"], r"^[0-9a-f]{64}$")
            self.assertEqual(
                row["strength_source"],
                "docs/reproducibility.md#cgtkd-and-tkd-implementation-boundary",
            )


if __name__ == "__main__":
    unittest.main()
