import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import experiments.bidir.report_wcc_perwin_tune as report
from experiments.bidir.report_wcc_perwin_tune import BASE, GRID, choose, select_folds, ba, interval
import numpy as np

class PerWinReportTests(unittest.TestCase):
    def test_ties_prefer_original(self):
        self.assertEqual(choose(GRID, {c: 70.0 for c in GRID}), BASE)

    def test_heldout_cannot_change_own_selection(self):
        alt = (0.25, 0.25, 1.0)
        scores = {s: {c: 50.0 for c in GRID} for s in (1, 2, 3)}
        scores[2][alt] = scores[3][alt] = 80.0
        selected = select_folds(scores, (1, 2, 3), GRID)[1]
        scores[1] = {c: 100.0 if c == BASE else 0.0 for c in GRID}
        self.assertEqual(selected, alt)
        self.assertEqual(select_folds(scores, (1, 2, 3), GRID)[1], alt)

    def test_balanced_accuracy_not_pooled(self):
        y = np.array([0, 0, 0, 1])
        z = np.array([[1, 0]] * 4)
        self.assertEqual(ba(y, z), 50.0)

    def test_report_end_to_end(self):
        counts = {"BNCI2014001": 3}
        vals = {"BNCI2014001": {(s,z): {c: 50. + c[2] for c in GRID}
                              for s in range(1,4) for z in report.SEEDS}}
        refs = {"BNCI2014001": {(s,z): {"native": 51., "teacher": 52.}
                              for s in range(1,4) for z in report.SEEDS}}
        with TemporaryDirectory() as tmp:
            with patch.object(report, "COUNTS", counts), patch.object(report, "REPORT", Path(tmp)), \
                 patch.object(report, "require_report_output"), \
                 patch.object(report, "load", return_value=({}, vals, refs, [])):
                report.run()
            self.assertTrue((Path(tmp) / "report.md").is_file())
            self.assertTrue((Path(tmp) / "paired_contrasts.csv").is_file())
            self.assertTrue((Path(tmp) / "final_candidates.csv").is_file())

    def test_interval_constant(self):
        self.assertEqual(interval([2., 2., 2.]), (2., 2., 2.))

if __name__ == "__main__":
    unittest.main()

