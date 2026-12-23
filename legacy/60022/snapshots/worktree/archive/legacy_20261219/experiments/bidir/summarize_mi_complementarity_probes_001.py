import argparse
import csv
from pathlib import Path

import numpy as np

from experiments.bidir.analyze_mi_discriminative_complementarity_001 import (
    TEACHERS, STUDENTS, SEEDS, ba, gram, load, ridge, summary, write_csv,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--analysis", type=Path, required=True)
    args = ap.parse_args()
    target = args.analysis / "supplement"
    target.mkdir(exist_ok=False)
    with (args.analysis / "metric_records.csv").open(encoding="utf-8") as f:
        original = list(csv.DictReader(f))
    rows = []
    for subject in range(1, 10):
        for seed in SEEDS:
            root = args.features / ("s%d_seed%d" % (subject, seed))
            blocks = {}
            for name in TEACHERS + STUDENTS:
                data = load(root / (name + ".npz"))
                k, kv = gram(data["train_features"], data["val_features"])
                y = data["train_y"].reshape(-1).astype(int)
                v = data["val_y"].reshape(-1).astype(int)
                blocks[name] = (k, kv, ridge(k, kv, y))
            for teacher in TEACHERS:
                for student in STUDENTS:
                    matches = [r for r in original if int(r["subject"]) == subject and int(r["seed"]) == seed
                               and r["teacher"] == teacher and r["student"] == student]
                    assert len(matches) == 1
                    orig = matches[0]
                    kt, vt, st = blocks[teacher]
                    ks, vs, ss = blocks[student]
                    sj = ridge((kt + ks) / 2, (vt + vs) / 2, y)
                    sm = (st + ss) / 2
                    scores = dict(teacher=st, student=ss, joint=sj, mean=sm)
                    for name, z in scores.items():
                        assert abs(ba(v, z > 0) - float(orig["probe_" + name])) < 1e-8
                    row = dict(subject=subject, seed=seed, teacher=teacher, student=student)
                    for name in ("teacher", "student", "joint"):
                        row["probe_mean_minus_" + name] = float(orig["probe_mean"]) - float(orig["probe_" + name])
                    for name, z in scores.items():
                        row["probe_" + name + "_score_rms"] = float(np.sqrt(np.mean(z ** 2)))
                        row["probe_" + name + "_score_abs_mean"] = float(np.mean(np.abs(z)))
                        row["probe_" + name + "_score_std"] = float(np.std(z))
                    rows.append(row)
    write_csv(target / "probe_records.csv", rows)
    write_csv(target / "probe_summary.csv", summary(rows))
    print("Completed", len(rows), "probe records", flush=True)


if __name__ == "__main__":
    main()
