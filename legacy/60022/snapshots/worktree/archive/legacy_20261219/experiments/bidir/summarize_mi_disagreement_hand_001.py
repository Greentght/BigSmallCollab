import argparse
from pathlib import Path

import pandas as pd

from experiments.bidir.analyze_mi_disagreement_eeg_001 import GROUPS, bh, infer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(exist_ok=False)
    data = pd.read_csv(args.input / "pairs.csv")
    data["left"] = (data.true_label == 0).astype(float)
    by = ["subject","seed","teacher","student"]
    wide = data.groupby(by + ["group"])["left"].mean().unstack("group")
    rows, effects = [], []
    for g in GROUPS:
        per = wide[g].groupby(level="subject").mean() - .5
        rows.append(dict(contrast=g+"-half", **infer(per.dropna().values)))
        for sub, v in per.dropna().items():
            effects.append(dict(contrast=g+"-half", subject=sub, effect=v))
    both = wide[["teacher_only","student_only"]].dropna()
    per = (both.teacher_only - both.student_only).groupby(level="subject").mean()
    rows.append(dict(contrast="teacher_only-student_only", **infer(per.values)))
    for sub, v in per.items():
        effects.append(dict(contrast="teacher_only-student_only", subject=sub, effect=v))
    out = pd.DataFrame(rows)
    out["q_bh"] = bh(out.p_sign.values)
    out.to_csv(args.output / "summary.csv", index=False)
    pd.DataFrame(effects).to_csv(args.output / "subject_effects.csv", index=False)
    print("Completed hand sensitivity", len(both), flush=True)


if __name__ == "__main__":
    main()
