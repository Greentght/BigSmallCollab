import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.bidir.analyze_mi_disagreement_eeg_001 import bh, infer, zscore, STRATA


def estimate(data, strata, metrics, family):
    means = data.groupby(strata + ["group"])[metrics].mean()
    counts = data.groupby(strata + ["group"])[metrics].count()
    a, b = means.xs("teacher_only", level="group"), means.xs("student_only", level="group")
    ca, cb = counts.xs("teacher_only", level="group"), counts.xs("student_only", level="group")
    d = a.subtract(b)
    rows, subjects = [], []
    for name in metrics:
        v = d[[name]].dropna()
        per = v.groupby(level="subject")[name].mean()
        if not len(per):
            continue
        rows.append(dict(family=family, metric=name, matched_strata=len(v),
                         records_teacher=int(ca.reindex(v.index)[name].sum()),
                         records_student=int(cb.reindex(v.index)[name].sum()), **infer(per.values)))
        for sub, val in per.items():
            subjects.append(dict(family=family, metric=name, subject=sub, effect=val))
    return rows, subjects


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(exist_ok=False)
    pairs = pd.read_csv(args.input / "pairs.csv", dtype={"uid":str})
    trials = pd.read_csv(args.input / "trials.csv", dtype={"uid":str, "run":str})
    trials = trials[["subject","uid","run","event_ordinal"]].copy()
    assert not trials.duplicated(["subject","uid"]).any()
    run_levels = sorted(trials.run.unique())
    run_names = ["run_" + str(r) + "_fraction" for r in run_levels]
    for r, name in zip(run_levels, run_names):
        trials[name] = (trials.run == r).astype(float) * 100
    trials = zscore(trials, ["subject"], ["event_ordinal"])
    trials = zscore(trials, ["subject","run"], ["event_ordinal"])
    # Preserve distinct within-subject and within-subject/run standardizations.
    mu = trials.groupby("subject")["event_ordinal"].transform("mean")
    sd = trials.groupby("subject")["event_ordinal"].transform("std")
    trials["event_subject_sd"] = (trials.event_ordinal - mu) / sd.where(sd > 1e-12)
    trials["event_subject_run_sd"] = trials["z_event_ordinal"]
    data = pairs[STRATA + ["uid","group"]].merge(trials, on=["subject","uid"], validate="many_to_one")
    rows, subs = estimate(data, STRATA, run_names + ["event_subject_sd","event_subject_run_sd"], "run_and_event")
    # Match on run as well for the within-run position sensitivity.
    a, b = estimate(data, STRATA + ["run"], ["event_subject_run_sd"], "within_run_matched")
    rows += a
    subs += b
    tab = pd.DataFrame(rows)
    tab["q_bh"] = tab.groupby("family")["p_sign"].transform(lambda x: bh(x.values))
    tab.to_csv(args.output / "summary.csv", index=False)
    pd.DataFrame(subs).to_csv(args.output / "subject_effects.csv", index=False)
    with (args.output / "audit.json").open("w") as f:
        json.dump(dict(run_levels=run_levels, run_note="nominal IDs; not guaranteed comparable across subjects",
                       ordinal="within subject/session/run original row order, starting at zero",
                       scaling="run proportions in percentage points; event SD across unique trials within subject or subject/run",
                       source_sha256={x:hashlib.sha256((args.input/x).read_bytes()).hexdigest() for x in ("pairs.csv","trials.csv")}), f, indent=2)
    print("Completed timing sensitivity", flush=True)


if __name__ == "__main__":
    main()
