import argparse
import itertools
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

PHYSICAL = (
    "mu_log_power_c3", "mu_log_power_c4", "mu_log_power_mean_c3_c4",
    "mu_c3_minus_c4", "mu_abs_c3_minus_c4", "mu_window_sd_c3",
    "mu_window_sd_c4", "mu_window_sd_difference", "mu_window_sign_consistency",
    "beta_log_power_c3", "beta_log_power_c4", "beta_log_power_mean_c3_c4",
    "beta_c3_minus_c4", "beta_abs_c3_minus_c4", "beta_window_sd_c3",
    "beta_window_sd_c4", "beta_window_sd_difference", "beta_window_sign_consistency",
    "mu_sensorimotor_minus_posterior", "beta_sensorimotor_minus_posterior",
    "mu_sensorimotor_minus_other", "beta_sensorimotor_minus_other",
    "global_peak_to_peak_uv", "global_max_abs_uv", "global_extreme_fraction_6mad",
    "relative_power_1_4", "relative_power_40_75", "spectral_entropy_1_75",
    "cov_top_eigen_fraction", "cov_effective_rank",
)
REFERENCE = ("mu_ipsi_minus_contra", "beta_ipsi_minus_contra", "reference_margin", "reference_correct")
METRICS = PHYSICAL + REFERENCE
GROUPS = ("teacher_only", "student_only", "both_correct", "both_wrong")
CONTRASTS = (
    ("teacher_only", "student_only"), ("teacher_only", "both_correct"),
    ("student_only", "both_correct"), ("teacher_only", "both_wrong"),
    ("student_only", "both_wrong"), ("both_correct", "both_wrong"),
)
STRATA = ["subject", "seed", "teacher", "student", "true_label"]


@lru_cache(None)
def signs(n):
    return np.asarray(list(itertools.product((-1., 1.), repeat=n)))


def infer(x):
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2:
        return dict(n_subjects=n, effect=np.nan, ci_low=np.nan, ci_high=np.nan,
                    p_sign=np.nan, positive=np.nan, tie=np.nan, negative=np.nan)
    mean = float(x.mean())
    half = float(t.ppf(.975, n - 1) * x.std(ddof=1) / np.sqrt(n))
    p = float(np.mean(np.abs(signs(n) @ x) >= abs(x.sum()) - 1e-12))
    return dict(n_subjects=n, effect=mean, ci_low=mean-half, ci_high=mean+half,
                p_sign=p, positive=int((x > 1e-12).sum()), tie=int((abs(x) <= 1e-12).sum()),
                negative=int((x < -1e-12).sum()))


def bh(p):
    p = np.asarray(p, dtype=float)
    q = np.full(len(p), np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    order = valid[np.argsort(p[valid])]
    if len(order):
        adj = p[order] * len(order) / np.arange(1, len(order)+1)
        q[order] = np.minimum(1, np.minimum.accumulate(adj[::-1])[::-1])
    return q


def zscore(frame, by, cols):
    out = frame.copy()
    for col in cols:
        mu = out.groupby(by, dropna=False)[col].transform("mean")
        sd = out.groupby(by, dropna=False)[col].transform("std")
        out["z_" + col] = (out[col] - mu) / sd.where(sd > 1e-12)
    return out


def scope_data(data):
    yield "overall", data
    for name in ("teacher", "student"):
        for value, part in data.groupby(name, sort=True):
            yield name + ":" + str(value), part
    for (teacher, student), part in data.groupby(["teacher", "student"], sort=True):
        yield "pair:" + str(teacher) + "/" + str(student), part
    for value, part in data.groupby("true_label", sort=True):
        yield "hand:" + str(value), part


def contrasts(data, strata, scope, family_prefix):
    raw = list(METRICS)
    zs = ["z_" + m for m in METRICS]
    agg = data.groupby(strata + ["group"], sort=True)[raw + zs].agg(["mean", "count"])
    means = agg.xs("mean", axis=1, level=1)
    counts = agg.xs("count", axis=1, level=1)
    candidate = len(data[strata].drop_duplicates())
    summary, subjects = [], []
    for a, b in CONTRASTS:
        if a not in means.index.get_level_values("group") or b not in means.index.get_level_values("group"):
            continue
        ma, mb = means.xs(a, level="group"), means.xs(b, level="group")
        ca, cb = counts.xs(a, level="group"), counts.xs(b, level="group")
        delta = ma.subtract(mb)
        for metric in METRICS:
            zcol = "z_" + metric
            valid = delta[zcol].notna() & delta[metric].notna()
            d = delta.loc[valid, [metric, zcol]]
            if d.empty:
                continue
            per = d.groupby(level="subject").mean()
            result = infer(per[zcol].values)
            n1 = ca.reindex(d.index)[metric].sum()
            n2 = cb.reindex(d.index)[metric].sum()
            family = family_prefix + ":" + a + "-" + b if family_prefix == "overall" or family_prefix == "uid" else family_prefix
            summary.append(dict(scope=scope, contrast=a+"-"+b, metric=metric,
                                metric_type="physical" if metric in PHYSICAL else "label_dependent",
                                family=family, candidate_strata=candidate, matched_strata=len(d),
                                records_a=int(n1), records_b=int(n2),
                                raw_effect=float(per[metric].mean()), **result))
            for subject, row in per.iterrows():
                used = d.xs(subject, level="subject", drop_level=False)
                subjects.append(dict(scope=scope, contrast=a+"-"+b, metric=metric, subject=subject,
                                     matched_strata=len(used), raw_effect=row[metric], effect=row[zcol]))
    return summary, subjects


def hand_stats(data):
    strata = data.groupby(STRATA[:-1] + ["group", "true_label"]).size().unstack("true_label", fill_value=0)
    if 0 not in strata.columns or 1 not in strata.columns:
        raise ValueError("Expected two hands")
    strata["fraction_left"] = strata[0] / (strata[0] + strata[1])
    rows = []
    for group in GROUPS:
        try:
            s = strata.xs(group, level="group")["fraction_left"]
        except KeyError:
            continue
        per = s.groupby(level="subject").mean()
        rows.append(dict(group=group, left_fraction=float(per.mean()), **infer(per.values - .5)))
    return rows


def uid_overlap(data):
    rows = []
    for subject, part in [("overall", data)] + [(str(k), v) for k, v in data.groupby("subject")]:
        membership = part.groupby(["subject","uid"])["group"].agg(lambda x: set(x))
        for a, b in itertools.combinations(GROUPS, 2):
            rows.append(dict(subject=subject, group_a=a, group_b=b, unique_trials=len(membership),
                             in_a=sum(a in x for x in membership), in_b=sum(b in x for x in membership),
                             in_both=sum(a in x and b in x for x in membership),
                             only_a=sum(a in x and b not in x for x in membership),
                             only_b=sum(b in x and a not in x for x in membership)))
    return pd.DataFrame(rows)


def shared_patterns(summary):
    table = pd.DataFrame(summary)
    table = table[(table.scope == "overall")]
    lookup = table.set_index(["metric", "contrast"])
    rows = []
    for metric in METRICS:
        row = dict(metric=metric, metric_type="physical" if metric in PHYSICAL else "label_dependent")
        for a, b in CONTRASTS[1:5]:
            contrast = a + "-" + b
            if (metric, contrast) not in lookup.index:
                continue
            item = lookup.loc[(metric, contrast)]
            row[contrast + "_effect"] = item.effect
            row[contrast + "_q"] = item.q_bh
        for anchor in ("both_correct", "both_wrong"):
            a, b = "teacher_only-"+anchor, "student_only-"+anchor
            ea, eb = row.get(a+"_effect", np.nan), row.get(b+"_effect", np.nan)
            qa, qb = row.get(a+"_q", np.nan), row.get(b+"_q", np.nan)
            row["shared_direction_"+anchor] = "higher" if ea > 0 and eb > 0 else "lower" if ea < 0 and eb < 0 else "mixed"
            row["both_fdr_"+anchor] = bool(qa < .05 and qb < .05 and ea*eb > 0)
        rows.append(row)
    return pd.DataFrame(rows)


def forest(table, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = table[(table.scope == "overall") & (table.contrast == "teacher_only-student_only")].copy()
    rows["order"] = rows.metric.map({m:i for i,m in enumerate(METRICS)})
    rows = rows.sort_values("order")
    fig, ax = plt.subplots(figsize=(11, max(10, len(rows)*.36)))
    y = np.arange(len(rows))[::-1]
    for yi, (_, row) in zip(y, rows.iterrows()):
        color = "#176b87" if row.q_bh < .05 else "#758490"
        ax.errorbar(row.effect, yi, xerr=[[row.effect-row.ci_low], [row.ci_high-row.effect]],
                    fmt="o", color=color, capsize=2, markersize=4)
        ax.text(1.01, yi, "q<.05" if row.q_bh < .05 else "", transform=ax.get_yaxis_transform(),
                va="center", fontsize=8, color=color)
    labels = [m.replace("_", " ").replace("mu ", "Mu ").replace("beta ", "Beta ") for m in rows.metric]
    ax.set_yticks(y, labels, fontsize=8)
    ax.axvline(0, color="black", linewidth=.8)
    ax.grid(axis="x", alpha=.22)
    for i, typ in enumerate(rows.metric_type):
        if i == 0 or typ != rows.metric_type.iloc[i-1]:
            ax.axhline(y[i]+.5, color="#aaaaaa", linewidth=.8)
    ax.set_xlabel("Teacher-only minus student-only (within-subject SD units)")
    ax.set_title("BNCI2014001 calibration: paired EEG differences\n95% t intervals across subjects; blue marks BH q < 0.05")
    fig.tight_layout(rect=(0,0,.95,1))
    fig.savefig(target / "teacher_vs_student_effects.png", dpi=200, bbox_inches="tight")
    fig.savefig(target / "teacher_vs_student_effects.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    pairs = pd.read_csv(args.input / "pairs.csv", dtype={"uid":str})
    trials = pd.read_csv(args.input / "trials.csv", dtype={"uid":str})
    ref = pd.read_csv(args.input / "fold_reference.csv", dtype={"uid":str})
    assert len(pairs) == 3402
    assert not pairs.duplicated(["subject","seed","teacher","student","uid"]).any()
    assert not trials.duplicated(["subject","uid"]).any()
    assert not ref.duplicated(["subject","seed","uid"]).any()
    assert set(pairs.subject) == set(range(1,10))
    assert set(pairs.seed) == {666,667,668}
    tc = pairs.teacher_pred == pairs.true_label
    sc = pairs.student_pred == pairs.true_label
    expected = np.select([tc & sc, tc & ~sc, ~tc & sc], ["both_correct","teacher_only","student_only"], default="both_wrong")
    assert np.array_equal(expected, pairs.group.values)
    assert pairs.group.value_counts().to_dict() == {"both_correct":1835,"teacher_only":706,"student_only":499,"both_wrong":362}
    assert set(PHYSICAL).issubset(trials.columns), set(PHYSICAL)-set(trials.columns)
    assert set(REFERENCE).issubset(ref.columns), set(REFERENCE)-set(ref.columns)
    trials = zscore(trials[["subject","uid"]+list(PHYSICAL)], ["subject"], PHYSICAL)
    ref = zscore(ref[["subject","seed","uid"]+list(REFERENCE)], ["subject","seed"], REFERENCE)
    data = pairs[STRATA+["uid","group"]].merge(trials, on=["subject","uid"], validate="many_to_one")
    data = data.merge(ref, on=["subject","seed","uid"], validate="many_to_one")
    assert len(data) == len(pairs)
    all_summary, all_subjects = [], []
    for scope, part in scope_data(data):
        family = "overall" if scope == "overall" else "hand" if scope.startswith("hand:") else "model"
        a, b = contrasts(part, STRATA, scope, family)
        all_summary.extend(a)
        all_subjects.extend(b)
    cols = list(METRICS) + ["z_"+m for m in METRICS]
    uid = data.groupby(["subject","true_label","uid","group"], as_index=False)[cols].mean()
    # Average unique UIDs within each hand and group, then compare hands equally.
    uid_hand = uid.groupby(["subject","true_label","group"], as_index=False)[cols].mean()
    a, b = contrasts(uid_hand, ["subject","true_label"], "uid_equal", "uid")
    for item in a:
        ca, cb = item["contrast"].split("-")
        metric = item["metric"]
        item["records_a"] = int(uid.loc[uid.group == ca, metric].notna().sum())
        item["records_b"] = int(uid.loc[uid.group == cb, metric].notna().sum())
    all_summary.extend(a)
    all_subjects.extend(b)
    table = pd.DataFrame(all_summary)
    table["q_bh"] = table.groupby("family")["p_sign"].transform(lambda x: bh(x.values))
    table.to_csv(args.output / "summary.csv", index=False)
    pd.DataFrame(all_subjects).to_csv(args.output / "subject_effects.csv", index=False)
    shared_patterns(table).to_csv(args.output / "shared_patterns.csv", index=False)
    pd.DataFrame(hand_stats(data)).to_csv(args.output / "hand_distribution.csv", index=False)
    uid_overlap(data).to_csv(args.output / "uid_overlap.csv", index=False)
    with (args.output / "audit.json").open("w") as f:
        json.dump(dict(records=len(data), unique_trials=int(data[["subject","uid"]].drop_duplicates().shape[0]),
                       physical_metrics=len(PHYSICAL), reference_metrics=len(REFERENCE),
                       source_sha256={name: hashlib.sha256((args.input / name).read_bytes()).hexdigest() for name in ("pairs.csv","trials.csv","fold_reference.csv")},
                       standardization="physical: within subject unique trials; reference: within subject seed unique validation trials; sample SD",
                       primary="equal stratum differences within subject, subject-level t intervals and exact two-sided sign flips",
                       uid_sensitivity="average repeated UID within group, then equal UIDs per hand, then equal hands per subject",
                       fdr="overall and UID each contrast separately; model scopes pooled, hand scopes pooled",
                       caveat="sign-flip inference assumes subject-level sign symmetry; descriptive observational associations"), f, indent=2)
    forest(table, args.output)
    print("Completed", len(table), "summary rows", flush=True)


if __name__ == "__main__":
    main()
