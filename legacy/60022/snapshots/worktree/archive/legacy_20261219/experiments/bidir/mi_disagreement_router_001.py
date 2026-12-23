"""Exploratory subject-held-out routing on calibration-internal predictions only."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import t as student_t
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from experiments.storage import require_report_output


# Fixed before inspecting routing outcomes. Physical features use no trial labels.
BAND_SUFFIXES = (
    "log_power_c3", "log_power_c4", "log_power_mean_c3_c4",
    "c3_minus_c4", "abs_c3_minus_c4", "window_sd_c3", "window_sd_c4",
    "window_sd_difference", "window_sign_consistency",
)
EEG = [f"{band}_{suffix}" for band in ("mu", "beta") for suffix in BAND_SUFFIXES] + [
    "mu_sensorimotor_minus_posterior", "beta_sensorimotor_minus_posterior",
    "mu_sensorimotor_minus_other", "beta_sensorimotor_minus_other",
    "global_peak_to_peak_uv", "global_max_abs_uv", "global_extreme_fraction_6mad",
    "relative_power_1_4", "relative_power_40_75", "spectral_entropy_1_75",
    "cov_top_eigen_fraction", "cov_effective_rank",
]
METHODS = ("identity", "eeg", "identity_eeg", "identity_eeg_signed", "identity_template")
CAT = ["teacher", "student", "pair_direction"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def uid_weights(frame):
    return 1.0 / frame.groupby(["subject", "uid"], sort=False)["uid"].transform("size").to_numpy()


def read_inputs(source):
    p = pd.read_csv(source / "pairs.csv", dtype={"uid": str})
    e = pd.read_csv(source / "trials.csv", dtype={"uid": str})
    r = pd.read_csv(source / "fold_reference.csv", dtype={"uid": str})
    keys = ["subject", "seed", "teacher", "student", "uid"]
    assert len(p) == 3402 and not p.duplicated(keys).any()
    assert not e.duplicated(["subject", "uid"]).any()
    assert not r.duplicated(["subject", "seed", "uid"]).any()
    assert set(p.subject) == set(range(1, 10)) and set(p.seed) == {666, 667, 668}
    assert p.groupby(["subject", "seed", "teacher", "student"]).size().eq(14).all()
    assert p.groupby(["subject", "seed"]).uid.nunique().eq(14).all()
    for side in ("teacher", "student"):
        assert p[f"{side}_pred"].isin([0, 1]).all()
        assert np.array_equal(p[f"{side}_correct"].astype(bool), p[f"{side}_pred"].eq(p.true_label))
    tc, sc = p.teacher_correct.astype(bool), p.student_correct.astype(bool)
    groups = np.select([tc & sc, tc & ~sc, ~tc & sc], ["both_correct", "teacher_only", "student_only"], "both_wrong")
    assert np.array_equal(groups, p.group)
    assert pd.Series(groups).value_counts().to_dict() == {
        "both_correct": 1835, "teacher_only": 706, "student_only": 499, "both_wrong": 362
    }
    assert np.array_equal(p.teacher_pred.ne(p.student_pred), tc ^ sc)
    # Select only explicitly permitted inputs; reference truth-derived columns never enter features.
    assert set(EEG).issubset(e.columns), sorted(set(EEG) - set(e.columns))
    e = e[["subject", "uid", *EEG]]
    r = r[["subject", "seed", "uid", "reference_distance_0", "reference_distance_1"]]
    p = p.merge(e, on=["subject", "uid"], how="left", validate="many_to_one")
    p = p.merge(r, on=["subject", "seed", "uid"], how="left", validate="many_to_one")
    assert p[[*EEG, "reference_distance_0", "reference_distance_1"]].notna().all().all()
    assert np.isfinite(p[[*EEG, "reference_distance_0", "reference_distance_1"]].to_numpy()).all()
    p["disagreement"] = p.teacher_pred.ne(p.student_pred)
    p["pair_direction"] = (p.teacher.astype(str) + "/" + p.student.astype(str) + "/"
                           + p.teacher_pred.astype(str) + "/" + p.student_pred.astype(str))
    sign = 2 * p.teacher_pred.to_numpy() - 1
    p["signed_mu"] = sign * p.mu_c3_minus_c4
    p["signed_beta"] = sign * p.beta_c3_minus_c4
    p["template_evidence"] = sign * (p.reference_distance_0 - p.reference_distance_1)
    logits = p[["t_logit_0", "t_logit_1", "s_logit_0", "s_logit_1"]].to_numpy()
    assert np.array_equal(logits[:, :2].argmax(1), p.teacher_pred)
    assert np.array_equal(logits[:, 2:].argmax(1), p.student_pred)
    fused = (softmax(logits[:, :2], axis=1) + softmax(logits[:, 2:], axis=1)).argmax(1)
    p["fusion_pred"] = fused
    return p


def fit_predict(train, test, method):
    use_cat = method != "eeg"
    numeric = []
    if method in ("eeg", "identity_eeg", "identity_eeg_signed"):
        numeric += EEG
    if method == "identity_eeg_signed":
        numeric += ["signed_mu", "signed_beta"]
    if method == "identity_template":
        numeric += ["template_evidence"]
    weights = uid_weights(train)
    a, b = [], []
    if use_cat:
        enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        a.append(enc.fit_transform(train[CAT]))
        b.append(enc.transform(test[CAT]))
    if numeric:
        scaler = StandardScaler()
        a.append(scaler.fit_transform(train[numeric], sample_weight=weights))
        b.append(scaler.transform(test[numeric]))
    clf = LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", max_iter=2000, tol=1e-8)
    clf.fit(np.column_stack(a), train.teacher_correct.astype(int), sample_weight=weights)
    assert clf.n_iter_.max() < 2000
    return clf.predict_proba(np.column_stack(b))[:, 1]


def subject_metrics(frame, method):
    dis = frame[frame.disagreement]
    w = uid_weights(dis)
    y = dis.teacher_correct.astype(int)
    prob = dis[f"{method}_prob"].to_numpy()
    auc = roc_auc_score(y, prob, sample_weight=w) if y.nunique() == 2 else np.nan
    hit = np.average((prob >= .5) == y.to_numpy(), weights=w)
    rows = []
    for _, g in frame.groupby(["seed", "teacher", "student"], sort=False):
        if g.true_label.nunique() != 2:
            raise ValueError("A group lacks one class")
        rows.append([balanced_accuracy_score(g.true_label, g[c]) * 100 for c in
                     [f"{method}_pred", "teacher_pred", "student_pred", "fusion_pred"]])
    ba, teacher, student, fusion = np.mean(rows, axis=0)
    return dict(auc=auc, disagreement_hit_pct=hit * 100, ba_pct=ba, teacher_ba_pct=teacher,
                student_ba_pct=student, fusion_ba_pct=fusion, minus_teacher_pp=ba-teacher,
                minus_fusion_pp=ba-fusion)


def summarize(subjects):
    out = []
    for method, g in subjects.groupby("method", sort=False):
        for metric in [c for c in g.columns if c not in ("method", "subject")]:
            x = g[metric].dropna().to_numpy()
            n = len(x)
            half = student_t.ppf(.975, n-1) * x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
            out.append(dict(method=method, metric=metric, n_subjects=n, mean=x.mean(),
                            ci_low=x.mean()-half, ci_high=x.mean()+half))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--reports", type=Path, required=True)
    ap.add_argument("--details", type=Path, required=True)
    args = ap.parse_args()
    p = read_inputs(args.source)
    for method in METHODS:
        p[f"{method}_prob"] = np.nan
        for subject in sorted(p.subject.unique()):
            train = p[(p.subject != subject) & p.disagreement]
            test = p[(p.subject == subject) & p.disagreement]
            p.loc[test.index, f"{method}_prob"] = fit_predict(train, test, method)
        dis = p.disagreement
        p[f"{method}_pred"] = np.where(dis & (p[f"{method}_prob"] < .5), p.student_pred, p.teacher_pred)
    subject_rows = []
    for method in METHODS:
        for subject, g in p.groupby("subject"):
            subject_rows.append(dict(method=method, subject=subject, **subject_metrics(g, method)))
    subject_table = pd.DataFrame(subject_rows)
    summary = summarize(subject_table)
    require_report_output(args.reports / "summary.csv").parent.mkdir(parents=True, exist_ok=False)
    args.details.mkdir(parents=True, exist_ok=False)
    subject_table.to_csv(args.reports / "subject_metrics.csv", index=False)
    summary.to_csv(args.reports / "summary.csv", index=False)
    # Paired contrasts against identity, with subject as the unit of uncertainty.
    contrasts = []
    base = subject_table[subject_table.method.eq("identity")].set_index("subject")
    for method in METHODS[1:]:
        g = subject_table[subject_table.method.eq(method)].set_index("subject")
        for metric in ("auc", "disagreement_hit_pct", "ba_pct"):
            d = (g[metric] - base[metric]).dropna().to_numpy()
            n = len(d)
            half = student_t.ppf(.975, n-1) * d.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
            contrasts.append(dict(method=method, reference="identity", metric=metric, n_subjects=n,
                                  mean=d.mean(), ci_low=d.mean()-half, ci_high=d.mean()+half))
    pd.DataFrame(contrasts).to_csv(args.reports / "paired_vs_identity.csv", index=False)
    keep = ["subject", "seed", "teacher", "student", "uid", "true_label", "teacher_pred",
            "student_pred", "fusion_pred", "group", "disagreement"]
    keep += [f"{m}_{x}" for m in METHODS for x in ("prob", "pred")]
    p[keep].to_csv(args.details / "routing_predictions.csv", index=False)
    audit = dict(status="PASS", rows=len(p), unique_subject_uid=len(p[["subject", "uid"]].drop_duplicates()),
                 disagreement_rows=int(p.disagreement.sum()), methods=list(METHODS), eeg_features=EEG,
                 source_sha256={f: digest(args.source/f) for f in ("pairs.csv", "trials.csv", "fold_reference.csv")},
                 config=dict(C=1, penalty="l2", threshold=.5, scaler="weighted training-only",
                             uid_weight="1 / disagreement rows per subject and UID",
                             template="teacher_sign * (distance_0 - distance_1)",
                             evaluation="subject-held-out exploratory; no outer test"))
    (args.reports / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: audit[k] for k in ("status", "rows", "unique_subject_uid", "disagreement_rows")}))


if __name__ == "__main__":
    main()
