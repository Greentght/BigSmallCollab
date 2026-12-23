#!/usr/bin/env python3
"""Read-only C-batch EEG distillation diagnostics for existing LOSO artifacts.

This script never trains a model. It validates split identities before aligning
trial logits, then treats (dataset, held-out subject) as the resampling unit.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "eeg_distill_batch_c_20261105_v2"
OUT = ROOT / "results" / "diagnostics" / RUN_ID
DISTILL_CSV = Path("/data1/llx/BigSmallcollab/results/loso/distill/distill_kd_wide_fre_band/results_per_run.csv")
NG_KD_ROOT = Path("/data1/llx/BigSmallcollab/results/neurogpt_ifnet_kd_loso/neurogpt_ifnet_kd_wideband_v1")
NG_TEACHER_ROOT = Path("/data1/llx/BigSmallcollab/results/neurogpt_loso/neurogpt_encoder_loso_wideband_v1")
MI_EA_ROOT = ROOT / "results" / "diagnostics" / "mirepnet_teacher_ea_alignment_20261102"
MI_TEACHER_ROOT = Path("/data1/llx/BigSmallcollab/results/distill/mirepnet_t2s_allsets_loso_v1")
CACHE_ROOT = Path("/data1/llx/BigSmallcollab/cache/artifact-loso/model_inputs")
BOOTSTRAP_N = 10_000
BOOTSTRAP_SEED = 20261105
DATASETS = ["BNCI2014004", "BNCI2014001", "BNCI2014001-4", "BNCI2015001", "AlexMI"]
STUDENTS = ["ifnet", "eegnet", "adfcnn"]
MANDATORY_NOTE = (
    "L5：MIRepNet 预训练被试的参与者级重叠未能确认；L6：AlexMI 数据生成端处理未记录；"
    "MIRepNet 教师的原始 LOSO 成绩使用了目标被试无标注数据做 EA；"
    "CBraMod、NeuroGPT 教师未使用 EA；学生均为零校准。"
)
TRAINING_NOTE = (
    "训练被试数：MIRepNet：全部 N−1 源被试；CBraMod/004：7 训练被试 + 1 反馈被试；"
    "NeuroGPT：全部 N−1 源被试。"
)


def sha256_array(value):
    arr = np.asarray(value)
    h = hashlib.sha256()
    h.update(str(arr.dtype).encode("utf-8"))
    h.update(str(tuple(arr.shape)).encode("utf-8"))
    h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def stable_seed(*parts):
    payload = json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def ba(y, pred):
    y = np.asarray(y, dtype=int).reshape(-1)
    pred = np.asarray(pred, dtype=int).reshape(-1)
    classes = np.unique(y)
    return float(np.mean([np.mean(pred[y == c] == c) for c in classes]) * 100.0)


def softmax(logits):
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x, axis=1, keepdims=True)
    p = np.exp(x)
    return p / p.sum(axis=1, keepdims=True)


def subject_boot_ci(values, seed=BOOTSTRAP_SEED):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return (np.nan, np.nan, np.nan, 0)
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(x), size=(BOOTSTRAP_N, len(x)))
    means = x[draw].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return (float(x.mean()), float(lo), float(hi), int(len(x)))


def slope_boot_ci(x, y, seed=BOOTSTRAP_SEED):
    x, y = np.asarray(x, float), np.asarray(y, float)
    good = np.isfinite(x) & np.isfinite(y)
    x, y = x[good], y[good]
    if len(x) < 3 or np.ptp(x) == 0:
        return np.nan, np.nan, np.nan, np.nan, np.nan
    slope = float(stats.linregress(x, y).slope)
    spearman = float(stats.spearmanr(x, y).statistic)
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, len(x), size=(BOOTSTRAP_N, len(x)))
    xb, yb = x[ids], y[ids]
    xc, yc = xb - xb.mean(axis=1, keepdims=True), yb - yb.mean(axis=1, keepdims=True)
    denom = np.square(xc).sum(axis=1)
    valid_slopes = denom > 0
    slopes = (xc * yc).sum(axis=1)[valid_slopes] / denom[valid_slopes]
    if not len(slopes):
        return slope, np.nan, np.nan, spearman, np.nan
    lo, hi = np.quantile(slopes, [0.025, 0.975])
    return slope, float(lo), float(hi), spearman, float(len(slopes) / BOOTSTRAP_N)


def target_identity(dataset, subject, seed):
    """Canonical target sample/trial IDs and labels from the saved NG student output."""
    p = NG_KD_ROOT / dataset / f"subject_{subject:02d}" / f"seed_{seed}" / "student_target_predictions.npz"
    z = load_npz(p)
    return (np.asarray(z["sample_uid"], dtype=np.int64),
            np.asarray(z["trial_uid"]).astype(str),
            np.asarray(z["y"], dtype=int))


def find_distill_row(df, dataset, subject, seed, teacher, student, method):
    q = df[(df.dataset == dataset) & (df.subject.astype(int) == int(subject)) &
           (df.seed.astype(int) == int(seed)) & (df.teacher == teacher) &
           (df.student == student) & (df.method == method)]
    if len(q) != 1:
        raise ValueError(f"expected one row for {dataset}/S{subject}/seed{seed}/{teacher}/{student}/{method}; found {len(q)}")
    return q.iloc[0]


def load_distill_test(df, dataset, subject, seed, teacher, student, method):
    row = find_distill_row(df, dataset, subject, seed, teacher, student, method)
    path = Path(str(row.prediction_path))
    if not path.is_file():
        raise FileNotFoundError(path)
    z = load_npz(path)
    logits = np.asarray(z["test_logits"], dtype=np.float64)
    sample_uid, trial_uid, y = target_identity(dataset, subject, seed)
    if len(trial_uid) != len(logits) or len(y) != len(logits):
        raise ValueError(f"trial count mismatch at {path}: uid={len(trial_uid)} logits={len(logits)}")
    if sha256_array(sample_uid) != str(row.test_uid_hash):
        raise ValueError(f"UID hash mismatch for {dataset}/S{subject}/seed{seed}/{teacher}/{student}/{method}")
    pred = logits.argmax(axis=1)
    table_ba = float(row.test_balanced_accuracy)
    if not np.isclose(ba(y, pred), table_ba, atol=1e-6):
        raise ValueError(f"stored BA disagrees with logits for {dataset}/S{subject}/seed{seed}/{teacher}/{student}/{method}")
    return {"row": row, "uid": trial_uid, "sample_uid": sample_uid,
            "y": y, "logits": logits, "pred": pred, "ba": ba(y, pred)}


def load_uid_npz(path, expected_uid, expected_y):
    z = load_npz(path)
    uid = np.asarray(z["trial_uid"]).astype(str)
    y = np.asarray(z["y"], dtype=int)
    logits = np.asarray(z["logits"], dtype=np.float64)
    if len(uid) != len(expected_uid) or set(uid.tolist()) != set(expected_uid.tolist()):
        raise ValueError(f"target UID set mismatch: {path}")
    ix = {v: i for i, v in enumerate(uid.tolist())}
    order = np.asarray([ix[v] for v in expected_uid.tolist()], dtype=int)
    if not np.array_equal(y[order], expected_y):
        raise ValueError(f"target labels mismatch: {path}")
    return logits[order]


def neurogpt_identity_check(dataset, subject, seed):
    kd_manifest = NG_KD_ROOT / dataset / f"subject_{subject:02d}" / f"seed_{seed}" / "manifest.json"
    teacher_manifest = NG_TEACHER_ROOT / dataset / f"subject_{subject:02d}" / f"seed_{seed}" / "manifest.json"
    if not kd_manifest.is_file() or not teacher_manifest.is_file():
        return "missing_manifest"
    kd, tm = json.loads(kd_manifest.read_text()), json.loads(teacher_manifest.read_text())
    ti = json.loads(Path(kd["teacher_target_manifest"]).read_text())["teacher_identity"]
    fields_equal = {
        "dataset": kd["dataset"] == tm["dataset"],
        "seed": int(kd["seed"]) == int(tm["seed"]),
        "source_manifest": kd["source_manifest_sha256"] == tm["source_manifest_sha256"],
        "train_uid": kd["train_uid_sha256"] == tm["train_uid_sha256"],
        "test_uid": kd["test_uid_sha256"] == tm["test_uid_sha256"],
        "pretrained_checkpoint": ti["pretrained_checkpoint_sha256"] == tm["pretrained_checkpoint_sha256"],
        "teacher_model_config": ti["teacher_model_config"] == tm["model_config"],
        "teacher_adapter_config": ti["adapter_config"] == tm["adapter_config"],
        "training_config": ti["teacher_training_config"] == tm["training_config"],
        "implementation": ti["teacher_implementation_sha256"] == tm["identity"]["implementation_sha256"],
    }
    return ("same_impl_protocol_checkpoint_not_retained" if all(fields_equal.values()) else
            "same_protocol_checkpoint_not_retained" if all(v for k, v in fields_equal.items() if k != "implementation") else
            "identity_mismatch")


def load_neurogpt_teacher(dataset, subject, seed, expected_uid, expected_y):
    p = NG_TEACHER_ROOT / dataset / f"subject_{subject:02d}" / f"seed_{seed}" / "target_predictions.npz"
    return load_uid_npz(p, expected_uid, expected_y), neurogpt_identity_check(dataset, subject, seed)


def load_mirep_teacher(dataset, subject, seed, expected_uid, expected_y):
    p = MI_TEACHER_ROOT / dataset / f"seed_{seed}" / f"subject_{subject:02d}" / "predictions" / "MIRepNet" / "T_CE.npz"
    return load_uid_npz(p, expected_uid, expected_y)


def paired_h1_rows(df):
    out = []
    mi_metrics = pd.read_csv(MI_EA_ROOT / "fold_teacher_metrics.csv")
    for dataset in DATASETS:
        nsub = int(df[df.dataset == dataset].subject.max())
        for subject in range(1, nsub + 1):
            for seed in [666, 667, 668]:
                try:
                    ce = load_distill_test(df, dataset, subject, seed, "mirepnet", "ifnet", "Base")
                    kdpath = NG_KD_ROOT / dataset / f"subject_{subject:02d}" / f"seed_{seed}" / "student_target_predictions.npz"
                    ng_kd_npz = load_npz(kdpath)
                    ng_uid = np.asarray(ng_kd_npz["trial_uid"]).astype(str)
                    ng_y = np.asarray(ng_kd_npz["y"], dtype=int)
                    ng_logits = np.asarray(ng_kd_npz["logits"], dtype=np.float64)
                    if not np.array_equal(ng_uid, ce["uid"]) or not np.array_equal(ng_y, ce["y"]):
                        raise ValueError(f"NeuroGPT student trial order/label mismatch: {kdpath}")
                    ng_tlogits, ng_identity = load_neurogpt_teacher(dataset, subject, seed, ce["uid"], ce["y"])
                    ce_ba, kd_ba, teacher_ba = ce["ba"], ba(ce["y"], ng_logits.argmax(1)), ba(ce["y"], ng_tlogits.argmax(1))
                    out.append({"pipeline": "NeuroGPT", "teacher": "neurogpt", "student": "ifnet", "dataset": dataset,
                                "subject": subject, "seed": seed, "method": "KD_all", "teacher_alignment": "same_protocol_teacher_reference",
                                "CE_BA_pct": ce_ba, "KD_BA_pct": kd_ba, "KD_gain_pp": kd_ba-ce_ba,
                                "teacher_BA_pct": teacher_ba, "teacher_student_gap_g_pp": teacher_ba-ce_ba,
                                "teacher_identity_status": ng_identity})
                except Exception as e:
                    out.append({"pipeline": "NeuroGPT", "teacher": "neurogpt", "student": "ifnet", "dataset": dataset,
                                "subject": subject, "seed": seed, "method": "KD_all", "teacher_alignment": "same_protocol_teacher_reference",
                                "missing_reason": f"{type(e).__name__}: {e}"})

    # Supplemental MIRepNet pipeline: CE/KD predictions come from the shared
    # wideband LOSO run; teacher BA uses saved T_CE (subject EA) and the
    # source-mean EA diagnostic table.  No cross-pipeline averaging is done.
    for dataset in DATASETS:
        nsub = int(df[df.dataset == dataset].subject.max())
        for subject in range(1, nsub + 1):
            for seed in [666, 667, 668]:
                try:
                    ce = load_distill_test(df, dataset, subject, seed, "mirepnet", "ifnet", "Base")
                    kd = load_distill_test(df, dataset, subject, seed, "mirepnet", "ifnet", "KD_MMD")
                    if not np.array_equal(ce["uid"], kd["uid"]) or not np.array_equal(ce["y"], kd["y"]):
                        raise ValueError("CE/KD target identity mismatch")
                    teacher_logits = load_mirep_teacher(dataset, subject, seed, ce["uid"], ce["y"])
                    teacher_subject_ea = ba(ce["y"], teacher_logits.argmax(1))
                    q = mi_metrics[(mi_metrics.dataset == dataset) & (mi_metrics.seed.astype(int) == seed) &
                                   (mi_metrics.subject.astype(int) == subject) & (mi_metrics.teacher == "T_CE")]
                    q_subj = q[q.alignment == "subject_EA_existing"]
                    q_src = q[q.alignment == "source_mean"]
                    if len(q_subj) != 1 or len(q_src) != 1:
                        raise ValueError("MIRepNet teacher EA alignment row missing/duplicated")
                    if not np.isclose(float(q_subj.iloc[0].BA_pct), teacher_subject_ea, atol=1e-6):
                        raise ValueError("MIRepNet target logits disagree with saved subject-EA BA")
                    for policy, teacher_ba in [("subject_EA_existing", teacher_subject_ea),
                                               ("source_mean", float(q_src.iloc[0].BA_pct))]:
                        out.append({"pipeline": "MIRepNet", "teacher": "mirepnet", "student": "ifnet", "dataset": dataset,
                                    "subject": subject, "seed": seed, "method": "KD_MMD", "teacher_alignment": policy,
                                    "CE_BA_pct": ce["ba"], "KD_BA_pct": kd["ba"], "KD_gain_pp": kd["ba"]-ce["ba"],
                                    "teacher_BA_pct": teacher_ba, "teacher_student_gap_g_pp": teacher_ba-ce["ba"],
                                    "teacher_identity_status": "existing_alignment_result"})
                except Exception as e:
                    for policy in ["subject_EA_existing", "source_mean"]:
                        out.append({"pipeline": "MIRepNet", "teacher": "mirepnet", "student": "ifnet", "dataset": dataset,
                                    "subject": subject, "seed": seed, "method": "KD_MMD", "teacher_alignment": policy,
                                    "missing_reason": f"{type(e).__name__}: {e}"})
    return pd.DataFrame(out)


def summarize_h1(raw):
    valid = raw.dropna(subset=["teacher_student_gap_g_pp", "KD_gain_pp"]).copy()
    seed_avg = (valid.groupby(["pipeline", "teacher", "student", "dataset", "subject", "method", "teacher_alignment"], as_index=False)
                [["CE_BA_pct", "KD_BA_pct", "KD_gain_pp", "teacher_BA_pct", "teacher_student_gap_g_pp"]].mean())
    rows = []
    group_cols = ["pipeline", "teacher", "student", "dataset", "method", "teacher_alignment"]
    for key, g in seed_avg.groupby(group_cols, dropna=False):
        g = g.sort_values("subject")
        slope, slo, shi, rho, frac = slope_boot_ci(g.teacher_student_gap_g_pp, g.KD_gain_pp,
                                                    BOOTSTRAP_SEED + stable_seed(*key) % 100000)
        n = len(g)
        qn = max(1, int(math.ceil(n * 0.25)))
        srt = g.sort_values("teacher_student_gap_g_pp")
        contrast = float(srt.tail(qn).KD_gain_pp.mean() - srt.head(qn).KD_gain_pp.mean())
        rng = np.random.default_rng(BOOTSTRAP_SEED + 19 + stable_seed(*key) % 100000)
        arr = g[["teacher_student_gap_g_pp", "KD_gain_pp"]].to_numpy(float)
        ids = rng.integers(0, n, size=(BOOTSTRAP_N, n))
        b = arr[ids]
        order = np.argsort(b[:, :, 0], axis=1)
        sorted_gain = np.take_along_axis(b[:, :, 1], order, axis=1)
        k = max(1, int(math.ceil(n * 0.25)))
        contrasts = sorted_gain[:, -k:].mean(axis=1) - sorted_gain[:, :k].mean(axis=1)
        clo, chi = np.quantile(contrasts, [0.025, 0.975])
        gain_mean, gain_lo, gain_hi, ng = subject_boot_ci(g.KD_gain_pp,
                                                        BOOTSTRAP_SEED + 31 + stable_seed(*key) % 100000)
        gap_mean, gap_lo, gap_hi, _ = subject_boot_ci(g.teacher_student_gap_g_pp,
                                                      BOOTSTRAP_SEED + 47 + stable_seed(*key) % 100000)
        rows.append(dict(zip(group_cols, key), n_subject=ng, mean_KD_gain_pp=gain_mean,
                         KD_gain_CI_low_pp=gain_lo, KD_gain_CI_high_pp=gain_hi,
                         KD_gain_CI_excludes_zero=bool(gain_lo > 0 or gain_hi < 0),
                         mean_teacher_student_gap_pp=gap_mean, gap_CI_low_pp=gap_lo, gap_CI_high_pp=gap_hi,
                         slope_pp_per_gap_pp=slope, slope_CI_low=slo, slope_CI_high=shi,
                         Spearman_rho=rho, top_quartile_minus_bottom_quartile_gain_pp=contrast,
                         quartile_diff_CI_low_pp=float(clo), quartile_diff_CI_high_pp=float(chi)))

    pooled_rows = []
    pcols = ["pipeline", "teacher", "student", "method", "teacher_alignment"]
    def add_pooled(key, g, version, seed_offset):
        if len(g) < 3:
            return
        slope, slo, shi, rho, _ = slope_boot_ci(g.teacher_student_gap_g_pp, g.KD_gain_pp,
                                                BOOTSTRAP_SEED + seed_offset + stable_seed(key, version) % 100000)
        gain_mean, gain_lo, gain_hi, n = subject_boot_ci(g.KD_gain_pp,
            BOOTSTRAP_SEED + seed_offset + 10 + stable_seed(key, version) % 100000)
        qn = max(1, int(math.ceil(len(g) * .25)))
        sorted_g = g.sort_values("teacher_student_gap_g_pp")
        qdiff = float(sorted_g.tail(qn).KD_gain_pp.mean() - sorted_g.head(qn).KD_gain_pp.mean())
        rng = np.random.default_rng(BOOTSTRAP_SEED + seed_offset + 20 + stable_seed(key, version) % 100000)
        arr = g[["teacher_student_gap_g_pp", "KD_gain_pp"]].to_numpy(float)
        draws = rng.integers(0, len(arr), size=(BOOTSTRAP_N, len(arr)))
        b = arr[draws]
        o = np.argsort(b[:, :, 0], axis=1)
        sorted_gain = np.take_along_axis(b[:, :, 1], o, axis=1)
        k = max(1, int(math.ceil(len(arr) * .25)))
        qd = sorted_gain[:, -k:].mean(axis=1) - sorted_gain[:, :k].mean(axis=1)
        qlo, qhi = np.quantile(qd,[.025,.975])
        pooled_rows.append(dict(zip(pcols,key), version=version,n_subject_units=n,
                                 mean_KD_gain_pp=gain_mean,KD_gain_CI_low_pp=gain_lo,KD_gain_CI_high_pp=gain_hi,
                                 slope_pp_per_gap_pp=slope,slope_CI_low=slo,slope_CI_high=shi,
                                 Spearman_rho=rho,top_quartile_minus_bottom_quartile_gain_pp=qdiff,
                                 quartile_diff_CI_low_pp=float(qlo),quartile_diff_CI_high_pp=float(qhi)))

    for key, g0 in seed_avg.groupby(pcols, dropna=False):
        for version, g in [("including_AlexMI_separate_001_versions", g0),
                           ("excluding_AlexMI_separate_001_versions", g0[g0.dataset != "AlexMI"])]:
            add_pooled(key, g, version, 100)

    # Merge the two BNCI2014001 task versions within the same target subject,
    # after averaging the three seeds inside each (dataset, subject) unit.
    paired = (seed_avg[seed_avg.dataset.isin(["BNCI2014001", "BNCI2014001-4"])]
              .groupby(pcols + ["subject"], as_index=False)
              [["CE_BA_pct", "KD_BA_pct", "KD_gain_pp", "teacher_BA_pct", "teacher_student_gap_g_pp"]].mean())
    paired["dataset"] = "BNCI2014001+001-4_merged"
    other = seed_avg[~seed_avg.dataset.isin(["BNCI2014001", "BNCI2014001-4"])].copy()
    merged = pd.concat([other, paired[seed_avg.columns]], ignore_index=True)
    for key, g0 in merged.groupby(pcols, dropna=False):
        for version, g in [("including_AlexMI_merged_001_001-4", g0),
                           ("excluding_AlexMI_merged_001_001-4", g0[g0.dataset != "AlexMI"])]:
            add_pooled(key, g, version, 200)
    return seed_avg, pd.DataFrame(rows), pd.DataFrame(pooled_rows)


def h6_per_seed(df):
    rows = []
    for pipeline in ["NeuroGPT", "MIRepNet"]:
        teacher_key = "neurogpt" if pipeline == "NeuroGPT" else "mirepnet"
        method = "KD_all" if pipeline == "NeuroGPT" else "KD_MMD"
        for dataset in DATASETS:
            nsub = int(df[df.dataset == dataset].subject.max())
            for subject in range(1, nsub + 1):
                for seed in [666,667,668]:
                    try:
                        ce=load_distill_test(df,dataset,subject,seed,"mirepnet","ifnet","Base")
                        kd_path=(NG_KD_ROOT/dataset/f"subject_{subject:02d}"/f"seed_{seed}"/"student_target_predictions.npz") if pipeline=="NeuroGPT" else None
                        if pipeline=="NeuroGPT":
                            kz=load_npz(kd_path); ku=np.asarray(kz['trial_uid']).astype(str); ky=np.asarray(kz['y'],int); kl=np.asarray(kz['logits'],float)
                            if not np.array_equal(ku,ce['uid']) or not np.array_equal(ky,ce['y']): raise ValueError('KD UID/label mismatch')
                            tl, ident=load_neurogpt_teacher(dataset,subject,seed,ce['uid'],ce['y'])
                        else:
                            kd=load_distill_test(df,dataset,subject,seed,"mirepnet","ifnet","KD_MMD")
                            kl=kd['logits']; ky=kd['y']
                            if not np.array_equal(kd['uid'],ce['uid']) or not np.array_equal(kd['y'],ce['y']): raise ValueError('KD UID/label mismatch')
                            tl=load_mirep_teacher(dataset,subject,seed,ce['uid'],ce['y']); ident='existing_subject_EA_teacher_logits'
                        y=ce['y']; cp=ce['pred']; kp=kl.argmax(1); tp=tl.argmax(1)
                        ce_ok=cp==y; kd_ok=kp==y; t_ok=tp==y
                        ce_p=softmax(ce['logits']);kd_p=softmax(kl);t_p=softmax(tl)
                        ens_ce=((ce_p+t_p)/2).argmax(1);ens_kd=((kd_p+t_p)/2).argmax(1)
                        den_corr=int(np.sum((~ce_ok)&t_ok)); num_corr=int(np.sum((~ce_ok)&t_ok&kd_ok))
                        den_reg=int(np.sum(ce_ok&(~t_ok))); num_reg=int(np.sum(ce_ok&(~t_ok)&(~kd_ok)))
                        cell=np.zeros((2,2),int)
                        for t,s in zip(t_ok,ce_ok): cell[int(t),int(s)]+=1
                        for ti,si,name in [(0,0,'teacher_wrong_student_wrong'),(0,1,'teacher_wrong_student_correct'),(1,0,'teacher_correct_student_wrong'),(1,1,'teacher_correct_student_correct')]:
                            rows.append(dict(pipeline=pipeline,dataset=dataset,subject=subject,seed=seed,student_condition='CE',teacher_student_cell=name,
                                             proportion_pct=float(cell[ti,si]/len(y)*100),count=int(cell[ti,si]),n_trials=len(y),
                                             teacher_identity_status=ident))
                        # The same matrix with the KD student, carried as a separate condition.
                        cell_k=np.zeros((2,2),int)
                        for t,s in zip(t_ok,kd_ok): cell_k[int(t),int(s)]+=1
                        for ti,si,name in [(0,0,'teacher_wrong_student_wrong'),(0,1,'teacher_wrong_student_correct'),(1,0,'teacher_correct_student_wrong'),(1,1,'teacher_correct_student_correct')]:
                            rows.append(dict(pipeline=pipeline,dataset=dataset,subject=subject,seed=seed,student_condition=method,teacher_student_cell=name,
                                             proportion_pct=float(cell_k[ti,si]/len(y)*100),count=int(cell_k[ti,si]),n_trials=len(y),
                                             teacher_identity_status=ident))
                        base=dict(pipeline=pipeline,dataset=dataset,subject=subject,seed=seed,method=method,teacher_identity_status=ident,
                                  teacher_student_agreement_pct=float(np.mean(tp==cp)*100),kd_teacher_agreement_pct=float(np.mean(tp==kp)*100),
                                  ce_student_BA_pct=ba(y,cp),kd_student_BA_pct=ba(y,kp),teacher_BA_pct=ba(y,tp),
                                  correction_denominator=den_corr,correction_numerator=num_corr,
                                  ce_wrong_teacher_right_kd_correct_rate_pct=(100*num_corr/den_corr if den_corr else np.nan),
                                  regression_denominator=den_reg,regression_numerator=num_reg,
                                  ce_right_teacher_wrong_kd_wrong_rate_pct=(100*num_reg/den_reg if den_reg else np.nan),
                                  oracle_teacher_student_accuracy_pct=float(np.mean(t_ok|ce_ok)*100),
                                  oracle_teacher_kd_accuracy_pct=float(np.mean(t_ok|kd_ok)*100),
                                  softmax_ensemble_ce_accuracy_pct=float(np.mean(ens_ce==y)*100),
                                  softmax_ensemble_kd_accuracy_pct=float(np.mean(ens_kd==y)*100),
                                  softmax_ensemble_kd_minus_ce_pp=float((np.mean(ens_kd==y)-np.mean(ens_ce==y))*100))
                        rows.append({"record_type":"h6_subject_metrics",**base})
                    except Exception as e:
                        rows.append(dict(record_type='missing',pipeline=pipeline,dataset=dataset,subject=subject,seed=seed,method=method,missing_reason=f"{type(e).__name__}: {e}"))
    return pd.DataFrame(rows)


def summarize_h6(raw):
    metric_cols=[c for c in raw.columns if c.endswith('_pct') or c.endswith('_pp')]
    metric_raw=raw[raw.record_type=='h6_subject_metrics'].copy()
    subject=(metric_raw.groupby(['pipeline','dataset','subject','method'],as_index=False)[metric_cols].mean())
    rows=[]
    for group_name, g in [("dataset",subject)]:
        for key,q in g.groupby(['pipeline','dataset','method']):
            for c in metric_cols:
                mean,lo,hi,n=subject_boot_ci(q[c],BOOTSTRAP_SEED+stable_seed(key,c)%100000)
                rows.append(dict(scope='dataset',pipeline=key[0],dataset=key[1],method=key[2],metric=c,n_subject=n,mean=mean,ci_low=lo,ci_high=hi))
    for (pipeline,method),g0 in subject.groupby(['pipeline','method']):
        for version,g in [('including_AlexMI',g0),('excluding_AlexMI',g0[g0.dataset!='AlexMI'])]:
            for c in metric_cols:
                mean,lo,hi,n=subject_boot_ci(g[c],BOOTSTRAP_SEED+stable_seed(pipeline,method,version,c)%100000)
                rows.append(dict(scope=version,pipeline=pipeline,dataset='ALL',method=method,metric=c,n_subject=n,mean=mean,ci_low=lo,ci_high=hi))
    paired=(subject[subject.dataset.isin(['BNCI2014001','BNCI2014001-4'])]
            .groupby(['pipeline','subject','method'],as_index=False)[metric_cols].mean())
    paired['dataset']='BNCI2014001+001-4_merged'
    other=subject[~subject.dataset.isin(['BNCI2014001','BNCI2014001-4'])].copy()
    merged=pd.concat([other,paired[subject.columns]],ignore_index=True)
    for (pipeline,method),g0 in merged.groupby(['pipeline','method']):
        for version,g in [('including_AlexMI_merged_001_001-4',g0),
                          ('excluding_AlexMI_merged_001_001-4',g0[g0.dataset!='AlexMI'])]:
            for c in metric_cols:
                mean,lo,hi,n=subject_boot_ci(g[c],BOOTSTRAP_SEED+stable_seed(pipeline,method,version,c)%100000)
                rows.append(dict(scope=version,pipeline=pipeline,dataset='ALL',method=method,metric=c,n_subject=n,mean=mean,ci_low=lo,ci_high=hi))
    # Summaries of the paired two-by-two tables; trial proportions have already
    # been computed per target subject and seed, then receive equal subject weight.
    matrix=raw[raw.record_type.isna()].copy() if 'record_type' in raw else raw.iloc[0:0]
    s=pd.DataFrame()
    if not matrix.empty:
        s=(matrix.groupby(['pipeline','dataset','subject','student_condition','teacher_student_cell'],as_index=False)
           .agg(proportion_pct=('proportion_pct','mean'),count=('count','mean')))
        for key,g in s.groupby(['pipeline','dataset','student_condition','teacher_student_cell']):
            mean,lo,hi,n=subject_boot_ci(g.proportion_pct,BOOTSTRAP_SEED+stable_seed(*key)%100000)
            rows.append(dict(scope='dataset_2x2',pipeline=key[0],dataset=key[1],method=key[2],metric=key[3],n_subject=n,mean=mean,ci_low=lo,ci_high=hi))
            cm,cl,ch,_=subject_boot_ci(g['count'],BOOTSTRAP_SEED+stable_seed(*key,'count')%100000)
            rows.append(dict(scope='dataset_2x2',pipeline=key[0],dataset=key[1],method=key[2],metric=key[3]+'_mean_trial_count',n_subject=n,mean=cm,ci_low=cl,ci_high=ch))
        for (pipeline,condition,cell),g0 in s.groupby(['pipeline','student_condition','teacher_student_cell']):
            for version,g in [('including_AlexMI',g0),('excluding_AlexMI',g0[g0.dataset!='AlexMI'])]:
                mean,lo,hi,n=subject_boot_ci(g.proportion_pct,BOOTSTRAP_SEED+stable_seed(pipeline,condition,cell,version)%100000)
                rows.append(dict(scope=version+'_2x2',pipeline=pipeline,dataset='ALL',method=condition,metric=cell,n_subject=n,mean=mean,ci_low=lo,ci_high=hi))
                cm,cl,ch,_=subject_boot_ci(g['count'],BOOTSTRAP_SEED+stable_seed(pipeline,condition,cell,version,'count')%100000)
                rows.append(dict(scope=version+'_2x2',pipeline=pipeline,dataset='ALL',method=condition,metric=cell+'_mean_trial_count',n_subject=n,mean=cm,ci_low=cl,ci_high=ch))
        paired_matrix=(s[s.dataset.isin(['BNCI2014001','BNCI2014001-4'])]
                       .groupby(['pipeline','subject','student_condition','teacher_student_cell'],as_index=False)
                       ['proportion_pct'].mean())
        paired_matrix['dataset']='BNCI2014001+001-4_merged'
        paired_matrix['count']=np.nan  # trial counts are not pooled across distinct task versions.
        other_matrix=s[~s.dataset.isin(['BNCI2014001','BNCI2014001-4'])].copy()
        merged_matrix=pd.concat([other_matrix,paired_matrix[s.columns]],ignore_index=True)
        for (pipeline,condition,cell),g0 in merged_matrix.groupby(['pipeline','student_condition','teacher_student_cell']):
            for version,g in [('including_AlexMI_merged_001_001-4',g0),
                              ('excluding_AlexMI_merged_001_001-4',g0[g0.dataset!='AlexMI'])]:
                mean,lo,hi,n=subject_boot_ci(g.proportion_pct,BOOTSTRAP_SEED+stable_seed(pipeline,condition,cell,version)%100000)
                rows.append(dict(scope=version+'_2x2',pipeline=pipeline,dataset='ALL',method=condition,metric=cell,n_subject=n,mean=mean,ci_low=lo,ci_high=hi))
    return subject,pd.DataFrame(rows)


def cbramod_coverage(df):
    rows=[]
    qdf=df[(df.teacher=='cbramod') & (df.dataset.isin(DATASETS)) & (df.student.isin(STUDENTS))]
    for _,r in qdf.iterrows():
        pp=Path(str(r.prediction_path)); tp=Path(str(r.teacher_artifact_path))
        manifest_path=Path(str(r.teacher_target_manifest_path))
        ba_available=pd.notna(r.get('test_balanced_accuracy'))
        student_logits=False
        teacher_cache_n=np.nan
        target_uid_match=False
        try:
            sample_uid, _, _ = target_identity(str(r.dataset), int(r.subject), int(r.seed))
            target_uid_match = sha256_array(sample_uid) == str(r.test_uid_hash)
        except Exception:
            pass
        if pp.is_file():
            try:
                z=load_npz(pp); student_logits=('test_logits' in z and len(z['test_logits'])==int(r.n_test))
            except Exception: pass
        teacher_target_logits=False
        teacher_target_path=''
        # The standard teacher cache for this run is source-train-only.  We
        # inspect its manifest; source logits are not counted as target logits.
        if manifest_path.is_file():
            try:
                tm=json.loads(manifest_path.read_text())
                teacher_cache_n=int(tm.get('logits_shape',[np.nan])[0])
                policy=str(tm.get('target_policy',tm.get('target_data_policy',''))).lower()
                if tp.is_file() and 'source_training_trials_only' not in policy and 'source_train_only' not in policy:
                    z=load_npz(tp)
                    if len(z.get('logits',[])) == int(r.n_test):
                        teacher_target_logits=True; teacher_target_path=str(tp)
            except Exception: pass
        rows.append(dict(dataset=r.dataset,student=r.student,method=r.method,seed=int(r.seed),target_subject=int(r.subject),
                         BA_available=bool(ba_available),BA_pct=(float(r.test_balanced_accuracy) if ba_available else np.nan),
                         target_UID_match=bool(target_uid_match),
                         student_trial_logits_available=bool(student_logits and target_uid_match),student_logits_path=str(pp) if student_logits and target_uid_match else '',
                         teacher_target_logits_available=bool(teacher_target_logits),teacher_target_logits_path=teacher_target_path,
                         teacher_train_target_cache_exists=tp.is_file(),teacher_cache_n=teacher_cache_n,
                         target_trial_count=int(r.n_test),coverage_status=('complete_for_student_BA_logits' if ba_available and student_logits and target_uid_match else 'partial')))
    return pd.DataFrame(rows)


def plot_h1(seed_avg, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plotdir=outdir/'plots';plotdir.mkdir(parents=True,exist_ok=True)
    for (pipeline,student,method,policy,dataset),g in seed_avg.groupby(['pipeline','student','method','teacher_alignment','dataset']):
        if len(g)<3: continue
        x=g.teacher_student_gap_g_pp.to_numpy(float);y=g.KD_gain_pp.to_numpy(float)
        slope,intercept=np.polyfit(x,y,1)
        fig,ax=plt.subplots(figsize=(5.2,4.2));ax.scatter(x,y,s=30,alpha=.8)
        xx=np.linspace(np.min(x),np.max(x),100);ax.plot(xx,intercept+slope*xx,color='#C00000')
        ax.axhline(0,color='gray',lw=.8);ax.axvline(0,color='gray',lw=.8)
        ax.set_xlabel('Teacher − CE student BA (pp)');ax.set_ylabel('KD − CE student BA (pp)')
        ax.set_title(f'{pipeline} / {dataset} / {method} / {policy}\nn={len(g)}, slope={slope:.3f}')
        fig.tight_layout();fig.savefig(plotdir/f'H1_{pipeline}_{dataset}_{method}_{policy}.png',dpi=150);plt.close(fig)
    for (pipeline,student,method,policy),g0 in seed_avg.groupby(['pipeline','student','method','teacher_alignment']):
        for version,g in [('including_AlexMI',g0),('excluding_AlexMI',g0[g0.dataset!='AlexMI'])]:
            if len(g)<3: continue
            x=g.teacher_student_gap_g_pp.to_numpy(float);y=g.KD_gain_pp.to_numpy(float);slope,intercept=np.polyfit(x,y,1)
            fig,ax=plt.subplots(figsize=(5.6,4.4));
            for ds,gd in g.groupby('dataset'): ax.scatter(gd.teacher_student_gap_g_pp,gd.KD_gain_pp,label=ds,s=28,alpha=.8)
            xx=np.linspace(np.min(x),np.max(x),100);ax.plot(xx,intercept+slope*xx,color='black',lw=1)
            ax.axhline(0,color='gray',lw=.8);ax.axvline(0,color='gray',lw=.8)
            ax.set_xlabel('Teacher − CE student BA (pp)');ax.set_ylabel('KD − CE student BA (pp)')
            ax.set_title(f'{pipeline} / {version} / {policy}; n={len(g)}; slope={slope:.3f}')
            ax.legend(fontsize=7,loc='best');fig.tight_layout()
            fig.savefig(plotdir/f'H1_{pipeline}_pooled_{method}_{policy}_{version}.png',dpi=150);plt.close(fig)


def footnotes():
    return "\n".join([
        "统计单位为（数据集, 目标被试）；三个 seed 先在同一单位内等权平均，再对被试 bootstrap 10000 次，95% percentile CI。",
        TRAINING_NOTE,
        "001 与 001-4 分开版按 (dataset, target subject) 共 47 个单位；合并版先在同一目标被试内等权平均这两个任务的 seed 均值，再与其他任务组成 38 个单位；两版均输出含/不含 AlexMI 统计。",
        "NeuroGPT 的独立教师目标预测与蒸馏教师具有相同数据源、UID、seed、官方预训练权重、模型/训练配置和实现 SHA；蒸馏教师 checkpoint 文件未保留，故标为 same-protocol teacher reference，不声称 checkpoint 逐位匹配。",
        "MIRepNet 补充使用 KD_MMD（CE+logits KD+MMD），不是纯 KD；教师成绩分别报告目标自身 EA 与 source-mean EA。CBraMod 现有 targets 仅覆盖源训练 trial，因此没有把它们算作目标教师 logits。",
        MANDATORY_NOTE,
        f"Bootstrap RNG seed={BOOTSTRAP_SEED}; repetitions={BOOTSTRAP_N}.",
    ])


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(DISTILL_CSV)
    df=df[(df.protocol=='loso') & df.dataset.isin(DATASETS)].copy()
    raw_h1=paired_h1_rows(df)
    seed_avg,h1_cells,h1_pooled=summarize_h1(raw_h1)
    h6_raw=h6_per_seed(df)
    h6_subject,h6_summary=summarize_h6(h6_raw)
    cb=cbramod_coverage(df)
    # Save independently inspectable tables and sources.
    raw_h1.to_csv(OUT/'h1_seed_records.csv',index=False)
    seed_avg.to_csv(OUT/'h1_subject_seed_averaged.csv',index=False)
    h1_cells.to_csv(OUT/'h1_cell_summary.csv',index=False)
    h1_pooled.to_csv(OUT/'h1_including_excluding_alexmi.csv',index=False)
    h6_raw.to_csv(OUT/'h6_subject_seed_records.csv',index=False)
    h6_subject.to_csv(OUT/'h6_subject_seed_averaged.csv',index=False)
    h6_summary.to_csv(OUT/'h6_summary.csv',index=False)
    cb.to_csv(OUT/'cbramod_coverage.csv',index=False)
    note=footnotes();(OUT/'table_notes.txt').write_text(note+'\n',encoding='utf-8')
    plot_h1(seed_avg,OUT)
    xlsx=OUT/'batch_c_distillation_diagnostics.xlsx'
    with pd.ExcelWriter(xlsx,engine='openpyxl') as w:
        h1_cells.to_excel(w,sheet_name='H1 cells',index=False)
        h1_pooled.to_excel(w,sheet_name='H1 AlexMI versions',index=False)
        h6_summary.to_excel(w,sheet_name='H6 summary',index=False)
        cb.to_excel(w,sheet_name='CBraMod coverage',index=False)
        pd.DataFrame({'Table notes':note.splitlines()}).to_excel(w,sheet_name='Notes',index=False)
    report=[
        '# C 批：H1 剂量依赖与 H6 错误重叠（只读）',
        '',
        f'- 输入：`{DISTILL_CSV}`；NeuroGPT KD 与教师目标预测；MIRepNet EA 对齐报告。',
        f'- H1 seed 记录：{len(raw_h1)} 行，其中可计算 {raw_h1.teacher_student_gap_g_pp.notna().sum()} 行；按 (dataset, target subject) 汇总。',
        f'- H6 指标记录：{int((h6_raw.record_type=="h6_subject_metrics").sum())} 条 subject×seed；缺失单元 {int((h6_raw.record_type=="missing").sum())} 条。',
        f'- CBraMod 覆盖：{len(cb)} 个 dataset×student×method×seed×target subject 单元；BA 有 {int(cb.BA_available.sum())}，学生逐 trial logits 有 {int(cb.student_trial_logits_available.sum())}，目标教师 logits 有 {int(cb.teacher_target_logits_available.sum())}。',
        '- NeuroGPT 主结果中的 teacher logits 来自独立保存的同协议教师前向；teacher 与蒸馏端具有相同 seed、源/目标 UID、预训练权重、解析训练配置和 implementation SHA，但蒸馏教师 checkpoint 文件未保留。因此其 H1/H6 教师比较是同协议教师参考，不声称 checkpoint 逐位匹配。',
        '- MIRepNet 补充的 `KD_MMD` 同时包含 logits KD 与 MMD，不能称为纯 KD。其教师差值分别按目标自身 EA 与 source-mean EA 计算。',
        '- CBraMod target-cache 中保存的是训练源 trial logits/features；不能作为目标被试教师 logits。故 CBraMod 覆盖可报告学生 BA/logits，但 H1 的教师差和 H6 需要的教师目标 logits当前缺失。',
        '',
        '## H1 主要可读结果',
        '',
        h1_cells.to_markdown(index=False) if len(h1_cells) else '没有可计算的 H1 格子。',
        '',
        '## H6 汇总',
        '',
        h6_summary.to_markdown(index=False) if len(h6_summary) else '没有可计算的 H6 格子。',
        '',
        '## 文件',
        '',
        '- `cbramod_coverage.csv`：逐数据集、学生、方法、seed、目标被试覆盖。',
        '- `h1_seed_records.csv`、`h1_cell_summary.csv`、`h1_including_excluding_alexmi.csv`。',
        '- `h6_subject_seed_records.csv`、`h6_subject_seed_averaged.csv`、`h6_summary.csv`。',
        '- `batch_c_distillation_diagnostics.xlsx` 与 `plots/`。',
        '',
        '## 表注',
        '',
        note,
    ]
    (OUT/'report.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    # Workbook presentation: freeze/filter/header and readable widths.
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl import load_workbook
    wb=load_workbook(xlsx)
    for ws in wb.worksheets:
        ws.sheet_view.showGridLines=False
        ws.freeze_panes='A2'
        if ws.max_row>1 and ws.title!='Notes': ws.auto_filter.ref=ws.dimensions
        for c in ws[1]:
            c.fill=PatternFill('solid',fgColor='1F4E78');c.font=Font(color='FFFFFF',bold=True);c.alignment=Alignment(horizontal='center',vertical='center',wrap_text=True)
        for col in range(1,ws.max_column+1):
            vals=[str(ws.cell(row,col).value or '') for row in range(1,min(ws.max_row,200)+1)]
            ws.column_dimensions[get_column_letter(col)].width=min(44,max(12,max((len(v) for v in vals),default=12)+2))
        for row in ws.iter_rows(min_row=2):
            for c in row: c.alignment=Alignment(vertical='top',wrap_text=True)
    wb.save(xlsx)
    print(json.dumps({"output":str(OUT),"h1_records":len(raw_h1),"h1_valid":int(raw_h1.teacher_student_gap_g_pp.notna().sum()),
                      "h6_subject_seed":int((h6_raw.record_type=="h6_subject_metrics").sum()),
                      "h6_missing":int((h6_raw.record_type=="missing").sum()),"cbramod_coverage_rows":len(cb),
                      "cbramod_ba":int(cb.BA_available.sum()),"cbramod_student_logits":int(cb.student_trial_logits_available.sum()),
                      "cbramod_teacher_target_logits":int(cb.teacher_target_logits_available.sum()),"xlsx":str(xlsx)},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
