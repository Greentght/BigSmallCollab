"""Independent calibration-only analysis of paired EEG intervention outputs."""
import argparse
import hashlib
import itertools
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as tdist

from experiments.storage import require_report_output
from experiments.bidir.mi_evidence_contrasts_001 import signflip_p, holm_adjust

FAMILIES = ("F", "P", "T", "W", "S")
DOSES = (0.05, 0.1)
SUBJECTS = tuple(range(1, 10))
SEEDS = (666, 667, 668)
TEACHERS = ("cbramod", "mirepnet", "neurogpt")
STUDENTS = ("ifnet", "eegnet", "adfcnn")
FAMILY_CONFIGS = {"F": ("v0",), "S": ("v0",), "P": ("v0", "v1", "v2", "v3"),
                  "T": ("v0", "v1", "v2", "v3"), "W": ("v0", "v1", "v2", "v3")}
PAIR_KEYS = ["subject", "seed", "teacher", "student", "uid"]
PAIR_SHA = "028e22255a7b548fd257936809b2a7b5adf7461d3688f64f78e797cf562d3506"
SCORES = ("native_logit_0", "native_logit_1", "main_logit_0", "main_logit_1",
          "aux_logit_0", "aux_logit_1", "fused_logit_0", "fused_logit_1")
SCORE_PREFIX = {"native": ("native_logit_0", "native_logit_1"),
                "main": ("main_logit_0", "main_logit_1"),
                "aux": ("aux_logit_0", "aux_logit_1"),
                "fused": ("fused_logit_0", "fused_logit_1")}
METRICS = ("L_A", "L_B", "D", "U")
T975_8 = 2.306004135204166


def die(message):
    raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canon(model):
    key = re.sub(r"[^a-z0-9]", "", str(model).lower())
    if key not in TEACHERS + STUDENTS:
        die(f"Unexpected model name: {model}")
    return key


OVERLAY = {}
PATCH_AUDIT = {}


def read_plain_csv(path):
    if not path.is_file():
        die(f"Missing required frozen output: {path}")
    return pd.read_csv(path, dtype={"uid": str,"uid_sha256":str}).rename(
        columns={"source_actual_r":"actual_source_r","effective_input_r":"effective_r"})


def read_csv(path):
    base=read_plain_csv(path)
    entry=OVERLAY.get(path.resolve())
    if entry is None:return base
    patch,model=entry
    replacement=read_plain_csv(patch)
    if "model" not in base or "model" not in replacement:die("Overlay lacks model identity")
    old=base[base.model.map(canon).eq(model)].copy()
    if not replacement.model.map(canon).eq(model).all() or len(old)!=len(replacement) or not len(old):
        die(f"Overlay model or row count mismatch: {path}")
    uid_col="uid" if "uid" in base else "uid_sha256"
    keys=["subject","seed","model",uid_col,"family","dose","config_id","side"]
    if "operator" in base:keys.append("operator")
    if old.duplicated(keys).any() or replacement.duplicated(keys).any():
        die(f"Duplicate overlay identity: {path}")
    identities=old[keys].merge(replacement[keys],on=keys,how="outer",indicator=True,validate="one_to_one")
    if not identities._merge.eq("both").all():die(f"Overlay identity mismatch: {path}")
    return pd.concat([base[~base.model.map(canon).eq(model)],replacement],ignore_index=True)


def configure_patch(root, manifest):
    if manifest is None:return
    info=json.loads(manifest.read_text())
    if info.get("status")!="PASS":die("Patch manifest is not sealed PASS")
    files=info.get("files")
    if not isinstance(files,dict) or not files:die("Patch manifest missing file hashes")
    patchroot=manifest.parent.resolve()
    for rel,digest in files.items():
        path=(patchroot/rel).resolve()
        if not path.is_relative_to(patchroot) or not path.is_file() or sha(path)!=digest:
            die(f"Patch SHA mismatch: {rel}")
    fold="s2_seed666"
    required=("predictions_long.csv","matched_predictions_long.csv","train_logits.csv")
    for name in required:
        rel=f"runs/BNCI2014001/{fold}/{name}"
        if rel not in files:die(f"Missing patch file {rel}")
        OVERLAY[(root/rel).resolve()]=((patchroot/rel).resolve(),"mirepnet")
    for name in ("dose_meta.csv","matched_dose_meta.csv","zero_path_audit.csv"):
        rel=f"inputs/{name}"
        if rel not in files:die(f"Missing patch file {rel}")
        OVERLAY[(root/"inputs/folds"/fold/name).resolve()]=((patchroot/rel).resolve(),"mirepnet")
    PATCH_AUDIT.update(manifest_sha256=sha(manifest),replaced_model="mirepnet",subject=2,seed=666,
                       files_verified=len(files))


def write_csv(outdir, name, frame):
    require_report_output(outdir / name).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(require_report_output(outdir / name), index=False)


def score_pair(z0, z1, y, denominator):
    if not np.isfinite([z0, z1, denominator]).all():
        die("Non-finite logit or score scale")
    margin = (z1-z0) if int(y) == 1 else (z0-z1)
    return margin / max(0.1, float(denominator))


def assert_close(a, b, tol, name):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        die(f"{name}: invalid shape or non-finite values")
    err = float(np.max(np.abs(a-b))) if a.size else 0.0
    if err > tol:
        die(f"{name}: max abs error {err:g} > {tol:g}")
    return err


def check_source_pairs(pairs_path):
    old = read_csv(pairs_path)
    if sha(pairs_path) != PAIR_SHA:
        die("Frozen calibration pair index SHA mismatch")
    required = set(PAIR_KEYS) | {"true_label", "group", "teacher_pred", "student_pred",
        "t_logit_0", "t_logit_1", "s_logit_0", "s_logit_1"}
    if not required.issubset(old.columns):
        die(f"Frozen pair index schema missing {required-set(old.columns)}")
    old["teacher"] = old.teacher.map(canon)
    old["student"] = old.student.map(canon)
    old["subject"] = pd.to_numeric(old.subject, errors="raise").astype(int)
    old["seed"] = pd.to_numeric(old.seed, errors="raise").astype(int)
    old["true_label"] = pd.to_numeric(old.true_label, errors="raise").astype(int)
    if len(old) != 3402 or old.duplicated(PAIR_KEYS).any():
        die("Frozen pair index is not 3402 unique calibration identities")
    counts = old.group.value_counts().to_dict()
    if counts != {"both_correct":1835,"teacher_only":706,
                  "student_only":499,"both_wrong":362}:
        die(f"Frozen four-cell counts mismatch: {counts}")
    if (set(old.subject) != set(SUBJECTS) or set(old.seed) != set(SEEDS)
            or set(old.teacher) != set(TEACHERS) or set(old.student) != set(STUDENTS)
            or set(old.true_label) != {0,1}):
        die("Frozen pair index factor coverage mismatch")
    return old


def compute_scales(train):
    required = {"subject","seed","model","uid","true_label",*SCORES}
    if not required.issubset(train.columns):
        die(f"train_logits schema missing {required-set(train.columns)}")
    train = train.copy()
    train["subject"] = pd.to_numeric(train.subject, errors="raise").astype(int)
    train["seed"] = pd.to_numeric(train.seed, errors="raise").astype(int)
    train["model"] = train.model.map(canon)
    if train.duplicated(["subject","seed","model","uid"]).any():
        die("Duplicate clean training logit row")
    scale_rows = []
    for key, g in train.groupby(["subject","seed","model"], sort=False):
        if len(g) != 29 or g.true_label.nunique() != 2:
            die(f"Expected 29 training logits for {key}, found {len(g)}")
        def sd(head):
            a, b = SCORE_PREFIX[head]
            z = pd.to_numeric(g[b], errors="raise").to_numpy(float)-pd.to_numeric(g[a], errors="raise").to_numpy(float)
            if not np.isfinite(z).all():
                die(f"Non-finite training logits for {key}/{head}")
            return float(np.std(z, ddof=0))
        model=key[2]
        scale_rows.append(dict(subject=key[0],seed=key[1],model=model,
            native_raw_sd=sd("native") if model in TEACHERS else np.nan,
            main_raw_sd=sd("main"),
            aux_raw_sd=sd("aux") if model in STUDENTS else np.nan,
            fused_raw_sd=sd("fused") if model in STUDENTS else np.nan))
    return train, pd.DataFrame(scale_rows)


def verify_long_table(long, train, scales):
    required = {"subject","seed","model","uid","true_label","source_waveform_sha256",
        "config_id","family","variant","dose","side","actual_source_r","effective_r",
        *SCORES,"scale_sd","main_scale_sd","scale_floor_triggered"}
    if not required.issubset(long.columns):
        die(f"predictions_long schema missing {required-set(long.columns)}")
    x = long.copy()
    for c in ("subject","seed","true_label","dose","actual_source_r","effective_r"):
        x[c] = pd.to_numeric(x[c], errors="raise")
    x["subject"]=x.subject.astype(int); x["seed"]=x.seed.astype(int); x["true_label"]=x.true_label.astype(int)
    x["model"]=x.model.map(canon); x["uid"]=x.uid.astype(str)
    base=["subject","seed","model","uid"]
    if x.duplicated(base+["family","dose","config_id","side"]).any():
        die("Duplicate prediction identity")
    nblocks=x.groupby(base).size()
    if len(nblocks)!=2268 or not nblocks.eq(58).all():
        die(f"Expected 2268 model/validation UID blocks of 58 rows, got {len(nblocks)}")
    for config,family,side in (("clean","clean","clean"),("zero","zero","zero")):
        q=x[x.config_id.eq(config)]
        if len(q)!=2268 or q.duplicated(base).any():
            die(f"Expected one {config} prediction per model validation UID")
        if not (q.family.eq(family).all() and q.side.eq(side).all()
                and np.allclose(q.dose,0)):
            die(f"{config} row identifiers mismatch")
    pos=x[~x.config_id.isin(["clean","zero"])].copy()
    if len(pos)!=127008 or not pos.family.isin(FAMILIES).all():
        die(f"Expected 127008 valid main intervention outputs, got {len(pos)}")
    pos["dose_key"]=pos.dose.round(2)
    if set(pos.dose_key.unique())!={0.05,0.10} or not pos.side.isin(["A","B"]).all():
        die("Main intervention dose or side coverage mismatch")
    exp={(f,round(d,2),c,s) for f in FAMILIES for d in DOSES
         for c in FAMILY_CONFIGS[f] for s in ("A","B")}
    got=set(zip(pos.family,pos.dose_key,pos.config_id,pos.side))
    if got!=exp:
        die(f"Variant family/config map mismatch, missing={exp-got}, extra={got-exp}")
    counts=pos.groupby(base+["family","dose_key","config_id","side"]).size()
    if len(counts)!=2268*56 or not counts.eq(1).all():
        die("Missing or duplicate model/UID/config/dose/side logits")
    for c in SCORES:
        x[c]=pd.to_numeric(x[c],errors="coerce")
    model_masks=x.model.isin(TEACHERS)
    required_cols={"native_logit_0","native_logit_1","main_logit_0","main_logit_1"}
    for m,g in x.groupby("model"):
        req=required_cols if m in TEACHERS else {"main_logit_0","main_logit_1","aux_logit_0","aux_logit_1","fused_logit_0","fused_logit_1"}
        if not np.isfinite(g[list(req)].to_numpy(float)).all():
            die(f"Non-finite required logits for {m}")
    x=x.merge(scales,on=["subject","seed","model"],how="left",validate="many_to_one")
    model_masks=x.model.isin(TEACHERS)
    if x.loc[model_masks,"native_raw_sd"].isna().any() or x.loc[~model_masks,"fused_raw_sd"].isna().any():
        die("No matching training scale for prediction fold")
    expected_primary=np.where(x.model.isin(TEACHERS),x.native_raw_sd,x.fused_raw_sd)
    stored=pd.to_numeric(x.scale_sd,errors="raise").to_numpy(float)
    acceptable=np.isclose(stored,expected_primary,rtol=1e-6,atol=1e-8)|np.isclose(stored,np.maximum(.1,expected_primary),rtol=1e-6,atol=1e-8)
    if not acceptable.all():
        i=int(np.flatnonzero(~acceptable)[0]);die(f"scale_sd differs from independently recomputed train SD at row {i}")
    main_sd=np.maximum(.1,x.main_raw_sd.to_numpy(float))
    stored_main=pd.to_numeric(x.main_scale_sd,errors="raise").to_numpy(float)
    acceptable=np.isclose(stored_main,x.main_raw_sd.to_numpy(float),rtol=1e-6,atol=1e-8)|np.isclose(stored_main,main_sd,rtol=1e-6,atol=1e-8)
    if not acceptable.all():
        i=int(np.flatnonzero(~acceptable)[0]);die(f"main_scale_sd differs from train logits at row {i}")
    x["scale_primary"]=np.maximum(.1,expected_primary)
    x["scale_main"]=main_sd
    p0=np.where(model_masks,x.native_logit_0,x.fused_logit_0)
    p1=np.where(model_masks,x.native_logit_1,x.fused_logit_1)
    x["M_primary"]=np.where(x.true_label.eq(1),p1-p0,p0-p1)/x.scale_primary
    x["M_main"]=np.where(x.true_label.eq(1),x.main_logit_1-x.main_logit_0,
                          x.main_logit_0-x.main_logit_1)/x.scale_main
    pos=x[~x.config_id.isin(["clean","zero"])].copy()
    x["dose_key"]=x.dose.round(2)
    pos=x[~x.config_id.isin(["clean","zero"])].copy()
    return x,pos


def verify_pair_metadata(old, pair_meta, long):
    meta=pair_meta.copy()
    meta["teacher"]=meta.teacher.map(canon);meta["student"]=meta.student.map(canon)
    for c in ("subject","seed","true_label"):
        meta[c]=pd.to_numeric(meta[c],errors="raise").astype(int)
    if len(meta)!=3402 or meta.duplicated(PAIR_KEYS).any():
        die("pair_metadata must contain 3402 unique source pairs")
    cols=PAIR_KEYS+["true_label","group","teacher_pred","student_pred"]
    base=old[cols].merge(meta[cols],on=PAIR_KEYS,suffixes=("_old","_new"),how="outer",indicator=True,validate="one_to_one")
    if not base._merge.eq("both").all():
        die("pair_metadata identity coverage differs from frozen pairs")
    for c in ("true_label","group","teacher_pred","student_pred"):
        if not base[f"{c}_old"].astype(str).equals(base[f"{c}_new"].astype(str)):
            die(f"pair_metadata {c} mismatch")
    if len(old)!=3402:
        die("Old pair row count changed")
    clean=long[long.config_id.eq("clean")].copy()
    # One output per model and validation UID, reused through all compatible model pairs.
    clean["model_pred"]=np.where(clean.model.isin(TEACHERS),
        np.where(clean.native_logit_1>clean.native_logit_0,1,0),
        np.where(clean.fused_logit_1>clean.fused_logit_0,1,0))
    correctness={}
    for r in meta.itertuples(index=False):
        for model,pred in ((r.teacher,int(r.teacher_pred)),(r.student,int(r.student_pred))):
            k=(int(r.subject),int(r.seed),model,str(r.uid))
            if k in correctness and correctness[k]!=pred:
                die(f"Model clean prediction changes across peer identity: {k}")
            correctness[k]=pred
    clean_lookup={(int(r.subject),int(r.seed),r.model,str(r.uid)):int(r.model_pred) for r in clean.itertuples()}
    if clean_lookup!=correctness:
        die("Recomputed clean output identities/predictions differ from frozen pair metadata")
    # Recheck the four cells from independently derived clean predictions and truth.
    grp=[]
    for r in old.itertuples(index=False):
        tp=correctness[(int(r.subject),int(r.seed),r.teacher,str(r.uid))]
        sp=correctness[(int(r.subject),int(r.seed),r.student,str(r.uid))]
        tc,sc=tp==int(r.true_label),sp==int(r.true_label)
        grp.append("both_correct" if tc and sc else "teacher_only" if tc else "student_only" if sc else "both_wrong")
    if not np.array_equal(np.asarray(grp),old.group.to_numpy()):
        die("Clean model logits do not reproduce frozen four-cell labels")
    # Original logits are an independent parity anchor, with the frozen 1e-5 tolerance.
    meta_idx=meta.set_index(PAIR_KEYS)
    errs=[]
    for r in old.itertuples(index=False):
        q=meta_idx.loc[(int(r.subject),int(r.seed),r.teacher,r.student,str(r.uid))]
        errs.extend(np.abs(np.array([q.t_logit_0,q.t_logit_1,q.s_logit_0,q.s_logit_1],float)-
                           np.array([r.t_logit_0,r.t_logit_1,r.s_logit_0,r.s_logit_1],float)))
    err=float(np.max(errs))
    if err>1e-5:die(f"Pair metadata logits differ from old index: {err:g}")
    clean_idx=clean.set_index(["subject","seed","model","uid"])
    clean_errs=[]
    for r in old.itertuples(index=False):
        t=clean_idx.loc[(int(r.subject),int(r.seed),r.teacher,str(r.uid))]
        s=clean_idx.loc[(int(r.subject),int(r.seed),r.student,str(r.uid))]
        clean_errs.extend(np.abs(np.asarray([t.native_logit_0,t.native_logit_1,
            s.fused_logit_0,s.fused_logit_1],float)-np.asarray(
            [r.t_logit_0,r.t_logit_1,r.s_logit_0,r.s_logit_1],float)))
    clean_err=float(np.max(clean_errs))
    if clean_err>1e-5:die(f"Recomputed clean logits differ from frozen pairs: {clean_err:g}")
    zero=long[long.config_id.eq("zero")].set_index(["subject","seed","model","uid"])
    cl=clean_idx.sort_index();ze=zero.sort_index()
    fields=[]
    for model in TEACHERS:fields.extend(["native_logit_0","native_logit_1","main_logit_0","main_logit_1"])
    for model in STUDENTS:fields.extend(["main_logit_0","main_logit_1","aux_logit_0","aux_logit_1","fused_logit_0","fused_logit_1"])
    for model in set(TEACHERS+STUDENTS):
        a=cl.xs(model,level="model");b=ze.xs(model,level="model")
        columns=(["native_logit_0","native_logit_1","main_logit_0","main_logit_1"] if model in TEACHERS
                 else ["main_logit_0","main_logit_1","aux_logit_0","aux_logit_1","fused_logit_0","fused_logit_1"])
        if not np.array_equal(a[columns].to_numpy(float),b[columns].to_numpy(float)):
            die(f"Zero-dose path is not bit-identical to clean for {model}")
    return correctness,max(err,clean_err)


def verify_dose_metadata(pos, meta, matched=False):
    m=meta.copy()
    if "uid" not in m and "uid_sha256" in m:
        uid_map={hashlib.sha256(str(uid).encode()).hexdigest():str(uid) for uid in pos.uid.unique()}
        if len(uid_map)!=pos.uid.nunique():die("UID hash collision")
        m["uid"]=m.uid_sha256.map(uid_map)
        if m.uid.isna().any():die("Input metadata UID hashes do not map to frozen predictions")
    required={"subject","seed","model","uid","family","config_id","dose","side"}
    if not required.issubset(m.columns):
        die(f"dose_meta missing {required-set(m.columns)}")
    wave_col=next((c for c in ("source_wave_sha256","waveform_sha256","source_waveform_sha256") if c in m),None)
    if wave_col is None:die("dose_meta missing physical waveform SHA")
    src_col=next((c for c in ("actual_source_r","raw_actual_r","source_r","source_actual_r") if c in m),None)
    eff_col=next((c for c in ("effective_r","effective_input_r") if c in m),None)
    if src_col is None or eff_col is None:
        die("dose_meta requires source and effective input relative changes")
    for c in ("subject","seed","dose"):
        m[c]=pd.to_numeric(m[c],errors="raise")
    m["subject"]=m.subject.astype(int);m["seed"]=m.seed.astype(int);m["model"]=m.model.map(canon)
    m["dose_key"]=m.dose.round(2)
    m[src_col]=pd.to_numeric(m[src_col],errors="raise")
    m[eff_col]=pd.to_numeric(m[eff_col],errors="raise")
    keys=["subject","seed","model","uid","family","dose_key","config_id","side"]
    if m.duplicated(keys).any():
        die("Duplicate dose_meta endpoint")
    extra=[c for c in ("pair_id","common_target","match_error","dose_risk","processed_input_sha256") if c in m]
    m=m[keys+[src_col,eff_col,wave_col]+extra].rename(
        columns={src_col:"meta_source_r",eff_col:"meta_effective_r",wave_col:"source_wave_sha256"})
    right=pos.merge(m,on=keys,how="outer",
                    suffixes=("_pred","_meta"),indicator=True,validate="one_to_one")
    if not right._merge.eq("both").all():
        die("Prediction/dose_meta identity mismatch")
    for a,b,label,tol in (("actual_source_r","meta_source_r","source dose",1e-8),("effective_r","meta_effective_r","input effective dose",1e-7)):
        assert_close(right[a],right[b],tol,label)
    # Per endpoint, A and B should be dose-matched within 1e-6 in physical input space.
    groupkeys=["subject","seed","model","uid","family","dose_key","config_id"]
    pivot=right.pivot(index=groupkeys,columns="side",values="meta_effective_r").reset_index()
    if not {"A","B"}.issubset(pivot.columns):
        die("Dose metadata lacks paired A/B endpoints")
    ratio=np.maximum(pivot.A,pivot.B)/np.maximum(np.minimum(pivot.A,pivot.B),1e-15)
    ratio_risk=(ratio>1.5)|(ratio<2/3)
    riskdf=pivot[groupkeys].copy()
    riskdf["endpoint_ratio"]=ratio
    riskdf["endpoint_risk"]=ratio_risk
    riskdf["any_endpoint_below_1pct"]=(pivot.A<.01)|(pivot.B<.01)
    riskdf["any_endpoint_above_30pct"]=(pivot.A>.30)|(pivot.B>.30)
    riskdf["max_effective_r"]=np.maximum(pivot.A,pivot.B)
    riskdf["pass_endpoint_rule"]=~(riskdf.endpoint_risk|riskdf.any_endpoint_below_1pct)
    # Both source sides should realize the same preprocessor-independent perturbation.
    srcpivot=right.pivot(index=groupkeys,columns="side",values="meta_source_r").reset_index()
    if not matched and np.max(np.abs(srcpivot.A-srcpivot.B))>1e-6:
        die("A/B source effective doses are not matched")
    if not matched:
        source_ratio=right.groupby(["subject","seed","uid","family","config_id","side","dose_key"])["meta_source_r"].mean().unstack("dose_key")
        if .05 in source_ratio and .10 in source_ratio and source_ratio[[.05,.10]].notna().all().all():
            err=np.abs(source_ratio[.05].to_numpy()-0.5*source_ratio[.10].to_numpy())
            if len(err) and np.max(err)>1e-6:
                die("Weak-dose source change is not half the paired strong dose")
        # A physical waveform is shared across all six models within each seed.
        waves=right.groupby(["subject","seed","uid","family","config_id","dose_key","side"]).agg(
            n_models=("model","nunique"),n_waves=("source_wave_sha256","nunique"))
        if not (waves.n_models.eq(6)&waves.n_waves.eq(1)).all():
            die("Main physical intervention waveform differs across models within a seed")
    else:
        if "common_target" not in right or "match_error" not in right:
            die("Input-matched metadata lacks target and match error")
        target=pd.to_numeric(right.common_target,errors="raise").to_numpy(float)
        err=pd.to_numeric(right.match_error,errors="raise").to_numpy(float)
        actual=right.meta_effective_r.to_numpy(float)
        if np.any(target<=0):
            die("Input-match target has zero/negative magnitude and needs explicit risk treatment")
        allowed=target*.05
        if np.any(np.abs(actual-target)>allowed+1e-8):
            die("Input-end match exceeds the locked ±5% relative tolerance")
        recomputed=np.abs(actual/target-1)
        if np.max(np.abs(recomputed-np.abs(err)))>1e-7:
            die("Stored input match error disagrees with effective dose")
    return right,riskdf



def waveform_audit(right):
    within=right.groupby(["subject","seed","uid","family","config_id","dose_key","side"],as_index=False).agg(
        n_models=("model","nunique"),n_waves=("source_wave_sha256","nunique"))
    if not (within.n_models.eq(6)&within.n_waves.eq(1)).all():
        die("Within-seed physical waveform mismatch")
    across=right.groupby(["subject","uid","family","config_id","dose_key","side"],as_index=False).agg(
        n_seeds=("seed","nunique"),n_waves=("source_wave_sha256","nunique"))
    across["different_across_seed"]=across.n_waves.gt(1)
    summary=across.groupby(["family","dose_key"],as_index=False).agg(
        n_uid_config_sides=("n_waves","size"),
        n_repeated_seeds=("n_seeds",lambda v:int(v.gt(1).sum())),
        n_different_across_seed=("different_across_seed","sum"),
        max_distinct_waves=("n_waves","max"))
    return within,across,summary


def zero_metadata_audit(zero):
    keys=["subject","seed","model","uid_sha256","operator","config_id","side"]
    if len(zero)!=27*2352 or zero.duplicated(keys).any():
        die("Zero-path metadata coverage mismatch")
    if not zero.family.eq("zero").all() or not np.allclose(zero.dose,0):
        die("Nonzero dose in zero-path audit")
    if not np.allclose(zero.actual_source_r,0,atol=1e-12) or not np.allclose(zero.effective_r,0,atol=1e-12):
        die("Nonzero source or effective dose in zero-path audit")
    groups=zero.groupby(["subject","seed","model","uid_sha256"]).agg(
        n=("side","size"),source=("source_wave_sha256","nunique"),
        processed=("processed_input_sha256","nunique"))
    if not (groups.n.eq(28)&groups.source.eq(1)&groups.processed.eq(1)).all():
        die("Zero paths do not share a single clean waveform per model/UID")
    return dict(rows=len(zero),model_uid_blocks=len(groups),all_zero=True)


def model_effects(x, pos):
    keys=["subject","seed","model","uid","family","dose_key","config_id"]
    clean=x[x.config_id.eq("clean")][["subject","seed","model","uid","M_primary","M_main"]].rename(
        columns={"M_primary":"M0","M_main":"M0_main"})
    pp=pos.merge(clean,on=["subject","seed","model","uid"],how="left",validate="many_to_one")
    if pp[["M0","M0_main"]].isna().any().any():die("Missing clean normalized score")
    pp["pred"]=np.where(pp.model.isin(TEACHERS),
        (pp.native_logit_1>pp.native_logit_0).astype(int),
        (pp.fused_logit_1>pp.fused_logit_0).astype(int))
    pp["pred_main"]=(pp.main_logit_1>pp.main_logit_0).astype(int)
    fields=["true_label","M_primary","M_main","effective_r","actual_source_r",
            "M0","M0_main","pred","pred_main"]
    a=pp[pp.side.eq("A")][keys+fields].rename(columns={c:c+"_A" for c in fields})
    b=pp[pp.side.eq("B")][keys+fields].rename(columns={c:c+"_B" for c in fields})
    out=a.merge(b,on=keys,how="outer",validate="one_to_one",indicator=True)
    if not out._merge.eq("both").all():die("Missing intervention side")
    out=out.drop(columns="_merge").rename(columns={
        "M_primary_A":"M_A","M_primary_B":"M_B","M_main_A":"M_A_main","M_main_B":"M_B_main",
        "M0_A":"M0_A","M0_main_A":"M0_A_main","effective_r_A":"r_A","effective_r_B":"r_B",
        "actual_source_r_A":"source_r_A","actual_source_r_B":"source_r_B"})
    for suffix in ("","_main"):
        ma="M_A" if not suffix else "M_A_main"
        mb="M_B" if not suffix else "M_B_main"
        m0="M0_A" if not suffix else "M0_A_main"
        la=out[m0]-out[ma];lb=out[m0]-out[mb]
        out["L_A"+suffix]=la;out["L_B"+suffix]=lb
        out["D"+suffix]=la-lb;out["U"+suffix]=np.abs(la)-np.abs(lb)
    return out

def pair_config_rows(old, model_cfg):
    tkeys=["subject","seed","teacher","uid","family","dose_key","config_id"]
    skeys=["subject","seed","student","uid","family","dose_key","config_id"]
    t=model_cfg[model_cfg.model.isin(TEACHERS)].copy().rename(columns={"model":"teacher"})
    s=model_cfg[model_cfg.model.isin(STUDENTS)].copy().rename(columns={"model":"student"})
    fields=["L_A","L_B","D","U","L_A_main","L_B_main","D_main","U_main",
            "M0_A","r_A","r_B","source_r_A","source_r_B","pred_A","pred_B","true_label_A"]
    t=t[tkeys+fields].rename(columns={c:"t_"+c for c in fields})
    s=s[skeys+fields].rename(columns={c:"s_"+c for c in fields})
    if t.duplicated(tkeys).any() or s.duplicated(skeys).any():
        die("Duplicate teacher/student configuration")
    z=old.merge(t,on=["subject","seed","teacher","uid"],how="left",validate="many_to_many")
    z=z.merge(s,on=skeys,how="left",validate="many_to_one")
    if z.t_D.isna().any() or z.s_D.isna().any():
        die("A model output did not map to an old teacher/student pair")
    if not z.t_true_label_A.eq(z.true_label).all() or not z.s_true_label_A.eq(z.true_label).all():
        die("Intervention truth does not match frozen pair index")
    for role,prefix in (("teacher","t"),("student","s")):
        for side in ("A","B"):
            z[f"{role}_{side}_correct"]=z[f"{prefix}_pred_{side}"].eq(z.true_label)
    return z


def aggregate_pair_configs(z, expected_rows=None):
    groupcols=PAIR_KEYS+["true_label","family","dose_key"]
    aggcols=[c for c in z if c.startswith(("t_","s_")) or c.endswith("_correct")]
    trial=z.groupby(groupcols+["group"],as_index=False)[aggcols].mean()
    ncfg=z.groupby(groupcols,as_index=False).config_id.nunique().rename(columns={"config_id":"n_configs"})
    trial=trial.merge(ncfg,on=groupcols,validate="one_to_one")
    expected={"F":1,"S":1,"P":4,"T":4,"W":4}
    for fam,n in expected.items():
        q=trial[trial.family.eq(fam)]
        if len(q) and not q.n_configs.eq(n).all():
            die(f"Unexpected repeat count for family {fam}")
    if expected_rows is not None and len(trial)!=expected_rows:
        die(f"Expected {expected_rows} aggregated pair rows, got {len(trial)}")
    return trial


def make_pair_effects(old, model_cfg):
    z=pair_config_rows(old,model_cfg)
    if len(z)!=3402*28:
        die(f"Expected 95,256 configuration-level pair rows, got {len(z)}")
    trial=aggregate_pair_configs(z,expected_rows=34020)
    return z,trial

def layer_effects(trial, d_t="t_D", d_s="s_D"):
    layers=[]
    grouper=["family","dose_key","subject","seed","teacher","student","true_label"]
    for key,g in trial.groupby(grouper,sort=False):
        by={name:g[g.group.eq(name)] for name in ("teacher_only","student_only","both_correct","both_wrong")}
        T,S,C=(by["teacher_only"],by["student_only"],by["both_correct"])
        if T.empty or S.empty or C.empty:
            continue
        et_t=float(T[d_t].mean()-C[d_t].mean())
        es_s=float(S[d_s].mean()-C[d_s].mean())
        row=dict(zip(grouper,key),n_T=len(T),n_S=len(S),n_C=len(C),n_B=len(by["both_wrong"]),
            E_T=et_t,E_S=es_s,H=et_t-es_s)
        # Decompose both primary terms into the original intervention sides.
        row.update(E_T_LA=float(T.t_L_A.mean()-C.t_L_A.mean()),
                   E_T_LB=float(T.t_L_B.mean()-C.t_L_B.mean()),
                   E_S_LA=float(S.s_L_A.mean()-C.s_L_A.mean()),
                   E_S_LB=float(S.s_L_B.mean()-C.s_L_B.mean()))
        row["H_from_L"]=(row["E_T_LA"]-row["E_T_LB"])-(row["E_S_LA"]-row["E_S_LB"])
        if abs(row["H_from_L"]-row["H"])>1e-8:
            die("H does not equal the decomposition from original L_A and L_B")
        row["U_T_correct_minus_wrong"]=float(T.t_U.mean()-T.s_U.mean())
        row["U_S_correct_minus_wrong"]=float(S.s_U.mean()-S.t_U.mean())
        layers.append(row)
    return pd.DataFrame(layers)


def subject_effects(layers, value="H", split=None):
    group=["family","dose_key","subject"]
    if split:
        group.append(split)
    return layers.groupby(group,as_index=False)[value].mean().rename(columns={value:"effect"})


def summarize_vectors(frame, metric, group_cols):
    rows=[]
    for key,g in frame.groupby(group_cols,sort=False):
        if not isinstance(key,tuple):key=(key,)
        v=g[metric].dropna().to_numpy(float)
        n=len(v)
        mean=float(np.mean(v)) if n else np.nan
        half=tdist.ppf(.975,n-1)*np.std(v,ddof=1)/np.sqrt(n) if n>1 else np.nan
        rows.append(dict(**dict(zip(group_cols,key)),n_subjects=n,mean=mean,
            ci95_low=mean-half,ci95_high=mean+half,
            positive=int((v>1e-12).sum()),tie=int((np.abs(v)<=1e-12).sum()),
            negative=int((v< -1e-12).sum()),signflip_p=signflip_p(v.tolist()) if n==9 else np.nan))
    return pd.DataFrame(rows)


def primary_tables(trial):
    layer=layer_effects(trial)
    cover=(layer.groupby(["family","dose_key"],as_index=False)
        .agg(eligible_layers=("H","size"),n_subjects=("subject","nunique")))
    subject=(layer.groupby(["family","dose_key","subject"],as_index=False)
        .agg(eligible_layers=("H","size"),E_T=("E_T","mean"),E_S=("E_S","mean"),H=("H","mean"),
             E_T_LA=("E_T_LA","mean"),E_T_LB=("E_T_LB","mean"),
             E_S_LA=("E_S_LA","mean"),E_S_LB=("E_S_LB","mean"),
             H_from_L=("H_from_L","mean")))
    for fam in FAMILIES:
        for dose in DOSES:
            c=cover[(cover.family==fam)&np.isclose(cover.dose_key,dose)]
            # Coverage can differ by dose only when results are missing. The full source index is fixed.
            if len(c)!=1 or int(c.iloc[0].eligible_layers)!=205 or int(c.iloc[0].n_subjects)!=9:
                die(f"Unexpected frozen T/S/C coverage for {fam}@{dose}: {c.to_dict('records')}")
    summaries=[]
    for (fam,dose),g in subject.groupby(["family","dose_key"],sort=False):
        for metric in ("E_T","E_S","H","E_T_LA","E_T_LB","E_S_LA","E_S_LB"):
            v=g[metric].to_numpy(float);mean=float(np.mean(v))
            half=T975_8*np.std(v,ddof=1)/3
            summaries.append(dict(family=fam,dose=dose,metric=metric,n_subjects=9,
                mean=mean,ci95_low=mean-half,ci95_high=mean+half,
                positive=int((v>1e-12).sum()),tie=int((np.abs(v)<=1e-12).sum()),
                negative=int((v< -1e-12).sum()),signflip_p=signflip_p(v.tolist())))
    sm=pd.DataFrame(summaries)
    main=sm[(sm.dose==.1)&(sm.metric=="H")].copy()
    main["holm_p"]=holm_adjust(main.signflip_p.to_list())
    sm["holm_p"]=np.nan
    sm.loc[(sm.dose==.1)&(sm.metric=="H"),"holm_p"]=main.holm_p.to_numpy()
    return layer,subject,cover,sm


def verify_precomputed(interventions, trial):
    must=set(PAIR_KEYS)|{"true_label","group","family","dose","d_teacher","d_student"}
    if not must.issubset(interventions.columns):
        die(f"interventions.csv schema missing {must-set(interventions.columns)}")
    q=interventions.copy()
    q["teacher"]=q.teacher.map(canon);q["student"]=q.student.map(canon)
    for c in ("subject","seed","true_label","dose"):
        q[c]=pd.to_numeric(q[c],errors="raise")
    q["subject"]=q.subject.astype(int);q["seed"]=q.seed.astype(int)
    q["dose_key"]=q.dose.round(2)
    keys=PAIR_KEYS+["family","dose_key"]
    if len(q)!=34020 or q.duplicated(keys).any():
        die("interventions.csv must contain 34020 unique trial/family/dose rows")
    merged=trial.merge(q[keys+["d_teacher","d_student"]],on=keys,how="outer",
                       suffixes=("_recomputed","_stored"),indicator=True,validate="one_to_one")
    if not merged._merge.eq("both").all():
        die("Recomputed trial score identity differs from interventions.csv")
    e1=assert_close(merged.t_D,merged.d_teacher,1e-7,"independent teacher D")
    e2=assert_close(merged.s_D,merged.d_student,1e-7,"independent student D")
    return max(e1,e2)


def make_clean_match(trial, threshold=.25):
    rows=[]
    layerkeys=["family","dose_key","subject","seed","teacher","student","true_label"]
    for key,g in trial.groupby(layerkeys,sort=False):
        T=g[g.group.eq("teacher_only")];S=g[g.group.eq("student_only")];C=g[g.group.eq("both_correct")]
        if T.empty or S.empty or C.empty:continue
        # Each incorrect partner trial is matched with replacement to nearest clean margin of its correct model.
        for role,targets,score_col,d_col,c_d_col in (
            ("T",T,"t_M0_A","t_D","t_D"),
            ("S",S,"s_M0_A","s_D","s_D")):
            for r in targets.itertuples(index=False):
                val=getattr(r,score_col)
                cscore="t_M0_A" if role=="T" else "s_M0_A"
                dist=np.abs(C[cscore].to_numpy(float)-float(val))
                ix=min(range(len(C)),key=lambda j:(dist[j],str(C.iloc[j].uid)))
                c=C.iloc[ix]
                cval=float(c.t_D if role=="T" else c.s_D)
                obs=float(getattr(r,d_col))
                rows.append(dict(family=key[0],dose=key[1],subject=key[2],seed=key[3],
                    teacher=key[4],student=key[5],true_label=key[6],role=role,
                    target_uid=str(r.uid),control_uid=str(c.uid),score_distance=float(dist[ix]),
                    target_D=obs,control_D=cval,effect_D=obs-cval,
                    target_L_A=float(r.t_L_A if role=="T" else r.s_L_A),
                    control_L_A=float(c.t_L_A if role=="T" else c.s_L_A),
                    target_L_B=float(r.t_L_B if role=="T" else r.s_L_B),
                    control_L_B=float(c.t_L_B if role=="T" else c.s_L_B)))
    m=pd.DataFrame(rows)
    if m.empty:die("Clean-score matching produced no events")
    result=[]
    for (fam,dose,subject,seed,teacher,student,hand),g in m.groupby(
            ["family","dose","subject","seed","teacher","student","true_label"],sort=False):
        by={r:g[g.role.eq(r)] for r in ("T","S")}
        if by["T"].empty or by["S"].empty:continue
        full_t=by["T"].effect_D.mean();full_s=by["S"].effect_D.mean()
        near={r:by[r][by[r].score_distance.le(.25)] for r in ("T","S")}
        near_t=near["T"].effect_D.mean() if len(near["T"]) else np.nan
        near_s=near["S"].effect_D.mean() if len(near["S"]) else np.nan
        result.append(dict(family=fam,dose=dose,subject=subject,seed=seed,teacher=teacher,
            student=student,true_label=hand,n_T=len(by["T"]),n_S=len(by["S"]),
            matched_T_025=len(near["T"]),matched_S_025=len(near["S"]),
            E_T_matched=full_t,E_S_matched=full_s,H_matched=full_t-full_s,
            E_T_025=near_t,E_S_025=near_s,H_025=near_t-near_s))
    layer=pd.DataFrame(result)
    subject=layer.groupby(["family","dose","subject"],as_index=False).agg(
        eligible_layers=("H_matched","size"),E_T=("E_T_matched","mean"),E_S=("E_S_matched","mean"),
        H=("H_matched","mean"),E_T_025=("E_T_025","mean"),E_S_025=("E_S_025","mean"),
        H_025=("H_025","mean"),covered_T=("matched_T_025","sum"),covered_S=("matched_S_025","sum"),
        possible_T=("n_T","sum"),possible_S=("n_S","sum"))
    subject["coverage_T_025"]=subject.covered_T/subject.possible_T
    subject["coverage_S_025"]=subject.covered_S/subject.possible_S
    return m,layer,subject


def make_model_summaries(model_cfg, correctness):
    records=[]
    for r in model_cfg.itertuples(index=False):
        key=(int(r.subject),int(r.seed),r.model,str(r.uid))
        pred=correctness.get(key)
        if pred is None:die(f"Missing model correctness {key}")
        records.append(dict(subject=r.subject,seed=r.seed,model=r.model,uid=r.uid,
            family=r.family,dose=r.dose_key,correct=int(pred==int(r.true_label_A)),
            L_A=r.L_A,L_B=r.L_B,D=r.D,U=r.U,
            L_A_main=r.L_A_main,L_B_main=r.L_B_main,D_main=r.D_main,U_main=r.U_main,
            M0=r.M0_A,true_label=int(r.true_label_A),
            r_A=r.r_A,r_B=r.r_B,source_r_A=r.source_r_A,source_r_B=r.source_r_B))
    return pd.DataFrame(records)


def same_waveform_and_layer_u(trial, model_trial, model_cfg, correctness):
    # Deduplicate roles by model identity. Require correctness invariant across every peer pairing.
    rows=[]
    for key,g in model_trial.groupby(["subject","seed","uid","family","dose_key"],sort=False):
        s,seed,uid,fam,dose=key
        trows=g[g.model.isin(TEACHERS)].copy();srows=g[g.model.isin(STUDENTS)].copy()
        if len(trows)!=3 or len(srows)!=3:continue
        for q in (trows,srows):
            expected=[correctness[(int(s),int(seed),r.model,str(uid))] for r in q.itertuples()]
            if q.model.nunique()!=3:
                die("Model identities not unique within same waveform role")
            q["is_correct"]=expected
        if trows.is_correct.nunique()<2 or srows.is_correct.nunique()<2:continue
        rows.append(dict(subject=s,seed=seed,uid=uid,family=fam,dose=dose,
            teacher_U_correct=float(trows[trows.is_correct.eq(1)].U.mean()),
            teacher_U_wrong=float(trows[trows.is_correct.eq(0)].U.mean()),
            student_U_correct=float(srows[srows.is_correct.eq(1)].U.mean()),
            student_U_wrong=float(srows[srows.is_correct.eq(0)].U.mean()),
            teacher_U_correct_minus_wrong=float(trows[trows.is_correct.eq(1)].U.mean()-trows[trows.is_correct.eq(0)].U.mean()),
            student_U_correct_minus_wrong=float(srows[srows.is_correct.eq(1)].U.mean()-srows[srows.is_correct.eq(0)].U.mean()),
            teacher_LA_correct=float(trows[trows.is_correct.eq(1)].L_A.mean()),
            student_LA_correct=float(srows[srows.is_correct.eq(1)].L_A.mean())))
    same=pd.DataFrame(rows)
    if same.empty:die("No same-waveform both-role mixed records")
    full=same.groupby(["subject","seed","uid"]).size()
    if len(full)!=116 or same.uid.nunique()!=109:
        die(f"Expected 109 source UIDs / 116 UID-seeds, found {same.uid.nunique()}/{len(full)}")
    uid=same.groupby(["subject","uid","family","dose"],as_index=False).agg(
        teacher_U=("teacher_U_correct_minus_wrong","mean"),
        student_U=("student_U_correct_minus_wrong","mean"),
        teacher_LA=("teacher_LA_correct","mean"),student_LA=("student_LA_correct","mean"),
        n_uidseed=("seed","nunique"))
    subj=uid.groupby(["family","dose","subject"],as_index=False).agg(
        teacher_U=("teacher_U","mean"),student_U=("student_U","mean"),
        n_UID=("uid","nunique"))
    subj["difference_teacher_minus_student"]=subj.teacher_U-subj.student_U
    # The 212 layer check includes strata with both T-only and S-only disagreement rows.
    U_layers=[]
    keys=["family","dose_key","subject","seed","teacher","student","true_label"]
    for key,g in trial.groupby(keys,sort=False):
        T=g[g.group.eq("teacher_only")];S=g[g.group.eq("student_only")]
        if T.empty or S.empty:continue
        U_layers.append(dict(zip(keys,key),n_T=len(T),n_S=len(S),
            U_T_correct_minus_wrong=float((T.t_U-T.s_U).mean()),
            U_S_correct_minus_wrong=float((S.s_U-S.t_U).mean())))
    ul=pd.DataFrame(U_layers)
    count=ul.groupby(["family","dose_key"]).size()
    if not (count==212).all():
        die(f"Expected 212 bidirectional-disagreement U layers, got {count.to_dict()}")
    return same,uid,subj,ul


def risk_tables(dose_meta, riskdf, pair_cfg):
    # Retain a complete UID/config only when all six model paths pass both endpoint checks.
    base=["subject","seed","uid","family","dose_key","config_id"]
    common=riskdf.groupby(base,as_index=False).agg(
        n_models=("model","nunique"),common_pass=("pass_endpoint_rule","all"),
        any_ratio_risk=("endpoint_risk","any"),any_below_1pct=("any_endpoint_below_1pct","any"),
        any_above_30pct=("any_endpoint_above_30pct","any"))
    if not common.n_models.eq(6).all():
        die("Risk audit lacks all six model input paths")
    joined=pair_cfg.merge(common,on=base,how="left",validate="many_to_one")
    if joined.common_pass.isna().any():
        die("Risk filter does not cover every matched waveform/config")
    safe=joined[joined.common_pass].copy()
    group=PAIR_KEYS+["family","dose_key","group"]
    metrics=[c for c in safe if c.startswith(("t_","s_"))]
    safe_trial=safe.groupby(group,as_index=False)[metrics].mean()
    summaries=[]
    for (fam,dose),g in riskdf.groupby(["family","dose_key"],sort=False):
        cg=common[(common.family==fam)&np.isclose(common.dose_key,dose)]
        summaries.append(dict(family=fam,dose=dose,n_model_config_endpoints=len(g),
            n_ratio_or_low=int((g.endpoint_risk|g.any_endpoint_below_1pct).sum()),
            pct_ratio_or_low=100*float((g.endpoint_risk|g.any_endpoint_below_1pct).mean()),
            n_above_30pct=int(g.any_endpoint_above_30pct.sum()),
            pct_above_30pct=100*float(g.any_endpoint_above_30pct.mean()),
            n_common_uid_config=len(cg),n_common_pass=int(cg.common_pass.sum()),
            n_endpoints_above_20pct=int(g.max_effective_r.gt(.20).sum()) if fam=="S" else 0,
            max_effective_r=float(g.max_effective_r.max())))
    return joined,safe_trial,pd.DataFrame(summaries),common



def stratified_summaries(layer):
    outs=[]
    for split in ("seed","true_label","teacher","student"):
        per=layer.groupby(["family","dose_key","subject",split],as_index=False).agg(
            E_T=("E_T","mean"),E_S=("E_S","mean"),H=("H","mean"),n_layers=("H","size"))
        for (fam,dose,stratum),g in per.groupby(["family","dose_key",split],sort=False):
            for metric in ("E_T","E_S","H"):
                v=g[metric].to_numpy(float);n=len(v);mean=float(v.mean())
                half=tdist.ppf(.975,n-1)*np.std(v,ddof=1)/np.sqrt(n) if n>1 else np.nan
                outs.append(dict(split=split,family=fam,dose=dose,stratum=stratum,metric=metric,
                    n_subjects=n,mean=mean,ci95_low=mean-half,ci95_high=mean+half,
                    positive=int((v>1e-12).sum()),tie=int((np.abs(v)<=1e-12).sum()),
                    negative=int((v< -1e-12).sum())))
    return pd.DataFrame(outs)


def pair_summaries(layer):
    per=layer.groupby(["family","dose_key","teacher","student","subject"],as_index=False).agg(
        E_T=("E_T","mean"),E_S=("E_S","mean"),H=("H","mean"),n_layers=("H","size"))
    rows=[]
    for (fam,dose,teacher,student),g in per.groupby(["family","dose_key","teacher","student"],sort=False):
        for metric in ("E_T","E_S","H"):
            vals=g[metric].to_numpy(float);n=len(vals);mean=float(vals.mean())
            half=tdist.ppf(.975,n-1)*np.std(vals,ddof=1)/np.sqrt(n) if n>1 else np.nan
            rows.append(dict(family=fam,dose=dose,teacher=teacher,student=student,metric=metric,
                n_subjects=n,mean=mean,ci95_low=mean-half,ci95_high=mean+half,
                positive=int((vals>1e-12).sum()),tie=int((np.abs(vals)<=1e-12).sum()),
                negative=int((vals< -1e-12).sum())))
    return per,pd.DataFrame(rows)


def leave_one_subject_out(subject):
    rows=[]
    for (fam,dose),g in subject.groupby(["family","dose_key"],sort=False):
        for omitted in SUBJECTS:
            keep=g[g.subject.ne(omitted)]
            if len(keep)!=8:die(f"Cannot form 8-person leave-one-out set for {fam}@{dose}")
            rows.append(dict(family=fam,dose=dose,omitted_subject=omitted,
                mean_E_T=float(keep.E_T.mean()),mean_E_S=float(keep.E_S.mean()),
                mean_H=float(keep.H.mean()),sign_H=int(np.sign(keep.H.mean()))))
    return pd.DataFrame(rows)


def model_sensitivity_tables(model_trial):
    rows=[]
    for (fam,dose,model,seed,hand),g in model_trial.groupby(
            ["family","dose_key","model","seed","true_label"],sort=False):
        for sub,gs in g.groupby("subject"):
            rows.append(dict(family=fam,dose=dose,model=model,seed=seed,true_label=hand,
                subject=sub,n_UID=len(gs),L_A=float(gs.L_A.mean()),L_B=float(gs.L_B.mean()),
                D=float(gs.D.mean()),U=float(gs.U.mean()),correct_rate=float(gs.correct.mean())))
    per=pd.DataFrame(rows)
    summary=[]
    for (fam,dose,model,seed,hand),g in per.groupby(
            ["family","dose","model","seed","true_label"],sort=False):
        for metric in ("L_A","L_B","D","U","correct_rate"):
            vals=g[metric].to_numpy(float);n=len(vals);mean=float(vals.mean())
            half=tdist.ppf(.975,n-1)*np.std(vals,ddof=1)/np.sqrt(n) if n>1 else np.nan
            summary.append(dict(family=fam,dose=dose,model=model,seed=seed,true_label=hand,
                metric=metric,n_subjects=n,mean=mean,ci95_low=mean-half,ci95_high=mean+half))
    return per,pd.DataFrame(summary)


def dose_comparisons(subject):
    high=subject[subject.dose_key.eq(.1)].set_index(["family","subject"])
    low=subject[subject.dose_key.eq(.05)].set_index(["family","subject"])
    common=high[["E_T","E_S","H"]].join(low[["E_T","E_S","H"]],lsuffix="_10",rsuffix="_05",how="inner")
    rows=[]
    for fam,g in common.groupby(level=0,sort=False):
        for metric in ("E_T","E_S","H"):
            vals=(g[f"{metric}_10"]-g[f"{metric}_05"]).to_numpy(float)
            n=len(vals);mean=float(vals.mean())
            half=tdist.ppf(.975,n-1)*np.std(vals,ddof=1)/np.sqrt(n) if n>1 else np.nan
            rows.append(dict(family=fam,metric=f"10%-minus-5% {metric}",n_subjects=n,
                mean=mean,ci95_low=mean-half,ci95_high=mean+half,
                signflip_p=signflip_p(vals.tolist()) if n==9 else np.nan))
    return pd.DataFrame(rows)

def ba_from_values(y, pred):
    y=np.asarray(y,dtype=int);pred=np.asarray(pred,dtype=int)
    if set(np.unique(y))!={0,1}:return np.nan
    return float(50*((pred[y==0]==0).mean()+(pred[y==1]==1).mean()))


def balanced_accuracy_tables(x, model_cfg):
    clean=x[x.config_id.eq("clean")].copy()
    clean["pred_primary"]=np.where(clean.model.isin(TEACHERS),
        (clean.native_logit_1>clean.native_logit_0).astype(int),
        (clean.fused_logit_1>clean.fused_logit_0).astype(int))
    clean["pred_main"]=(clean.main_logit_1>clean.main_logit_0).astype(int)
    base=[]
    for (sub,seed,model),g in clean.groupby(["subject","seed","model"]):
        base.append(dict(subject=sub,seed=seed,model=model,BA_primary=ba_from_values(g.true_label,g.pred_primary),
            BA_main=ba_from_values(g.true_label,g.pred_main)))
    base=pd.DataFrame(base)
    variants=[]
    for key,g in model_cfg.groupby(["subject","seed","model","family","dose_key","config_id"],sort=False):
        y=g.true_label_A.to_numpy(int)
        for side in ("A","B"):
            variants.append(dict(subject=key[0],seed=key[1],model=key[2],family=key[3],
                dose=key[4],config_id=key[5],side=side,
                BA_perturbed_primary=ba_from_values(y,g[f"pred_{side}"]),
                BA_perturbed_main=ba_from_values(y,g[f"pred_main_{side}"]),
                ))
    v=pd.DataFrame(variants).merge(base,on=["subject","seed","model"],validate="many_to_one")
    v["drop_primary"]=v.BA_primary-v.BA_perturbed_primary
    v["drop_main"]=v.BA_main-v.BA_perturbed_main
    return base,v


def prepare_matched(raw, clean, scales):
    m=raw.copy()
    for c in ("subject","seed","true_label","dose","actual_source_r","effective_r"):
        m[c]=pd.to_numeric(m[c],errors="raise")
    m["subject"]=m.subject.astype(int);m["seed"]=m.seed.astype(int)
    m["true_label"]=m.true_label.astype(int);m["model"]=m.model.map(canon);m["uid"]=m.uid.astype(str)
    m["dose_key"]=m.dose.round(2)
    expected={f+"_input_matched" for f in FAMILIES}
    base=["subject","seed","model","uid"]
    if len(m)!=2268*28 or set(m.family)!=expected or not m.dose_key.eq(.1).all():
        die("Matched prediction coverage mismatch")
    if m.duplicated(base+["family","config_id","side"]).any():
        die("Duplicate matched prediction")
    counts=m.groupby(base).size()
    if len(counts)!=2268 or not counts.eq(28).all():die("Incomplete matched model/UID coverage")
    for c in SCORES:m[c]=pd.to_numeric(m[c],errors="coerce")
    m=m.merge(scales,on=["subject","seed","model"],how="left",validate="many_to_one")
    teacher=m.model.isin(TEACHERS)
    for model,g in m.groupby("model"):
        cols=["native_logit_0","native_logit_1","main_logit_0","main_logit_1"] if model in TEACHERS else ["main_logit_0","main_logit_1","aux_logit_0","aux_logit_1","fused_logit_0","fused_logit_1"]
        if not np.isfinite(g[cols].to_numpy(float)).all():die("Non-finite matched logits")
    s=np.where(teacher,m.native_raw_sd,m.fused_raw_sd)
    if not np.isfinite(s).all():die("Missing matched training scale")
    for stored,actual in ((m.scale_sd,s),(m.main_scale_sd,m.main_raw_sd.to_numpy(float))):
        z=pd.to_numeric(stored,errors="raise").to_numpy(float)
        if not (np.isclose(z,actual,rtol=1e-6,atol=1e-8)|np.isclose(z,np.maximum(.1,actual),rtol=1e-6,atol=1e-8)).all():
            die("Matched scale mismatch")
    p0=np.where(teacher,m.native_logit_0,m.fused_logit_0)
    p1=np.where(teacher,m.native_logit_1,m.fused_logit_1)
    m["M_primary"]=np.where(m.true_label.eq(1),p1-p0,p0-p1)/np.maximum(.1,s)
    m["M_main"]=np.where(m.true_label.eq(1),m.main_logit_1-m.main_logit_0,m.main_logit_0-m.main_logit_1)/np.maximum(.1,m.main_raw_sd)
    clean_ids=clean[clean.config_id.eq("clean")][base+["true_label"]]
    ids=m[base+["true_label"]].drop_duplicates().merge(clean_ids,on=base,how="outer",suffixes=("_m","_c"),indicator=True,validate="one_to_one")
    if not ids._merge.eq("both").all() or not ids.true_label_m.eq(ids.true_label_c).all():
        die("Matched validation identity/label mismatch")
    return m


def generic_subject(layer):
    return layer.groupby(["family","dose_key","subject"],as_index=False).agg(
        eligible_layers=("H","size"),E_T=("E_T","mean"),E_S=("E_S","mean"),H=("H","mean"),
        E_T_LA=("E_T_LA","mean"),E_T_LB=("E_T_LB","mean"),
        E_S_LA=("E_S_LA","mean"),E_S_LB=("E_S_LB","mean"))


def generic_summary(subject):
    out=[]
    for metric in ("E_T","E_S","H","E_T_LA","E_T_LB","E_S_LA","E_S_LB"):
        out.append(summarize_vectors(subject,metric,["family","dose_key"]))
        out[-1]["metric"]=metric
    return pd.concat(out,ignore_index=True)


def read_folds(root):
    run=root/"runs"/"BNCI2014001"
    folds=[run/f"s{s}_seed{seed}" for s in SUBJECTS for seed in SEEDS]
    for f in folds:
        if not (f/"fold.complete.json").is_file():die(f"Missing sealed fold: {f}")
    return folds


def load_folds(folds,filename):
    return pd.concat([read_csv(f/filename) for f in folds],ignore_index=True)


def locate_meta(root,folds,filename):
    # Input metadata may live in a separate immutable fold tree.
    candidates=[root/"inputs"/"folds",root/"inputs",root/"runs"/"BNCI2014001"]
    for base in candidates:
        paths=[base/f"s{s}_seed{seed}"/filename for s in SUBJECTS for seed in SEEDS]
        if all(p.is_file() for p in paths):
            return pd.concat([read_csv(p) for p in paths],ignore_index=True)
    if all((f/filename).is_file() for f in folds):return load_folds(folds,filename)
    die(f"Cannot locate complete fold metadata {filename}")


def fmt(v):
    return f"{float(v):+.4f}" if pd.notna(v) else "—"



def supplementary_tables(trial, riskdf, ba):
    keys=["family","dose_key","subject","seed","teacher","student","true_label"]
    expanded=[]
    endpoints=[]
    for key,g in trial.groupby(keys,sort=False):
        base=dict(zip(keys,key))
        by={k:g[g.group.eq(k)] for k in ("teacher_only","student_only","both_correct","both_wrong")}
        T,S,C=(by[k] for k in ("teacher_only","student_only","both_correct"))
        if len(T) and len(C):
            expanded.append(dict(base,metric="E_T",effect=float(T.t_D.mean()-C.t_D.mean()),
                n_target=len(T),n_control=len(C)))
        if len(S) and len(C):
            expanded.append(dict(base,metric="E_S",effect=float(S.s_D.mean()-C.s_D.mean()),
                n_target=len(S),n_control=len(C)))
        for name,q in by.items():
            if q.empty:continue
            for role in ("t","s"):
                endpoints.append(dict(base,group=name,role=role,n_trials=len(q),
                    **{m:float(q[f"{role}_{m}"].mean()) for m in METRICS}))
    expanded=pd.DataFrame(expanded)
    e_sub=expanded.groupby(["family","dose_key","subject","metric"],as_index=False).agg(
        effect=("effect","mean"),n_layers=("effect","size"))
    e_sum=summarize_vectors(e_sub,"effect",["family","dose_key","metric"])
    counts=expanded.groupby(["family","dose_key","metric"]).size().unstack("metric")
    if not ((counts.E_T==345)&(counts.E_S==293)).all():
        die(f"Expanded coverage mismatch: {counts.to_dict()}")
    # Merge seeds before forming contrasts. Each unique UID within a group gets equal weight.
    pooledkeys=["family","dose_key","subject","teacher","student","true_label"]
    pooled=trial.groupby(pooledkeys+["uid","group"],as_index=False)[["t_D","s_D"]].mean()
    poolrows=[]
    for key,g in pooled.groupby(pooledkeys,sort=False):
        T=g[g.group.eq("teacher_only")];S=g[g.group.eq("student_only")];C=g[g.group.eq("both_correct")]
        if T.empty or S.empty or C.empty:continue
        et=float(T.t_D.mean()-C.t_D.mean());es=float(S.s_D.mean()-C.s_D.mean())
        poolrows.append(dict(zip(pooledkeys,key),E_T=et,E_S=es,H=et-es,n_T=len(T),n_S=len(S),n_C=len(C)))
    poollayer=pd.DataFrame(poolrows)
    if not poollayer.groupby(["family","dose_key"]).size().eq(137).all():
        die("Pooled-seed UID-equal coverage does not match 137 layers")
    poolsub=generic_subject(poollayer.assign(E_T_LA=0.,E_T_LB=0.,E_S_LA=0.,E_S_LB=0.))
    poolsum=pd.concat([summarize_vectors(poolsub,m,["family","dose_key"]).assign(metric=m)
                        for m in ("E_T","E_S","H")],ignore_index=True)
    risk_model=riskdf.groupby(["family","dose_key","model"],as_index=False).agg(
        n_config=("endpoint_ratio","size"),risk_rate=("pass_endpoint_rule",lambda v:1-float(v.mean())),
        low_rate=("any_endpoint_below_1pct","mean"),high_rate=("any_endpoint_above_30pct","mean"),
        median_ratio=("endpoint_ratio","median"),max_effective_r=("max_effective_r","max"))
    # Equal-weight subjects after averaging configurations, sides, seeds and models within role.
    b=ba.copy()
    b["role"]=np.where(b.model.isin(TEACHERS),"teacher","student")
    ba_sub=b.groupby(["family","dose","role","side","subject"],as_index=False)[
        ["BA_primary","BA_perturbed_primary","drop_primary","BA_main","BA_perturbed_main","drop_main"]].mean()
    ba_sum=pd.concat([summarize_vectors(ba_sub,m,["family","dose","role","side"]).assign(metric=m)
        for m in ("BA_primary","BA_perturbed_primary","drop_primary","BA_main","BA_perturbed_main","drop_main")],
        ignore_index=True)
    return {"expanded_layers.csv":expanded,"expanded_subject.csv":e_sub,"expanded_summary.csv":e_sum,
        "raw_endpoint_layers.csv":pd.DataFrame(endpoints),"uid_pooled_layers.csv":poollayer,
        "uid_pooled_summary.csv":poolsum,"risk_by_model.csv":risk_model,
        "ba_subject.csv":ba_sub,"ba_summary.csv":ba_sum}


def append_interpretation(outdir,sm,matched,clean,same,ul,risks,loo,ba_summary):
    lines=["","## 辅助复核结果","",
        "下表的匹配结果采用各模型输入端匹配，物理波形可因模型而异。近邻结果仅保留干净分数距离不超过 0.25 的匹配。","",
        "| 干预 | 主 H | 输入匹配 H | 近邻 H | 近邻覆盖 T / S | 删一人 H 范围 |",
        "|---|---:|---:|---:|---|---|"]
    for fam in FAMILIES:
        h=float(sm[(sm.family==fam)&sm.dose.eq(.1)&sm.metric.eq("H")]["mean"].iloc[0])
        mat=matched[(matched.family==fam)&matched.dose_key.eq(.1)&matched.metric.eq("H")]
        cm=clean[(clean.family==fam)&clean.dose.eq(.1)]
        lo=loo[(loo.family==fam)&loo.dose.eq(.1)].mean_H
        lines.append(f"| {fam} | {fmt(h)} | {fmt(mat['mean'].iloc[0])} | {fmt(cm.H_025.mean())} | "
            f"{100*cm.covered_T.sum()/cm.possible_T.sum():.1f}% / {100*cm.covered_S.sum()/cm.possible_S.sum():.1f}% | "
            f"[{fmt(lo.min())}, {fmt(lo.max())}] |")
    lines+=["","近邻覆盖按独对记录计数。H 的近邻估计先在可用层内计算，缺少任一角色匹配的层不贡献 H。","",
        "| 干预 | 同波形教师 U 差 | 同波形学生 U 差 | 10% 风险模型配置占比 |",
        "|---|---:|---:|---:|"]
    for fam in FAMILIES:
        q=same[(same.family==fam)&same.dose.eq(.1)]
        r=risks[(risks.family==fam)&risks.dose.eq(.1)]
        lines.append(f"| {fam} | {fmt(q.teacher_U.mean())} | {fmt(q.student_U.mean())} | {r.pct_ratio_or_low.iloc[0]:.1f}% |")
    lines+=["","U 差为正确模型减错误模型的绝对变化选择性。同波形表先合并同一 UID 的种子，再按人等权。"
        "风险指任一输入端小于 1% 或两端剂量比超出 [2/3, 1.5]。","",
        "主检验的 H 需要同时查看 E_T、E_S 及原始 L。"
        "各变体实际平衡准确率下降见 ba_summary.csv，正值表示下降，单位为百分点。"
        "212 层双向独对敏感性、逐模型和手别结果见对应详表。","",
        "本轮为校准内探索性机制筛查。共享数据和重叠训练折限制了区间与符号翻转的独立性解释。"
        "输入匹配和近邻筛选可能改变支持范围，不能据此推断皮层因果来源。",""]
    with require_report_output(outdir/"report.md").open("a",encoding="utf-8") as f:f.write("\n".join(lines))

def report(outdir,sm,subject,risks,audit,matched_sm,clean_subject,same_subject,ba):
    main=sm[(sm.dose.eq(.1))].pivot(index="family",columns="metric",values="mean")
    h=sm[(sm.dose.eq(.1))&(sm.metric.eq("H"))].set_index("family")
    lines=["# MI 判别证据干预分析","",
      "本报告仅使用校准集内部验证。各模型按冻结训练折复现，干预期间不更新参数。结果用于机制筛查，外层测试集未使用。","",
      "## 主检验","",
      "每层按被试、种子、师生对和真实手别划分。先逐变体计算 L、D、U，再在试次内平均。"
      "E_T 为教师独对组与均对组的教师 D 差，E_S 为学生独对组与均对组的学生 D 差，H=E_T−E_S。"
      "先层内平均，再按被试等权。95% 区间为未校正的配对 t 区间，双侧精确符号翻转枚举 512 种，含平局。五项主剂量 H 使用 Holm 校正。","",
      "| 干预 | E_T | E_S | H | 95% CI | 精确 p | Holm p | 正/平/负 |",
      "|---|---:|---:|---:|---|---:|---:|---|"]
    for fam in FAMILIES:
        r=h.loc[fam]
        lines.append(f"| {fam} | {fmt(main.loc[fam,'E_T'])} | {fmt(main.loc[fam,'E_S'])} | {fmt(r['mean'])} | [{fmt(r.ci95_low)}, {fmt(r.ci95_high)}] | {r.signflip_p:.4f} | {r.holm_p:.4f} | {int(r.positive)}/{int(r.tie)}/{int(r.negative)} |")
    lines += ["","F 比较 μ 与 β 衰减，P 比较跨频相位组织，T 比较局部重排与循环移动，W 比较集中与分散衰减，S 比较 C3/C4 与 P1/P2 空间替换。B 侧也是主动干预。","",
      "## 解释与边界","",
      "H 表示两类模型的额外选择性损失之差。方向需要结合 E_T、E_S 和两侧原始损失判断。"
      "单独显著的 H 不证明双向互补。模型输入处理可能改变有效扰动，输入匹配也会改变各模型接收的物理波形。"
      "未显著不等于证明没有差异。","",
      "## 复核文件","",
      "- primary_summary.csv、subject_effects.csv、layer_effects.csv 保存主检验及两侧分解。",
      "- matched_summary.csv 为模型输入端匹配复核。clean_match_subject.csv 为干净分数近邻及 0.25 阈值覆盖。",
      "- same_wave_subject.csv 为同波形 UID 等权结果。bidirectional_u_layers.csv 为双向独对层的敏感性。",
      "- risk_summary.csv、risk_restricted_summary.csv 记录输入剂量风险及共同通过后的结果。",
      "- ba_variants.csv 记录每折每变体的平衡准确率和干净基线下降，单位为百分点。",
      "- pair_summary.csv、stratified_summary.csv、leave_one_subject_out.csv、dose_comparison.csv 和 student_main_summary.csv 为辅助复核。",
      "- audit.json 记录身份、四格、覆盖、分母和独立复算检查。","",
      f"主检验每项覆盖 205 层和 9 人。同波形复核覆盖 109 个 UID、116 个 UID×种子。独对双向层覆盖 212 层。"
      f"干净分数近邻阈值覆盖及输入匹配结果见相应 CSV。","",
      "## 判读条件","",
      "只有主 H 校正通过、弱剂量与干净分数匹配方向相容、删去单人不翻转、正确方目标干预确实降低证据且剂量检查通过，才可提出机制候选。"
      "还需检查原始两侧损失、共同通过和输入匹配是否一致。双向候选要求双方额外依赖方向相反并得到同波形复核支持。",""]
    require_report_output(outdir/"report.md").write_text("\n".join(lines),encoding="utf-8")


def run(root,pairs_path,outdir):
    outdir=require_report_output(outdir/"audit.json").parent
    outdir.mkdir(parents=True,exist_ok=True)
    folds=read_folds(root)
    old=check_source_pairs(pairs_path)
    train=load_folds(folds,"train_logits.csv")
    train,scales=compute_scales(train)
    raw=load_folds(folds,"predictions_long.csv")
    x,pos=verify_long_table(raw,train,scales)
    meta=load_folds(folds,"pair_metadata.csv") if all((f/"pair_metadata.csv").is_file() for f in folds) else read_csv(root/"pair_metadata.csv")
    correctness,clean_error=verify_pair_metadata(old,meta,x)
    dose_meta=locate_meta(root,folds,"dose_meta.csv")
    main_endpoints,riskdf=verify_dose_metadata(pos,dose_meta)
    within,waves,wave_summary=waveform_audit(main_endpoints)
    zero_audit=zero_metadata_audit(locate_meta(root,folds,"zero_path_audit.csv"))
    cfg=model_effects(x,pos)
    z,trial=make_pair_effects(old,cfg)
    layer,subject,cover,sm=primary_tables(trial)
    # Independent implementation of the preregistered scoring routine.
    from experiments.bidir.mi_evidence_contrasts_001 import validate_inputs, score
    inter=trial[PAIR_KEYS+["true_label","group","family","dose_key","t_D","s_D"]].rename(
        columns={"dose_key":"dose","t_D":"d_teacher","s_D":"d_student"})
    oldcols=PAIR_KEYS+["true_label","group"]
    prepared=validate_inputs(old[oldcols].to_dict("records"),inter.to_dict("records"))
    independent,ind_sum=score(prepared)
    check=pd.DataFrame(independent).merge(subject[subject.dose_key.eq(.1)],
        on=["family","subject"],suffixes=("_ind","_new"),validate="one_to_one")
    parity=max(assert_close(check[c+"_ind"],check[c+"_new"],1e-10,c) for c in ("E_T","E_S","H"))
    checkholm=pd.DataFrame(ind_sum).merge(sm[(sm.dose.eq(.1))&(sm.metric.eq("H"))],
        on="family",suffixes=("_ind","_new"),validate="one_to_one")
    parity=max(parity,assert_close(checkholm.holm_p_ind,checkholm.holm_p_new,1e-12,"Holm p"))
    # Seal primary outputs before optional sensitivity analyses.
    primary_outputs={"primary_summary.csv":sm,"subject_effects.csv":subject,
        "layer_effects.csv":layer,"coverage.csv":cover,"interventions.csv":inter,
        "waveform_within_seed.csv":within,"waveform_across_seed.csv":waves,
        "waveform_summary.csv":wave_summary}
    for name,table in primary_outputs.items():write_csv(outdir,name,table)
    primary_audit={"status":"PASS","source_pairs_sha256":sha(pairs_path),"patch":PATCH_AUDIT,
        "clean_logit_max_abs_error":clean_error,"independent_score_max_abs_error":parity,
        "primary_layers_per_family":205,"subjects":9,"signflip_count":512,
        "zero_metadata":zero_audit,"waveform_across_seed":wave_summary.to_dict("records")}
    require_report_output(outdir/"primary_audit.json").write_text(
        json.dumps(primary_audit,ensure_ascii=False,indent=2),encoding="utf-8")
    print("Primary tables sealed",flush=True)
    # Run the same primary score with the student's main head.
    tm=trial.copy()
    for role in ("t","s"):
        for metric in METRICS:tm[f"{role}_{metric}"]=tm[f"{role}_{metric}_main"]
    main_layer=layer_effects(tm);main_subject=generic_subject(main_layer)
    main_sm=generic_summary(main_subject)
    # Model UID-level values are deduplicated across all nine pairs.
    mt=cfg.groupby(["subject","seed","model","uid","family","dose_key"],as_index=False).agg(
        L_A=("L_A","mean"),L_B=("L_B","mean"),D=("D","mean"),U=("U","mean"),
        true_label=("true_label_A","first"))
    mt["correct"]=[correctness[(int(r.subject),int(r.seed),r.model,str(r.uid))]==int(r.true_label) for r in mt.itertuples()]
    same,uid,same_sub,ul=same_waveform_and_layer_u(trial,mt,cfg,correctness)
    cm,cml,cms=make_clean_match(trial)
    _,_,risk_summary,common=risk_tables(dose_meta,riskdf,z)
    # A trial enters the restricted analysis only if all repeats and all six models pass.
    base=["subject","seed","uid","family","dose_key"]
    common_trial=common.groupby(base,as_index=False).common_pass.all()
    safe=trial.merge(common_trial,on=base,how="left",validate="many_to_one")
    if safe.common_pass.isna().any():die("Restricted coverage mismatch")
    safe_layer=layer_effects(safe[safe.common_pass])
    safe_sm=generic_summary(generic_subject(safe_layer)) if len(safe_layer) else pd.DataFrame()
    # Matched input-end predictions are a separate sensitivity analysis.
    mr=load_folds(folds,"matched_predictions_long.csv")
    matched=prepare_matched(mr,x,scales)
    mm=locate_meta(root,folds,"matched_dose_meta.csv")
    _,mrisk=verify_dose_metadata(matched,mm,matched=True)
    matched["family"]=matched.family.str.replace("_input_matched","",regex=False)
    mcfg=model_effects(x,matched)
    mz=pair_config_rows(old,mcfg)
    mtrial=aggregate_pair_configs(mz,expected_rows=17010)
    ml=layer_effects(mtrial);msub=generic_subject(ml);msm=generic_summary(msub)
    base_ba,ba=balanced_accuracy_tables(x,cfg)
    pairper,pairsm=pair_summaries(layer)
    strat=stratified_summaries(layer)
    tables={"primary_summary.csv":sm,"subject_effects.csv":subject,"layer_effects.csv":layer,
      "coverage.csv":cover,"clean_match_records.csv":cm,"clean_match_layers.csv":cml,
      "clean_match_subject.csv":cms,"same_wave_records.csv":same,"same_wave_uid.csv":uid,
      "same_wave_subject.csv":same_sub,"bidirectional_u_layers.csv":ul,
      "risk_summary.csv":risk_summary,"risk_common.csv":common,
      "risk_restricted_summary.csv":safe_sm,"matched_summary.csv":msm,"matched_subject.csv":msub,
      "matched_layers.csv":ml,"ba_clean.csv":base_ba,"ba_variants.csv":ba,
      "pair_subject.csv":pairper,"pair_summary.csv":pairsm,"stratified_summary.csv":strat,
      "leave_one_subject_out.csv":leave_one_subject_out(subject),"dose_comparison.csv":dose_comparisons(subject),
      "student_main_summary.csv":main_sm,"student_main_subject.csv":main_subject,
      "interventions.csv":inter}
    extra=supplementary_tables(trial,riskdf,ba)
    tables.update(extra)
    tables.update({"waveform_within_seed.csv":within,"waveform_across_seed.csv":waves,
        "waveform_summary.csv":wave_summary})
    for name,table in tables.items():
        if name not in primary_outputs:write_csv(outdir,name,table)
    audit={"status":"PASS","scope":"calibration-inner only","source_pairs_sha256":sha(pairs_path),
        "folds":len(folds),"model_uid_blocks":2268,"main_prediction_rows":len(raw),
        "matched_prediction_rows":len(mr),"pair_rows":len(old),"four_cell":old.group.value_counts().to_dict(),
        "clean_logit_max_abs_error":clean_error,"independent_score_max_abs_error":parity,
        "primary_layers_per_family":205,"subjects":9,"signflip_count":512,
        "same_wave_uid":int(same.uid.nunique()),"same_wave_uid_seed":116,
        "risk_matched_endpoints":len(mrisk),"zero_metadata":zero_audit,
        "waveform_across_seed":wave_summary.to_dict("records"),"patch":PATCH_AUDIT,"training_scale_floor_groups":int(
            ((scales.native_raw_sd.fillna(1)<.1)|(scales.fused_raw_sd.fillna(1)<.1)).sum())}
    require_report_output(outdir/"audit.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding="utf-8")
    report(outdir,sm,subject,risk_summary,audit,msm,cms,same_sub,ba)
    append_interpretation(outdir,sm,msm,cms,same_sub,ul,risk_summary,
        tables["leave_one_subject_out.csv"],extra["ba_summary.csv"])
    print(json.dumps(audit,ensure_ascii=False),flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--pairs",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--wait",action="store_true")
    ap.add_argument("--patch-manifest",type=Path)
    args=ap.parse_args()
    import time
    marker=args.root/"completion.json"
    if args.wait:
        while not marker.is_file():
            print("Waiting for sealed inference completion",flush=True)
            time.sleep(60)
    state=json.loads(marker.read_text())
    if state.get("status")!="PASS":die("Inference completion status is not PASS")
    configure_patch(args.root,args.patch_manifest)
    run(args.root,args.pairs,args.out)


if __name__=="__main__":main()
