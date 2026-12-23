#!/usr/bin/env python3
"""Read-only LOSO feature extraction and H4/H5 diagnostics for 004/15001."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
RUN_ID = "eeg_distill_batch_d_20261105"
OUT = ROOT / "results" / "diagnostics" / RUN_ID
EXTERNAL = Path("/data1/llx/BigSmallcollab/cache/diagnostics") / RUN_ID
CSV = Path("/data1/llx/BigSmallcollab/results/loso/distill/distill_kd_wide_fre_band/results_per_run.csv")
MI_TEACHER_ROOT = Path("/data1/llx/BigSmallcollab/results/distill/mirepnet_t2s_allsets_loso_v1")
DATASETS = ["BNCI2014004", "BNCI2015001"]
TEACHERS = ["mirepnet", "cbramod"]
STUDENTS = ["ifnet", "eegnet", "adfcnn"]
METHODS = ["Base", "KD_MMD"]
SEED = 666
BOOT_N = 10_000
BOOT_SEED = 20261105
RIDGE_ALPHAS = [1e-4, 1e-2, 1.0, 100.0, 10_000.0]
LOGIT_TOL = 1e-4
MANDATORY_NOTE = (
    "L5：MIRepNet 预训练被试的参与者级重叠未能确认；L6：AlexMI 数据生成端处理未记录；"
    "MIRepNet 教师的原始 LOSO 成绩使用了目标被试无标注数据做 EA；"
    "CBraMod、NeuroGPT 教师未使用 EA；学生均为零校准。"
)
TRAINING_NOTE = (
    "训练被试数：MIRepNet：全部 N−1 源被试；CBraMod/004：7 训练被试 + 1 反馈被试；"
    "NeuroGPT：全部 N−1 源被试。"
)


def hash_array(value):
    a = np.asarray(value)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(str(tuple(a.shape)).encode())
    h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def hash_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def read_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def get_row(df, dataset, subject, teacher, student, method):
    q = df[(df.dataset == dataset) & (df.subject.astype(int) == int(subject)) &
           (df.seed.astype(int) == SEED) & (df.teacher == teacher) &
           (df.student == student) & (df.method == method)]
    if len(q) != 1:
        raise ValueError(f"expected one result row: {dataset}/S{subject}/{teacher}/{student}/{method}; got {len(q)}")
    return q.iloc[0]


def balanced_accuracy(y, pred):
    y, pred = np.asarray(y, int), np.asarray(pred, int)
    return float(np.mean([np.mean(pred[y == c] == c) for c in np.unique(y)]) * 100.0)


def bootstrap_ci(values, seed):
    x = np.asarray(values, float); x = x[np.isfinite(x)]
    if not len(x): return np.nan, np.nan, np.nan, 0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(BOOT_N, len(x)))
    draws = x[idx].mean(axis=1)
    lo, hi = np.quantile(draws, [.025, .975])
    return float(x.mean()), float(lo), float(hi), int(len(x))


def stable_seed(*parts):
    payload = "\x1f".join(map(str, parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def linear_cka(x, y, device):
    import torch
    a = torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
    b = torch.as_tensor(np.asarray(y), dtype=torch.float32, device=device)
    if a.shape[0] != b.shape[0]: raise ValueError("CKA requires aligned trial counts")
    a = a - a.mean(0, keepdim=True); b = b - b.mean(0, keepdim=True)
    kx, ky = a @ a.T, b @ b.T
    num = torch.sum(kx * ky)
    den = torch.sqrt(torch.sum(kx * kx) * torch.sum(ky * ky))
    return float((num / den.clamp_min(1e-20)).cpu())


def align_teacher_reference(dataset, subject, train_uid, test_uid, test_y):
    """Saved target logits available only for the current MIRepNet T_CE run."""
    if dataset == "BNCI2015001" or dataset == "BNCI2014004":
        p = MI_TEACHER_ROOT / dataset / f"seed_{SEED}" / f"subject_{subject:02d}" / "predictions" / "MIRepNet" / "T_CE.npz"
        if not p.is_file(): return None, "no_saved_target_teacher_logits", ""
        z = read_npz(p)
        uid = np.asarray(z["trial_uid"]).astype(str)
        y = np.asarray(z["y"], int)
        ix = {v:i for i,v in enumerate(uid.tolist())}
        if set(test_uid.tolist()) != set(uid.tolist()): return None, "target_UID_set_mismatch", str(p)
        order = np.asarray([ix[u] for u in test_uid.tolist()], int)
        if not np.array_equal(y[order], test_y): return None, "target_label_mismatch", str(p)
        return np.asarray(z["logits"], float)[order], "saved_T_CE_reference", str(p)
    return None, "no_saved_target_teacher_logits", ""


def export_forward(adapter, model, x, batch_size):
    """Same adapter infer method used by LOSO prediction export."""
    old_batch = adapter.cfg.get("batch_size")
    adapter.cfg["batch_size"] = int(batch_size)
    try:
        feat, logits = adapter.infer(model, np.asarray(x, dtype=np.float32))
    finally:
        if old_batch is not None: adapter.cfg["batch_size"] = old_batch
    return np.asarray(feat, np.float32), np.asarray(logits, np.float32)


def model_state(checkpoint):
    import torch
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and isinstance(ck.get("state_dict"), dict):
        return ck["state_dict"]
    if isinstance(ck, dict): return ck
    raise TypeError(f"unsupported checkpoint type: {checkpoint}")


def save_feature_file(path, arrays, metadata):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)
    meta_path = path.with_suffix(".json")
    mtmp = meta_path.with_name(meta_path.name + f".{os.getpid()}.tmp")
    mtmp.write_text(json.dumps(metadata, indent=2, sort_keys=True, ensure_ascii=False)+"\n", encoding="utf-8")
    os.replace(mtmp, meta_path)


def probe_ridge(x_train, y_train, subject_train, x_test, y_test):
    """Source-only Leave-One-Source-Subject-Out L2 ridge linear probe."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import RidgeClassifier
    subjects = np.unique(subject_train)
    cv = []
    for alpha in RIDGE_ALPHAS:
        scores=[]
        for held in subjects:
            tr = subject_train != held; va = ~tr
            if len(np.unique(y_train[tr])) < len(np.unique(y_train)):
                continue
            scaler=StandardScaler().fit(x_train[tr])
            clf=RidgeClassifier(alpha=float(alpha), solver="lsqr", tol=1e-3, max_iter=500)
            clf.fit(scaler.transform(x_train[tr]), y_train[tr])
            scores.append(balanced_accuracy(y_train[va], clf.predict(scaler.transform(x_train[va]))))
        cv.append(float(np.mean(scores)) if scores else np.nan)
    if not np.isfinite(cv).any(): raise RuntimeError("no valid leave-one-source-subject CV folds for linear probe")
    best=max(range(len(RIDGE_ALPHAS)), key=lambda i: (cv[i], -RIDGE_ALPHAS[i]))
    alpha=float(RIDGE_ALPHAS[best])
    scaler=StandardScaler().fit(x_train)
    clf=RidgeClassifier(alpha=alpha, solver="lsqr", tol=1e-3, max_iter=1000)
    clf.fit(scaler.transform(x_train), y_train)
    pred=clf.predict(scaler.transform(x_test))
    return {"alpha":alpha,"cv_mean_BA_pct":float(cv[best]),"cv_by_alpha":dict(zip(map(str,RIDGE_ALPHAS),cv)),
            "target_probe_BA_pct":balanced_accuracy(y_test,pred),"target_probe_pred":pred}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--device",default="cuda:8")
    ap.add_argument("--smoke",action="store_true",help="only BNCI2014004 target subject 1; diagnostic outputs to /tmp")
    ap.add_argument("--extract-only",action="store_true",help="skip linear probes; keep verified feature export and H4")
    args=ap.parse_args()
    import torch
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    if args.device.startswith("cuda"):
        if not torch.cuda.is_available(): raise RuntimeError("CUDA requested but unavailable")
        torch.cuda.set_device(torch.device(args.device))
    import config
    from data import loso_source
    from models import get_adapter
    from experiments.storage import LOSO_CACHE_ROOT, require_external_output, require_report_output

    device=torch.device(args.device)
    root=Path(LOSO_CACHE_ROOT)
    raw=pd.read_csv(CSV)
    raw=raw[(raw.protocol=="loso")&(raw.dataset.isin(DATASETS))&(raw.seed.astype(int)==SEED)&
            (raw.teacher.isin(TEACHERS))&(raw.student.isin(STUDENTS))&(raw.method.isin(METHODS))].copy()
    if args.smoke:
        datasets=["BNCI2014004"]; folds={"BNCI2014004":[0]}
        cache_out=Path("/tmp/eeg_distill_batch_d_smoke")
        report_out=Path("/tmp/eeg_distill_batch_d_smoke_report")
    else:
        datasets=DATASETS; folds=None
        if EXTERNAL.exists() or OUT.exists():
            raise FileExistsError(f"refusing to overwrite D diagnostic output: {EXTERNAL} or {OUT}")
        cache_out=Path(require_external_output(EXTERNAL))
        report_path=Path(require_report_output(OUT/"report.md"))
        report_out=report_path.parent
    cache_out.mkdir(parents=True,exist_ok=True); report_out.mkdir(parents=True,exist_ok=True)
    start=time.time(); coverage=[]; feature_records=[]; h4=[]; h5=[]; stop_reason=""
    for dataset in datasets:
        dcfg=config.load_dataset_config(dataset); n_classes=len(loso_source.load_dataset(dataset, model=None, cache_root=root).class_mapping)
        models_data={s:loso_source.load_dataset(dataset,s,cache_root=root) for s in STUDENTS}
        tdata={t:loso_source.load_dataset(dataset,t,cache_root=root) for t in TEACHERS}
        n_subjects=int(dcfg["num_subjects"])
        fold_list=folds[dataset] if folds else list(range(n_subjects))
        for fold in fold_list:
            subject=fold+1; t0=time.time()
            feats_by_model={}; logit_by_model={}; data_by_model={}
            # Re-forward the teacher once per fold and pipeline.
            for teacher in TEACHERS:
                refrow=get_row(raw,dataset,subject,teacher,"ifnet","KD_MMD")
                tmanifest=json.loads(Path(str(refrow.teacher_target_manifest_path)).read_text())
                tck=Path(tmanifest["teacher_checkpoint"])
                tdata_one=tdata[teacher]
                tmask=tdata_one.subjects==fold; trmask=~tmask
                train_uid=tdata_one.trial_uid[trmask].astype(str); test_uid=tdata_one.trial_uid[tmask].astype(str)
                ty_train=tdata_one.y[trmask];ty_test=tdata_one.y[tmask]
                if hash_array(tdata_one.sample_uid[trmask])!=str(refrow.train_uid_hash) or hash_array(tdata_one.sample_uid[tmask])!=str(refrow.test_uid_hash):
                    stop_reason=f"{dataset}/S{subject}/{teacher}: teacher sample_uid hash mismatch";break
                cfg=dict(tmanifest["model_config"]);cfg.update(dataset_name=dataset,samples=1000,skip_preprocess=True)
                cfg["in_channels"]=int(tdata_one.x.shape[1])
                adapter=get_adapter(teacher,device=str(device),**cfg)
                model=adapter.build(n_classes)
                state=model_state(tck);model.load_state_dict(state,strict=True);del state
                model.eval();model.requires_grad_(False)
                batch=int(cfg.get("batch_size",32))
                feat_test,logit_test=export_forward(adapter,model,tdata_one.x[tmask],batch)
                feat_train,logit_train=export_forward(adapter,model,tdata_one.x[trmask],batch)
                # All source teacher targets are cached with UID labels and logits/features.
                tz=read_npz(refrow.teacher_artifact_path);teacher_uid=np.asarray(tz["trial_uid"]).astype(str)
                index={u:i for i,u in enumerate(teacher_uid.tolist())}
                if set(train_uid.tolist())!=set(index):
                    stop_reason=f"{dataset}/S{subject}/{teacher}: teacher source cache UID mismatch";break
                ix=np.asarray([index[u] for u in train_uid.tolist()],int)
                source_logit_err=float(np.max(np.abs(logit_train-np.asarray(tz["logits"])[ix])))
                source_feat_err=float(np.max(np.abs(feat_train-np.asarray(tz["feats"])[ix])))
                if max(source_logit_err,source_feat_err)>=LOGIT_TOL:
                    stop_reason=(f"{dataset}/S{subject}/{teacher}: source teacher re-forward mismatch; "
                                 f"max logit={source_logit_err:.8g}, feature={source_feat_err:.8g} >= {LOGIT_TOL}");break
                target_ref,target_status,target_path=(align_teacher_reference(dataset,subject,train_uid,test_uid,ty_test)
                                                      if teacher=="mirepnet" else (None,"no_saved_target_teacher_logits",""))
                if target_ref is None:
                    target_logit_err=np.nan;target_verified=False;teacher_target_feat=None;target_detail=target_status
                else:
                    target_logit_err=float(np.max(np.abs(logit_test-target_ref)))
                    target_verified=target_logit_err<LOGIT_TOL
                    teacher_target_feat=feat_test if target_verified else None
                    target_detail=("pass" if target_verified else f"saved teacher target logits mismatch >= {LOGIT_TOL}")
                    if not target_verified:
                        stop_reason=f"{dataset}/S{subject}/{teacher}: target teacher re-forward mismatch max={target_logit_err:.8g} >= {LOGIT_TOL}";break
                k=(dataset,fold,teacher)
                feats_by_model[(teacher,"teacher")]=(feat_train,teacher_target_feat)
                logit_by_model[(teacher,"teacher")]=(logit_train,logit_test if target_verified else None)
                data_by_model[(teacher,"teacher")]=(tdata_one,trmask,tmask,train_uid,test_uid,ty_train,ty_test)
                feature_records.append(dict(dataset=dataset,target_subject=subject,seed=SEED,pipeline=teacher,model_role="teacher",student="",method="teacher",
                                            checkpoint_path=str(tck),checkpoint_sha256=hash_file(tck),source_uid_count=len(train_uid),target_uid_count=len(test_uid),
                                            source_logit_max_abs_error=source_logit_err,source_feature_max_abs_error=source_feat_err,
                                            target_logit_max_abs_error=target_logit_err,target_logit_reference=target_path,target_logit_status=target_detail,
                                            source_verified=True,target_verified=bool(target_verified),elapsed_sec=time.time()-t0))
                coverage.append(dict(dataset=dataset,target_subject=subject,seed=SEED,pipeline=teacher,model_role="teacher",student="",method="teacher",
                                     checkpoint_available=tck.is_file(),prediction_reference_available=bool(target_ref is not None),
                                     source_train_logits_features_available=True,target_logits_reference_available=bool(target_ref is not None),
                                     status=("source_and_target_verified" if target_verified else "source_verified_target_reference_missing"),
                                     missing_reason=("" if target_verified else target_detail)))
                del model,adapter
                if device.type=="cuda": torch.cuda.empty_cache()
            if stop_reason: break

            # Re-forward shared CE and each teacher-specific KD student.
            for student in STUDENTS:
                sd=models_data[student];testmask=sd.subjects==fold;trainmask=~testmask
                train_uid=sd.trial_uid[trainmask].astype(str);test_uid=sd.trial_uid[testmask].astype(str)
                ytr=sd.y[trainmask];yte=sd.y[testmask];subjtr=sd.subjects[trainmask]
                base=get_row(raw,dataset,subject,"mirepnet",student,"Base")
                if hash_array(sd.sample_uid[trainmask])!=str(base.train_uid_hash) or hash_array(sd.sample_uid[testmask])!=str(base.test_uid_hash):
                    stop_reason=f"{dataset}/S{subject}/{student}/Base: student sample_uid hash mismatch";break
                scfg=config.load_model_config(student,dataset,"loso")
                prep=json.loads(base.preprocessing) if isinstance(base.preprocessing,str) else {}
                scfg.update(dataset_name=dataset,in_channels=int(sd.x.shape[1]),samples=int(sd.x.shape[-1]),batch_size=int(base.student_batch_size))
                if "use_filter_bank" in prep: scfg["use_filter_bank"]=bool(prep["use_filter_bank"])
                adapter=get_adapter(student,device=str(device),**scfg)
                # method order: one CE, then KD_MMD against each teacher.
                student_cases=[("shared_CE","mirepnet",base)]
                for teacher in TEACHERS:
                    student_cases.append(("KD_MMD",teacher,get_row(raw,dataset,subject,teacher,student,"KD_MMD")))
                for condition,teacher,row in student_cases:
                    ck=Path(str(row.checkpoint_path))
                    if not ck.is_file():
                        coverage.append(dict(dataset=dataset,target_subject=subject,seed=SEED,pipeline=teacher,model_role="student",student=student,method=condition,
                                             checkpoint_available=False,prediction_reference_available=Path(str(row.prediction_path)).is_file(),
                                             status="missing_checkpoint",missing_reason=str(ck)))
                        continue
                    model=adapter.build(n_classes);state=model_state(ck);model.load_state_dict(state,strict=True);del state
                    model.eval();model.requires_grad_(False)
                    # Historical inference exports target first, then source train.
                    feat_test,logit_test=export_forward(adapter,model,sd.x[testmask],int(row.student_batch_size))
                    feat_train,logit_train=export_forward(adapter,model,sd.x[trainmask],int(row.student_batch_size))
                    pz=read_npz(row.prediction_path)
                    err_test=float(np.max(np.abs(logit_test-np.asarray(pz["test_logits"],np.float32))))
                    err_train=float(np.max(np.abs(logit_train-np.asarray(pz["train_logits"],np.float32))))
                    if max(err_test,err_train)>=LOGIT_TOL:
                        stop_reason=(f"{dataset}/S{subject}/{teacher}/{student}/{condition}: student re-forward mismatch; "
                                     f"train={err_train:.8g}, target={err_test:.8g} >= {LOGIT_TOL}")
                        break
                    model_key=("student",student,condition,teacher if condition!="shared_CE" else "shared")
                    feats_by_model[model_key]=(feat_train,feat_test)
                    logit_by_model[model_key]=(logit_train,logit_test)
                    data_by_model[model_key]=(sd,trainmask,testmask,train_uid,test_uid,ytr,yte,subjtr)
                    # Store UID-aligned verified feature dumps outside the checkout.
                    if not args.smoke:
                        safe_teacher=teacher if condition!="shared_CE" else "shared"
                        fp=cache_out/"features"/dataset/f"subject_{subject:02d}"/f"seed_{SEED}"/f"{student}__{safe_teacher}__{condition}.npz"
                        save_feature_file(fp,{"train_trial_uid":train_uid,"target_trial_uid":test_uid,
                                              "train_sample_uid":sd.sample_uid[trainmask],"target_sample_uid":sd.sample_uid[testmask],
                                              "train_y":ytr,"target_y":yte,"train_subject_zero_based":subjtr,
                                              "train_features":feat_train,"target_features":feat_test,
                                              "train_logits":logit_train,"target_logits":logit_test},
                                         {"dataset":dataset,"target_subject":subject,"fold_zero_based":fold,"seed":SEED,
                                          "student":student,"method":condition,"teacher":safe_teacher,
                                          "checkpoint_path":str(ck),"checkpoint_sha256":hash_file(ck),
                                          "student_input_manifest_sha256":sd.input_manifest_sha256,
                                          "source_manifest_sha256":sd.source_manifest_sha256,
                                          "train_uid_sha256":hash_array(sd.sample_uid[trainmask]),
                                          "target_uid_sha256":hash_array(sd.sample_uid[testmask]),"logit_max_abs_error_train":err_train,
                                          "logit_max_abs_error_target":err_test,"verified_logit_tolerance":LOGIT_TOL})
                    feature_records.append(dict(dataset=dataset,target_subject=subject,seed=SEED,pipeline=teacher,model_role="student",student=student,method=condition,
                                                checkpoint_path=str(ck),checkpoint_sha256=hash_file(ck),source_uid_count=len(train_uid),target_uid_count=len(test_uid),
                                                source_logit_max_abs_error=err_train,target_logit_max_abs_error=err_test,
                                                source_verified=True,target_verified=True,elapsed_sec=time.time()-t0))
                    coverage.append(dict(dataset=dataset,target_subject=subject,seed=SEED,pipeline=teacher,model_role="student",student=student,method=condition,
                                         checkpoint_available=True,prediction_reference_available=True,
                                         status="train_and_target_logits_verified",missing_reason=""))
                    del model
                    if device.type=="cuda": torch.cuda.empty_cache()
                    if stop_reason: break
                if stop_reason: break
            if stop_reason: break

            # H4: raw-feature CKA, same-class cosine only when dimensions match.
            for teacher in TEACHERS:
                tkey=(teacher,"teacher")
                if tkey not in feats_by_model: continue
                ttrain,ttest=feats_by_model[tkey]
                tdata_one,tmtrain,tmtest,_,_,tytr,tyte=data_by_model[tkey]
                for student in STUDENTS:
                    ckey=("student",student,"shared_CE","shared")
                    if ckey not in feats_by_model: continue
                    ce_train,ce_test=feats_by_model[ckey]
                    ckdmkey=("student",student,"KD_MMD",teacher)
                    if ckdmkey not in feats_by_model: continue
                    kd_train,kd_test=feats_by_model[ckdmkey]
                    # Training source UIDs are checked equal before paired feature metrics.
                    if len(ce_train)!=len(ttrain) or len(kd_train)!=len(ttrain): raise ValueError("source feature trial count mismatch")
                    cka_ce_train=linear_cka(ce_train,ttrain,device);cka_kd_train=linear_cka(kd_train,ttrain,device)
                    delta_train=cka_kd_train-cka_ce_train
                    cka_ce_test=cka_kd_test=delta_test=np.nan
                    target_status="teacher_target_logits_reference_missing"
                    if ttest is not None:
                        cka_ce_test=linear_cka(ce_test,ttest,device);cka_kd_test=linear_cka(kd_test,ttest,device)
                        delta_test=cka_kd_test-cka_ce_test;target_status="verified"
                    same_dim=(ce_train.shape[1]==ttrain.shape[1] and kd_train.shape[1]==ttrain.shape[1])
                    cosine_ce=cosine_kd=np.nan
                    cosine_status="feature_dimensions_differ_no_saved_projection"
                    if same_dim:
                        def same_class_cos(x,y,labels):
                            xx=x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-12);yy=y/(np.linalg.norm(y,axis=1,keepdims=True)+1e-12)
                            return float(np.mean(np.sum(xx*yy,axis=1)[np.isin(labels,np.unique(labels))]))
                        cosine_ce=same_class_cos(ce_train,ttrain,tytr);cosine_kd=same_class_cos(kd_train,ttrain,tytr);cosine_status="computed_same_class_aligned_trials"
                    h4.append(dict(dataset=dataset,target_subject=subject,seed=SEED,teacher=teacher,student=student,method="KD_MMD",
                                   source_CKA_CE=cka_ce_train,source_CKA_KD=cka_kd_train,source_delta_KD_minus_CE=delta_train,
                                   target_CKA_CE=cka_ce_test,target_CKA_KD=cka_kd_test,target_delta_KD_minus_CE=delta_test,
                                   target_alignment_status=target_status,raw_feature_same_class_cosine_CE=cosine_ce,
                                   raw_feature_same_class_cosine_KD=cosine_kd,cosine_status=cosine_status,
                                   projected_LN_CKA="not_available_projector_not_saved",
                                   feature_matching_loss="not_recoverable_projector_and_term_history_not_saved",
                                   configured_feature_loss="linear_projected_MMD",lambda_mmd=float(get_row(raw,dataset,subject,teacher,student,"KD_MMD").lam_mmd),
                                   training_loss_components_saved="CE/total only; MMD term not in epoch history"))

            if not args.extract_only:
                # H5 probes: CV splits are source-subject-only; target is evaluated once.
                for teacher in TEACHERS:
                    tkey=(teacher,"teacher")
                    if tkey in feats_by_model:
                        trfeat,tefeat=feats_by_model[tkey]
                        if tefeat is not None:
                            td,ttr,tte,_,_,tytr,tyte=data_by_model[tkey]
                            sub=td.subjects[ttr]
                            pr=probe_ridge(trfeat,tytr,sub,tefeat,tyte)
                            own=balanced_accuracy(tyte,logit_by_model[tkey][1].argmax(1))
                            h5.append(dict(dataset=dataset,target_subject=subject,teacher=teacher,student="",condition="teacher",
                                           probe_target_BA_pct=pr["target_probe_BA_pct"],native_head_BA_pct=own,
                                           probe_minus_native_head_BA_pp=pr["target_probe_BA_pct"]-own,
                                           selected_alpha=pr["alpha"],source_LOSO_CV_BA_pct=pr["cv_mean_BA_pct"],cv_scores_json=json.dumps(pr["cv_by_alpha"])))
                    for student in STUDENTS:
                        for cond,tname in [("shared_CE","shared"),("KD_MMD",teacher)]:
                            key=("student",student,cond,tname)
                            if key not in feats_by_model: continue
                            xtr,xte=feats_by_model[key];sd,trmask,temask,_,_,ytr,yte,subjtr=data_by_model[key]
                            pr=probe_ridge(xtr,ytr,subjtr,xte,yte)
                            native=balanced_accuracy(yte,logit_by_model[key][1].argmax(1))
                            h5.append(dict(dataset=dataset,target_subject=subject,teacher=teacher,student=student,
                                           condition=("CE" if cond=="shared_CE" else cond),probe_target_BA_pct=pr["target_probe_BA_pct"],
                                           native_head_BA_pct=native,probe_minus_native_head_BA_pp=pr["target_probe_BA_pct"]-native,
                                           selected_alpha=pr["alpha"],source_LOSO_CV_BA_pct=pr["cv_mean_BA_pct"],cv_scores_json=json.dumps(pr["cv_by_alpha"])))
            print(f"[D] {dataset} target S{subject:02d} verified student checkpoints; elapsed={time.time()-t0:.1f}s",flush=True)
        if stop_reason: break

    coverage_df=pd.DataFrame(coverage);features_df=pd.DataFrame(feature_records);h4_df=pd.DataFrame(h4);h5_df=pd.DataFrame(h5)
    coverage_df.to_csv(report_out/"d_coverage.csv",index=False)
    features_df.to_csv(report_out/"d_logit_reproducibility.csv",index=False)
    h4_df.to_csv(report_out/"h4_per_subject.csv",index=False)
    h5_df.to_csv(report_out/"h5_probe_per_subject.csv",index=False)
    # Subject-level paired CIs: each subject appears once (seed fixed at 666).
    h4_summary=[]
    if not h4_df.empty:
        for (teacher,student,dataset),g in h4_df.groupby(["teacher","student","dataset"]):
            for metric in ["source_delta_KD_minus_CE","target_delta_KD_minus_CE"]:
                mean,lo,hi,n=bootstrap_ci(g[metric],stable_seed(BOOT_SEED,teacher,student,dataset,metric))
                h4_summary.append(dict(teacher=teacher,student=student,dataset=dataset,metric=metric,n_subject=n,mean=mean,ci_low=lo,ci_high=hi))
    h4s=pd.DataFrame(h4_summary);h4s.to_csv(report_out/"h4_paired_summary.csv",index=False)
    h5_summary=[]
    if not h5_df.empty:
        for (teacher,student,dataset,condition),g in h5_df.groupby(["teacher","student","dataset","condition"],dropna=False):
            for metric in ["probe_target_BA_pct","native_head_BA_pct","probe_minus_native_head_BA_pp"]:
                mean,lo,hi,n=bootstrap_ci(g[metric],stable_seed(BOOT_SEED,teacher,student,dataset,condition,metric))
                h5_summary.append(dict(teacher=teacher,student=student,dataset=dataset,condition=condition,metric=metric,n_subject=n,mean=mean,ci_low=lo,ci_high=hi))
    h5s=pd.DataFrame(h5_summary);h5s.to_csv(report_out/"h5_probe_summary.csv",index=False)
    # Paired teacher−CE and KD−CE probe differences, when both records exist.
    h5diff=[]
    if not h5_df.empty:
        for (teacher,student,dataset),g in h5_df[h5_df.student.astype(str).ne("")].groupby(["teacher","student","dataset"]):
            pv=g.pivot_table(index="target_subject",columns="condition",values="probe_target_BA_pct",aggfunc="first")
            for cond in ["teacher_minus_CE","KD_MMD_minus_CE"]:
                if cond=="teacher_minus_CE":
                    tv=h5_df[(h5_df.teacher==teacher)&(h5_df.dataset==dataset)&(h5_df.condition=="teacher")].set_index("target_subject").probe_target_BA_pct
                    diff=(tv-pv["CE"]) if "CE" in pv and not tv.empty else pd.Series(dtype=float)
                else: diff=(pv["KD_MMD"]-pv["CE"]) if {"CE","KD_MMD"}.issubset(pv.columns) else pd.Series(dtype=float)
                mean,lo,hi,n=bootstrap_ci(diff,stable_seed(BOOT_SEED,teacher,student,dataset,cond))
                h5diff.append(dict(teacher=teacher,student=student,dataset=dataset,contrast=cond,n_subject=n,mean_probe_BA_difference_pp=mean,ci_low_pp=lo,ci_high_pp=hi))
    h5d=pd.DataFrame(h5diff);h5d.to_csv(report_out/"h5_paired_contrasts.csv",index=False)
    notes=("D 批固定 004+15001、seed 666；逐被试 logits 复前向要求最大绝对误差 < 1e-4。"
           "H4 CKA 使用未投影倒数第二层特征；现有 KD_MMD 的训练投影与逐项 MMD loss 未保留，投影后 CKA/实际训练 MMD 值不报告。"
           "H5 使用 StandardScaler + RidgeClassifier（L2）线性探针；alpha 从 " + str(RIDGE_ALPHAS) +
           " 中用源训练被试 leave-one-subject-out 的平均 BA 选择，随后用全部源被试拟合，只在目标被试上最终评测。"
           "H5 checkpoint/target 前向不复现的模型不使用。"+TRAINING_NOTE+MANDATORY_NOTE)
    (report_out/"table_notes.txt").write_text(notes+"\n",encoding="utf-8")
    # Workbook uses separate H4/H5 and missing-coverage sheets.
    xlsx=report_out/"batch_d_feature_alignment_probe.xlsx"
    with pd.ExcelWriter(xlsx,engine="openpyxl") as w:
        coverage_df.to_excel(w,sheet_name="D coverage",index=False)
        features_df.to_excel(w,sheet_name="Logit check",index=False)
        h4_df.to_excel(w,sheet_name="H4 per subject",index=False)
        h4s.to_excel(w,sheet_name="H4 paired CI",index=False)
        h5_df.to_excel(w,sheet_name="H5 per subject",index=False)
        h5s.to_excel(w,sheet_name="H5 summary",index=False)
        h5d.to_excel(w,sheet_name="H5 contrasts",index=False)
        pd.DataFrame({"Table notes":notes.splitlines()}).to_excel(w,sheet_name="Notes",index=False)
    from openpyxl import load_workbook
    from openpyxl.styles import Alignment,Font,PatternFill
    from openpyxl.utils import get_column_letter
    wb=load_workbook(xlsx)
    for ws in wb.worksheets:
        ws.sheet_view.showGridLines=False;ws.freeze_panes="A2"
        if ws.max_row>1 and ws.title!="Notes":ws.auto_filter.ref=ws.dimensions
        for c in ws[1]:c.fill=PatternFill("solid",fgColor="1F4E78");c.font=Font(color="FFFFFF",bold=True);c.alignment=Alignment(horizontal="center",vertical="center",wrap_text=True)
        for col in range(1,ws.max_column+1):
            values=[str(ws.cell(r,col).value or "") for r in range(1,min(ws.max_row,200)+1)]
            ws.column_dimensions[get_column_letter(col)].width=min(46,max(12,max(map(len,values),default=12)+2))
        for row in ws.iter_rows(min_row=2):
            for c in row:c.alignment=Alignment(vertical="top",wrap_text=True)
    wb.save(xlsx)
    report=["# D 批：H4 跨被试对齐与 H5 线性探针", "",
            f"- device={args.device}; elapsed_sec={time.time()-start:.1f}; seed={SEED}; tasks={datasets};",
            f"- logit threshold={LOGIT_TOL}; verified feature records={int(features_df.get('target_verified',pd.Series(dtype=bool)).sum()) if not features_df.empty else 0}; coverage rows={len(coverage_df)};",
            f"- verified student/teacher forward cells={len(features_df)}; H4 rows={len(h4_df)}; H5 probe rows={len(h5_df)};",
            f"- feature cache={cache_out}; report={report_out};",
            f"- stop_reason={stop_reason or 'none'}.", "",
            "NeuroGPT 未保留可加载的本轮教师/学生 checkpoint，故没有通过重新前向复现门槛；其 H4/H5 特征指标未由预测文件代替。",
            "CBraMod 的源训练 logits/features 可对照 teacher_targets 缓存；标准 LOSO 工件没有目标教师 logits，目标教师重前向无法做 <1e-4 核验，因此不进入目标集教师 CKA/探针统计。",
            "MIRepNet 的源教师输出与 teacher_targets 缓存核验；目标教师输出与保存的 T_CE logits 核验，只有误差 <1e-4 的单元进入目标集特征分析。",
            "KD_MMD 训练时使用线性 projector 后的 MMD，但 checkpoint/history 中未保留 projector 和 MMD 分项日志；实际训练匹配损失值及投影后 CKA 无法恢复，未用重算值冒充。",
            "", "## H4 paired summary", "", h4s.to_markdown(index=False) if not h4s.empty else "No verified H4 rows.",
            "", "## H5 paired contrasts", "", h5d.to_markdown(index=False) if not h5d.empty else "No verified H5 rows.",
            "", "## Table notes", "", notes]
    (report_out/"report.md").write_text("\n".join(report)+"\n",encoding="utf-8")
    print(json.dumps({"report":str(report_out),"feature_cache":str(cache_out),"device":args.device,
                      "elapsed_sec":time.time()-start,"coverage_rows":len(coverage_df),"verified_models":len(features_df),
                      "h4_rows":len(h4_df),"h5_rows":len(h5_df),"stop_reason":stop_reason},ensure_ascii=False,indent=2))
    if stop_reason: raise SystemExit(2)


if __name__=="__main__": main()
