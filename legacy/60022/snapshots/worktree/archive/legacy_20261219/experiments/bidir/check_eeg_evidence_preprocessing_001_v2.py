"""Input-only sensitivity audit of five paired physical operators."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS",
          "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[k]="1"
import csv,hashlib,json,shutil
from pathlib import Path
import numpy as np
import torch
from experiments.bidir import ce_rng_replay as replay
from experiments.bidir import wcc_final_preprocessing as prep
from experiments.bidir import eeg_controlled_interventions_001 as ops
from experiments.bidir import fixed_fewshot as fixed
from experiments.bidir.mirepnet_preprocessing import prepare_teacher
from experiments.distill.run_fewshot_structure_kd import _fit_ea,_apply_ea
from data.preproc import bandpass
from experiments.storage import REPORTS_ROOT,require_external_output,require_report_output
BASE=Path("/data1/llx/BigSmallcollab/results/bidir")
INDEX=BASE/"mi_disagreement_eeg_001_3seed_v1"/"stable"
PREV=BASE/"mi_discriminative_complementarity_001_3seed_v1"
ROOT=require_external_output(BASE/"mi_evidence_design_001_v1"/"preprocessing")
OUT=require_report_output(REPORTS_ROOT/"mi_evidence_design_001_v1"/"preprocessing"/"report.md").parent
SOURCE=Path("/data1/llx/BNCI2014001/wide_fre_band/X.npy")
MODELS=("cbramod","mirepnet","neurogpt","ifnet","eegnet","adfcnn")
OPERATORS=("F","P","T","W","S")
def check(v,msg):
    if not v: raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""):h.update(b)
    return h.hexdigest()
def arrsha(a):
    a=np.ascontiguousarray(a);h=hashlib.sha256()
    h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()
def uidsha(uid):return hashlib.sha256(uid.encode()).hexdigest()
def write_csv(p,rows):
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def read(p):return json.loads(p.read_text())
def main():
    ROOT.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    ia=read(INDEX/"direct_index_audit.json")
    check(ia["status"]=="PASS" and ia["no_outer_test"] and
          sha(INDEX/"calibration_whitelist.csv")==ia["whitelist_sha256"],"Whitelist audit")
    with (INDEX/"calibration_whitelist.csv").open(newline="") as f:
        index={r["uid"]:r for r in csv.DictReader(f)}
    train={};all_val=set()
    for sub in range(1,10):
        p=PREV/"features"/"BNCI2014001"/f"s{sub}_seed666"
        with np.load(p/"cbramod.npz",allow_pickle=False) as z:
            train[sub]=z["train_uids"].astype(str).tolist()
            val666=z["val_uids"].astype(str).tolist()
        check(len(train[sub])==len(set(train[sub]))==29 and all(u in index for u in train[sub]),"Training UID set")
        all_val.update(val666)
        for seed in (667,668):
            q=PREV/"features"/"BNCI2014001"/f"s{sub}_seed{seed}"/"cbramod.npz"
            with np.load(q,allow_pickle=False) as z:
                all_val.update(z["val_uids"].astype(str).tolist())
    selected=[]
    for sub in range(1,10):
        eligible=sorted((r for r in index.values() if int(r["subject"])==sub and
                         r["uid"] in train[sub] and r["uid"] not in all_val),key=lambda r:r["uid"])
        check(len(eligible)>=3,"Insufficient pure training UIDs")
        selected.extend(eligible[:3])
    check(len(selected)==27 and len({r["uid"] for r in selected})==27,"Trial selection")
    for r in selected:
        u=r["uid"];sub=int(r["subject"])
        check(u in train[sub] and u not in all_val,"Selected UID not pure training")
    xmap=np.load(SOURCE,mmap_mode="r",allow_pickle=False)
    check(xmap.shape[1:]==(22,1001) and xmap.dtype==np.float64,"Source shape")
    def raw(u):
        a=np.array(xmap[int(index[u]["array_row"])],copy=True)
        check(arrsha(a)==index[u]["waveform_sha256"],"Waveform hash")
        return a[:,:1000]
    adapters={m:replay.adapter(m,"BNCI2014001",22,torch.device("cpu")) for m in MODELS}
    cb=adapters["cbramod"];mi=adapters["mirepnet"]
    check(not cb._as_bool(cb.cfg.get("apply_EA",False)),"Unexpected CB EA")
    check((float(cb.cfg["l_freq"]),float(cb.cfg["h_freq"]),float(cb.cfg["notch_freq"]),
           int(cb.cfg["target_fs"]))==(.3,75.,60.,200),"CB configuration")
    def transform(m,x,ea):
        x=np.asarray(x)
        if m=="cbramod":
            x=cb._resample_to_target(x.astype(np.float32),200)
            x=prep.retained_filtfilt(prep.retained_filtfilt(x,"bandpass"),"notch").astype(np.float32)
            x=cb._normalize(x)
            return (x/float(cb.cfg["scale"])).astype(np.float32).reshape(len(x),22,4,200)
        if m=="mirepnet":
            x=bandpass(x.astype(np.float64),250,8,30).astype(np.float32)
            x=_apply_ea(x,ea)
            return mi._pad(x,mi._template,mi._src_channels["BNCI2014001"]).astype(np.float32)
        return adapters[m].preprocess(x).numpy()
    records=[];fit_hashes={}
    # First run operator-dose preflight on one whitelisted training trial.
    check(1 in {int(r["subject"]) for r in selected},"Missing preflight trial")
    pre=next(r for r in selected if int(r["subject"])==1)
    px=np.array(xmap[int(pre["array_row"]),:,:1000],copy=True)
    check(arrsha(np.array(xmap[int(pre["array_row"]),:,:1001],copy=True))==pre["waveform_sha256"],"Preflight source hash")
    for op in OPERATORS:
        pa,pb,pi=ops.make_pair(px,op,pre["uid"],0,.1)
        check(np.isfinite(pa).all() and np.isfinite(pb).all() and
              abs(pi["ratio_a"]-pi["r"])<1e-8 and abs(pi["ratio_b"]-pi["r"])<1e-8 and
              0<pi["r"]<=.1+1e-12,"Operator preflight dose")
    print("OPERATOR_PREFLIGHT_PASS",len(OPERATORS),flush=True)
    for sub in range(1,10):
        group=[r for r in selected if int(r["subject"])==sub]
        check(len(group)==3,"Expected three selected training trials per subject")
        clean29=np.stack([raw(u) for u in train[sub]])
        filt=bandpass(clean29.astype(np.float64),250,8,30).astype(np.float32)
        ea=_fit_ea(filt);fit_hashes[str(sub)]=arrsha(ea)
        base=[];aa=[];bb=[];meta=[]
        for r in group:
            u=r["uid"];x=raw(u)
            for op in OPERATORS:
                xa,xb,info=ops.make_pair(x,op,u,0,0.1)
                check(xa.shape==xb.shape==x.shape and np.isfinite(xa).all() and np.isfinite(xb).all(),"Operator shape")
                c=x-x.mean(axis=1,keepdims=True)
                centered_den=max(float(np.linalg.norm(c)),1e-12)
                ra=float(np.linalg.norm(xa-x)/max(float(np.linalg.norm(x)),1e-12))
                rb=float(np.linalg.norm(xb-x)/max(float(np.linalg.norm(x)),1e-12))
                ca=float(np.linalg.norm(xa-x)/centered_den);cb_=float(np.linalg.norm(xb-x)/centered_den)
                target=float(info["r"])
                check(abs(info["ratio_a"]-target)<1e-8 and abs(info["ratio_b"]-target)<1e-8 and
                      abs(ca-target)<1e-7 and abs(cb_-target)<1e-7,"Centered dose mismatch")
                base.append(x);aa.append(xa);bb.append(xb)
                meta.append((u,op,ra,rb,ca,cb_,target))
        base,aa,bb=map(np.stack,(base,aa,bb))
        for m in MODELS:
            z=transform(m,base,ea).astype(np.float64).reshape(len(base),-1)
            za=transform(m,aa,ea).astype(np.float64).reshape(len(base),-1)
            zb=transform(m,bb,ea).astype(np.float64).reshape(len(base),-1)
            check(z.shape==za.shape==zb.shape and np.isfinite(z).all() and np.isfinite(za).all() and np.isfinite(zb).all(),"Preprocess finite")
            den=np.maximum(np.linalg.norm(z,axis=1),1e-12)
            da=np.linalg.norm(za-z,axis=1)/den;db=np.linalg.norm(zb-z,axis=1)/den
            for i,(u,op,ra,rb,ca,cb_,target) in enumerate(meta):
                ratio=float(da[i]/max(db[i],1e-12))
                records.append(dict(subject=sub,uid_sha256=uidsha(u),operator=op,variant=0,model=m,
                  target_dose_centered=target,raw_relative_a=ra,raw_relative_b=rb,
                  centered_relative_a=ca,centered_relative_b=cb_,
                  input_relative_a=float(da[i]),input_relative_b=float(db[i]),
                  a_over_b=ratio,small_effect=int(min(da[i],db[i])<1e-4),
                  imbalance=int(max(ratio,1/max(ratio,1e-12))>2)))
        print("completed subject",sub,flush=True)
    check(len(records)==27*5*6,"Record count")
    write_csv(ROOT/"input_effects.csv",records)
    summary=[]
    for m in MODELS:
      for op in OPERATORS:
        rr=[r for r in records if r["model"]==m and r["operator"]==op]
        vals=lambda k:np.asarray([r[k] for r in rr])
        out=dict(model=m,operator=op,n=len(rr),small_effect_n=int(vals("small_effect").sum()),
                 imbalance_n=int(vals("imbalance").sum()))
        for k in ("target_dose_centered","raw_relative_a","raw_relative_b","centered_relative_a","centered_relative_b","input_relative_a","input_relative_b","a_over_b"):
            v=vals(k)
            for stat,val in (("min",v.min()),("median",np.median(v)),("max",v.max())):out[k+"_"+stat]=float(val)
        summary.append(out)
    write_csv(ROOT/"summary.csv",summary)
    audit=dict(status="PASS",scope="seed666 inner training only",n_trials=27,n_subjects=9,
      operators=list(OPERATORS),variant=0,dose=.1,n_records=len(records),models=list(MODELS),
      no_model_forward=True,no_training=True,no_outer_test=True,source_csv_opened=False,
      heldout_table_rows_read=0,heldout_predictions_or_features_read=0,split_arrays_read="UID fields only",
      whitelist_sha256=ia["whitelist_sha256"],ea_training_uid_count=29,ea_sha256_by_subject=fit_hashes,
      thresholds=dict(small_relative_input_change=1e-4,imbalance_ratio=2),
      metric="L2 norm of preprocessed perturbed minus clean divided by clean L2; A/B ratio per trial",
      caveats=["Input tensors before model forward; NeuroGPT channel projection occurs inside model and is not measured.",
       "MIRepNet EA fitted on 29 clean training trials per subject, held fixed for all operators.",
       "Only variant 0 at dose 0.1, exploratory input-space check."])
    (ROOT/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    for n in ("summary.csv","audit.json"):shutil.copyfile(ROOT/n,OUT/n)
    lines=["# 干预通过原生预处理的有效量","","27 条校准内训练试次，每人 3 条。每种算子仅检查 variant 0，原始相对剂量 0.1。","",
      "算子 dose=0.1 相对逐通道去均值后的原始试次 L2 范数，A/B 在该剂量基准下配平。表中另列扰动除以原始未去均值范数的实剂量，以及预处理后差值除以干净输入范数的相对变化。A/B 为逐试次预处理相对变化之比。小量阈值为 0.0001，不平衡阈值为两侧之比超过 2。","",
      "| 模型 | 算子 | A 中位数 | B 中位数 | A/B 中位数 | 小量数 | 不平衡数 |","|---|---|---:|---:|---:|---:|---:|"]
    for r in summary:
        lines.append(f"| {r['model']} | {r['operator']} | {r['input_relative_a_median']:.5f} | {r['input_relative_b_median']:.5f} | {r['a_over_b_median']:.3f} | {r['small_effect_n']} | {r['imbalance_n']} |")
    lines+=["","MIRepNet 的 EA 由每人 29 条干净训练试次拟合并固定。NeuroGPT 的模型内通道映射尚未计入。此处仅衡量输入变化。"]
    (OUT/"report.md").write_text("\n".join(lines)+"\n")
    print("PASS",len(records),flush=True)
if __name__=="__main__":main()
