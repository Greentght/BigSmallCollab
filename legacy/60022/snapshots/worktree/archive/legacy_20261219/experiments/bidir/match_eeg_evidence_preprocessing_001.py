"""Match five calibration-only EEG operators by cross-model processed input norm."""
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
from experiments.distill.run_fewshot_structure_kd import _fit_ea,_apply_ea
from data.preproc import bandpass
from experiments.storage import REPORTS_ROOT,require_external_output,require_report_output
BASE=Path("/data1/llx/BigSmallcollab/results/bidir")
INDEX=BASE/"mi_disagreement_eeg_001_3seed_v1"/"stable"
PREV=BASE/"mi_discriminative_complementarity_001_3seed_v1"
OLD=BASE/"mi_evidence_design_001_v1"/"preprocessing"/"input_effects.csv"
ROOT=require_external_output(BASE/"mi_evidence_design_001_v1"/"matched")
OUT=require_report_output(REPORTS_ROOT/"mi_evidence_design_001_v1"/"matched"/"report.md").parent
SOURCE=Path("/data1/llx/BNCI2014001/wide_fre_band/X.npy")
MODELS=("cbramod","mirepnet","neurogpt","ifnet","eegnet","adfcnn")
OPS=("F","P","T","W","S")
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
def uidsha(u):return hashlib.sha256(u.encode()).hexdigest()
def rows_csv(p):
    with p.open(newline="") as f:return list(csv.DictReader(f))
def write_csv(p,rows):
    check(bool(rows),"Empty output")
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    torch.set_num_threads(1)
    ROOT.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    ia=json.loads((INDEX/"direct_index_audit.json").read_text())
    check(ia["status"]=="PASS" and ia["no_outer_test"] and sha(INDEX/"calibration_whitelist.csv")==ia["whitelist_sha256"],"Whitelist")
    index={r["uid"]:r for r in rows_csv(INDEX/"calibration_whitelist.csv")}
    train={};all_val=set()
    for sub in range(1,10):
        p=PREV/"features"/"BNCI2014001"/f"s{sub}_seed666"/"cbramod.npz"
        with np.load(p,allow_pickle=False) as z:
            train[sub]=z["train_uids"].astype(str).tolist()
            all_val.update(z["val_uids"].astype(str).tolist())
        check(len(train[sub])==29 and all(u in index for u in train[sub]),"train UID")
        for seed in (667,668):
            q=PREV/"features"/"BNCI2014001"/f"s{sub}_seed{seed}"/"cbramod.npz"
            with np.load(q,allow_pickle=False) as z:all_val.update(z["val_uids"].astype(str).tolist())
    selected=[]
    for sub in range(1,10):
        elig=sorted((r for r in index.values() if int(r["subject"])==sub and
                     r["uid"] in train[sub] and r["uid"] not in all_val),key=lambda r:r["uid"])
        check(len(elig)>=3,"pure training UID")
        selected.extend(elig[:3])
    check(len(selected)==27,"expected 27 UIDs")
    xmap=np.load(SOURCE,mmap_mode="r",allow_pickle=False)
    check(xmap.shape[1:]==(22,1001) and xmap.dtype==np.float64,"source array")
    def raw(r):
        a=np.array(xmap[int(r["array_row"]),:,:1001],copy=True)
        check(arrsha(a)==r["waveform_sha256"],"waveform hash")
        return a[:,:1000]
    adapters={m:replay.adapter(m,"BNCI2014001",22,torch.device("cpu")) for m in MODELS}
    cb=adapters["cbramod"];mi=adapters["mirepnet"]
    check((float(cb.cfg["l_freq"]),float(cb.cfg["h_freq"]),float(cb.cfg["notch_freq"]),int(cb.cfg["target_fs"]))==(.3,75.,60.,200),"CB settings")
    check(not cb._as_bool(cb.cfg.get("apply_EA",False)),"CB EA setting")
    ea_by_sub={}
    for sub in range(1,10):
        clean29=np.stack([raw(index[u]) for u in train[sub]])
        f=bandpass(clean29.astype(np.float64),250,8,30).astype(np.float32)
        ea_by_sub[sub]=_fit_ea(f)
    def transform(m,x,ea):
        x=np.asarray(x)
        if m=="cbramod":
            v=cb._resample_to_target(x.astype(np.float32),200)
            v=prep.retained_filtfilt(prep.retained_filtfilt(v,"bandpass"),"notch").astype(np.float32)
            v=cb._normalize(v)
            return (v/float(cb.cfg["scale"])).astype(np.float32).reshape(len(v),22,4,200)
        if m=="mirepnet":
            v=bandpass(x.astype(np.float64),250,8,30).astype(np.float32)
            v=_apply_ea(v,ea)
            return mi._pad(v,mi._template,mi._src_channels["BNCI2014001"]).astype(np.float32)
        return adapters[m].preprocess(x).numpy()
    def rel(z0,z):
        den=np.maximum(np.linalg.norm(z0.reshape(len(z0),-1),axis=1),1e-12)
        return np.linalg.norm((z-z0).reshape(len(z),-1),axis=1)/den
    def phase_pair(x,uid,angle):
        # Same deterministic A/B phase signatures as make_pair variant 0.
        u=x-x.mean(axis=-1,keepdims=True)
        f=np.fft.rfftfreq(1000,1/250);mask=ops.band_mask(8,30,f)
        U=np.fft.rfft(u,axis=-1)
        signs=ops.rng_for(uid,0,"P").choice((-1.,1.),size=len(f))
        da=np.fft.irfft(U*np.exp(1j*angle*mask*signs),n=1000,axis=-1)-u
        db=np.fft.irfft(U*np.exp(1j*angle*mask),n=1000,axis=-1)-u
        return x+da,x+db
    orig=[];model_records=[];shared_s=[]
    for sub in range(1,10):
        group=[r for r in selected if int(r["subject"])==sub]
        ea=ea_by_sub[sub]
        for r in group:
            uid=r["uid"];x=raw(r)
            for op in OPS:
                xa,xb,info=ops.make_pair(x,op,uid,0,.1)
                if op=="P":
                    pa,pb=phase_pair(x,uid,float(info["angle"]))
                    check(np.allclose(pa,xa,rtol=0,atol=1e-9) and np.allclose(pb,xb,rtol=0,atol=1e-9),"P phase signature")
                base=np.repeat(x[None],12,axis=0)
                cand=np.stack([xa,xb]*6)
                norm0={};initial={}
                for m in MODELS:
                    z0=transform(m,x[None],ea)
                    z=transform(m,np.stack([xa,xb]),ea)
                    rr=rel(np.repeat(z0,2,axis=0),z)
                    norm0[m]=z0[0]
                    initial[m]=(float(rr[0]),float(rr[1]))
                target=min(.1,*[v for pair in initial.values() for v in pair])
                check(target>0 and np.isfinite(target),"Common target")
                orig.append(dict(subject=sub,uid_sha256=uidsha(uid),operator=op,centered_raw_dose=float(info["r"]),
                                 common_target=target,**{m+"_a":initial[m][0] for m in MODELS},
                                 **{m+"_b":initial[m][1] for m in MODELS}))
                # Fit each preprocessor and direction to the common target.
                for m in MODELS:
                    start=initial[m]
                    for side in (0,1):
                        highdose=float(info["r"])
                        if op=="P":
                            lo,hi=0.,float(info["angle"])
                            original_rel=start[side]
                            if original_rel>target*(1+1e-7):
                                for it in range(24):
                                    mid=(lo+hi)/2
                                    qpair=phase_pair(x,uid,mid)
                                    z0=transform(m,x[None],ea)
                                    z=transform(m,qpair[side][None],ea)
                                    value=float(rel(z0,z)[0])
                                    if value<target:lo=mid
                                    else:hi=mid
                                used=(lo+hi)/2
                                qpair=phase_pair(x,uid,used)
                            else:
                                used=hi;qpair=phase_pair(x,uid,used)
                            z0=transform(m,x[None],ea);z=transform(m,qpair[side][None],ea)
                            achieved=float(rel(z0,z)[0]);factor=used/max(float(info["angle"]),1e-12)
                        else:
                            d=(xa if side==0 else xb)-x
                            q=min(1.,target/max(start[side],1e-12))
                            if m=="neurogpt" and start[side]>target*(1+1e-7):
                                lo,hi=0.,1.
                                for it in range(24):
                                    mid=(lo+hi)/2
                                    candq=(x+mid*d)[None]
                                    z0=transform(m,x[None],ea);z=transform(m,candq,ea)
                                    value=float(rel(z0,z)[0])
                                    if value<target:lo=mid
                                    else:hi=mid
                                q=(lo+hi)/2
                            z0=transform(m,x[None],ea)
                            z=transform(m,(x+q*d)[None],ea)
                            achieved=float(rel(z0,z)[0]);factor=q
                        err=abs(achieved/target-1)
                        model_records.append(dict(subject=sub,uid_sha256=uidsha(uid),operator=op,variant=0,
                            model=m,direction="A" if side==0 else "B",common_target=target,
                            original_relative= start[side],matched_relative=achieved,relative_error=err,
                            direction_factor=factor,within_5pct=int(err<=.05)))
                if op=="S":
                    max0=max(v for p in initial.values() for v in p)
                    k=min(1.,.20/max0)
                    for attempt in range(8):
                        peak=0.;vals={}
                        for m in MODELS:
                            qpair=(x+k*(xa-x),x+k*(xb-x))
                            z0=transform(m,x[None],ea)
                            za=transform(m,qpair[0][None],ea);zb=transform(m,qpair[1][None],ea)
                            va,vb=float(rel(z0,za)[0]),float(rel(z0,zb)[0])
                            vals[m]=(va,vb);peak=max(peak,va,vb)
                        if peak<=.20+1e-6:break
                        k*=.20/peak
                    check(peak<=.20+1e-6,"Shared S contraction failed")
                    for m,(va,vb) in vals.items():
                        shared_s.append(dict(subject=sub,uid_sha256=uidsha(uid),model=m,k=k,
                                             common_max=peak,matched_a=va,matched_b=vb,
                                             max_below_point20=int(max(va,vb)<=.20+1e-6)))
                print("done",sub,op,flush=True)
    check(len(orig)==135 and len(model_records)==135*12 and len(shared_s)==27*6,"row count")
    write_csv(ROOT/"original_effects.csv",orig)
    write_csv(ROOT/"matched_effects.csv",model_records)
    write_csv(ROOT/"s_shared_k.csv",shared_s)
    # Counts requested against the original variant-0 table; all entries are this pilot's 27 training UIDs.
    prior=rows_csv(OLD)
    check(len(prior)==810,"prior variant-0 table")
    old_counts=[]
    for m in MODELS:
      rr=[r for r in prior if r["model"]==m]
      vals=np.array([[float(r["input_relative_a"]),float(r["input_relative_b"])] for r in rr])
      rat=vals[:,0]/np.maximum(vals[:,1],1e-12)
      old_counts.append(dict(model=m,n=len(rr),below_1pct=int((vals<.01).any(axis=1).sum()),
        ab_outside_2over3_1p5=int(((rat<2/3)|(rat>1.5)).sum()),
        any_endpoint_above_0p30=int((vals>.30).any(axis=1).sum())))
    write_csv(ROOT/"original_v2_threshold_counts.csv",old_counts)
    mat_summary=[]
    for m in MODELS:
        for op in OPS:
            rr=[z for z in model_records if z["model"]==m and z["operator"]==op]
            e=np.array([z["relative_error"] for z in rr]);target=np.array([z["common_target"] for z in rr])
            mat_summary.append(dict(model=m,operator=op,n=len(rr),within_5pct_n=int((e<=.05).sum()),
                target_min=float(target.min()),target_median=float(np.median(target)),target_max=float(target.max()),
                matched_min=float(min(z["matched_relative"] for z in rr)),
                matched_median=float(np.median([z["matched_relative"] for z in rr])),
                matched_max=float(max(z["matched_relative"] for z in rr)),
                max_relative_error=float(e.max())))
    write_csv(ROOT/"matched_summary.csv",mat_summary)
    ss=[]
    for m in MODELS:
        rr=[z for z in shared_s if z["model"]==m];v=np.array([[z["matched_a"],z["matched_b"]] for z in rr])
        ss.append(dict(model=m,n=len(rr),max_observed=float(v.max()),median=float(np.median(v)),
                       below_0p20_n=int(np.sum(v.max(axis=1)<=.20+1e-6)),k_median=float(np.median([z["k"] for z in rr]))))
    write_csv(ROOT/"s_shared_summary.csv",ss)
    audit=dict(status="PASS",scope="27 seed666 pure-training UIDs only",no_training=True,no_model_forward=True,
      no_outer_test=True,source_csv_opened=False,heldout_rows_or_results_read=0,source_whitelist_sha256=ia["whitelist_sha256"],
      trial_count=27,operators=list(OPS),models=list(MODELS),variant=0,initial_dose=.1,
      common_target="per UID/operator min(0.10, all 12 initial processed relative L2 effects)",
      matched_tolerance=0.05,matched_row_count=len(model_records),s_shared_contraction_count=len(shared_s),
      phase_method="P: deterministic variant-0 spectral phase rotations, bisection in angle separately per model/direction; magnitude preserved",
      ea="Per-subject fixed matrix fitted on that seed666 fold's 29 clean train trials, reused unchanged",
      threshold_rules=["v2: any endpoint <0.01","v2: A/B outside [2/3,1.5]","v2: either endpoint >0.30"],
      caveat="Input-tensor changes only, prior to neural model forward; NeuroGPT in-model fixed montage projection not included.")
    (ROOT/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    for n in ("matched_summary.csv","s_shared_summary.csv","original_v2_threshold_counts.csv","audit.json"):
        shutil.copyfile(ROOT/n,OUT/n)
    lines=["# 跨模型有效输入量配平预检","","27 条纯训练试次，每人3条，variant 0。common 为每条每算子六模型×A/B预处理相对变化最小值与0.10的较小值。各方向在各自模型输入空间按目标反求物理扰动缩放，P 单独以相位角二分，维持频谱幅值。命中阈值为相对误差不超过5%。","",
      "| 模型 | 算子 | 达标端数/总端数（27×2侧） | 目标中位数 | 配平后中位数 | 最大相对误差 |",
      "|---|---|---:|---:|---:|---:|"]
    for r in mat_summary:
        lines.append(f"| {r['model']} | {r['operator']} | {r['within_5pct_n']}/54 | {r['target_median']:.4f} | {r['matched_median']:.4f} | {r['max_relative_error']:.4f} |")
    lines+=["","## S 共享收缩 k","","同一试次 A/B 与六模型共用一个 k，压到所有预处理端不超过0.20。","",
       "| 模型 | 试次数 | A/B中位相对变化 | 最大值 | 全≤0.20 | k中位数 |","|---|---:|---:|---:|---:|---:|"]
    for r in ss:lines.append(f"| {r['model']} | {r['n']} | {r['median']:.4f} | {r['max_observed']:.4f} | {r['below_0p20_n']}/54 | {r['k_median']:.4f} |")
    lines+=["","## 原 v2 变体0阈值计数","","以下为27条同一训练试次原配对输入变化的模型汇总。每条/算子如A或B任一端<1%，A/B比不在[2/3,1.5]，或任一端>0.30即计数。","",
      "| 模型 | n | 任一端<1% | A/B超界 | 任一端>0.30 |","|---|---:|---:|---:|---:|"]
    for r in old_counts:lines.append(f"| {r['model']} | {r['n']} | {r['below_1pct']} | {r['ab_outside_2over3_1p5']} | {r['any_endpoint_above_0p30']} |")
    (OUT/"report.md").write_text("\n".join(lines)+"\n")
    print("PASS",len(model_records),len(shared_s),flush=True)
if __name__=="__main__":main()
