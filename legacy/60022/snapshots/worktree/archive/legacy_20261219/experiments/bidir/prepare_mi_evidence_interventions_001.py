"""Build frozen EEG intervention model-input tensors for BNCI2014001 inner folds."""
import os
for _k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[_k]="1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE","1")
import argparse,csv,hashlib,json,math,shutil,sys,time
from pathlib import Path
import numpy as np
import torch
if torch.get_num_threads()!=1:
    torch.set_num_threads(1)
from scipy.signal import welch
from experiments.bidir import ce_rng_replay as replay
from experiments.bidir import wcc_final_preprocessing as prep
from experiments.bidir import eeg_controlled_interventions_001 as ops
from experiments.distill.run_fewshot_structure_kd import _fit_ea,_apply_ea
from data.preproc import bandpass
from experiments.storage import require_external_output,require_report_output,REPORTS_ROOT

NAME="mi_evidence_interventions_001_3seed_v1"
BASE=Path("/data1/llx/BigSmallcollab/results/bidir")
ROOT=require_external_output(BASE/NAME/"inputs")
INDEX=BASE/"mi_disagreement_eeg_001_3seed_v1"/"stable"
PREV=BASE/"mi_discriminative_complementarity_001_3seed_v1"/"features"/"BNCI2014001"
SOURCE=Path("/data1/llx/BNCI2014001/wide_fre_band/X.npy")
MODELS=("cbramod","mirepnet","neurogpt","ifnet","eegnet","adfcnn")
OPS=("F","P","T","W","S")
VARIANTS={"F":(0,),"P":(0,1,2,3),"T":(0,1,2,3),"W":(0,1,2,3),"S":(0,)}
THREADS=1
DOSE_STRONG=.10
DOSE_WEAK=.05
S_LIMIT=.20
CHUNKSIZE=32
EPS=1e-12

def check(x,msg):
    if not x: raise ValueError(msg)
def sha_file(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
def arr_sha(a):
    a=np.ascontiguousarray(a);h=hashlib.sha256()
    h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()
def uid_sha(u):return hashlib.sha256(str(u).encode()).hexdigest()
def dump_json(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+"\n")
    os.replace(tmp,p)
def write_csv(p,rows):
    if not rows:return
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+".tmp")
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with tmp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    os.replace(tmp,p)
def read_csv(p):
    with Path(p).open(newline="") as f:return list(csv.DictReader(f))
def arr_equal(a,b,tol=0.0):
    return bool(np.array_equal(a,b)) if tol==0 else bool(np.max(np.abs(np.asarray(a)-np.asarray(b)))<=tol)

def main_index():
    rows=[dict(array_index=0,variant_id="clean",family="clean",operator="CLEAN",config_id="clean",
               repeat=-1,side="CLEAN",nominal_dose=0.,dose_rule="unmodified_clean")]
    for dose,rule in ((DOSE_STRONG,"primary_strong"),(DOSE_WEAK,"half_realized_primary_strong")):
        for op in OPS:
            for v in VARIANTS[op]:
                for side in ("A","B"):
                    rows.append(dict(array_index=len(rows),variant_id="%s_%s_%s_d%.2f"%(op,"v"+str(v),side,dose),
                      family=op,operator=op,config_id="v"+str(v),repeat=v,side=side,
                      nominal_dose=dose,dose_rule=rule))
    check(len(rows)==57,"primary input axis must contain clean+56 variants")
    return rows
def matched_index():
    rows=[]
    for op in OPS:
        for v in VARIANTS[op]:
            for side in ("A","B"):
                rows.append(dict(array_index=len(rows),variant_id="%s_v%d_%s_matched"%(op,v,side),
                   family=op+"_input_matched",operator=op,config_id="v"+str(v),repeat=v,side=side,
                   nominal_dose=DOSE_STRONG,dose_rule="common_processed_target"))
    check(len(rows)==28,"input matched axis must contain 28 variants")
    return rows
def zero_index():
    rows=[]
    for op in OPS:
        for v in VARIANTS[op]:
            for side in ("A","B"):
                rows.append(dict(operator=op,config_id="v"+str(v),repeat=v,side=side,dose=0.))
    return rows
MAIN_INDEX=main_index()
MATCHED_INDEX=matched_index()
ZERO_INDEX=zero_index()
MAIN_POS={(r["operator"],r["config_id"],r["side"],r["nominal_dose"]):r["array_index"] for r in MAIN_INDEX if r["family"]!="clean"}
MATCHED_POS={(r["operator"],r["config_id"],r["side"]):r["array_index"] for r in MATCHED_INDEX}

def write_indices():
    for name,rows in (("main_variant_index.csv",MAIN_INDEX),("matched_variant_index.csv",MATCHED_INDEX),("zero_path_index.csv",ZERO_INDEX)):
        p=ROOT/name
        if p.exists():
            existing=read_csv(p)
            check(len(existing)==len(rows),"Existing index conflict "+name)
            check(set(existing[0])==set(rows[0]),"Existing index columns differ "+name)
        else:
            write_csv(p,rows)

def fold_ids(subject,seed,index):
    p=PREV/("s%d_seed%d"%(subject,seed))/"cbramod.npz"
    check(p.is_file(),"Missing frozen split record "+str(p))
    with np.load(p,allow_pickle=False) as z:
        fields=set(z.files)
        needed={"train_uids","train_y","val_uids","val_y"}
        check(needed.issubset(fields),"Split UID/label fields missing")
        tr_u=np.asarray(z["train_uids"]).astype(str)
        tr_y=np.asarray(z["train_y"],dtype=np.int64)
        va_u=np.asarray(z["val_uids"]).astype(str)
        va_y=np.asarray(z["val_y"],dtype=np.int64)
    check(len(tr_u)==29 and len(va_u)==14 and len(tr_u)==len(tr_y) and len(va_u)==len(va_y),"Frozen 29/14 split")
    check(len(set(tr_u))==29 and len(set(va_u))==14 and not (set(tr_u)&set(va_u)),"UID uniqueness")
    for m in MODELS:
        q=PREV/("s%d_seed%d"%(subject,seed))/(m+".npz")
        check(q.is_file(),"Missing split identity "+str(q))
        with np.load(q,allow_pickle=False) as z:
            check(np.array_equal(np.asarray(z["train_uids"]).astype(str),tr_u) and
                  np.array_equal(np.asarray(z["val_uids"]).astype(str),va_u) and
                  np.array_equal(np.asarray(z["train_y"],dtype=np.int64),tr_y) and
                  np.array_equal(np.asarray(z["val_y"],dtype=np.int64),va_y),
                  "Fold model UID/label order mismatch: "+m)
    for u in list(tr_u)+list(va_u):
        check(u in index,"Frozen UID missing calibration whitelist")
    check(not (set(tr_u)&set(va_u)),"train/val overlap")
    return tr_u,tr_y,va_u,va_y,p

def load_raw(xmap,index,u):
    r=index[u]
    check(int(r["session"]== "0train") if "session" in r else True,"Not calibration")
    raw=np.array(xmap[int(r["array_row"]),:,:1001],copy=True)
    if arr_sha(raw)!=r["waveform_sha256"]:
        raise ValueError("Original waveform hash mismatch: "+uid_sha(u))
    x=raw[:,:1000].copy()
    check(x.shape==(22,1000) and np.isfinite(x).all(),"Source crop shape/finite")
    return x,r["waveform_sha256"]

def source_r(x,y):
    u=x-x.mean(axis=-1,keepdims=True)
    return float(np.linalg.norm(y-x)/max(np.linalg.norm(u),EPS))
def effective_r(z0,z):
    a=np.asarray(z0).reshape(-1);b=np.asarray(z).reshape(-1)
    return float(np.linalg.norm(b-a)/max(np.linalg.norm(a),EPS))
def config_digest(adapter):
    cfg=getattr(adapter,"cfg",{})
    try:s=json.dumps(cfg,sort_keys=True,ensure_ascii=False,default=str)
    except Exception:s=repr(cfg)
    return hashlib.sha256((type(adapter).__name__+"|"+s).encode()).hexdigest()

def make_adapters():
    device=torch.device("cpu")
    adapters={m:replay.adapter(m,"BNCI2014001",22,device) for m in MODELS}
    cb=adapters["cbramod"]
    check((float(cb.cfg["l_freq"]),float(cb.cfg["h_freq"]),float(cb.cfg["notch_freq"]),int(cb.cfg["target_fs"]))==(.3,75.,60.,200),"CBraMod retained input config")
    check(not cb._as_bool(cb.cfg.get("apply_EA",False)),"CBraMod unexpectedly uses EA")
    return adapters

def transform(model,x,ea,adapters):
    x=np.asarray(x)
    if model=="cbramod":
        cb=adapters[model]
        z=cb._resample_to_target(x.astype(np.float32),200)
        z=prep.retained_filtfilt(prep.retained_filtfilt(z,"bandpass"),"notch").astype(np.float32)
        z=cb._normalize(z)
        return (z/float(cb.cfg["scale"])).astype(np.float32).reshape(len(z),22,4,200)
    if model=="mirepnet":
        mi=adapters[model]
        z=bandpass(x.astype(np.float64),250,8,30).astype(np.float32)
        z=_apply_ea(z,ea)
        return mi._pad(z,mi._template,mi._src_channels["BNCI2014001"]).astype(np.float32)
    z=adapters[model].preprocess(x)
    if hasattr(z,"detach"):z=z.detach().cpu().numpy()
    return np.asarray(z,dtype=np.float32)
def transform_many(model,x,ea,adapters):
    x=np.asarray(x)
    zs=[]
    for i in range(0,len(x),CHUNKSIZE):
        zs.append(transform(model,x[i:i+CHUNKSIZE],ea,adapters))
    z=np.concatenate(zs,axis=0)
    check(np.isfinite(z).all(),"Nonfinite preprocessed input "+model)
    return z

def phase_candidate(x,uid,variant,angle,side):
    u=x-x.mean(axis=-1,keepdims=True)
    f=np.fft.rfftfreq(1000,1/250);mask=ops.band_mask(8,30,f)
    U=np.fft.rfft(u,axis=-1)
    rng=ops.rng_for(uid,variant,"P")
    signs=rng.choice((-1.,1.),size=len(f))
    direction=1. if variant%2==0 else -1.
    signs=signs*direction
    if side=="B":signs=np.full_like(f,direction,dtype=float)
    return x+np.fft.irfft(U*np.exp(1j*float(angle)*mask*signs),n=1000,axis=-1)-u

def candidate_keys(nval):
    return [(i,op,v,side) for i in range(nval) for op in OPS for v in VARIANTS[op] for side in ("A","B")]
def key_label(k):
    i,op,v,side=k
    return (i,op,"v"+str(v),side)
def risk_flags(ra,rb):
    reasons=[]
    if min(ra,rb)<.01:reasons.append("endpoint_below_1pct")
    ratio=max(ra,rb)/max(min(ra,rb),EPS)
    if ratio>1.5 or ratio<2/3:reasons.append("ab_ratio_outside_2over3_1p5")
    if max(ra,rb)>.30:reasons.append("endpoint_above_30pct")
    return "|".join(reasons),int(bool(reasons))

def build_dose_meta(subject,seed,val_u,val_raw,clean_val,main_meta,pair_info,sk,main_processed,main_ratios,
                    main_src_hash,main_proc_hash,zero_hash,matched_waves,matched_meta,matched_rat,
                    matched_src_hash,matched_proc_hash,cfg_hashes):
    dose_rows=[];matched_rows=[];zero_rows=[]
    nval=len(val_u)
    # Primary and zero-dose rows.
    for i,u in enumerate(val_u):
        uh=uid_sha(u)
        for op in OPS:
            for v in VARIANTS[op]:
                info=pair_info[(i,op,v)]
                base_r=float(info["r"])
                for side in ("A","B"):
                    key=(i,op,v,side);pairid="s%d_seed%d_%s_%s_v%d"%(subject,seed,uh,op,v)
                    rngseed=("|".join((u,str(v//2 if op in ("P","T") else v),op)))
                    rnghash=hashlib.sha256(rngseed.encode()).hexdigest()
                    # Clean/zero path has no dose, but is indexed per each op/config/direction.
                    for m in MODELS:
                        idx_main=MAIN_POS[(op,"v"+str(v),side,DOSE_STRONG)]
                        zmain=main_processed[m][i,idx_main]
                        ee=effective_r(clean_val[m][i],zmain)
                        mm=main_meta[(i,op,v,side,DOSE_STRONG)]
                        other=main_ratios[m][i,MAIN_POS[(op,"v"+str(v),"B" if side=="A" else "A",DOSE_STRONG)]]
                        flags,flag=risk_flags(ee,float(other))
                        scale=mm["applied_scale"]; s_k=sk[i] if op=="S" else 1.
                        dose_rows.append(dict(subject=subject,seed=seed,uid_sha256=uh,model=m,family=op,operator=op,
                          config_id="v"+str(v),repeat=v,side=side,dose=DOSE_STRONG,nominal_dose=DOSE_STRONG,
                          dose_kind="primary_strong_shared_k" if op=="S" else "primary_strong",
                          common_target="",source_actual_r=mm["source_actual_r"],effective_input_r=ee,
                          applied_scale=scale,phase_angle=mm["phase_angle"],S_shared_k=s_k,match_error="",
                          dose_risk=flag,risk_reason=flags,pair_id=pairid+"_d10",
                          rng_key_sha256=rnghash,source_wave_sha256=main_src_hash[i,idx_main],
                          processed_input_sha256=main_proc_hash[m][i,idx_main],
                          preprocessing_config_sha256=cfg_hashes[m],main_array_index=idx_main,
                          waveform_shared_across_models=1))
                        idxw=MAIN_POS[(op,"v"+str(v),side,DOSE_WEAK)]
                        zw=main_processed[m][i,idxw];ew=main_ratios[m][i,idxw]
                        ow=main_ratios[m][i,MAIN_POS[(op,"v"+str(v),"B" if side=="A" else "A",DOSE_WEAK)]]
                        f2,g2=risk_flags(ew,float(ow))
                        mw=main_meta[(i,op,v,side,DOSE_WEAK)]
                        dose_rows.append(dict(subject=subject,seed=seed,uid_sha256=uh,model=m,family=op,operator=op,
                          config_id="v"+str(v),repeat=v,side=side,dose=DOSE_WEAK,nominal_dose=DOSE_WEAK,
                          dose_kind="half_realized_primary_strong",common_target="",source_actual_r=mw["source_actual_r"],
                          effective_input_r=ew,applied_scale=mw["applied_scale"],phase_angle=mw["phase_angle"],
                          S_shared_k=s_k,match_error="",dose_risk=g2,risk_reason=f2,pair_id=pairid+"_d05",
                          rng_key_sha256=rnghash,source_wave_sha256=main_src_hash[i,idxw],
                          processed_input_sha256=main_proc_hash[m][i,idxw],preprocessing_config_sha256=cfg_hashes[m],
                          main_array_index=idxw,waveform_shared_across_models=1))
                        zero_rows.append(dict(subject=subject,seed=seed,uid_sha256=uh,model=m,family="zero",operator=op,
                          config_id="v"+str(v),repeat=v,side=side,dose=0.,nominal_dose=0.,dose_kind="identity_check",
                          common_target="",source_actual_r=0.,effective_input_r=0.,applied_scale=0.,phase_angle=0.,
                          S_shared_k=s_k,match_error=0.,dose_risk=0,risk_reason="",pair_id=pairid+"_d00",
                          rng_key_sha256=rnghash,source_wave_sha256=arr_sha(val_raw[i]),
                          processed_input_sha256=zero_hash[m][i],preprocessing_config_sha256=cfg_hashes[m],
                          main_array_index=0,waveform_shared_across_models=1))
                        im=MATCHED_POS[(op,"v"+str(v),side)]
                        wm=matched_waves[m][key];zmeta=matched_meta[m][key]
                        er=matched_rat[m][i,im];target=zmeta["common_target"]
                        match_error=abs(er/target-1.) if target>EPS else math.inf
                        other_m=matched_rat[m][i,MATCHED_POS[(op,"v"+str(v),"B" if side=="A" else "A")]]
                        fm,gm=risk_flags(er,float(other_m))
                        if not np.isfinite(match_error) or match_error>.05:fm=(fm+"|" if fm else "")+"input_match_outside_5pct";gm=1
                        matched_rows.append(dict(subject=subject,seed=seed,uid_sha256=uh,model=m,family=op+"_input_matched",
                          operator=op,config_id="v"+str(v),repeat=v,side=side,dose=DOSE_STRONG,nominal_dose=DOSE_STRONG,
                          dose_kind="input_matched_common_target",common_target=target,
                          source_actual_r=zmeta["source_actual_r"],effective_input_r=er,
                          applied_scale=zmeta["applied_scale"],phase_angle=zmeta["phase_angle"],
                          S_shared_k=1.,match_error=match_error,dose_risk=gm,risk_reason=fm,
                          pair_id=pairid+"_matched",rng_key_sha256=rnghash,
                          source_wave_sha256=matched_src_hash[m][i,im],processed_input_sha256=matched_proc_hash[m][i,im],
                          preprocessing_config_sha256=cfg_hashes[m],matched_array_index=im,
                          waveform_shared_across_models=0))

    return dose_rows,matched_rows,zero_rows

def synthetic_metadata_test():
    rng=np.random.default_rng(4815)
    x=rng.normal(size=(22,1000)).astype(np.float64)
    uid="synthetic-trial"
    main_meta={};pair_info={};matched_waves={m:{} for m in MODELS};matched_meta={m:{} for m in MODELS}
    for op in OPS:
        for v in VARIANTS[op]:
            pair_info[(0,op,v)]={"r":DOSE_STRONG}
            for side in ("A","B"):
                main_meta[(0,op,v,side,DOSE_STRONG)]={"source_actual_r":DOSE_STRONG,"applied_scale":1.,"phase_angle":.1}
                main_meta[(0,op,v,side,DOSE_WEAK)]={"source_actual_r":DOSE_WEAK,"applied_scale":.5,"phase_angle":.05}
                for m in MODELS:
                    matched_waves[m][(0,op,v,side)]=x.copy()
                    matched_meta[m][(0,op,v,side)]={"source_actual_r":.08,"effective_input_r":.1,
                         "common_target":.1,"applied_scale":.8,"phase_angle":.1}
    main_processed={m:np.zeros((1,57,2),dtype=np.float32) for m in MODELS}
    main_ratios={m:np.full((1,57),.1,dtype=np.float64) for m in MODELS}
    for m in MODELS:
        main_ratios[m][:,0]=0.
    main_src_hash=np.full((1,57),"a"*64,dtype="U64")
    main_proc_hash={m:np.full((1,57),"b"*64,dtype="U64") for m in MODELS}
    zero_hash={m:np.full(1,"c"*64,dtype="U64") for m in MODELS}
    matched_rat={m:np.full((1,28),.1,dtype=np.float64) for m in MODELS}
    matched_src_hash={m:np.full((1,28),"d"*64,dtype="U64") for m in MODELS}
    matched_proc_hash={m:np.full((1,28),"e"*64,dtype="U64") for m in MODELS}
    cfg_hashes={m:"f"*64 for m in MODELS}
    out=build_dose_meta(1,666,[uid],[x],{m:np.zeros((1,2),dtype=np.float32) for m in MODELS},main_meta,pair_info,{0:1.},main_processed,main_ratios,
        main_src_hash,main_proc_hash,zero_hash,matched_waves,matched_meta,matched_rat,
        matched_src_hash,matched_proc_hash,cfg_hashes)
    check(tuple(map(len,out))==(336,168,168),"Synthetic metadata row count")
    check(len({r["model"] for r in out[0]})==6 and len({r["family"] for r in out[0]})==5,
          "Synthetic main metadata dimensions")
    check(all(r["model"] in MODELS for r in out[1]+out[2]),"Synthetic model mapping")
    return tuple(map(len,out))

def fold_build(subject,seed,index,xmap,adapters,pilot):
    started=time.time()
    folder=ROOT/"folds"/("s%d_seed%d"%(subject,seed))
    folder.mkdir(parents=True,exist_ok=True)
    train_u,train_y,val_u,val_y,split_path=fold_ids(subject,seed,index)
    fold_manifest=folder/"fold_manifest.json"
    if fold_manifest.exists():
        old=json.loads(fold_manifest.read_text())
        if old.get("status")=="PASS" and old.get("scope")=="inner_only" and old.get("models")==list(MODELS):
            okay=all((folder/(m+".npz")).is_file() and sha_file(folder/(m+".npz"))==old["files_sha256"][m] for m in MODELS)
            okay=okay and sha_file(folder/"dose_meta.csv")==old["dose_meta_sha256"]
            okay=okay and sha_file(folder/"matched_dose_meta.csv")==old["matched_dose_meta_sha256"]
            okay=okay and sha_file(folder/"zero_path_audit.csv")==old["zero_path_audit_sha256"]
            if okay:
                print("SKIP_VALID",subject,seed,flush=True)
                return (read_csv(folder/"dose_meta.csv"),read_csv(folder/"matched_dose_meta.csv"),read_csv(folder/"zero_path_audit.csv"))
    train_raw=[];train_hash=[]
    for u in train_u:
        a,h=load_raw(xmap,index,u);train_raw.append(a);train_hash.append(h)
    val_raw=[];val_hash=[]
    for u in val_u:
        a,h=load_raw(xmap,index,u);val_raw.append(a);val_hash.append(h)
    train_raw=np.stack(train_raw);val_raw=np.stack(val_raw)
    filt=bandpass(train_raw.astype(np.float64),250,8,30).astype(np.float32)
    ea=_fit_ea(filt)
    ea_sha=arr_sha(ea)
    check(ea.shape==(22,22) and np.isfinite(ea).all(),"EA fit")
    nval=len(val_u)
    base_waves={}
    pair_info={}
    keys=candidate_keys(nval)
    for i,op,v,side in keys:
        xa,xb,info=ops.make_pair(val_raw[i],op,val_u[i],v,DOSE_STRONG)
        base_waves[(i,op,v,"A")]=xa
        base_waves[(i,op,v,"B")]=xb
        pair_info[(i,op,v)]=info
    initial_z={};initial_r={}
    clean_train={};clean_val={}
    for model in MODELS:
        clean_train[model]=transform_many(model,train_raw,ea,adapters)
        clean_val[model]=transform_many(model,val_raw,ea,adapters)
        check(len(clean_train[model])==29 and len(clean_val[model])==14,"Clean model input count")
        if pilot:
            # A batch and independent rows must yield the same clean tensors before pilot release.
            singly=np.concatenate([transform(model,val_raw[j:j+1],ea,adapters) for j in range(min(3,nval))],axis=0)
            check(arr_equal(clean_val[model][:len(singly)],singly,1e-6),"Batch/single preprocessing parity "+model)
        cand=np.stack([base_waves[k] for k in keys])
        z=transform_many(model,cand,ea,adapters)
        initial_z[model]={k:z[j] for j,k in enumerate(keys)}
        clean_by_key={k:clean_val[model][k[0]] for k in keys}
        initial_r[model]={k:effective_r(clean_by_key[k],initial_z[model][k]) for k in keys}
    # The one physical wave per primary main condition is shared across all model paths.
    sk={}
    s_initial_max={}
    s_effect={}
    for i,u in enumerate(val_u):
        m=max(initial_r[model][(i,"S",0,side)] for model in MODELS for side in ("A","B"))
        check(m>0 and np.isfinite(m),"S shared-k degenerate")
        k=min(1.,S_LIMIT/m)
        # Reprocess and jointly shrink until every one of the 12 processed endpoints is within 20%.
        for attempt in range(8):
            peak=0.;vals={}
            for model in MODELS:
                for side in ("A","B"):
                    x=val_raw[i];candidate=base_waves[(i,"S",0,side)]
                    adjusted=x+k*(candidate-x)
                    z=transform(model,adjusted[None],ea,adapters)[0]
                    v_eff=effective_r(clean_val[model][i],z)
                    vals[(model,side)]=v_eff;peak=max(peak,v_eff)
            if peak<=S_LIMIT+1e-6:break
            k*=S_LIMIT/peak
        check(peak<=S_LIMIT+1e-6,"S shared contraction limit")
        sk[i]=k;s_initial_max[i]=m;s_effect[i]=vals
    # Build main primary source waveforms. Weak dose is half of the actually realized strong dose.
    main_waves={};main_meta={}
    for i,u in enumerate(val_u):
        for op in OPS:
            for v in VARIANTS[op]:
                info=pair_info[(i,op,v)]
                for side in ("A","B"):
                    x=val_raw[i];base=base_waves[(i,op,v,side)]
                    if op=="S":
                        strong=x+sk[i]*(base-x)
                        applied=info["scale_a" if side=="A" else "scale_b"]*sk[i]
                    else:
                        strong=base
                        applied=info["scale_a" if side=="A" else "scale_b"]
                    rs=source_r(x,strong)
                    weak_target=rs*.5
                    if op=="P":
                        wxa,wxb,wi=ops.make_pair(x,op,u,v,weak_target)
                        weak=wxa if side=="A" else wxb
                        phase=float(wi["angle"])
                        check(abs(source_r(x,weak)-weak_target)<1e-7,"P weak source dose")
                        weak_applied=float(wi["angle"]/max(float(info["angle"]),EPS))
                    else:
                        weak=x+.5*(strong-x)
                        phase=float(info["angle"])
                        weak_applied=applied*.5
                        check(abs(source_r(x,weak)-weak_target)<1e-7,"Linear weak source dose")
                    for dose,wave,scale,ang in ((DOSE_STRONG,strong,applied,float(info["angle"])),
                                                (DOSE_WEAK,weak,weak_applied,phase)):
                        mk=(i,op,v,side,dose)
                        main_waves[mk]=wave
                        main_meta[mk]=dict(source_actual_r=source_r(x,wave),applied_scale=float(scale),
                                           phase_angle=float(ang),base_info=info)
    # Primary arrays are 57 variants. Base strong for F/P/T/W can reuse initial preprocessing.
    main_processed={model:np.empty((nval,57)+clean_val[model].shape[1:],dtype=np.float32) for model in MODELS}
    main_ratios={model:np.zeros((nval,57),dtype=np.float64) for model in MODELS}
    main_src_hash=np.empty((nval,57),dtype="U64")
    main_proc_hash={model:np.empty((nval,57),dtype="U64") for model in MODELS}
    for i,u in enumerate(val_u):
        for model in MODELS:
            z=clean_val[model][i]
            main_processed[model][i,0]=z
            main_ratios[model][i,0]=0.
            main_src_hash[i,0]=arr_sha(val_raw[i])
            main_proc_hash[model][i,0]=arr_sha(z)
        for op in OPS:
            for v in VARIANTS[op]:
                for side in ("A","B"):
                    for dose in (DOSE_STRONG,DOSE_WEAK):
                        arridx=MAIN_POS[(op,"v"+str(v),side,dose)]
                        wave=main_waves[(i,op,v,side,dose)]
                        main_src_hash[i,arridx]=arr_sha(wave)
                        for model in MODELS:
                            if op!="S" and dose==DOSE_STRONG:
                                z=initial_z[model][(i,op,v,side)]
                            else:
                                z=transform(model,wave[None],ea,adapters)[0]
                            main_processed[model][i,arridx]=z
                            main_ratios[model][i,arridx]=effective_r(clean_val[model][i],z)
                            main_proc_hash[model][i,arridx]=arr_sha(z)
    # Zero-dose paths are independently run through each operator identity, then checked against clean.
    zero_raw=[];zero_ids=[]
    for i,u in enumerate(val_u):
        for op in OPS:
            for v in VARIANTS[op]:
                for side in ("A","B"):
                    za,zb,zi=ops.make_pair(val_raw[i],op,u,v,0.)
                    check(arr_equal(za,val_raw[i]) and arr_equal(zb,val_raw[i]),"Operator zero-dose identity")
                    zero_raw.append(za if side=="A" else zb);zero_ids.append((i,op,v,side))
    zero_processed={};zero_hash={}
    for model in MODELS:
        z=transform_many(model,np.stack(zero_raw),ea,adapters)
        for j,(i,op,v,side) in enumerate(zero_ids):
            check(arr_equal(z[j],clean_val[model][i]),"Zero-dose preprocessing parity "+model)
        zero_by_trial=np.stack([z[next(j for j,k in enumerate(zero_ids) if k[0]==i)] for i in range(nval)])
        zero_processed[model]=zero_by_trial
        zero_hash[model]=np.asarray([arr_sha(v) for v in zero_by_trial],dtype="U64")
    # The separate input-matched family starts from the uncontracted source candidates (including S).
    targets={}
    for i,u in enumerate(val_u):
        for op in OPS:
            for v in VARIANTS[op]:
                levels=[initial_r[m][(i,op,v,s)] for m in MODELS for s in ("A","B")]
                targets[(i,op,v)]=min(DOSE_STRONG,*levels)
    matched_waves={model:{} for model in MODELS}
    matched_meta={model:{} for model in MODELS}
    # Solve one target jointly across all six models and two directions for this UID/config.
    for model in MODELS:
        items=[]
        for i,u in enumerate(val_u):
            for op in OPS:
                for v in VARIANTS[op]:
                    for side in ("A","B"):
                        k=(i,op,v,side)
                        items.append(dict(key=k,uid=u,x=val_raw[i],base=base_waves[k],
                           target=targets[(i,op,v)],initial=initial_r[model][k],
                           angle=float(pair_info[(i,op,v)]["angle"]),
                           delta=base_waves[k]-val_raw[i]))
        # Linear transformations use a direct downscale. NeuroGPT preprocessing standardizes trials, so invert numerically.
        if model!="neurogpt":
            waves=[]
            scales=[]
            for it in items:
                target=it["target"];e=it["initial"]
                q=0. if target<=EPS else min(1.,target/max(e,EPS))
                w=it["x"]+q*it["delta"]
                waves.append(w);scales.append(q)
            z=transform_many(model,np.stack(waves),ea,adapters)
        else:
            lows=np.zeros(len(items),dtype=float);highs=np.ones(len(items),dtype=float)
            active=np.asarray([it["initial"]>it["target"]*(1+1e-8) and it["target"]>EPS for it in items])
            for _ in range(26):
                mids=(lows+highs)/2
                waves=np.stack([it["x"]+mids[j]*it["delta"] for j,it in enumerate(items)])
                zmid=transform_many(model,waves,ea,adapters)
                vals=np.asarray([effective_r(clean_val[model][it["key"][0]],zmid[j]) for j,it in enumerate(items)])
                too_low=vals<np.asarray([it["target"] for it in items])
                lows=np.where(active & too_low,mids,lows)
                highs=np.where(active & ~too_low,mids,highs)
            targets_vec=np.asarray([it["target"] for it in items])
            scales=np.where(targets_vec<=EPS,0.,np.where(active,(lows+highs)/2,1.))
            waves=np.stack([it["x"]+scales[j]*it["delta"] for j,it in enumerate(items)])
            z=transform_many(model,waves,ea,adapters)
        # P uses vectorized angle bisection per model to preserve source magnitude.
        p_indices=[j for j,it in enumerate(items) if it["key"][1]=="P"]
        p_results={}
        if p_indices:
            p_items=[items[j] for j in p_indices]
            lows=np.zeros(len(p_items),dtype=float)
            highs=np.asarray([it["angle"] for it in p_items],dtype=float)
            p_targets=np.asarray([it["target"] for it in p_items],dtype=float)
            active=np.asarray([it["initial"]>it["target"]*(1+1e-8) and it["target"]>EPS for it in p_items])
            for _ in range(26):
                mids=(lows+highs)/2
                pwaves=np.stack([phase_candidate(it["x"],it["uid"],it["key"][2],mids[k],it["key"][3])
                                 for k,it in enumerate(p_items)])
                pz=transform_many(model,pwaves,ea,adapters)
                vals=np.asarray([effective_r(clean_val[model][it["key"][0]],pz[k])
                                 for k,it in enumerate(p_items)])
                below=vals<p_targets
                lows=np.where(active & below,mids,lows)
                highs=np.where(active & ~below,mids,highs)
            angles=np.where(p_targets<=EPS,0.,np.where(active,(lows+highs)/2,highs))
            pwaves=np.stack([phase_candidate(it["x"],it["uid"],it["key"][2],angles[k],it["key"][3])
                             for k,it in enumerate(p_items)])
            pz=transform_many(model,pwaves,ea,adapters)
            for k,j in enumerate(p_indices):
                p_results[j]=(pwaves[k],pz[k],float(angles[k]))
        for j,it in enumerate(items):
            i,op,v,side=it["key"]
            target=it["target"]
            if op=="P":
                wave,zrow,angle=p_results[j]
                applied=angle/max(it["angle"],EPS)
            else:
                wave=waves[j]
                zrow=z[j]
                applied=float(scales[j])
                angle=float(it["angle"])
            matched_waves[model][it["key"]]=wave
            matched_meta[model][it["key"]]=dict(
               source_actual_r=source_r(it["x"],wave),effective_input_r=effective_r(clean_val[model][i],zrow),
               common_target=float(target),applied_scale=float(applied),phase_angle=float(angle))
    # Construct the explicit NPZ arrays and metadata per model.
    file_hashes={}
    input_shapes={}
    cfg_hashes={m:config_digest(adapters[m]) for m in MODELS}
    matched_rat_by_model={};matched_src_hash_by_model={};matched_proc_hash_by_model={}
    for model in MODELS:
        clean_tr=clean_train[model];clean_va=clean_val[model]
        mn=main_processed[model];mr=main_ratios[model]
        matched_arr=np.empty((nval,28)+clean_va.shape[1:],dtype=np.float32)
        matched_rat=np.zeros((nval,28),dtype=np.float64)
        matched_src_hash=np.empty((nval,28),dtype="U64")
        matched_proc_hash=np.empty((nval,28),dtype="U64")
        for i,u in enumerate(val_u):
            for op in OPS:
                for v in VARIANTS[op]:
                    for side in ("A","B"):
                        idx=MATCHED_POS[(op,"v"+str(v),side)]
                        k=(i,op,v,side)
                        wave=matched_waves[model][k]
                        z=transform(model,wave[None],ea,adapters)[0]
                        matched_arr[i,idx]=z
                        matched_rat[i,idx]=effective_r(clean_va[i],z)
                        matched_src_hash[i,idx]=arr_sha(wave)
                        matched_proc_hash[i,idx]=arr_sha(z)
        matched_rat_by_model[model]=matched_rat
        matched_src_hash_by_model[model]=matched_src_hash
        matched_proc_hash_by_model[model]=matched_proc_hash
        # Reconstruct zero-dose as one unique clean input per val UID.
        zero=zero_processed[model]
        check(arr_equal(zero,clean_va),"Stored zero path differs from clean")
        arrays=dict(
          train_uids=np.asarray(train_u,dtype="U"),train_y=np.asarray(train_y,dtype=np.int64),
          train_clean=clean_tr.astype(np.float32),train_raw_sha256=np.asarray(train_hash,dtype="U64"),
          train_clean_sha256=np.asarray([arr_sha(z) for z in clean_tr],dtype="U64"),
          val_uids=np.asarray(val_u,dtype="U"),val_y=np.asarray(val_y,dtype=np.int64),
          val_clean=clean_va.astype(np.float32),val_zero=zero.astype(np.float32),
          val_raw_sha256=np.asarray(val_hash,dtype="U64"),
          val_clean_sha256=np.asarray([arr_sha(z) for z in clean_va],dtype="U64"),
          val_zero_sha256=zero_hash[model],
          val_main_inputs=mn,val_main_effective_ratio=mr,
          val_main_source_wave_sha256=main_src_hash,
          val_main_processed_input_sha256=main_proc_hash[model],
          main_variant_ids=np.asarray([r["variant_id"] for r in MAIN_INDEX],dtype="U"),
          val_input_matched_inputs=matched_arr,val_input_matched_effective_ratio=matched_rat,
          val_input_matched_source_wave_sha256=matched_src_hash,
          val_input_matched_processed_input_sha256=matched_proc_hash,
          input_matched_variant_ids=np.asarray([r["variant_id"] for r in MATCHED_INDEX],dtype="U"))
        out=folder/(model+".npz");tmp=folder/(model+".tmp.npz")
        np.savez_compressed(tmp,**arrays);os.replace(tmp,out)
        file_hashes[model]=sha_file(out)
        input_shapes[model]={k:list(v.shape) for k,v in arrays.items() if isinstance(v,np.ndarray) and k in (
          "train_clean","val_clean","val_zero","val_main_inputs","val_input_matched_inputs")}
    dose_rows,matched_rows,zero_rows=build_dose_meta(subject,seed,val_u,val_raw,clean_val,main_meta,pair_info,sk,
        main_processed,main_ratios,main_src_hash,main_proc_hash,zero_hash,matched_waves,matched_meta,
        matched_rat_by_model,matched_src_hash_by_model,matched_proc_hash_by_model,cfg_hashes)
    check(len(dose_rows)==nval*14*2*2*6,"Main dose metadata expected rows")
    check(len(matched_rows)==nval*14*2*6,"Matched dose metadata expected rows")
    check(len(zero_rows)==nval*14*2*6,"Zero path audit expected rows")
    write_csv(folder/"dose_meta.csv",dose_rows)
    write_csv(folder/"matched_dose_meta.csv",matched_rows)
    write_csv(folder/"zero_path_audit.csv",zero_rows)
    # Hash and complete fold manifest.
    model_file_hashes={m:sha_file(folder/(m+".npz")) for m in MODELS}
    cfg_hashes={m:config_digest(adapters[m]) for m in MODELS}
    fman=dict(status="PASS",scope="inner_only",subject=subject,seed=seed,
      torch_intraop_threads=torch.get_num_threads(),torch_interop_threads=torch.get_num_interop_threads(),
      n_train=29,n_val=14,models=list(MODELS),operators=list(OPS),main_variant_count=57,
      main_pair_count_per_dose=28,input_matched_variant_count=28,zero_path_count_per_val_trial=28,
      train_uids_sha256=hashlib.sha256("\n".join(train_u).encode()).hexdigest(),
      val_uids_sha256=hashlib.sha256("\n".join(val_u).encode()).hexdigest(),
      train_raw_sha256=train_hash,val_raw_sha256=val_hash,EA_sha256=ea_sha,
      preprocessing_config_sha256=cfg_hashes,source_whitelist_sha256=sha_file(INDEX/"calibration_whitelist.csv"),
      source_whitelist_audit_sha256=sha_file(INDEX/"direct_index_audit.json"),
      source_csv_opened=False,heldout_logits_or_features_read=False,model_forward=False,training=False,outer_test=False,
      file_shapes=input_shapes,files_sha256=model_file_hashes,dose_meta_sha256=sha_file(folder/"dose_meta.csv"),
      matched_dose_meta_sha256=sha_file(folder/"matched_dose_meta.csv"),
      zero_path_audit_sha256=sha_file(folder/"zero_path_audit.csv"),
      main_meta_rows=len(dose_rows),matched_meta_rows=len(matched_rows),zero_audit_rows=len(zero_rows),
      elapsed_seconds=round(time.time()-started,3))
    dump_json(fold_manifest,fman)
    return dose_rows,matched_rows,zero_rows

def main():
    print("TORCH_THREADS",torch.get_num_threads(),torch.get_num_interop_threads(),flush=True)
    parser=argparse.ArgumentParser()
    parser.add_argument("--pilot-only",action="store_true")
    parser.add_argument("--fold-list",type=str,default="")
    parser.add_argument("--no-global",action="store_true")
    parser.add_argument("--synthetic-meta-only",action="store_true")
    args=parser.parse_args()
    if args.synthetic_meta_only:
        print("SYNTHETIC_META_PASS",synthetic_metadata_test(),flush=True)
        return
    ROOT.mkdir(parents=True,exist_ok=True);write_indices()
    audit=json.loads((INDEX/"direct_index_audit.json").read_text())
    check(audit.get("status")=="PASS" and audit.get("no_outer_test") is True,"Direct index audit")
    whitelist=INDEX/"calibration_whitelist.csv"
    check(sha_file(whitelist)==audit["whitelist_sha256"],"Whitelist SHA")
    white={}
    for r in read_csv(whitelist):
        check(r["uid"] not in white,"Duplicate whitelist UID")
        white[r["uid"]]=r
    xmap=np.load(SOURCE,mmap_mode="r",allow_pickle=False)
    check(xmap.shape[1:]==(22,1001) and xmap.dtype==np.float64,"Source mmap shape")
    adapters=make_adapters()
    if args.pilot_only:
        folds=[(1,666)]
    elif args.fold_list:
        folds=[tuple(map(int,x.split(":"))) for x in args.fold_list.split(",") if x]
    else:
        folds=[(s,k) for s in range(1,10) for k in (666,667,668)]
    all_rows=[];all_matched_rows=[];all_zero_rows=[]
    for subject,seed in folds:
        print("START_FOLD",subject,seed,flush=True)
        got=fold_build(subject,seed,white,xmap,adapters,args.pilot_only)
        main_rows,matched_fold_rows,zero_fold_rows=got
        all_rows.extend(main_rows);all_matched_rows.extend(matched_fold_rows);all_zero_rows.extend(zero_fold_rows)
        print("PASS_FOLD",subject,seed,"main",len(main_rows),"matched",len(matched_fold_rows),"zero",len(zero_fold_rows),flush=True)
    if args.no_global:
        print("WORKER_COMPLETE",len(folds),len(all_rows),len(all_matched_rows),len(all_zero_rows),flush=True)
        del xmap
        return
    # Rebuild a concise aggregate audit and status from completed fold manifests.
    completed=[]
    for subject in range(1,10):
        for seed in (666,667,668):
            p=ROOT/"folds"/("s%d_seed%d"%(subject,seed))/"fold_manifest.json"
            if p.is_file():completed.append(json.loads(p.read_text()))
    full=not args.pilot_only and len(completed)==27
    if not all_rows:
        for subject,seed in folds:
            fold_dir=ROOT/"folds"/("s%d_seed%d"%(subject,seed))
            all_rows.extend(read_csv(fold_dir/"dose_meta.csv"))
            all_matched_rows.extend(read_csv(fold_dir/"matched_dose_meta.csv"))
            all_zero_rows.extend(read_csv(fold_dir/"zero_path_audit.csv"))
    write_csv(ROOT/"dose_meta.csv",all_rows)
    write_csv(ROOT/"matched_dose_meta.csv",all_matched_rows)
    write_csv(ROOT/"zero_path_audit.csv",all_zero_rows)
    global_audit=dict(status="PASS" if (args.pilot_only and len(completed)==1) or full else "INCOMPLETE",
      torch_intraop_threads=torch.get_num_threads(),torch_interop_threads=torch.get_num_interop_threads(),
      name=NAME,scope="inner calibration only",pilot_only=args.pilot_only,completed_folds=len(completed),
      expected_folds=27,folds=[dict(subject=r["subject"],seed=r["seed"],status=r["status"],
          files_sha256=r["files_sha256"],dose_meta_sha256=r["dose_meta_sha256"],
          matched_dose_meta_sha256=r["matched_dose_meta_sha256"],zero_path_audit_sha256=r["zero_path_audit_sha256"])
          for r in completed],
      no_source_csv_opened=True,no_heldout_features_or_logits_read=True,no_model_forward=True,no_training=True,
      no_outer_test=True,source_whitelist_sha256=sha_file(whitelist),
      main_variant_count_per_trial=57,input_matched_count_per_trial=28,
      dose_meta_rows=len(all_rows),matched_dose_meta_rows=len(all_matched_rows),
      zero_path_audit_rows=len(all_zero_rows),external_root=str(ROOT))
    dump_json(ROOT/"input_manifest.json",global_audit)
    rdir=REPORTS_ROOT/NAME/"inputs";rdir.mkdir(parents=True,exist_ok=True)
    report=require_report_output(rdir/"report.md")
    report.write_text("# Formal intervention model inputs\n\n"
      "Scope is frozen calibration folds only. Main inputs contain one clean, 28 primary paired variants at nominal 10%%, and 28 weak variants at nominal 5%% defined as half of each realized primary strong dose. A/B primary source waveforms are shared across all six model pipelines. S primary waveforms use one per-trial k shared across six models and both directions to cap processed-input change at 20%%. The separate input-matched family has 28 variants per model and is not part of the same-waveform main family. Each fold contains clean training inputs for 29 trials, and clean/zero/main/matched validation inputs for 14 trials. Source and processed tensor hashes plus effective-dose metadata are stored externally.\n\n"
      "Pilot status: %d/27 folds. Full input generation status: %s. No model was trained or run, and no outer test data was used.\n"%(len(completed),"PASS" if full else "PILOT_ONLY_OR_INCOMPLETE"))
    if args.pilot_only:
        print("PILOT_COMPLETE",len(completed),len(all_rows),len(all_matched_rows),len(all_zero_rows),flush=True)
    else:
        print("ALL_COMPLETE",len(completed),len(all_rows),len(all_matched_rows),len(all_zero_rows),flush=True)
    del xmap
if __name__=="__main__":main()
