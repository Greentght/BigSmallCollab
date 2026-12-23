"""Replay the frozen six CE/Temporal-CE models and score paired EEG inputs."""
from __future__ import annotations
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS",
          "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[k]="1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE","1")
import argparse,csv,hashlib,json,math,os as _os,shutil,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from collab.all45_nocam_vs_kd import ensemble_scores,take
from experiments.bidir import run_mi_discriminative_complementarity_001 as base
from experiments.bidir import wcc_five_arm_001 as old
from experiments.bidir import fixed_fewshot as fixed
from experiments.bidir import wcc_final_protocol as protocol
from experiments.bidir.run_wcc_final import receiver
from experiments.storage import RESULTS_ROOT,require_external_output

NAME="mi_evidence_interventions_001_3seed_v1"
ROOT=require_external_output(RESULTS_ROOT/"bidir"/NAME)
INPUT=Path("/data1/llx/BigSmallcollab/results/bidir")/NAME/"inputs"
INDEX=Path("/data1/llx/BigSmallcollab/results/bidir/mi_disagreement_eeg_001_3seed_v1/stable")
SOURCE=Path("/data1/llx/BNCI2014001/wide_fre_band/X.npy")
PREV=Path("/data1/llx/BigSmallcollab/results/bidir/mi_discriminative_complementarity_001_3seed_v1")
PAIRS=Path("/data1/llx/BigSmallcollab/results/bidir/mi_disagreement_eeg_001_3seed_v1/pairs.csv")
MODELS=old.TEACHERS+old.STUDENTS
THREADS=("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS")
def check(x,msg):
    if not x: raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""):h.update(b)
    return h.hexdigest()
def array_sha(a):
    a=np.ascontiguousarray(a);h=hashlib.sha256()
    h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()
def state_hash(m):
    h=hashlib.sha256()
    for n,v in sorted(m.state_dict().items()):
        a=v.detach().cpu().contiguous()
        h.update(n.encode());h.update(str(a.dtype).encode());h.update(str(tuple(a.shape)).encode());h.update(a.numpy().tobytes())
    return h.hexdigest()
def read_json(p):return json.loads(Path(p).read_text())
def read_csv(p):
    with Path(p).open(newline="") as f:return list(csv.DictReader(f))
def atomic_json(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+".partial")
    tmp.write_text(json.dumps(d,indent=2,ensure_ascii=False,sort_keys=True,allow_nan=False)+"\n");_os.replace(tmp,p)
def atomic_npz(p,**arrays):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+".partial")
    with tmp.open("wb") as f:np.savez_compressed(f,**arrays)
    _os.replace(tmp,p)
def write_rows(p,rows):
    if not rows:return
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+".partial")
    with tmp.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    _os.replace(tmp,p)
def cfg_threads():
    if torch.get_num_threads()!=1 or torch.get_num_interop_threads()!=1:
        raise RuntimeError("Torch threads must be initialized to 1/1 by the process environment")
def output_fold(subject,seed):return ROOT/"runs"/"BNCI2014001"/f"s{subject}_seed{seed}"
def input_fold(subject,seed):return INPUT/"folds"/f"s{subject}_seed{seed}"
def ready(subject,seed):
    d=input_fold(subject,seed)
    return (d/"fold_manifest.json").is_file() and all((d/(m+".npz")).is_file() for m in MODELS)
def validate_model_output(folder,model):
    p=Path(folder);mark=p/(model+".complete.json")
    if not mark.exists():return False
    hashes=read_json(mark)
    if hashes!={n:sha(p/n) for n in (model+".npz",model+".json")}:return False
    return read_json(p/(model+".json")).get("status")=="PASS"
def load_baseline_split(subject,seed,xmap,whitelist):
    d=PREV/"features"/"BNCI2014001"/f"s{subject}_seed{seed}"
    ref=read_json(Path("/data1/llx/BigSmallcollab/results/bidir/wcc_five_arm_001_9pair_3seed_v1/runs/BNCI2014001")/f"s{subject}_seed{seed}"/"cbramod"/"evaluation.json")
    base_arrays={};first=None
    for model in MODELS:
        p=d/(model+".npz")
        with np.load(p,allow_pickle=False) as z:
            a={k:z[k].copy() for k in ("train_uids","train_y","val_uids","val_y")}
        if first is None:first=a
        else:
            check(np.array_equal(a["train_uids"],first["train_uids"]) and
                  np.array_equal(a["val_uids"],first["val_uids"]) and
                  np.array_equal(a["train_y"],first["train_y"]) and
                  np.array_equal(a["val_y"],first["val_y"]),"Prior cross-model split mismatch")
        base_arrays[model]=a
    tu=first["train_uids"].astype(str).tolist();vu=first["val_uids"].astype(str).tolist()
    ty=first["train_y"].astype(np.int64);vy=first["val_y"].astype(np.int64)
    check(len(tu)==29 and len(vu)==14 and len(set(tu+vu))==43,"Prior UID sizes")
    check(tu==ref["train_uids"] and vu==ref["val_uids"],"Frozen UID order")
    check(fixed.uid_hash(tu)==ref["train_uid_sha256"] and fixed.uid_hash(vu)==ref["val_uid_sha256"],"Frozen split UID SHA")
    records={u:whitelist[u] for u in tu+vu}
    tr=[];va=[]
    for u in tu+vu:
        r=records[u];raw=np.array(xmap[int(r["array_row"]),:,:1001],copy=True)
        check(raw.shape==(22,1001) and np.isfinite(raw).all() and array_sha(raw)==r["waveform_sha256"],
              "Calibration source waveform identity")
        (tr if u in set(tu) else va).append(raw[:,:1000])
    split=dict(x_cal_raw=np.stack(tr),y_cal=ty.copy(),x_test_raw=np.stack(va),y_test=vy.copy())
    inputs=dict(split=split,train_uids=tu,val_uids=vu,
       train_uid_sha256=fixed.uid_hash(tu),val_uid_sha256=fixed.uid_hash(vu),
       calibration_uid_sha256=fixed.uid_hash([*tu,*vu]),source_manifest_sha256=ref["source_manifest_sha256"])
    return inputs,base_arrays,records

def load_inputs(subject,seed):
    d=input_fold(subject,seed);fm=read_json(d/"fold_manifest.json")
    check(fm.get("status")=="PASS" and fm.get("subject")==subject and fm.get("seed")==seed,"Input fold manifest identity")
    files={}
    for model in MODELS:
        p=d/(model+".npz");check(sha(p)==fm["files_sha256"][model],"Input tensor file hash")
        with np.load(p,allow_pickle=False) as z:
            keys=("train_uids","train_y","train_clean","val_uids","val_y","val_clean","val_zero",
                  "val_main_inputs","val_input_matched_inputs","val_main_effective_ratio","val_input_matched_effective_ratio")
            a={k:z[k].copy() for k in keys}
        check(len(a["train_uids"])==29 and len(a["val_uids"])==14 and a["val_main_inputs"].shape[:2]==(14,57)
              and a["val_input_matched_inputs"].shape[:2]==(14,28),"Input tensor schema")
        check(array_sha(a["val_zero"])==array_sha(a["val_clean"]),"Zero-dose processed tensor differs from clean")
        check(hashlib.sha256("\n".join(a["train_uids"].astype(str)).encode()).hexdigest()==fm["train_uids_sha256"] and
              hashlib.sha256("\n".join(a["val_uids"].astype(str)).encode()).hexdigest()==fm["val_uids_sha256"],"Input UID order differs from model split")
        files[model]=a
    main_index=read_csv(INPUT/"main_variant_index.csv")
    match_index=read_csv(INPUT/"matched_variant_index.csv")
    check(len(main_index)==57 and len(match_index)==28,"Variant index sizes")
    check(main_index[0]["family"]=="clean","Clean index")
    for filename,key in (("dose_meta.csv","dose_meta_sha256"),("matched_dose_meta.csv","matched_dose_meta_sha256"),("zero_path_audit.csv","zero_path_audit_sha256")):
        check(sha(d/filename)==fm[key],"Dose metadata hash "+filename)
    dose=read_csv(d/"dose_meta.csv")+read_csv(d/"matched_dose_meta.csv")
    return fm,files,main_index,match_index,dose

def build_direct_fold(subject,seed):
    ix={r["uid"]:r for r in read_csv(INDEX/"calibration_whitelist.csv")}
    direct_audit=read_json(INDEX/"direct_index_audit.json")
    check(direct_audit["status"]=="PASS" and direct_audit["no_outer_test"] and
          sha(INDEX/"calibration_whitelist.csv")==direct_audit["whitelist_sha256"],"Calibration whitelist audit")
    xmap=np.load(SOURCE,mmap_mode="r",allow_pickle=False)
    check(xmap.shape[1:]==(22,1001) and xmap.dtype==np.float64,"Broadband source shape")
    return load_baseline_split(subject,seed,xmap,ix)

def extract_replay(subject,seed,arch,inputs,orders,order_sha,frozen,device):
    holder={};original=base.extract
    tap_calls=0
    def tap(adapter,net,model,x,y,uids,batch,device,head=None,alpha=None):
        nonlocal tap_calls
        holder["adapter"]=adapter;holder["net"]=net
        holder["input_"+("train" if tap_calls==0 else "val")]=x.detach().cpu().numpy().copy()
        tap_calls+=1
        holder["head_state"]={k:v.detach().cpu().clone() for k,v in head.state_dict().items()} if head is not None else None
        holder["head_params"]=(alpha,head) if head is not None else None
        return original(adapter,net,model,x,y,uids,batch,device,head,alpha)
    base.extract=tap
    try:
        if arch in old.TEACHERS:
            arrays,rec=base.teacher(frozen,arch,subject,seed,inputs,orders,order_sha,device)
        else:
            arrays,rec=base.student(frozen,arch,subject,seed,inputs,orders,order_sha,device)
    finally:
        base.extract=original
    return arrays,rec,holder

def make_live_head(frozen,arch,subject,seed,holder,net):
    mod=old.entry(frozen,old.TEACHERS[0],arch)["module"]
    hs=seed+int(frozen["protocol"]["model_seed_offsets"][arch])+int(mod["head_seed_offset"])
    head=receiver(net,arch,"cam",2,hs,input_samples=int(holder["input_train"].shape[-1]),
                  target_steps=int(mod["target_steps"])).to(next(net.parameters()).device)
    head.load_state_dict(holder["head_state"],strict=True);head.eval()
    return head,float(mod["alpha"])

def eval_inputs(adapter,net,arch,values,batch,device,head=None,alpha=None):
    net.eval()
    if head is not None:head.eval()
    mains=[];auxs=[];fuseds=[]
    with torch.no_grad():
        shape=values.shape[:2] if values.shape[1] in (57,28) else values.shape[:1]
        flat=values.reshape((-1,)+values.shape[len(shape):])
        tensor=torch.as_tensor(flat,dtype=torch.float32,device=device)
        for chunk in tensor.split(batch):
            main=adapter.forward(net,chunk)[1]
            mains.append(main.detach().cpu().numpy())
            if head is not None:
                aux,_=take(head,len(chunk));fused=ensemble_scores(main,aux,arch,float(alpha))
                auxs.append(aux.detach().cpu().numpy());fuseds.append(fused.detach().cpu().numpy())
    result={"main":np.concatenate(mains).reshape(shape+(-1,))}
    if head is not None:result.update(aux=np.concatenate(auxs).reshape(shape+(-1,)),fused=np.concatenate(fuseds).reshape(shape+(-1,)))
    return result

def file_hashes(d,names):
    return {name:sha(Path(d)/name) for name in names}

def run_fold(subject,seed,gpu):
    cfg_threads();torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    check(ready(subject,seed),"Input fold not ready")
    device=torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    check(torch.__version__=="2.1.0+cu118" and os.getpriority(os.PRIO_PROCESS,0)>=10,"Retained CUDA environment/nice mismatch")
    inputs,prior,records=build_direct_fold(subject,seed)
    check(hashlib.sha256("\n".join(inputs["train_uids"]).encode()).hexdigest()==read_json(input_fold(subject,seed)/"fold_manifest.json")["train_uids_sha256"] and
          hashlib.sha256("\n".join(inputs["val_uids"]).encode()).hexdigest()==read_json(input_fold(subject,seed)/"fold_manifest.json")["val_uids_sha256"],"Fold input UID SHA")
    fm,caches,main_index,match_index,dose_meta=load_inputs(subject,seed)
    check([m for m in MODELS]==list(fm["models"]),"Model order")
    frozen=base.glob.load_frozen()
    orders,order_sha=old.make_orders(inputs,seed,frozen,device)
    out=output_fold(subject,seed);out.mkdir(parents=True,exist_ok=True)
    completed=[]
    for arch in MODELS:
        if validate_model_output(out,arch):
            completed.append(arch);continue
        arrays,rec,holder=extract_replay(subject,seed,arch,inputs,orders,order_sha,frozen,device)
        cache=caches[arch];prior_npz=PREV/"features"/"BNCI2014001"/f"s{subject}_seed{seed}"/(arch+".npz")
        with np.load(prior_npz,allow_pickle=False) as z:
            replay_checks=[("train_main_logits",arrays["train_main_logits"]),("val_main_logits",arrays["val_main_logits"])]
            if arch in old.STUDENTS:
                replay_checks.extend((("train_aux_logits",arrays["train_aux_logits"]),
                                     ("train_fused_logits",arrays["train_fused_logits"]),
                                     ("val_aux_logits",arrays["val_aux_logits"]),
                                     ("val_fused_logits",arrays["val_fused_logits"])))
            baseline_errors=[]
            for key,got in replay_checks:
                old_scores=z[key]
                err=float(np.max(np.abs(got-old_scores)))
                check(err<=1e-5 and np.array_equal(got.argmax(1),old_scores.argmax(1)),
                      f"Clean replay baseline mismatch {arch}/{key}: {err}")
                baseline_errors.append(err)
            baseline_max_error=max(baseline_errors)
        train_input_err=float(np.max(np.abs(holder["input_train"]-cache["train_clean"])))
        input_err=float(np.max(np.abs(holder["input_val"]-cache["val_clean"])))
        train_rel=float(np.linalg.norm((holder["input_train"]-cache["train_clean"]).ravel())/max(float(np.linalg.norm(cache["train_clean"].ravel())),1e-30))
        val_rel=float(np.linalg.norm((holder["input_val"]-cache["val_clean"]).ravel())/max(float(np.linalg.norm(cache["val_clean"].ravel())),1e-30))
        check(np.allclose(holder["input_train"],cache["train_clean"],atol=1e-5,rtol=1e-5)
              and np.allclose(holder["input_val"],cache["val_clean"],atol=1e-5,rtol=1e-5)
              and max(train_rel,val_rel)<=1e-5,
              f"Native preprocessing clean input mismatch {arch}: maxabs={train_input_err}/{input_err}, relative_l2={train_rel}/{val_rel}")
        batch_cfg=rec["optimizer"]["batch_size"]
        head=alpha=None
        if arch in old.STUDENTS:head,alpha=make_live_head(frozen,arch,subject,seed,holder,holder["net"])
        state_sha_before_eval=state_hash(holder["net"])
        head_sha_before_eval=state_hash(head) if head is not None else None
        main=eval_inputs(holder["adapter"],holder["net"],arch,cache["val_main_inputs"],batch_cfg,device,head,alpha)
        zero=eval_inputs(holder["adapter"],holder["net"],arch,cache["val_zero"],batch_cfg,device,head,alpha)
        clean=eval_inputs(holder["adapter"],holder["net"],arch,cache["val_clean"],batch_cfg,device,head,alpha)
        check(np.max(np.abs(zero["main"]-clean["main"]))==0,"Zero main logits differ from clean")
        if head is not None:
            check(np.max(np.abs(zero["aux"]-clean["aux"]))==0 and np.max(np.abs(zero["fused"]-clean["fused"]))==0,
                  "Zero auxiliary/fused logits differ from clean")
        check(np.max(np.abs(main["main"][:,0]-clean["main"]))<=1e-5 and
              np.array_equal(main["main"][:,0].argmax(-1),clean["main"].argmax(-1)),"Main config clean index differs")
        if head is not None:
            for k in ("aux","fused"):
                check(np.max(np.abs(main[k][:,0]-clean[k]))<=1e-5 and
                      np.array_equal(main[k][:,0].argmax(-1),clean[k].argmax(-1)),"Student clean main tensor differs "+k)
        matched=eval_inputs(holder["adapter"],holder["net"],arch,cache["val_input_matched_inputs"],batch_cfg,device,head,alpha)
        train_logits={k:arrays["train_"+k+"_logits"] for k in ("main",)}
        if head is not None:
            train_logits.update(aux=arrays["train_aux_logits"],fused=arrays["train_fused_logits"])
        train_margin=(train_logits["fused"] if head is not None else train_logits["main"])[:,1]-(train_logits["fused"] if head is not None else train_logits["main"])[:,0]
        raw_sd=float(train_margin.std(ddof=0));sd=max(.1,raw_sd);floor=bool(raw_sd<.1)
        main_margin=(train_logits["main"][:,1]-train_logits["main"][:,0])
        raw_main_sd=float(main_margin.std(ddof=0));main_sd=max(.1,raw_main_sd)
        state_sha=state_hash(holder["net"])
        head_state_sha=state_hash(head) if head is not None else None
        check(state_sha==state_sha_before_eval and head_state_sha==head_sha_before_eval,"Model state changed during frozen evaluation")
        arrays_out=dict(train_uids=np.asarray(inputs["train_uids"],dtype=str),train_y=inputs["split"]["y_cal"],
          val_uids=np.asarray(inputs["val_uids"],dtype=str),val_y=inputs["split"]["y_test"],
          train_main_logits=train_logits["main"],val_main_logits=main["main"],zero_main_logits=zero["main"],
          clean_main_logits=clean["main"],matched_main_logits=matched["main"],main_scale_sd=np.asarray(main_sd),
          scale_sd=np.asarray(sd),raw_main_sd=np.asarray(raw_main_sd),raw_scale_sd=np.asarray(raw_sd),
          scale_floor_triggered=np.asarray(floor),main_scale_floor_triggered=np.asarray(raw_main_sd<.1))
        if head is not None:
            arrays_out.update(train_aux_logits=train_logits["aux"],train_fused_logits=train_logits["fused"],
              val_aux_logits=main["aux"],val_fused_logits=main["fused"],
              zero_aux_logits=zero["aux"],zero_fused_logits=zero["fused"],
              clean_aux_logits=clean["aux"],clean_fused_logits=clean["fused"],
              matched_aux_logits=matched["aux"],matched_fused_logits=matched["fused"])
        p=out/(arch+".npz");atomic_npz(p,**arrays_out)
        detail=dict(status="PASS",subject=subject,seed=seed,model=arch,kind=rec["kind"],
          scope="BNCI2014001 inner train29/validation14 only",train_uid_sha256=inputs["train_uid_sha256"],
          val_uid_sha256=inputs["val_uid_sha256"],input_manifest_sha256=sha(input_fold(subject,seed)/"fold_manifest.json"),
          input_model_sha256=sha(input_fold(subject,seed)/(arch+".npz")),
          final_model_state_sha256=state_sha,initial_model_sha256=rec["initial_model_sha256"],
          optimizer=rec["optimizer"],updates=rec["updates"],order_sha256=order_sha,
          clean_baseline_max_error=baseline_max_error,clean_preprocessed_max_error=input_err,
          clean_train_preprocessed_max_error=train_input_err,clean_train_preprocessed_relative_l2=train_rel,
          clean_val_preprocessed_relative_l2=val_rel,preprocessing_float_atol=1e-5,preprocessing_float_rtol=1e-5,
          preprocessing_relative_l2_limit=1e-5,zero_exact_logits=True,
          clean_variant_max_logit_error=float(np.max(np.abs(main["main"][:,0]-clean["main"]))),
          train_scale_sd=raw_sd,train_scale_sd_used=sd,train_scale_floor_triggered=floor,
          main_train_scale_sd=raw_main_sd,main_train_scale_sd_used=main_sd,
          head_state_sha256=head_state_sha,state_unchanged_after_eval=True,arrays={k:dict(shape=list(v.shape),dtype=str(v.dtype),sha256=array_sha(v))
            for k,v in arrays_out.items() if np.asarray(v).dtype.kind not in "US"})
        atomic_json(out/(arch+".json"),detail)
        atomic_json(out/(arch+".complete.json"),file_hashes(out,[arch+".npz",arch+".json"]))
        completed.append(arch)
        if head is not None:head.close()
        net=holder["net"];del net,head,arrays,holder,main,zero,clean,matched,train_logits,arrays_out
        torch.cuda.empty_cache()
    check(set(completed)==set(MODELS),"Incomplete model identities")
    write_fold_long(subject,seed,inputs,caches,main_index,match_index,dose_meta,records)
    outputs=["predictions_long.csv","matched_predictions_long.csv","train_logits.csv","pair_metadata.csv"]
    audit=dict(status="PASS",subject=subject,seed=seed,no_outer_test=True,no_source_csv=True,
      source_whitelist_sha256=read_json(INDEX/"direct_index_audit.json")["whitelist_sha256"],
      original_wave_hashes_verified=len(records),train_uids=len(inputs["train_uids"]),val_uids=len(inputs["val_uids"]),
      models=MODELS,model_count=len(MODELS),all_clean_logits_match_within_1e_5=True,zero_dose_logits_bitwise_equal=True,
      max_main_clean_config_error=max(read_json(out/(m+".json"))["clean_variant_max_logit_error"] for m in MODELS),
      complete_models=len(completed),outputs={n:sha(out/n) for n in outputs})
    atomic_json(out/"fold_audit.json",audit)
    atomic_json(out/"fold.complete.json",{"audit_sha256":sha(out/"fold_audit.json"),
                                           "model_markers":{m:sha(out/(m+".complete.json")) for m in MODELS}})
    print("PASS_FOLD",subject,seed,json.dumps(audit,ensure_ascii=False),flush=True)

def write_fold_long(subject,seed,inputs,caches,main_index,match_index,dose_meta,records):
    out=output_fold(subject,seed);rows=[];matched_rows=[];train_rows=[]
    record_by_uid=records
    dose_meta={(r["model"],r["uid_sha256"],r["family"],r["config_id"],float(r["dose"]),r["side"]):r for r in dose_meta}
    for model in MODELS:
        with np.load(out/(model+".npz"),allow_pickle=False) as z:
            train_y=z["train_y"];val_y=z["val_y"];train_uids=z["train_uids"].astype(str);val_uids=z["val_uids"].astype(str)
            trmain=z["train_main_logits"];vmain=z["val_main_logits"];vzero=z["zero_main_logits"];vclean=z["clean_main_logits"]
            student=model in old.STUDENTS
            traux=z["train_aux_logits"] if student else None;trfused=z["train_fused_logits"] if student else None
            vaux=z["val_aux_logits"] if student else None;vfused=z["val_fused_logits"] if student else None
            zaux=z["zero_aux_logits"] if student else None;zfused=z["zero_fused_logits"] if student else None
            caux=z["clean_aux_logits"] if student else None;cfused=z["clean_fused_logits"] if student else None
            mmain=z["matched_main_logits"];maux=z["matched_aux_logits"] if student else None;mfused=z["matched_fused_logits"] if student else None
            sd=float(z["scale_sd"]);mainsd=float(z["main_scale_sd"])
            floor=int(bool(z["scale_floor_triggered"]));mainfloor=int(bool(z["main_scale_floor_triggered"]))
        for j,u in enumerate(train_uids):
            y=int(train_y[j]);meta=record_by_uid[u]
            row=dict(subject=subject,seed=seed,model=model,uid=u,true_label=y,source_waveform_sha256=meta["waveform_sha256"],
              config_id="train_clean",family="train_clean",variant=0,dose=0.0,side="clean",source_actual_r=0.0,effective_input_r=0.0)
            add_logits(row,trmain[j],None if traux is None else traux[j],None if trfused is None else trfused[j],model)
            row.update(scale_sd=sd,main_scale_sd=mainsd,
                     scale_floor_triggered=floor,
                     main_scale_floor_triggered=mainfloor)
            train_rows.append(row)
        for j,u in enumerate(val_uids):
            y=int(val_y[j]);meta=record_by_uid[u]
            for config_id, family, variant, dose, side, actual, eff, arr in (
                ("clean","clean",0,0.0,"clean",0.,0.,vclean),
                ("zero","zero",0,0.0,"zero",0.,0.,vzero)):
                row=dict(subject=subject,seed=seed,model=model,uid=u,true_label=y,source_waveform_sha256=meta["waveform_sha256"],
                  config_id=config_id,family=family,variant=variant,dose=dose,side=side,source_actual_r=actual,effective_input_r=eff)
                add_logits(row,arr[j],None if caux is None else (zaux if config_id=="zero" else caux)[j],
                           None if cfused is None else (zfused if config_id=="zero" else cfused)[j],model)
                row.update(scale_sd=sd,main_scale_sd=mainsd,scale_floor_triggered=floor,main_scale_floor_triggered=mainfloor)
                rows.append(row)
            for k,ir in enumerate(main_index[1:],start=1):
                family=ir["family"];variant=ir["config_id"]
                side=ir["side"];dose=float(ir["nominal_dose"])
                m=dose_meta_lookup(dose_meta,model,u,family,variant,dose,side)
                row=dict(subject=subject,seed=seed,model=model,uid=u,true_label=y,source_waveform_sha256=meta["waveform_sha256"],
                  config_id=m["config_id"],family=family,variant=variant,dose=dose,side=side,
                  source_actual_r=float(m["source_actual_r"]),effective_input_r=float(m["effective_input_r"]))
                add_logits(row,vmain[j,k],None if vaux is None else vaux[j,k],None if vfused is None else vfused[j,k],model)
                row.update(scale_sd=sd,main_scale_sd=mainsd,scale_floor_triggered=floor,main_scale_floor_triggered=mainfloor)
                rows.append(row)
            for k,ir in enumerate(match_index):
                family=ir["family"];variant=ir["config_id"];side=ir["side"]
                dose=float(ir["nominal_dose"])
                m=dose_meta_lookup(dose_meta,model,u,family,variant,dose,side)
                row=dict(subject=subject,seed=seed,model=model,uid=u,true_label=y,source_waveform_sha256=meta["waveform_sha256"],
                  config_id=m["config_id"],family=family,variant=variant,dose=dose,side=side,
                  source_actual_r=float(m["source_actual_r"]),effective_input_r=float(m["effective_input_r"]))
                add_logits(row,mmain[j,k],None if maux is None else maux[j,k],None if mfused is None else mfused[j,k],model)
                row.update(scale_sd=sd,main_scale_sd=mainsd,scale_floor_triggered=floor,main_scale_floor_triggered=mainfloor)
                matched_rows.append(row)
    write_rows(out/"predictions_long.csv",rows)
    write_rows(out/"matched_predictions_long.csv",matched_rows)
    write_rows(out/"train_logits.csv",train_rows)
    pair_rows=[r for r in read_csv(PAIRS) if int(r["subject"])==subject and int(r["seed"])==seed]
    check(len(pair_rows)==14*len(old.TEACHERS)*len(old.STUDENTS),"Frozen pair metadata fold size")
    write_rows(out/"pair_metadata.csv",pair_rows)

def add_logits(row,main,aux,fused,model):
    if model in old.TEACHERS:row.update(native_logit_0=float(main[0]),native_logit_1=float(main[1]))
    else:row.update(native_logit_0="",native_logit_1="")
    row.update(main_logit_0=float(main[0]),main_logit_1=float(main[1]))
    if aux is None:row.update(aux_logit_0="",aux_logit_1="",fused_logit_0="",fused_logit_1="")
    else:row.update(aux_logit_0=float(aux[0]),aux_logit_1=float(aux[1]),fused_logit_0=float(fused[0]),fused_logit_1=float(fused[1]))

def dose_meta_lookup(rows,model,uid,family,variant,dose,side):
    return rows[(model,hashlib.sha256(uid.encode()).hexdigest(),family,variant,float(dose),side)]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--subject",type=int,choices=range(1,10),required=True)
    parser.add_argument("--seed",type=int,choices=(666,667,668),required=True)
    parser.add_argument("--gpu",type=int,required=True)
    args=parser.parse_args()
    run_fold(args.subject,args.seed,args.gpu)
if __name__=="__main__":main()
