"""Independent audit of sealed fixed-split stability predictions."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS",
          "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import csv,json,hashlib
from pathlib import Path
import numpy as np
import torch
from experiments.bidir import fixed_fewshot as fixed
from experiments.bidir import wcc_five_arm_001 as old
from experiments.bidir import run_mi_discriminative_complementarity_001 as base
from experiments.bidir import run_wcc_global_controls_001 as glob
from experiments.storage import require_report_output
if torch.get_num_threads()!=1:torch.set_num_threads(1)
NAME="mi_fixed_split_stability_001_10seed_v1"
ROOT=Path("/data1/llx/BigSmallcollab/results/bidir")/NAME
REPORT=require_report_output(Path("results")/NAME/"audit"/"outputs.json")
MODELS=tuple(old.TEACHERS+old.STUDENTS)
def check(v,msg):
    if not v:raise ValueError(msg)
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""):h.update(b)
    return h.hexdigest()
def folder(s,t):return ROOT/"folds"/f"s{s}_trainseed{t}"
def main():
    done=read(ROOT/"completion.json")
    check(done["status"]=="PASS" and done["folds"]==90 and done["models"]==540,"global completion")
    pf=read(REPORT.parent/"preflight.json")
    check(pf["status"]=="PASS","preflight")
    pre={(r["subject"],r["model"]):r for r in pf["records"]}
    frozen=glob.load_frozen()
    n=0;vrows=0;numeric_arrays=0;reused=0;details=[];max_fusion_error=0.
    for s in range(1,10):
        signatures={m:[] for m in MODELS}
        for t in range(666,676):
            d=folder(s,t);fm=read(d/"fold.complete.json")
            check(fm["status"]=="PASS" and fm["split_seed"]==666 and
                  done["fold_markers"][f"s{s}_trainseed{t}"]==sha(d/"fold.complete.json"),"fold marker")
            gen=torch.Generator(device="cpu").manual_seed(t+int(frozen["protocol"]["shuffle_seed_offset"]))
            order=fixed.array_sha(torch.stack([torch.randperm(29,generator=gen) for _ in range(100)]).numpy())
            for m in MODELS:
                p=pre[(s,m)];meta=read(d/(m+".json"));marker=read(d/(m+".complete.json"))
                check(fm["models"][m]==sha(d/(m+".complete.json")),"model marker")
                check(marker=={n:sha(d/n) for n in (m+".npz",m+".json")},"model SHA")
                check(meta["status"]=="PASS" and meta["subject"]==s and meta["training_seed"]==t and
                      meta["split_seed"]==666 and meta["model"]==m and meta["no_outer_test"] and meta["no_source_csv"],"scope identity")
                check(meta["order_sha256"]==order,"actual shuffle order")
                for k in ("train_uid_sha256","val_uid_sha256","train_input_sha256","val_input_sha256"):
                    check(meta[k]==p[k],f"fixed {s} {t} {m} {k}")
                check(meta["reused_historical"]==(t==666),"reuse flag")
                with np.load(d/(m+".npz"),allow_pickle=False) as z:
                    arrays={k:z[k].copy() for k in z.files}
                check(len(arrays["train_y"])==29 and len(arrays["val_y"])==14 and
                      len(arrays["train_uids"])==29 and len(arrays["val_uids"])==14,"sample counts")
                check(fixed.uid_hash(arrays["train_uids"].astype(str).tolist())==meta["train_uid_sha256"] and
                      fixed.uid_hash(arrays["val_uids"].astype(str).tolist())==meta["val_uid_sha256"],"sample order hash")
                check(not set(arrays["train_uids"]) & set(arrays["val_uids"]),"split overlap")
                for k,v in arrays.items():
                    if v.dtype.kind not in "US":
                        check(np.isfinite(v).all() and fixed.array_sha(v)==meta["array_sha256"][k],"array "+k)
                        numeric_arrays+=1
                oldp=base.folder(s,666)
                with np.load(oldp/(m+".npz"),allow_pickle=False) as z:
                    for k in ("train_uids","val_uids","train_y","val_y"):
                        check(np.array_equal(arrays[k],z[k]),"historical sample identity "+k)
                    if t==666:
                        check(meta["source_npz_sha256"]==sha(oldp/(m+".npz")) and
                              meta["source_marker_sha256"]==sha(oldp/(m+".complete.json")),"reuse provenance")
                        for k,v in arrays.items():check(k in z.files and np.array_equal(v,z[k]),"reuse content "+k)
                        reused+=1
                expected_updates=100*((29+int(meta["optimizer"]["batch_size"])-1)//int(meta["optimizer"]["batch_size"]))
                check(meta["updates"]==expected_updates,"training update count")
                if m in old.STUDENTS:
                    alpha=float(old.entry(frozen,old.TEACHERS[0],m)["module"]["alpha"])
                    check(alpha==.5,"fusion weight")
                    for split,nrow in (("train",29),("val",14)):
                        main=arrays[split+"_main_logits"];aux=arrays[split+"_aux_logits"];fused=arrays[split+"_fused_logits"]
                        check(main.shape==aux.shape==fused.shape==(nrow,2),"score dimensions")
                        target=(1-alpha)*main+alpha*aux
                        if m=="adfcnn":
                            mx=target.max(axis=1,keepdims=True)
                            target=target-mx-np.log(np.exp(target-mx).sum(axis=1,keepdims=True))
                        err=float(np.max(np.abs(target-fused)));max_fusion_error=max(max_fusion_error,err)
                        check(err<2e-6,"fusion arithmetic")
                else:
                    check(arrays["val_main_logits"].shape==(14,2),"teacher score dimensions")
                stream_kind="historical"
                if t!=666:
                    rnd=meta["randomness"]
                    check(rnd["initial_model_sha256"]==meta["initial_model_sha256"],"RNG initialization identity")
                    stream_kind=rnd["source_protocol"]["implementation"]
                    if stream_kind=="legacy_pair_global_stream_v1":
                        batch=int(meta["optimizer"]["batch_size"])
                        check(batch==rnd["native_batch_size"],"legacy batch identity")
                        sizes=[min(batch,29-i) for i in range(0,29,batch)]*100
                        inc=rnd["counter_increments"]
                        check(all(str(n) in inc and len(inc[str(n)])==2 for n in sizes),"legacy counter coverage")
                        offset=int(rnd["initial_cuda_offset"])+sum(sum(inc[str(n)]) for n in sizes)
                        expected=fixed.digest(dict(offset=offset,steps=len(sizes)))
                        check(meta["stream_end"]==expected,"legacy final counter digest")
                        check(all(x["exact_logits"] for x in rnd["native_forward_parity"]),"legacy parity")
                    elif stream_kind=="model_isolated_streams_v1":
                        check("model_dropout_seed_offset" in rnd["source_protocol"],"isolated seed offset")
                    else:raise ValueError("unknown RNG implementation "+stream_kind)
                signatures[m].append((meta["initial_model_sha256"],meta.get("stream_end"),order,stream_kind))
                details.append(dict(subject=s,training_seed=t,model=m,split_seed=666,
                     train_uid_sha256=meta["train_uid_sha256"],val_uid_sha256=meta["val_uid_sha256"],
                     order_sha256=order,initial_model_sha256=meta["initial_model_sha256"],
                     reused_historical=t==666,status="PASS"))
                n+=1;vrows+=len(arrays["val_y"])
        for m,vals in signatures.items():
            check(len({x[0] for x in vals})==10,"initialization seed collision "+m)
            check(len({x[2] for x in vals})==10,"order seed collision "+m)
            isolated=[x for x in vals[1:] if x[3]=="model_isolated_streams_v1"]
            if isolated:
                check(len(isolated)==9 and len({str(x[1]) for x in isolated})==9,"isolated stream collision "+m)
        print("SUBJECT_PASS",s,flush=True)
    check(n==540 and vrows==7560 and reused==54,"final counts")
    REPORT.parent.mkdir(parents=True,exist_ok=True)
    with (REPORT.parent/"fold_model_audit.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(details[0]));w.writeheader();w.writerows(details)
    result=dict(status="PASS",models=n,validation_prediction_rows=vrows,folds=90,
       historical_reused=reused,new_training=n-reused,numeric_arrays_verified=numeric_arrays,
       max_equal_fusion_abs_error=max_fusion_error,all_fixed_split_and_input_hashes_match=True,
       all_training_orders_recomputed=True,all_initializations_distinct_within_model_subject=True,
       legacy_counter_digests_recomputed=True,isolated_streams_distinct=True,scope="calibration only",no_outer_test=True)
    REPORT.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)
if __name__=="__main__":main()
