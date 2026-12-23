"""Validate and register matched retained ERP native CE without retraining."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import fcntl
from pathlib import Path
import numpy as np,torch
from experiments.bidir import wcc_linear_grid_v4 as p
from experiments.bidir import wcc_head_controls as b
torch.set_num_threads(1)
if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
def main():
    m=p.read(b.mi.ROOT/"frozen.json"); x=p.read(b.erp.ROOT/"frozen.json")
    manifest=p.read(p.ROOT/"manifest.json"); ident=p.f.digest(manifest)
    check=p.check; f=p.f
    for d in ("BNCI2014008","Nakanishi2015"):
        for s in range(1,p.old.COUNTS[d]+1):
            for z in p.old.SEEDS:
                split=p.old.outer_split((d,s,z),m,x)
                g=torch.Generator().manual_seed(z+x["parameters"]["shuffle_seed_offset"])
                orders=[torch.randperm(len(split["y_cal"]),generator=g) for _ in range(100)]
                order_sha=f.array_sha(torch.stack(orders).numpy())
                for name in ("eegnet","adfcnn"):
                    cfg=manifest["entries"][d]["neurogpt"]["students"][name]
                    src=b.erp.run_folder(dict(dataset=d,subject=s,seed=z),name,"student_ce")
                    rec=p.read(src/"evaluation.json")
                    check(p.read(src/"completion.json")=={k:f.sha(src/k) for k in ("evaluation.json","predictions.npz")},"source completion")
                    check(all(rec["resolved_parameters"][k]==cfg[k] for k in ("optimizer","lr","weight_decay","batch_size")),"native optimizer")
                    check(rec["epochs"]==100 and rec["cpu_threads"]==rec["interop_threads"]==1 and rec["num_workers"]==0,"budget")
                    check(rec["environment"]["torch"]==str(torch.__version__) and not rec["environment"]["cudnn_allow_tf32"] and not rec["environment"]["matmul_allow_tf32"],"environment")
                    check(rec["split_identity"]["cal_uid_sha256"]==b.erp.digest(split["train"]) and rec["split_identity"]["test_uid_sha256"]==b.erp.digest(split["val"]),"split identity")
                    w=b.erp.class_weights(split["y_cal"],len(np.unique(split["y_cal"])),d=="BNCI2014008")
                    check(rec["split_identity"]["class_weights"]==(None if w is None else w.tolist()),"class weights")
                    start=b.build((d,s,z),m,x,split,name,len(np.unique(split["y_cal"])),torch.device("cpu"))
                    check(start[-1]["initial_model_sha256"]==rec["initial_model_sha256"],"initial weights")
                    with np.load(src/"predictions.npz",allow_pickle=False) as a:
                        check(a["uids"].astype(str).tolist()==split["val"] and np.array_equal(a["y"],split["y_test"]),"prediction UID")
                        ce=a["native_logits"].copy()
                        check(np.array_equal(ce,a["logits"]) and np.isfinite(ce).all(),"native logits")
                    ce_id=dict(identity=ident,dataset=d,subject=s,seed=z,student=name,initial=start[-1],
                               orders_sha=order_sha,train_sha=f.digest(split["train"]),test_sha=f.digest(split["val"]),config=cfg)
                    dest=p.ROOT/"ce"/d/f"s{s}_seed{z}"/name
                    dest.mkdir(parents=True,exist_ok=True)
                    with (dest/"lock").open("a") as lock:
                        fcntl.flock(lock,fcntl.LOCK_EX)
                        cp=dest/"ce.npz"; jp=dest/"identity.json"
                        if cp.exists():
                            check(p.read(jp)["identity"]==ce_id and p.read(jp)["sha"]==f.sha(cp),"existing cache identity")
                            with np.load(cp,allow_pickle=False) as a:check(np.array_equal(a["logits"],ce),"existing CE differs")
                            continue
                        tmp=dest/"ce.tmp.npz"; np.savez_compressed(tmp,logits=ce); tmp.replace(cp)
                        f.write_json(jp,dict(identity=ce_id,sha=f.sha(cp),trace=dict(source=str(src),verification="same split, preprocessing code, optimizer, seed streams, 100 epochs, initial hash and native logits")))
                    print("[REUSED]",d,s,z,name,flush=True)
    print("[AUDIT COMPLETE]",flush=True)
if __name__=="__main__":main()

