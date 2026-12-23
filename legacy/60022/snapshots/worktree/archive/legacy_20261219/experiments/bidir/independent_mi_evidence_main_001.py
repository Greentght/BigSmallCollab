"""Independent primary contrasts from sealed MI evidence logits and native patch."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS",
          "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[k]="1"
import csv,hashlib,json,math
from pathlib import Path
from collections import Counter
import numpy as np
from experiments.storage import RESULTS_ROOT,require_report_output
from experiments.bidir import mi_evidence_contrasts_001 as pre

ROOT=RESULTS_ROOT/"bidir/mi_evidence_interventions_001_3seed_v1"
OLD=RESULTS_ROOT/"bidir/mi_disagreement_eeg_001_3seed_v1/pairs.csv"
PATCH=ROOT/"patches/mirepnet_s2_seed666"
OUT=Path("results/mi_evidence_interventions_001_3seed_v1/independent_main")
TEACHERS=("cbramod","mirepnet","neurogpt")
STUDENTS=("ifnet","eegnet","adfcnn")
def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()
def ck(ok,msg):
    if not ok:raise ValueError(msg)
def js(p):return json.loads(Path(p).read_text())
def read(p):
    with Path(p).open(newline="",encoding="utf-8") as f:return list(csv.DictReader(f))
def write(name,rows):
    p=require_report_output(OUT/name);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def ci(v):
    mean=math.fsum(v)/len(v)
    sd=math.sqrt(math.fsum((x-mean)**2 for x in v)/(len(v)-1))
    half=pre.T975_DF8*sd/math.sqrt(len(v))
    return mean,mean-half,mean+half
def main():
    done=js(ROOT/"completion.json");patch=js(PATCH/"patch_manifest.json")
    ck(done["status"]=="PASS" and done["folds"]==27 and done["model_replays"]==162
       and done["no_outer_test"] and done["no_source_csv"],"Completion scope")
    ck(patch["status"]=="PASS" and patch["original_completion_sha256"]==sha(ROOT/"completion.json"),"Patch identity")
    for rel,digest in patch["files"].items():ck(sha(PATCH/rel)==digest,"Patch SHA "+rel)
    audit=js(require_report_output(OUT.parent/"clean_replay_audit.json"))
    ck(audit["status"]=="PASS" and audit["patch_manifest_sha256"]==sha(PATCH/"patch_manifest.json"),"Clean audit identity")
    ck(sha(OLD)=="028e22255a7b548fd257936809b2a7b5adf7461d3688f64f78e797cf562d3506","Pair SHA")
    old=read(OLD);index=read(ROOT/"inputs/main_variant_index.csv")
    ck(len(index)==57 and [int(r["array_index"]) for r in index]==list(range(57)),"Index axis")
    axis={(r["family"],float(r["nominal_dose"]),r["config_id"],r["side"]):int(r["array_index"]) for r in index[1:]}
    ck(len(axis)==56,"Duplicate variant axis")
    ds={}
    for seed in (666,667,668):
        for subject in range(1,10):
            base=ROOT/"runs/BNCI2014001"/f"s{subject}_seed{seed}"
            for model in TEACHERS+STUDENTS:
                d=PATCH/"runs/BNCI2014001/s2_seed666" if (subject,seed,model)==(2,666,"mirepnet") else base
                marker=js(d/(model+".complete.json"))
                for name,digest in marker.items():ck(sha(d/name)==digest,"Model SHA "+name)
                head="main" if model in TEACHERS else "fused"
                with np.load(d/(model+".npz"),allow_pickle=False) as z:
                    uids=z["val_uids"].astype(str);y=z["val_y"].astype(int)
                    train=z["train_"+head+"_logits"].astype(np.float64)
                    logits=z["val_"+head+"_logits"].astype(np.float64)
                    clean=z["clean_"+head+"_logits"]
                    zero=z["zero_"+head+"_logits"]
                    ck(len(uids)==14 and len(train)==29 and logits.shape==(14,57,2),"Logit axes")
                    ck(np.array_equal(clean,zero),"Zero identity")
                    sd=max(.1,float(np.std(train[:,1]-train[:,0],ddof=0)))
                    ck(np.isfinite(logits).all() and sd>0,"Finite logits")
                    margin=(logits[:,:,1]-logits[:,:,0]) * (2*y[:,None]-1) / sd
                    for i,uid in enumerate(uids):
                        key=(subject,seed,model,uid)
                        ck(key not in ds,"Duplicate model UID")
                        vals={}
                        for fam in pre.FAMILIES:
                            for dose in pre.DOSES:
                                configs=sorted({c for f,dose0,c,side in axis if f==fam and dose0==dose})
                                ck(len(configs)==(1 if fam in ("F","S") else 4),"Config count")
                                vals[fam,dose]=math.fsum(
                                  float(margin[i,axis[fam,dose,c,"B"]]-margin[i,axis[fam,dose,c,"A"]])
                                  for c in configs)/len(configs)
                        ds[key]=(int(y[i]),clean[i].astype(float),vals)
    rows=[]
    for r in old:
        subject,seed,y=int(r["subject"]),int(r["seed"]),int(r["true_label"])
        t=ds[subject,seed,r["teacher"],r["uid"]]
        s=ds[subject,seed,r["student"],r["uid"]]
        ck(t[0]==s[0]==y,"Pair labels")
        for vals,prefix in ((t,"t"),(s,"s")):
            ref=np.array([float(r[prefix+"_logit_0"]),float(r[prefix+"_logit_1"])])
            ck(np.max(np.abs(vals[1]-ref))<=1e-5 and vals[1].argmax()==ref.argmax(),"Clean pair parity")
        ident={k:r[k] for k in pre.OLD_COLUMNS}
        for fam in pre.FAMILIES:
            for dose in pre.DOSES:
                rows.append({**ident,"family":fam,"dose":str(dose),
                             "d_teacher":str(t[2][fam,dose]),"d_student":str(s[2][fam,dose])})
    prepared=pre.validate_inputs(old,rows)
    subjects,summary=pre.score(prepared)
    components=[]
    for fam in pre.FAMILIES:
        sr=[r for r in subjects if r["family"]==fam]
        sm=next(r for r in summary if r["family"]==fam)
        out=dict(family=fam,n_subjects=len(sr),eligible_layers=sum(r["eligible_layers"] for r in sr))
        for k in ("E_T","E_S","H"):
            mean,lo,hi=ci([r[k] for r in sr])
            out.update({k+"_mean":mean,k+"_ci95_low":lo,k+"_ci95_high":hi})
        ck(abs(out["H_mean"]-sm["mean_H"])<1e-12,"H consistency")
        out.update(signflip_p=sm["signflip_p"],holm_p=sm["holm_p"],
                   positive=sm["positive"],tie=sm["tie"],negative=sm["negative"])
        components.append(out)
    write("subject_effects.csv",subjects)
    write("primary_H_summary.csv",summary)
    write("components_and_H.csv",components)
    conf=dict(status="PASS",scope="BNCI2014001 inner only",primary_dose=.1,
      source_completion_sha256=sha(ROOT/"completion.json"),patch_manifest_sha256=sha(PATCH/"patch_manifest.json"),
      clean_audit_sha256=sha(require_report_output(OUT.parent/"clean_replay_audit.json")),
      source_pairs_sha256=sha(OLD),pre_registered_code_sha256=sha(Path(pre.__file__)),
      aggregation="D=M_B-M_A, average configurations then trials within eligible layer, layers within subject, subjects equally",
      inference="95% t df8, exact two-sided 512 sign flips including ties, Holm across five H",
      paired_rows=len(old),prepared_rows=len(rows),subject_rows=len(subjects),tests=5)
    p=require_report_output(OUT/"run_config.json");p.write_text(json.dumps(conf,indent=2)+"\n")
    print("INDEPENDENT_MAIN_PASS",json.dumps(components),flush=True)
if __name__=="__main__":main()
