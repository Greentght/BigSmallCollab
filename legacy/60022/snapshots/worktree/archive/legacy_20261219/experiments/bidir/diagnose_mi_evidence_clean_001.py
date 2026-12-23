import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[k]="1"
import csv,json,hashlib
from pathlib import Path
import numpy as np
from experiments.storage import RESULTS_ROOT,require_report_output
base=RESULTS_ROOT/"bidir"
root=base/"mi_evidence_interventions_001_3seed_v1"
old=base/"mi_disagreement_eeg_001_3seed_v1/pairs.csv"
prev=base/"mi_discriminative_complementarity_001_3seed_v1/features/BNCI2014001"
report=require_report_output(Path("results/mi_evidence_interventions_001_3seed_v1/clean_logit_diagnosis.csv"))
models=("cbramod","mirepnet","neurogpt","ifnet","eegnet","adfcnn")
with old.open(newline="") as f: pairs=list(csv.DictReader(f))
by={}
for r in pairs:
 for model,prefix in ((r["teacher"],"t"),(r["student"],"s")):
  key=(int(r["subject"]),int(r["seed"]),model,r["uid"])
  value=np.array([float(r[prefix+"_logit_"+str(k)]) for k in range(2)])
  if key in by: assert np.array_equal(value,by[key])
  by[key]=value
rows=[]
for seed in (666,667,668):
 for subject in range(1,10):
  d=root/"runs/BNCI2014001"/f"s{subject}_seed{seed}"
  p=prev/f"s{subject}_seed{seed}"
  for model in models:
   kind="fused" if model in models[3:] else "main"
   with np.load(p/(model+".npz"),allow_pickle=False) as h, np.load(d/(model+".npz"),allow_pickle=False) as n:
    uid=n["val_uids"].astype(str); assert np.array_equal(uid,h["val_uids"].astype(str))
    hist=h["val_"+kind+"_logits"];clean=n["clean_"+kind+"_logits"];variant=n["val_"+kind+"_logits"][:,0]
    pair=np.stack([by[(subject,seed,model,u)] for u in uid])
    errors=[np.abs(hist-pair),np.abs(clean-hist),np.abs(clean-pair),np.abs(variant-clean),np.abs(variant-pair)]
    row=dict(subject=subject,seed=seed,model=model,history_vs_pair=float(errors[0].max()),
      clean_vs_history=float(errors[1].max()),clean_vs_pair=float(errors[2].max()),variant_vs_clean=float(errors[3].max()),
      variant_vs_pair=float(errors[4].max()),clean_pair_over_1e5=int((errors[2].max(axis=1)>1e-5).sum()),
      variant_pair_over_1e5=int((errors[4].max(axis=1)>1e-5).sum()),
      class_disagreements=int((clean.argmax(1)!=pair.argmax(1)).sum()),
      replay_vs_history_max=json.loads((d/(model+".json")).read_text())["clean_baseline_max_error"])
    rows.append(row)
report.parent.mkdir(parents=True,exist_ok=True)
with report.open("w",newline="") as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for m in models:
 rr=[r for r in rows if r["model"]==m]
 print(m,{k:max(r[k] for r in rr) for k in ("history_vs_pair","clean_vs_history","clean_vs_pair","variant_vs_clean","variant_vs_pair","replay_vs_history_max")},
   "bad_folds",sum(r["clean_pair_over_1e5"]>0 for r in rr),"class_diff",sum(r["class_disagreements"] for r in rr),flush=True)
