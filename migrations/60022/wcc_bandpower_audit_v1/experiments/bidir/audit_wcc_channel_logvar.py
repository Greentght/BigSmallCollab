#!/usr/bin/env python3
"""Independent S vs P dual-head and channel OOF audit."""
import argparse,csv,hashlib,json,time
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedKFold
from experiments.storage import require_report_output
DATA={"BNCI2014001":9,"BNCI2014001-4":9,"BNCI2014004":9,"BNCI2015001":12,"AlexMI":8}
PAIRS=[f"{b}_{s}" for b in ("mirepnet","cbramod","neurogpt") for s in ("ifnet","eegnet","adfcnn")]
ARMS="S"
ROOT=Path("/data1/llx/BigSmallcollab/results/bidir/wcc_channel_logvar_v1")
OLD=Path("/data1/llx/BigSmallcollab/results/bidir/wcc_csp_windows_v1")
def read(p): return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""): h.update(b)
 return h.hexdigest()
def csvwrite(p,rows,fields):
 with p.open("w",newline="",encoding="utf8") as f:
  w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(rows)
def score(y,p):
 p=np.asarray(p)
 if p.ndim==2:
  if not np.isfinite(p).all(): raise ValueError("nonfinite logits")
  p=p.argmax(1)
 if p.shape!=y.shape: raise ValueError("prediction shape")
 return 100*float(np.mean(p==y)),100*float(np.mean([np.mean(p[y==c]==c) for c in np.unique(y)]))
def checkfiles(p,arm):
 c=read(p/"completion.json")
 if c.get("arm")!=arm: raise ValueError("completion arm")
 for fn in ("evaluation.json","predictions.npz","resolved_identity.json","training.json"):
  if c.get("files",{}).get(fn)!=sha(p/fn): raise ValueError("completion hash "+fn)
 return c
def main():
 a=argparse.ArgumentParser();a.add_argument("--wait",action="store_true");a.add_argument("--partial",action="store_true");a.add_argument("--out",default="results/wcc_channel_logvar_v1/audit");z=a.parse_args()
 if z.wait:
  while True:
   n=sum(1 for p in ROOT.glob("runs/*/*/s*_seed*/S/completion.json"))
   print("S completion",n,"/1269",flush=True)
   if n>=1269:break
   time.sleep(90)
 out=require_report_output(Path(z.out)/"audit_status.json").parent;out.mkdir(parents=True,exist_ok=True)
 rows=[];issues=[];prov=[];weights=[];features=[];checked={};scored={};diag=[];guard_hits=0
 for pair in PAIRS:
  big,small=pair.split("_")
  for ds,n in DATA.items():
   for sub in range(n):
    for seed in (666,667,668):
     key=dict(dataset=ds,big=big,small=small,subject=sub,seed=seed,arm="S")
     base=Path("runs")/pair/ds/f"s{sub}_seed{seed}";p=ROOT/base/"S"
     if z.partial and not (p/"completion.json").exists():continue
     try:
      c=checkfiles(p,"S");i=read(p/"resolved_identity.json");ev=read(p/"evaluation.json");tr=read(p/"training.json")
      if i.get("experiment_arm")!="S" or i.get("feature_kind")!="physical_channel_logvar" or i.get("weight_recipe")!="P": raise ValueError("S recipe")
      pp=Path(i["matched_P_identity_path"])
      expected=Path("/data1/llx/BigSmallcollab/results/bidir/wcc_csp_strength_v1")/base/"P"/"resolved_identity.json"
      if pp!=expected or sha(pp)!=i["matched_P_identity_sha256"]:raise ValueError("P identity provenance")
      pi=read(pp);checkfiles(pp.parent,"P")
      for f in ("initial","parameters","preprocessing","protocol","epochs","train_uid_sha256","test_uid_sha256","source_manifest_sha256","teacher_target_sha256"):
       if i.get(f)!=pi.get(f):raise ValueError("P identity mismatch "+f)
      ci=i["csp_identity"];cp=Path(ci["path"]);meta=cp.with_suffix(".json");token=(str(cp),ci["sha256"],ci["metadata_sha256"])
      if token not in checked:
       if sha(cp)!=ci["sha256"] or sha(meta)!=ci["metadata_sha256"]:raise ValueError("feature hashes")
       m=read(meta)
       if m.get("feature_kind")!="physical_channel_logvar" or m.get("spatial_projection") is not False:raise ValueError("spatial projection")
       raw=m.get("raw_sha256"); script=m.get("source_script_sha256")
       if read(Path(m["historical_csp_path"]).with_suffix(".json"))["raw_sha256"]!=raw:raise ValueError("historical raw hash")
       hist=Path(m["historical_csp_path"])
       if sha(hist)!=m["historical_csp_sha256"]:raise ValueError("historical CSP source")
       with np.load(cp,allow_pickle=False) as v,np.load(hist,allow_pickle=False) as h:
        for f in ("uid","y","fold","window_perm","trial_perm"):
         if not np.array_equal(v[f],h[f]):raise ValueError("feature split "+f)
        if not np.isfinite(v["p_true"]).all():raise ValueError("nonfinite OOF")
        uid=v["uid"].astype(str); y=v["y"].astype(int); fold=v["fold"]
        if len(set(uid))!=len(uid) or len(np.unique(fold))!=3:raise ValueError("OOF identity")
       checked[token]=(uid,y,fold,m)
       features.append(dict(dataset=ds,subject=sub,seed=seed,feature_path=str(cp),sha256=ci["sha256"],metadata_sha256=ci["metadata_sha256"],raw_sha256=raw,source_script_sha256=script,feature_kind=m["feature_kind"],spatial_projection=m["spatial_projection"]))
      uid,fy,fold,m=checked[token]
      for fi,(train,held) in enumerate(StratifiedKFold(n_splits=3,shuffle=True,random_state=seed).split(uid,fy)):
       q=m["folds"][fi]
       uh=lambda ids:hashlib.sha256(json.dumps(list(uid[ids]),ensure_ascii=False).encode()).hexdigest()
       if q["fold"]!=fi or q["train_n"]!=len(train) or q["held_n"]!=len(held) or q["train_uid_sha256"]!=uh(train) or q["held_uid_sha256"]!=uh(held) or not np.all(fold[held]==fi) or np.intersect1d(uid[train],uid[held]).size:raise ValueError("OOF fold provenance")
      if m["bands_hz"]!=[[8,13],[13,30]] or m["source_script_sha256"]!=sha(Path("/data1/llx/BigSmallcollab/migrations/wcc_channel_logvar_v1/reproducibility/wcc_channel_logvar_oof_v1.py")):raise ValueError("feature builder identity")
      if ci["raw_sha256"]!=pi["csp_identity"]["raw_sha256"]:raise ValueError("raw identity")
      if token not in scored:
       with np.load(cp,allow_pickle=False) as v,np.load(Path(m["historical_csp_path"]),allow_pickle=False) as h:
        sp=v["p_true"]; ppv=h["p_true"]
        scored[token]=True
        diag.append(dict(dataset=ds,subject=sub,seed=seed,n=len(sp),S_mean_true=float(sp.mean()),P_mean_true=float(ppv.mean()),S_log_loss=float(-np.log(np.clip(sp,1e-15,1)).mean()),P_log_loss=float(-np.log(np.clip(ppv,1e-15,1)).mean()),S_true_squared_error=float(((1-sp)**2).mean()),P_true_squared_error=float(((1-ppv)**2).mean()),S_window_sd=float(sp.std(axis=1).mean()),P_window_sd=float(ppv.std(axis=1).mean())))
      with np.load(p/"predictions.npz",allow_pickle=False) as v,np.load(pp.parent/"predictions.npz",allow_pickle=False) as pv:
       u=v["uids"].astype(str);y=v["y"].astype(int)
       if not np.array_equal(u,pv["uids"].astype(str)) or not np.array_equal(y,pv["y"].astype(int)):raise ValueError("P test UID/labels")
       if np.intersect1d(uid,u).size:raise ValueError("feature/test leakage")
       ac,ba=score(y,v[small+"_folded"]);ma,mb=score(y,v[small]);aa,ab=score(y,v[small+"_aux"])
      rec=ev["models"][small]
      for obj,a,b in ((rec["folded"],ac,ba),(rec,ma,mb),(rec["aux"],aa,ab)):
       if abs(float(obj["accuracy"])-a)>1e-5 or abs(float(obj["balanced_accuracy"])-b)>1e-5:raise ValueError("metric mismatch")
      wa=tr["weight_audit"];g=tr.get("guard_precision_audit",{})
      if wa.get("passed") is not True or wa.get("checked_all_batches") is not True or wa.get("strength_alpha")!=2 or wa.get("correct_mass_fixed") is not True:raise ValueError("weight audit")
      lim=4e-6 if g.get("hits",0)>0 else 1e-6
      for field in ("max_total_mass_error","max_correct_mass_error","max_incorrect_mass_error"):
       if not 0<=float(wa[field])<=lim:raise ValueError("weight "+field)
      if g:
       if i["precision_guard"]!=4e-6 or g["guard"]!=4e-6 or g["max_float64_mass_error"]>1e-12 or g["max_float32_reference_error"]>4e-6:raise ValueError("guard")
       guard_hits+=g["hits"]
      rows.append(dict(**key,acc_pct=ac,ba_pct=ba,main_acc_pct=ma,main_ba_pct=mb,aux_acc_pct=aa,aux_ba_pct=ab))
      prov.append(dict(**key,feature_path=str(cp),feature_sha256=ci["sha256"],metadata_sha256=ci["metadata_sha256"],matched_P_identity_path=str(pp),matched_P_identity_sha256=sha(pp),teacher_target_sha256=json.dumps(i["teacher_target_sha256"]),train_uid_sha256=i["train_uid_sha256"],test_uid_sha256=i["test_uid_sha256"]))
      weights.append(dict(**key,weight_audit=json.dumps(wa),guard_precision_audit=json.dumps(g)))
     except Exception as e:issues.append(dict(**key,issue=f"{type(e).__name__}: {e}"))
 fields=["dataset","big","small","subject","seed","arm"]
 def save(name,data,cols):
  csvwrite(out/name,data,cols)
 save("fold_metrics.csv",rows,fields+["acc_pct","ba_pct","main_acc_pct","main_ba_pct","aux_acc_pct","aux_ba_pct"])
 save("issues.csv",issues,fields+["issue"])
 save("provenance.csv",prov,fields+["feature_path","feature_sha256","metadata_sha256","matched_P_identity_path","matched_P_identity_sha256","teacher_target_sha256","train_uid_sha256","test_uid_sha256"])
 save("weight_checks.csv",weights,fields+["weight_audit","guard_precision_audit"])
 save("oof_probability_diagnostics.csv",diag,["dataset","subject","seed","n","S_mean_true","P_mean_true","S_log_loss","P_log_loss","S_true_squared_error","P_true_squared_error","S_window_sd","P_window_sd"])
 save("feature_checks.csv",features,["dataset","subject","seed","feature_path","sha256","metadata_sha256","raw_sha256","source_script_sha256","feature_kind","spatial_projection"])
 status=dict(expected=1269,observed=len(rows),unique=len({tuple(r[k] for k in fields) for r in rows}),issues=len(issues),feature_splits=len(checked),guard_hits=guard_hits,complete=len(rows)==1269 and not issues)
 (out/"audit_status.json").write_text(json.dumps(status,indent=2));print(json.dumps(status),flush=True)
if __name__=="__main__":main()
