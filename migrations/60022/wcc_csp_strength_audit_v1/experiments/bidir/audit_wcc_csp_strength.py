#!/usr/bin/env python3
"""Independent N-R audit of completed dual-head runs."""
import argparse,csv,hashlib,json,time
from pathlib import Path
import numpy as np
from experiments.storage import require_report_output
DATA={"BNCI2014001":9,"BNCI2014001-4":9,"BNCI2014004":9,"BNCI2015001":12,"AlexMI":8}
PAIRS=[f"{b}_{s}" for b in ("mirepnet","cbramod","neurogpt") for s in ("ifnet","eegnet","adfcnn")]
ARMS="NOPQR"
ROOT=Path("/data1/llx/BigSmallcollab/results/bidir/wcc_csp_strength_v1")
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
 a=argparse.ArgumentParser();a.add_argument("--wait",action="store_true");a.add_argument("--partial",action="store_true");a.add_argument("--out",default="results/wcc_csp_strength_v1/audit_v2");z=a.parse_args()
 if z.wait:
  while True:
   n=sum(1 for p in ROOT.glob("runs/*/*/s*_seed*/*/completion.json"))
   print("completion",n,"/6345",flush=True)
   if n>=6345:break
   time.sleep(90)
 out=require_report_output(Path(z.out)/"audit_status.json").parent
 out.mkdir(parents=True,exist_ok=True)
 rows=[];issues=[];provenance=[];weights=[]; verified=set()
 for pair in PAIRS:
  big,small=pair.split("_")
  for ds,count in DATA.items():
   for sub in range(count):
    for seed in (666,667,668):
     key=dict(dataset=ds,big=big,small=small,subject=sub,seed=seed)
     base=Path("runs")/pair/ds/f"s{sub}_seed{seed}"
     if z.partial and not (ROOT/base).exists(): continue
     try:
      dp=OLD/base/"D";checkfiles(dp,"D");di=read(dp/"resolved_identity.json")
      with np.load(dp/"predictions.npz",allow_pickle=False) as v: du=v["uids"].astype(str);dy=v["y"].astype(int)
     except Exception as e:
      issues.append(dict(**key,arm="D",issue=str(e)));continue
     for arm in ARMS:
      p=ROOT/base/arm
      try:
       c=checkfiles(p,arm);i=read(p/"resolved_identity.json");ev=read(p/"evaluation.json");tr=read(p/"training.json")
       if i.get("experiment_arm")!=arm or i.get("epochs")!=100: raise ValueError("resolved arm/epochs")
       alpha={"N":2,"O":1,"P":2,"Q":4,"R":2}[arm]
       if i.get("strength_alpha")!=alpha or i.get("strength_recipe")!=("direct_D" if arm=="N" else "C_mass_fixed_correct_redistribution"): raise ValueError("strength recipe mismatch")
       if c.get("job")!=ev.get("job"): raise ValueError("job envelope mismatch")
       for field,value in (("pair",pair),("dataset",ds),("subject",sub),("seed",seed)):
        if c.get("job",{}).get(field)!=value: raise ValueError("job "+field)
       ci=i.get("csp_identity",{}); cp=Path(ci.get("path",""))
       ck=(str(cp),ci.get("sha256"),ci.get("metadata_sha256"))
       if ck not in verified:
        if sha(cp)!=ci.get("sha256") or sha(cp.with_suffix(".json"))!=ci.get("metadata_sha256"): raise ValueError("CSP hash")
        with np.load(cp,allow_pickle=False) as zz:
         if np.intersect1d(zz["uid"].astype(str),du).size: raise ValueError("CSP test overlap")
        verified.add(ck)
       ta=i.get("teacher_replay_audit",{}); tp=Path(ta.get("path",""))
       tk=(str(tp),ta.get("sha256"))
       if tk not in verified:
        if sha(tp)!=ta.get("sha256"): raise ValueError("teacher replay hash")
        verified.add(tk)
       for f in ("initial","parameters","preprocessing","protocol","epochs","train_uid_sha256","test_uid_sha256","source_manifest_sha256","csp_identity","teacher_target_sha256"):
        if i.get(f)!=di.get(f): raise ValueError("D identity mismatch "+f)
       with np.load(p/"predictions.npz",allow_pickle=False) as v:
        u=v["uids"].astype(str);y=v["y"].astype(int)
        if not np.array_equal(u,du) or not np.array_equal(y,dy): raise ValueError("test UID/label mismatch")
        ac,ba=score(y,v[small+"_folded"]);ma,mb=score(y,v[small]);aa,ab=score(y,v[small+"_aux"])
       rec=ev["models"][small]
       for obj,aa,bb in ((rec["folded"],ac,ba),(rec,ma,mb),(rec["aux"],aa,ab)):
        if abs(float(obj["accuracy"])-aa)>1e-5 or abs(float(obj["balanced_accuracy"])-bb)>1e-5: raise ValueError("evaluation metrics differ")
       row=dict(**key,arm=arm,acc_pct=ac,ba_pct=ba,main_acc_pct=ma,main_ba_pct=mb,aux_acc_pct=aa,aux_ba_pct=ab)
       wa=tr.get("weight_audit",{})
       if wa.get("passed") is not True or wa.get("checked_all_batches") is not True or wa.get("strength_alpha")!=alpha or wa.get("correct_mass_fixed")!=(arm!="N") or wa.get("diagnostic_batches",0)<=0: raise ValueError("weight audit failed")
       guard=tr.get("guard_precision_audit")
       lim=1e-6
       if guard is not None:
        patch=i.get("numerical_guard_patch",{}); pp=Path(patch.get("path",""))
        if patch.get("guard")!=4e-6 or guard.get("guard")!=4e-6 or sha(pp)!=patch.get("sha256"): raise ValueError("guard provenance")
        if not (0<=int(guard["hits"])<=int(guard["batches"]) and int(guard["batches"])>0): raise ValueError("guard counts")
        if not (0<=float(guard["max_float64_mass_error"])<=1e-12 and 0<=float(guard["max_float32_reference_error"])<=4e-6): raise ValueError("guard precision")
        for a,b in (("max_total_mass_error","max_total_error"),("max_correct_mass_error","max_correct_error"),("max_incorrect_mass_error","max_incorrect_error")):
         if abs(float(wa[a])-float(guard[b]))>1e-12: raise ValueError("guard max mismatch")
        lim=4e-6 if int(guard["hits"])>0 else 1e-6
       for field in ("max_total_mass_error","max_correct_mass_error","max_incorrect_mass_error"):
        value=float(wa[field])
        if not np.isfinite(value) or (field=="max_total_mass_error" or arm!="N") and value>lim: raise ValueError("mass check "+field)
       rows.append(row)
       provenance.append(dict(**key,arm=arm,teacher_target_sha256=json.dumps(i.get("teacher_target_sha256")),csp_sha256=i["csp_identity"].get("sha256"),train_uid_sha256=i.get("train_uid_sha256"),test_uid_sha256=i.get("test_uid_sha256")))
       weights.append(dict(**key,arm=arm,weight_audit=json.dumps(wa),guard_precision_audit=json.dumps(guard)))
      except Exception as e: issues.append(dict(**key,arm=arm,issue=f"{type(e).__name__}: {e}"))
 fields=["dataset","big","small","subject","seed","arm"]
 csvwrite(out/"fold_metrics.csv",rows,fields+["acc_pct","ba_pct","main_acc_pct","main_ba_pct","aux_acc_pct","aux_ba_pct"])
 csvwrite(out/"issues.csv",issues,fields+["issue"])
 csvwrite(out/"provenance.csv",provenance,fields+["teacher_target_sha256","csp_sha256","train_uid_sha256","test_uid_sha256"])
 csvwrite(out/"weight_checks.csv",weights,fields+["weight_audit","guard_precision_audit"])
 status=dict(expected=6345,observed=len(rows),unique=len({tuple(r[f] for f in fields) for r in rows}),issues_count=len(issues),complete=len(rows)==6345 and not issues)
 (out/"audit_status.json").write_text(json.dumps(status,indent=2))
 print(json.dumps(status),flush=True)
if __name__=="__main__":main()
