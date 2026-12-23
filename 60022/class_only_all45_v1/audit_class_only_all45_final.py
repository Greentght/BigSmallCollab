import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
import json, pathlib, hashlib, collections, statistics, time
import numpy as np
root=pathlib.Path("/data1/llx/BigSmallcollab/results/bidir")
g=root/"class_only_all45_v1/runs"; f=root/"csp_all45_v1/runs"
hist=root/"mi001_csp_mutual_43_101_v1/pairs"
features=root/"mi001_csp_probe_43_101_v1/features"
counts=collections.Counter(); errors=[]; durations=[]; ends=[]; starts=[]
matched_new=matched_old=parity=old_uid=0
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as fh:
  for b in iter(lambda:fh.read(1048576),b""):h.update(b)
 return h.hexdigest()
for file in sorted(g.glob("*/*/*/G/result.json")):
 a=json.loads(file.read_text());j=a["job"];counts[(j["big"],j["small"])]+=1
 npz=file.with_suffix(".npz")
 if sha(npz)!=a["sha256"]:errors.append([str(file),"sha"])
 start=(file.parent/"lock").stat().st_mtime;end=file.stat().st_mtime
 if end<start:errors.append([str(file),"time"])
 else:durations.append(end-start);starts.append(start);ends.append(end)
 for trace in a["initial"].values():
  for v in trace.get("native_forward_parity",[]):
   parity+=1
   if not v["exact_logits"]: errors.append([str(file),"native parity"])
 if j["ds"]!="BNCI2014001":
  ref=f/j["ds"]/(j["big"]+"_"+j["small"])/("s%d_z%d"%(j["s"],j["z"]))/"F/result.json"
  if not ref.exists():errors.append([str(file),"missing F"]);continue
  b=json.loads(ref.read_text())
  for k in ("initial","train_uid_sha256","test_uid_sha256","epochs","exposures"):
   if a[k]!=b[k]:errors.append([str(file),k])
  matched_new+=1
 else:
  s=j["s"]+1;z=j["z"]
  ref=hist/(j["big"]+"_"+j["small"])/("s%d_seed%d"%(s,z))/"F.json"
  if not ref.exists():errors.append([str(file),"missing historical F"]);continue
  b=json.loads(ref.read_text())
  for name in (j["big"],j["small"]):
   meta=features/("s%d_seed%d"%(s,z))/(name+".json")
   if not meta.exists():errors.append([str(file),"missing feature metadata"]);continue
   m=json.loads(meta.read_text())
   if sha(meta)!=b["identity"]["old_metadata"][name]:errors.append([str(file),"historical metadata identity"])
   if a["initial"][name]["initial_model_sha256"]!=m["initial"]["initial_model_sha256"]:errors.append([str(file),"historical initial hash"])
  with np.load(npz,allow_pickle=False) as x,np.load(ref.with_suffix(".npz"),allow_pickle=False) as y:
   for k in ("train_uid","test_uid","train_y","test_y"):
    if k in x and k in y:
     if not np.array_equal(x[k].astype(str),y[k].astype(str)):errors.append([str(file),"historical "+k])
     else:old_uid+=1
  matched_old+=1
durations.sort()
def pct(q): return durations[min(len(durations)-1,int(q*(len(durations)-1)))] if durations else None
out=dict(total=sum(counts.values()),matched_new=matched_new,historical_F_linked=matched_old,
 native_parity_batches=parity,historical_equal_arrays=old_uid,
 counts={"/".join(k):v for k,v in counts.items()},error_count=len(errors),errors=errors[:25],
 timing=dict(jobs=len(durations),sum_worker_seconds=sum(durations),median_job_seconds=pct(.5),p90_job_seconds=pct(.9),first_lock_to_last_result_seconds=max(ends)-min(starts) if starts else None,
 definition="Per-job wall time from lock-file mtime to result.json mtime; includes setup and training, excludes queue wait, process startup and idle time. Sum overlaps across workers and is not GPU utilization."))
print(json.dumps(out,sort_keys=True),flush=True)
