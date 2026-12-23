import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[k]="1"
import csv,json
from pathlib import Path
from experiments.bidir import wcc_linear_grid_v4 as p
from experiments.bidir import wcc_head_controls as b
m=p.read(b.mi.ROOT/"frozen.json")
root=p.ROOT
out=[]
for teacher,ds,s,z in p.jobs():
 if ds!="BNCI2014001":continue
 path=p.folder((teacher,ds,s,z))
 if not (path/"completion.json").exists():continue
 rec=p.read(path/"evaluation.json")
 frozen=m["splits"][f"{ds}:{s-1}:{z}"]
 assert rec["train"]==frozen["calibration_uids"]
 assert p.f.uid_hash(rec["val"])==frozen["test_uid_sha256"]
 assert rec["source"]==frozen["source_manifest_sha256"]
 row=dict(teacher=teacher,dataset=ds,subject=s,seed=z,uid_verified=True)
 if teacher in ("cbramod","mirepnet"):
  ref=m["references"][b.mi.ref_key(teacher+"_ifnet",ds,s-1,z)]["ce"][teacher]
  tr=rec["teacher"]
  assert tr["source_protocol"]==ref["parameters"]["randomness"]
  if "anchor_pair" in tr:assert tr["anchor_pair"]==ref["identity"]["pair"]
  expected=ref["identity"].get("initial_hashes",{}).get(teacher)
  if expected:assert tr["initial_model_sha256"]==expected
  row["rng_verified"]=True
  if teacher=="mirepnet":
   refdoc=p.read(Path(ref["path"]))
   assert tr["preprocessing"]["ea_sha256"]==refdoc["identity"]["mirepnet_ea_sha256"]
   row["ea_verified"]=True
 out.append(row)
target=root/"logs/reference_fold_audit.json"
target.write_text(json.dumps(out,indent=2))
print("VERIFIED",len(out),flush=True)

