import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[k]="1"
import json
from experiments.bidir import wcc_head_controls as b
m=b.read(b.mi.ROOT/"frozen.json")
errors=[]
for teacher in ("cbramod","mirepnet"):
 for s in range(1,9):
  for z in (666,667,668):
   pair=teacher+"_ifnet"
   a=m["references"][b.mi.ref_key(pair,"BNCI2014001",s,z)]["ce"][teacher]
   c=m["references"][b.mi.ref_key(pair,"BNCI2014001",s-1,z)]["ce"][teacher]
   for k in ("parameters",):
    if a[k]!=c[k]:errors.append((teacher,s,z,k,a[k],c[k]))
   for k in ("pair","initial_hashes"):
    if a["identity"].get(k)!=c["identity"].get(k):errors.append((teacher,s,z,k))
print("DIFFERENCES",len(errors),flush=True)
for e in errors[:10]:print(e,flush=True)
if errors:raise RuntimeError("reference numerical recipes differ")
print("REFERENCE NUMERICAL RECIPES MATCH",flush=True)

