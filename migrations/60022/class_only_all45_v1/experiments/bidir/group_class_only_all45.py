import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
import csv, numpy as np
from pathlib import Path
from collections import defaultdict
root=Path("/home/lixinli/BigSmallCollab/results/class_only_all45_v1")
runs=Path("/data1/llx/BigSmallcollab/results/bidir/class_only_all45_v1/runs")
dslist=["BNCI2014001","BNCI2014001-4","BNCI2014004","BNCI2015001","AlexMI"]
def read(n):
 with (root/n).open() as f:return list(csv.DictReader(f))
def write(n,rows):
 with (root/n).open("w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
raw=[]
for fn in runs.glob("*/*/*/G/result.npz"):
 ds,bn,sz,_=fn.relative_to(runs).parts[:4]
 b,n=bn.split("_");s,z=sz[1:].split("_z")
 with np.load(fn,allow_pickle=False) as f:
  big=f["big_direction_diagnostics"];small=f["small_direction_diagnostics"]
  assert big.shape==small.shape==(100,4)
  for start,end in ((0,100),(5,100)):
   a=big[start:end];c=small[start:end]
   assert np.all(a[:,3]==c[:,3]) and np.all(a[:,0]+c[:,0]<=1.00001)
   raw.append(dict(dataset=ds,big=b,small=n,subject=int(s),seed=int(z),start_epoch=start+1,end_epoch=end,
    big_receive=float(a[:,0].mean()),small_receive=float(c[:,0].mean()),
    stop=float(1-a[:,0].mean()-c[:,0].mean()),
    big_weight=float(a[:,1].mean()),small_weight=float(c[:,1].mean())))
assert len(raw)==2538
metrics=["big_receive","small_receive","stop","big_weight","small_weight"]
def means(rr):
 return {k:float(np.mean([r[k] for r in rr])) for k in metrics}
out=[]
for start in (1,6):
 rr=[r for r in raw if r["start_epoch"]==start]
 for scope,keys in (("overall",[]),("pair",["big","small"]),("dataset",["dataset"]),("example",["dataset","big","small"])):
  groups=defaultdict(list)
  for r in rr:
   if scope=="example" and (r["dataset"],r["big"],r["small"])!=("AlexMI","neurogpt","ifnet"):continue
   groups[tuple(r[k] for k in keys)].append(r)
  for key,vals in sorted(groups.items()):
   dsmeans=[means([r for r in vals if r["dataset"]==ds]) for ds in dslist if any(r["dataset"]==ds for r in vals)]
   v={k:float(np.mean([x[k] for x in dsmeans])) for k in metrics}
   out.append(dict(scope=scope,dataset=dict(zip(keys,key)).get("dataset","all"),big=dict(zip(keys,key)).get("big","all"),small=dict(zip(keys,key)).get("small","all"),start_epoch=start,end_epoch=100,**v))
write("direction_grouped.csv",out)
fold=read("fold_metrics.csv");g=defaultdict(list)
for r in fold:
 if r["arm"] not in ("G","F","A","KD-gated-history"):continue
 for scope,group in (("seed",r["seed"]),("big",r["big"]),("small",r["small"])):
  g[scope,group,r["dataset"],r["arm"],r["side"]].append(float(r["ba_pct"]))
out=[]
for scope in ("seed","big","small"):
 groups=sorted(set(k[1] for k in g if k[0]==scope))
 for group in groups:
  for side in ("big","small"):
   scores={arm:float(np.mean([np.mean(g[scope,group,ds,arm,side]) for ds in dslist])) for arm in ("G","F","A","KD-gated-history")}
   out.append(dict(scope=scope,group=group,side=side,G=scores["G"],F=scores["F"],A=scores["A"],KD=scores["KD-gated-history"],G_F=scores["G"]-scores["F"],G_A=scores["G"]-scores["A"],G_KD=scores["G"]-scores["KD-gated-history"]))
write("architecture_seed_scores.csv",out)
print("GROUPED PASS",len(raw),flush=True)
