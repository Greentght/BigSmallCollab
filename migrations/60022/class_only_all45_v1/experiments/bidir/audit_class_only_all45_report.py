import csv, json, time
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import t
root=Path("/home/lixinli/BigSmallCollab/results/class_only_all45_v1")
while not (root/"coverage.json").exists(): time.sleep(30)
def read(name):
 with (root/name).open() as f:return list(csv.DictReader(f))
rows=read("fold_metrics.csv")
dslist=["BNCI2014001","BNCI2014001-4","BNCI2014004","BNCI2015001","AlexMI"]
idx={}
for r in rows:
 k=tuple(r[x] for x in ("dataset","big","small","arm","side","subject","seed"))
 assert k not in idx
 idx[k]=float(r["ba_pct"])
pairs=sorted(set((r["dataset"],r["big"],r["small"]) for r in rows))
assert len(pairs)==45
summary=read("summary.csv")
si={tuple(r[x] for x in ("dataset","big","small","arm","side")):float(r["ba_pct"]) for r in summary}
for side in ("small","big"):
 for arm in ("F","A","KD-gated-history"):
  perds=defaultdict(list); wins=ties=losses=0
  for ds,b,n in pairs:
   sub=sorted(set(k[5] for k in idx if k[:5]==(ds,b,n,"G",side)))
   vals=[]
   for s in sub:
    d=np.mean([idx[ds,b,n,"G",side,s,z]-idx[ds,b,n,arm,side,s,z] for z in ("666","667","668")])
    vals.append(d);perds[ds].append((s,d))
   delta=float(np.mean(vals))
   assert abs(delta-(si[ds,b,n,"G",side]-si[ds,b,n,arm,side]))<1e-8
   wins+=delta>1e-9;ties+=abs(delta)<=1e-9;losses+=delta< -1e-9
  means=[];cis={}
  for ds in dslist:
   g=defaultdict(list)
   for s,d in perds[ds]:g[s].append(d)
   v=np.array([np.mean(x) for x in g.values()])
   mu=float(v.mean()); half=float(t.ppf(.975,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v)))
   means.append(mu);cis[ds]=[mu,mu-half,mu+half]
  print(side,"G-"+arm,"mean",float(np.mean(means)),"W/T/L",wins,ties,losses,"task_CI",json.dumps(cis),flush=True)
direc=read("direction_diagnostics.csv")
for side in ("big","small"):
 a=[r for r in direc if r["side"]==side]
 ex=sum(int(r["exposures"]) for r in a)
 rec=sum(int(r["received"]) for r in a)
 print("direction",side,"folds",len(a),"pooled_active",rec/ex,"equal_fold_active",np.mean([float(r["mean_receive_fraction"]) for r in a]),"pooled_weight",sum(float(r["mean_weight"])*int(r["exposures"]) for r in a)/ex,"equal_fold_weight",np.mean([float(r["mean_weight"]) for r in a]),flush=True)
print("INDEPENDENT AUDIT PASS",len(rows),flush=True)
