import csv,json,hashlib,time
from pathlib import Path
from collections import defaultdict
root=Path("/data1/llx/BigSmallcollab/results/bidir/wcc_csp_windows_v1")
out=Path("results/wcc_csp_windows_v1")
while not (out/"audit_status.json").exists(): time.sleep(120)
status=json.loads((out/"audit_status.json").read_text())
assert status["complete"],status
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text())
def write(name,rows):
 if not rows:return
 with (out/name).open("w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
with (out/"fold_metrics.csv").open() as f: rows=list(csv.DictReader(f))
assert len(rows)==7614
groups=defaultdict(dict)
for r in rows:
 if r["arm"]=="A":continue
 ds,b,s,sub,z,arm=[r[k] for k in ("dataset","big","small","subject","seed","arm")]
 p=root/"runs"/(b+"_"+s)/ds/("s"+sub+"_seed"+z)/arm/"resolved_identity.json"
 ident=load(p)
 tr=ident.get("teacher_replay_audit")
 groups[(ds,b,s,sub,z)][arm]=(ident["teacher_target_sha256"],tr)
records=[]; bad=set(); audited=set()
for k,g in groups.items():
 assert set(g)==set("BCDEF"),k
 target=g["B"][0]
 assert all(x[0]==target for x in g.values()),k
 pointers=[x[1] for x in g.values()]
 if all(x is None for x in pointers):continue
 assert all(x is not None for x in pointers),k
 for x in pointers:
  p=Path(x["path"]);assert sha(p)==x["sha256"],p
  a=load(p)
  assert (a["dataset"],a["teacher"],str(a["subject"]),str(a["seed"]))==(k[0],k[1],k[3],k[4]),k
  assert a["disagreement_n"]==x["disagreement_n"] and 0<=a["disagreement_n"]<=a["n_test"],k
  if str(p) not in audited:
   audited.add(str(p));records.append(dict(dataset=k[0],teacher=k[1],subject=k[3],seed=k[4],n_test=a["n_test"],disagreement_n=a["disagreement_n"],audit_path=str(p),audit_sha256=x["sha256"],historical_prediction_sha256=a["historical_prediction_sha256"],current_prediction_sha256=a["current_prediction_sha256"]))
  if a["disagreement_n"]:bad.add((k[0],k[3],k[4]))
write("teacher_replay_audit.csv",records)
idx=defaultdict(dict)
for r in rows:idx[tuple(r[k] for k in ("dataset","big","small","subject","seed"))][r["arm"]]=float(r["acc_pct"])
per=defaultdict(list)
for k,v in idx.items():
 ds,b,s,sub,z=k
 if (ds,sub,z) in bad:continue
 for arm in "ABCEF":per[(ds,b,s,sub,arm)].append(v["D"]-v[arm])
pairs=defaultdict(list)
for (ds,b,s,sub,a),v in per.items():pairs[(ds,b,s,a)].append(sum(v)/len(v))
bins=defaultdict(list)
for (ds,b,s,a),v in pairs.items():bins[(ds,a)].append(sum(v)/len(v))
sens=[dict(dataset=d,contrast="D-"+a,n_pairs=len(v),mean_pp=sum(v)/len(v)) for (d,a),v in sorted(bins.items())]
write("teacher_replay_exclusion.csv",sens)
print(json.dumps(dict(complete=True,teacher_audit_files=len(records),different_files=sum(r["disagreement_n"]>0 for r in records),excluded_dataset_subject_seed=len(bad),paired_groups=len(groups)),indent=2),flush=True)
