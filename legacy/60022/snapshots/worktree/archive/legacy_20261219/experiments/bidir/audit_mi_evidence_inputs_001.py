import csv, json, math, hashlib
from pathlib import Path
from collections import Counter, defaultdict
root=Path("/data1/llx/BigSmallcollab/results/bidir/mi_evidence_interventions_001_3seed_v1/inputs")
models={"cbramod","mirepnet","neurogpt","ifnet","eegnet","adfcnn"}
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
def rows(p):
    with p.open(newline="") as f:return list(csv.DictReader(f))
def check(v,m):
    if not v:raise ValueError(m)
manifest=json.loads((root/"input_manifest.json").read_text())
check(manifest["status"]=="PASS" and manifest["completed_folds"]==27,"Incomplete global manifest")
stats=Counter();max_match=0.;max_weak_error=0.;min_target=math.inf;max_target=0.
for subject in range(1,10):
  for seed in (666,667,668):
    d=root/"folds"/f"s{subject}_seed{seed}"
    man=json.loads((d/"fold_manifest.json").read_text())
    check(man["status"]=="PASS" and set(man["models"])==models,str(d))
    for name,key in (("dose_meta.csv","dose_meta_sha256"),("matched_dose_meta.csv","matched_dose_meta_sha256"),("zero_path_audit.csv","zero_path_audit_sha256")):
        check(sha(d/name)==man[key],str(d/name)+" SHA")
    main=rows(d/"dose_meta.csv");matched=rows(d/"matched_dose_meta.csv");zero=rows(d/"zero_path_audit.csv")
    check((len(main),len(matched),len(zero))==(4704,2352,2352),str(d)+" row counts")
    def key(r):return tuple(r[k] for k in ("uid_sha256","operator","config_id","side"))
    strong={};weak={};shared=defaultdict(set);mshared=defaultdict(set);targets=defaultdict(list)
    unique=set()
    for r in main:
        k=key(r);dose=float(r["dose"]);u=k+(r["model"],dose)
        check(u not in unique,"duplicate main "+str(u));unique.add(u)
        check(r["model"] in models and dose in (.05,.1),"bad main schema")
        (strong if dose==.1 else weak)[k+(r["model"],)]=float(r["source_actual_r"])
        shared[k+(dose,)].add(r["source_wave_sha256"])
        stats["main_risk"]+=int(r["dose_risk"]);stats["main"]+=1
    check(len(strong)==len(weak)==2352 and set(strong)==set(weak),"dose coverage")
    check(all(len(v)==1 for v in shared.values()),"main waveform differs across models")
    for k in strong:
        err=abs(weak[k]-.5*strong[k]);max_weak_error=max(max_weak_error,err)
        check(err<1e-6,"weak dose differs from half strong")
    unique=set()
    for r in matched:
        k=key(r);u=k+(r["model"],)
        check(u not in unique and r["model"] in models,"duplicate matched");unique.add(u)
        t=float(r["common_target"]);e=float(r["effective_input_r"])
        check(t>0 and math.isfinite(e),"invalid matched dose")
        err=abs(e/t-1);max_match=max(max_match,err);min_target=min(min_target,t);max_target=max(max_target,t)
        check(abs(err-float(r["match_error"]))<1e-8,"matched error encoding")
        targets[k[:3]].append(t);stats["matched_risk"]+=int(r["dose_risk"])
        stats["matched_outside_5pct"]+=int(err>.05);stats["matched"]+=1
    check(all(len(v)==12 and max(v)-min(v)<1e-9 for v in targets.values()),"target shared coverage")
    unique=set()
    for r in zero:
        k=key(r)+(r["model"],)
        check(k not in unique and float(r["dose"])==0 and float(r["effective_input_r"])==0,"zero identity metadata")
        unique.add(k);stats["zero"]+=1
    check(len(unique)==2352,"zero coverage")
    stats["folds"]+=1
out=dict(status="PASS",**stats,max_matched_relative_error=max_match,
         max_weak_source_half_absolute_error=max_weak_error,
         min_common_target=min_target,max_common_target=max_target,
         scope="calibration metadata only; no model execution or outer test")
(root/"independent_input_audit.json").write_text(json.dumps(out,indent=2)+"\n")
print(json.dumps(out,indent=2),flush=True)
