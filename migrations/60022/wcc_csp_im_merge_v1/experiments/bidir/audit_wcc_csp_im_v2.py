#!/usr/bin/env python3
"""Independent I–M audit with a strict physical-root mapping for 7002 shards."""
import argparse, csv, hashlib, json, time
from collections import defaultdict
from pathlib import Path
import numpy as np
from experiments.storage import require_report_output

DATA = {"BNCI2014001":9, "BNCI2014001-4":9, "BNCI2014004":9, "BNCI2015001":12, "AlexMI":8}
PAIRS = [f"{b}_{s}" for b in ("mirepnet","cbramod","neurogpt") for s in ("ifnet","eegnet","adfcnn")]
ARMS = "IJKLM"
SEEDS = (666,667,668)
N_FOLDS = 1269
N_TOTAL = N_FOLDS * len(ARMS)
BOOT_SEED, BOOT_REPS = 20261220, 20000
METRICS = ("acc_pct","ba_pct")
CONTRASTS = ("M-B","M-D","M-A","M-I","M-J","M-K","M-L","J-I","K-J","L-K","I-A","M-D_native","M-Bprime")

def readj(p):
    with Path(p).open(encoding="utf-8") as f: return json.load(f)
def readc(p):
    with Path(p).open(encoding="utf-8-sig", newline="") as f: return list(csv.DictReader(f))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1<<20), b""): h.update(b)
    return h.hexdigest()
def wcsv(p, rows, fields=None):
    if fields is None: fields=list(dict.fromkeys(k for r in rows for k in r))
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore"); w.writeheader(); w.writerows(rows)
def score(y, logits):
    y=np.asarray(y).astype(int); x=np.asarray(logits)
    if x.ndim==2: pred=x.argmax(1)
    elif x.ndim==1: pred=x.astype(int)
    else: raise ValueError(f"bad student_logits shape {x.shape}")
    if pred.shape!=y.shape or not np.isfinite(x).all(): raise ValueError("bad prediction shape or values")
    cs=np.unique(y)
    if len(cs)<2: raise ValueError("test fold has fewer than two classes")
    return 100*float(np.mean(pred==y)),100*float(np.mean([np.mean(pred[y==c]==c) for c in cs]))
def key(r): return (r["dataset"],r["big"],r["small"],int(r["subject"]),int(r["seed"]))
def load_merge_records(root):
    p=Path(root)/"im7002_merge_provenance.jsonl"; out={}
    if p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            x=json.loads(line); out[(x["dataset"],x["teacher"],int(x["subject"]),int(x["seed"]))]=x
    return out
def csp_local_path(ci, merge_row):
    physical=Path(ci.get("path",""))
    if physical.is_file(): return physical
    raw=str(physical)
    if not raw.startswith("/data/llx/"): raise ValueError(f"unmapped CSP physical path {raw}")
    canonical=Path("/data1/llx/"+raw[len("/data/llx/"):])
    maps=(merge_row or {}).get("csp_path_map",[])
    entry=next((x for x in maps if x.get("actual_path")==raw),None)
    if not entry or entry.get("canonical_path")!=str(canonical): raise ValueError(f"missing constrained CSP root mapping {raw}")
    if entry.get("sha256")!=ci.get("sha256") or entry.get("metadata_sha256")!=ci.get("metadata_sha256"):
        raise ValueError(f"CSP mapping hash identity mismatch {raw}")
    return canonical
def replay_local_path(ident, merge_row, root):
    ra=ident.get("teacher_replay_audit")
    if not isinstance(ra,dict) or not ra.get("path") or not ra.get("sha256"): raise ValueError("teacher replay provenance missing")
    p=Path(ra["path"])
    if p.is_file():
        if sha(p)!=ra["sha256"]: raise ValueError("teacher replay hash mismatch")
        return p, str(p), "native"
    if not str(p).startswith("/data/llx/"): raise ValueError(f"unmapped teacher replay source {p}")
    if merge_row is None or merge_row.get("teacher_replay_sha256")!=ra["sha256"]:
        raise ValueError("teacher replay mapping record missing or hash mismatch")
    rel=Path(merge_row["teacher_replay_path"]); q=Path(root)/rel
    if not q.is_file() or sha(q)!=ra["sha256"]: raise ValueError(f"mapped replay file/hash mismatch {q}")
    return q, str(p), "mapped_7002"
def jobs():
    for p in PAIRS:
        b,s=p.split("_")
        for d,n in DATA.items():
            for sub in range(n):
                for seed in SEEDS: yield p,d,b,s,sub,seed
def agg(rows, groups, metrics):
    bins=defaultdict(list)
    for r in rows: bins[tuple(r[k] for k in groups)].append(r)
    out=[]
    for k,rs in sorted(bins.items(),key=lambda x:tuple(str(i) for i in x[0])):
        z=dict(zip(groups,k)); z["n"]=len(rs)
        for m in metrics:
            v=[float(r[m]) for r in rs if r.get(m) not in (None,"")]
            if v: z[m]=float(np.mean(v))
        out.append(z)
    return out
def ev_metrics(ev, small):
    root=ev.get("models",{}).get(small,ev.get("models",{}).get("student",{}))
    if not isinstance(root,dict): return None
    for z in (root.get("student"),root.get("native"),root.get("main"),root):
        if isinstance(z,dict):
            a=z.get("accuracy",z.get("acc_pct")); b=z.get("balanced_accuracy",z.get("ba_pct"))
            if a is not None and b is not None: return float(a),float(b)
    return None
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default="/data1/llx/BigSmallcollab/results/bidir/wcc_csp_im_v1")
    ap.add_argument("--window-root",default="/data1/llx/BigSmallcollab/results/bidir/wcc_csp_windows_v1")
    ap.add_argument("--out",default="results/wcc_csp_im_v1")
    ap.add_argument("--wait",action="store_true"); ap.add_argument("--poll-seconds",type=int,default=120)
    ap.add_argument("--partial",action="store_true"); a=ap.parse_args()
    root=Path(a.root); repo=Path(".")
    merged=load_merge_records(root)
    out=require_report_output(Path(a.out)/"im_audit_status.json").parent
    out.mkdir(parents=True,exist_ok=True)
    if a.wait:
        while True:
            n=sum(1 for _ in (root/"runs").glob("*/*/*/*/completion.json"))
            print(f"I–M completion markers {n}/{N_TOTAL}",flush=True)
            if n>=N_TOTAL: break
            time.sleep(max(1,a.poll_seconds))
    issues=[]; old={}; bp={}; did={}; dtest={}
    for r in readc(repo/"results/wcc_csp_windows_v1/fold_metrics.csv"):
        if r["arm"] in ("A","B","D"):
            k=key(r)+(r["arm"],)
            if k in old: issues.append({"fold":str(k),"issue":"duplicate historical row"})
            old[k]=r
    for arm in ("A","B","D"):
        n=sum(1 for k in old if k[-1]==arm)
        if n!=N_FOLDS: issues.append({"fold":arm,"issue":f"historical source row count {n}, expected {N_FOLDS}"})
    for r in readc(repo/"results/wcc_csp_windows_v1/B_replay_fold_metrics.csv"):
        k=key(r)
        if k in bp: issues.append({"fold":str(k),"issue":"duplicate Bprime row"})
        bp[k]=r
    if len(bp)!=N_FOLDS: issues.append({"fold":"Bprime","issue":f"row count {len(bp)}, expected {N_FOLDS}"})
    wr=Path(a.window_root)
    for pair,ds,big,small,sub,seed in jobs():
        k=(ds,big,small,sub,seed); dp=wr/"runs"/pair/ds/f"s{sub}_seed{seed}"/"D"
        try:
            c=readj(dp/"completion.json"); i=readj(dp/"resolved_identity.json")
            if c.get("arm")!="D": raise ValueError("D completion arm mismatch")
            for fn in ("evaluation.json","predictions.npz","resolved_identity.json","training.json"):
                if c.get("files",{}).get(fn)!=sha(dp/fn): raise ValueError("D hash mismatch "+fn)
            with np.load(dp/"predictions.npz",allow_pickle=False) as z: u=z["uids"].astype(str); y=z["y"].astype(int)
            if u.shape!=y.shape or len(np.unique(u))!=len(u): raise ValueError("bad historical D UIDs")
            did[k]=i; dtest[k]=(u,y)
        except Exception as e: issues.append({"fold":str(k),"issue":f"historical D {type(e).__name__}: {e}"})

    folds=[]; prov=[]; weights=[]; cache=set()
    for pair,ds,big,small,sub,seed in jobs():
        k=(ds,big,small,sub,seed); ref=dtest.get(k); records={}
        for arm in ARMS:
            p=root/"runs"/pair/ds/f"s{sub}_seed{seed}"/arm
            try:
                ev=readj(p/"evaluation.json"); ident=readj(p/"resolved_identity.json")
                tr=readj(p/"training.json"); comp=readj(p/"completion.json")
                if comp.get("arm")!=arm or comp.get("job")!=ev.get("job"): raise ValueError("job/completion identity mismatch")
                j=ev.get("job",{})
                for f,v in (("pair",pair),("dataset",ds),("subject",sub),("seed",seed)):
                    if f not in j or j[f]!=v: raise ValueError(f"evaluation job {f} mismatch")
                if j.get("arm")!="wcc_final_folded": raise ValueError(f"unexpected base job envelope arm {j.get('arm')}")
                for fn in ("evaluation.json","predictions.npz","resolved_identity.json","training.json"):
                    if comp.get("files",{}).get(fn)!=sha(p/fn): raise ValueError("completion hash mismatch "+fn)
                if ident.get("experiment_arm")!=arm or int(ident.get("epochs",-1))!=100: raise ValueError("resolved experiment arm or epoch mismatch")
                if ident.get("student_aux_head") is not False: raise ValueError("student auxiliary head not explicitly disabled")
                arch=ev.get("architecture",{})
                if arch.get("student_aux_head") is not False or arch.get("prediction_readout")!="native_classifier_only":
                    raise ValueError("evaluation did not use the student native classifier only")
                if not any("student" in q.lower() and ("head" in q.lower() or "readout" in q.lower()) for q in ident):
                    raise ValueError("student head/readout missing")
                want="native_fc" if arm=="I" else "window_probe"
                if ident.get("teacher_target_head")!=want: raise ValueError(f"teacher target head mismatch for {arm}")
                if ident.get("teacher_target_split")!="calibration_train" or ident.get("probe_source_split")!="calibration_train":
                    raise ValueError("teacher/probe source not calibration_train")
                if not ident.get("teacher_target_uid_sha256") or not ident.get("teacher_target_sha256"):
                    raise ValueError("teacher target hash missing")
                with np.load(p/"predictions.npz",allow_pickle=False) as z:
                    ks=list(z.files)
                    if "student_logits" not in ks: raise ValueError(f"missing student_logits {ks}")
                    if any("student" in q.lower() and "aux" in q.lower() for q in ks): raise ValueError("student auxiliary output found")
                    u=z["uids"].astype(str); y=z["y"].astype(int); logits=z["student_logits"]
                    if small not in z.files or logits.ndim!=2 or not np.array_equal(z[small].astype(int),logits.argmax(1)): raise ValueError("saved student prediction differs from logits")
                ac,ba=score(y,logits)
                if u.shape!=y.shape or len(np.unique(u))!=len(u): raise ValueError("invalid test UID array")
                if ref is None or not np.array_equal(u,ref[0]) or not np.array_equal(y,ref[1]): raise ValueError("test UID/label differs from historical D")
                er=ev_metrics(ev,small)
                if er is None or abs(er[0]-ac)>1e-5 or abs(er[1]-ba)>1e-5: raise ValueError(f"evaluation metric mismatch {er} vs {(ac,ba)}")
                oldid=did.get(k)
                if oldid is None: raise ValueError("historical D identity unavailable")
                for f in ("initial","parameters","preprocessing","protocol","epochs","train_uid_sha256","test_uid_sha256","source_manifest_sha256"):
                    if ident.get(f)!=oldid.get(f): raise ValueError("identity differs from D: "+f)
                ci=ident.get("csp_identity",{}); oldci=oldid.get("csp_identity",{})
                if ci.get("path","").startswith("/data/llx/"):
                    comparable=dict(ci); comparable["path"]="/data1/llx/"+ci["path"][len("/data/llx/"):]
                else: comparable=ci
                if comparable!=oldci: raise ValueError("CSP identity differs from D after constrained root mapping")
                mr=merged.get((ds,big,sub,seed))
                cp=csp_local_path(ci,mr)
                ck=(str(cp),ci.get("sha256"),ci.get("metadata_sha256"))
                if ck not in cache:
                    if not cp.is_file() or sha(cp)!=ci.get("sha256"): raise ValueError("CSP file/hash mismatch")
                    meta=cp.with_suffix(".json")
                    if not meta.is_file() or sha(meta)!=ci.get("metadata_sha256"): raise ValueError("CSP metadata hash mismatch")
                    with np.load(cp,allow_pickle=False) as z: cu=z["uid"].astype(str)
                    if np.intersect1d(cu,u).size: raise ValueError("CSP train/test UID overlap")
                    cache.add(ck)
                rp,physical_replay,mode=replay_local_path(ident,mr,root)
                wa=tr.get("weight_audit")
                if not isinstance(wa,dict) or wa.get("passed") is not True: raise ValueError("weight audit missing/failed")
                if arm=="J":
                    for f in ("j_window_equal_max_abs_error","j_trial_weight_cv"):
                        v=wa.get(f)
                        if v is None or not np.isfinite(float(v)) or abs(float(v))>1e-6: raise ValueError(f"J equal-weight failure {f}={v}")
                if arm in "KLM":
                    for f in ("klm_trial_sum_max_abs_error","klm_trial_sum_max_rel_error"):
                        v=wa.get(f)
                        if v is None or not np.isfinite(float(v)) or abs(float(v))>1e-6: raise ValueError(f"K/L/M g-sum failure {f}={v}")
                    if not wa.get("source_g_hash"): raise ValueError("source g hash missing")
                if arm in "JKLM" and int(wa.get("n_trials_checked",0))<=0: raise ValueError("weight audit checked zero trials")
                row={"dataset":ds,"big":big,"small":small,"subject":sub,"seed":seed,"arm":arm,"acc_pct":ac,"ba_pct":ba}
                folds.append(row); records[arm]=(u,y,ident,wa)
                prov.append({"dataset":ds,"big":big,"small":small,"subject":sub,"seed":seed,"arm":arm,
                    "train_uid_sha256":ident.get("train_uid_sha256",""),"test_uid_sha256":ident.get("test_uid_sha256",""),
                    "teacher_target_head":ident.get("teacher_target_head",""),"teacher_target_split":ident.get("teacher_target_split",""),
                    "teacher_target_uid_sha256":ident.get("teacher_target_uid_sha256",""),"teacher_target_sha256":ident.get("teacher_target_sha256",""),
                    "probe_source_split":ident.get("probe_source_split",""),"student_aux_head":ident.get("student_aux_head",""),
                    "student_head":ident.get("student_head",ident.get("student_readout","")),"csp_sha256":ci.get("sha256",""),
                    "csp_physical_path":ci.get("path",""),"csp_validated_path":str(cp),"teacher_replay_physical_path":physical_replay,
                    "teacher_replay_validated_path":str(rp),"host":"7002" if mode=="mapped_7002" else "60022"})
                weights.append({"dataset":ds,"big":big,"small":small,"subject":sub,"seed":seed,"arm":arm,
                    **{q:wa.get(q,"") for q in ("j_window_equal_max_abs_error","j_trial_weight_cv","klm_trial_sum_max_abs_error",
                    "klm_trial_sum_max_rel_error","source_g_hash","n_trials_checked","passed")}})
            except Exception as e: issues.append({"fold":str(k),"arm":arm,"issue":f"{type(e).__name__}: {e}"})
        if len(records)==len(ARMS):
            for arm in ARMS[1:]:
                if not np.array_equal(records["I"][0],records[arm][0]) or not np.array_equal(records["I"][1],records[arm][1]):
                    issues.append({"fold":str(k),"arm":arm,"issue":"I–M test UID/label mismatch"})
            if len({records[q][2].get("teacher_target_uid_sha256") for q in ARMS})!=1:
                issues.append({"fold":str(k),"issue":"teacher target UID hash differs by arm"})
            if len({records[q][3].get("source_g_hash") for q in "KLM"})!=1:
                issues.append({"fold":str(k),"issue":"K/L/M source g hash differs"})
            if len({records[q][2].get("teacher_target_sha256") for q in "JKLM"})!=1:
                issues.append({"fold":str(k),"issue":"J/K/L/M teacher window target hash differs"})
            if any(records[q][2].get("initial")!=records["I"][2].get("initial") for q in ARMS[1:]):
                issues.append({"fold":str(k),"issue":"I–M initialization mismatch"})

    seen=defaultdict(int)
    for r in folds: seen[r["arm"]]+=1
    for arm in ARMS:
        if seen[arm]!=N_FOLDS: issues.append({"fold":arm,"issue":f"audited rows {seen[arm]}, expected {N_FOLDS}"})
    if len(folds)!=N_TOTAL and not a.partial: issues.append({"fold":"I–M","issue":f"rows {len(folds)}, expected {N_TOTAL}"})

    fmap={key(r)+(r["arm"],):r for r in folds}; paired=[]
    specs=(("M-B","M","B"),("M-D","M","D"),("M-A","M","A"),("M-I","M","I"),("M-J","M","J"),
        ("M-K","M","K"),("M-L","M","L"),("J-I","J","I"),("K-J","K","J"),("L-K","L","K"),
        ("I-A","I","A"),("M-D_native","M","D_native"),("M-Bprime","M","Bprime"))
    for pair,ds,big,small,sub,seed in jobs():
        k=(ds,big,small,sub,seed); nr={q:fmap.get(k+(q,)) for q in ARMS}
        hr={q:old.get(k+(q,)) for q in ("A","B","D")}; bpr=bp.get(k)
        for contrast,left,right in specs:
            l=nr.get(left)
            if l is None: continue
            r=nr.get(right) if right in ARMS else (bpr if right=="Bprime" else hr.get(right.replace("_native","")))
            if r is None:
                issues.append({"fold":str(k),"contrast":contrast,"issue":"comparison source missing"}); continue
            rec={"dataset":ds,"big":big,"small":small,"subject":sub,"seed":seed,"contrast":contrast}
            for m in METRICS:
                field=("folded_replay_acc" if m=="acc_pct" else "folded_replay_ba") if right=="Bprime" else (
                    "main_acc_pct" if m=="acc_pct" else "main_ba_pct") if right=="D_native" else m
                if r.get(field) in (None,""):
                    issues.append({"fold":str(k),"contrast":contrast,"issue":f"missing {field}"}); continue
                rec[m]=float(l[m])-float(r[field])
            if all(m in rec for m in METRICS): paired.append(rec)

    wcsv(out/"im_audit_fold_metrics.csv",folds,("dataset","big","small","subject","seed","arm","acc_pct","ba_pct"))
    wcsv(out/"im_audit_provenance.csv",prov); wcsv(out/"im_audit_weight_checks.csv",weights)
    wcsv(out/"im_audit_paired_contrasts.csv",paired); wcsv(out/"im_audit_issues.csv",issues,("fold","arm","contrast","issue"))
    tasks=agg(folds,("dataset","arm"),METRICS); pairs=agg(folds,("dataset","big","small","arm"),METRICS)
    seeds=agg(folds,("dataset","seed","arm"),METRICS)
    pt=agg(paired,("dataset","contrast"),METRICS); ps=agg(paired,("dataset","seed","contrast"),METRICS)
    pp=agg(paired,("dataset","big","small","contrast"),METRICS); psub=agg(paired,("dataset","subject","contrast"),METRICS)
    wcsv(out/"im_audit_task_metrics.csv",tasks); wcsv(out/"im_audit_pair_metrics.csv",pairs)
    wcsv(out/"im_audit_seed_metrics.csv",seeds); wcsv(out/"im_audit_paired_task.csv",pt)
    wcsv(out/"im_audit_paired_seed.csv",ps); wcsv(out/"im_audit_paired_pair.csv",pp); wcsv(out/"im_audit_paired_subject.csv",psub)

    rng=np.random.default_rng(BOOT_SEED)
    draws={d:rng.integers(0,n,size=(BOOT_REPS,n)) for d,n in DATA.items() if d!="BNCI2014001-4"}
    draws["BNCI2014001-4"]=draws["BNCI2014001"]
    subidx={(r["dataset"],int(r["subject"]),r["contrast"]):r for r in psub}; boots=[]
    for contrast in CONTRASTS:
        for m in METRICS:
            sims={}; points={}
            for ds,n in DATA.items():
                if not all((ds,s,contrast) in subidx and m in subidx[(ds,s,contrast)] for s in range(n)): continue
                v=np.array([float(subidx[(ds,s,contrast)][m]) for s in range(n)])
                sims[ds]=v[draws[ds]].mean(1); points[ds]=float(v.mean())
                lo,hi=np.quantile(sims[ds],[.025,.975]); cells=[r for r in pp if r["dataset"]==ds and r["contrast"]==contrast]
                boots.append({"scope":ds,"contrast":contrast,"metric":m,"mean_pp":points[ds],"ci_low":float(lo),"ci_high":float(hi),
                    "pairing_cells":len(cells),"cell_wins":sum(float(r[m])>1e-9 for r in cells),
                    "cell_ties":sum(abs(float(r[m]))<=1e-9 for r in cells),"cell_losses":sum(float(r[m])< -1e-9 for r in cells)})
            if len(sims)==len(DATA):
                for scope,subset in (("five_tasks",list(DATA)),("without_binary_001",[d for d in DATA if d!="BNCI2014001"]),
                                     ("without_AlexMI",[d for d in DATA if d!="AlexMI"])):
                    z=np.mean([sims[d] for d in subset],axis=0); lo,hi=np.quantile(z,[.025,.975])
                    boots.append({"scope":scope,"contrast":contrast,"metric":m,
                        "mean_pp":float(np.mean([points[d] for d in subset])),"ci_low":float(lo),"ci_high":float(hi)})
    wcsv(out/"im_audit_bootstrap.csv",boots)
    outcomes=[]
    for c in CONTRASTS:
        rs=[r for r in pp if r["contrast"]==c]; row={"contrast":c,"pairing_task_cells":len(rs)}
        for metric in METRICS:
            row[metric+"_wins"]=sum(float(r[metric])>1e-9 for r in rs)
            row[metric+"_ties"]=sum(abs(float(r[metric]))<=1e-9 for r in rs)
            row[metric+"_losses"]=sum(float(r[metric])< -1e-9 for r in rs)
        outcomes.append(row)
    wcsv(out/"im_audit_45cell_outcomes.csv",outcomes)

    status={"expected_folds_per_arm":N_FOLDS,"expected_total":N_TOTAL,"observed_total":len(folds),
        "observed_by_arm":dict(seen),"issues":len(issues),"complete":len(folds)==N_TOTAL and not issues,
        "bootstrap_seed":BOOT_SEED,"bootstrap_replicates":BOOT_REPS,"synchronized_001_tasks":True}
    (out/"im_audit_status.json").write_text(json.dumps(status,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    if not status["complete"]:
        print(json.dumps(status,ensure_ascii=False),flush=True)
        if not a.partial: raise SystemExit(1)
        return

    ar=agg(tasks,("arm",),METRICS); roll=agg(pt,("contrast",),METRICS); sr=agg(ps,("seed","contrast"),METRICS)
    wcsv(out/"im_audit_arm_rollup.csv",ar); wcsv(out/"im_audit_contrast_rollup.csv",roll); wcsv(out/"im_audit_seed_rollup.csv",sr)
    bl={(r["scope"],r["contrast"],r["metric"]):r for r in boots}
    tl={(r["contrast"],r["metric"]):r for r in roll}; ol={r["contrast"]:r for r in outcomes}
    lines=["# I–M 去学生辅助头实验独立审计","","按五个 MI 任务等权汇总外测折分数。","",
        "|方法|Accuracy (%)|Balanced Accuracy (%)|","|---|---:|---:|"]
    for r in ar: lines.append(f'|{r["arm"]}|{float(r["acc_pct"]):.3f}|{float(r["ba_pct"]):.3f}|')
    lines += ["","|配对比较|Accuracy 差 (百分点)|95% CI|BA 差 (百分点)|45组合胜/平/负|","|---|---:|---:|---:|---:|"]
    for c in CONTRASTS:
        ac=tl.get((c,"acc_pct"),{}); ba=tl.get((c,"ba_pct"),{}); ci=bl.get(("five_tasks",c,"acc_pct"),{}); o=ol.get(c,{})
        if ac and ba and ci:
            lines.append(f'|{c}|{float(ac["acc_pct"]):+.3f}|[{float(ci["ci_low"]):+.3f}, {float(ci["ci_high"]):+.3f}]|'
                f'{float(ba["ba_pct"]):+.3f}|{int(o.get("acc_pct_wins",0))}/{int(o.get("acc_pct_ties",0))}/{int(o.get("acc_pct_losses",0))}|')
    lines += ["","M−B 与 M−D 的分种子 Accuracy 差"]
    for c in ("M-B","M-D"):
        v=[r for r in sr if r["contrast"]==c]
        lines.append("- "+c+"  "+", ".join(f'{int(r["seed"])} {float(r["acc_pct"]):+.3f}' for r in v))
    lines += ["","审计核验","",
        f"- 完成记录 {len(folds)}/{N_TOTAL}，身份、文件哈希、split、预测重算及权重检查问题数为 0。",
        "- I 使用教师原生 FC，J–M 使用四窗 probe，目标与 probe source 均标记为 calibration_train。",
        "- 学生仅保留 native head。初始化、协议、预处理、训练/测试 UID、来源 manifest 和 CSP 身份逐折与旧 D 匹配。",
        "- J 四窗及试次等权。K/L/M 保持原 g 的每试次总量。",
        "- bootstrap 以被试配对抽样单位，保留种子和模型配对，BNCI2014001 二分类与四分类同步抽样。区间未作多重比较校正。",
        "","I 与历史 Direct FC KD","",
        "I 按统一 100 epoch 与本轮划分重跑。历史 Direct FC KD 保留原始 schedule，作为方法背景备注，不混入 I–M 的配对统计。",
        "","逐折分数见 im_audit_fold_metrics.csv。配对、种子、任务拆分、bootstrap、身份与权重核验见 im_audit_*.csv。",""]
    (out/"im_audit_report.md").write_text("\n".join(lines),encoding="utf-8")
    print(json.dumps(status,ensure_ascii=False),flush=True)

if __name__=="__main__": main()
