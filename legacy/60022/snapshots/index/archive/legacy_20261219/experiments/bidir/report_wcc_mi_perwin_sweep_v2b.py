"""Offline MI-only selection and paired comparison with frozen controls."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import csv,hashlib,json,math
from statistics import mean,stdev
from pathlib import Path
import numpy as np
from scipy.stats import t
from experiments.bidir import wcc_mi_perwin_sweep_v2b as a,wcc_perwin_tune as old
from experiments.bidir import wcc_linear_aggregate as linear
from experiments.storage import REPORTS_ROOT,RESULTS_ROOT,require_report_output

OUT=require_report_output(REPORTS_ROOT/"wcc_mi_perwin_sweep_v2b"/"report.md").parent
BASE=("original_objective",1.,.5,4.,0.)
def check(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text())
def verify(folder):
    done=read(folder/"completion.json")
    check(done=={k:sha(folder/k) for k in ("evaluation.json","predictions.npz")},"Hash mismatch "+str(folder))
    return read(folder/"evaluation.json")
def ba(y,z):
    check(z.ndim==2 and len(z)==len(y) and np.isfinite(z).all(),"Invalid logits")
    p=z.argmax(1)
    return 100*mean(float((p[y==k]==k).mean()) for k in np.unique(y))
def csvout(name,rows):
    if not rows: return
    with (OUT/name).open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def interval(v):
    m=mean(v); d=float(t.ppf(.975,len(v)-1)*stdev(v)/math.sqrt(len(v)))
    return m,m-d,m+d
def pri(c):
    row,alpha=c
    family,lr,kd,temp,ce=row
    return (not (row==BASE and alpha==.5),family!="original_objective",
        sum((lr!=1,kd!=.5,temp!=4,ce!=0,alpha!=.5)),
        abs(math.log(lr))+abs(math.log(kd/.5))+abs(math.log(temp/4))+abs(ce)+abs(alpha-.5),
        row,alpha)
def choose(cs,score):
    best=max(score[c] for c in cs)
    return min((c for c in cs if abs(score[c]-best)<1e-9),key=pri)
def label(c): return a.v1.tag(c[0])+"_a"+f"{c[1]:g}".replace(".","p")
def main():
    doc=read(a.ROOT/"manifest.json")
    check(doc["code_sha"]==sha(Path(a.__file__)),"Training code drift")
    identity=a.h.f.digest(doc)
    prior=read(old.ROOT/"manifest.json")
    check(doc["prior_manifest_sha"]==sha(a.v1.ROOT/"manifest.json"),"Prior changed")
    old_identity=a.h.f.digest(read(old.ROOT/"manifest.json"))
    lid=a.h.f.digest(read(linear.ROOT/"manifest.json"))
    vals={}; fixed={}; audit=[]; rows=[]
    candidates=[]
    allrows=[r for r,_ in candidates]+a.GRID
    check(len(set(allrows))==len(allrows),"Duplicate candidate")
    for job in a.v1.jobs():
        ds,sub,seed=job
        d=a.directory(job); ev=verify(d)
        check(ev["identity"]==identity and ev["job"]==list(job),"New identity")
        check(old.valid(job,old_identity),"Prior invalid")
        o=old.directory(job); oe=verify(o)
        l=linear.directory(job); le=verify(l)
        align=RESULTS_ROOT/"bidir/wcc_linear_alignment_inner_v1/runs"/ds/f"s{sub}_seed{seed}"
        ae=verify(align)
        align_id=a.h.f.digest(read(RESULTS_ROOT/"bidir/wcc_linear_alignment_inner_v1/manifest.json"))
        check(ae["identity"]==align_id and ae["job"]==list(job) and ae["source"]==ev["source"]
              and ae["train"]==ev["train"] and ae["val"]==ev["val"],"Alignment identity mismatch")
        check(le["manifest"]==lid and le["job"]==list(job),"Linear identity")
        check(ev["source"]==oe["source"]==le["source"] and
              ev["train"]==oe["train"]==le["train"] and ev["val"]==oe["val"]==le["val"],
              "Fixed controls split mismatch")
        check(ev["teacher"]["old_target_sha"]==oe["teacher"]["target_sha256"],"Historical teacher identity mismatch")
        with np.load(d/"predictions.npz",allow_pickle=False) as n, \
             np.load(o/"predictions.npz",allow_pickle=False) as p, \
             np.load(l/"predictions.npz",allow_pickle=False) as q, \
             np.load(align/"predictions.npz",allow_pickle=False) as r:
            y=n["y"]
            for z in (p,q,r):
                check(np.array_equal(y,z["y"]) and np.array_equal(n["uids"],z["uids"]),"UID mismatch")
            check(n["uids"].astype(str).tolist()==ev["val"],"UID provenance")
            scores={}
            for row,key in candidates:
                for alpha in a.v1.ALPHAS:
                    scores[row,alpha]=ba(y,(1-alpha)*p[key+"_main"]+alpha*p[key+"_aux"])
            for row in a.GRID:
                key=a.v1.tag(row)
                for alpha in a.v1.ALPHAS:
                    scores[row,alpha]=ba(y,(1-alpha)*n[key+"_main"]+alpha*n[key+"_aux"])
            controls={"matched_native_ce":ba(y,p["native"]),"teacher":ba(y,p["teacher"]),
                      "original_perwin":ba(y,.5*p["f1_kd0p5_main"]+.5*p["f1_kd0p5_aux"])}
            for arm in ("learned","frozen","mean"):
                for head in ("main","aux","fusion"):
                    key=f"ifnet_{arm}_{head}"
                    controls["linear_"+arm+"_"+head]=ba(y,q[key])
            for arm in ("ce","pre","post"):
                for head in ("main","aux","fusion"):
                    key=f"{arm}_{head}"
                    controls["alignment_"+key]=ba(y,r[key])
        vals[sub,seed]=scores; fixed[sub,seed]=controls
        audit.append(dict(subject=sub,seed=seed,new_sha=sha(d/"completion.json"),
                          prior_sha=sha(o/"completion.json"),linear_sha=sha(l/"completion.json"),
                          alignment_sha=sha(align/"completion.json")))
        for c,v in scores.items():
            rows.append(dict(subject=sub,seed=seed,candidate=label(c),family=c[0][0],
                lr=c[0][1],kd=c[0][2],temperature=c[0][3],aux_ce=c[0][4],alpha=c[1],ba=v))
    subs=range(1,10); seeds=(666,667,668)
    avg={s:{c:mean(vals[s,z][c] for z in seeds) for c in vals[s,666]} for s in subs}
    fixed_avg={s:{k:mean(fixed[s,z][k] for z in seeds) for k in fixed[s,666]} for s in subs}
    fixed_mean={k:mean(fixed_avg[s][k] for s in subs) for k in fixed_avg[1]}
    strongest=max(fixed_mean,key=fixed_mean.get)
    summary=[]; folds=[]; contrasts=[]; subject_rows=[]
    groups={fam:[c for c in avg[1] if c[0][0]==fam] for fam in ("original_objective","aux_ce_extension")}
    for fam,cs in groups.items():
        full={c:mean(avg[s][c] for s in subs) for c in cs}
        best=choose(cs,full)
        selected={}
        for s in subs:
            score={c:mean(avg[j][c] for j in subs if j!=s) for c in cs}
            c=choose(cs,score)
            selected[s]=avg[s][c]
            folds.append(dict(family=fam,subject=s,candidate=label(c),training_ba=score[c],heldout_ba=avg[s][c]))
        summary.append(dict(family=fam,best_full=label(best),full_fitted_ba=full[best],
                            loso_ba=mean(selected.values()),strongest_fixed=strongest,
                            strongest_fixed_ba=fixed_mean[strongest]))
        for control,base in fixed_mean.items():
            delta=[selected[s]-fixed_avg[s][control] for s in subs]
            m,lo,hi=interval(delta)
            contrasts.append(dict(family=fam,control=control,control_ba=base,loso_ba=mean(selected.values()),
                delta=m,ci_low=lo,ci_high=hi,positive=sum(v>1e-9 for v in delta),
                flat=sum(abs(v)<=1e-9 for v in delta),negative=sum(v< -1e-9 for v in delta)))
            for s,v in zip(subs,delta):
                subject_rows.append(dict(family=fam,control=control,subject=s,delta=v))
    OUT.mkdir(parents=True,exist_ok=True)
    csvout("grid_seed_metrics.csv",rows); csvout("selection_folds.csv",folds)
    csvout("summary.csv",summary); csvout("fixed_contrasts.csv",contrasts)
    csvout("paired_subjects.csv",subject_rows); csvout("source_audit.csv",audit)
    lines=["# MI-001 独立四窗 W 确定性版本调参","",
        "每被试先平均三种子 BA。留一折用其他被试选参，外测未使用。新版本所有候选均使用本版教师轨迹。原目标与辅助 CE 扩展分别选择。全体拟合最高值仅供描述。","",
        "| 目标 | 全体最高候选 | 全体拟合 BA | 留一 BA | 最强固定对照 | 对照 BA |",
        "|---|---|---:|---:|---|---:|"]
    for r in summary:
        lines.append(f"| {r['family']} | {r['best_full']} | {r['full_fitted_ba']:.2f} | {r['loso_ba']:.2f} | {strongest} | {r['strongest_fixed_ba']:.2f} |")
    lines+=["","## 固定对照配对比较","","| 目标 | 对照 | Δ pp [95% 区间] | 正/平/负 |","|---|---|---:|---|"]
    for r in contrasts:
        lines.append(f"| {r['family']} | {r['control']} | {r['delta']:.2f} [{r['ci_low']:.2f}, {r['ci_high']:.2f}] | {r['positive']}/{r['flat']}/{r['negative']} |")
    lines+=["","区间为被试配对双侧 t 区间，未经多重比较校正。固定 Linear 对照使用离线教师目标，独立 W 使用在线目标。确定性版本与旧版教师数值轨迹可能不同，旧版候选未混入搜索。协议差异限制机制归因。逐折选择、所有候选和来源哈希见 CSV。"]
    (OUT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print("Verified",len(audit),"groups",OUT,flush=True)
if __name__=="__main__": main()

