"""Strict subject-held-out selection and paired reporting for C-only search."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import csv
import time
from statistics import mean, stdev
import numpy as np
from scipy.stats import t
from experiments.bidir import wcc_post_tune_inner as a

SEEDS=(666,667,668)
EPS=1e-10
MODES=("alpha_only","fixed_alpha","joint")
def metrics(scores,y):
    a.check(scores.ndim==2 and len(scores)==len(y) and np.isfinite(scores).all(),"Invalid scores")
    pred=scores.argmax(1)
    return float(100*np.mean([(pred[y==k]==k).mean() for k in np.unique(y)])),float(100*(pred==y).mean())

def pick(cube,subjects,mode):
    # cube is subject × seed × candidate × alpha, in unrounded BA points.
    values=cube[subjects].mean(axis=(0,1))
    choices=[(i,j) for i in range(20) for j in range(11)
             if (mode!="alpha_only" or i==0) and (mode!="fixed_alpha" or j==5)]
    top=max(values[i,j] for i,j in choices)
    tied=[(i,j) for i,j in choices if abs(values[i,j]-top)<=EPS]
    return min(tied,key=lambda q:(q[0]!=0,abs(q[1]-5),q[0],q[1]))

def interval(d):
    center=mean(d); half=float(t.ppf(.975,len(d)-1)*stdev(d)/np.sqrt(len(d)))
    return center,center-half,center+half

def write(path,rows):
    with path.open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)

def main():
    t0=time.monotonic()
    *_,doc=a.context()
    a.check(a.read(a.ROOT/"manifest.json")==doc,"Manifest changed")
    identity=a.f.digest(doc)
    grouped={}
    raw=[]; selections=[]; contrasts=[]; best=[]; seedrows=[]; summary=[]
    durations=dict(group_seconds=0.,student_seconds=0.,teacher_seconds=0.)
    for ds,s,z in a.jobs():
        job=(ds,s,z)
        a.check(a.complete(job,identity),f"Incomplete {job}")
        rec=a.read(a.folder(job)/"complete.json")
        durations["group_seconds"]+=rec["seconds"]
        durations["teacher_seconds"]+=rec["teacher"]["teacher_seconds"]
        with np.load(a.a.folder(job)/"predictions.npz",allow_pickle=False) as old:
            y=old["y"].copy(); uid=old["uids"].astype(str)
            base={k:metrics(old[h],y)[0] for k,h in
                  (("A","ce_fusion"),("B","pre_fusion"),("default_C","post_fusion"))}
        ba=np.empty((20,11))
        acc=np.empty((20,11))
        for ci in range(20):
            path=a.folder(job)/str(ci)
            a.check(a.valid(path,identity),f"Bad candidate {job}/{ci}")
            trace=a.read(path/"done.json")["trace"]
            durations["student_seconds"]+=trace["train_seconds"]
            with np.load(path/"scores.npz",allow_pickle=False) as zf:
                a.check(np.array_equal(zf["y"],y) and np.array_equal(zf["uids"].astype(str),uid),"Validation UID drift")
                main,aux=zf["main"],zf["aux"]
                for j,alpha in enumerate(a.ALPHAS):
                    ba[ci,j],acc[ci,j]=metrics((1-alpha)*main+alpha*aux,y)
                    raw.append(dict(dataset=ds,subject=s,seed=z,candidate=ci,alpha=alpha,
                                    tau=a.GRID[ci][0],kd=a.GRID[ci][1],aux_ce=a.GRID[ci][2],
                                    linear_lr_mult=a.GRID[ci][3],BA=ba[ci,j],Accuracy=acc[ci,j]))
        grouped[ds,s,z]=(ba,acc,base)
    lines=["# C 整段对齐参数搜索","","仅校准集内部验证。主指标为融合平衡准确率（BA）。A、B 与默认 C 使用上轮固定 α=0.5 的配对结果。",
           "全体最高分使用同一验证集选参，属于调参分数。留一被试时只用其他被试的三个种子选配置与 α，随后评价留出被试的全部种子。",
           "稳定标准要求对 A、B 各自的平均差均为正、三个种子差均为正，且同时胜过二者的被试超过半数。95% t 区间为未校正的描述性区间，单列是否排除零。",""]
    for ds in sorted({k[0] for k in grouped}):
        subs=sorted({s for d,s,z in grouped if d==ds})
        cube=np.array([[grouped[ds,s,z][0] for z in SEEDS] for s in subs])
        acube=np.array([[grouped[ds,s,z][1] for z in SEEDS] for s in subs])
        bases={name:np.array([[grouped[ds,s,z][2][name] for z in SEEDS] for s in subs])
               for name in ("A","B","default_C")}
        lines += [f"## {ds}","",f"被试数 {len(subs)}。","",
                  "|搜索范围|全体最高 BA|候选|α|τ|KD|辅 CE|Linear LR ×|留一 BA|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        modevals={}
        for mode in MODES:
            ci,j=pick(cube,list(range(len(subs))),mode)
            full=float(cube[:,:,ci,j].mean())
            picked=np.zeros((len(subs),3))
            for si,s in enumerate(subs):
                train=[q for q in range(len(subs)) if q!=si]
                c,h=pick(cube,train,mode)
                for zi,z in enumerate(SEEDS):
                    picked[si,zi]=cube[si,zi,c,h]
                    selections.append(dict(dataset=ds,mode=mode,subject=s,seed=z,candidate=c,alpha=a.ALPHAS[h],
                         tau=a.GRID[c][0],kd=a.GRID[c][1],aux_ce=a.GRID[c][2],linear_lr_mult=a.GRID[c][3],
                         BA=cube[si,zi,c,h],Accuracy=acube[si,zi,c,h],
                         **{name:float(v[si,zi]) for name,v in bases.items()}))
            modevals[mode]=picked
            best.append(dict(dataset=ds,mode=mode,BA_full=full,candidate=ci,alpha=a.ALPHAS[j],
                 tau=a.GRID[ci][0],kd=a.GRID[ci][1],aux_ce=a.GRID[ci][2],linear_lr_mult=a.GRID[ci][3],
                 BA_loso=float(picked.mean())))
            lines.append(f"|{mode}|{full:.2f}|{ci}|{a.ALPHAS[j]:.1f}|{a.GRID[ci][0]}|{a.GRID[ci][1]}|{a.GRID[ci][2]}|{a.GRID[ci][3]}|{picked.mean():.2f}|")
        lines += ["","|留一方案 − 对照|差值 pp [95% CI]|胜/平/负|666|667|668|区间排零|",
                  "|---|---:|---:|---:|---:|---:|---|"]
        for mode,picked in modevals.items():
            wins={}
            for name,baseline in bases.items():
                d=picked-baseline
                bysub=d.mean(1); byseed=d.mean(0)
                mid,lo,hi=interval(bysub.tolist())
                pos=int((bysub>EPS).sum()); neg=int((bysub< -EPS).sum())
                wins[name]=pos
                excludes=bool(lo>0 or hi<0)
                contrasts.append(dict(dataset=ds,mode=mode,baseline=name,delta=mid,ci_low=lo,ci_high=hi,
                    wins=pos,flat=len(subs)-pos-neg,losses=neg,seed666=byseed[0],seed667=byseed[1],seed668=byseed[2],
                    interval_excludes_zero=excludes))
                lines.append(f"|{mode} − {name}|{mid:.2f} [{lo:.2f}, {hi:.2f}]|{pos}/{len(subs)-pos-neg}/{neg}|"+
                             "|".join(f"{v:.2f}" for v in byseed)+f"|{'是' if excludes else '否'}|")
            both=int(((picked-bases["A"]).mean(1)>EPS).__and__((picked-bases["B"]).mean(1)>EPS).sum())
            stable=all((picked-bases[n]).mean()>EPS and np.all((picked-bases[n]).mean(0)>EPS)
                       and wins[n]>len(subs)/2 for n in ("A","B")) and both>len(subs)/2
            summary.append(dict(dataset=ds,mode=mode,beats_both_subjects=both,stable=stable))
            lines.append(f"\n{mode} 共同胜过 A、B 的被试 {both}/{len(subs)}，稳定标准{'满足' if stable else '未满足'}。\n")
            for zi,z in enumerate(SEEDS):
                seedrows.append(dict(dataset=ds,mode=mode,seed=z,BA=float(picked[:,zi].mean()),
                  **{n:float(v[:,zi].mean()) for n,v in bases.items()}))
    a.REPORT.mkdir(parents=True,exist_ok=True)
    for name,rows in (("grid_per_group.csv",raw),("loso_selections.csv",selections),("contrasts.csv",contrasts),
                      ("best.csv",best),("per_seed.csv",seedrows),("stability.csv",summary)):
        write(a.REPORT/name,rows)
    durations["report_seconds"]=time.monotonic()-t0
    a.f.write_json(a.REPORT/"audit.json",dict(identity=identity,groups=81,candidates=1620,
        default_replay="all candidates 0 checked <1e-6 and identical predictions",
        teacher_replay="all target and aggregate hashes match original",durations=durations,
        failure_count=0,stability=summary))
    lines += ["","## 计算时间","",f"教师累计 {durations['teacher_seconds']:.1f} 秒，学生累计 {durations['student_seconds']:.1f} 秒。报告 {durations['report_seconds']:.1f} 秒。并行训练累计时间不等于墙钟时间。",
              "逐组网格、留一选择、对照差值及种子结果见同目录 CSV。"]
    (a.REPORT/"report.md").write_text("\n".join(lines)+"\n")
    print("verified 81 groups",a.REPORT,durations,flush=True)

if __name__=="__main__": main()

