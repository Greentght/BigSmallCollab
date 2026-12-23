"""Offline six-rate selection for the final independent-W sweep."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import csv,math
from statistics import mean
from pathlib import Path
import numpy as np
from experiments.bidir import wcc_mi_perwin_backbone_lr as a
from experiments.bidir import report_wcc_mi_perwin_sweep_v2b as r
from experiments.bidir import wcc_linear_aggregate as linear
from experiments.storage import REPORTS_ROOT,require_report_output
OUT=require_report_output(REPORTS_ROOT/"wcc_mi_perwin_backbone_lr_v1"/"report.md").parent
LRS=(.001,)+a.LRS
ALPHAS=a.base.v1.ALPHAS
BASE=(.001,.9)
def choose(candidates,scores):
    best=max(scores[c] for c in candidates)
    return min((c for c in candidates if abs(scores[c]-best)<1e-9),
        key=lambda c:(c!=BASE,c[0]!=.001,abs(math.log(c[0]/.001)),abs(c[1]-.9),c))
def write(name,rows):
    with (OUT/name).open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def main():
    doc=r.read(a.ROOT/"manifest.json")
    identity=a.h.f.digest(doc)
    old_id=a.h.f.digest(r.read(a.base.ROOT/"manifest.json"))
    r.check(doc["code_sha"]==r.sha(Path(a.__file__)),"Code changed")
    r.check(doc["source_identity"]==old_id,"V2b identity changed")
    vals={}; controls={}; grid=[]; audit=[]
    for job in a.base.v1.jobs():
        ds,s,z=job
        d=a.directory(job); old=a.base.directory(job); lin=linear.directory(job)
        ev=r.verify(d); prev=r.verify(old); le=r.verify(lin)
        r.check(a.valid(job,identity) and a.base.valid(job,old_id),"Invalid result")
        r.check(ev["v2b_completion_sha"]==r.sha(old/"completion.json"),"V2b completion changed")
        r.check(ev["source"]==prev["source"]==le["source"] and
                ev["train"]==prev["train"]==le["train"] and ev["val"]==prev["val"]==le["val"],
                "Split mismatch")
        r.check(ev["teacher"]["trace"]["target_sha256"]==prev["teacher"]["trace"]["target_sha256"]
                and ev["teacher"]["final_rng_sha"]==prev["teacher"]["final_rng_sha"],"Teacher mismatch")
        with np.load(d/"predictions.npz",allow_pickle=False) as n, \
             np.load(old/"predictions.npz",allow_pickle=False) as p, \
             np.load(lin/"predictions.npz",allow_pickle=False) as q:
            y=n["y"]
            for v in (p,q):
                r.check(np.array_equal(y,v["y"]) and np.array_equal(n["uids"],v["uids"]),"UID mismatch")
            r.check(n["uids"].astype(str).tolist()==ev["val"],"UID provenance")
            scores={}
            for lr in LRS:
                if lr==.001:
                    key=a.base.v1.tag(("original_objective",1.,.25,4.,0.)); src=p
                else: key=a.tag(lr); src=n
                for alpha in ALPHAS:
                    score=r.ba(y,(1-alpha)*src[key+"_main"]+alpha*src[key+"_aux"])
                    scores[lr,alpha]=score
                    grid.append(dict(subject=s,seed=z,backbone_lr=lr,head_lr=.001,kd=.25,
                                     temperature=4,aux_ce=0,alpha=alpha,ba=score))
            controls[s,z]=r.ba(y,q["ifnet_learned_aux"])
            vals[s,z]=scores
        audit.append(dict(subject=s,seed=z,new_sha=r.sha(d/"completion.json"),
            v2b_sha=r.sha(old/"completion.json"),fixed_linear_sha=r.sha(lin/"completion.json"),
            target_sha=ev["teacher"]["trace"]["target_sha256"],rng_sha=ev["teacher"]["final_rng_sha"]))
    subs=range(1,10); seeds=(666,667,668)
    avg={s:{c:mean(vals[s,z][c] for z in seeds) for c in vals[s,666]} for s in subs}
    fixed={s:mean(controls[s,z] for z in seeds) for s in subs}
    fixed_mean=mean(fixed.values())
    modes={"alpha_0p9":[(lr,.9) for lr in LRS],"alpha_1":[(lr,1.) for lr in LRS],
           "joint":[(lr,alpha) for lr in LRS for alpha in ALPHAS]}
    summary=[]; folds=[]; pairs=[]
    for mode,cs in modes.items():
        full={c:mean(avg[s][c] for s in subs) for c in cs}
        best=choose(cs,full)
        held={}
        for s in subs:
            train={c:mean(avg[j][c] for j in subs if j!=s) for c in cs}
            c=choose(cs,train); held[s]=avg[s][c]
            folds.append(dict(mode=mode,subject=s,backbone_lr=c[0],alpha=c[1],
                              selection_ba=train[c],heldout_ba=avg[s][c],fixed_ba=fixed[s]))
        delta=[held[s]-fixed[s] for s in subs]
        m,lo,hi=r.interval(delta)
        summary.append(dict(mode=mode,best_backbone_lr=best[0],best_alpha=best[1],
            full_fitted_ba=full[best],loso_ba=mean(held.values()),fixed_linear_aux_ba=fixed_mean,
            delta=m,ci_low=lo,ci_high=hi))
        for s in subs: pairs.append(dict(mode=mode,subject=s,selected_ba=held[s],fixed_ba=fixed[s],delta=held[s]-fixed[s]))
    OUT.mkdir(parents=True,exist_ok=True)
    for name,rows in (("grid_seed_metrics.csv",grid),("summary.csv",summary),("selection_folds.csv",folds),
                      ("paired_subjects.csv",pairs),("source_audit.csv",audit)):
        write(name,rows)
    lines=["# MI-001 独立 W 骨干学习率实验","",
       "固定头 LR=0.001、KD=0.25、T=4、辅助 CE=0。骨干 LR 包含复用的 0.001 基线。",
       "每被试先平均三个种子的 BA。留一折只用其他被试选参。全体拟合最高值仅作描述。",
       "固定对照为历史 Linear 自学辅助头，逐组核对 UID、标签和划分。外测未使用。","",
       "| 选择范围 | 最佳骨干 LR | α | 全体拟合 BA | 留一 BA | 固定对照 BA | 留一差值 pp |",
       "|---|---:|---:|---:|---:|---:|---:|"]
    for q in summary:
        lines.append(f"| {q['mode']} | {q['best_backbone_lr']:g} | {q['best_alpha']:g} | {q['full_fitted_ba']:.4f} | {q['loso_ba']:.4f} | {q['fixed_linear_aux_ba']:.4f} | {q['delta']:.4f} |")
    lines+=["","差值区间为被试配对双侧 95% t 区间，未经多重比较校正。完整精度、各折选参和来源哈希见 CSV。"]
    (OUT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print("Verified",len(audit),"groups",len(grid),"seed/candidate/alpha rows",OUT,flush=True)
if __name__=="__main__": main()

