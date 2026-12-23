"""Export audited C grid predictions and paired subject summaries."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import argparse,csv,hashlib,json,math
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import t as student_t
BASE=Path("/data1/llx/BigSmallcollab/results/bidir")
ROOTS=[BASE/"wcc_linear_alignment_grid_outer_v4",BASE/"wcc_linear_alignment_grid_erp_mirepnet_v4"]
OUT=Path(__file__).resolve().parents[2]/"results/wcc_linear_alignment_grid_outer_report_v1"
DATA={"BNCI2014001":9,"BNCI2014008":8,"Nakanishi2015":10}
ALPHA={"BNCI2014001":.8,"BNCI2014008":0.,"Nakanishi2015":.7}
STUDENTS=("ifnet","eegnet","adfcnn")
SEEDS=(666,667,668)
def read(p): return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""): h.update(chunk)
    return h.hexdigest()
def check(v,msg):
    if not v: raise ValueError(msg)
def metric(y,z):
    check(z.ndim==2 and len(z)==len(y) and np.isfinite(z).all(),"invalid logits")
    p=z.argmax(1)
    return 100*float(np.mean([(p[y==c]==c).mean() for c in np.unique(y)]))
def write(name,rows):
    if not rows: return
    with (OUT/name).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def interval(a):
    a=np.asarray(a,dtype=float); mean=float(a.mean())
    if len(a)<2:return mean,float("nan"),float("nan")
    h=float(student_t.ppf(.975,len(a)-1)*a.std(ddof=1)/math.sqrt(len(a)))
    return mean,mean-h,mean+h
def main(dataset=None):
    OUT.mkdir(parents=True,exist_ok=True)
    selected=[dataset] if dataset else list(DATA)
    rows=[]; seen={}; ce_seen={}; audit={}
    for ds in selected:
        teachers=("neurogpt","cbramod","mirepnet")
        for teacher in teachers:
            root=ROOTS[1] if teacher=="mirepnet" and ds!="BNCI2014001" else ROOTS[0]
            man=read(root/"manifest.json")
            identity=hashlib.sha256(json.dumps(man,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
            for subject in range(1,DATA[ds]+1):
                for seed in SEEDS:
                    folder=root/"runs"/teacher/ds/f"s{subject}_seed{seed}"
                    check((folder/"completion.json").exists(),f"missing {folder}")
                    check(read(folder/"completion.json")=={k:sha(folder/k) for k in ("evaluation.json","predictions.npz")},f"corrupt {folder}")
                    rec=read(folder/"evaluation.json")
                    check(rec["identity"]==identity and rec["job"]==[teacher,ds,subject,seed],f"identity {folder}")
                    with np.load(folder/"predictions.npz",allow_pickle=False) as z:
                        y=z["y"]; uid=z["uids"].astype(str)
                        check(len(uid)==len(set(uid))==len(y),"UID duplicates")
                        key=(ds,subject,seed)
                        uidkey=(tuple(uid),tuple(y))
                        if key in seen:check(seen[key]==uidkey,"split mismatch")
                        else:seen[key]=uidkey
                        tb=metric(y,z["teacher"])
                        for student in STUDENTS:
                            ce=z[student+"_ce"]; cekey=key+(student,)
                            if cekey in ce_seen:check(np.array_equal(ce_seen[cekey],ce),"CE mismatch across teachers")
                            else:ce_seen[cekey]=ce.copy()
                            cb=metric(y,ce); main=z[student+"_main"]; aux=z[student+"_aux"]
                            alpha=ALPHA[ds]
                            score=metric(y,(1-alpha)*main+alpha*aux)
                            rows.append(dict(dataset=ds,teacher=teacher,student=student,subject=subject,seed=seed,
                                alpha=alpha,teacher_ba_pct=tb,ce_ba_pct=cb,main_ba_pct=metric(y,main),
                                aux_ba_pct=metric(y,aux),c_ba_pct=score,delta_pp=score-cb,source=str(folder),
                                student_source=json.dumps(rec["students"][student],ensure_ascii=False,sort_keys=True)))
        audit[ds]=dict(expected_c=DATA[ds]*len(teachers)*len(STUDENTS)*len(SEEDS),completed_c=sum(r["dataset"]==ds for r in rows),
            expected_unique_ce=DATA[ds]*9,completed_unique_ce=len([k for k in ce_seen if k[0]==ds]))
    keys={(r["dataset"],r["teacher"],r["student"],r["subject"],r["seed"]) for r in rows}
    expected={(d,t,s,i,z) for d in selected for t in ("neurogpt","cbramod","mirepnet")
              for s in STUDENTS for i in range(1,DATA[d]+1) for z in SEEDS}
    check(len(keys)==len(rows) and keys==expected,"unique C coverage mismatch")
    for d in selected:
        check(audit[d]["completed_c"]==audit[d]["expected_c"],"C coverage mismatch")
        check(audit[d]["completed_unique_ce"]==audit[d]["expected_unique_ce"],"CE coverage mismatch")
    groups=defaultdict(list)
    for r in rows:groups[(r["dataset"],r["teacher"],r["student"])].append(r)
    summaries=[]; seeds=[]; subjects=[]
    for (ds,teacher,student),rs in sorted(groups.items()):
        subj=defaultdict(list)
        for r in rs:subj[r["subject"]].append(r)
        deltas=[]
        for s,rr in sorted(subj.items()):
            check({r["seed"] for r in rr}==set(SEEDS),"seed coverage")
            delta=float(np.mean([r["delta_pp"] for r in rr])); deltas.append(delta)
            subjects.append(dict(dataset=ds,teacher=teacher,student=student,subject=s,
                teacher_ba_pct=np.mean([r["teacher_ba_pct"] for r in rr]),
                ce_ba_pct=np.mean([r["ce_ba_pct"] for r in rr]),
                c_ba_pct=np.mean([r["c_ba_pct"] for r in rr]),delta_pp=delta))
        mean,lo,hi=interval(deltas)
        summaries.append(dict(dataset=ds,teacher=teacher,student=student,alpha=ALPHA[ds],
            n_subjects=len(subj),n_seeds=3,teacher_ba_pct=np.mean([r["teacher_ba_pct"] for r in rs]),
            ce_ba_pct=np.mean([r["ce_ba_pct"] for r in rs]),c_ba_pct=np.mean([r["c_ba_pct"] for r in rs]),
            main_ba_pct=np.mean([r["main_ba_pct"] for r in rs]),aux_ba_pct=np.mean([r["aux_ba_pct"] for r in rs]),
            delta_pp=mean,ci95_low_pp=lo,ci95_high_pp=hi,
            wins=sum(v>1e-9 for v in deltas),ties=sum(abs(v)<=1e-9 for v in deltas),losses=sum(v< -1e-9 for v in deltas)))
        for seed in SEEDS:
            rr=[r for r in rs if r["seed"]==seed]
            seeds.append(dict(dataset=ds,teacher=teacher,student=student,seed=seed,
                teacher_ba_pct=np.mean([r["teacher_ba_pct"] for r in rr]),
                ce_ba_pct=np.mean([r["ce_ba_pct"] for r in rr]),c_ba_pct=np.mean([r["c_ba_pct"] for r in rr]),
                delta_pp=np.mean([r["delta_pp"] for r in rr])))
    suffix="" if dataset is None else "_"+dataset
    for name,values in (("fold_metrics",rows),("summary",summaries),("seed_summary",seeds),("subject_metrics",subjects)):
        write(name+suffix+".csv",values)
    (OUT/("coverage_audit"+suffix+".json")).write_text(json.dumps(audit,indent=2))
    lines=["# C 方法外测汇总","",
      "BA 为百分比。C 使用冻结的融合权重。差值单位为百分点。每人先平均三种子，再计算配对 t 区间和胜平负，容差 1e-9。区间为描述性区间。",
      "MI 第三教师为 MIRepNet，P300 和 SSVEP 的 MIRepNet 为首次迁移，使用校准集 EA、标准通道插值及对应任务频段。各任务分别汇总。","",
      "|任务|教师|学生|教师 BA|Only CE BA|C BA|差值 [95% CI]|胜/平/负|",
      "|---|---|---|---:|---:|---:|---:|---:|"]
    for r in summaries:
        lines.append(f'|{r["dataset"]}|{r["teacher"]}|{r["student"]}|{r["teacher_ba_pct"]:.2f}|{r["ce_ba_pct"]:.2f}|{r["c_ba_pct"]:.2f}|{r["delta_pp"]:+.2f} [{r["ci95_low_pp"]:+.2f}, {r["ci95_high_pp"]:+.2f}]|{r["wins"]}/{r["ties"]}/{r["losses"]}|')
    (OUT/("report"+suffix+".md")).write_text("\n".join(lines)+"\n")
    print("exported",selected,len(rows),OUT,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--dataset",choices=list(DATA)); a=p.parse_args(); main(a.dataset)

