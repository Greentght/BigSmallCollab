"""Summarize fixed calibration-only structure screening results."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
import csv
from pathlib import Path
import numpy as np
from scipy.stats import t
R=Path("results/mi_structure_probes_20261216")
T=("cbramod","neurogpt","mirepnet"); S=("ifnet","eegnet","adfcnn")
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def write(name,rows):
    with (R/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def stat(a):
    a=np.asarray(a,float); n=len(a); m=float(a.mean()); h=float(t.ppf(.975,n-1)*a.std(ddof=1)/np.sqrt(n)) if n>1 else float("nan")
    return dict(mean=m,ci_low=m-h,ci_high=m+h,positive=int((a>1e-9).sum()),zero=int((abs(a)<=1e-9).sum()),negative=int((a< -1e-9).sum()),n=n)
def bysub(rows,key):
    return [np.mean([float(r[key]) for r in rows if int(r["subject"])==s]) for s in range(1,10)]
def main():
    rd=read(R/"readout_folds.csv"); pc=read(R/"physical_classification_folds.csv"); pairs=read(R/"pair_classification_folds.csv")
    assert len(rd)==486 and len(pc)==27 and len(pairs)==243
    rs=[]; rp=[]; cs=[]; ps=[]; decisions=[]; subject_pairs=[]
    metrics=("R2","Q","pearson","mse","shuffle_Q","Q_minus_shuffle")
    for m in T+S:
      for target in ("P","R","J"):
        rows=[r for r in rd if r["model"]==m and r["target"]==target]; assert len(rows)==27
        for metric in metrics:
            vals=bysub(rows,metric); rs.append(dict(model=m,target=target,metric=metric,feature_dim=rows[0]["feature_dim"],**stat(vals)))
            for s,val in enumerate(vals,1):rp.append(dict(subject=s,model=m,target=target,metric=metric,value=val))
    for metric in ("P","PR","PRJ","J_increment"):
        cs.append(dict(metric=metric,**stat(bysub(pc,metric))))
    for teacher in T:
      for student in S:
        rows=[r for r in pairs if r["teacher"]==teacher and r["student"]==student]; assert len(rows)==27
        ms=("H","H_J","H_predJS","H_predJT","real_increment","self_increment","teacher_increment")
        for metric in ms:
            vals=bysub(rows,metric); ps.append(dict(teacher=teacher,student=student,metric=metric,**stat(vals)))
        tq=bysub([r for r in rd if r["model"]==teacher and r["target"]=="J"],"Q")
        sq=bysub([r for r in rd if r["model"]==student and r["target"]=="J"],"Q")
        tsh=bysub([r for r in rd if r["model"]==teacher and r["target"]=="J"],"Q_minus_shuffle")
        diff=np.array(tq)-sq; inc=bysub(rows,"teacher_increment")
        for i in range(9):
            subject_pairs.append(dict(subject=i+1,teacher=teacher,student=student,Q_T=tq[i],Q_S=sq[i],Q_difference=diff[i],Q_T_minus_shuffle=tsh[i],**{k:bysub(rows,k)[i] for k in ms}))
        gate1=float(np.mean(bysub(pc,"J_increment")))>0
        gate2=float(np.mean(tq))>0 and float(np.mean(tsh))>0 and int((diff>0).sum())>=6 and float(diff.mean())>0
        gate3=float(np.mean(inc))>0
        decisions.append(dict(teacher=teacher,student=student,physical_gate=gate1,readout_gate=gate2,classification_gate=gate3,teacher_Q=np.mean(tq),student_Q=np.mean(sq),Q_difference=diff.mean(),Q_votes=int((diff>0).sum()),teacher_Q_minus_shuffle=np.mean(tsh),teacher_BA_increment=np.mean(inc),BA_votes=int((np.array(inc)>1e-9).sum()),passed=gate1 and gate2 and gate3))
    write("readout_summary.csv",rs);write("readout_subjects.csv",rp);write("physical_summary.csv",cs)
    write("pair_summary.csv",ps);write("pair_subjects.csv",subject_pairs);write("screening.csv",decisions)
    old=read(Path("results/mi_discriminative_complementarity_001_3seed_v1/analysis/metric_records.csv"))
    # Verify the student probe values against the earlier cached analysis.
    oldmap={(r["subject"],r["seed"],r["teacher"],r["student"]):float(r["probe_student"]) for r in old}
    err=max(abs(float(r["H"])-oldmap[(r["subject"],r["seed"],r["teacher"],r["student"])]) for r in pairs)
    assert err<1e-8,err
    print("BASELINE_MAX_ERROR",err)
    for d in decisions: print(d)
    print("PHYSICAL",cs)
if __name__=="__main__":main()

