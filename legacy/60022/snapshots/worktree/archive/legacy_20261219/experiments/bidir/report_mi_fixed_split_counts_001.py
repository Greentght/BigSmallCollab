"""Readable fixed-split counts, derived from sealed analysis tables."""
import csv,json,time
from collections import defaultdict
from pathlib import Path
from experiments.storage import require_report_output

D="mi_fixed_split_stability_001_10seed_v1"
OUT=Path("results")/D/"analysis"
MODELS=("cbramod","mirepnet","neurogpt","ifnet","eegnet","adfcnn")

def read(name):
    with (OUT/name).open(newline="",encoding="utf-8") as f:return list(csv.DictReader(f))

def write(name,rows):
    p=require_report_output(OUT/name)
    if p.exists():raise ValueError("Output already exists: "+str(p))
    with p.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    while not (OUT/"audit.json").is_file():
        print("Waiting for sealed main analysis",flush=True);time.sleep(60)
    audit=json.loads((OUT/"audit.json").read_text())
    if audit.get("status")!="PASS" or audit.get("uids")!=126:raise ValueError("Main analysis not sealed")
    counts=defaultdict(dict);labels={}
    for r in read("uid_model_counts.csv"):
        k=(int(r["subject"]),r["uid"]);m=r["model"];v=int(r["correct_of_10"]);y=int(r["true_label"])
        if m not in MODELS or m in counts[k] or not 0<=v<=10:raise ValueError("Invalid model count")
        counts[k][m]=v
        if k in labels and labels[k]!=y:raise ValueError("Inconsistent label")
        labels[k]=y
    groups={(int(r["subject"]),r["uid"]):r for r in read("uid_group_counts.csv")}
    anypair=defaultdict(lambda:[False,False])
    for r in read("uid_pair_thresholds.csv"):
        if r["threshold"]!="8_2":continue
        k=(int(r["subject"]),r["uid"])
        anypair[k][0]|=bool(int(r["teacher_direction"]))
        anypair[k][1]|=bool(int(r["student_direction"]))
    if len(counts)!=126 or set(counts)!=set(groups):raise ValueError("UID coverage mismatch")
    wide=[];subject_ba=[]
    for sub in range(1,10):
        keys=sorted(k for k in counts if k[0]==sub)
        if len(keys)!=14:raise ValueError("Subject coverage")
        for idx,k in enumerate(keys,1):
            c=counts[k];g=groups[k]
            if set(c)!=set(MODELS):raise ValueError("Model coverage")
            a=any(c[t]>=8 and c[s]<=2 for t in MODELS[:3] for s in MODELS[3:])
            b=any(c[s]>=8 and c[t]<=2 for t in MODELS[:3] for s in MODELS[3:])
            if [a,b]!=anypair[k]:raise ValueError("Pair flag mismatch")
            wide.append(dict(subject=sub,trial_index=idx,hand=("left" if labels[k]==0 else "right"),
                **{m+"_correct_of_10":c[m] for m in MODELS},
                teacher_correct_of_30=int(g["teacher_correct_of_30"]),student_correct_of_30=int(g["student_correct_of_30"]),
                teacher_any_pair_8_2=int(a),student_any_pair_8_2=int(b),
                teacher_group_24_6=int(g["teacher_group_strict"]),student_group_24_6=int(g["student_group_strict"]),
                teacher_majority_2of3=int(g["teacher_majority"]),student_majority_2of3=int(g["student_majority"]),
                teacher_all_3of3=int(g["teacher_all3"]),student_all_3of3=int(g["student_all3"])))
        for m in MODELS:
            perhand=[[counts[k][m] for k in keys if labels[k]==y] for y in (0,1)]
            if any(not v for v in perhand):raise ValueError("Missing hand")
            ba=50*sum(sum(v)/(10*len(v)) for v in perhand)
            subject_ba.append(dict(subject=sub,model=m,mean_ba_percent=ba))
    model_ba=[dict(model=m,mean_ba_percent=sum(r["mean_ba_percent"] for r in subject_ba if r["model"]==m)/9,
                   n_subjects=9,n_seeds=10) for m in MODELS]
    write("readable_uid_counts.csv",wide)
    write("model_subject_mean_ba.csv",subject_ba)
    write("model_mean_ba.csv",model_ba)
    print("Counts and BA PASS",flush=True)

if __name__=="__main__":main()

