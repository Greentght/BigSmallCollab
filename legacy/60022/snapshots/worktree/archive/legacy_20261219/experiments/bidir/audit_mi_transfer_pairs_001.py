"""Paired calibration-inner transfer contrasts from completed evaluations."""
import csv,hashlib,itertools,json,math
from collections import defaultdict
from pathlib import Path
from scipy.stats import t as tdist
from experiments.storage import require_report_output

BASE=Path("/data1/llx/BigSmallcollab/results/bidir")
FIVE="wcc_five_arm_001_9pair_3seed_v1"
TEMP="wcc_temporal_regularization_001_9pair_3seed_v2"
REL=Path("results/mi_within_class_relations_001_seed666_v1")
OUT=Path("results/mi_transfer_pair_audit_001_v1")
T=("cbramod","mirepnet","neurogpt")
S=("ifnet","eegnet","adfcnn")
SEEDS=(666,667,668)
CONTRASTS=(("B","L"),("B","I"),("D","C"),("D","I"),("B","J"),("L","I"),("R","I"),("R","S"))
EPS=1e-10
HASHES={}

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def readj(p):
    if not p.is_file():raise ValueError("Missing "+str(p))
    HASHES[str(p)]=sha(p)
    return json.loads(p.read_text())
def csvread(p):
    HASHES[str(p)]=sha(p)
    with p.open(encoding="utf-8",newline="") as f:return list(csv.DictReader(f))
def write(name,rows):
    p=require_report_output(OUT/name);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def identity(a,sub,seed,teacher):
    if a["dataset"]!="BNCI2014001" or int(a["subject"])!=sub or int(a["seed"])!=seed:
        raise ValueError("Fold identity mismatch")
    if str(a.get("teacher","")).lower()!=teacher:raise ValueError("Teacher identity mismatch")
    if "inner" not in a["scope"].lower() and "calibration" not in a["scope"].lower():raise ValueError("Unexpected scope")
def metric(m):
    v=float(m["fused"]["balanced_accuracy_percent"])
    if not math.isfinite(v) or not 0<=v<=100:raise ValueError("Invalid BA")
    return v
def fold(exp,sub,seed,teacher):
    return readj(BASE/exp/"runs"/"BNCI2014001"/f"s{sub}_seed{seed}"/teacher/"evaluation.json")
def flip_p(v):
    obs=abs(math.fsum(v)/len(v))
    return sum(abs(math.fsum(a*b for a,b in zip(v,sgn))/len(v))>=obs-EPS
               for sgn in itertools.product((-1,1),repeat=len(v)))/(2**len(v))
def holm(rows):
    ix=sorted(range(len(rows)),key=lambda i:rows[i]["p_signflip"]);run=0.
    for rank,i in enumerate(ix):
        run=max(run,(len(rows)-rank)*rows[i]["p_signflip"]);rows[i]["holm_p"]=min(1.,run)
def stats(v):
    n=len(v);mean=math.fsum(v)/n
    sd=math.sqrt(math.fsum((z-mean)**2 for z in v)/(n-1))
    half=float(tdist.ppf(.975,n-1))*sd/math.sqrt(n)
    return dict(mean_pp=mean,ci95_low=mean-half,ci95_high=mean+half,
                positive=sum(z>EPS for z in v),tie=sum(abs(z)<=EPS for z in v),
                negative=sum(z< -EPS for z in v),p_signflip=flip_p(v))
def main():
    vals={};identity_checks=0;order_mismatches=[]
    for sub,seed in itertools.product(range(1,10),SEEDS):
        none=fold(TEMP,sub,seed,"none");identity(none,sub,seed,"none")
        for teacher in T:
            five=fold(FIVE,sub,seed,teacher);temp=fold(TEMP,sub,seed,teacher)
            identity(five,sub,seed,teacher);identity(temp,sub,seed,teacher)
            for k in ("train_uid_sha256","val_uid_sha256"):
                if not five.get(k) or not(five[k]==temp[k]==none[k]):raise ValueError("UID mismatch "+str((sub,seed,teacher,k)))
            if len({five.get("order_sha256"),temp.get("order_sha256"),none.get("order_sha256")})!=1:
                order_mismatches.append([sub,seed,teacher])
            identity_checks+=1
            for student in S:
                a=five["students"][student]["metrics"];b=temp["students"][student];c=none["students"][student]
                for arm,key in (("B","B_global"),("C","C_shuffled"),("D","D_temporal")):
                    vals[teacher,student,sub,seed,arm]=metric(a[key])
                vals[teacher,student,sub,seed,"L"]=metric(b["L_hard_gated"]["metrics"])
                for arm,key in (("I","I_temporal_ce"),("J","J_pooled_ce")):
                    vals[teacher,student,sub,seed,arm]=metric(c[key]["metrics"])
    rel={}
    for r in csvread(REL/"metric_records.csv"):
        if r["head"]!="fused":continue
        seed=int(r["seed"]);sub=int(r["subject"]);s=r["student"].lower();t=r["teacher"].lower();arm=r["arm"]
        if seed!=666 or sub not in range(1,10) or s not in S:raise ValueError("Relation identity")
        if arm=="I":t="shared"
        elif arm not in ("R","S") or t not in T:raise ValueError("Relation arm")
        key=(t,s,sub,arm)
        if key in rel:raise ValueError("Duplicate relation")
        rel[key]=float(r["balanced_accuracy_percent"])
    if len(rel)!=9*(3*3*2+3):raise ValueError("Relation coverage "+str(len(rel)))
    baseline_err=max(abs(rel["shared",s,sub,"I"]-vals[t,s,sub,666,"I"])
        for t,s,sub in itertools.product(T,S,range(1,10)))
    if baseline_err>EPS:raise ValueError("Relation I mismatch "+str(baseline_err))
    subject_rows=[];summaries=[];methods=[];flags=[]
    for t,s in itertools.product(T,S):
        bysub={}
        for sub in range(1,10):
            means={a:math.fsum(vals[t,s,sub,seed,a] for seed in SEEDS)/3 for a in "BCDIJL"}
            means.update(R=rel[t,s,sub,"R"],S=rel[t,s,sub,"S"],I666=rel["shared",s,sub,"I"])
            bysub[sub]=means
            methods.append(dict(teacher=t,student=s,subject=sub,**means))
        pairrows=[]
        for a,b in CONTRASTS:
            bkey="I666" if (a,b)==("R","I") else b
            v=[bysub[sub][a]-bysub[sub][bkey] for sub in range(1,10)]
            for sub,d in enumerate(v,1):
                subject_rows.append(dict(teacher=t,student=s,contrast=a+"-"+b,seed_scope="666" if a=="R" else "666,667,668",
                    subject=sub,first_ba=bysub[sub][a],second_ba=bysub[sub][bkey],difference_pp=d))
            row=dict(teacher=t,student=s,contrast=a+"-"+b,seed_scope="666" if a=="R" else "666,667,668",**stats(v))
            summaries.append(row);pairrows.append(row)
        q={r["contrast"]:r for r in pairrows}
        for name,keys in (("B",("B-I","B-L")),("D",("D-I","D-C")),("R",("R-I","R-S"))):
            flags.append(dict(teacher=t,student=s,method=name,baseline_contrast=keys[0],control_contrast=keys[1],
                baseline_positive=int(q[keys[0]]["mean_pp"]>EPS),control_positive=int(q[keys[1]]["mean_pp"]>EPS)))
    if len(summaries)!=72:raise ValueError("Multiplicity family mismatch")
    holm(summaries)
    write("subject_method_ba.csv",methods);write("subject_paired_differences.csv",subject_rows)
    pairmeans=[]
    for t,s in itertools.product(T,S):
        rr=[r for r in methods if r["teacher"]==t and r["student"]==s]
        pairmeans.append(dict(teacher=t,student=s,**{a:math.fsum(r[a] for r in rr)/9 for a in list("BCDIJLRS")+["I666"]}))
    write("pair_method_ba.csv",pairmeans)
    write("pair_contrasts.csv",summaries);write("signal_directions.csv",flags)
    lines=["# 校准内迁移对照逐组合复核","","指标为融合平衡准确率，差值单位为百分点。每人先平均666、667、668，再对9人等权。R和S及其I666对照仅种子666，单独标注。",
        "双侧配对t区间以9人为单位。符号翻转枚举512种，含平局，近零容差1e-10。Holm覆盖9对×8列共72项。探索性筛选结果。","",
        "| 教师 | 学生 | 对比 | 均差 | 95% CI | 胜/平/负 | p | Holm |","|---|---|---|---:|---|---|---:|---:|"]
    for r in summaries:
        lines.append(f"| {r['teacher']} | {r['student']} | {r['contrast']} | {r['mean_pp']:+.3f} | [{r['ci95_low']:+.3f}, {r['ci95_high']:+.3f}] | {r['positive']}/{r['tie']}/{r['negative']} | {r['p_signflip']:.6f} | {r['holm_p']:.6f} |")
    lines+=["","B为全局软目标KD，L为同门控真实硬标签。B−L比较目标形式。L−I同时含门控与温度差，不能分离门控作用。",
        "D为逐窗对齐，C为逐窗打乱，I为无教师逐窗标签CE，J为整段标签CE。",
        "R为真实类内关系，S为同类打乱，均仅666。B−I、D−I、R−I检查无教师基线，B−L、D−C、R−S检查匹配对照。",
        "模型和被试重复用于探索筛选，不能将正均差直接认定为可迁移的信息机制。",
        f"身份核对 {identity_checks} 个师生被试种子组。关系先导I与三种子基线的666子集最大差 {baseline_err:.3g}。"]
    p=require_report_output(OUT/"report.md");p.write_text("\n".join(lines)+"\n",encoding="utf-8")
    audit=dict(status="PASS",scope="calibration inner validation",seeds=list(SEEDS),subjects=9,pairs=9,
        family_tests=72,relation_seeds=[666],identity_checks=identity_checks,order_hash_mismatches=order_mismatches,
        relation_I_max_error=baseline_err,near_zero_tolerance=EPS,input_sha256=HASHES)
    require_report_output(OUT/"audit.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding="utf-8")
    print("PASS",flush=True)
if __name__=="__main__":main()

