"""Review existing calibration-only native transfer evidence."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[k]="1"
import csv,json,hashlib,statistics,math
from pathlib import Path
from experiments.storage import require_report_output
N=Path("results/mi_native_dual_kd_001_v1")
B=Path("results/wcc_bidirectional_001_v1")
R=Path("results/wcc_residual_001_v1/oof")
O=require_report_output("mi_transfer_native_review_001_v1/report.md").parent
O.mkdir(parents=True,exist_ok=True)
def rows(p):
    with p.open(newline="") as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def writecsv(p,rs):
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
teachers=("cbramod","mirepnet","neurogpt")
students=("ifnet","eegnet","adfcnn")
pairs=[(t,s) for t in teachers for s in students]
nr=rows(N/"metrics.csv");br=rows(B/"metrics.csv");rr=rows(R/"pairs.csv")
specs=[
 ("native","temporal_kd-temporal_ce","fused"),
 ("native","temporal_kd-temporal_ce","main"),
 ("native","fc_kd-fc_ce","fused"),
 ("native","fc_kd-fc_ce","main"),
 ("native","direct_kd-A_native","main"),
 ("bidir","bidirectional-oneway","student_fused"),
 ("bidir","bidirectional-oneway","student_main"),
 ("bidir","bidirectional-oneway","teacher_main"),
 ("oof","E-H","main"),
 ("oof","E-A","main"),
]
def source_row(src,contrast,head,t,s):
    if src=="native":
        matches=[r for r in nr if r["kind"]=="difference" and r["teacher"]==t and r["student"]==s and r["arm"]==contrast and r["head"]==head]
    else:
        side,h=head.split("_")
        matches=[r for r in br if r["kind"]=="difference" and r["teacher"]==t and r["student"]==s and r["seed"]=="all" and r["side"]==side and r["head"]==h and r["method"]==contrast]
    if not matches or any(x!=matches[0] for x in matches):raise ValueError((src,contrast,head,t,s,len(matches)))
    r=matches[0]
    return dict(mean=float(r["mean"]),low=float(r["low"]),high=float(r["high"]),n=int(r["n"]),
                positive=int(r["positive"]),tie=int(r["tie"]),negative=int(r["negative"]))
def stats(values):
    n=len(values);assert n==9
    m=statistics.mean(values);e=2.306004135*statistics.stdev(values)/math.sqrt(n)
    return dict(mean=m,low=m-e,high=m+e,n=n,positive=sum(v>1e-8 for v in values),
                tie=sum(abs(v)<=1e-8 for v in values),negative=sum(v< -1e-8 for v in values))
def residual(contrast,t,s):
    a,b=contrast.split("-")
    subset=[r for r in rr if (t=="all" or r["teacher"]==t) and (s=="all" or r["student"]==s)]
    assert len(subset)==27*(3 if t=="all" else 1)*(3 if s=="all" else 1),len(subset)
    by={}
    for r in subset:by.setdefault(r["subject"],[]).append(float(r[a+"_BA"])-float(r[b+"_BA"]))
    assert len(by)==9 and len({len(x) for x in by.values()})==1
    return stats([statistics.mean(x) for x in by.values()])
out=[]
for src,c,h in specs:
    for t,s in pairs+[("all","all")]:
        v=residual(c,t,s) if src=="oof" else source_row(src,c,h,t,s)
        assert v["n"]==9
        out.append(dict(source=src,contrast=c,head=h,teacher=t,student=s,**v))
writecsv(O/"contrasts.csv",out)
lookup={(r["source"],r["contrast"],r["head"],r["teacher"],r["student"]):r for r in out}
lines=["# 校准内原生输出迁移证据","","单位为平衡准确率百分点。每人先平均三个种子，区间为 9 人双侧 95% t 区间，未经多重比较校正。","",
       "下表展示各组合均值。完整区间与正平负见 contrasts.csv。","","| 教师 / 学生 | "+" | ".join(c+" "+h for _,c,h in specs)+" |",
       "|---|"+"---:|"*len(specs)]
for t,s in pairs+[("all","all")]:
    vals=[lookup[(src,c,h,t,s)]["mean"] for src,c,h in specs]
    lines.append("| "+t+" / "+s+" | "+" | ".join(f"{v:+.2f}" for v in vals)+" |")
lines+=["","## 整体配对差","","| 来源 / 对比 / 头 | 差值 [95% CI] | 正/平/负 |","|---|---:|---:|"]
for src,c,h in specs:
    r=lookup[(src,c,h,"all","all")]
    lines.append(f"| {src} / {c} / {h} | {r['mean']:+.2f} [{r['low']:+.2f}, {r['high']:+.2f}] | {r['positive']}/{r['tie']}/{r['negative']} |")
lines+=["","## 口径与限制","",
"native 的 temporal 和 FC 对照均来自原生整段教师目标实验。direct_kd 与 A_native 对比为学生主头。bidir 对比为另一套逐窗双向训练与单向训练，教师取主头，学生分别列融合与主头。oof 是冻结学生线性残差实验，E 为优势加权教师目标，H 为同权重真实标签，A 为冻结原生学生。不同试验的训练和推理协议不同，不能将差值合并或归因于同一机制。",
"原生及双向数据直接取各自 metrics.csv 已存的被试级配对统计。OOF 从 pairs.csv 的 BA 按被试先平均种子和适用组合，再计算区间。九组合共享被试和模型，不能视作独立样本。没有访问外测或重新训练。"]
(O/"report.md").write_text("\n".join(lines)+"\n")
files=[N/"metrics.csv",B/"metrics.csv",R/"pairs.csv",R/"audit.json"]
(O/"audit.json").write_text(json.dumps(dict(status="PASS",scope="calibration_inner_only",sources={str(p):sha(p) for p in files},rows=len(out),pairs=9,outputs={p.name:sha(p) for p in (O/"report.md",O/"contrasts.csv")}),indent=2)+"\n")
print("PASS",len(out),O,flush=True)

