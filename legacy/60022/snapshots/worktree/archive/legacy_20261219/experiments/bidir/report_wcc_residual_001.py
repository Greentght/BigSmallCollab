"""Summarize paired calibration-only residual-head results by subject."""
from __future__ import annotations
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE","1")
import argparse,csv,json
from collections import defaultdict
import numpy as np
from scipy.stats import t as student_t
from experiments.bidir import run_wcc_residual_001 as r
from experiments.storage import require_report_output

METHODS=("A","D","E","F","H","T")
CONTRASTS=("E-A","E-D","E-F","E-H","D-A","F-A","H-A","H-F")
def metric(y,z):
    c=np.asarray(z).argmax(1)==y
    return float(c.mean()*100),float(np.mean([c[y==v].mean() for v in (0,1)])*100),c
def interval(values):
    x=np.asarray(values,dtype=float);mean=float(x.mean())
    d=float(student_t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))) if len(x)>1 else 0.
    return dict(mean=mean,low=mean-d,high=mean+d,n=len(x),positive=int((x>1e-9).sum()),
                tie=int((np.abs(x)<=1e-9).sum()),negative=int((x< -1e-9).sum()))
def write_csv(p,rows):
    if not rows: return
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def collect(mode):
    rows=[];weights=[]
    for s in range(1,10):
      for seed in r.old.SEEDS:
       for student in r.STUDENTS:
        p=r.ROOT/"heads"/mode/f"s{s}_seed{seed}"/student
        rec=r.protocol.read(p/"completion.json")
        r.check(rec["code_sha256"]==r.fixed.sha(r.__file__) and
                rec["pred_sha256"]==r.fixed.sha(p/"predictions.npz") and
                rec["advantage_sha256"]==r.fixed.sha(p/"advantages.npz"),"Invalid heads")
        with np.load(p/"predictions.npz",allow_pickle=False) as z: data={k:z[k].copy() for k in z.files}
        with np.load(p/"advantages.npz",allow_pickle=False) as z: adv={k:z[k].copy() for k in z.files}
        y=data["y"];r.check(len(y)==14 and len(set(data["uids"]))==14,"Invalid validation")
        for teacher in r.TEACHERS:
            scores={m:data["A" if m=="A" else "F" if m=="F" else
                      teacher+"_T" if m=="T" else teacher+"_"+m] for m in METHODS}
            met={m:metric(y,z) for m,z in scores.items()}
            ac,tc=met["A"][2],met["T"][2]
            row=dict(subject=s,seed=seed,student=student,teacher=teacher,n=len(y))
            for m in METHODS:
                row[m+"_accuracy"]=met[m][0];row[m+"_BA"]=met[m][1]
                c=met[m][2]
                row[m+"_rescued"]=int((c & ~ac).sum())
                row[m+"_harmed"]=int((~c & ac).sum())
                for name,mask in (("T1_A1",tc & ac),("T1_A0",tc & ~ac),
                                  ("T0_A1",~tc & ac),("T0_A0",~tc & ~ac)):
                    row[m+"_"+name+"_correct"]=int((c & mask).sum())
            for name,mask in (("T1_A1",tc & ac),("T1_A0",tc & ~ac),
                              ("T0_A1",~tc & ac),("T0_A0",~tc & ~ac)):
                row[name+"_n"]=int(mask.sum())
            a=adv[teacher];r.check(a.shape==(29,) and np.isfinite(a).all() and
                                    (a>=0).all() and (a<=1).all(),"Invalid advantage")
            row.update(a_mean=float(a.mean()),a_zero=float((a==0).mean()),
                       a_median=float(np.median(a)),a_max=float(a.max()))
            weights.extend(a.tolist());rows.append(row)
    r.check(len(rows)==243,"Incomplete pair set")
    return rows,weights
def summarize(rows):
    groups={"all":rows}
    for key in ("student","teacher","seed"):
        for v in sorted(set(x[key] for x in rows)):
            groups[f"{key}={v}"]=[x for x in rows if x[key]==v]
    for t in r.TEACHERS:
        for s in r.STUDENTS:
            groups[f"{t}/{s}"]=[x for x in rows if x["teacher"]==t and x["student"]==s]
    output={}
    for label,g in groups.items():
        by=defaultdict(list)
        for x in g: by[x["subject"]].append(x)
        r.check(set(by)==set(range(1,10)),"Missing subject in "+label)
        means={m:[np.mean([x[m+"_BA"] for x in by[s]]) for s in range(1,10)] for m in METHODS}
        acc={m:interval([np.mean([x[m+"_accuracy"] for x in by[s]]) for s in range(1,10)]) for m in METHODS}
        output[label]=dict(BA={m:interval(v) for m,v in means.items()},accuracy=acc,
          contrasts={c:interval(np.subtract(means[c[0]],means[c[2]])) for c in CONTRASTS},
          subject_BA={m:[float(v) for v in vs] for m,vs in means.items()},
          counts={k:sum(x[k] for x in g) for k in g[0] if
                  k.endswith(("_rescued","_harmed","_correct","_n"))},
          a_mean=float(np.mean([x["a_mean"] for x in g])),
          a_zero=float(np.mean([x["a_zero"] for x in g])))
    return output
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--mode",choices=("full","oof"),required=True)
    args=ap.parse_args();rows,a=collect(args.mode);summary=summarize(rows)
    aa=np.asarray(a)
    stats=dict(n=len(a),mean=float(aa.mean()),zero_fraction=float((aa==0).mean()),
               quantiles={str(q):float(np.quantile(aa,q)) for q in (0,.25,.5,.75,.9,.95,1)})
    out=require_report_output("wcc_residual_001_v1/"+args.mode+"/report.md").parent;out.mkdir(parents=True,exist_ok=True)
    write_csv(out/"pairs.csv",rows)
    (out/"summary.json").write_text(json.dumps(dict(mode=args.mode,hyperparameters=r.HP,
        scope="BNCI2014001 inner 29/14 only; 9 subjects, 3 seeds, 3 teachers x 3 students",
        code_sha256=r.fixed.sha(r.__file__),report_sha256=r.fixed.sha(__file__),
        advantage=stats,groups=summary),indent=2,ensure_ascii=False)+"\n")
    all_=summary["all"]
    fmt=lambda a:f"{a['mean']:.2f} [{a['low']:.2f}, {a['high']:.2f}]"
    text=["# BNCI2014001 校准内残差蒸馏头", "",
      f"版本 {args.mode}。9 名被试，3 个种子，3 教师 × 3 学生。每组 29 条训练、14 条内验证。未使用外测。","",
      "A 为冻结的原生 CE 学生。D 使用教师概率，F 使用真实标签，E 使用优势加权教师概率，H 使用相同权重的真实标签。残差为零初始化线性层，原生 logits 保留。温度和残差系数均为 1，全批 AdamW 100 步，学习率 0.001，权重衰减 0.01，梯度裁剪 1。","",
      "E 的权重为教师预测正确时 max(t_y−s_y,0)，否则为零。OOF 版本以折外学生概率计算优势，以折外教师概率作为目标，保持项仍为全训练冻结学生概率。","",
      "先在被试内等权平均种子与适用师生组合，再对 9 人计算双侧配对 t 区间，未作多重比较校正。每折类别平衡，准确率与 BA 一并保存在 JSON。","",
      "| 方法 | BA % [95% CI] | 相对 A 改对 / 改错 |","|---|---:|---:|"]
    for m in METHODS:
        text.append(f"| {m} | {fmt(all_['BA'][m])} | {all_['counts'][m+'_rescued']} / {all_['counts'][m+'_harmed']} |")
    text+=["","| 对比 | 差值百分点 [95% CI] | 正 / 平 / 负 |","|---|---:|---:|"]
    for c,v in all_["contrasts"].items():
        text.append(f"| {c} | {fmt(v)} | {v['positive']} / {v['tie']} / {v['negative']} |")
    for kind in ("teacher=","student=","seed="):
        text+=["",f"## {kind[:-1]}","", "| 分组 | A | D | E | F | H | E−A [95% CI] |","|---|---:|---:|---:|---:|---:|---:|"]
        for k,g in summary.items():
            if k.startswith(kind):
                text.append("| "+k+" | "+" | ".join(f"{g['BA'][m]['mean']:.2f}" for m in ("A","D","E","F","H"))+" | "+fmt(g["contrasts"]["E-A"])+" |")
    text+=["","## 诊断","",f"训练权重均值 {stats['mean']:.4f}，零权重比例 {stats['zero_fraction']:.2%}。分位数见 summary.json。","",
      "教师与 A 的四格、各方法在四格内的正确数及改判数见 pairs.csv 和 summary.json。计数复用被试、种子与模型，不能视为独立样本。","",
      "历史五臂 WCC 的 D 融合头为 67.20%，A 为 65.70%，其训练及推理协议不同，见 wcc_five_arm_001_9pair_3seed_v1/report.md。该结果单列，不作为本次残差 D。","",
      "本次只检验冻结学生的线性残差，不能推断端到端蒸馏或外测收益。G 独立小模型供体缺少匹配的原生概率缓存，未运行。"]
    counts=all_["counts"]
    text+=["","## E 的改判分解","",
      "以下以 243 个师生配对的 3,402 次验证预测计数。每个学生的 A、F 仅有 81 组独立预测，在三个教师下重复三次。教师 T 也在三个学生下重复。D、E、H 随教师与学生组合变化。","",
      "| 教师与 A | 总数 | E 正确 | E 错误 |","|---|---:|---:|---:|"]
    for key,label in (("T1_A0","教师对，A 错"),("T0_A1","教师错，A 对"),
                      ("T1_A1","二者都对"),("T0_A0","二者都错")):
        n=counts[key+"_n"];correct=counts["E_"+key+"_correct"]
        text.append(f"| {label} | {n} | {correct} | {n-correct} |")
    text+=["",f"去除教师重复后，A 改判为零，F 改对 {counts['F_rescued']//3} 次、改错 {counts['F_harmed']//3} 次，共 81 组学生预测。"]
    fold=out.parent/"fold_check.json"
    if fold.is_file():
        result=json.loads(fold.read_text())["results"]
        text+=["","## 权重折叠核验","",
               "被试 1、种子 666 的三个学生以 NeuroGPT 教师完成一次真实线性权重折叠核验。残差权重未再裁剪。","",
               "| 学生 | 原生线性最大绝对误差 | 折叠最大绝对误差 | 预测一致 |","|---|---:|---:|---|"]
        for model,v in result.items():
            text.append(f"| {model} | {v['native_linear_max_abs_error']:.3g} | {v['folded_max_abs_error']:.3g} | {v['validation_argmax_equal']} |")
    else:
        text+=["","折叠核验尚未完成。"]
    (out/"report.md").write_text("\n".join(text)+"\n")
    print("report",out,flush=True)
if __name__=="__main__": main()

