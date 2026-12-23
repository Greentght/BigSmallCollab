"""Check repeated no-teacher controls and summarize historical comparisons."""
from __future__ import annotations
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE","1")
import json
from collections import defaultdict
import numpy as np
from experiments.bidir import run_mi_native_dual_kd_001 as run
from experiments.bidir import run_wcc_consistency_001 as cons
from experiments.bidir.report_mi_native_dual_kd_001_v2 import ba,stats,OUT
from experiments.bidir.queue_mi_native_dual_kd_001 import tasks,valid

def main():
    run.manifest()
    run.check(all(valid(x) for x in tasks()),"Incomplete runs")
    ce_diff=defaultdict(float)
    ce_changes=defaultdict(int)
    configs=defaultdict(set)
    times=defaultdict(list)
    changes=defaultdict(lambda:defaultdict(list))
    for sub in range(1,10):
        for seed in run.old.SEEDS:
            ref={}
            jp=cons.folder(sub,seed)
            run.check(cons.complete(jp),"Missing J")
            with np.load(jp/"predictions.npz",allow_pickle=False) as j:
                jy=j["y"].copy(); ju=j["uids"].astype(str).copy()
                js={(s,h):j[f"{s}_J_pooled_ce_{h}"].copy() for s in run.old.STUDENTS for h in ("main","aux","fused")}
            for teacher in run.old.TEACHERS:
                p=run.folder(teacher,sub,seed)
                rec=run.protocol.read(p/"evaluation.json")
                with np.load(p/"predictions.npz",allow_pickle=False) as z:
                    y=z["y"].copy()
                    run.check(np.array_equal(y,jy) and np.array_equal(z["uids"].astype(str),ju),"J UID mismatch")
                    for s in run.old.STUDENTS:
                        for arm in run.ARMS:
                            tr=rec["students"][s][arm]
                            cfg=dict(optimizer=tr["optimizer"],auxiliary_lr=tr["auxiliary_lr"],
                                     clip=("global" if arm=="temporal_kd_wcc" else "separate main and head"))
                            configs[(s,teacher,arm)].add(json.dumps(cfg,sort_keys=True))
                            times[(s,arm)].append(tr["train_seconds"])
                        for arm in ("A_native","temporal_ce","fc_ce"):
                            hs=("main","aux","fused") if arm!="A_native" else ("native",)
                            for h in hs:
                                key=(s,arm,h)
                                name=f"{s}_{arm}"+("" if arm=="A_native" else "_"+h)
                                v=z[name].copy()
                                if key in ref:
                                    ce_diff[(arm,h)]=max(ce_diff[(arm,h)],float(np.max(np.abs(v-ref[key]))))
                                    ce_changes[(arm,h)]+=int((v.argmax(1)!=ref[key].argmax(1)).sum())
                                else: ref[key]=v
                        for h in ("main","aux","fused"):
                            d=ba(y,z[f"{s}_temporal_kd_wcc_{h}"].argmax(1))-ba(y,js[(s,h)].argmax(1))
                            changes[(s,h)][sub].append(d)
    rows=[]
    for s in ("all",)+run.old.STUDENTS:
        for h in ("main","aux","fused"):
            ss=run.old.STUDENTS if s=="all" else (s,)
            v=[np.mean([d for st in ss for d in changes[(st,h)][sub]]) for sub in range(1,10)]
            rows.append(dict(student=s,head=h,**stats(v)))
    d=dict(scope="inner_validation",source_sha256=run.fixed.sha(run.fixed.ROOT/"experiments/bidir/audit_mi_native_dual_kd_001.py"),
           ce_repeat_max_abs_difference=[dict(arm=a,head=h,max_abs=v,changed_predictions=ce_changes[(a,h)])
               for (a,h),v in ce_diff.items()],
           historical_J_contrast=rows,
           configurations=[dict(student=s,teacher=t,arm=a,values=[json.loads(v) for v in sorted(c)])
               for (s,t,a),c in configs.items()],
           mean_train_seconds=[dict(student=s,arm=a,seconds=float(np.mean(v))) for (s,a),v in times.items()])
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"protocol_audit.json").write_text(json.dumps(d,indent=2))
    lines=["# 协议核验补充","","同一被试和种子内比较三教师标签 CE 条件的预测，重复结果不增加独立样本数。","",
           "| 条件 | 头 | 最大 logit 差 | 类别变化次数 |","|---|---|---:|---:|"]
    for (a,h),v in ce_diff.items(): lines.append(f"| {a} | {h} | {v:.3g} | {ce_changes[(a,h)]} |")
    lines+=["","## D_wcc 减历史 J","","| 学生 | 头 | 配对差 [95% CI] | 正/平/负 |","|---|---|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['student']} | {r['head']} | {r['mean']:.2f} [{r['low']:.2f}, {r['high']:.2f}] | {r['positive']}/{r['tie']}/{r['negative']} |")
    lines+=["","历史 J 使用四窗池化均值 CE。D_wcc 使用原长时间均值与原生教师 KD，差异涉及目标与读出计算。","",
            "各学生和教师实际优化配置、辅助学习率及裁剪方式见 protocol_audit.json。"]
    (OUT/"protocol_audit.md").write_text("\n".join(lines)+"\n")
if __name__=="__main__": main()
