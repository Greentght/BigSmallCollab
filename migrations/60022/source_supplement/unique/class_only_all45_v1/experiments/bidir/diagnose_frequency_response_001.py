"""Audit saved frequency-response predictions and training traces without retraining."""
from __future__ import annotations
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS",
          "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS","LOKY_MAX_CPU_COUNT"):
    os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import json
import numpy as np
from experiments.bidir import run_frequency_response_001 as run
from experiments.bidir.report_frequency_response_001 import OUT,correlation

def main():
    run.manifest()
    records=[]
    for subj in range(1,10):
        for seed in run.old.SEEDS:
            p=run.folder(subj,seed)
            run.check(run.glob.completed(p,("evaluation.json","predictions.npz")),"Incomplete group")
            e=run.protocol.read(p/"evaluation.json")
            with np.load(p/"predictions.npz",allow_pickle=False) as z:
                y=z["y"]; teacher=z["teacher_response"]
                perm=run.derangement(y,seed)
                target_checks=float(np.sqrt(np.mean((teacher-teacher[perm])**2)))
                rec=dict(subject=subj,seed=seed,teacher_scale=e["teacher"]["scale"],
                         student_scale=e["student_scale"],arms={},pairs={},
                         validation_teacher_shuffle_rms=target_checks,
                         validation_teacher_swap_rms=float(np.sqrt(np.mean((teacher-teacher[:,[2,3,0,1]])**2))),
                         training_permutation_sha256=e["permutation_sha256"])
                for arm in run.ARMS:
                    log=z[arm+"_logits"]; rsp=z[arm+"_response"]; pred=log.argmax(axis=1)
                    margin=log[:,0]-log[:,1]
                    rec["arms"][arm]=dict(single_class=bool(len(np.unique(pred))==1),
                        margin_std=float(margin.std()),margin_abs_mean=float(abs(margin).mean()),
                        response_rms=float(np.sqrt(np.mean(rsp**2))),response_r=correlation(rsp,teacher),
                        response_mse=float(np.mean((rsp-teacher)**2)),
                        aux_gradient_norm=e["arms"][arm]["aux_gradient_norm"])
                for a,b in (("matched","within_class"),("matched","swapped_band"),("matched","native_ce")):
                    za=z[a+"_logits"];zb=z[b+"_logits"]
                    rec["pairs"][a+" - "+b]=dict(disagreements=int((za.argmax(1)!=zb.argmax(1)).sum()),
                        logit_max_abs=float(abs(za-zb).max()),
                        response_rms_difference=float(np.sqrt(np.mean((z[a+"_response"]-z[b+"_response"])**2))))
                records.append(rec)
    def span(v):
        a=np.asarray(v,dtype=float)
        return dict(min=float(a.min()),mean=float(a.mean()),max=float(a.max()))
    summary=dict(groups=len(records),arms={},pairs={},teacher_scale=span([r["teacher_scale"] for r in records]),
                 student_scale=span([r["student_scale"] for r in records]),
                 validation_teacher_shuffle_rms=span([r["validation_teacher_shuffle_rms"] for r in records]),
                 validation_teacher_swap_rms=span([r["validation_teacher_swap_rms"] for r in records]))
    for arm in run.ARMS:
        rr=[r["arms"][arm] for r in records]
        summary["arms"][arm]=dict(single_class_groups=sum(r["single_class"] for r in rr),
            **{k:span([r[k] for r in rr]) for k in ("margin_std","margin_abs_mean","response_rms","response_r","response_mse")})
        gs=[r["aux_gradient_norm"] for r in rr if r["aux_gradient_norm"] is not None]
        if gs: summary["arms"][arm]["initial_aux_gradient_norm"]=span(gs)
    for pair in records[0]["pairs"]:
        rr=[r["pairs"][pair] for r in records]
        summary["pairs"][pair]=dict(disagreements=sum(r["disagreements"] for r in rr),
            logit_max_abs=span([r["logit_max_abs"] for r in rr]),
            response_rms_difference=span([r["response_rms_difference"] for r in rr]))
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"diagnostics.json").write_text(json.dumps(dict(summary=summary,folds=records),indent=2,allow_nan=False),encoding="utf-8")
    lines=["# 保存预测诊断","",
      "| 方法 | 14 试次全单类组数 / 27 | 验证 margin SD 均值 | 归一化响应 RMS | 响应相关 | 响应 MSE |",
      "|---|---:|---:|---:|---:|---:|"]
    for a,v in summary["arms"].items():
        lines.append(f'| {a} | {v["single_class_groups"]} | {v["margin_std"]["mean"]:.5g} | {v["response_rms"]["mean"]:.5g} | {v["response_r"]["mean"]:.5g} | {v["response_mse"]["mean"]:.5g} |')
    lines+=["","训练时同类置换由固定种子和标签构造，无固定点且保持类别。频带交换按索引加 2，始终保留电极。训练目标本身未保存，无法直接逐值核对。验证教师响应按同样规则交换后的 RMS 差异见 diagnostics.json，仅作为验证数据的核验。",
       "响应分支以 eval 模式前向，保留梯度，随后恢复 train。训练日志只保存首次辅助梯度范数，未保存对应 CE 梯度或训练 logits，无法计算二者梯度比或训练预测差。logit 差均来自验证预测。",""]
    (OUT/"diagnostics.md").write_text("\n".join(lines),encoding="utf-8")
    print(json.dumps(summary,indent=2,allow_nan=False),flush=True)
if __name__=="__main__": main()
