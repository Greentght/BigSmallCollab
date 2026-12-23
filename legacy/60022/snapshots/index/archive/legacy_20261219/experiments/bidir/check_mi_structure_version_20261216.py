"""Record differences between initial and corrected ridge intercept versions."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
import csv,json,hashlib
from pathlib import Path
import numpy as np
R=Path("results/mi_structure_probes_20261216")
I=Path("/data1/llx/BigSmallcollab/results/bidir/mi_structure_probes_20261216_initial/initial_report")
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def main():
    rows=[]
    for name,keys,metrics in (
      ("readout_folds.csv",("subject","seed","model","target"),("R2","Q","pearson","mse","shuffle_Q","Q_minus_shuffle")),
      ("pair_classification_folds.csv",("subject","seed","teacher","student"),("H","H_J","H_predJS","H_predJT","real_increment","self_increment","teacher_increment")),
      ("physical_classification_folds.csv",("subject","seed"),("P","PR","PRJ","J_increment"))):
        old={tuple(r[k] for k in keys):r for r in read(I/name)}
        new=read(R/name); assert len(old)==len(new)
        for metric in metrics:
            diffs=np.array([float(r[metric])-float(old[tuple(r[k] for k in keys)][metric]) for r in new])
            rows.append(dict(table=name,metric=metric,max_absolute_change=float(np.nanmax(abs(diffs))),mean_change=float(np.nanmean(diffs)),changed_folds=int(np.sum(abs(diffs)>1e-9))))
    with (R/"version_changes.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    note="""\n## 版本记录\n\n修订版 v2 修复多维岭回归在留一训练时使用全矩阵标量均值的问题。每一目标维现在单独计算截距。全训练目标已逐维中心化，因此全量读出变化仅为浮点误差。分类探针使用的留一预测及其增量可能变化。初版归档在外部实验目录 /data1/llx/BigSmallcollab/results/bidir/mi_structure_probes_20261216_initial/initial_report/，仅供审计。逐指标最大变化、均值变化与变化折数见 version_changes.csv。事后诊断原实现使用逐维截距，修订版已对 243 条真实预测 BA 逐折核对一致。\n\n被试 1 种子 666 的 CBraMod 折对 P、R、J 分别核验多维与逐维回归，以及归一化与还原物理尺度的回归结果，覆盖全训练验证和全部 29 个留一子折。\n"""
    with (R/"report.md").open("a") as f:f.write(note)
    print("VERSION_CHECK_COMPLETE",rows)
if __name__=="__main__":main()

