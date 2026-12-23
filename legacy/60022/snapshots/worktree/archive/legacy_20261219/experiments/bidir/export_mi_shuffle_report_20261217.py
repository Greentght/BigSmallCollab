"""Extract retained outer-test WCC shuffle summaries without accessing raw test data."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[k]="1"
import csv,json,hashlib,statistics
from pathlib import Path
from experiments.storage import require_report_output
O=require_report_output("mi_shuffle_report_20261217/说明.md").parent
O.mkdir(parents=True,exist_ok=True)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,rows):
    with p.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
sources=[Path("results/wcc_cam_kd_100_v1/summary.json"),Path("results/wcc_cam_kd_v2_100_v1/summary.json")]
docs=[read(p) for p in sources]
methods=[
 {"ce":"CE","ce_cam":"CE+CAM (cam_only)","wcc":"window_cam_kd","shuffle":"shuffled_window_kd",
  "trial_broadcast":"trial_to_window_kd","uniform":"uniform_smooth"},
 {"ce":"CE","ce_cam":"CE+CAM (cam_only)","wcc_v1":"WCC-KD v1 (window_cam_kd)",
  "wcc":"WCC-KD v2 (window_cam_kd)","shuffle":"v2 shuffled","uniform":"v2 uniform"}]
expected={"cbramod_ifnet/BNCI2014001","cbramod_eegnet/BNCI2014004","mirepnet_eegnet/BNCI2014004"}
detail=[];seeds=[];checks={}
for vi,doc in enumerate(docs):
    assert set(doc["pairs"])==expected
    version=f"v{vi+1}"
    for key in sorted(expected):
        pair,dataset=key.split("/")
        p=doc["pairs"][key]["methods"]
        for seed in (666,667,668):
            selected={}
            for name,label in methods[vi].items():
                rows=[r for r in p[label]["rows"] if r["seed"]==seed]
                assert len(rows)==len({r["subject"] for r in rows})
                selected[name]={r["subject"]:r for r in rows}
            subjects=set(selected["shuffle"])
            assert all(set(v)==subjects for v in selected.values())
            for subject in sorted(subjects):
                for name,rs in selected.items():
                    r=rs[subject];src=r.get("source",r.get("student_source",{}))
                    path=src.get("path","");digest=src.get("evaluation_sha256","")
                    if path and digest:
                        if path not in checks:checks[path]=sha(path)
                        assert checks[path]==digest,(path,"SHA mismatch")
                    detail.append(dict(version=version,pair=pair,dataset=dataset,seed=seed,subject=subject,
                        method=name,source_method=methods[vi][name],accuracy=r["student"]["accuracy"],
                        balanced_accuracy=r["student"]["balanced_accuracy"],source_path=path,source_sha256=digest))
            d=dict(version=version,pair=pair,dataset=dataset,seed=seed,n_subjects=len(subjects))
            for name,rs in selected.items():
                d[name+"_accuracy"]=statistics.mean(r["student"]["accuracy"] for r in rs.values())
                d[name+"_balanced_accuracy"]=statistics.mean(r["student"]["balanced_accuracy"] for r in rs.values())
            d["wcc_minus_shuffle_accuracy"]=d["wcc_accuracy"]-d["shuffle_accuracy"]
            d["wcc_minus_shuffle_balanced_accuracy"]=d["wcc_balanced_accuracy"]-d["shuffle_balanced_accuracy"]
            seeds.append(d)
# Separate version tables preserve protocol-specific columns.
write(O/"subject_metrics.csv",detail)
for v in ("v1","v2"):write(O/(v+"_seed_metrics.csv"),[r for r in seeds if r["version"]==v])
summary=[]
for v in ("v1","v2"):
    for key in sorted(expected):
        pair,dataset=key.split("/")
        subset=[r for r in detail if r["version"]==v and r["pair"]==pair and r["dataset"]==dataset]
        by={(r["method"],r["seed"],r["subject"]):r for r in subset}
        subjects=sorted({r["subject"] for r in subset});assert len(subjects)==9
        for metric in ("accuracy","balanced_accuracy"):
            delta=[statistics.mean(by[("wcc",seed,s)][metric]-by[("shuffle",seed,s)][metric] for seed in (666,667,668)) for s in subjects]
            m=statistics.mean(delta);e=2.306004135*statistics.stdev(delta)/3
            summary.append(dict(version=v,pair=pair,dataset=dataset,metric=metric,wcc_minus_shuffle=m,
                ci95_low=m-e,ci95_high=m+e,positive=sum(x>1e-8 for x in delta),
                tie=sum(abs(x)<=1e-8 for x in delta),negative=sum(x< -1e-8 for x in delta)))
write(O/"paired_contrasts.csv",summary)
lines=["# WCC shuffle 外测已有结果","","仅三个已完成组合，包含版本 v1、v2，均为种子 666、667、668。没有为其余 42 格补值。","",
"shuffle 在训练时将教师目标概率和门控沿 batch 维循环移一行，四个时间窗顺序保持。推理不做置换。此对照不能用作时间窗顺序打乱实验。","",
"每个版本的 seed_metrics 按被试等权平均，准确率和均衡准确率单位均为百分数。paired_contrasts 先对每人平均三种子，再计算九人配对差及未校正的双侧 95% t 区间，差值单位为百分点。subject_metrics 保存原精度与每项来源哈希。","",
"v1 的 WCC 为 window_cam_kd，v2 使用衰减权重日程。CE+CAM 是无教师监督的对应基线。WCC-Final 和 Temporal-CE 属于其他训练配置，五任务汇总不能替代这两版匹配对照。","",
"来源为 wcc_cam_kd_100_v1/summary.json、wcc_cam_kd_v2_100_v1/summary.json 及其记录的已有 evaluation.json。核对了所引用评估文件的 SHA256。未读取原始数据，未训练或推理。"]
(O/"说明.md").write_text("\n".join(lines)+"\n")
(O/"audit.json").write_text(json.dumps(dict(status="PASS",source_sha256={str(p):sha(p) for p in sources},
    verified_evaluation_files=len(checks),detail_rows=len(detail),seed_rows=len(seeds),pairs=sorted(expected),
    scope="existing outer-test evaluation metrics only",no_raw_data=True,no_training=True),indent=2)+"\n")
print("PASS",len(detail),len(seeds),len(checks),flush=True)

