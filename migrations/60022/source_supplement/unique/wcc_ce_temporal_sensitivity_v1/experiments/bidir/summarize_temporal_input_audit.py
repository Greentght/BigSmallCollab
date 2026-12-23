"""Summarize the independent calibration input audit."""
import csv, json, statistics
from pathlib import Path
ROOT=Path("/data1/llx/BigSmallcollab/results/bidir/wcc_temporal_sensitivity_v1")

def main():
    source=json.loads((ROOT/"input_audit_all.json").read_text())
    assert source["status"]=="PASS" and len(source["folds"])==27
    folds=source["folds"]
    names=[m["model"] for m in folds[0]["models"]]
    uids=len({f["uid_sha256"] for f in folds})
    rows=[]
    for name in names:
        models=[next(m for m in f["models"] if m["model"]==name) for f in folds]
        assert all(m["historical_preprocessing_equal"] for m in models)
        for variant in [v["variant"] for v in models[0]["deviations"]]:
            vals=[next(v["relative_rms"] for v in m["deviations"] if v["variant"]==variant) for m in models]
            rows.append(dict(model=name,variant=variant,folds=len(vals),unique_clean_inputs=len({m["clean_sha256"] for m in models}),
                             min_relative_rms=min(vals),mean_relative_rms=statistics.mean(vals),max_relative_rms=max(vals)))
    with (ROOT/"input_audit_summary.csv").open("w",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    lines=["# 校准输入审计汇总","",f"27 个被试与种子划分，共 {uids} 个不同的有序校准 UID 哈希。","",
           "每个划分检查六个模型。干净输入与作为测试输入重新预处理的结果逐位一致。8 个扰动均使模型输入改变，干净校准输入与 EA 哈希保持不变。历史预处理元数据在排除被替换的测试输入及缓存定位字段后逐项一致。","",
           "| 模型 | 不同干净输入数 | 20% 扰动相对 RMS 范围 | 10% 扰动相对 RMS 范围 |",
           "|---|---:|---:|---:|"]
    for name in names:
        r=[v for v in rows if v["model"]==name]
        ranges=[]
        for prefix in ("atten20","atten10"):
            q=[v for v in r if v["variant"].startswith(prefix)]
            ranges.append(f'{min(v["min_relative_rms"] for v in q):.6f}–{max(v["max_relative_rms"] for v in q):.6f}')
        lines.append(f'| {name} | {r[0]["unique_clean_inputs"]} | {ranges[0]} | {ranges[1]} |')
    lines+=["","相对 RMS 为预处理后的扰动输入与干净输入之差的均方根除以干净输入的均方根。范围覆盖所有划分及该强度的四个位置。详见 input_audit_all.json 和 input_audit_summary.csv。"]
    (ROOT/"input_audit_summary.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines),flush=True)

if __name__=="__main__":
    main()
