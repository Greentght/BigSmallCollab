"""Supplement shuffle table with retained final-WCC and Temporal-CE references."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[k]="1"
import csv,json,hashlib,statistics
from pathlib import Path
from experiments.storage import require_report_output
O=require_report_output("mi_shuffle_report_20261217/说明.md").parent
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
F=read("results/wcc_final_all45_100_v1/summary.json")
T=read("results/wcc_temporal_ce_all15_100_v1/summary.json")
final={(v["job"]["pair"],v["job"]["dataset"],int(v["job"]["subject"]),int(v["job"]["seed"])):v for v in F["provenance"]}
fc={(v["pair"],v["dataset"]):v for v in F["cells"]}
tc={(v["student"],v["dataset"]):v for v in T["cells_15"]}
out=[];detail=[]
for version in ("v1","v2"):
    with (O/(version+"_seed_metrics.csv")).open(newline="") as f: seeds=list(csv.DictReader(f))
    for row in seeds:
        pair,ds,seed=row["pair"],row["dataset"],int(row["seed"]);student=pair.split("_")[1]
        fa=[];fb=[];ta=[];tb=[];tma=[]
        for subject in range(9):
            prov=final[(pair,ds,subject,seed)];fp=Path(prov["origin_path"])
            assert sha(fp)==prov["evaluation_sha256"]
            fd=read(fp);fm=fd["models"][student]["folded"]
            tp=Path("/data1/llx/BigSmallcollab/results/bidir/wcc_temporal_ce_all15_v1/runs")/ds/student/f"s{subject}_seed{seed}"/"evaluation.json"
            td=read(tp);tm=td["metrics"];fmacc=float(fm["accuracy"]);tacc=float(tm["folded"]["accuracy"])
            fa.append(fmacc);fb.append(float(fm["balanced_accuracy"]));ta.append(tacc)
            tb.append(float(tm["folded"]["balanced_accuracy"]));tma.append(float(tm["main"]["accuracy"]))
            detail.append(dict(version=version,pair=pair,dataset=ds,subject=subject,seed=seed,
                final_folded_accuracy=fmacc,final_folded_ba=fb[-1],temporal_ce_folded_accuracy=tacc,
                temporal_ce_folded_ba=tb[-1],temporal_ce_main_accuracy=tma[-1],
                final_source=str(fp),final_sha256=prov["evaluation_sha256"],temporal_ce_source=str(tp),temporal_ce_sha256=sha(tp)))
        row.update(final_folded_accuracy=statistics.mean(fa),final_folded_ba=statistics.mean(fb),
                   temporal_ce_folded_accuracy=statistics.mean(ta),temporal_ce_folded_ba=statistics.mean(tb),
                   temporal_ce_main_accuracy=statistics.mean(tma))
        out.append(row)
for version in ("v1","v2"):
    for pair,ds in {(r["pair"],r["dataset"]) for r in out}:
        rows=[r for r in out if r["version"]==version and r["pair"]==pair and r["dataset"]==ds]
        assert len(rows)==3
        assert abs(statistics.mean(r["final_folded_accuracy"] for r in rows)-fc[(pair,ds)]["wcc_final"])<1e-8
        assert abs(statistics.mean(r["temporal_ce_folded_accuracy"] for r in rows)-tc[(pair.split("_")[1],ds)]["tce_folded"])<1e-8
def write(p,rows):
    with p.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)));w.writeheader();w.writerows(rows)
write(O/"shuffle_vs_final_temporal_seed.csv",out)
write(O/"final_temporal_reference_subjects.csv",detail)
(O/"reference_audit.json").write_text(json.dumps(dict(status="PASS",rows=len(out),subject_rows=len(detail),
    final_summary_sha256=sha("results/wcc_final_all45_100_v1/summary.json"),
    temporal_summary_sha256=sha("results/wcc_temporal_ce_all15_100_v1/summary.json"),
    notes="Final and Temporal CE are cross-protocol references. Equal-seed mean checked against published summaries."),indent=2)+"\n")
print("PASS",len(out),len(detail),flush=True)

