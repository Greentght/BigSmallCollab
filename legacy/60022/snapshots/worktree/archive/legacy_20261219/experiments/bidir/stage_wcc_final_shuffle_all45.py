"""Timestamped partial report. Only complete datasets enter the score table."""
from experiments.bidir.audit_wcc_final_shuffle_all45 import *
from datetime import datetime,timezone
def main():
    frozen=read(FROZEN); base=read(BASE)
    origins={(r["job"]["pair"],r["job"]["dataset"],r["job"]["subject"],r["job"]["seed"]):r for r in base["provenance"]}
    specs=p.all_jobs()
    landed=[sp for sp in specs if (newpath(*(sp[k] for k in ("pair","dataset","subject","seed")))/"completion.json").is_file()]
    complete_ds=[ds for ds,n in p.DATASETS.items() if sum(sp["dataset"]==ds for sp in landed)==len(p.TEACHERS)*len(p.STUDENTS)*n*len(SEEDS)]
    check(complete_ds,"no complete dataset")
    base_csv={ (r["pair"],r["dataset"]):r for r in csv.DictReader((p.REPORT/"summary.csv").open(encoding="utf-8-sig"))}
    rows=[];groups={}
    for sp in landed:
        if sp["dataset"] not in complete_ds:continue
        pair,ds,s,z=(sp[k] for k in ("pair","dataset","subject","seed"))
        r=audit_one(sp,origins[(pair,ds,s,z)],frozen,True)
        g=(r["teacher"],ds,s,z); fingerprint=(r["permutation_sha256"],r["teacher_targets_sha256"])
        check(g not in groups or groups[g]==fingerprint,"teacher target mismatch");groups[g]=fingerprint
        student=r["student"];ref=frozen["references"][p.ref_key(pair,ds,s,z)]["ce"][student]
        u,y,pr=p.prediction(ref["path"],student)
        oldpath=Path(origins[(pair,ds,s,z)]["origin_path"])
        with np.load(oldpath.with_name("predictions.npz"),allow_pickle=False) as a:
            check(np.array_equal(u,a["uids"].astype(str)) and np.array_equal(y,a["y"]),"CE order")
        r["student_ce"]=metric(y,pr)["accuracy"];rows.append(r)
    cells=[]
    for pair,ds in p.CASES:
        if ds not in complete_ds:continue
        t,s=pair.split("_");g=[r for r in rows if (r["teacher"],r["student"],r["dataset"])==(t,s,ds)]
        check(len(g)==p.DATASETS[ds]*len(SEEDS),"cell coverage")
        row=dict(teacher=t,student=s,dataset=ds)
        for k in ("shuffle_folded","wcc_folded","delta_pp","student_ce"):
            row[k]=float(np.mean([np.mean([r[k] for r in g if r["seed"]==z]) for z in SEEDS]))
        old=base_csv[(pair,ds)]
        check(abs(row["wcc_folded"]-float(old["wcc_final"]))<1e-9 and abs(row["student_ce"]-float(old["student_ce"]))<1e-9,"baseline aggregate")
        row["runs"]=len(g);cells.append(row)
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out=REPORT/"stages"/stamp;out.mkdir(parents=True,exist_ok=False)
    write_csv(out/"cells.csv",cells);write_csv(out/"paired_runs.csv",rows)
    dsrows=[]
    for ds in complete_ds:
        g=[r for r in cells if r["dataset"]==ds];check(len(g)==9,"nine pairs")
        dsrows.append(dict(dataset=ds,**{k:float(np.mean([r[k] for r in g])) for k in ("shuffle_folded","wcc_folded","delta_pp","student_ce")}))
    write_csv(out/"datasets.csv",dsrows)
    report="# 阶段性配对结果\n\n仅含全部九组模型、全部被试和三个种子均完成并通过独立复核的任务。C 为打乱折叠，D 为原始 WCC 折叠，CE 为学生原生基线。Accuracy 单位为 %，差值单位为百分点。先在种子内等权平均被试，再平均种子与九组。\n\n"
    report+=f"快照已落盘 {len(landed)}/1269，阶段已核验 {len(rows)}/1269，完整任务 {len(complete_ds)}/5，完整组合 {len(cells)}/45。其余任务不进入均值。\n\n"
    for r in dsrows:report+=f'- {r["dataset"]}  C {r["shuffle_folded"]:.4f}  D {r["wcc_folded"]:.4f}  C−D {r["delta_pp"]:+.4f}  CE {r["student_ce"]:.4f}\n'
    (out/"report.md").write_text(report)
    print("STAGE_PASS",str(out),dict(landed=len(landed),verified=len(rows),cells=len(cells),datasets=dsrows),flush=True)
if __name__=="__main__":main()

