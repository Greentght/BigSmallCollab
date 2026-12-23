"""Post-training head and recall diagnostics for the paired P300 experiment."""
from experiments.bidir import p300_wcc_onewin_protocol_v3 as p
from experiments.bidir import p300_ssvep_wcc_v4_protocol as old
from experiments.bidir.p300_wcc_paired_audit_v4 import verify_pair, amendment
from experiments.storage import REPORTS_ROOT, require_report_output
import argparse
import csv
import numpy as np

def scores(y, logits):
    pred = logits.argmax(1)
    return dict(ba=float(100*np.mean([np.mean(pred[y==k]==k) for k in (0,1)])),
                target_recall=float(100*np.mean(pred[y==0]==0)),
                nontarget_recall=float(100*np.mean(pred[y==1]==1)))

def write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--require-complete",action="store_true")
    args=ap.parse_args()
    frozen=p.read(p.ROOT/"frozen.json")
    amendment(p,frozen)
    ref=old.read(old.ROOT/"frozen.json")
    rows=[]
    for spec in p.groups():
        for teacher in p.TEACHERS:
            for student in p.STUDENTS:
                paths=[p.run_folder(spec,student,a,teacher) for a in p.ARMS]
                runs=[p.validate_run(path,frozen,spec,student,a,teacher) for path,a in zip(paths,p.ARMS)]
                if not all(runs):
                    if args.require_complete: raise ValueError("Incomplete pair")
                    continue
                verify_pair(p,spec,frozen,teacher,student,runs[0]["teacher_target_cache_sha256"])
                baseline=old.run_folder(spec,student,"student_ce")
                if not old.validate_run(baseline,ref,spec,student,"student_ce"):
                    raise ValueError("Missing baseline")
                with np.load(baseline/"predictions.npz") as ce, np.load(paths[0]/"predictions.npz") as one, np.load(paths[1]/"predictions.npz") as four:
                    if not all(np.array_equal(ce[k],v[k]) for v in (one,four) for k in ("uids","y")):
                        raise ValueError("Trial identity mismatch")
                    y=ce["y"]
                    row=dict(**spec,teacher=teacher,student=student)
                    row["student_ce_ba"]=scores(y,ce["logits"])["ba"]
                    for name,z in (("one",one),("four",four)):
                        row[name+"_main_ba"]=scores(y,z["native_logits"])["ba"]
                        row[name+"_aux_ba"]=scores(y,z["aux_logits"])["ba"]
                        for metric,value in scores(y,z["logits"]).items():
                            row[name+"_fusion_"+metric]=value
                    rows.append(row)
    out=require_report_output(REPORTS_ROOT/"p300_wcc_onewin_v3/head_diagnostics.csv").parent
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/"head_diagnostics_folds.csv",rows)
    summary=[]
    for ds in p.DATASETS:
        for teacher in p.TEACHERS:
            for student in p.STUDENTS:
                group=[r for r in rows if (r["dataset"],r["teacher"],r["student"])==(ds,teacher,student)]
                if len(group)!=p.DATASETS[ds]*len(p.SEEDS): continue
                row=dict(dataset=ds,teacher=teacher,student=student)
                for k in group[0]:
                    if k not in ("dataset","teacher","student","subject","seed"):
                        row[k]=float(np.mean([r[k] for r in group]))
                for label,baseline in (("four","four_fusion_ba"),("ce","student_ce_ba")):
                    delta=[np.mean([r["one_fusion_ba"]-r[baseline] for r in group if r["subject"]==sub])
                           for sub in range(1,p.DATASETS[ds]+1)]
                    row["one_vs_"+label+"_wins"]=int(np.sum(np.array(delta)>1e-10))
                    row["one_vs_"+label+"_ties"]=int(np.sum(np.abs(delta)<=1e-10))
                    row["one_vs_"+label+"_losses"]=int(np.sum(np.array(delta)<-1e-10))
                summary.append(row)
    write_csv(out/"head_diagnostics.csv",summary)
    print(f"Verified {len(rows)} paired folds and {len(summary)} complete cells",flush=True)

if __name__=="__main__": main()
