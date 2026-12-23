"""Compare direct-index replay with original exported tables."""
import csv,hashlib,json
from pathlib import Path
from experiments.storage import require_external_output,require_report_output,REPORTS_ROOT
base=Path("/data1/llx/BigSmallcollab/results/bidir")
a=base/"mi_disagreement_eeg_001_3seed_v1"
b=base/"mi_disagreement_eeg_001_3seed_direct_v1"
out=require_report_output(REPORTS_ROOT/a.name/"stable"/"direct_replay_audit.json").parent
def table(p):
    with p.open(newline="") as f: return list(csv.DictReader(f))
def main():
    result={}
    for n in ("pairs.csv","trials.csv","fold_reference.csv","uid_counts.csv","uid_seed_counts.csv"):
        x,y=table(a/n),table(b/n)
        if x!=y: raise ValueError("Table mismatch "+n)
        result[n]=dict(rows=len(x),identical_values=True)
    old=json.loads((a/"audit.json").read_text());new=json.loads((b/"audit.json").read_text())
    for k in ("status","no_outer_test","pair_rows","pair_counts","fold_reference_rows","unique_validation_uids",
              "unique_calibration_uids","all_uid_categories","within_seed_reversal_uids","cross_seed_reversal_uids"):
        if old[k]!=new[k]: raise ValueError("Audit mismatch "+k)
    v=dict(status="PASS",no_outer_test=True,source_csv_reopened=False,table_comparisons=result,
           pair_counts=new["pair_counts"],note="All five tables match exactly as records. Direct index only.")
    for d in (require_external_output(a/"stable"),out):
        d.mkdir(parents=True,exist_ok=True)
        (d/"direct_replay_audit.json").write_text(json.dumps(v,indent=2)+"\n")
    print("PASS",json.dumps(v),flush=True)
if __name__=="__main__":main()
