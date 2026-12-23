"""Verify final report coverage and summarize provenance."""
import csv,json
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"results/wcc_linear_alignment_grid_outer_report_v1"
def main():
    with (OUT/"fold_metrics.csv").open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==729
    keys={(r["dataset"],r["teacher"],r["student"],r["subject"],r["seed"]) for r in rows}
    assert len(keys)==729
    assert {r["teacher"] for r in rows}=={"neurogpt","cbramod","mirepnet"}
    source=Counter(json.loads(r["student_source"])["source"] for r in rows)
    assert sum(source.values())==729
    ce_keys={(r["dataset"],r["student"],r["subject"],r["seed"]) for r in rows}
    assert len(ce_keys)==243
    assert source["reused_old_outer"]==81
    inventory=dict(c_folds=len(rows),unique_student_ce=len(ce_keys),c_source_counts=dict(source),
        reused_previous_outer_c=81,previous_outer_ifnet_ce=81,
        reused_historical_erp_eegnet_adfcnn_ce=108,new_matched_mi_eegnet_adfcnn_ce=54,
        newly_trained_c=648,teachers=["neurogpt","cbramod","mirepnet"],
        teacher_target_replay="NeuroGPT 81 groups regenerated for new students; target SHA matched prior outer",
        note="New C includes valid IFNet folds trained in v3 and reused in v4. Invalid v3 EEGNet/ADFCNN C excluded.")
    (OUT/"execution_inventory.json").write_text(json.dumps(inventory,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(inventory,indent=2),flush=True)
if __name__=="__main__":main()

