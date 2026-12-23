"""Audit completed scale reports against the original frozen fold metrics."""
import csv,json,math,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"results/wcc_linear_scale_outer_v1"
OLD=ROOT/"results/wcc_linear_alignment_grid_outer_report_v1"
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def key(r):return tuple(r[k] for k in ("dataset","teacher","student","subject","seed"))
def main():
    while not (OUT/"coverage.json").exists():time.sleep(60)
    new=rows(OUT/"fold_metrics.csv");old={key(r):r for r in rows(OLD/"fold_metrics.csv")}
    stats=rows(OUT/"calibration_statistics.csv")
    assert len(new)==len(old)==len(stats)==729
    assert {key(r) for r in new}==set(old)=={key(r) for r in stats}
    for r in new:
        original=old[key(r)]
        assert abs(float(r["raw_frozen_ba_pct"])-float(original["c_ba_pct"]))<=1e-9,key(r)
        assert abs(float(r["ce_ba_pct"])-float(original["ce_ba_pct"]))<=1e-9,key(r)
    for r in stats:
        sm,sa,s=map(float,(r["main_std"],r["aux_std"],r["scale"]))
        assert sm>1e-12 and sa>1e-12 and math.isclose(s,sm/sa,rel_tol=1e-12)
        assert float(r["main_replay_max_abs"])<=1e-5 and float(r["aux_replay_max_abs"])<=1e-5
    result=dict(folds=729,unique=729,original_frozen_ba_matches=729,ce_matches=729,
                calibration_scale_verified=729,replay_parity_verified=729)
    (OUT/"final_audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result,flush=True)
if __name__=="__main__":main()

