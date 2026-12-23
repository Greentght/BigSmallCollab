#!/usr/bin/env python3
"""Build host and teacher-target matching tables from the completed I-M audit."""
import argparse, csv, hashlib, json
from collections import defaultdict
from pathlib import Path
from experiments.storage import require_report_output

DROOT=Path("/data1/llx/BigSmallcollab/results/bidir/wcc_csp_windows_v1/runs")
def readj(p):
    with Path(p).open(encoding="utf-8") as f: return json.load(f)
def digest(x):
    return hashlib.sha256(json.dumps(x,separators=(",",":")).encode()).hexdigest()
def writecsv(p,fields,rows):
    with p.open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def main():
    a=argparse.ArgumentParser()
    a.add_argument("--audit",default="results/wcc_csp_im_v1/audit_v2")
    a.add_argument("--out",default="results/wcc_csp_im_v1")
    o=a.parse_args()
    audit=Path(o.audit); out=Path(o.out)
    status=readj(audit/"im_audit_status.json")
    assert status["complete"] and status["observed_total"]==6345 and status["issues"]==0
    with (audit/"im_audit_provenance.csv").open(encoding="utf-8",newline="") as f: rows=list(csv.DictReader(f))
    assert len(rows)==6345
    bypair=defaultdict(dict)
    for r in rows:
        k=(r["dataset"],r["big"],r["small"],int(r["subject"]),int(r["seed"]))
        assert r["arm"] not in bypair[k]
        bypair[k][r["arm"]]=r
    assert len(bypair)==1269
    groups=defaultdict(list); detail=[]
    for (ds,big,small,sub,seed),arms in sorted(bypair.items()):
        assert set(arms)==set("IJKLM")
        targets={arms[x]["teacher_target_sha256"] for x in "JKLM"}
        assert len(targets)==1
        target=next(iter(targets))
        dpath=DROOT/(big+"_"+small)/ds/f"s{sub}_seed{seed}"/"D"/"resolved_identity.json"
        prior=readj(dpath).get("teacher_target_sha256") if dpath.is_file() else None
        old=digest(prior) if isinstance(prior,list) and len(prior)==100 else None
        match="unknown" if old is None else ("true" if old==target else "false")
        hosts={r["host"] for r in arms.values()}; assert len(hosts)==1
        host=next(iter(hosts)); assert host in ("60022","7002")
        replay={r["teacher_replay_validated_path"] for r in arms.values()}; assert len(replay)==1
        rp=next(iter(replay)); rj=readj(rp)
        dis=rj.get("disagreement_n"); assert isinstance(dis,int) and dis>=0
        row=dict(dataset=ds,big=big,small=small,subject=sub,seed=seed,host=host,teacher_match_D=match,
                 window_target_sha256=target,D_window_target_sha256=old or "",replay_disagreement_n=dis,
                 replay_validated_path=rp)
        detail.append(row);groups[(ds,big,sub,seed)].append(row)
    assert len(groups)==423
    hosts=[]; replayrows=[]
    for (ds,big,sub,seed),rs in sorted(groups.items()):
        assert len(rs)==3 and len({r["host"] for r in rs})==1
        assert len({r["replay_validated_path"] for r in rs})==1
        assert len({r["replay_disagreement_n"] for r in rs})==1
        vals=[r["teacher_match_D"] for r in rs]
        match="unknown" if "unknown" in vals else ("true" if all(x=="true" for x in vals) else "false")
        base=dict(dataset=ds,big=big,subject=sub,seed=seed,host=rs[0]["host"],teacher_match_D=match)
        hosts.append(base)
        replayrows.append(dict(**base,replay_disagreement_n=rs[0]["replay_disagreement_n"],
                               replay_validated_path=rs[0]["replay_validated_path"]))
    fields=["dataset","big","subject","seed","host","teacher_match_D"]
    paths=[require_report_output(out/x) for x in ("host.csv","teacher_match_D_detail.csv","teacher_replay_summary.csv","teacher_match_D_status.json")]
    assert not any(p.exists() for p in paths), "refusing to overwrite existing reports"
    writecsv(paths[0],fields,hosts)
    writecsv(paths[1],["dataset","big","small","subject","seed","host","teacher_match_D","window_target_sha256",
                       "D_window_target_sha256","replay_disagreement_n","replay_validated_path"],detail)
    writecsv(paths[2],fields+["replay_disagreement_n","replay_validated_path"],replayrows)
    result=dict(groups=len(hosts),pairs=len(detail),host_counts={h:sum(r["host"]==h for r in hosts) for h in ("60022","7002")},
        group_match_counts={v:sum(r["teacher_match_D"]==v for r in hosts) for v in ("true","false","unknown")},
        pair_match_counts={v:sum(r["teacher_match_D"]==v for r in detail) for v in ("true","false","unknown")},
        groups_with_hard_prediction_disagreement=sum(r["replay_disagreement_n"]>0 for r in replayrows),
        hard_prediction_disagreement_total=sum(r["replay_disagreement_n"] for r in replayrows))
    with paths[3].open("x",encoding="utf-8") as f:json.dump(result,f,indent=2);f.write("\n")
    print(json.dumps(result),flush=True)
if __name__=="__main__":main()

