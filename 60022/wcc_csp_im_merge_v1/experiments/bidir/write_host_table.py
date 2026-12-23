#!/usr/bin/env python3
"""Export audited host allocation and teacher/replay sensitivity tables."""
import csv, hashlib, json
from pathlib import Path
from experiments.bidir.wcc_final_protocol import all_teacher_groups
from experiments.bidir.run_wcc_csp_im_v1 import ROOT, ARMS, valid
from experiments.storage import require_report_output

DROOT=Path("/data1/llx/BigSmallcollab/results/bidir/wcc_csp_windows_v1/runs")
def readj(p):
    with Path(p).open(encoding="utf-8") as f:return json.load(f)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()
def dhash(pair,ds,s,z):
    p=DROOT/pair/ds/f"s{s}_seed{z}"/"D"/"resolved_identity.json"
    if not p.is_file():return None
    v=readj(p).get("teacher_target_sha256")
    if not isinstance(v,list) or len(v)!=100:return None
    return hashlib.sha256(json.dumps(v,separators=(",",":")).encode()).hexdigest()
def main():
    report=Path("results/wcc_csp_im_v1")
    report.mkdir(parents=True,exist_ok=True)
    hostout=require_report_output(report/"host.csv")
    replayout=require_report_output(report/"teacher_replay.csv")
    merged={}
    mp=ROOT/"im7002_merge_provenance.jsonl"
    if mp.is_file():
        with mp.open(encoding="utf-8") as f:
            for line in f:
                x=json.loads(line)
                merged[(x["dataset"],x["teacher"],int(x["subject"]),int(x["seed"]))]=x
    hosts=[]; replays=[]
    for i,g in enumerate(all_teacher_groups()):
        teacher=g["teacher"];ds=g["dataset"];s=int(g["subject"]);z=int(g["seed"])
        pairs=[teacher+"_"+small for small in ("ifnet","eegnet","adfcnn")]
        provenance=[]; matches=[]; window_hashes=[]
        for pair in pairs:
            ids=[]
            for arm in ARMS:
                sp=dict(pair=pair,dataset=ds,subject=s,seed=z)
                if not valid(sp,arm):raise RuntimeError(f"incomplete group {i} {pair} {arm}")
                ident=readj(ROOT/"runs"/pair/ds/f"s{s}_seed{z}"/arm/"resolved_identity.json")
                ids.append(ident)
            if any(x.get("student_aux_head") is not False for x in ids):
                raise RuntimeError(f"auxiliary student head found {i} {pair}")
            series=[x.get("teacher_target_series_sha256") for x in ids]
            if any(x!=series[0] for x in series):raise RuntimeError(f"teacher series differs within arms {i} {pair}")
            window=series[0].get("window_probe_sha256") if isinstance(series[0],dict) else None
            window_hashes.append(window)
            old=dhash(pair,ds,s,z)
            matches.append(None if old is None or window is None else old==window)
            for x in ids:
                rp=x.get("teacher_replay_audit")
                if not isinstance(rp,dict) or not rp.get("path") or not rp.get("sha256"):raise RuntimeError(f"replay provenance missing {i} {pair}")
                p=Path(rp["path"])
                if not p.is_file():
                    mx=merged.get((ds,teacher,s,z))
                    if mx is None or mx.get("teacher_replay_sha256")!=rp["sha256"]:raise RuntimeError(f"replay mapping missing {i} {pair}")
                    p=ROOT/mx["teacher_replay_path"]
                if not p.is_file() or sha(p)!=rp["sha256"]:raise RuntimeError(f"replay SHA mismatch {i} {pair}")
                provenance.append((rp["path"],rp["sha256"]))
        if len(set(provenance))!=1:raise RuntimeError(f"teacher replay differs within group {i}")
        if any(x is None for x in matches):match="unknown"
        else:match="true" if all(matches) else "false"
        replay_path,replay_sha=provenance[0]
        rj=readj(replay_path)
        host=("7002" if replay_path.startswith("/data/llx/") else
              "60022" if replay_path.startswith("/data1/llx/") else "unknown")
        if host=="unknown":raise RuntimeError(f"unrecognized physical host path {replay_path}")
        hosts.append(dict(dataset=ds,big=teacher,subject=s,seed=z,host=host,teacher_match_D=match))
        replays.append(dict(dataset=ds,big=teacher,subject=s,seed=z,host=host,
                           teacher_match_D=match,teacher_target_window_sha256=";".join(str(x) for x in window_hashes),
                           replay_disagreement_n=rj.get("disagreement_n"),replay_sha256=replay_sha,
                           replay_path=replay_path))
    fields=["dataset","big","subject","seed","host","teacher_match_D"]
    with hostout.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(hosts)
    fields2=["dataset","big","subject","seed","host","teacher_match_D","teacher_target_window_sha256","replay_disagreement_n","replay_sha256","replay_path"]
    with replayout.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields2);w.writeheader();w.writerows(replays)
    print(json.dumps({"groups":len(hosts),"hosts":{h:sum(r["host"]==h for r in hosts) for h in ("60022","7002")},
                      "teacher_match_D":{x:sum(r["teacher_match_D"]==x for r in hosts) for x in ("true","false","unknown")},
                      "host_csv":str(hostout),"replay_csv":str(replayout)},ensure_ascii=False))
if __name__=="__main__":main()

