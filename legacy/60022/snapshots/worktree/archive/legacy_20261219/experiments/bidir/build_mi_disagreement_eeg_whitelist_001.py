"""Build and verify a calibration-only direct row index from audited anchors."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import csv,hashlib,json
from pathlib import Path
import numpy as np
from experiments.storage import require_external_output,require_report_output,REPORTS_ROOT
NAME="mi_disagreement_eeg_001_3seed_v1"
ROOT=require_external_output(Path("/data1/llx/BigSmallcollab/results/bidir")/NAME)
OUT=require_report_output(REPORTS_ROOT/NAME/"audit.json").parent
DEST=ROOT/"stable"
PREV=Path("/data1/llx/BigSmallcollab/results/bidir/mi_discriminative_complementarity_001_3seed_v1")
SRC=Path("/data1/llx/BNCI2014001/wide_fre_band/X.npy")
def check(v,msg):
    if not v: raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""): h.update(b)
    return h.hexdigest()
def array_sha(a):
    a=np.ascontiguousarray(a);h=hashlib.sha256()
    h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()
def parse_uid(uid):
    p=uid.split("|")
    check(len(p)==7 and p[2].startswith("sub-") and p[4].startswith("run-") and p[5].startswith("event-"),"Invalid UID")
    check(p[0]=="BNCI2014001-4" and p[3]=="session-0train" and
          p[6] in ("class-left_hand","class-right_hand"),"Not calibration hand UID")
    return p[1],int(p[2].split("-")[1]),p[4][4:],int(p[5][6:])
def main():
    DEST.mkdir(parents=True,exist_ok=True);(OUT/"stable").mkdir(parents=True,exist_ok=True)
    prior=json.loads((ROOT/"audit.json").read_text())
    check(prior["status"]=="PASS" and prior["no_outer_test"],"Previous audit")
    for n in ("trials.csv","uid_counts.csv"):
        check(sha(ROOT/n)==prior["file_sha256"][n],"Anchor integrity "+n)
    with (ROOT/"trials.csv").open(newline="") as f: anchors=list(csv.DictReader(f))
    offsets={};info={};anchor_hash={}
    for r in anchors:
        uid=r["uid"];rawsha,sub,run,event=parse_uid(uid)
        check(sub==int(r["subject"]) and rawsha==r["raw_file_sha256"] and
              event==int(r["event_ordinal"]),"Anchor UID mismatch")
        rawrun=r["run"];norm=rawrun.removeprefix("run_").removeprefix("run-")
        check(norm==run and int(r["array_row"])==int(r["source_row"]),"Anchor row mismatch")
        key=(rawsha,sub,run);val=(int(r["array_row"])-event,rawrun,r["raw_file"])
        check(offsets.setdefault(key,val)==val,"Nonconstant run row offset")
        anchor_hash[uid]=r["waveform_sha256"]
    uids=set()
    for sub in range(1,10):
      for seed in (666,667,668):
        p=PREV/"features"/"BNCI2014001"/f"s{sub}_seed{seed}"
        marker=json.loads((p/"cbramod.complete.json").read_text())
        check(sha(p/"cbramod.npz")==marker["cbramod.npz"],"Feature identity hash")
        with np.load(p/"cbramod.npz",allow_pickle=False) as z:
            batch=z["train_uids"].astype(str).tolist()+z["val_uids"].astype(str).tolist()
        check(len(batch)==43 and all(parse_uid(u)[1]==sub for u in batch),"Fold UID")
        uids.update(batch)
    x=np.load(SRC,mmap_mode="r",allow_pickle=False)
    rows=[];indices=set();hash_matches=0
    for uid in sorted(uids):
        rawsha,sub,run,event=parse_uid(uid)
        offset,rawrun,rawfile=offsets[rawsha,sub,run]
        ix=offset+event
        check(ix not in indices,"Duplicate source index");indices.add(ix)
        raw=np.array(x[ix,:,:],copy=True)
        check(raw.shape==(22,1001) and raw.dtype==np.float64 and np.isfinite(raw).all(),"Waveform")
        h=array_sha(raw)
        if uid in anchor_hash:
            check(h==anchor_hash[uid],"Previously stored waveform hash mismatch");hash_matches+=1
        rows.append(dict(uid=uid,subject=sub,array_row=ix,source_row=ix,run=rawrun,
                         event_ordinal=event,raw_file=rawfile,raw_file_sha256=rawsha,waveform_sha256=h))
    check(len(rows)==828 and hash_matches==324,"Unexpected whitelist size")
    p=DEST/"calibration_whitelist.csv"
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    audit=dict(status="PASS",no_outer_test=True,whitelist_rows=len(rows),previous_wave_hash_matches=hash_matches,
      training_only_new_hashes=len(rows)-hash_matches,anchor_runs=len(offsets),
      row_method="per raw-file/subject/run offset from previously verified validation UID anchors; source_row = array_row, event ordinal added",
      source_csv_access="none; source X mmap indexed only whitelisted rows",
      initial_scan_limitation="Initial extraction read and decoded complete trials.csv lines, including unselected rows. UID suffix contains class text. White-list matching preceded CSV field parsing. Unmatched fields were not parsed, counted, persisted or used. No unselected waveform was indexed or processed.",
      provenance="Anchor hashes match prior trials.csv; training-only hashes are newly generated and lack previous per-UID persisted hashes.",
      whitelist_sha256=sha(p))
    for d in (DEST,OUT/"stable"):
        (d/"direct_index_audit.json").write_text(json.dumps(audit,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(audit,ensure_ascii=False),flush=True)
if __name__=="__main__": main()
