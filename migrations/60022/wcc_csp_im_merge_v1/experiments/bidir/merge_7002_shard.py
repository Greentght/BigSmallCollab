#!/usr/bin/env python3
"""Safely import audited WCC I-M shards from 7002 without overwriting 60022 outputs."""
import argparse, csv, fcntl, hashlib, json, os, shutil, sys, tarfile, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
from experiments.bidir.wcc_final_protocol import all_teacher_groups
from experiments.bidir.run_wcc_csp_im_v1 import ROOT, ARMS, folder, valid

EXPECTED_PILOT = {315, 336, 351, 375, 399}
TAIL = set(range(315, 423)) - EXPECTED_PILOT

def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1<<20), b""): h.update(b)
    return h.hexdigest()

def readj(p):
    with Path(p).open(encoding="utf-8") as f: return json.load(f)

def clean_extract(tf, dest):
    base=dest.resolve()
    for m in tf.getmembers():
        q=(dest/m.name).resolve()
        if q!=base and base not in q.parents: raise ValueError("archive path traversal")
        if m.issym() or m.islnk() or not (m.isfile() or m.isdir()):
            raise ValueError("archive links or special files are forbidden")
    tf.extractall(dest)

def group_id(g):
    return (g["teacher"],g["dataset"],int(g["subject"]),int(g["seed"]))

def dest_group(g):
    t,d,s,z=group_id(g)
    return ROOT/"runs"/(t+"_ifnet")/d/f"s{s}_seed{z}"

def pair_specs(g):
    t,d,s,z=group_id(g)
    return [dict(pair=t+"_"+sm,dataset=d,subject=s,seed=z) for sm in ("ifnet","eegnet","adfcnn")]

def earliest_pending():
    for i,g in enumerate(all_teacher_groups()):
        if not all(valid(sp,a) for sp in pair_specs(g) for a in ARMS):
            return i
    return len(all_teacher_groups())

def verify_group(stage, g, manifest, cspmaps):
    idx=int(g["index"])
    if idx not in TAIL: raise ValueError(f"index outside reserved tail: {idx}")
    if g.get("host") not in (None,"7002"): raise ValueError("unexpected group host")
    tg=all_teacher_groups()[idx]
    exp={"teacher":tg["teacher"],"dataset":tg["dataset"],"subject":int(tg["subject"]),"seed":int(tg["seed"])}
    for k,v in exp.items():
        if g.get(k)!=v: raise ValueError(f"group {idx} mismatch in {k}")
    expected_pairs=[g["teacher"]+"_"+sm for sm in ("ifnet","eegnet","adfcnn")]
    if g.get("pairs")!=expected_pairs or g.get("arms")!=list(ARMS):
        raise ValueError(f"group {idx} pair/arm list mismatch")
    target=None; testuids=None; replay_ids=[]
    for pair in expected_pairs:
        for arm in ARMS:
            rel=Path("runs")/pair/g["dataset"]/f"s{int(g['subject'])}_seed{int(g['seed'])}"/arm
            p=stage/rel
            if not p.is_dir(): raise ValueError(f"missing arm {rel}")
            c=readj(p/"completion.json"); ev=readj(p/"evaluation.json")
            ident=readj(p/"resolved_identity.json"); tr=readj(p/"training.json")
            if c.get("arm")!=arm or c.get("job")!=ev.get("job"): raise ValueError(f"completion identity mismatch {rel}")
            j=ev.get("job",{})
            if (j.get("pair"),j.get("dataset"),int(j.get("subject",-1)),int(j.get("seed",-1)),j.get("arm")) != (pair,g["dataset"],int(g["subject"]),int(g["seed"]),arm):
                raise ValueError(f"evaluation job mismatch {rel}")
            if set(c.get("files",{}))!={"evaluation.json","predictions.npz","resolved_identity.json","training.json"}:
                raise ValueError(f"unexpected completion file set {rel}")
            for name,h in c["files"].items():
                if sha(p/name)!=h: raise ValueError(f"completion hash mismatch {rel}/{name}")
            if ident.get("student_aux_head") is not False: raise ValueError(f"student auxiliary head enabled {rel}")
            if not tr.get("weight_audit",{}).get("passed"): raise ValueError(f"weight audit failed {rel}")
            if ident.get("teacher_target_split")!="calibration_train" or ident.get("probe_source_split")!="calibration_train":
                raise ValueError(f"teacher target split mismatch {rel}")
            ti=(ident.get("teacher_target_uid_sha256"),ident.get("teacher_target_series_sha256"),ident.get("csp_identity"))
            if target is None: target=ti
            elif ti!=target: raise ValueError(f"teacher/CSP target changed across arms/pairs at {rel}")
            u=ident.get("test_uid_sha256")
            if testuids is None: testuids=u
            elif u!=testuids: raise ValueError(f"test UID mismatch at {rel}")
            ra=ident.get("teacher_replay_audit")
            if not isinstance(ra,dict) or not ra.get("path") or not ra.get("sha256"):
                raise ValueError(f"teacher replay provenance absent at {rel}")
            replay_ids.append(ra)
            ci=ident.get("csp_identity",{})
            actual=ci.get("path","")
            if not actual.startswith("/data/llx/"):
                raise ValueError(f"CSP path is not the recorded 7002 path at {rel}")
            canonical="/data1/llx/"+actual[len("/data/llx/"):]
            cm=cspmaps.get(actual)
            if not cm or cm.get("canonical_path")!=canonical or cm.get("sha256")!=ci.get("sha256") or cm.get("metadata_sha256")!=ci.get("metadata_sha256"):
                raise ValueError(f"CSP path mapping missing/mismatch {actual}")
            for q,expected in ((Path(canonical),ci.get("sha256")),(Path(canonical).with_suffix(".json"),ci.get("metadata_sha256"))):
                if not q.is_file() or sha(q)!=expected: raise ValueError(f"mapped CSP file/hash mismatch {q}")
    if not all(x==replay_ids[0] for x in replay_ids): raise ValueError(f"teacher replay provenance differs across group {idx}")
    ra=replay_ids[0]
    rpath=Path(manifest["source_run_root"])/Path(ra["path"]).relative_to(manifest["source_run_root"])
    rel=rpath.relative_to(manifest["source_run_root"])
    replay=stage/rel
    if not replay.is_file() or sha(replay)!=ra["sha256"]: raise ValueError(f"teacher replay JSON/hash mismatch {rel}")
    if g.get("teacher_replay_sha256")!=ra["sha256"]: raise ValueError("manifest teacher replay SHA mismatch")
    if g.get("teacher_replay_path")!=ra["path"]: raise ValueError("manifest teacher replay path mismatch")
    droot=Path("/data1/llx/BigSmallcollab/results/bidir/wcc_csp_windows_v1/runs")
    matches=[]
    winhash=target[1].get("window_probe_sha256") if isinstance(target[1],dict) else None
    for pair in expected_pairs:
        dp=droot/pair/g["dataset"]/f"s{int(g['subject'])}_seed{int(g['seed'])}"/"D"/"resolved_identity.json"
        if not dp.is_file() or not winhash:
            matches.append(None); continue
        old=readj(dp).get("teacher_target_sha256")
        if not isinstance(old,list) or len(old)!=100:
            matches.append(None); continue
        oldhash=hashlib.sha256(json.dumps(old,separators=(",",":")).encode()).hexdigest()
        matches.append(oldhash==winhash)
    match=None if any(x is None for x in matches) else all(matches)
    if g.get("teacher_target_hash_match_D") is not match:
        raise ValueError(f"manifest D teacher hash flag mismatch group {idx}: {g.get('teacher_target_hash_match_D')} != {match}")
    return expected_pairs, rel.as_posix(), ra["sha256"], target, match

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("archive",type=Path)
    ap.add_argument("--guard",type=int,default=20)
    ap.add_argument("--dry-run",action="store_true")
    a=ap.parse_args()
    root=Path(ROOT); bundle=Path(a.archive)
    with tarfile.open(bundle,"r:*") as tf:
        temp=Path(tempfile.mkdtemp(prefix=".im7002-stage-",dir=root))
        try:
            clean_extract(tf,temp)
            m=readj(temp/"shard_manifest.json")
            if m.get("schema_version")!=1 or m.get("host")!="7002":
                raise ValueError("unsupported shard manifest")
            if not Path(m["source_run_root"]).is_absolute(): raise ValueError("source run root must be absolute")
            cspmaps={x["actual_path"]:x for x in m.get("csp_path_map",[])}
            gs=m.get("groups",[])
            inds=[int(g["index"]) for g in gs]
            if len(set(inds))!=len(inds): raise ValueError("duplicate group index")
            if inds!=sorted(inds,reverse=True): raise ValueError("groups must be ordered descending")
            checked=[]
            for g in gs: checked.append((g,*verify_group(temp,g,m,cspmaps)))
            # Never import a group while 60022 is at or within the configured guard.
            pending=earliest_pending()
            eligible=[x for x in checked if int(x[0]["index"])-pending>a.guard]
            deferred=[int(x[0]["index"]) for x in checked if int(x[0]["index"])-pending<=a.guard]
            for g,pairs,replay_rel,replay_sha,target,match in eligible:
                idx=int(g["index"])
                pending=earliest_pending()
                if idx-pending<=a.guard:
                    deferred.append(idx)
                    continue
                # Complete parent folder is moved as one atomic rename. Any existing folder is a hard conflict.
                src=temp/"runs"/pairs[0]/g["dataset"]/f"s{g['subject']}_seed{g['seed']}"
                # three pair directories are distributed, so perform an all-target precheck before installing.
                dests=[root/"runs"/p/g["dataset"]/f"s{g['subject']}_seed{g['seed']}" for p in pairs]
                sources=[temp/"runs"/p/g["dataset"]/f"s{g['subject']}_seed{g['seed']}" for p in pairs]
                install=[]
                for src,dest in zip(sources,dests):
                    if not dest.exists(): install.append((src,dest)); continue
                    # Idempotent resume is allowed only when every committed file is byte-identical.
                    for arm in ARMS:
                        old=dest/arm; new=src/arm
                        if not old.is_dir() or not new.is_dir(): raise FileExistsError(f"partial/active destination {old}")
                        for name in ("completion.json","evaluation.json","predictions.npz","resolved_identity.json","training.json"):
                            if not (old/name).is_file() or sha(old/name)!=sha(new/name):
                                raise FileExistsError(f"destination content differs, refusing overwrite: {old/name}")
                replay_src=temp/replay_rel
                replay_dst=root/replay_rel
                if replay_dst.exists():
                    if sha(replay_dst)!=replay_sha: raise FileExistsError(f"teacher replay collision {replay_dst}")
                if a.dry_run: continue
                replay_dst.parent.mkdir(parents=True,exist_ok=True)
                if not replay_dst.exists():
                    temp_replay=replay_dst.with_name(replay_dst.name+".merge_tmp")
                    if temp_replay.exists(): raise FileExistsError(temp_replay)
                    shutil.copy2(replay_src,temp_replay)
                    if sha(temp_replay)!=replay_sha: raise ValueError("copied teacher replay hash mismatch")
                    os.rename(temp_replay,replay_dst)
                for src,dest in install:
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    os.rename(src,dest)
                row={"index":idx,"host":"7002","teacher":g["teacher"],"dataset":g["dataset"],"subject":int(g["subject"]),
                     "seed":int(g["seed"]),"pairs":pairs,"teacher_replay_path":replay_rel,"teacher_replay_sha256":replay_sha,
                     "csp_path_map":m.get("csp_path_map",[]),"teacher_target_uid_sha256":target[0],
                     "teacher_target_window_sha256":target[1].get("window_probe_sha256") if isinstance(target[1],dict) else None,
                     "teacher_target_hash_match_D":match}
                provenance=root/"im7002_merge_provenance.jsonl"
                prior={}
                if provenance.is_file():
                    for line in provenance.read_text(encoding="utf-8").splitlines():
                        old=json.loads(line);prior[int(old["index"])]=old
                if idx in prior:
                    if prior[idx]!=row:raise ValueError(f"conflicting existing merge provenance for group {idx}")
                else:
                    with provenance.open("a",encoding="utf-8") as f:
                        f.write(json.dumps(row,ensure_ascii=False)+"\n")
            print(json.dumps({"bundle":str(bundle),"groups_checked":len(checked),"eligible":[int(x[0]["index"]) for x in eligible],
                              "deferred":deferred,"min_pending":pending,"dry_run":a.dry_run},ensure_ascii=False))
        finally:
            shutil.rmtree(temp,ignore_errors=True)

if __name__=="__main__": main()

