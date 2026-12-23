import csv,hashlib,json,sys
from pathlib import Path
import numpy as np
from experiments.bidir import wcc_final_protocol as p
from experiments.bidir.run_wcc_csp_im_v1 import ROOT,ARMS,folder

OUT=ROOT/"audit_exports"
OUT.mkdir(parents=True,exist_ok=True)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()
def uid_hash(values):
    return p.f.uid_hash([str(x) for x in values])
def metric(y,pred):
    y=np.asarray(y); pred=np.asarray(pred)
    acc=float(np.mean(pred==y)*100.0)
    labels=np.unique(y)
    ba=float(np.mean([np.mean(pred[y==c]==c) for c in labels])*100.0)
    return acc,ba,int(len(labels))
def close(a,b,tol=1e-9):
    try: return abs(float(a)-float(b)) <= tol
    except (TypeError,ValueError): return False

plan=json.load(open(ROOT/"shard_plan.json"))
indices=plan["indices"]
excluded=plan["excluded"]
groups=p.all_teacher_groups()
assert plan["host"]=="7002" and len(indices)==103 and len(groups)==423
assert indices==[i for i in range(422,314,-1) if i not in set(excluded)]
runner=Path(p.__file__).resolve().parent/"run_wcc_csp_im_v1.py"
runner_sha=sha(runner)
rows=[]; errors=[]; group_seen=set(); csp_map={}
for idx in indices:
    g=groups[idx]
    group_key=(g["teacher"],g["dataset"],g["subject"],g["seed"])
    if group_key in group_seen: errors.append(f"duplicate group {idx} {group_key}")
    group_seen.add(group_key)
    within={}
    for student in p.STUDENTS:
        pair=g["teacher"]+"_"+student
        for arm in ARMS:
            sp=p.job(pair,g["dataset"],subject=g["subject"],seed=g["seed"])
            d=folder(sp,arm)
            names=("evaluation.json","predictions.npz","resolved_identity.json","training.json")
            paths={n:d/n for n in names}
            missing=[n for n,q in paths.items() if not q.is_file()]
            if missing:
                errors.append(f"missing index={idx} {pair} {arm}: {missing}")
                continue
            completion=json.load(open(d/"completion.json"))
            expected_hashes={n:sha(q) for n,q in paths.items()}
            if completion.get("files")!=expected_hashes:
                errors.append(f"completion hash mismatch index={idx} {pair} {arm}")
            if completion.get("job")!=sp or completion.get("arm")!=arm:
                errors.append(f"completion identity mismatch index={idx} {pair} {arm}")
            ev=json.load(open(paths["evaluation.json"]))
            ident=json.load(open(paths["resolved_identity.json"]))
            if ev.get("job")!=sp or ev.get("dataset")!=g["dataset"] or ev.get("pair")!=pair or ev.get("subject")!=g["subject"] or ev.get("seed")!=g["seed"]:
                errors.append(f"evaluation identity mismatch index={idx} {pair} {arm}")
            if ev.get("evaluation_scope")!="test" or ev.get("epochs")!=100:
                errors.append(f"evaluation scope/epochs mismatch index={idx} {pair} {arm}")
            if ev.get("student_aux_head") is not False or ident.get("student_aux_head") is not False:
                errors.append(f"unexpected student auxiliary head index={idx} {pair} {arm}")
            if ident.get("experiment_arm")!=arm or ident.get("runner_sha256")!=runner_sha or completion.get("runner_sha256")!=runner_sha:
                errors.append(f"runner/arm identity mismatch index={idx} {pair} {arm}")
            if any(ident.get(k) is None for k in ("source_manifest_sha256","train_uid_sha256","test_uid_sha256")):
                errors.append(f"missing split/source identity index={idx} {pair} {arm}")
            with np.load(paths["predictions.npz"],allow_pickle=False) as z:
                keys=set(z.files)
                if not {"uids","y","student_logits",student}.issubset(keys):
                    errors.append(f"prediction keys missing index={idx} {pair} {arm}: {sorted(keys)}")
                    continue
                uids=z["uids"].astype(str)
                y=np.asarray(z["y"],dtype=np.int64)
                pred=np.asarray(z[student],dtype=np.int64)
                logits=np.asarray(z["student_logits"])
                if len(uids)!=len(y) or len(y)!=len(pred) or logits.shape[0]!=len(y):
                    errors.append(f"prediction length mismatch index={idx} {pair} {arm}")
                    continue
                th=uid_hash(uids)
                if th!=ident.get("test_uid_sha256"):
                    errors.append(f"test UID hash mismatch index={idx} {pair} {arm}")
                if not np.array_equal(np.argmax(logits,axis=-1),pred):
                    errors.append(f"saved logits/predictions disagree index={idx} {pair} {arm}")
                acc,ba,nclass=metric(y,pred)
            saved=ev.get("models",{}).get(student,{})
            if not close(acc,saved.get("accuracy")) or not close(ba,saved.get("balanced_accuracy")):
                errors.append(f"recomputed metric mismatch index={idx} {pair} {arm}: {acc,ba} vs {saved}")
            within[(student,arm)]=(uids.copy(),y.copy(),ident.get("source_manifest_sha256"),ident.get("train_uid_sha256"),ident.get("test_uid_sha256"))
            csp=ident.get("csp_identity",{})
            canonical=csp.get("path")
            if not canonical or not canonical.startswith("/data1/llx/"):
                errors.append(f"bad CSP canonical path index={idx} {pair} {arm}: {canonical}")
            else:
                actual=canonical.replace("/data1/llx/","/data/llx/",1)
                cp=Path(actual); mp=cp.with_suffix(".json")
                if not cp.is_file() or not mp.is_file():
                    errors.append(f"missing CSP input index={idx}: {actual}")
                else:
                    got,meta=sha(cp),sha(mp)
                    if got!=csp.get("sha256") or meta!=csp.get("metadata_sha256"):
                        errors.append(f"CSP hash mismatch index={idx} {pair} {arm}")
                    csp_map[canonical]=dict(actual_path=actual,canonical_path=canonical,sha256=got,metadata_sha256=meta)
            replay=ident.get("teacher_replay_audit",{})
            rp=Path(replay.get("path",""))
            if not rp.is_file() or sha(rp)!=replay.get("sha256"):
                errors.append(f"teacher replay audit hash mismatch index={idx} {pair} {arm}")
                replay_obj={}
            else:
                replay_obj=json.load(open(rp))
                if replay_obj.get("teacher")!=g["teacher"] or replay_obj.get("dataset")!=g["dataset"] or replay_obj.get("subject")!=g["subject"] or replay_obj.get("seed")!=g["seed"]:
                    errors.append(f"teacher replay identity mismatch index={idx} {pair} {arm}")
            rows.append(dict(
                group_index=idx,host="7002",dataset=g["dataset"],big=g["teacher"],small=student,pair=pair,
                subject=g["subject"],seed=g["seed"],arm=arm,
                acc_pct=acc,ba_pct=ba,n_test=len(y),n_classes=nclass,
                test_uid_sha256=th,source_manifest_sha256=ident.get("source_manifest_sha256"),
                train_uid_sha256=ident.get("train_uid_sha256"),
                prediction_sha256=sha(paths["predictions.npz"]),
                evaluation_sha256=sha(paths["evaluation.json"]),
                resolved_identity_sha256=sha(paths["resolved_identity.json"]),
                training_sha256=sha(paths["training.json"]),
                completion_sha256=sha(d/"completion.json"),
                teacher_target_sha256=ident.get("teacher_target_sha256"),
                teacher_target_series_sha256=json.dumps(ident.get("teacher_target_series_sha256",{}),sort_keys=True,separators=(",",":")),
                teacher_replay_sha256=replay.get("sha256"),
                teacher_replay_disagreement_n=replay_obj.get("disagreement_n"),
                csp_sha256=csp.get("sha256"),
            ))
    base=next(iter(within.values()),None)
    if base is None or len(within)!=len(p.STUDENTS)*len(ARMS):
        errors.append(f"incomplete group {idx} observed={len(within)}")
    else:
        for k,v in within.items():
            if not np.array_equal(v[0],base[0]) or not np.array_equal(v[1],base[1]) or v[2:5]!=base[2:5]:
                errors.append(f"cross-arm test split/source mismatch index={idx} arm={k}")
if len(rows)!=1545: errors.append(f"row count mismatch: {len(rows)}")
if len(group_seen)!=103: errors.append(f"group count mismatch: {len(group_seen)}")
expected_csp=len({(groups[i]["dataset"],groups[i]["subject"],groups[i]["seed"]) for i in indices})
if len(csp_map)!=expected_csp: errors.append(f"CSP map count mismatch: {len(csp_map)} vs {expected_csp}")
csv_path=OUT/"wcc_csp_im_7002_external_test_1545.csv"
with csv_path.open("w",encoding="utf-8-sig",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
summary=dict(status="PASS" if not errors else "FAIL",host="7002",source_run_root=str(ROOT),
    source_code_commit="de675582de438a0ea588e4d4f6926c610db41d50",rows=len(rows),expected_rows=1545,
    teacher_groups=len(group_seen),expected_teacher_groups=103,pairs_per_group=len(p.STUDENTS),arms=list(ARMS),
    expected_epochs=100,accuracy_recomputed_from="predictions.npz student class predictions",
    ba_recomputed_from="mean recall across test-set classes in predictions.npz",
    completion_files_checked=4*len(rows),csp_npz_sidecars_checked=len(csp_map),expected_csp_npz_sidecars=expected_csp,
    groups_by_dataset={ds:sum(1 for x in group_seen if x[1]==ds) for ds in sorted({x[1] for x in group_seen})},
    identity_and_metric_errors=errors,csv_path=str(csv_path),csp_path_map=list(csp_map.values()))
summary_path=OUT/"wcc_csp_im_7002_external_test_audit.json"
summary["csv_sha256"]=sha(csv_path)
summary_path.write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
print(json.dumps({k:summary[k] for k in ("status","rows","expected_rows","teacher_groups","completion_files_checked","csp_npz_sidecars_checked","csv_path","csv_sha256")},indent=2))
if errors:
    print("ERRORS",json.dumps(errors[:100],indent=2))
    sys.exit(1)
