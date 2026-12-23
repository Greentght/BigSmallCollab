"""Trace calibration-only disagreement predictions to physical EEG and compute fixed diagnostics."""
from __future__ import annotations
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS",
          "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[k]="1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE","1")
import csv,hashlib,json,shutil
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from scipy.signal import welch
from experiments.storage import REPORTS_ROOT,require_external_output,require_report_output

NAME="mi_disagreement_eeg_001_3seed_v1"
ROOT=require_external_output(Path("/data1/llx/BigSmallcollab/results/bidir")/NAME)
OUT=require_report_output(REPORTS_ROOT/NAME/"audit.json").parent
SRC=Path("/data1/llx/BNCI2014001/wide_fre_band")
PREV=Path("/data1/llx/BigSmallcollab/results/bidir/mi_discriminative_complementarity_001_3seed_v1")
OLD=Path("/data1/llx/BigSmallcollab/results/bidir/wcc_five_arm_001_9pair_3seed_v1")
DATA="BNCI2014001"
TEACHERS=("cbramod","mirepnet","neurogpt")
STUDENTS=("ifnet","eegnet","adfcnn")
SEEDS=(666,667,668)
EPS=1e-12
def check(ok,msg):
    if not ok: raise ValueError(msg)
def read(p): return json.loads(p.read_text())
def sha_file(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()
def array_sha(a):
    a=np.ascontiguousarray(a);h=hashlib.sha256()
    h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()
def uid_sha(u): return hashlib.sha256(json.dumps(list(u),ensure_ascii=False).encode()).hexdigest()
def write_json(p,data): p.write_text(json.dumps(data,indent=2,ensure_ascii=False,sort_keys=True,allow_nan=False)+"\n")
def write_csv(p,rows):
    check(bool(rows),"Empty CSV "+str(p))
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def spectrum(x):
    f,p=welch(x,fs=250,window="hann",nperseg=250,noverlap=125 if x.shape[-1]>250 else 0,
              detrend="constant",scaling="density",axis=-1)
    return f,p
def band_logs(x):
    f,p=spectrum(x)
    return np.stack([np.log(np.maximum(p[:,(f>=lo)&(f<hi)].sum(axis=1),EPS))
                     for lo,hi in ((8,13),(13,30))])
def compute_physical(x,channels):
    # x is the same 1000-sample crop used by the frozen training protocol.
    f,psd=spectrum(x)
    band=np.stack([np.log(np.maximum(psd[:,(f>=lo)&(f<hi)].sum(axis=1),EPS))
                   for lo,hi in ((8,13),(13,30))])
    win=np.stack([band_logs(x[:,i*250:(i+1)*250]) for i in range(4)])
    c3,c4=channels.index("C3"),channels.index("C4")
    sm=[channels.index(c) for c in ("C3","C4","Cz","C1","C2","C5","C6","FC3","FC4","CP3","CP4")]
    post=[channels.index(c) for c in ("P1","Pz","P2","POz")]
    other=[i for i in range(len(channels)) if i not in sm]
    vals={}
    for j,b in enumerate(("mu","beta")):
        v=band[j];w=win[:,j,:];d=w[:,c3]-w[:,c4];mean_sign=np.sign(d.mean())
        vals.update({b+"_log_power_c3":float(v[c3]),b+"_log_power_c4":float(v[c4]),
          b+"_log_power_mean_c3_c4":float((v[c3]+v[c4])/2),
          b+"_c3_minus_c4":float(v[c3]-v[c4]),b+"_abs_c3_minus_c4":float(abs(v[c3]-v[c4])),
          b+"_window_sd_c3":float(w[:,c3].std()),b+"_window_sd_c4":float(w[:,c4].std()),
          b+"_window_sd_difference":float(d.std()),
          b+"_window_sign_consistency":float(np.mean(np.sign(d)==mean_sign)),
          b+"_sensorimotor_minus_posterior":float(v[sm].mean()-v[post].mean()),
          b+"_sensorimotor_minus_other":float(v[sm].mean()-v[other].mean())})
    avg=psd.mean(axis=0);keep=(f>=1)&(f<=75);total=float(avg[keep].sum())
    q=avg[keep]/max(total,EPS)
    med=float(np.median(x));mad=float(np.median(np.abs(x-med)))
    centered=x-x.mean(axis=1,keepdims=True)
    eig=np.maximum(np.linalg.eigvalsh(centered@centered.T/(x.shape[1]-1)),0)
    ep=eig/max(float(eig.sum()),EPS)
    vals.update(global_peak_to_peak_uv=float(np.ptp(x)),global_max_abs_uv=float(np.abs(x).max()),
       global_extreme_fraction_6mad=float(np.mean(np.abs(x-med)>6*max(mad,EPS))),
       relative_power_1_4=float(avg[(f>=1)&(f<4)].sum()/max(total,EPS)),
       relative_power_40_75=float(avg[(f>=40)&(f<=75)].sum()/max(total,EPS)),
       spectral_entropy_1_75=float(-np.sum(q*np.log(np.maximum(q,EPS)))/np.log(len(q))),
       cov_top_eigen_fraction=float(ep[-1]),cov_effective_rank=float(np.exp(-np.sum(ep*np.log(np.maximum(ep,EPS))))))
    check(all(np.isfinite(v) for v in vals.values()),"Nonfinite physical metric")
    return vals,band.reshape(-1)

def main():
    ROOT.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    prior_audit=read(REPORTS_ROOT/PREV.name/"audit.json")
    check(prior_audit["status"]=="PASS" and prior_audit["no_outer_test"],"Prior audit unavailable")
    source=read(SRC/"manifest.json");channels=source["channels"]
    check(source["source_unit"]=="microvolt" and source["sampling_rate_hz"]==250
          and len(channels)==22 and source["class_map"]["left_hand"]==0
          and source["class_map"]["right_hand"]==1 and source["dataset_event_interval_s"]==[2,6],
          "Source metadata mismatch")
    srcsha=sha_file(SRC/"manifest.json")
    folds={};allowed={};uid_labels={}
    # All UID arrays are from already audited inner folds. No outer predictions are opened.
    for subject in range(1,10):
     for seed in SEEDS:
      p=PREV/"features"/DATA/f"s{subject}_seed{seed}"
      refp=OLD/"runs"/DATA/f"s{subject}_seed{seed}"/"cbramod"/"evaluation.json"
      ref=read(refp)
      check(ref["scope"]=="inner_validation","Unexpected reference scope")
      models={}
      for model in TEACHERS+STUDENTS:
       marker=read(p/(model+".complete.json"))
       check(marker=={n:sha_file(p/n) for n in (model+".npz",model+".json")},"Prior feature file hash mismatch")
       rec=read(p/(model+".json"))
       check(rec["scope"]=="inner_train_and_validation_only" and
             rec["train_uid_sha256"]==ref["train_uid_sha256"] and
             rec["val_uid_sha256"]==ref["val_uid_sha256"],"Feature source mismatch")
       with np.load(p/(model+".npz"),allow_pickle=False) as z:
        d={k:z[k].copy() for k in ("train_uids","val_uids","train_y","val_y","val_main_logits")}
        if model in STUDENTS: d["val_fused_logits"]=z["val_fused_logits"].copy()
       models[model]=d
      first=models[TEACHERS[0]]
      tu=first["train_uids"].astype(str).tolist();vu=first["val_uids"].astype(str).tolist()
      ty=first["train_y"].tolist();vy=first["val_y"].tolist()
      check(len(tu)==29 and len(vu)==14 and len(set(tu+vu))==43 and
            uid_sha(tu)==ref["train_uid_sha256"] and uid_sha(vu)==ref["val_uid_sha256"] and
            tu==ref["train_uids"] and vu==ref["val_uids"],"Frozen UID mismatch")
      for m,d in models.items():
       check(d["train_uids"].astype(str).tolist()==tu and d["val_uids"].astype(str).tolist()==vu and
             d["train_y"].tolist()==ty and d["val_y"].tolist()==vy,"Cross-model UID mismatch")
      for u,y in zip(tu+vu,ty+vy):
       check(uid_labels.setdefault(u,int(y))==int(y),"Cross-seed label mismatch")
       check(allowed.setdefault(u,subject)==subject,"UID subject mismatch")
      folds[subject,seed]=dict(tu=tu,vu=vu,ty=ty,vy=vy,models=models,
                              train_uid_sha256=ref["train_uid_sha256"])
    # Only inspect the UID suffix before parsing a row. Labels are read only on whitelist matches.
    mapping={}
    with (SRC/"trials.csv").open(newline="") as f:
     header=next(csv.reader([f.readline()]))
     check(header[-1]=="trial_uid","UID must be final CSV column for whitelist scan")
     for row_index,line in enumerate(f):
      uid=line.rstrip("\r\n").rsplit(",",1)[-1].strip('"')
      if uid not in allowed: continue
      row=dict(zip(header,next(csv.reader([line]))))
      check(row["trial_uid"]==uid and row["session"]=="0train" and int(row["subject"])==allowed[uid]
            and int(row["label_id"])==uid_labels[uid] and int(row["native_fs_hz"])==250,
            "Source row identity mismatch")
      check(uid not in mapping,"Duplicate source UID")
      mapping[uid]=dict(array_row=row_index,source_row=int(row["source_row"]),run=row["run"],
                        event_ordinal=int(row["event_ordinal"]),raw_file=row["raw_file"],
                        raw_file_sha256=row["raw_file_sha256"])
    check(set(mapping)==set(allowed),"Missing whitelisted source UID")
    physical_ids={}
    for uid,m in mapping.items():
     key=(m["raw_file_sha256"],m["source_row"])
     check(physical_ids.setdefault(key,uid)==uid,"Physical source row maps to multiple UIDs")
    xmap=np.load(SRC/"X.npy",mmap_mode="r",allow_pickle=False)
    check(xmap.ndim==3 and xmap.shape[1:]==(22,1001) and xmap.dtype==np.float64,"Source array shape")
    physical={};features={};wave={};occurrences=0;repeat_checks=0
    for (subject,seed),fold in sorted(folds.items()):
     for uid in fold["tu"]+fold["vu"]:
      raw=np.array(xmap[mapping[uid]["array_row"],:,:1001],copy=True)
      check(np.isfinite(raw).all(),"Nonfinite source waveform")
      h=array_sha(raw);occurrences+=1
      if uid in wave:
       check(wave[uid]==h,"Waveform changed across seeds");repeat_checks+=1
      else:
       wave[uid]=h
       vals,vec=compute_physical(raw[:,:1000],channels)
       physical[uid]=vals;features[uid]=vec
    pairs=[];references=[];val_uids=set()
    for (subject,seed),fold in sorted(folds.items()):
     tu,vu,ty,vy=(fold[k] for k in ("tu","vu","ty","vy"))
     val_uids.update(vu)
     a=np.stack([features[u] for u in tu]);mu=a.mean(axis=0);sd=np.maximum(a.std(axis=0),1e-8)
     a=(a-mu)/sd
     cent=np.stack([a[np.asarray(ty)==c].mean(axis=0) for c in (0,1)])
     check(all(np.sum(np.asarray(ty)==c)>0 for c in (0,1)),"Missing training class")
     fitsha=array_sha(np.concatenate((mu,sd,cent.reshape(-1))))
     for i,(uid,y) in enumerate(zip(vu,vy)):
      v=(features[uid]-mu)/sd;dist=((cent-v)**2).mean(axis=1)
      margin=float(dist[1-y]-dist[y]);sign=1 if y==0 else -1
      references.append(dict(subject=subject,seed=seed,uid=uid,true_label=y,
         reference_distance_0=float(dist[0]),reference_distance_1=float(dist[1]),
         reference_score_1_minus_0=float(dist[0]-dist[1]),reference_margin=margin,
         reference_correct=int(np.argmin(dist)==y),mu_ipsi_minus_contra=sign*physical[uid]["mu_c3_minus_c4"],
         beta_ipsi_minus_contra=sign*physical[uid]["beta_c3_minus_c4"],
         reference_dimension=44,reference_fit_sha256=fitsha,train_uid_sha256=fold["train_uid_sha256"]))
      for teacher in TEACHERS:
       tl=fold["models"][teacher]["val_main_logits"][i];tp=int(np.argmax(tl))
       for student in STUDENTS:
        sl=fold["models"][student]["val_fused_logits"][i];sp=int(np.argmax(sl))
        tc,sc=int(tp==y),int(sp==y)
        group={(1,0):"teacher_only",(0,1):"student_only",(1,1):"both_correct",(0,0):"both_wrong"}[tc,sc]
        pairs.append(dict(subject=subject,seed=seed,teacher=teacher,student=student,uid=uid,true_label=y,
            teacher_pred=tp,student_pred=sp,teacher_correct=tc,student_correct=sc,group=group,
            t_logit_0=float(tl[0]),t_logit_1=float(tl[1]),s_logit_0=float(sl[0]),s_logit_1=float(sl[1])))
    counts=Counter(r["group"] for r in pairs)
    check(len(pairs)==3402 and len(references)==378 and
          [counts[k] for k in ("teacher_only","student_only","both_correct","both_wrong")]==[706,499,1835,362],
          "Unexpected four-cell counts "+str(counts))
    trials=[dict(uid=u,subject=allowed[u],**mapping[u],waveform_sha256=wave[u],**physical[u])
            for u in sorted(val_uids)]
    by_uid=defaultdict(list)
    for r in pairs: by_uid[r["uid"]].append(r)
    uid_rows=[];seed_rows=[]
    for uid,rows in sorted(by_uid.items()):
     c=Counter(r["group"] for r in rows)
     per={z:Counter(r["group"] for r in rows if r["seed"]==z) for z in SEEDS}
     ts=[z for z in SEEDS if per[z]["teacher_only"]];ss=[z for z in SEEDS if per[z]["student_only"]]
     both=bool(ts and ss);within=any(per[z]["teacher_only"] and per[z]["student_only"] for z in SEEDS)
     cross=any(t!=s for t in ts for s in ss)
     category="both_directions" if both else "teacher_only" if ts else "student_only" if ss else "no_disagreement"
     uid_rows.append(dict(uid=uid,subject=allowed[uid],true_label=uid_labels[uid],n_pairs=len(rows),
       n_seeds=len(set(r["seed"] for r in rows)),**{k:c[k] for k in ("teacher_only","student_only","both_correct","both_wrong")},
       direction_category=category,within_seed_reversal=int(within),cross_seed_reversal=int(cross),
       teacher_only_seeds="|".join(map(str,ts)),student_only_seeds="|".join(map(str,ss))))
     for z in SEEDS:
      if not sum(per[z].values()): continue
      seed_rows.append(dict(uid=uid,subject=allowed[uid],seed=z,true_label=uid_labels[uid],
        **{k:per[z][k] for k in ("teacher_only","student_only","both_correct","both_wrong")}))
    summary={}
    for label in (0,1):
     rr=[r for r in uid_rows if r["true_label"]==label]
     cc=Counter(r["direction_category"] for r in rr)
     summary[str(label)]=dict(n=len(rr),categories=dict(cc),category_fraction={k:v/len(rr) for k,v in cc.items()},
       within_seed_reversal=sum(r["within_seed_reversal"] for r in rr),
       cross_seed_reversal=sum(r["cross_seed_reversal"] for r in rr))
    manifest=dict(name=NAME,scope="calibration_inner_only",source_manifest_sha256=srcsha,
      source_declared_x_sha256=source["files"]["X.npy"]["sha256"],source_unit="microvolt",
      source_shape=list(xmap.shape),sampling_hz=250,event_interval_s=[2,6],crop="first 1000 of 1001 samples",
      channels=channels,export_filter_hz=[0.1,75],class_map={"0":"left_hand","1":"right_hand"},
      previous_manifest_sha256=sha_file(PREV/"manifest.json"),previous_audit_sha256=sha_file(REPORTS_ROOT/PREV.name/"audit.json"),
      feature_definitions=dict(power="Welch Hann 250 samples, 125 overlap for 4s, 0 overlap for 1s; constant detrend, density; sum PSD bins at 1 Hz",
        bands="mu [8,13), beta [13,30); natural log of integrated power, µV²",
        windows="four contiguous 250-sample windows; SD ddof=0; sign consistency vs mean of four C3-C4 differences",
        sensorimotor=["C3","C4","Cz","C1","C2","C5","C6","FC3","FC4","CP3","CP4"],
        posterior=["P1","Pz","P2","POz"],other="all channels outside sensorimotor",
        entropy="mean PSD across channels over 1..75 Hz, normalized Shannon entropy / log(number bins)",
        extreme="fraction of all samples >6 times global unscaled MAD from global median",
        covariance="channel demeaned covariance eigenvalue maximum fraction and exp(entropy of normalized eigenvalues)",
        reference="44 band-major channel log powers, standardize by 29 train mean and population SD (floor 1e-8); class centroids; mean squared distance; score1minus0=d0-d1; true margin=d_wrong-d_true",
        directed="ipsilateral minus contralateral C3/C4 log power uses true label, for post-hoc only",
        wave_hash="SHA256 of dtype, shape and contiguous original 22x1001 float64 values"),
      source_access="Only whitelisted calibration UIDs parsed and mmap-indexed; no full X hash read",
      pair_definition="teacher native argmax versus student I fused argmax; each subject/seed/uid/teacher/student",
      reversal="within_seed: both independent directions among nine pairs in same seed; cross_seed: directions occur in distinct seeds; flags may overlap")
    audit=dict(status="PASS",no_outer_test=True,pair_rows=len(pairs),pair_counts=dict(counts),
      fold_reference_rows=len(references),unique_validation_uids=len(trials),unique_calibration_uids=len(mapping),
      waveform_occurrences=occurrences,waveform_repeat_hash_checks=repeat_checks,
      unique_waveform_hashes=len(set(wave.values())),unique_physical_source_keys=len(physical_ids),
      uid_categories_by_hand=summary,all_uid_categories=dict(Counter(r["direction_category"] for r in uid_rows)),
      within_seed_reversal_uids=sum(r["within_seed_reversal"] for r in uid_rows),
      cross_seed_reversal_uids=sum(r["cross_seed_reversal"] for r in uid_rows))
    for name,rows in (("pairs.csv",pairs),("trials.csv",trials),("fold_reference.csv",references),
                      ("uid_counts.csv",uid_rows),("uid_seed_counts.csv",seed_rows)):
     write_csv(ROOT/name,rows)
    write_json(ROOT/"manifest.json",manifest);write_json(ROOT/"audit.json",audit)
    audit["file_sha256"]={p.name:sha_file(p) for p in ROOT.iterdir() if p.suffix in (".csv",".json") and p.name!="audit.json"}
    write_json(ROOT/"audit.json",audit)
    for name in ("pairs.csv","trials.csv","fold_reference.csv","uid_counts.csv","uid_seed_counts.csv","manifest.json","audit.json"):
     shutil.copyfile(ROOT/name,OUT/name)
    print("COMPLETE",json.dumps({k:v for k,v in audit.items() if k!="file_sha256"},ensure_ascii=False),flush=True)
if __name__=="__main__": main()
