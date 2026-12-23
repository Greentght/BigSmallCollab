"""Matched frozen-teacher/student J probe generalization, calibration only."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[k]="1"
import csv,json
from pathlib import Path
import numpy as np
from scipy.stats import t
from experiments.bidir import mi_structure_probes_20261216 as p
ROOT=p.BASE/"mi_frozen_pair_generalization_20261217"
OUT=Path("results/mi_frozen_pair_generalization_20261217")
OLD=p.BASE/"mi_pretrained_structure_20261216"
TEACHERS=p.TEACHERS+("labram","universal_brain")
SEEDS=(666,667,668)
def write(name,rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def stats(vals):
    a=np.asarray(vals,dtype=float); n=len(a); assert n==9
    mu=float(a.mean()); half=float(t.ppf(.975,n-1)*a.std(ddof=1)/np.sqrt(n))
    loo=(a.sum()-a)/(n-1)
    return dict(mean=mu,lo=mu-half,hi=mu+half,positive=int((a>1e-9).sum()),flat=int((abs(a)<=1e-9).sum()),negative=int((a< -1e-9).sum()),loo_min=float(loo.min()),loo_max=float(loo.max()))
def aggregate(rows,keys):
    groups={}
    for r in rows:groups.setdefault(tuple(r[k] for k in keys),[]).append(r)
    return groups
METRICS=("H","teacher_BA","H_predJ","minus_H","minus_teacher")
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (Path("results/mi_pretrained_structure_20261216")/"classification_folds.csv").open() as f:
        old={(int(r["subject"]),int(r["seed"]),r["model"],r["student"]):r for r in csv.DictReader(f) if r["condition"]=="A"}
    assert len(old)==243
    audits={m:json.loads((ROOT/m/"state_audit.json").read_text()) for m in TEACHERS[3:]}
    assert all(a["unchanged"] and a["before"]==a["after"] and not a["source"]["missing"] for a in audits.values())
    assert p.sha(p.WHITE)=="ec5c5135b93b40fe9cac427a20b498be1d890767300e0de018b6872f65d4e4b7"
    with p.WHITE.open() as f: white={r["uid"]:r for r in csv.DictReader(f)}
    mmap=np.load(p.SOURCE,mmap_mode="r",allow_pickle=False); physical={}
    def get(uid):
        if uid not in physical:
            w=white[uid]; raw=np.array(mmap[int(w["array_row"]),:,:1001],copy=True)
            assert p.arrsha(raw)==w["waveform_sha256"]
            physical[uid]=p.measure(raw[[7,9,11],:1000])["J"]
        return physical[uid]
    rows=[]; checks=0; source_rows=[]
    for sub in range(1,10):
      for seed in SEEDS:
        students={}
        for s in p.STUDENTS:
            path=p.FEATURES/f"s{sub}_seed{seed}"/f"{s}.npz"
            with np.load(path,allow_pickle=False) as z:
                students[s]={k:z[k].copy() for k in ("train_features","val_features","train_y","val_y","train_uids","val_uids")}
        ref=students[p.STUDENTS[0]]
        for s in p.STUDENTS:
            for k in ("train_y","val_y","train_uids","val_uids"):np.testing.assert_array_equal(students[s][k],ref[k])
        y=ref["train_y"].astype(int).reshape(-1);v=ref["val_y"].astype(int).reshape(-1);labels=2*y-1
        tu=ref["train_uids"].astype(str);vu=ref["val_uids"].astype(str)
        assert len(y)==29 and len(v)==14 and not set(tu)&set(vu) and set(y)==set(v)=={0,1}
        jt=np.stack([get(u) for u in tu]);jv=np.stack([get(u) for u in vu]);mu=jt.mean(0);sd=jt.std(0);active=sd>1e-12
        jt=(jt[:,active]-mu[active])/sd[active]
        assert np.isfinite(jt).all()
        student_blocks={s:(students[s]["train_features"].astype(float),students[s]["val_features"].astype(float)) for s in p.STUDENTS}
        base={s:p.classify([student_blocks[s]],labels,v) for s in p.STUDENTS}
        for m in TEACHERS:
            if m in p.TEACHERS:
                path=OLD/f"s{sub}_seed{seed}"/f"{m}.npz"
                with np.load(path,allow_pickle=False) as z:
                    d={k:z[k].copy() for k in ("train_y","val_y","train_uids","val_uids")}
                    x=z["A_train"].astype(float);zv=z["A_val"].astype(float)
            else:
                path=ROOT/m/f"s{sub}_seed{seed}.npz";meta=json.loads(path.with_suffix(".json").read_text())
                assert meta["feature_sha256"]==p.sha(path) and meta["frozen"] and meta["eval"] and meta["no_grad"]
                with np.load(path,allow_pickle=False) as z:
                    d={k:z[k].copy() for k in ("train_y","val_y","train_uids","val_uids")}
                    x=z["train_features"].astype(float);zv=z["val_features"].astype(float)
            for k in d:np.testing.assert_array_equal(d[k],ref[k])
            assert np.isfinite(x).all() and np.isfinite(zv).all()
            teacher=p.classify([(x,zv)],labels,v)
            pred=(p.loo(x,jt),p.predict(x,zv,jt))
            source_rows.append(dict(subject=sub,seed=seed,model=m,dimension=x.shape[1],path=str(path),sha256=p.sha(path)))
            for s in p.STUDENTS:
                h=base[s]; joint=p.classify([student_blocks[s],pred],labels,v)
                if m in p.TEACHERS:
                    prior=old[(sub,seed,m,s)]
                    for name,val in (("H",h),("teacher_BA",teacher),("H_predJ",joint)):
                        assert abs(float(prior[name])-val)<1e-8,(sub,seed,m,s,name,prior[name],val)
                    checks+=1
                rows.append(dict(subject=sub,seed=seed,teacher=m,student=s,H=h,teacher_BA=teacher,H_predJ=joint,minus_H=joint-h,minus_teacher=joint-teacher))
        print("ANALYZED",sub,seed,flush=True)
    assert len(rows)==405 and checks==243 and len(source_rows)==135
    write("classification_folds.csv",rows)
    write("feature_sources.csv",source_rows)
    subject=[]
    for (m,s,sub),rr in aggregate(rows,("teacher","student","subject")).items():
        assert len(rr)==3
        subject.append(dict(teacher=m,student=s,subject=sub,**{k:float(np.mean([r[k] for r in rr])) for k in METRICS}))
    write("subject_values.csv",subject)
    pairs=[]
    for (m,s),rr in aggregate(subject,("teacher","student")).items():
        assert len(rr)==9
        out=dict(teacher=m,student=s)
        for k in METRICS:
            st=stats([r[k] for r in rr])
            if k.startswith("minus_"):
                out.update({k+"_"+a:b for a,b in st.items()})
            else:out[k]=st["mean"]
        pairs.append(out)
    write("pair_summary.csv",pairs)
    seedrows=[]
    for (m,s,seed),rr in aggregate(rows,("teacher","student","seed")).items():
        assert len(rr)==9
        out=dict(teacher=m,student=s,seed=seed)
        for k in METRICS:
            st=stats([r[k] for r in rr])
            if k.startswith("minus_"):out.update({k+"_"+a:b for a,b in st.items()})
            else:out[k]=st["mean"]
        seedrows.append(out)
    write("seed_summary.csv",seedrows)
    ts=[]
    for m in TEACHERS:
        mr=[r for r in subject if r["teacher"]==m]; by=aggregate(mr,("subject",))
        vals=[{k:float(np.mean([r[k] for r in rr])) for k in METRICS} for rr in by.values()]
        assert len(vals)==9
        out=dict(teacher=m)
        for k in METRICS:
            st=stats([r[k] for r in vals])
            if k.startswith("minus_"):out.update({k+"_"+a:b for a,b in st.items()})
            else:out[k]=st["mean"]
        ts.append(out)
    write("teacher_summary.csv",ts)
    audit=dict(scope="BNCI2014001 calibration 29/14 only; 9 subjects x 3 seeds",pairs=15,fold_pairs=len(rows),old_fold_pairs_reproduced=checks,whitelist_sha256=p.sha(p.WHITE),new_teacher_state_audits=audits,protocol="J standardized per dimension on 29 training rows; ridge lambda=1, centered RMS-normalized kernels; train predictions leave-one-out, validation predictions trained on 29; equal student/predicted J kernels; intercept and zero threshold; paired t intervals on 9 subject means, seed averaged within subject; teacher summary also averages students within subject",source="Existing A frozen teacher caches and original student features; no new baselines or external test")
    (OUT/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    lines=["# Frozen teacher pair generalization","","BNCI2014001 calibration only, 9 subjects × 3 seeds, 29 training and 14 validation trials. BA in percent; differences in percentage points. Each pair averages seeds within subject, then subjects equally. Intervals are descriptive paired t intervals across nine subjects. Direction counts are positive / flat / negative.","","| Teacher | Student | Student BA | Teacher BA | Joint BA | Joint − student [95% CI] | + / 0 / − | Joint − teacher [95% CI] | + / 0 / − |","|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in pairs:
        def ci(k):return f'{r[k+"_mean"]:+.2f} [{r[k+"_lo"]:+.2f}, {r[k+"_hi"]:+.2f}]'
        def dr(k):return "/".join(str(r[k+"_"+a]) for a in ("positive","flat","negative"))
        lines.append(f'| {r["teacher"]} | {r["student"]} | {r["H"]:.2f} | {r["teacher_BA"]:.2f} | {r["H_predJ"]:.2f} | {ci("minus_H")} | {dr("minus_H")} | {ci("minus_teacher")} | {dr("minus_teacher")} |')
    lines+=["","## Teacher averages","","Equal weight to three students and three seeds within each subject.","","| Teacher | Student BA | Teacher BA | Joint BA | Joint − student [95% CI] | Joint − teacher [95% CI] |","|---|---:|---:|---:|---:|---:|"]
    for r in ts:
        lines.append(f'| {r["teacher"]} | {r["H"]:.2f} | {r["teacher_BA"]:.2f} | {r["H_predJ"]:.2f} | {r["minus_H_mean"]:+.2f} [{r["minus_H_lo"]:+.2f}, {r["minus_H_hi"]:+.2f}] | {r["minus_teacher_mean"]:+.2f} [{r["minus_teacher_lo"]:+.2f}, {r["minus_teacher_hi"]:+.2f}] |')
    lines+=["","## Method and checks","","Frozen pretrained encoders supply features for a linear J readout. Train-row predictions use leave-one-out fitting and validation predictions use all 29 training rows. J has 12 physical coordinates, standardized with training-only means and standard deviations. Equal-weight student and predicted-J kernels use training centering, RMS normalization and ridge lambda 1. Classification uses centered labels and an intercept. No outer test, new baseline or network training is used.","","LaBraM uses flattened final tokens including CLS with pretrained normalization. Its native q/v biases are deterministic zeros at initialization; the pretrained norm supplies the final norm. Universal Brain uses the mean of encoder tokens, excluding the randomly initialized task pool and head. Its scaler is fitted on the 29 training trials. Both encoders were in eval mode with gradients disabled and their full state hashes remained unchanged. See audit.json for checkpoint hashes and verified tensor counts.","","All 243 original A fold-pair results reproduce to 1e-8. New feature file hashes, all labels and trial UIDs, and source waveform hashes were checked. See pair_summary.csv for leave-one-subject-out mean ranges, seed_summary.csv for seed-specific contrasts and subject_values.csv for individual differences. These internal descriptive comparisons do not establish transfer or external generalization."]
    (OUT/"report.md").write_text("\n".join(lines)+"\n")
    print("COMPLETE",len(rows),checks,flush=True)
if __name__=="__main__":main()

