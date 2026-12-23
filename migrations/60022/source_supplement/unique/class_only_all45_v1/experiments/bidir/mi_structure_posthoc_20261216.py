"""Post-hoc within-class target derangement diagnostic; no network training."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
import csv
from pathlib import Path
import numpy as np
from experiments.bidir import mi_structure_probes_20261216 as m
OUT=m.OUT
def weights(x,v):
    k,kv=m.kernel(x,v)
    w=kv@np.linalg.solve(k+np.eye(len(k)),np.eye(len(k)))
    return w+(1-w.sum(axis=1,keepdims=True))/len(k)
def derange(y,sub,seed,rep,omit):
    rng=np.random.default_rng(np.random.SeedSequence([20261216,sub,seed,rep,omit+1]))
    p=np.arange(len(y))
    for c in (0,1):
        ix=np.flatnonzero(y==c); assert len(ix)>1
        q=rng.permutation(ix)
        while np.any(q==ix): q=rng.permutation(ix)
        p[ix]=q
    return p
def main():
    with m.WHITE.open() as f: white={r["uid"]:r for r in csv.DictReader(f)}
    xmap=np.load(m.SOURCE,mmap_mode="r",allow_pickle=False); cache={}
    def get(u):
        if u not in cache:
            r=white[u];raw=np.array(xmap[int(r["array_row"]),:,:1001],copy=True)
            assert m.arrsha(raw)==r["waveform_sha256"]
            cache[u]=m.measure(raw[[7,9,11],:1000])["J"]
        return cache[u]
    rows=[]; perms=[]
    for sub in range(1,10):
      for seed in (666,667,668):
        folds={}
        for model in m.MODELS:
            with np.load(m.FEATURES/f"s{sub}_seed{seed}"/f"{model}.npz",allow_pickle=False) as z:
                folds[model]={k:z[k] for k in ("train_features","val_features","train_y","val_y","train_uids","val_uids")}
        ref=folds[m.TEACHERS[0]]
        for d in folds.values():
            for k in ("train_y","val_y","train_uids","val_uids"): np.testing.assert_array_equal(d[k],ref[k])
        y=ref["train_y"].astype(int).reshape(-1); v=ref["val_y"].astype(int).reshape(-1); labels=2*y-1
        j=np.stack([get(u) for u in ref["train_uids"].astype(str)])
        j=(j-j.mean(axis=0))/j.std(axis=0)
        permsets=[]
        for rep in range(50):
            pv=derange(y,sub,seed,rep,-1)
            pl=[]
            for omit in range(len(y)):
                ids=np.delete(np.arange(len(y)),omit)
                p=derange(y[ids],sub,seed,rep,omit)
                pl.append(p)
                perms.append(dict(subject=sub,seed=seed,repeat=rep,omitted_row=omit,donor_rows=" ".join(map(str,ids[p]))))
            perms.append(dict(subject=sub,seed=seed,repeat=rep,omitted_row=-1,donor_rows=" ".join(map(str,pv))))
            permsets.append((pv,pl))
        for teacher in m.TEACHERS:
            x=folds[teacher]["train_features"].astype(float); z=folds[teacher]["val_features"].astype(float)
            wv=weights(x,z)
            wl=[weights(np.delete(x,i,axis=0),x[i:i+1])[0] for i in range(len(y))]
            jt=(np.stack([wl[i]@np.delete(j,i,axis=0) for i in range(len(y))]),wv@j)
            ct=(np.array([wl[i]@np.delete(labels,i) for i in range(len(y))])[:,None],(wv@labels)[:,None])
            shuffled=[]
            for pv,pl in permsets:
                a=np.stack([wl[i]@np.delete(j,i,axis=0)[pl[i]] for i in range(len(y))])
                b=wv@j[pv]
                shuffled.append((a,b))
            for student in m.STUDENTS:
                h=(folds[student]["train_features"].astype(float),folds[student]["val_features"].astype(float))
                base=m.classify([h],labels,v); true=m.classify([h,jt],labels,v); cls=m.classify([h,ct],labels,v)
                sh=[m.classify([h,zp],labels,v) for zp in shuffled]
                rows.append(dict(subject=sub,seed=seed,teacher=teacher,student=student,H=base,true_J=true,shuffle_J=float(np.mean(sh)),teacher_class_score=cls,true_minus_shuffle=true-float(np.mean(sh)),true_minus_H=true-base,shuffle_minus_H=float(np.mean(sh))-base,class_minus_H=cls-base))
        print("done",sub,seed,flush=True)
    dest=m.BASE/"mi_structure_probes_20261216"/"posthoc_permutations.csv"
    with dest.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(perms[0]));w.writeheader();w.writerows(perms)
    def save(path,rs):
        with (OUT/path).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
    save("posthoc_folds.csv",rows)
    from experiments.bidir.summarize_mi_structure_probes_20261216 import stat,bysub
    summary=[];subjects=[]
    for t in m.TEACHERS:
      for s in m.STUDENTS:
        rr=[r for r in rows if r["teacher"]==t and r["student"]==s]
        for metric in ("H","true_J","shuffle_J","teacher_class_score","true_minus_shuffle","true_minus_H","shuffle_minus_H","class_minus_H"):
            a=bysub(rr,metric)
            summary.append(dict(teacher=t,student=s,metric=metric,**stat(a)))
            for i,val in enumerate(a,1): subjects.append(dict(teacher=t,student=s,subject=i,metric=metric,value=val))
    save("posthoc_summary.csv",summary);save("posthoc_subjects.csv",subjects)
    print("POSTHOC_COMPLETE",flush=True)
if __name__=="__main__": main()

