"""Paired calibration-only A/B/C/D structure analysis."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"): os.environ[k]="1"
import csv,json
from pathlib import Path
import numpy as np
from experiments.bidir import mi_structure_probes_20261216 as m
from experiments.bidir import mi_structure_posthoc_20261216 as post
from experiments.bidir import summarize_mi_structure_probes_20261216 as summ
from experiments.bidir.run_mi_pretrained_structure_20261216 import ROOT,inputs
OUT=Path("results/mi_pretrained_structure_20261216")
def save(name,rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    OUT.mkdir(exist_ok=True,parents=True)
    read=[];cls=[];direct=[]
    oldpath=Path("results/mi_structure_probes_20261216")
    with (oldpath/"pair_classification_folds.csv").open() as f:
        oldpairs={(int(r["subject"]),int(r["seed"]),r["teacher"],r["student"]):r for r in csv.DictReader(f)}
    with (oldpath/"readout_folds.csv").open() as f:
        oldreads={(int(r["subject"]),int(r["seed"]),r["model"],r["target"]):r for r in csv.DictReader(f)}
    pilot=os.environ.get("MI_STRUCTURE_PILOT")=="1"
    for sub in ([1] if pilot else range(1,10)):
      for seed in ((666,) if pilot else (666,667,668)):
        inp=inputs(sub,seed);sp=inp["split"];y=sp["y_cal"];v=sp["y_test"];labels=2*y-1
        ts={k:np.stack([m.measure(r[[7,9,11],:1000])[k] for r in sp["x_cal_raw"]]) for k in ("P","R","J")}
        vs={k:np.stack([m.measure(r[[7,9,11],:1000])[k] for r in sp["x_test_raw"]]) for k in ("P","R","J")}
        targets={}
        for k in ts:
            mu=ts[k].mean(0);sd=ts[k].std(0);assert np.all(sd>1e-12)
            targets[k]=((ts[k]-mu)/sd,(vs[k]-mu)/sd)
        students={}
        for st in m.STUDENTS:
            with np.load(m.FEATURES/f"s{sub}_seed{seed}"/(st+".npz"),allow_pickle=False) as z:
                students[st]=(z["train_features"].astype(float),z["val_features"].astype(float))
                assert np.array_equal(z["train_uids"].astype(str),inp["train_uids"])
        perm=list(m.permutations(y,sub,seed))
        ps=[]
        for rep in range(50):
            pv=post.derange(y,sub,seed,rep,-1)
            pl=[]
            for i in range(len(y)):
                ix=np.delete(np.arange(len(y)),i);pl.append((ix,post.derange(y[ix],sub,seed,rep,i)))
            ps.append((pv,pl))
        for model in m.TEACHERS:
            path=ROOT/f"s{sub}_seed{seed}"/model
            rec=json.loads(path.with_suffix(".json").read_text())
            for k,d in rec["direct_head"].items():direct.append(dict(subject=sub,seed=seed,model=model,target=k,**d))
            with np.load(path.with_suffix(".npz"),allow_pickle=False) as z:
                blocks={c:(z[c+"_train"].astype(float),z[c+"_val"].astype(float)) for c in ("A","B","D")}
                np.testing.assert_array_equal(z["train_uids"].astype(str),inp["train_uids"])
                np.testing.assert_array_equal(z["val_uids"].astype(str),inp["val_uids"])
            with np.load(m.FEATURES/f"s{sub}_seed{seed}"/(model+".npz"),allow_pickle=False) as z:
                blocks["C"]=(z["train_features"].astype(float),z["val_features"].astype(float))
            for cond,(x,z) in blocks.items():
                kx,kv=m.kernel(x,z)
                weights=kv@np.linalg.solve(kx+np.eye(len(y)),np.eye(len(y)))
                for target,(a,b) in targets.items():
                    pred=m.predict(x,z,a);sc=m.scores(v,b,pred)
                    if cond=="C":
                        oldrow=oldreads[(sub,seed,model,target)]
                        for metric in ("R2","Q","pearson"):
                            assert abs(sc[metric]-float(oldrow[metric]))<1e-9,(model,target,metric)
                    qs=[]
                    for p in perm:
                        ap=a[p];qp=weights@(ap-ap.mean(0))+ap.mean(0);qs.append(m.pairq(v,b,qp))
                    read.append(dict(subject=sub,seed=seed,model=model,condition=cond,target=target,dim=x.shape[1],**sc,shuffle_Q=float(np.mean(qs)),Q_minus_shuffle=sc["Q"]-float(np.mean(qs))))
                j=targets["J"][0]
                wl=[post.weights(np.delete(x,i,axis=0),x[i:i+1])[0] for i in range(len(y))]
                wv=post.weights(x,z)
                jt=(np.stack([wl[i]@np.delete(j,i,axis=0) for i in range(len(y))]),wv@j)
                ct=(np.array([wl[i]@np.delete(labels,i) for i in range(len(y))])[:,None],(wv@labels)[:,None])
                shuffled=[]
                for pv,pl in ps:
                    shuffled.append((np.stack([wl[i]@j[ix[p]] for i,(ix,p) in enumerate(pl)]),wv@j[pv]))
                teacher_ba=m.classify([(x,z)],labels,v)
                for st,h in students.items():
                    base=m.classify([h],labels,v);true=m.classify([h,jt],labels,v)
                    cba=m.classify([h,ct],labels,v)
                    sh=float(np.mean([m.classify([h,a],labels,v) for a in shuffled]))
                    real=m.classify([h,targets["J"]],labels,v)
                    if cond=="C":
                        oldrow=oldpairs[(sub,seed,model,st)]
                        assert abs(true-float(oldrow["H_predJT"]))<1e-8
                        assert abs(base-float(oldrow["H"]))<1e-8
                    cls.append(dict(subject=sub,seed=seed,model=model,condition=cond,student=st,teacher_BA=teacher_ba,H=base,H_J=real,H_predJ=true,H_shuffleJ=sh,H_class=cba,increment=true-base,true_minus_shuffle=true-sh,shuffle_increment=sh-base,class_increment=cba-base,real_increment=real-base))
        print("ANALYZED",sub,seed,flush=True)
    if pilot:
        assert len(read)==36 and len(cls)==36 and len(direct)==9
        print("PILOT_ANALYSIS_PASS",flush=True);return
    save("readout_folds.csv",read);save("classification_folds.csv",cls);save("direct_head_folds.csv",direct)
    summaries=[];diffs=[];subjects=[]
    for table,rows,groups,metrics in (
        ("readout",read,("model","condition","target"),("R2","Q","pearson","mse","shuffle_Q","Q_minus_shuffle")),
        ("classification",cls,("model","condition","student"),("teacher_BA","H","H_J","H_predJ","H_shuffleJ","H_class","increment","true_minus_shuffle","shuffle_increment","class_increment","real_increment")),
        ("direct",direct,("model","target"),("R2","Q","pearson","mse"))):
        keys=sorted(set(tuple(r[k] for k in groups) for r in rows))
        for key in keys:
            rr=[r for r in rows if tuple(r[k] for k in groups)==key]
            desc=dict(zip(groups,key))
            for metric in metrics:
                vals=summ.bysub(rr,metric)
                summaries.append(dict(table=table,group=json.dumps(desc),metric=metric,**summ.stat(vals)))
                for sub,val in enumerate(vals,1):subjects.append(dict(table=table,group=json.dumps(desc),metric=metric,subject=sub,value=val))
    for model in m.TEACHERS:
      for left,right in (("D","A"),("B","A"),("C","B")):
        for target in ("P","R","J"):
          for metric in ("R2","Q","pearson","Q_minus_shuffle"):
            def val(c):return np.array(summ.bysub([r for r in read if r["model"]==model and r["condition"]==c and r["target"]==target],metric))
            diffs.append(dict(model=model,contrast=left+"-"+right,target=target,metric=metric,**summ.stat(val(left)-val(right))))
        def cv(c):return np.array(summ.bysub([r for r in cls if r["model"]==model and r["condition"]==c and r["student"]=="ifnet"],"teacher_BA"))
        diffs.append(dict(model=model,contrast=left+"-"+right,target="class",metric="teacher_BA",**summ.stat(cv(left)-cv(right))))
    for model in m.TEACHERS:
      for left,right in (("D","A"),("B","A"),("C","B")):
        for st in m.STUDENTS:
          for metric in ("teacher_BA","H_predJ","increment","true_minus_shuffle","class_increment"):
            def cv2(c):return np.array(summ.bysub([r for r in cls if r["model"]==model and r["condition"]==c and r["student"]==st],metric))
            diffs.append(dict(model=model,contrast=left+"-"+right,target=st,metric=metric,**summ.stat(cv2(left)-cv2(right))))
    save("summary.csv",summaries);save("subjects.csv",subjects);save("paired_contrasts.csv",diffs)
    print("ANALYSIS_COMPLETE",flush=True)
if __name__=="__main__":main()

