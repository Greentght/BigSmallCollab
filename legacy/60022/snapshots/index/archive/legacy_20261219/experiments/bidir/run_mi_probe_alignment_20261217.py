"""Frozen student linear J probe alignment, calibration-only."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[k]="1"
import argparse,csv,json,time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp,softmax
from scipy.stats import t
from experiments.bidir import mi_structure_probes_20261216 as p
ROOT=p.BASE/"mi_pretrained_structure_20261216"
OUT=Path("results/mi_probe_alignment_20261217")
GROUPS=("R","R_CE","T","T_CE","M","M_CE")
SEEDS=(666,667,668)
def basis(x,v):
    x,v=p.norm(x,v);k=x@x.T;kv=v@x.T
    e,u=np.linalg.eigh(k); keep=e>max(float(e.max())*1e-11,1e-13)
    e=e[keep];u=u[:,keep]
    z=u*np.sqrt(e);zv=(kv@u)/np.sqrt(e)
    np.testing.assert_allclose(z@z.T,k,atol=1e-9,rtol=1e-8)
    np.testing.assert_allclose(zv@z.T,kv,atol=1e-9,rtol=1e-8)
    return z,zv
def fit(z,zv,j,teacher,y,group):
    n,d=z.shape;q=j.shape[1];ce=group.endswith("_CE")
    target=j if group.startswith("R") else teacher if group.startswith("T") else (j+teacher)/2
    if not ce:
        b=target.mean(0);w=np.linalg.solve(z.T@z+np.eye(d),z.T@(target-b))
        out=zv@w+b
        grad=2*(z.T@(z@w+b-target)+w)/(n*q)
        assert np.max(abs(grad))<1e-9
        return out,dict(success=True,iterations=0,grad_inf=float(np.max(abs(grad))))
    rng=np.random.default_rng(20261217)
    init=np.concatenate([np.zeros(d*q+q),rng.normal(0,.01,(q,2)).ravel(),np.zeros(2)])
    def unpack(a):
        w=a[:d*q].reshape(d,q);b=a[d*q:d*q+q];v=a[d*q+q:-2].reshape(q,2);c=a[-2:]
        return w,b,v,c
    def fun(a):
        w,b,v,c=unpack(a);g=z@w+b;err=g-target;logits=g@v+c
        logp=logits-logsumexp(logits,axis=1,keepdims=True)
        loss=np.mean(err**2)+np.sum(w*w)/(n*q)+.1*(-logp[np.arange(n),y].mean()+np.sum(v*v)/(n*2))
        dl=softmax(logits,axis=1);dl[np.arange(n),y]-=1;dl*=.1/n
        dg=2*err/(n*q)+dl@v.T
        grad=np.concatenate([(z.T@dg+2*w/(n*q)).ravel(),dg.sum(0),(g.T@dl+.1*2*v/(n*2)).ravel(),dl.sum(0)])
        return float(loss),grad
    res=minimize(fun,init,jac=True,method="L-BFGS-B",options=dict(maxiter=300,ftol=1e-12,gtol=1e-7,maxls=40))
    w,b,_,_=unpack(res.x)
    assert np.isfinite(res.fun) and np.isfinite(res.x).all()
    return zv@w+b,dict(success=bool(res.success),iterations=int(res.nit),grad_inf=float(np.max(abs(res.jac))))
def load(sub,seed):
    with np.load(ROOT/f"s{sub}_seed{seed}"/"mirepnet.npz",allow_pickle=False) as z:
        teacher=z["A_train"].astype(float);tv=z["A_val"].astype(float)
        tu=z["train_uids"].astype(str);vu=z["val_uids"].astype(str)
        y=z["train_y"].astype(int).reshape(-1);v=z["val_y"].astype(int).reshape(-1)
    assert len(y)==29 and len(v)==14 and not set(tu)&set(vu)
    with p.WHITE.open() as f:white={r["uid"]:r for r in csv.DictReader(f)}
    mmap=np.load(p.SOURCE,mmap_mode="r",allow_pickle=False)
    def get(uid):
        r=white[uid];raw=np.array(mmap[int(r["array_row"]),:,:1001],copy=True)
        assert p.arrsha(raw)==r["waveform_sha256"]
        return p.measure(raw[[7,9,11],:1000])["J"]
    jt=np.stack([get(u) for u in tu]);jv=np.stack([get(u) for u in vu])
    mu=jt.mean(0);sd=jt.std(0);assert np.all(sd>1e-12)
    j=(jt-mu)/sd;val=(jv-mu)/sd
    tt=p.loo(teacher,j);tval=p.predict(teacher,tv,j)
    students={}
    for s in p.STUDENTS:
        with np.load(p.FEATURES/f"s{sub}_seed{seed}"/f"{s}.npz",allow_pickle=False) as z:
            for k,a in (("train_uids",tu),("val_uids",vu),("train_y",y),("val_y",v)):
                np.testing.assert_array_equal(z[k].reshape(-1),a)
            students[s]=(z["train_features"].astype(float),z["val_features"].astype(float))
    nested=[]
    for i in range(29):
        mask=np.arange(29)!=i;mu_i=jt[mask].mean(0);sd_i=jt[mask].std(0)
        ji=(jt[mask]-mu_i)/sd_i
        nested.append((mask,ji,p.loo(teacher[mask],ji),(mu_i-mu)/sd,(sd_i/sd)))
    return students,y,v,j,val,tt,tval,nested
def run(sub,seed):
    students,y,v,j,val,tt,tval,nested=load(sub,seed)
    labels=2*y-1;rows=[]
    for s,(x,xv) in students.items():
        z,zv=basis(x,xv)
        h=p.classify([(x,xv)],labels,v)
        ref=p.classify([(x,xv),(tt,tval)],labels,v)
        for group in GROUPS:
            gv,info=fit(z,zv,j,tt,y,group)
            gin,_=fit(z,z,j,tt,y,group)
            oof=[];oks=[];nit=[]
            for i,(mask,ji,ti,offset,scale) in enumerate(nested):
                zi,zvi=basis(x[mask],x[i:i+1])
                gi,di=fit(zi,zvi,ji,ti,y[mask],group)
                oof.append((gi[0]*scale+offset));oks.append(di["success"]);nit.append(di["iterations"])
            go=np.stack(oof)
            if group=="R":
                np.testing.assert_allclose(go,p.loo(x,j),atol=1e-8,rtol=1e-7)
                np.testing.assert_allclose(gv,p.predict(x,xv,j),atol=1e-8,rtol=1e-7)
            target_sse=np.sum((tval-tt.mean(0))**2)
            target_var=np.sum((tval-tval.mean(0))**2)
            cors=[np.corrcoef(a,b)[0,1] for a,b in zip(gv.T,tval.T) if a.std()>1e-12 and b.std()>1e-12]
            sc=p.scores(v,val,gv)
            tsc=p.scores(v,val,tval); alignment=p.scores(v,tval,gv)
            joint_oof=p.classify([(x,xv),(go,gv)],labels,v)
            joint_in=p.classify([(x,xv),(gin,gv)],labels,v)
            rows.append(dict(subject=sub,seed=seed,student=s,group=group,H=h,H_predJT=ref,
                probe_BA=p.classify([(go,gv)],labels,v),H_predJS=joint_oof,
                JS_JT=p.classify([(go,gv),(tt,tval)],labels,v),
                H_predJS_in_sample=joint_in,JS_JT_in_sample=p.classify([(gin,gv),(tt,tval)],labels,v),
                increment=joint_oof-h,minus_teacher_reference=joint_oof-ref,teacher_reference_increment=ref-h,
                teacher_true_Q=tsc["Q"],teacher_true_R2=tsc["R2"],teacher_true_pearson=tsc["pearson"],
                teacher_alignment_Q=alignment["Q"],teacher_alignment_MSE=float(np.mean((gv-tval)**2)),
                teacher_alignment_R2=1-float(np.sum((gv-tval)**2))/target_sse if target_sse>1e-12 else np.nan,
                teacher_variance_ratio=float(np.sum((gv-gv.mean(0))**2))/target_var if target_var>1e-12 else np.nan,
                teacher_pearson=float(np.mean(cors)) if cors else np.nan,teacher_undefined_r=12-len(cors),
                true_Q=sc["Q"],true_R2=sc["R2"],true_pearson=sc["pearson"],true_mse=sc["mse"],
                converged=info["success"],iterations=info["iterations"],grad_inf=info["grad_inf"],
                loo_nonconverged=int(29-sum(oks)),loo_max_iterations=max(nit)))
    return rows
def write(name,rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def stat(a):
    a=np.array(a,dtype=float);m=float(a.mean());h=float(t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a)))
    return dict(mean=m,lo=m-h,hi=m+h,pos=int((a>1e-9).sum()),flat=int((abs(a)<=1e-9).sum()),neg=int((a< -1e-9).sum()))
def main(pilot):
    assert p.sha(p.WHITE)=="ec5c5135b93b40fe9cac427a20b498be1d890767300e0de018b6872f65d4e4b7"
    if pilot:
        start=__import__("time").monotonic();r=run(1,666)
        print("PILOT",len(r),"seconds",__import__("time").monotonic()-start,"nonconverged",sum(not a["converged"] for a in r),sum(a["loo_nonconverged"] for a in r),flush=True)
        return
    OUT.mkdir(exist_ok=True,parents=True)
    with (Path("results/mi_pretrained_structure_20261216")/"classification_folds.csv").open() as f:
        old={(int(r["subject"]),int(r["seed"]),r["student"]):float(r["H_predJ"]) for r in csv.DictReader(f) if r["model"]=="mirepnet" and r["condition"]=="A"}
    rows=[]
    for sub in range(1,10):
      for seed in SEEDS:
        rr=run(sub,seed)
        for r in rr:assert abs(r["H_predJT"]-old[(sub,seed,r["student"])])<1e-8
        rows.extend(rr);print("DONE",sub,seed,flush=True)
    assert len(rows)==486
    write("folds.csv",rows)
    metrics=("H","H_predJT","probe_BA","H_predJS","JS_JT","H_predJS_in_sample","JS_JT_in_sample","increment","minus_teacher_reference","teacher_reference_increment","teacher_true_Q","teacher_true_R2","teacher_true_pearson","teacher_alignment_Q","teacher_alignment_MSE","teacher_alignment_R2","teacher_variance_ratio","teacher_pearson","true_Q","true_R2","true_pearson","true_mse")
    subjects=[]
    for s in p.STUDENTS:
      for g in GROUPS:
       for sub in range(1,10):
        a=[r for r in rows if r["student"]==s and r["group"]==g and r["subject"]==sub];assert len(a)==3
        subjects.append(dict(student=s,group=g,subject=sub,**{k:float(np.mean([r[k] for r in a])) for k in metrics}))
    write("subject_values.csv",subjects)
    summary=[]
    for s in p.STUDENTS:
      for g in GROUPS:
        a=[r for r in subjects if r["student"]==s and r["group"]==g]
        out=dict(student=s,group=g)
        for k in metrics:out[k]=float(np.mean([r[k] for r in a]))
        st=stat([r["increment"] for r in a]);out.update({"increment_"+k:v for k,v in st.items()})
        summary.append(out)
    write("summary.csv",summary)
    contrasts=[]
    for s in p.STUDENTS+("all_students",):
      for a,b in (("T_CE","T"),("M_CE","M"),("R_CE","R"),("T","R"),("T_CE","R_CE"),("M","R"),("M_CE","R_CE")):
       for k in ("H_predJS","probe_BA","JS_JT","true_Q","true_R2","teacher_alignment_R2","teacher_alignment_Q"):
        diff=[]
        for sub in range(1,10):
            ss=[r for r in subjects if r["subject"]==sub and (s=="all_students" or r["student"]==s)]
            diff.append(np.mean([r[k] for r in ss if r["group"]==a])-np.mean([r[k] for r in ss if r["group"]==b]))
        contrasts.append(dict(student=s,contrast=a+"-"+b,metric=k,**stat(diff)))
    write("paired_contrasts.csv",contrasts)
    totals=[]
    for g in GROUPS:
        a=[r for r in subjects if r["group"]==g]
        out=dict(group=g)
        for k in metrics:out[k]=float(np.mean([r[k] for r in a]))
        st=stat([np.mean([r["increment"] for r in a if r["subject"]==sub]) for sub in range(1,10)])
        out.update({"increment_"+k:v for k,v in st.items()});totals.append(out)
    write("overall.csv",totals)
    audit=dict(scope="BNCI2014001 calibration only 9 subjects x 3 seeds x 3 students",groups=list(GROUPS),loss="mean MSE + ||W||²/(n*12); CE groups add 0.1*CE + 0.1*||V||²/(n*2); intercepts unpenalized",optimizer="R/T/M closed ridge; CE L-BFGS-B maxiter 300 ftol 1e-12 gtol 1e-7, W=0, shared seeded small V",nested="Strict student training OOF: each held-out row excluded from student fit, scaler and all inner teacher target fits; other 28 teacher targets leave-one-out within 28. Final validation uses 29 training rows. In-sample student readouts also reported.",scale="Physical J standardized on training rows; inner nested scales refit on 28 and transformed to full-training coordinates. Teacher training targets LOO; validation teacher fitted on 29.",checks="Source waveform hashes, UIDs, labels, R closed ridge and strict OOF vs previous ridge, H+teacher J vs previous A results",nonconverged=sum(not r["converged"] for r in rows),loo_nonconverged=sum(r["loo_nonconverged"] for r in rows),whitelist_sha256=p.sha(p.WHITE))
    (OUT/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    lines=["# Frozen student probe alignment","","BNCI2014001 calibration only, 9 subjects × 3 seeds × 3 students, 29/14 trials. Student backbones are frozen and had previously seen training labels. R uses measured J, T uses frozen MIRepNet leave-one-out J, M averages their MSEs. CE adds a supervised 12→2 head with weight 0.1. The head is discarded for uniform downstream ridge classification.","","| Group | H BA | H+teacher J | Probe BA | H+student J | Student J+teacher J | True Q | Teacher R² | Teacher r |","|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in totals:lines.append(f'| {r["group"]} | {r["H"]:.2f} | {r["H_predJT"]:.2f} | {r["probe_BA"]:.2f} | {r["H_predJS"]:.2f} | {r["JS_JT"]:.2f} | {r["true_Q"]:.3f} | {r["teacher_alignment_R2"]:.3f} | {r["teacher_pearson"]:.3f} |')
    lines+=["","BA is in percent. Main downstream training features use strict nested student OOF predictions. Validation is never used in fitting. In-sample readout variants are provided separately in the CSVs. Paired intervals average seeds and students within subject, then use nine subject differences. See paired_contrasts.csv and subject_values.csv for details.","","Teacher R² uses the teacher training-mean constant as reference. Variance ratio and per-dimension Pearson help detect collapse. This evaluates frozen-feature probes, without end-to-end student training or external testing."]
    (OUT/"report.md").write_text("\n".join(lines)+"\n")
    print("COMPLETE",len(rows),flush=True)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--pilot",action="store_true");main(ap.parse_args().pilot)

