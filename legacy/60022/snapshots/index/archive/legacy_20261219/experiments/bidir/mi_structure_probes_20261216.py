"""Calibration-only physical structure probes for BNCI2014001."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[key]="1"
import csv, json, hashlib
from pathlib import Path
import numpy as np
from scipy.stats import t
BASE=Path("/data1/llx/BigSmallcollab/results/bidir")
FEATURES=BASE/"mi_discriminative_complementarity_001_3seed_v1/features/BNCI2014001"
WHITE=BASE/"mi_disagreement_eeg_001_3seed_v1/stable/calibration_whitelist.csv"
SOURCE=Path("/data1/llx/BNCI2014001/wide_fre_band/X.npy")
TEACHERS=("cbramod","neurogpt","mirepnet")
STUDENTS=("ifnet","eegnet","adfcnn")
MODELS=TEACHERS+STUDENTS
OUT=Path("results/mi_structure_probes_20261216")
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1048576),b""): h.update(b)
    return h.hexdigest()
def arrsha(a):
    a=np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()
def physical(raw):
    x=raw[[7,9,11],:]  # replaced by verified channel indices from metadata below
    return x
def measure(x):
    x=x-x.mean(axis=-1,keepdims=True)
    z=np.fft.rfft(x*np.hanning(1000),axis=-1)
    f=np.fft.rfftfreq(1000,1/250)
    pairs=((0,1),(1,2),(0,2))
    p=[]; j=[]
    def cross(mask):
        a=z[:,mask]
        e=np.sum(abs(a)**2,axis=1)
        if not np.all(np.isfinite(e)&(e>0)): raise ValueError("Invalid band energy")
        return e,(a@a.conj().T)/np.sqrt(e[:,None]*e[None,:])
    for lo,hi in ((8,13),(13,30)):
        mask=(f>=lo)&(f<hi)
        e,c=cross(mask)
        assert np.max(abs(c))<=1+1e-10 and np.allclose(c,c.conj().T)
        p.extend(np.log(e/mask.sum()))
        for a,b in pairs: j.extend((c[a,b].real,c[a,b].imag))
    _,c=cross((f>=8)&(f<30))
    r=[c[a,b].real for a,b in pairs]
    return {"P":np.asarray(p),"R":np.asarray(r),"J":np.asarray(j)}
def norm(x,v):
    m=x.mean(axis=0); x=x-m; v=v-m
    scale=np.sqrt(np.mean(np.sum(x*x,axis=1)))
    if scale<1e-12: raise ValueError("Constant feature block")
    return x/scale,v/scale
def kernel(x,v):
    x,v=norm(x,v)
    return x@x.T,v@x.T
def predict(x,v,y):
    k,kv=kernel(x,v)
    m=y.mean(axis=0)
    return kv@np.linalg.solve(k+np.eye(len(k)),y-m)+m
def loo(x,y):
    return np.stack([predict(np.delete(x,i,axis=0),x[i:i+1],np.delete(y,i,axis=0))[0] for i in range(len(x))])
def ba(y,s):
    p=s>0
    return 100*np.mean([np.mean(p[y==c]==c) for c in (0,1)])
def classify(blocks,y,v):
    ks=[kernel(x,z) for x,z in blocks]
    k=np.mean([a for a,b in ks],axis=0); kv=np.mean([b for a,b in ks],axis=0)
    return ba(v,kv@np.linalg.solve(k+np.eye(len(k)),y-y.mean())+y.mean())
def pairq(y,truth,pred):
    a,b=np.triu_indices(len(y),1); sel=y[a]==y[b]; a=a[sel]; b=b[sel]
    den=np.sum((truth[a]-truth[b])**2)
    q=1-np.sum(((pred[a]-pred[b])-(truth[a]-truth[b]))**2)/den if den>0 else np.nan
    # Independent weighted within-class centering identity for unequal class sizes
    num2=den2=0.
    for c in (0,1):
        z=truth[y==c]; err=(pred-truth)[y==c]
        den2+=len(z)*np.sum((z-z.mean(axis=0))**2)
        num2+=len(z)*np.sum((err-err.mean(axis=0))**2)
    q2=1-num2/den2 if den2>0 else np.nan
    assert np.allclose(q,q2,equal_nan=True,atol=1e-10)
    return q
def scores(y,truth,pred):
    den=np.sum((truth-truth.mean(axis=0))**2)
    r2=1-np.sum((truth-pred)**2)/den if den>0 else np.nan
    cor=[]
    for a,b in zip(truth.T,pred.T):
        cor.append(np.corrcoef(a,b)[0,1] if np.std(a)>1e-12 and np.std(b)>1e-12 else np.nan)
    return dict(R2=r2,Q=pairq(y,truth,pred),pearson=float(np.nanmean(cor)) if np.any(np.isfinite(cor)) else np.nan,undefined_r=int(np.sum(~np.isfinite(cor))),mse=float(np.mean((truth-pred)**2)))
def permutations(y,sub,seed):
    rng=np.random.default_rng(np.random.SeedSequence([20261216,sub,seed]))
    for _ in range(50):
        p=np.arange(len(y))
        for c in (0,1):
            ix=np.flatnonzero(y==c); assert len(ix)>1
            q=rng.permutation(ix)
            while np.any(q==ix): q=rng.permutation(ix)
            p[ix]=q
        yield p
def write(name,rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument("--channels",required=True);args=ap.parse_args()
    manifest=json.loads((SOURCE.parent/"manifest.json").read_text())
    channels=[int(i) for i in args.channels.split(",")]; assert [manifest["channels"][i] for i in channels]==["C3","Cz","C4"]
    OUT.mkdir(exist_ok=False,parents=True)
    assert sha(WHITE)=="ec5c5135b93b40fe9cac427a20b498be1d890767300e0de018b6872f65d4e4b7"
    with WHITE.open() as f: white={r["uid"]:r for r in csv.DictReader(f)}
    xmap=np.load(SOURCE,mmap_mode="r",allow_pickle=False)
    cache={}; readouts=[]; physical_cls=[]; pairs=[]; sources=[]; permrows=[]
    def get(uid):
        if uid not in cache:
            row=white[uid]  # Frozen calibration-only whitelist, hash checked above
            raw=np.array(xmap[int(row["array_row"]),:,:1001],copy=True)
            assert arrsha(raw)==row["waveform_sha256"]
            cache[uid]=measure(raw[channels,:1000])
        return cache[uid]
    for sub in range(1,10):
      for seed in (666,667,668):
        fold={}
        for m in MODELS:
            path=FEATURES/f"s{sub}_seed{seed}"/f"{m}.npz"
            sources.append(dict(path=str(path),sha256=sha(path)))
            with np.load(path,allow_pickle=False) as z: fold[m]={k:z[k] for k in z.files}
        ref=fold[MODELS[0]]
        for m in MODELS:
            for key in ("train_uids","val_uids","train_y","val_y"):
                np.testing.assert_array_equal(fold[m][key],ref[key])
        y=ref["train_y"].astype(int).reshape(-1); v=ref["val_y"].astype(int).reshape(-1)
        assert len(y)==29 and len(v)==14 and set(y)==set(v)=={0,1}
        tr=ref["train_uids"].astype(str); va=ref["val_uids"].astype(str)
        assert len(set(tr))==29 and len(set(va))==14 and not set(tr)&set(va)
        train=[get(u) for u in tr]; val=[get(u) for u in va]
        targets={}
        for name in ("P","R","J"):
            a=np.stack([r[name] for r in train]); b=np.stack([r[name] for r in val])
            mu=a.mean(axis=0); sd=a.std(axis=0); active=sd>1e-12
            assert active.any()
            targets[name]=((a[:,active]-mu[active])/sd[active],(b[:,active]-mu[active])/sd[active])
        labels=2*y-1
        blocks=[targets[k] for k in ("P","R","J")]
        cp=[classify(blocks[:i],labels,v) for i in (1,2,3)]
        physical_cls.append(dict(subject=sub,seed=seed,P=cp[0],PR=cp[1],PRJ=cp[2],J_increment=cp[2]-cp[1]))
        predictions={}; hs={}
        perms=list(permutations(y,sub,seed))
        for m in MODELS:
            d=fold[m]; x=d["train_features"].astype(float); z=d["val_features"].astype(float)
            assert np.isfinite(x).all() and np.isfinite(z).all()
            hs[m]=(x,z)
            for name,(a,b) in targets.items():
                pred=predict(x,z,a)
                sc=scores(v,b,pred)
                qs=[]
                # Permute training targets within class, preserving label templates.
                xn,zn=norm(x,z); k=xn@xn.T; kv=zn@xn.T
                weights=kv@np.linalg.inv(k+np.eye(len(k)))
                for it,p in enumerate(perms):
                    pp=a[p]; ph=weights@(pp-pp.mean(axis=0))+pp.mean(axis=0)
                    q=pairq(v,b,ph); qs.append(q)
                    permrows.append(dict(subject=sub,seed=seed,model=m,target=name,repeat=it,Q=q))
                readouts.append(dict(subject=sub,seed=seed,model=m,target=name,feature_dim=x.shape[1],active_dim=a.shape[1],masked_dim=(6 if name=="P" else 3 if name=="R" else 12)-a.shape[1],**sc,shuffle_Q=float(np.mean(qs)),Q_minus_shuffle=sc["Q"]-float(np.mean(qs))))
            a,b=targets["J"]
            predictions[m]=(loo(x,a),predict(x,z,a))
        for teacher in TEACHERS:
          for student in STUDENTS:
            h=hs[student]; j=targets["J"]; jt=predictions[teacher]; js=predictions[student]
            base=classify([h],labels,v)
            real=classify([h,j],labels,v)
            selfba=classify([h,js],labels,v)
            teach=classify([h,jt],labels,v)
            pairs.append(dict(subject=sub,seed=seed,teacher=teacher,student=student,H=base,H_J=real,H_predJS=selfba,H_predJT=teach,real_increment=real-base,self_increment=selfba-base,teacher_increment=teach-base))
        print("completed",sub,seed,flush=True)
    write("readout_folds.csv",readouts);write("physical_classification_folds.csv",physical_cls)
    write("pair_classification_folds.csv",pairs)
    external=BASE/"mi_structure_probes_20261216"
    external.mkdir(exist_ok=False,parents=True)
    with (external/"permutation_scores.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(permrows[0]));w.writeheader();w.writerows(permrows)
    audit=dict(scope="calibration inner only",folds=27,models=162,readouts=len(readouts),pairs=len(pairs),channels=channels,source=str(SOURCE),whitelist_sha256=sha(WHITE),sources=sources,permutation_seed=[20261216,"subject","seed"],permutations=50,permutation_rule="within class derangements of training targets",Q_selfcheck="pair differences equals weighted class centering",ridge_lambda=1,classification="equal block kernels, centered labels with intercept, threshold 0; predicted J training uses leave-one-out readouts")
    (OUT/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
if __name__=="__main__": main()

