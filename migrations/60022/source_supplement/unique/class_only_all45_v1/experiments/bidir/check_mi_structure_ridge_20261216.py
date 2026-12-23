"""Check multivariate ridge against coordinatewise and physical-scale fits."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
import csv
import numpy as np
from experiments.bidir import mi_structure_probes_20261216 as m
def main():
    with m.WHITE.open() as f: white={r["uid"]:r for r in csv.DictReader(f)}
    xmap=np.load(m.SOURCE,mmap_mode="r",allow_pickle=False)
    with np.load(m.FEATURES/"s1_seed666"/"cbramod.npz",allow_pickle=False) as z:
        x=z["train_features"].astype(float); v=z["val_features"].astype(float)
        ids=list(z["train_uids"].astype(str))+list(z["val_uids"].astype(str))
    obs=[]
    for uid in ids:
        r=white[uid];raw=np.array(xmap[int(r["array_row"]),:,:1001],copy=True)
        assert m.arrsha(raw)==r["waveform_sha256"]
        obs.append(m.measure(raw[[7,9,11],:1000]))
    maxerr=0.
    for target in ("P","R","J"):
        a=np.stack([r[target] for r in obs]); tr=a[:29]; mu=tr.mean(axis=0); sd=tr.std(axis=0)
        assert np.all(sd>1e-12)
        norm=(tr-mu)/sd
        for xt,xv,yt,raw in [(x,v,norm,tr)]+[(np.delete(x,i,axis=0),x[i:i+1],np.delete(norm,i,axis=0),np.delete(tr,i,axis=0)) for i in range(29)]:
            multi=m.predict(xt,xv,yt)
            single=np.stack([m.predict(xt,xv,yt[:,j]) for j in range(yt.shape[1])],axis=1)
            physical=m.predict(xt,xv,raw)
            err=max(float(np.max(abs(multi-single))),float(np.max(abs(multi*sd+mu-physical))))
            maxerr=max(maxerr,err)
            assert err<1e-9, (target,err)
    print("MULTIVARIATE_SCALAR_PHYSICAL_SCALE_PASS",maxerr)
if __name__=="__main__": main()

