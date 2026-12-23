"""Independent audit of frozen OOF and outer gate predictions."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import csv,json
from collections import defaultdict
import numpy as np
from scipy.special import expit,log_softmax
from sklearn.model_selection import StratifiedKFold
from experiments.bidir import wcc_mlp_gate_outer_v1 as p
from experiments.storage import REPORTS_ROOT,require_report_output

def independent_features(m,a):
    lp=log_softmax(m,axis=1); lq=log_softmax(a,axis=1); u=np.exp(lp); v=np.exp(lq); mix=(u+v)/2
    margin=lambda z:np.diff(np.sort(z,axis=1)[:,-2:],axis=1).ravel()
    ent=lambda prob,log:-np.sum(prob*log,axis=1)/np.log(m.shape[1])
    js=.5*np.sum(u*(lp-np.log(mix))+v*(lq-np.log(mix)),axis=1)
    return np.column_stack((margin(m),margin(a),ent(u,lp),ent(v,lq),js))

def main():
    identity=p.f.digest(p.grid.read(p.ROOT/'manifest.json')); diffs=defaultdict(list); maxerr=0.; folds=0
    for job in p.jobs():
        assert p.valid(job,identity); d,s,z=job; path=p.folder(job); rec=p.grid.read(path/'evaluation.json'); fit=rec['fit']
        with np.load(path/'predictions.npz',allow_pickle=False) as f:
            a={k:f[k].copy() for k in f.files}
        y=a['OOF_y']; uid=a['OOF_uids']; om=a['OOF_main']; oa=a['OOF_aux']; seen=np.zeros(len(y),int)
        for n,(tr,ho) in enumerate(StratifiedKFold(3,shuffle=True,random_state=z).split(np.zeros(len(y)),y)):
            fp=path/'folds'/str(n); rr=p.grid.read(fp/'evaluation.json')
            assert rr['train_idx']==tr.tolist() and rr['hold_idx']==ho.tolist()
            assert rr['train_uid_sha']==p.f.digest(uid[tr].tolist()) and rr['hold_uid_sha']==p.f.digest(uid[ho].tolist())
            assert p.grid.read(fp/'completion.json')=={k:p.f.sha(fp/k) for k in ('evaluation.json','predictions.npz')}
            with np.load(fp/'predictions.npz',allow_pickle=False) as f:
                assert np.array_equal(f['uids'],uid[ho]) and np.array_equal(f['y'],y[ho])
                assert np.array_equal(f['main'],om[ho]) and np.array_equal(f['aux'],oa[ho])
            seen[ho]+=1; folds+=1
        assert np.all(seen==1) and not set(uid)&set(a['uids'])
        scale=float(om.astype(float).std()/oa.astype(float).std()); assert abs(scale-fit['scale'])<1e-10
        om=om.astype(float); oa=oa.astype(float)*scale; feats=independent_features(om,oa)
        mu=feats.mean(0); sd=feats.std(0); sd=np.where(sd>1e-12,sd,1.)
        assert np.allclose(mu,fit['feature_mean'],atol=1e-10) and np.allclose(sd,fit['feature_std'],atol=1e-10)
        theta=np.asarray(fit['theta']); gate=expit(theta[0]+((feats-mu)/sd)@theta[1:])
        lp=log_softmax((1-gate[:,None])*om+gate[:,None]*oa,axis=1)
        counts=np.bincount(y); objective=-np.sum(lp[np.arange(len(y)),y]/(len(counts)*counts[y]))+.005*np.dot(theta[1:],theta[1:])
        assert abs(objective-fit['objective'])<1e-9
        m=a['main'].astype(float); aux=a['aux'].astype(float)*scale
        ft=independent_features(m,aux); g=expit(theta[0]+((ft-mu)/sd)@theta[1:])
        maxerr=max(maxerr,float(np.max(np.abs(g-a['gate']))))
        assert np.array_equal(((1-g[:,None])*m+g[:,None]*aux).argmax(1),a['D'])
        assert np.array_equal(m.argmax(1),a['A'])
        alpha=rec['alpha']; assert np.array_equal(((1-alpha)*a['main']+alpha*a['aux']).argmax(1),a['B'])
        bp=p.mlp.folder(job)
        with np.load(bp/'predictions.npz',allow_pickle=False) as f:
            assert np.array_equal(f['main'],a['main']) and np.array_equal(f['aux'],a['aux']) and np.array_equal(f['y'],a['y'])
        y=a['y']; ba=lambda pred:100*np.mean([np.mean(pred[y==c]==c) for c in np.unique(y)])
        diffs[d].append((s,z,float(ba(a['D'])-ba(a['A']))))
    assert folds==243 and maxerr<1e-10
    stable={}
    for d,values in diffs.items():
        subjects=sorted({s for s,z,v in values}); seeds=sorted({z for s,z,v in values})
        wins=sum(np.mean([v for s,z,v in values if s==sub])>1e-10 for sub in subjects)
        seed_d={str(seed):float(np.mean([v for s,z,v in values if z==seed])) for seed in seeds}
        stable[d]=dict(subject_wins=int(wins),subjects=len(subjects),seed_differences=seed_d,
                       stable=bool(wins>len(subjects)/2 and all(v>0 for v in seed_d.values())))
    result=dict(groups=len(p.jobs()),folds=folds,max_gate_error=maxerr,stable_D_minus_A=stable)
    out=require_report_output(REPORTS_ROOT/'wcc_mlp_gate_outer_v1'/'verification.json')
    out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n'); print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__': main()
