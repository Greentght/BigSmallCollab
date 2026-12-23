import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import json,hashlib,pathlib,numpy as np
r=pathlib.Path('/data1/llx/BigSmallcollab/results/bidir/wcc_csp_windows_v1/csp')
g=pathlib.Path('/data1/llx/BigSmallcollab/results/bidir/class_only_all45_v1/runs')
ds={'BNCI2014001':9,'BNCI2014001-4':9,'BNCI2014004':9,'BNCI2015001':12,'AlexMI':8}
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
out={}; count=0; gcount=0
for d,n in ds.items():
    means=[]; vari=[]; mincounts=[]; dims=set(); totals=[]
    for s in range(n):
      for z in (666,667,668):
        path=r/d/f's{s}_z{z}.npz'; m=json.loads(path.with_suffix('.json').read_text())
        assert sha(path)==m['sha256'] and m['source_script_sha256']==sha(r/'wcc_csp_oof_v1.py')
        with np.load(path,allow_pickle=False) as a:
          u,y,p,fold,wp,tp=[a[k] for k in ('uid','y','p_true','fold','window_perm','trial_perm')]
          N=len(y); assert len(set(u))==N and p.shape==(N,4) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
          assert np.array_equal(np.sort(wp,axis=1),np.tile(np.arange(4),(N,1))) and (wp!=np.arange(4)).all()
          assert np.array_equal(np.sort(tp),np.arange(N)) and (tp!=np.arange(N)).all()
          assert np.array_equal(y[tp],y) and np.array_equal(fold[tp],fold) and set(fold)=={0,1,2}
          assert hashlib.sha256(json.dumps(u.tolist(),ensure_ascii=False).encode()).hexdigest()==m['uid_sha256']
          for b in ('mirepnet','cbramod','neurogpt'):
           for sm in ('ifnet','eegnet','adfcnn'):
            gm=json.loads((g/d/(b+'_'+sm)/f's{s}_z{z}'/'G'/'result.json').read_text())
            assert gm['train_uid_sha256']==m['uid_sha256'],(d,s,z,b,sm)
            gcount+=1
          means.append(p.mean(0));vari.append(p.std(axis=1).mean());mincounts.append(m['min_held_class_n']);dims.add(tuple(m['shape'][1:]));totals.append(N)
          count+=1
    out[d]=dict(splits=len(means),mean_p_by_window=np.mean(means,axis=0).tolist(),mean_within_trial_std=float(np.mean(vari)),min_held_class_n=min(mincounts),raw_channel_time_shapes=sorted(dims),n_range=[min(totals),max(totals)])
assert count==141 and gcount==1269
report=dict(splits=count,g_uid_matches=gcount,datasets=out)
(r/'audit_summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
print(json.dumps(report,indent=2),flush=True)
