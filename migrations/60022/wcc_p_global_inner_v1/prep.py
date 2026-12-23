import torch
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[k]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import hashlib, json, itertools, pathlib, sys, time
import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.linalg import eigh
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from experiments.bidir.run_mirepnet_fewshot_8_30 import (
    load_dataset_subjects, load_alexmi_broadband, _split_subject, uid_hash)
from experiments.bidir import fixed_fewshot as f
from experiments.bidir import all45_nocam_vs_kd_protocol as base

ROOT=pathlib.Path('/data1/llx/BigSmallcollab/results/bidir/wcc_csp_windows_v1/csp')
FROZEN=pathlib.Path('/data1/llx/BigSmallcollab/results/bidir/all45_nocam_vs_kd_v1/frozen.json')
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as s:
        for b in iter(lambda:s.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def writejson(p,obj):
    q=p.with_suffix(p.suffix+'.tmp')
    q.write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
    q.replace(p)
def filt(x):
    return [sosfiltfilt(butter(4,b,fs=250,btype='bandpass',output='sos'), x,axis=-1)
            for b in ((8,13),(13,30))]
def fit_filters(bands,y):
    c=bands[0].shape[1]
    if c<3: raise ValueError('CSP needs at least 3 channels')
    classes=np.unique(y); n=min(2,c//2); out=[]
    for a in bands:
        ac=a-a.mean(-1,keepdims=True)
        cov=ac@ac.transpose(0,2,1)
        tr=np.trace(cov,axis1=1,axis2=2)
        if np.any(tr<=0): raise ValueError('zero variance')
        cov=cov/tr[:,None,None]
        for cls in ([classes[0]] if len(classes)==2 else classes):
            mats=[cov[y==cls].mean(0),cov[y!=cls].mean(0)]
            mats=[.9*v+.1*np.trace(v)/c*np.eye(c) for v in mats]
            _,v=eigh(mats[0],mats[0]+mats[1])
            out.append(v[:,list(range(n))+list(range(c-n,c))].T)
    return out
def features(bands,filters):
    per=len(filters)//len(bands); result=[]
    for bi,a in enumerate(bands):
        for w in filters[bi*per:(bi+1)*per]:
            z=w@a
            for lo,hi in zip(np.linspace(0,a.shape[-1],5,dtype=int)[:-1],np.linspace(0,a.shape[-1],5,dtype=int)[1:]):
                if hi<=lo: raise ValueError('empty time window')
            bounds=np.linspace(0,a.shape[-1],5,dtype=int)
            result.append(np.stack([np.log(np.maximum(np.var(z[...,lo:hi],axis=-1),1e-15))
                 for lo,hi in zip(bounds[:-1],bounds[1:])],axis=1))
    return np.concatenate(result,axis=2) # N,4,F
def oof(x,y,z):
    classes,counts=np.unique(y,return_counts=True)
    if not np.array_equal(classes,np.arange(len(classes))) or counts.min()<3: raise ValueError('invalid class counts')
    bands=filt(x)
    p=np.zeros((len(y),4)); folds=np.full(len(y),-1,dtype=np.int64); foldmeta=[]
    cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=z)
    for fi,(tr,te) in enumerate(cv.split(x,y)):
        if np.intersect1d(tr,te).size: raise ValueError('overlapping folds')
        if len(np.unique(y[tr]))!=len(classes):raise ValueError("missing CSP class")
        filtbank=fit_filters([a[tr] for a in bands],y[tr])
        ft=features([a[tr] for a in bands],filtbank)
        fv=features([a[te] for a in bands],filtbank)
        scaler=StandardScaler().fit(ft.reshape(-1,ft.shape[-1]))
        xt=scaler.transform(ft.reshape(-1,ft.shape[-1]))
        xv=scaler.transform(fv.reshape(-1,fv.shape[-1]))
        lda=LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto',priors=np.full(len(classes),1/len(classes)))
        lda.fit(xt,np.repeat(y[tr],4))
        prob=lda.predict_proba(xv).reshape(len(te),4,len(classes))
        p[te]=prob[np.arange(len(te))[:,None],np.arange(4)[None,:],y[te,None]]
        folds[te]=fi
        foldmeta.append(dict(fold=fi,train_n=len(tr),held_n=len(te),held_class_counts=np.bincount(y[te],minlength=len(classes)).tolist(),features=ft.shape[-1]))
    if (folds<0).any() or not np.isfinite(p).all() or (p<0).any() or (p>1).any():raise ValueError("CSP scores")
    return p,folds,foldmeta
from pathlib import Path
from experiments.bidir import wcc_final_protocol as proto, fixed_fewshot as f
from experiments.storage import RESULTS_ROOT,DATA_CACHE_ROOT,require_external_output
from data.loso_source import _canonical_window,resolve_local_file
from experiments.finetune.labram_alexmi_broadband import SOURCE_ROOT
from sklearn.model_selection import StratifiedShuffleSplit
import config,torch,sys,pandas as pd
W=require_external_output(RESULTS_ROOT/'bidir/wcc_p_global_inner_v1')
K=require_external_output(DATA_CACHE_ROOT/'wcc_p_global_inner_v1')
def check(ok,desc):
    if not ok: raise ValueError(desc)
def one(ds,s,z,rec):
    path=K/ds/f'{s}_{z}'
    path.mkdir(parents=True,exist_ok=True)
    ids=rec['calibration_uids']
    check(len(ids)==len(set(ids))==rec['n_cal'] and f.uid_hash(ids)==rec['train_uid_sha256'],'uids')
    old=RESULTS_ROOT/'bidir/wcc_csp_windows_v1/csp'/ds/f's{s}_z{z}.npz'
    meta=proto.read(old.with_suffix('.json'))
    check(sha(old)==meta['sha256'],'calibration label inventory')
    with np.load(old,allow_pickle=False) as data:
        check(ids==data['uid'].tolist(),'calibration ids')
        y=data['y'].copy()
    alex=ds=='AlexMI'
    cfg={} if alex else config.load_loso_dataset_config(ds)
    src=SOURCE_ROOT if alex else pathlib.Path(cfg['source_directory'])
    def file(name):return src/name if alex else pathlib.Path(resolve_local_file(src/name))
    check(sha(file('manifest.json'))==rec['source_manifest_sha256'],'source version')
    ix=pd.read_csv(file('trials.csv'),usecols=['trial_uid'],dtype=str)
    rows=ix.reset_index().set_index('trial_uid',verify_integrity=True).loc[ids,'index'].to_numpy()
    raw=np.load(file('X.npy'),mmap_mode='r',allow_pickle=False)[rows]
    if alex:
        from mne.filter import resample
        a=resample(raw,up=125,down=256,axis=2)[...,:750].astype(np.float32)
        x=np.concatenate([a,a[...,:250]],axis=2)
    else:x=_canonical_window(raw,int(cfg['native_sampling_rate_hz']))
    check(f.array_sha(x)==meta['raw_sha256'],f'calibration raw hash {ds} {s} {x.dtype} {x.shape}')
    tr,va=next(StratifiedShuffleSplit(n_splits=1,test_size=.3,random_state=z).split(x,y))
    check(len(tr)=={43:30,86:60,36:25,48:33,60:42,12:8}[len(y)],'size')
    check(len(set(tr)&set(va))==0 and len(tr)+len(va)==len(y),'disjoint')
    check(set(y[tr])==set(y[va])==set(range(config.load_dataset_config(ds)['num_classes'])),'classes')
    d=dict(dataset=ds,subject=s,seed=z,train=[ids[i] for i in tr],val=[ids[i] for i in va],
           train_counts=np.bincount(y[tr]).tolist(),val_counts=np.bincount(y[va]).tolist(),
           calibration_hash=meta['raw_sha256'],source=rec['source_manifest_sha256'],
           train_hash=f.array_sha(x[tr]),val_hash=f.array_sha(x[va]),calibration_labels=f.array_sha(y),
           calibration_uids=f.uid_hash(ids),builder=sha(__file__))
    if (path/'split.json').exists():
        prev=proto.read(path/'split.json')
        check(prev==dict(d,sha=sha(path/'input.npz'),folds=prev['folds']),'inconsistent cached split')
        return
    writejson(path/'uids.json',d)
    scores,fold,folds=oof(x[tr].astype('float64'),y[tr],z)
    tmp=path/'tmp.npz'
    np.savez(tmp,x=x,y=y,tr=tr,va=va,prob=scores,fold=fold)
    tmp.replace(path/'input.npz')
    writejson(path/'split.json',dict(d,sha=sha(path/'input.npz'),folds=folds))
    print('READY',ds,s,z,len(tr),len(va),flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    fr=proto.read(proto.ROOT/'frozen.json')
    z=int(sys.argv[1])
    for ds,n in proto.DATASETS.items():
        for s in range(n):one(ds,s,z,fr['splits'][f'{ds}:{s}:{z}'])
    print('PREP_OK',z)
