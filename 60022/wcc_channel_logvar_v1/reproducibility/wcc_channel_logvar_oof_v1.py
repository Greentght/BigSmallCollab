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

ROOT=pathlib.Path('/data1/llx/BigSmallcollab/cache/wcc_channel_logvar_v1/features')
OLD=pathlib.Path('/data1/llx/BigSmallcollab/results/bidir/wcc_csp_windows_v1/csp')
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
def features(bands):
    result=[]
    for a in bands:
        bounds=np.linspace(0,a.shape[-1],5,dtype=int)
        if np.any(np.diff(bounds)<=0): raise ValueError('empty time window')
        result.append(np.stack([np.log(np.maximum(np.var(a[...,lo:hi],axis=-1),1e-15))
                                for lo,hi in zip(bounds[:-1],bounds[1:])],axis=1))
    return np.concatenate(result,axis=2)  # trial, window, band-major physical channel
def run(ds,s,z,src,protocol):
    sp=_split_subject(src,ds,s,z,protocol['calibration_fraction'],protocol['test_fraction'])
    uid=np.asarray(sp['trial_uid_cal'],dtype=str); y=np.asarray(sp['y_cal'],dtype=np.int64)
    x=np.asarray(sp['x_cal_raw'],dtype=np.float64)
    if len(set(uid))!=len(y) or len(y)!=len(x): raise ValueError('UID mismatch')
    classes,counts=np.unique(y,return_counts=True)
    if not np.array_equal(classes,np.arange(len(classes))) or counts.min()<3: raise ValueError('invalid class counts')
    old_path=OLD/ds/f's{s}_z{z}.npz'
    old_meta=json.loads(old_path.with_suffix('.json').read_text())
    if sha(old_path)!=old_meta['sha256'] or old_meta['raw_sha256']!=f.array_sha(sp['x_cal_raw']):
        raise ValueError('historical CSP raw identity mismatch')
    out=ROOT/ds/f's{s}_z{z}.npz'; meta=out.with_suffix('.json')
    if out.exists() or meta.exists():
        if not out.exists() or not meta.exists() or json.loads(meta.read_text())['sha256']!=sha(out):
            raise ValueError('partial or corrupt channel features')
        return
    bands=filt(x)
    p=np.zeros((len(y),4)); folds=np.full(len(y),-1,dtype=np.int64); foldmeta=[]
    cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=z)
    for fi,(tr,te) in enumerate(cv.split(x,y)):
        if np.intersect1d(tr,te).size: raise ValueError('overlapping folds')
        ft=features([a[tr] for a in bands])
        fv=features([a[te] for a in bands])
        if ft.shape[-1]!=2*x.shape[1] or fv.shape[-1]!=2*x.shape[1]:raise ValueError('channel shape')
        scaler=StandardScaler().fit(ft.reshape(-1,ft.shape[-1]))
        xt=scaler.transform(ft.reshape(-1,ft.shape[-1]))
        xv=scaler.transform(fv.reshape(-1,fv.shape[-1]))
        lda=LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto',priors=np.full(len(classes),1/len(classes)))
        lda.fit(xt,np.repeat(y[tr],4))
        prob=lda.predict_proba(xv).reshape(len(te),4,len(classes))
        p[te]=prob[np.arange(len(te))[:,None],np.arange(4)[None,:],y[te,None]]
        folds[te]=fi
        foldmeta.append(dict(fold=fi,train_n=len(tr),held_n=len(te),train_uid_sha256=uid_hash(uid[tr].tolist()),held_uid_sha256=uid_hash(uid[te].tolist()),held_class_counts=np.bincount(y[te],minlength=len(classes)).tolist(),features=ft.shape[-1]))
    seed=int.from_bytes(hashlib.sha256(f'{ds}:{s}:{z}:csp_v1'.encode()).digest()[:8],'little')
    rng=np.random.default_rng(seed)
    der=[p for p in itertools.permutations(range(4)) if all(i!=v for i,v in enumerate(p))]
    wp=np.array([der[int(rng.integers(len(der)))] for _ in y],dtype=np.int64)
    tp=np.full(len(y),-1,dtype=np.int64)
    for fi in range(3):
        for cls in classes:
            ix=np.flatnonzero((folds==fi)&(y==cls))
            if len(ix)<2: raise ValueError(f'derangement impossible {ds}/{s}/{z}/{fi}/{cls}: {len(ix)}')
            ix=rng.permutation(ix); tp[ix]=np.roll(ix,1)
    if np.any(tp==np.arange(len(y))) or np.any(y[tp]!=y) or np.any(folds[tp]!=folds) or np.any(folds<0) or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError('invalid output')
    with np.load(old_path,allow_pickle=False) as old:
        for key,value in dict(uid=uid,y=y,fold=folds,window_perm=wp,trial_perm=tp).items():
            if not np.array_equal(old[key],value):raise ValueError('historical CSP '+key)
    d=ROOT/ds;d.mkdir(parents=True,exist_ok=True)
    out=d/f's{s}_z{z}.npz'; meta=d/f's{s}_z{z}.json'
    if out.exists() or meta.exists():
        if not out.exists() or not meta.exists() or json.loads(meta.read_text())['sha256']!=sha(out):
            raise ValueError(f'partial or corrupt {out}')
        return
    tmp=d/f's{s}_z{z}.tmp.npz'
    np.savez_compressed(tmp,uid=uid,y=y,p_true=p,fold=folds,window_perm=wp,trial_perm=tp)
    tmp.replace(out)
    writejson(meta,dict(dataset=ds,subject=s,seed=z,sha256=sha(out),uid_sha256=uid_hash(uid.tolist()),
        raw_sha256=f.array_sha(sp['x_cal_raw']),source_script_sha256=sha(__file__),
        frozen_sha256=sha(FROZEN),shape=list(x.shape),class_counts=counts.tolist(),folds=foldmeta,
        feature_kind='physical_channel_logvar',spatial_projection=False,channel_count=x.shape[1],
        feature_order='band-major, original input channel order; each of four windows',
        bands_hz=[[8,13],[13,30]],filter='4th order Butterworth SOS forward-backward, fs=250',
        logvar_floor=1e-15,standardization='StandardScaler fit on training-fold windows only',
        lda='shared windows lsqr auto shrinkage, uniform class priors',
        historical_csp_path=str(old_path),historical_csp_sha256=sha(old_path),
        boundaries=np.linspace(0,x.shape[-1],5,dtype=int).tolist(),p_mean=float(p.mean()),
        p_window_mean=p.mean(0).tolist(),min_held_class_n=min(min(m['held_class_counts']) for m in foldmeta),
        permutation_seed=seed))
    print('DONE',ds,s,z,flush=True)
def main():
    import torch
    if torch.get_num_threads()!=1: torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1: torch.set_num_interop_threads(1)
    from mne.filter import resample
    protocol=json.loads(FROZEN.read_text())['protocol']
    ROOT.mkdir(parents=True,exist_ok=True)
    for ds,n in base.DATASETS.items():
        if ds=='AlexMI':
            alex=load_alexmi_broadband()
            x=resample(alex.x,up=125,down=256,axis=2)[...,:750].astype(np.float32)
            alex.x=np.concatenate([x,x[...,:250]],axis=2)
        for s in range(n):
            src=alex if ds=='AlexMI' else load_dataset_subjects(ds,[s])
            for z in base.SEEDS: run(ds,s,z,src,protocol)
    print('COMPLETE',flush=True)
if __name__=='__main__': main()
