"""Source-only LOSO inputs and three-fold CSP supervision for WCC-P."""
from __future__ import annotations
import os
import hashlib
import json
import fcntl
import subprocess
import tempfile
from pathlib import Path
import numpy as np

DATASET = "BNCI2014001"
ROOT = Path(__file__).resolve().parents[2]
MIREPY = "/home/lixinli/anaconda3/envs/mirepnet/bin/python"


def array_sha(a):
    a = np.asarray(a)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode()); h.update(str(a.shape).encode())
    for i in range(0, len(a), 64):
        h.update(np.ascontiguousarray(a[i:i+64]).tobytes())
    return h.hexdigest()


def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as fp:
        for block in iter(lambda:fp.read(4*1024*1024),b""): h.update(block)
    return h.hexdigest()


def _cache_root():
    from experiments.storage import DATA_CACHE_ROOT, require_external_output
    root=require_external_output(DATA_CACHE_ROOT/"wcc_loso_p001_v1")
    root.mkdir(parents=True,exist_ok=True)
    return root


def _csp_bands(x):
    from scipy.signal import butter, sosfiltfilt
    x=np.asarray(x,dtype=np.float64)
    return [sosfiltfilt(butter(4,b,fs=250,btype="bandpass",output="sos"),x,axis=-1)
            for b in ((8,13),(13,30))]


def _csp_filters(bands,y):
    from scipy.linalg import eigh
    c=bands[0].shape[1]; n=min(2,c//2); out=[]
    for a in bands:
        ac=a-a.mean(-1,keepdims=True)
        cov=ac@ac.transpose(0,2,1)
        tr=np.trace(cov,axis1=1,axis2=2)
        if np.any(tr<=0): raise ValueError("zero variance")
        cov=cov/tr[:,None,None]
        classes=np.unique(y)
        for cls in ([classes[0]] if len(classes)==2 else classes):
            mats=[cov[y==cls].mean(0),cov[y!=cls].mean(0)]
            mats=[.9*v+.1*np.trace(v)/c*np.eye(c) for v in mats]
            _,v=eigh(mats[0],mats[0]+mats[1])
            out.append(v[:,list(range(n))+list(range(c-n,c))].T)
    return out


def _csp_features(bands,filters):
    per=len(filters)//len(bands); result=[]
    for bi,a in enumerate(bands):
        for w in filters[bi*per:(bi+1)*per]:
            z=w@a
            bounds=np.linspace(0,a.shape[-1],5,dtype=int)
            result.append(np.stack([np.log(np.maximum(np.var(z[...,lo:hi],axis=-1),1e-15))
                                    for lo,hi in zip(bounds[:-1],bounds[1:])],axis=1))
    return np.concatenate(result,axis=2)


def _crossfit_csp(x_train_raw,y_train,seed):
    """Exactly the P CSP/filter/scaler/LDA recipe, cross-fitted on source rows."""
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    y=np.asarray(y_train,dtype=np.int64)
    if x_train_raw.shape!=(1152,22,1000) or y.shape!=(1152,) or set(y.tolist())!={0,1}:
        raise ValueError("Unexpected source training shape/labels")
    bands=_csp_bands(x_train_raw)
    p=np.full((len(y),4),np.nan); folds=np.full(len(y),-1,dtype=np.int64); info=[]
    for fi,(tr,te) in enumerate(StratifiedKFold(n_splits=3,shuffle=True,random_state=seed)
                                .split(np.zeros(len(y)),y)):
        assert not np.intersect1d(tr,te).size and np.all(folds[te]==-1)
        filt=_csp_filters([a[tr] for a in bands],y[tr])
        ft=_csp_features([a[tr] for a in bands],filt)
        fv=_csp_features([a[te] for a in bands],filt)
        scaler=StandardScaler().fit(ft.reshape(-1,ft.shape[-1]))
        lda=LinearDiscriminantAnalysis(solver="lsqr",shrinkage="auto",priors=np.full(2,.5))
        lda.fit(scaler.transform(ft.reshape(-1,ft.shape[-1])),np.repeat(y[tr],4))
        prob=lda.predict_proba(scaler.transform(fv.reshape(-1,fv.shape[-1]))).reshape(len(te),4,2)
        p[te]=prob[np.arange(len(te))[:,None],np.arange(4)[None,:],y[te,None]]
        folds[te]=fi
        info.append(dict(fold=fi,train_n=len(tr),held_n=len(te),
                         held_class_counts=np.bincount(y[te],minlength=2).tolist(),
                         features=ft.shape[-1]))
    assert np.all(folds>=0) and np.isfinite(p).all() and np.all((p>=0)&(p<=1))
    return p,folds,info


def _csp_cached(x,y,uid,seed,source_sha):
    request=dict(version="P_csp_oof_v1",seed=int(seed),source_manifest_sha256=source_sha,
                 x_sha256=array_sha(x),y_sha256=array_sha(y),uid_sha256=array_sha(uid),
                 code_sha256=file_sha(__file__))
    key=hashlib.sha256(json.dumps(request,sort_keys=True).encode()).hexdigest()
    root=_cache_root()/"csp"; root.mkdir(exist_ok=True)
    with (root/(key+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path=root/(key+".npz"); meta=root/(key+".json")
        if meta.exists():
            record=json.loads(meta.read_text())
            if record["request"]!=request or record["sha256"]!=file_sha(path):
                raise ValueError("CSP cache identity mismatch")
            with np.load(path,allow_pickle=False) as z:
                return z["p_true"],record
        p,folds,info=_crossfit_csp(x,y,seed)
        tmp=root/(key+".tmp.npz")
        np.savez(tmp,p_true=p,fold=folds,uid=uid,y=y)
        tmp.replace(path)
        record=dict(request=request,sha256=file_sha(path),folds=info,
                    p_sha256=array_sha(p),fit_scope="source_train_only_three_fold")
        meta.write_text(json.dumps(record,indent=2,sort_keys=True)+"\n")
        return p,record


def load_fold(subject,seed):
    """Zero-based held-out subject. Test labels are returned for final evaluation only."""
    from data.loso_source import load_dataset_subjects
    if subject not in range(9) or seed not in (666,667,668): raise ValueError("Invalid fold")
    source=load_dataset_subjects(DATASET,[s for s in range(9) if s!=subject])
    target=load_dataset_subjects(DATASET,[subject])
    assert set(source.subjects.tolist())==set(range(9))-{subject}
    assert set(target.subjects.tolist())=={subject}
    assert all(np.sum(source.subjects==s)==144 for s in range(9) if s!=subject)
    assert source.x.shape==(1152,22,1000) and target.x.shape==(144,22,1000)
    assert not set(source.trial_uid.tolist()) & set(target.trial_uid.tolist())
    assert source.source_manifest_sha256==target.source_manifest_sha256
    assert set(source.y.tolist())=={0,1} and set(target.y.tolist())=={0,1}
    return dict(x_train_raw=source.x,x_test_raw=target.x,y_train=source.y,y_test=target.y,
                uid_train=source.trial_uid,uid_test=target.trial_uid,
                subjects_train=source.subjects,
                metadata=dict(dataset=DATASET,held_out_subject_zero_based=subject,seed=seed,
                    session="0train",source_manifest_sha256=source.source_manifest_sha256,
                    train_uid_sha256=array_sha(source.trial_uid),
                    test_uid_sha256=array_sha(target.trial_uid),
                    fit_scope="source_train_only"))


def crossfit_csp(fold,seed):
    if seed not in (666,667,668) or seed!=fold["metadata"]["seed"]:
        raise ValueError("CSP seed mismatch")
    return _csp_cached(fold["x_train_raw"],fold["y_train"],fold["uid_train"],seed,
                       fold["metadata"]["source_manifest_sha256"])


def prepare_model(name,fold,adapter):
    if name=="mirepnet":
        return prepare_mirepnet(fold["x_train_raw"],fold["x_test_raw"],
                               fold["metadata"]["held_out_subject_zero_based"])
    from experiments.bidir.wcc_final_preprocessing import prepare_input
    split=dict(x_cal_raw=fold["x_train_raw"],x_test_raw=fold["x_test_raw"])
    train,test,details=prepare_input(name,DATASET,split,adapter)
    return train,test,dict(**details,fit_scope="source_train_only")


def _build_mire(folder):
    """Reference-environment child. The target EEG is never used to estimate EA."""
    from scipy.linalg import fractional_matrix_power
    from data.preproc import bandpass
    from models.mirepnet.adapter import MIRepNetAdapter
    import scipy
    if np.__version__!="1.24.4" or scipy.__version__!="1.11.4":
        raise ValueError("MIRepNet reference NumPy/SciPy environment required")
    folder=Path(folder)
    with np.load(folder/"raw.npz",allow_pickle=False) as z:
        train=z["train"]; test=z["test"]
    def filter_chunks(x):
        out=np.empty(x.shape,dtype=np.float32)
        for i in range(0,len(x),16):
            out[i:i+16]=bandpass(x[i:i+16].astype(np.float64),250,8,30).astype(np.float32)
        return out
    train=filter_chunks(train)
    cov=np.mean(np.stack([np.cov(row) for row in train]),axis=0)
    ea=fractional_matrix_power(cov,-.5)
    if np.iscomplexobj(ea):
        if np.max(np.abs(ea.imag))>1e-6: raise ValueError("Complex EA")
        ea=ea.real
    ea=np.asarray(ea,dtype=np.float64)
    adapter=MIRepNetAdapter(device="cpu",dataset_name=DATASET,skip_preprocess=True)
    def save_transformed(x,name,filtered=False):
        out=np.lib.format.open_memmap(folder/(name+".npy"),mode="w+",dtype=np.float32,
                                      shape=(len(x),45,1000))
        for i in range(0,len(x),16):
            part=x[i:i+16] if filtered else filter_chunks(x[i:i+16])
            aligned=np.einsum("ij,njt->nit",ea,np.asarray(part,dtype=np.float64),optimize=True).astype(np.float32)
            out[i:i+16]=adapter._pad(aligned,adapter._template,adapter._src_channels[DATASET]).astype(np.float32)
        out.flush()
    save_transformed(train,"train",True); save_transformed(test,"test")
    (folder/"ea.json").write_text(json.dumps(dict(ea_sha256=array_sha(ea),
        numpy=np.__version__,scipy=scipy.__version__,fit_trials="source_train_only"))+"\n")


def prepare_mirepnet(x_train_raw,x_test_raw,subject):
    """Fit EA on source training trials, then apply that fixed transform to both."""
    import torch
    x=np.asarray(x_train_raw); xt=np.asarray(x_test_raw)
    if x.shape!=(1152,22,1000) or xt.shape!=(144,22,1000) or subject not in range(9):
        raise ValueError("Unexpected MIRepNet fold")
    request=dict(version="mirepnet_source_ea_v1",subject=int(subject),
                 train_sha256=array_sha(x),test_sha256=array_sha(xt),
                 code_sha256={p:file_sha(ROOT/p) for p in (
                     "experiments/bidir/loso_p001_inputs.py","data/preproc.py",
                     "data/channels.py","models/mirepnet/adapter.py")})
    key=hashlib.sha256(json.dumps(request,sort_keys=True).encode()).hexdigest()
    root=_cache_root()/"mirepnet"; root.mkdir(exist_ok=True)
    with (root/(key+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        dest=root/key; manifest=dest/"manifest.json"
        if not manifest.exists():
            if dest.exists(): raise ValueError("Incomplete MIRepNet cache")
            with tempfile.TemporaryDirectory(prefix="prepare_",dir=root) as td:
                folder=Path(td)
                np.savez(folder/"raw.npz",train=x,test=xt)
                env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1")
                for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS",
                          "NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
                    env[k]="1"
                subprocess.run([MIREPY,"-B","-m","experiments.bidir.loso_p001_inputs",
                                "--build-mire",str(folder)],cwd=ROOT,env=env,check=True)
                details=json.loads((folder/"ea.json").read_text())
                record=dict(request=request,**details,
                    files={k:file_sha(folder/(k+".npy")) for k in ("train","test")})
                (folder/"raw.npz").unlink()
                (folder/"ea.json").unlink()
                (folder/"manifest.json").write_text(json.dumps(record,indent=2,sort_keys=True)+"\n")
                os.replace(folder,dest)
        record=json.loads(manifest.read_text())
        if record["request"]!=request or any(record["files"][k]!=file_sha(dest/(k+".npy")) for k in ("train","test")):
            raise ValueError("MIRepNet cache identity mismatch")
        train=torch.from_numpy(np.load(dest/"train.npy",allow_pickle=False))
        test=torch.from_numpy(np.load(dest/"test.npy",allow_pickle=False))
    return train,test,dict(policy="source_only_ea_8_30_pad45",cache_manifest=str(manifest),
                           cache_manifest_sha256=file_sha(manifest),**record)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--build-mire",required=True,type=Path)
    _build_mire(parser.parse_args().build_mire)
