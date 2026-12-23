"""Fixed CSP feature recovery probe on MI001 43/101."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[k]="1"
import argparse, csv, hashlib, json, platform, time
import scipy
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.linalg import eigh
from scipy.stats import t
from experiments.storage import REPORTS_ROOT, require_report_output

ROOT=Path("/data1/llx/BigSmallcollab/results/bidir/mi001_csp_probe_43_101_v1")
OUT=REPORTS_ROOT/"mi001_csp_probe_43_101_v1"
MODELS=("mirepnet","cbramod","neurogpt","ifnet","eegnet","adfcnn")
BANDS=((8,13),(13,30))

def digest(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1048576),b""): h.update(b)
    return h.hexdigest()

def filtered(x,sfreq):
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=3 or x.shape[1]!=22 or not np.isfinite(x).all(): raise ValueError("Expected finite trials,22,time")
    return [sosfiltfilt(butter(4,band,fs=sfreq,btype="bandpass",output="sos"),x,axis=-1) for band in BANDS]

def csp_targets(train,test,y):
    out=[]; filters=[]
    for a,b in zip(train,test):
        ac=a-a.mean(axis=-1,keepdims=True)
        cov=ac@ac.transpose(0,2,1)
        tr=np.trace(cov,axis1=1,axis2=2)
        if np.any(tr<=0): raise ValueError("Zero trial variance")
        cov=cov/tr[:,None,None]
        c=[cov[y==k].mean(axis=0) for k in (0,1)]
        c=[.9*v+.1*np.trace(v)/22*np.eye(22) for v in c]
        vals,vec=eigh(c[0],c[0]+c[1])
        w=vec[:,[0,1,-2,-1]].T
        # Canonical sign makes stored filters reproducible up to eigenvalue degeneracy.
        signs=np.sign(w[np.arange(4),np.argmax(abs(w),axis=1)])
        w=w*signs[:,None]
        def target(v):
            var=np.var(w@v,axis=-1)
            if np.any(var<=0): raise ValueError("Zero projected variance")
            return np.log(var)
        out.append((target(a),target(b))); filters.append(w)
    return np.concatenate([v[0] for v in out],axis=1),np.concatenate([v[1] for v in out],axis=1),np.stack(filters)

def ridge_weights(x,v):
    x=np.asarray(x,dtype=np.float64).reshape(len(x),-1)
    v=np.asarray(v,dtype=np.float64).reshape(len(v),-1)
    if not np.isfinite(x).all() or not np.isfinite(v).all(): raise ValueError("Nonfinite h")
    m=x.mean(axis=0); x=x-m; v=v-m
    scale=np.sqrt(np.mean(np.sum(x*x,axis=1)))
    if scale<1e-12: raise ValueError("Constant h")
    x=x/scale; v=v/scale
    return (v@x.T)@np.linalg.solve(x@x.T+np.eye(len(x)),np.eye(len(x)))

def predict(w,y):
    return w@(y-y.mean(axis=0))+y.mean(axis=0)

def score(y,z,p):
    e=p-z
    den=np.sum((z-z.mean(axis=0))**2)
    numq=denq=0.
    for c in np.unique(y):
        zz=z[y==c]; ee=e[y==c]
        denq+=len(zz)*np.sum((zz-zz.mean(axis=0))**2)
        numq+=len(ee)*np.sum((ee-ee.mean(axis=0))**2)
    rs=[]
    for a,b in zip(z.T,p.T):
        rs.append(np.corrcoef(a,b)[0,1] if a.std()>1e-12 and b.std()>1e-12 else np.nan)
    return dict(R2=1-np.sum(e*e)/den if den>0 else np.nan,
                Q=1-numq/denq if denq>0 else np.nan,
                pearson=float(np.nanmean(rs)) if np.isfinite(rs).any() else np.nan,
                undefined_r=int(np.sum(~np.isfinite(rs))))

def perms(y,sub,seed):
    rng=np.random.default_rng(np.random.SeedSequence([20261216,sub,seed]))
    for _ in range(50):
        p=np.arange(len(y))
        for c in (0,1):
            ix=np.flatnonzero(y==c)
            if len(ix)<2: raise ValueError("Insufficient class count")
            q=rng.permutation(ix)
            while np.any(q==ix): q=rng.permutation(ix)
            p[ix]=q
        yield p

def check():
    rng=np.random.default_rng(45)
    x=rng.normal(size=(43,60)); v=rng.normal(size=(101,60)); a=rng.normal(size=(43,8))
    w=ridge_weights(x,v); p=predict(w,a)
    xc=x-x.mean(0); vc=v-x.mean(0); scale=np.sqrt(np.mean(np.sum(xc**2,axis=1)))
    direct=(vc/scale)@np.linalg.solve((xc/scale).T@(xc/scale)+np.eye(60),(xc/scale).T@(a-a.mean(0)))+a.mean(0)
    np.testing.assert_allclose(p,direct,atol=1e-11)
    y=np.arange(101)%2; z=rng.normal(size=(101,8))
    sc=score(y,z,p); i,j=np.triu_indices(len(y),1); keep=y[i]==y[j]; i=i[keep]; j=j[keep]
    q=1-np.sum(((p[i]-p[j])-(z[i]-z[j]))**2)/np.sum((z[i]-z[j])**2)
    np.testing.assert_allclose(sc["Q"],q,atol=1e-12)
    raw=rng.normal(size=(44,22,1000)); f=filtered(raw,250)
    tr,te,ws=csp_targets([v[:40] for v in f],[v[40:] for v in f],np.arange(40)%2)
    assert tr.shape==(40,8) and te.shape==(4,8) and ws.shape==(2,4,22)
    print("synthetic checks passed",flush=True)

def run():
    dest=ROOT/"probe"; dest.mkdir(parents=True,exist_ok=True)
    rows=[]; permrows=[]; provenance=[]
    for sub in range(1,10):
      for seed in (666,667,668):
        folder=ROOT/"features"/f"s{sub}_seed{seed}"
        raw=Path("/data1/llx/BigSmallcollab/cache/mi001_csp_probe_43_101_v1/raw")/f"s{sub}_seed{seed}.npz"
        with np.load(raw,allow_pickle=False) as d:
            x=d["train_x"]; v=d["test_x"]; sf=float(d["sfreq"])
            uid=d["train_uid"].astype(str).reshape(-1); vid=d["test_uid"].astype(str).reshape(-1)
            y=d["train_y"].astype(int).reshape(-1); vy=d["test_y"].astype(int).reshape(-1)
        assert x.shape[0]==len(y)==len(uid)==43 and v.shape[0]==len(vy)==len(vid)==101
        assert len(set(uid))==43 and len(set(vid))==101 and not set(uid)&set(vid)
        assert set(y)==set(vy)=={0,1}
        csp_start=time.perf_counter()
        a,b,filters=csp_targets(filtered(x,sf),filtered(v,sf),y)
        csp_seconds=time.perf_counter()-csp_start
        mean=a.mean(0); sd=a.std(0)
        if np.any(sd<1e-12): raise ValueError("Constant target")
        a=(a-mean)/sd; b=(b-mean)/sd
        np.savez_compressed(dest/f"s{sub}_seed{seed}_target.npz",train=a,test=b,filters=filters,mean=mean,sd=sd,train_uid=uid,test_uid=vid,train_y=y,test_y=vy)
        provenance.append(dict(path=str(raw),sha256=digest(raw)))
        ps=list(perms(y,sub,seed))
        for model in MODELS:
            start=time.perf_counter()
            path=folder/f"{model}.npz"
            with np.load(path,allow_pickle=False) as d:
                for k,ref in (("train_uid",uid),("test_uid",vid),("train_y",y),("test_y",vy)):
                    np.testing.assert_array_equal(d[k].astype(str).reshape(-1) if "uid" in k else d[k].reshape(-1),ref)
                h=d["train_h"]; hv=d["test_h"]
                w=ridge_weights(h,hv)
            p=predict(w,a)
            np.savez_compressed(dest/f"s{sub}_seed{seed}_{model}_prediction.npz",prediction=p)
            base=score(vy,b,p)
            band={}
            for n,name in enumerate(("mu","beta")):
                sl=slice(4*n,4*n+4)
                band.update({name+"_"+k:v for k,v in score(vy,b[:,sl],p[:,sl]).items()})
            sh=[]
            for i,perm in enumerate(ps):
                sc=score(vy,b,predict(w,a[perm]))
                permrows.append(dict(subject=sub,seed=seed,model=model,repeat=i,**sc))
                sh.append(sc)
            rows.append(dict(subject=sub,seed=seed,model=model,feature_dim=int(np.prod(h.shape[1:])),csp_seconds=csp_seconds,probe_seconds=time.perf_counter()-start,**base,**band,
                             shuffle_R2=float(np.mean([s["R2"] for s in sh])),shuffle_Q=float(np.mean([s["Q"] for s in sh]))))
            provenance.append(dict(path=str(path),sha256=digest(path)))
        print("completed",sub,seed,flush=True)
    (dest/"provenance.json").write_text(json.dumps(dict(inputs=provenance, code_sha256=digest(Path(__file__)), python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, bands=BANDS, ridge=1, shrinkage=.1, permutations=50, permutation_seed=20261216),indent=2)+"\n")
    for name,data in (("folds.csv",rows),("permutations.csv",permrows)):
        with (dest/name).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    report()

def report():
    OUT.mkdir(parents=True,exist_ok=True)
    require_report_output(OUT/"report.md")
    with (ROOT/"probe/folds.csv").open() as f: rows=list(csv.DictReader(f))
    assert len(rows)==162 and len({(r["subject"],r["seed"],r["model"]) for r in rows})==162
    metrics=("R2","Q","pearson","mu_R2","mu_Q","mu_pearson","beta_R2","beta_Q","beta_pearson","shuffle_R2","shuffle_Q")
    subs=[]
    for model in MODELS:
      for sub in range(1,10):
        rr=[r for r in rows if r["model"]==model and int(r["subject"])==sub]
        assert {int(r["seed"]) for r in rr}=={666,667,668}
        subs.append(dict(model=model,subject=sub,**{k:float(np.mean([float(r[k]) for r in rr])) for k in metrics}))
    def write(name,data):
        require_report_output(OUT/name)
        with (OUT/name).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    write("folds.csv",rows); write("subjects.csv",subs)
    seedrows=[]
    for model in MODELS:
      for seed in (666,667,668):
        rr=[r for r in rows if r["model"]==model and int(r["seed"])==seed]
        assert len(rr)==9
        seedrows.append(dict(model=model,seed=seed,**{k:float(np.mean([float(r[k]) for r in rr])) for k in metrics}))
    write("seeds.csv",seedrows)
    resources=[]
    for model in MODELS:
        rr=[r for r in rows if r["model"]==model]
        dims=[int(r["feature_dim"]) for r in rr]
        resources.append(dict(model=model,feature_dim_min=min(dims),feature_dim_max=max(dims),
                              probe_seconds_sum=sum(float(r["probe_seconds"]) for r in rr),
                              probe_seconds_mean=float(np.mean([float(r["probe_seconds"]) for r in rr]))))
    write("resources.csv",resources)
    summary=[dict(model=m,**{k:float(np.mean([r[k] for r in subs if r["model"]==m])) for k in metrics}) for m in MODELS]
    write("summary.csv",summary)
    pairs=[]; pair_subjects=[]
    for a in MODELS[:3]:
      for b in MODELS[3:]:
        for k in ("R2","Q"):
            d=np.array([next(r[k] for r in subs if r["model"]==a and r["subject"]==s)-next(r[k] for r in subs if r["model"]==b and r["subject"]==s) for s in range(1,10)])
            for subject,value in enumerate(d,1):
                pair_subjects.append(dict(teacher=a,student=b,metric=k,subject=subject,difference=float(value)))
            delta=d.mean(); half=t.ppf(.975,8)*d.std(ddof=1)/3
            pairs.append(dict(teacher=a,student=b,metric=k,difference=delta,ci_low=delta-half,ci_high=delta+half,
                              wins=int(np.sum(d>0)),ties=int(np.sum(d==0)),losses=int(np.sum(d<0))))
    write("pairs.csv",pairs); write("pair_subjects.csv",pair_subjects)
    lines=["# MI-001 CSP 恢复探针","", "9名被试，3种子，6模型，共162折。同一0train会话按种子分层切分，每折43条训练、101条留出。先被试内平均种子，再等权平均被试。外测仅固定诊断，无调参。","",
           "|模型|R²|Q|Pearson|μ R²|β R²|μ Q|β Q|错配R²|错配Q|","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in summary:
        lines.append("|"+r["model"]+"|"+"|".join(f"{r[k]:.4f}" for k in ("R2","Q","pearson","mu_R2","beta_R2","mu_Q","beta_Q","shuffle_R2","shuffle_Q"))+"|")
    lines+=["","## 维数与耗时","","|模型|特征维数范围|探针总秒数|每折平均秒数|","|---|---:|---:|---:|"]
    for r in resources:
        lines.append(f"|{r['model']}|{r['feature_dim_min']}–{r['feature_dim_max']}|{r['probe_seconds_sum']:.2f}|{r['probe_seconds_mean']:.2f}|")
    lines+=["","探针耗时包括特征读取、岭拟合、评分、50次错配和预测写入。共享CSP滤波拟合耗时按折记在folds.csv，不跨模型重复计入。逐人结果见subjects.csv，各种子结果见seeds.csv。"]
    lines+=["","## 师生差值","", "|大模型|小模型|指标|差值|95%配对区间|胜/平/负|","|---|---|---|---:|---|---|"]
    for r in pairs:
        lines.append(f"|{r['teacher']}|{r['student']}|{r['metric']}|{r['difference']:.4f}|[{r['ci_low']:.4f}, {r['ci_high']:.4f}]|{r['wins']}/{r['ties']}/{r['losses']}|")
    lines+=["","R²使用逐维测试均值作计分基线，合并8维平方误差。Q使用同类测试对差分计分，测试标签仅用于分组。Pearson为逐维相关均值。区间为9名被试的配对t区间。","",
            "各频带分别用训练试次协方差除以迹，按类别平均并向单位阵收缩0.1。广义特征值两端各取2个，目标为投影自然对数方差。四阶Butterworth双向带通逐试次处理，μ 8–13 Hz，β 13–30 Hz。训练目标逐维标准化，分类前冻结特征训练中心化并按样本RMS范数归一，岭系数1，截距不惩罚。50次训练标签类内目标错配保留类别结构。","",
            "原始预测、目标、文件哈希及错配明细位于外部 probe 目录。此诊断衡量线性可读性，不能证明分类因果机制。"]
    (OUT/"report.md").write_text("\n".join(lines)+"\n")
    require_report_output(OUT/"coverage.json")
    (OUT/"coverage.json").write_text(json.dumps(dict(subjects=list(range(1,10)),seeds=[666,667,668],models=MODELS,folds=len(rows),expected=162,scope="43 train / 101 fixed outer diagnostic",external=str(ROOT/"probe"),source_provenance=str(ROOT/"probe/provenance.json")),indent=2)+"\n")

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("mode",choices=("check","run","report")); args=ap.parse_args()
    {"check":check,"run":run,"report":report}[args.mode]()
