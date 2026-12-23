"""Three-fold OOF calibrated gates for frozen C-MLP outer predictions."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMBA_NUM_THREADS','BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[k]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import argparse, fcntl, time
from copy import deepcopy
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from sklearn.model_selection import StratifiedKFold
from experiments.bidir import wcc_mlp_outer_v1 as mlp
from experiments.storage import RESULTS_ROOT, require_external_output

ROOT=require_external_output(RESULTS_ROOT/'bidir'/'wcc_mlp_gate_outer_v1')
b=mlp.b; grid=mlp.grid; linear=mlp.linear; f=mlp.f; check=mlp.check
EPS=1e-12

def features(main,aux):
    def calc(z):
        z=np.asarray(z,dtype=np.float64); order=np.sort(z,axis=1)
        lp=z-logsumexp(z,axis=1,keepdims=True); p=np.exp(lp)
        return order[:,-1]-order[:,-2],-np.sum(p*lp,axis=1)/np.log(z.shape[1]),p
    m,h,p=calc(main); a,j,q=calc(aux)
    mix=(p+q)*.5
    js=.5*np.sum(p*(np.log(np.maximum(p,EPS))-np.log(np.maximum(mix,EPS)))+q*(np.log(np.maximum(q,EPS))-np.log(np.maximum(mix,EPS))),axis=1)
    return np.column_stack((m,a,h,j,js))

def gate_fit(main,aux,y):
    main=np.asarray(main,dtype=np.float64); aux=np.asarray(aux,dtype=np.float64); y=np.asarray(y,dtype=int)
    sm=float(main.std()); sa=float(aux.std()); check(sm>EPS and sa>EPS,'degenerate OOF scale')
    scale=sm/sa; aux=aux*scale
    raw=features(main,aux); mu=raw.mean(0); sd=raw.std(0); sd=np.where(sd>EPS,sd,1.)
    X=np.column_stack((np.ones(len(y)),(raw-mu)/sd))
    counts=np.bincount(y,minlength=main.shape[1]); check(np.all(counts>0),'missing OOF class')
    weights=1./(len(counts)*counts[y]); delta=aux-main
    def objective(theta):
        a=expit(X@theta); logits=main+a[:,None]*delta
        lp=logits-logsumexp(logits,axis=1,keepdims=True); prob=np.exp(lp)
        loss=-np.dot(weights,lp[np.arange(len(y)),y])+.005*np.dot(theta[1:],theta[1:])
        d=(np.sum(prob*delta,axis=1)-delta[np.arange(len(y)),y])*a*(1-a)*weights
        grad=X.T@d; grad[1:]+=.01*theta[1:]
        return float(loss),grad
    fit=minimize(objective,np.zeros(6),jac=True,method='L-BFGS-B',bounds=[(-8,8)]+[(None,None)]*5)
    check(fit.success and np.isfinite(fit.x).all(),'gate optimization failed: '+str(fit.message))
    return dict(scale=scale,main_std=sm,aux_std=sa,feature_mean=mu.tolist(),feature_std=sd.tolist(),
                theta=fit.x.tolist(),objective=float(fit.fun),iterations=int(fit.nit))

def gate_apply(main,aux,fit):
    main=np.asarray(main,dtype=np.float64); aux=np.asarray(aux,dtype=np.float64)*fit['scale']
    x=(features(main,aux)-fit['feature_mean'])/fit['feature_std']
    theta=np.asarray(fit['theta']); a=expit(theta[0]+x@theta[1:])
    return (1-a[:,None])*main+a[:,None]*aux,a

def jobs(): return mlp.jobs()
def folder(job):
    d,s,z=job
    return ROOT/'runs'/d/f's{s}_seed{z}'

def prepare():
    base=grid.read(mlp.ROOT/'manifest.json')
    doc=dict(name='wcc_mlp_gate_outer_v1',baseline_identity=f.digest(base),baseline=str(mlp.ROOT),
        jobs=[list(j) for j in jobs()],folds=3,split='StratifiedKFold(shuffle=True,random_state=seed)',
        features=['main_margin','scaled_aux_margin','main_entropy','scaled_aux_entropy','JS_T1'],
        scale='OOF global std(main)/std(aux), float64 ddof=0',penalty=.005,
        alpha=base['alpha'],gate='class-balanced CE; L-BFGS-B, zero init, intercept [-8,8], slopes L2',
        code={str(__file__):f.sha(__file__)},mlp_code=f.sha(mlp.__file__))
    ROOT.mkdir(parents=True,exist_ok=True); path=ROOT/'manifest.json'
    if path.exists(): check(grid.read(path)==doc,'gate manifest drift')
    else: f.write_json(path,doc)
    return doc

def valid(job,identity):
    p=folder(job)
    if not (p/'completion.json').exists(): return False
    check(grid.read(p/'completion.json')=={k:f.sha(p/k) for k in ('evaluation.json','predictions.npz')},'corrupt gate completion')
    r=grid.read(p/'evaluation.json'); check(r['identity']==identity and r['job']==list(job),'gate identity drift')
    return True

def fold_valid(p,identity,job,fold,train_idx,hold_idx):
    if not (p/'completion.json').exists(): return False
    check(grid.read(p/'completion.json')=={k:f.sha(p/k) for k in ('evaluation.json','predictions.npz')},'corrupt fold')
    r=grid.read(p/'evaluation.json')
    check(r['identity']==identity and r['job']==list(job) and r['fold']==fold and r['train_idx']==train_idx.tolist() and r['hold_idx']==hold_idx.tolist(),'fold identity drift')
    return True

def run(job,ctx,device,identity):
    d,s,z=job; m,x,doc=ctx; b.TEACHER='neurogpt'
    torch.backends.cudnn.allow_tf32=False; torch.backends.cuda.matmul.allow_tf32=False
    source=mlp.old.outer_split(job,m,x)
    raw=source['x_cal_raw']; labels=np.asarray(source['y_cal']); uids=np.asarray(source['train'],dtype=str)
    entry=deepcopy(doc['entries'][d]['neurogpt']); k=len(np.unique(labels))
    protocol=m['protocol'] if d in b.mi.DATASETS else x['parameters']
    oof_main=np.empty((len(labels),k),np.float32); oof_aux=np.empty_like(oof_main)
    seen=np.zeros(len(labels),int); folds=[]; out=folder(job); out.mkdir(parents=True,exist_ok=True)
    for fold,(tr,ho) in enumerate(StratifiedKFold(3,shuffle=True,random_state=z).split(np.zeros(len(labels)),labels)):
        check(not set(tr)&set(ho) and len(np.unique(labels[tr]))==k and len(np.unique(labels[ho]))==k,'invalid stratification')
        fp=out/'folds'/str(fold); fp.mkdir(parents=True,exist_ok=True)
        if not fold_valid(fp,identity,job,fold,tr,ho):
            split=dict(x_cal_raw=raw[tr],x_test_raw=raw[ho],y_cal=labels[tr],train=uids[tr].tolist(),val=uids[ho].tolist())
            y=torch.tensor(labels[tr],dtype=torch.long,device=device)
            w=b.erp.class_weights(labels[tr],k,d=='BNCI2014008')
            weight=None if w is None else torch.tensor(w,dtype=torch.float,device=device)
            gen=torch.Generator().manual_seed(z+protocol['shuffle_seed_offset'])
            orders=[torch.randperm(len(tr),generator=gen).to(device) for _ in range(100)]
            oldagg=linear.Aggregate
            try:
                linear.Aggregate=mlp.MLPAggregate
                targets,_,agg,tt=linear.teacher(job,m,x,split,device,entry,orders,y,k,weight)
                cfg=deepcopy(entry); cfg['student']=entry['students']['eegnet']; cfg['module']=entry['student_modules']['eegnet']
                start=b.build(job,m,x,split,'eegnet',k,device)
                hs=z+protocol['model_seed_offsets']['eegnet']+cfg['module']['head_seed_offset']
                pred,st=grid.post('eegnet',cfg,start,device,hs,orders,y,weight,targets,agg)
            finally: linear.Aggregate=oldagg
            tmp=fp/'predictions.tmp.npz'
            np.savez_compressed(tmp,main=pred['main'].numpy(),aux=pred['aux'].numpy(),y=labels[ho],uids=uids[ho])
            tmp.replace(fp/'predictions.npz')
            f.write_json(fp/'evaluation.json',dict(identity=identity,job=list(job),fold=fold,train_idx=tr.tolist(),hold_idx=ho.tolist(),
                train_uid_sha=f.digest(uids[tr].tolist()),hold_uid_sha=f.digest(uids[ho].tolist()),teacher=tt,
                student_initial=start[-1],student_trace=st,class_weights=None if w is None else w.tolist(),
                orders_sha=f.array_sha(torch.stack(orders).cpu().numpy())))
            f.write_json(fp/'completion.json',{n:f.sha(fp/n) for n in ('evaluation.json','predictions.npz')})
        check(fold_valid(fp,identity,job,fold,tr,ho),'missing fold')
        with np.load(fp/'predictions.npz',allow_pickle=False) as a:
            check(np.array_equal(a['uids'],uids[ho]) and np.array_equal(a['y'],labels[ho]),'OOF alignment')
            oof_main[ho]=a['main']; oof_aux[ho]=a['aux']
        seen[ho]+=1; folds.append(f.sha(fp/'completion.json'))
    check(np.all(seen==1),'OOF coverage')
    fit=gate_fit(oof_main,oof_aux,labels)
    # Outer labels and logits are accessed only after the OOF gate is frozen.
    bp=mlp.folder(job); base_id=f.digest(grid.read(mlp.ROOT/'manifest.json'))
    check(mlp.valid(job,base_id),'missing frozen MLP baseline')
    with np.load(bp/'predictions.npz',allow_pickle=False) as a:
        main=a['main'].copy(); aux=a['aux'].copy(); ytest=a['y'].copy(); testuids=a['uids'].copy()
    check(testuids.tolist()==source['val'] and not set(testuids)&set(uids),'outer UID mismatch')
    alpha=doc['alpha'][d]; fused,gate=gate_apply(main,aux,fit)
    tmp=out/'predictions.tmp.npz'
    np.savez_compressed(tmp,main=main,aux=aux,y=ytest,uids=testuids,gate=gate,OOF_main=oof_main,OOF_aux=oof_aux,OOF_y=labels,OOF_uids=uids,
        A=main.argmax(1),B=((1-alpha)*main+alpha*aux).argmax(1),
        C=((1-alpha)*main.astype(np.float64)+alpha*fit['scale']*aux.astype(np.float64)).argmax(1),D=fused.argmax(1))
    tmp.replace(out/'predictions.npz')
    f.write_json(out/'evaluation.json',dict(identity=identity,job=list(job),alpha=alpha,fit=fit,fold_completion_sha=folds,
        baseline_completion_sha=f.sha(bp/'completion.json'),cal_uid_sha=f.digest(uids.tolist()),test_uid_sha=f.digest(testuids.tolist())))
    f.write_json(out/'completion.json',{n:f.sha(out/n) for n in ('evaluation.json','predictions.npz')})

def worker(gpu,indices):
    manifest=prepare(); identity=f.digest(manifest); ctx=mlp.context()
    device=b.wcc._setup_device(gpu); torch.empty(1,device=device)
    for i in indices:
        job=jobs()[i]; p=folder(job); p.mkdir(parents=True,exist_ok=True)
        with (p/'run.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not valid(job,identity):
                print('start',job,flush=True); run(job,ctx,device,identity)
                check(valid(job,identity),'missing result'); print('done',job,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--gpu',type=int,required=True); ap.add_argument('--worker',type=int,nargs='+',required=True)
    ap.add_argument('--folder',required=True); a=ap.parse_args(); check(a.folder==str(ROOT),'invalid folder'); worker(a.gpu,a.worker)
