"""Full temporal convolution C comparison, frozen historical recipe."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMBA_NUM_THREADS','BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[key]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import argparse,fcntl,math,time
from copy import deepcopy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from experiments.bidir import wcc_mlp_outer_v1 as base
from collab.temporal_cam import temporal_features
from experiments.storage import RESULTS_ROOT,require_external_output
b=base.b; grid=base.grid; f=base.f; check=base.check
ROOT=require_external_output(RESULTS_ROOT/'bidir'/'wcc_fullconv_outer_v1')

def jobs():
    return [(d,s,z) for d in ('Nakanishi2015','BNCI2014001','BNCI2014008')
            for s in range(1,base.old.COUNTS[d]+1) for z in base.old.SEEDS]

def folder(job):
    d,s,z=job
    return ROOT/'runs'/d/f's{s}_seed{z}'

def prepare():
    ref=grid.read(base.ROOT/'manifest.json')
    doc=dict(name='wcc_fullconv_outer_v1',baseline_identity=f.digest(ref),jobs=[list(j) for j in jobs()],
       architecture='independent full temporal Conv1d(D,K,T), groups=1, padding=0; no windows or shared projection',
       kd='whole-logit KL teacher||student, T^2, teacher whole-logit entropy confidence trial weights at T=1',
       alpha={'BNCI2014001':.5,'BNCI2014008':.5,'Nakanishi2015':.5},
       code={str(__file__):f.sha(__file__)},base_code=f.sha(base.__file__))
    ROOT.mkdir(parents=True,exist_ok=True); path=ROOT/'manifest.json'
    if path.exists(): check(grid.read(path)==doc,'manifest drift')
    else: f.write_json(path,doc)
    return doc

def valid(job,identity):
    p=folder(job)
    if not (p/'completion.json').exists(): return False
    check(grid.read(p/'completion.json')=={k:f.sha(p/k) for k in ('evaluation.json','predictions.npz')},'corrupt result')
    r=grid.read(p/'evaluation.json')
    check(r['identity']==identity and r['job']==list(job),'identity drift')
    return True

class FullHead(nn.Module):
    def __init__(self,net,name,k,seed,forward,sample,device):
        super().__init__()
        self.name=name; self.value=None; self.chunks=getattr(net,"chunks",None)
        layer=getattr(net,{'neurogpt':'encoder','eegnet':'pooling3'}[name])
        self.handle=layer.register_forward_hook(self.capture)
        state={k:v.detach().clone() for k,v in net.state_dict().items()}
        mode=net.training
        net.eval()
        with torch.no_grad(): forward(net,sample[:1])
        feat=self.features(1); channels,length=feat.shape[1:]
        net.load_state_dict(state); net.train(mode)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            self.readout=nn.Conv1d(channels,k,kernel_size=length,groups=1,padding=0)
        self.readout.to(device)
    def capture(self,mod,inp,out):
        self.value=out.detach() if self.name=='neurogpt' else out
    def features(self,n):
        v,self.value=self.value,None
        check(v is not None,'missing temporal feature')
        if self.name=="neurogpt":
            check(self.chunks in (1,2) and v.ndim==3 and v.shape[0]==n*self.chunks,"invalid NeuroGPT chunks")
            return v.reshape(n,self.chunks,v.shape[1],v.shape[2]).flatten(1,2).transpose(1,2)
        return temporal_features(v,self.name,n)
    def take(self,n):
        out=self.readout(self.features(n))
        check(out.shape[-1]==1,'full convolution must yield one time position')
        return out.squeeze(-1)
    def close(self): self.handle.remove(); self.value=None

def teacher(job,m,x,split,device,entry,orders,y,k,weight):
    d,s,z=job; cfg=entry['teacher']; mod=entry['module']
    net,forward,rng,train,val,trace=b.build(job,m,x,split,'neurogpt',k,device)
    protocol=m['protocol'] if d in b.mi.DATASETS else x['parameters']
    head=FullHead(net,'neurogpt',k,z+mod['probe_head_seed_offset']+protocol['model_seed_offsets']['neurogpt'],forward,train,device)
    opt=b.optimizer(net,cfg); lr=mod['probe_lr']*max(1.,mod['low_shot_lr_ref_trials']/len(y))
    po=torch.optim.AdamW(head.parameters(),lr=lr,weight_decay=mod['probe_wd']); po.param_groups[0]['base_lr']=lr
    try:
        for ep,order in enumerate(orders):
            net.train()
            for idx in order.split(cfg['batch_size']):
                opt.zero_grad(set_to_none=True)
                with rng.use(len(idx)): native=forward(net,train[idx])
                aux=head.take(len(idx))
                F.cross_entropy(native,y[idx],weight=weight,label_smoothing=cfg['label_smoothing']).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),cfg['clip_grad_norm'],error_if_nonfinite=True); opt.step()
                po.zero_grad(set_to_none=True)
                F.cross_entropy(aux,y[idx],weight=weight).backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),mod['probe_clip'],error_if_nonfinite=True); po.step()
            b.cross.cosine(opt,ep+1,100); b.cross.cosine(po,ep+1,100)
        net.eval(); head.eval().requires_grad_(False)
        with torch.no_grad():
            targets=[]
            for chunk in train.split(cfg['batch_size']):
                forward(net,chunk); targets.append(head.take(len(chunk)))
            targets=torch.cat(targets).detach()
        trace.update(targets_sha=f.array_sha(targets.cpu().numpy()),head_sha=f.state_hash(head.readout))
        return targets,deepcopy(head.readout).requires_grad_(False),trace
    finally: head.close()

def student(job,start,device,entry,orders,y,weight,targets,teacher_head,seed):
    original,forward,original_rng,train,val,trace=start
    net,rng=deepcopy(original),deepcopy(original_rng); cfg=entry['students']['eegnet']; mod=entry['student_modules']['eegnet']
    head=FullHead(net,'eegnet',targets.shape[1],seed,forward,train,device)
    opt=b.optimizer(net,cfg); lr=cfg['lr']*mod['head_lr_mult']*max(1.,mod['low_shot_lr_ref_trials']/len(y))
    opt.add_param_group(dict(params=list(head.parameters()),lr=lr,base_lr=lr))
    clip=list(net.parameters())+list(head.parameters()); initial=f.state_hash(head.readout); then=time.monotonic()
    try:
        for ep,order in enumerate(orders):
            net.train(); lam=b.wcc.effective_kd_weight(ep+1,mod['kd_weight'],mod['warmup_epochs'],mod['ramp_epochs']) if hasattr(b.wcc,'effective_kd_weight') else base.linear.effective_kd_weight(ep+1,mod['kd_weight'],mod['warmup_epochs'],mod['ramp_epochs'])
            for idx in order.split(cfg['batch_size']):
                opt.zero_grad(set_to_none=True)
                with rng.use(len(idx)): native=forward(net,train[idx])
                aux=head.take(len(idx)); t=targets[idx]
                with torch.no_grad():
                    prob=t.softmax(1); entropy=-(prob*prob.clamp_min(1e-12).log()).sum(1)
                    mass=(1-entropy/math.log(t.shape[1])).clamp(0,1)
                    target=(t/mod['temperature']).softmax(1)
                kl=F.kl_div((aux/mod['temperature']).log_softmax(1),target,reduction='none').sum(1)*mod['temperature']**2
                kd=(mass*kl).sum()/(mass.sum()+1e-8)
                loss=F.cross_entropy(native,y[idx],weight=weight,label_smoothing=cfg['label_smoothing'])+F.cross_entropy(aux,y[idx],weight=weight)+lam*kd
                loss.backward(); torch.nn.utils.clip_grad_norm_(clip,cfg['clip_grad_norm'],error_if_nonfinite=True); opt.step()
            b.cross.cosine(opt,ep+1,100)
        torch.cuda.synchronize(device); net.eval(); head.eval(); main=[]; aux=[]
        with torch.no_grad():
            for chunk in val.split(cfg['batch_size']):
                main.append(forward(net,chunk).cpu()); aux.append(head.take(len(chunk)).cpu())
        return torch.cat(main).numpy(),torch.cat(aux).numpy(),dict(initial_head_sha=initial,final_head_sha=f.state_hash(head.readout),
            head_lr=lr,train_seconds=time.monotonic()-then)
    finally: head.close()

def run(job,ctx,device,identity):
    d,s,z=job; m,x,doc=ctx; b.TEACHER='neurogpt'
    torch.backends.cudnn.allow_tf32=False; torch.backends.cuda.matmul.allow_tf32=False
    sp=base.old.outer_split(job,m,x); y=torch.tensor(sp['y_cal'],dtype=torch.long,device=device); k=len(np.unique(sp['y_cal']))
    w=b.erp.class_weights(sp['y_cal'],k,d=='BNCI2014008'); weight=None if w is None else torch.tensor(w,dtype=torch.float,device=device)
    protocol=m['protocol'] if d in b.mi.DATASETS else x['parameters']; gen=torch.Generator().manual_seed(z+protocol['shuffle_seed_offset'])
    orders=[torch.randperm(len(y),generator=gen).to(device) for _ in range(100)]
    entry=deepcopy(doc['entries'][d]['neurogpt']); refjob=('neurogpt',d,s,z)
    check(grid.valid(refjob,f.digest(doc)),'missing linear baseline')
    ref=grid.read(grid.folder(refjob)/'evaluation.json')
    check(ref['train']==sp['train'] and ref['val']==sp['val'],'split drift')
    check(ref['orders_sha']==f.array_sha(torch.stack(orders).cpu().numpy()),'order drift')
    check(ref['class_weights']==(None if w is None else w.tolist()),'class weight drift')
    with np.load(grid.folder(refjob)/'predictions.npz',allow_pickle=False) as a:
        check(a['uids'].tolist()==sp['val'] and np.array_equal(a['y'],sp['y_test']),'baseline labels drift')
        linear_main=a['eegnet_main'].copy(); linear_aux=a['eegnet_aux'].copy(); ce=a['eegnet_ce'].copy()
    targets,th,tt=teacher(job,m,x,sp,device,entry,orders,y,k,weight)
    check(tt['initial_model_sha256']==ref['teacher']['initial_model_sha256'],'teacher init drift')
    start=b.build(job,m,x,sp,'eegnet',k,device)
    check(start[-1]==ref['students']['eegnet']['initial'],'student init drift')
    seed=z+protocol['model_seed_offsets']['eegnet']+entry['student_modules']['eegnet']['head_seed_offset']
    main,aux,st=student(job,start,device,entry,orders,y,weight,targets,th,seed)
    check(np.isfinite(main).all() and np.isfinite(aux).all(),'nonfinite output')
    alpha=.5
    p=folder(job); p.mkdir(parents=True,exist_ok=True); tmp=p/'predictions.tmp.npz'
    np.savez_compressed(tmp,main=main,aux=aux,linear_main=linear_main,linear_aux=linear_aux,student_ce=ce,
                        y=sp['y_test'],uids=np.asarray(sp['val'],dtype=str))
    tmp.replace(p/'predictions.npz')
    f.write_json(p/'evaluation.json',dict(identity=identity,job=list(job),alpha=alpha,source=sp['source'],train=sp['train'],val=sp['val'],
        teacher=tt,student_initial=start[-1],student_trace=st,orders_sha=ref['orders_sha'],class_weights=ref['class_weights'],
        baseline=str(grid.folder(refjob)),baseline_completion_sha=f.sha(grid.folder(refjob)/'completion.json')))
    f.write_json(p/'completion.json',{k:f.sha(p/k) for k in ('evaluation.json','predictions.npz')})

def worker(gpu,idx):
    identity=f.digest(prepare()); ctx=base.context(); device=b.wcc._setup_device(gpu); torch.empty(1,device=device)
    job=jobs()[idx]; p=folder(job); p.mkdir(parents=True,exist_ok=True)
    with (p/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not valid(job,identity):
            print('start',job,flush=True); run(job,ctx,device,identity); check(valid(job,identity),'missing completion'); print('done',job,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--gpu',type=int,required=True); ap.add_argument('--worker',type=int,required=True); ap.add_argument('--folder',required=True)
    a=ap.parse_args(); check(a.folder==str(ROOT),'invalid folder'); worker(a.gpu,a.worker)
