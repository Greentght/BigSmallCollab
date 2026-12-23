"""Isolated source-cloud / target-only edge SFKD, chronological session halves."""
from __future__ import annotations
import os
for _k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS',
           'BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','TORCH_NUM_THREADS',
           'TORCH_NUM_INTEROP_THREADS','BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[_k] = '1'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import argparse
import copy
import csv
import fcntl
import hashlib
import itertools
import json
from pathlib import Path
import random
import subprocess
import sys
import time
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch.nn import functional as F
from scipy.stats import t as student_t
import config
from models import get_adapter
from experiments.storage import (DATA_CACHE_ROOT, RESULTS_ROOT, REPORTS_ROOT,
                                 require_external_output, require_report_output)
from collab.sfkd_deft import (DeftAdapter, UnlabeledAdapt, chronological_split,
    fit_inductive_ea, apply_inductive_ea, center_logits, deft_losses, train_student)

EXPERIMENT = 'sfkd_target_split_v1'
ARTIFACTS = RESULTS_ROOT / 'loso' / EXPERIMENT
CACHE = DATA_CACHE_ROOT / EXPERIMENT
REPORT = REPORTS_ROOT / EXPERIMENT
FROZEN = DATA_CACHE_ROOT / 'frozen_fm_audit_v1'
REFERENCE = RESULTS_ROOT / 'loso' / 'identity_collab_stage1_v1'
DATASETS = ('BNCI2014001','BNCI2014004')
TEACHERS = ('mirepnet_inductive_ea','cbramod_vanilla','cbramod_deft')
STUDENTS = ('ifnet','eegnet','adfcnn')
SEEDS = (666,667,668)
METRICS = ('accuracy','balanced_accuracy')
DEFT_WEIGHTS = dict(cls=1., tvar=.1, scon=.1, rec=1.)
PROTOCOL = dict(seeds=list(SEEDS), adapt='first_N//2_canonical_numeric_run_event_order',
    eval='remaining_trials_final_epoch_only', source_subjects=8,
    target_labels_used_for_training=0, student_source_trials=0,
    student_epochs=100, temperature=2., kl_direction='student||detached_teacher',
    deft_weights=DEFT_WEIGHTS, deft_margin=.1, deft_contrast_temperature=.1,
    deft_hidden=32, deft_refinement_steps=1, gradient_clip_student=1.,
    cpu_threads=1, num_workers=0, deterministic=True,
    drift_center='transductive_eval_mean_to_adapt_mean_affine_head',
    ce_center_fallback='subtract_adapt_logit_mean_when_source_train_logits_absent')


def cpu_budget():
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)


def sha_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024), b''): h.update(b)
    return h.hexdigest()


def array_hash(a):
    a=np.ascontiguousarray(a)
    if a.dtype.hasobject: raise ValueError('object identity forbidden')
    h=hashlib.sha256(str((a.dtype,a.shape)).encode()); h.update(a.tobytes())
    return h.hexdigest()


def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()


def read_json(p): return json.loads(Path(p).read_text())


def atomic_json(p,x):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+f'.{os.getpid()}.tmp')
    t.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n'); t.replace(p)


def npz(p,**a):
    p=require_external_output(p); p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.stem+f'.{os.getpid()}.tmp.npz')
    np.savez_compressed(t,**a); t.replace(p)


def load_npz(p):
    with np.load(p,allow_pickle=False) as a: return {k:a[k] for k in a.files}


def implementation():
    paths=[Path(__file__),ROOT/'collab/sfkd_deft.py',ROOT/'docs/sfkd_target_split_v1.md',
           ROOT/'config.py',ROOT/'data/loso_source.py',ROOT/'data/preproc.py',ROOT/'data/channels.py',
           ROOT/'models/base.py',ROOT/'models/__init__.py',ROOT/'experiments/storage.py',
           ROOT/'diagnostics/frozen_fm_identity_audit.py']
    for name in ('mirepnet','cbramod')+STUDENTS:
        paths+=sorted((ROOT/'models'/name).glob('*.py'))
        paths+=[ROOT/'configs/models'/f'{name}.yaml']
    paths += [ROOT/'configs/datasets'/f'{d}.yaml' for d in DATASETS]
    return {str(p.relative_to(ROOT)):sha_file(p) for p in paths}


def product(p, identity, build):
    p=Path(p); m=p.with_suffix('.json')
    if p.exists() or m.exists():
        if not p.exists() or not m.exists(): raise RuntimeError(f'partial cache: {p}')
        saved=read_json(m)
        if saved['identity']!=identity or saved['sha256']!=sha_file(p):
            raise RuntimeError(f'cache identity/checksum mismatch: {p}')
        return saved
    npz(p,**build()); out=dict(identity=identity,sha256=sha_file(p))
    atomic_json(m,out); return out


def checked_product(p):
    m=read_json(Path(p).with_suffix('.json'))
    if sha_file(p)!=m['sha256']: raise RuntimeError(f'changed cache: {p}')
    return load_npz(p),m


def source_verified(dataset):
    from data.loso_source import load_dataset_subjects
    from experiments.loso.run_identity_collab_stage1 import validate_alignment
    expected=Path('/data1/llx')/dataset/'wide_fre_band'
    if Path(config.load_loso_dataset_config(dataset)['source_directory']).resolve()!=expected:
        raise ValueError('canonical broadband source required')
    s=load_dataset_subjects(dataset,list(range(9)))
    if s.x.shape!=(1296 if dataset==DATASETS[0] else 1400,22 if dataset==DATASETS[0] else 3,1000):
        raise ValueError('wrong broadband dimensions')
    manifests={}
    for variant in ('cbramod_global_mean','cbramod_spatial_preserve'):
        folder=FROZEN/dataset/variant; m=read_json(folder/'manifest.json')
        if sha_file(folder/'features.npz')!=m['features_file_sha256']:
            raise ValueError('Stage 0 feature checksum mismatch')
        validate_alignment(s,load_npz(folder/'features.npz'),m,variant)
        manifests[variant]=dict(manifest_sha256=sha_file(folder/'manifest.json'),
                               features_sha256=m['features_file_sha256'])
    identity=dict(dataset=dataset,source_manifest_sha256=s.source_manifest_sha256,
        source_array_sha256=array_hash(s.x), y_sha256=array_hash(s.y),
        subjects_sha256=array_hash(s.subjects),trial_uid_sha256=array_hash(s.trial_uid),
        sample_uid_sha256=array_hash(s.sample_uid),frozen=manifests)
    for u in range(9): chronological_split(s.trial_uid[s.subjects==u])
    return s,identity


def student_config(d,n):
    from experiments.loso.run_identity_collab_stage1 import resolved_config
    return resolved_config(d,n)


def teacher_config(d,n):
    model='mirepnet' if n==TEACHERS[0] else 'cbramod'
    c=config.load_model_config(model,d,'loso')
    c.update(in_channels=22 if d==DATASETS[0] else 3,dataset_name=d,
             pretrain=str(Path(config.weight_path(model)).resolve()))
    if Path('/data1/llx/pre_weight') not in Path(c['pretrain']).parents:
        raise ValueError('only official canonical pretrained weights')
    if model=='mirepnet':
        state=torch.load(c['pretrain'],map_location='cpu',weights_only=False)
        c.update(epochs=10,lr=.001,weight_decay=1e-6,batch_size=8,optimizer='adam',
                 emb_size=int(state['embedding.projection.0.weight'].shape[0]),skip_preprocess=True,
                 test_ea_policy='fit_adapt_only_apply_same_matrix_to_adapt_and_eval')
    else:
        c.update(epochs=50,lr=.0001,weight_decay=.05,batch_size=64,optimizer='adamw',
                 skip_preprocess=False,l_freq=.3,h_freq=75.,notch_freq=60.,target_fs=200,
                 apply_EA=False,warmup_epochs=0,min_lr=0.,lr_schedule='epoch_cosine',
                 schedule_update='epoch_end')
    if n=='cbramod_deft':
        c.update(lr=.001,weight_decay=.01,backbone_frozen=True,hidden=32,
                 loss_weights=DEFT_WEIGHTS,label_smoothing=0.,dropout=0.)
    return c


def metric(y,z):
    y=np.asarray(y); p=np.asarray(z).argmax(-1)
    return dict(accuracy=float(100*np.mean(y==p)),balanced_accuracy=float(100*np.mean([
        np.mean(p[y==c]==c) for c in np.unique(y)])))


def complete(folder,identity=None):
    folder=Path(folder); p=folder/'result.json'
    if not p.exists():
        if (folder/'predictions.npz').exists(): raise RuntimeError(f'partial completion: {folder}')
        return None
    r=read_json(p)
    if identity is not None and r['identity']!=identity:
        raise RuntimeError(f'completed identity mismatch, refusing retraining: {folder}')
    if sha_file(folder/'predictions.npz')!=r['predictions_sha256']:
        raise RuntimeError(f'corrupt completed predictions: {folder}')
    return r


def save_record(folder,identity,arrays,metrics,**extra):
    npz(folder/'predictions.npz',**arrays)
    r=dict(identity=identity,metrics=metrics,predictions_sha256=sha_file(folder/'predictions.npz'),**extra)
    atomic_json(folder/'result.json',r); return r


def verify_ce(d,n,u,seed,s,source_identity):
    folder=REFERENCE/d/n/f'subject_{u}'/f'seed_{seed}'/'ce_matched'
    r=read_json(folder/'result.json'); ident=r['identity']
    for f,h in r['files_sha256'].items():
        if sha_file(folder/f)!=h: raise ValueError(f'CE completion checksum mismatch: {folder/f}')
    if any(ident.get(k)!=v for k,v in dict(dataset=d,student=n,held_out=u,seed=seed,
                    trained_condition='ce_matched',smoke=False).items()):
        raise ValueError('wrong CE identity')
    if ident['protocol']['epochs']!=100 or r['evaluation_epoch']!=100:
        raise ValueError('not final-epoch native CE')
    if ident['resolved_config']!=student_config(d,n): raise ValueError('CE native recipe mismatch')
    for key in ('source_manifest_sha256','source_array_sha256','y_sha256','subjects_sha256','trial_uid_sha256'):
        if ident['source'][key]!=source_identity[key]: raise ValueError(f'CE source {key} mismatch')
    idx=np.flatnonzero(s.subjects==u)
    if (ident['test_indices_sha256']!=array_hash(idx) or
        ident['train_indices_sha256']!=array_hash(np.flatnonzero(s.subjects!=u))):
        raise ValueError('CE fold split mismatch')
    a=load_npz(folder/'predictions.npz')
    for k,actual in [('y',s.y[idx]),('trial_uid',s.trial_uid[idx]),('subjects',s.subjects[idx]),('sample_uid',s.sample_uid[idx])]:
        if not np.array_equal(a[k],actual): raise ValueError(f'CE exact {k} mismatch')
    z=a['logits_ce_matched']
    if z.shape!=(1,len(idx),2) or not np.isfinite(z).all(): raise ValueError('CE logits shape')
    if not np.array_equal(a['prediction_ce_matched'],z.argmax(-1)): raise ValueError('CE prediction mismatch')
    ia,ie=chronological_split(a['trial_uid'])
    mu=None
    if 'source_train_logit_mean' in a: mu=a['source_train_logit_mean']
    elif 'logits_train' in a: mu=a['logits_train'].mean(0)
    zc=center_logits(z[0,ie],z[0,ia],mu)
    evidence=dict(path=str(folder),record_sha256=sha_file(folder/'result.json'),
                  predictions_sha256=r['files_sha256']['predictions.npz'],
                  center_policy='source_mean_restored' if mu is not None else 'subtract_adapt_mean_no_source_logits')
    return dict(y=a['y'][ie],trial_uid=a['trial_uid'][ie],logits_raw=z[0,ie],
                logits_adapt_centered=zc),evidence


def prepare(datasets):
    """Cloud/coordinator preprocessing. Never called from an edge student job."""
    from data.preproc import bandpass
    all_provenance={}
    for d in datasets:
        s,ident=source_verified(d); folder=CACHE/d
        prov=dict(source=ident,splits={},pretrained={})
        for name in ('mirepnet','cbramod'):
            p=Path(config.weight_path(name)).resolve()
            if Path('/data1/llx/pre_weight') not in p.parents: raise ValueError('noncanonical weight')
            prov['pretrained'][name]=dict(path=str(p),sha256=sha_file(p))
        c=teacher_config(d,'cbramod_vanilla')
        product(folder/'cloud_cbramod.npz',dict(source=ident,config=c),lambda:dict(
            x=get_adapter('cbramod',**c).preprocess(s.x).numpy(),subjects=s.subjects,
            y=s.y,trial_uid=s.trial_uid))
        for u in range(9):
            idx=np.flatnonzero(s.subjects==u); ia,ie=chronological_split(s.trial_uid[idx])
            prov['splits'][str(u)]=dict(n_adapt=len(ia),n_eval=len(ie),
                adapt_class_counts=np.bincount(s.y[idx[ia]],minlength=2).tolist(),
                eval_class_counts=np.bincount(s.y[idx[ie]],minlength=2).tolist(),
                adapt_uid_sha256=array_hash(s.trial_uid[idx[ia]]),eval_uid_sha256=array_hash(s.trial_uid[idx[ie]]))
            uid_opaque=np.array([hashlib.sha256(v.encode()).hexdigest() for v in s.trial_uid[idx[ia]]])
            product(folder/f'subject_{u}'/'evaluation.npz',dict(source=ident,held_out=u),lambda:dict(
                y=s.y[idx[ie]],trial_uid=s.trial_uid[idx[ie]],adapt_trial_uid=s.trial_uid[idx[ia]]))
            for n in STUDENTS:
                cfg=student_config(d,n)
                # Per-trial native transforms, target subject only, no source fit.
                def preproc():
                    if n=='ifnet': return get_adapter(n,**cfg).preprocess(s.x[idx]).numpy()
                    return bandpass(s.x[idx].astype(np.float64),250,8.,32.).astype(np.float32)
                # Build once per target/model; adapt/eval stored separately.
                pa=folder/f'subject_{u}'/f'{n}_adapt.npz'
                pe=folder/f'subject_{u}'/f'{n}_eval.npz'
                if not pa.exists() and not pe.exists():
                    x=preproc()
                else: x=None
                base=dict(source=ident,held_out=u,config=cfg)
                product(pa,dict(**base,split='adapt_unlabeled'),lambda:dict(
                    x=x[ia],subjects=s.subjects[idx[ia]],opaque_uid=uid_opaque))
                product(pe,dict(**base,split='eval'),lambda:dict(x=x[ie]))
                for seed in SEEDS:
                    arrays,evidence=verify_ce(d,n,u,seed,s,ident)
                    identity=dict(dataset=d,student=n,held_out=u,seed=seed,role='reference',
                                  teacher='source_exposed',source=ident,evidence=evidence)
                    out=ARTIFACTS/'references'/d/n/f'subject_{u}'/f'seed_{seed}'
                    if not complete(out,identity):
                        save_record(out,identity,arrays,{
                            'source_exposed_loso_raw':metric(arrays['y'],arrays['logits_raw']),
                            'source_exposed_loso_adapt_centered':metric(arrays['y'],arrays['logits_adapt_centered'])})
        pp=folder/'verified_source.json'
        if pp.exists() and read_json(pp)!=prov: raise ValueError('verified source changed')
        atomic_json(pp,prov); all_provenance[d]=prov
        print(f'VERIFIED {d}: {len(s.y)} trials; all 81 CE records; splits={prov["splits"]}',flush=True)
    return all_provenance


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.default_generator.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed(seed)


def state_hash(model):
    return digest({k:array_hash(v.detach().cpu().numpy()) for k,v in model.state_dict().items()})


@torch.no_grad()
def predict(model,x,bs,student=False):
    initial=copy.deepcopy(model.state_dict()); model.eval(); features=[]; logits=[]
    for batch in x.split(bs):
        h,z=model(batch,return_features=True) if student else model(batch)
        # ADFCNN emits LogSoftmax. Recover its exact affine head before centering.
        if student and hasattr(model,'time_out'):
            z=F.linear(h,model.classifier[0].weight.flatten(1),model.classifier[0].bias)
        features.append(h.detach().cpu()); logits.append(z.detach().cpu())
    model.load_state_dict(initial)
    return torch.cat(features).numpy(),torch.cat(logits).numpy()


def run_identity(job,plan):
    d,t,u,seed,n=job
    c=student_config(d,n) if n else teacher_config(d,t)
    return dict(experiment=EXPERIMENT,role='student' if n else 'teacher',dataset=d,
        teacher=t,student=n,held_out=u,seed=seed,smoke=plan['smoke'],
        epochs=2 if plan['smoke'] else (100 if n else c['epochs']),resolved_config=c,
        protocol=PROTOCOL,implementation_sha256=plan['implementation_sha256'],
        source=read_json(CACHE/d/'verified_source.json'))


def job_folder(base,job):
    d,t,u,s,n=job
    return base/('students' if n else 'teachers')/d/t/(n or 'cloud')/f'subject_{u}'/f'seed_{s}'


def tokens(d):
    from diagnostics.frozen_fm_identity_audit import build_frozen,model_state_hash
    prov=read_json(CACHE/d/'verified_source.json')
    identity=dict(source=prov,implementation_sha256=implementation(),extraction='official_frozen_eval_backbone_seed666')
    p=CACHE/d/'frozen_tokens.npz'
    def build():
        cloud,_=checked_product(CACHE/d/'cloud_cbramod.npz')
        adapter,model,evidence=build_frozen('cbramod',d,cloud['x'].shape[1],torch.device('cuda:0'))
        before=model_state_hash(model); result=[]
        with torch.no_grad():
            for x in torch.from_numpy(cloud['x']).split(16): result.append(model.backbone(x.cuda()).cpu().numpy())
        z=np.concatenate(result)
        if z.shape!=(len(cloud['x']),cloud['x'].shape[1],4,200) or not np.isfinite(z).all():
            raise ValueError('invalid frozen tokens')
        after=model_state_hash(model)
        if before!=after: raise ValueError('frozen state changed')
        errors={}
        for variant,pool in [('cbramod_global_mean',z.mean((1,2))),('cbramod_spatial_preserve',z.mean(2).reshape(len(z),-1))]:
            old=load_npz(FROZEN/d/variant/'features.npz')['features']
            errors[variant]=float(np.max(np.abs(pool-old)))
            if not np.allclose(pool,old,atol=3e-5,rtol=3e-5): raise ValueError(f'Stage 0 token readout mismatch: {errors}')
        atomic_json(CACHE/d/'token_evidence.json',dict(state_before=before,state_after=after,
                    official=evidence,pool_max_absolute_error=errors))
        return dict(z=z,subjects=cloud['subjects'],y=cloud['y'],trial_uid=cloud['trial_uid'])
    product(p,identity,build)


def train_teacher(job,plan,resource):
    d,t,u,seed,_=job; base=Path(plan['base']); folder=job_folder(base,job)
    identity=run_identity(job,plan)
    if complete(folder,identity): return
    c=identity['resolved_config']; prov=identity['source']; start=time.monotonic()
    seed_all(seed); device=torch.device('cuda:0'); ea_evidence={}
    if t=='cbramod_deft':
        data,m=checked_product(CACHE/d/'frozen_tokens.npz'); x=data['z']
        if m['identity']['source']!=prov: raise ValueError('token source identity changed')
        model=DeftAdapter(x.shape[1]).to(device)
    elif t=='cbramod_vanilla':
        data,m=checked_product(CACHE/d/'cloud_cbramod.npz'); x=data['x']
        if m['identity']['source']!=prov['source']: raise ValueError('cloud source changed')
        model=get_adapter('cbramod',device=device,**c).build(2)
    else:
        from data.preproc import bandpass
        from data.loso_source import load_dataset_subjects
        s=load_dataset_subjects(d,list(range(9)))
        if array_hash(s.x)!=prov['source']['source_array_sha256']: raise ValueError('MI source changed')
        data=dict(subjects=s.subjects,y=s.y,trial_uid=s.trial_uid)
        x=bandpass(s.x.astype(np.float64),250,8.,30.).astype(np.float32)
        adapter=get_adapter('mirepnet',device=device,**c)
        target=np.flatnonzero(s.subjects==u); ia,_=chronological_split(s.trial_uid[target])
        matrices={}
        for v in range(9):
            idx=np.flatnonzero(s.subjects==v)
            fit=idx[ia] if v==u else idx
            r=fit_inductive_ea(x[fit]); matrices[str(v)]=r
            x[idx]=apply_inductive_ea(x[idx],r)
        x=adapter._pad(x,adapter._template,adapter._src_channels[d]).astype(np.float32)
        ea_evidence=dict(fit='source_subject_all_trials_target_adapt_only',
            matrix_sha256={v:array_hash(r) for v,r in matrices.items()},
            target_matrix=matrices[str(u)].tolist(),adapt_count=len(ia))
        model=adapter.build(2)
        official=torch.load(c['pretrain'],map_location='cpu',weights_only=False)
        bad=[k for k,v in model.state_dict().items() if k.startswith(('embedding.','transformer.'))
             and (k not in official or not torch.equal(v.cpu(),official[k]))]
        if bad: raise ValueError(f'incomplete official MI encoder: {bad[:5]}')
    train=np.flatnonzero(data['subjects']!=u); target=np.flatnonzero(data['subjects']==u)
    ia,ie=chronological_split(data['trial_uid'][target])
    if len(np.unique(data['subjects'][train]))!=8: raise ValueError('source LOSO violation')
    xt=torch.from_numpy(x[train]).to(device); y=torch.as_tensor(data['y'][train],device=device)
    subjects=torch.as_tensor(data['subjects'][train],device=device)
    optclass=torch.optim.Adam if t==TEACHERS[0] else torch.optim.AdamW
    opt=optclass(model.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=identity['epochs'],eta_min=c.get('min_lr',0.))
    shuffle=torch.Generator().manual_seed(seed); history=[]
    for epoch in range(identity['epochs']):
        model.train(); total={k:0. for k in DEFT_WEIGHTS}
        for idx in torch.randperm(len(train),generator=shuffle).split(c['batch_size']):
            idx=idx.to(device); opt.zero_grad(set_to_none=True)
            if t=='cbramod_deft':
                losses=deft_losses(model,xt[idx],y[idx],subjects[idx])
                loss=sum(DEFT_WEIGHTS[k]*v for k,v in losses.items())
            else:
                loss=F.cross_entropy(model(xt[idx])[1],y[idx],label_smoothing=c.get('label_smoothing',0.))
                losses=dict(cls=loss)
            if not torch.isfinite(loss): raise ValueError('nonfinite teacher loss')
            loss.backward(); opt.step()
            for k,v in losses.items(): total[k]+=float(v.detach())*len(idx)
        schedule.step(); history.append(dict(epoch=epoch+1,**{k:v/len(train) for k,v in total.items()}))
        if epoch==0 or (epoch+1)%10==0: print(f'TEACHER {d}/{t}/u{u}/seed{seed} epoch={epoch+1}',flush=True)
    _,zs=predict(model,xt,c['batch_size'])
    _,za=predict(model,torch.from_numpy(x[target[ia]]).to(device),c['batch_size'])
    # Target eval enters a forward only here, after the final source epoch.
    _,ze=predict(model,torch.from_numpy(x[target[ie]]).to(device),c['batch_size'])
    mu=zs.mean(0); zc=center_logits(ze,za,mu); ztr=center_logits(ze,ze,mu)
    arrays=dict(source_train_logit_mean=mu,logits_adapt=za,logits_eval=ze,
        teacher_adapt_centered=zc,teacher_eval_centered=ztr,
        adapt_uid_opaque=np.array([hashlib.sha256(v.encode()).hexdigest() for v in data['trial_uid'][target[ia]]]),
        trial_uid=data['trial_uid'][target[ie]],y=data['y'][target[ie]])
    # An edge-only target file deliberately contains neither target labels nor eval logits.
    product(folder/'adapt_targets.npz',dict(run_identity_sha256=digest(identity)),lambda:dict(
        logits_adapt=za,source_train_logit_mean=mu,opaque_uid=arrays['adapt_uid_opaque']))
    save_record(folder,identity,arrays,dict(teacher_raw=metric(arrays['y'],ze),
        teacher_adapt_centered=metric(arrays['y'],zc),teacher_eval_centered=metric(arrays['y'],ztr)),
        history=history,ea=ea_evidence,wall_seconds=time.monotonic()-start,resource=resource,
        parameters=sum(p.numel() for p in model.parameters()),evaluation_epoch=identity['epochs'],
        target_offset=(za.mean(0)-mu).tolist(),heavy_checkpoints_written=0)
    print(f'DONE teacher {job} seconds={time.monotonic()-start:.1f}',flush=True)


def train_edge(job,plan,resource):
    d,t,u,seed,n=job; base=Path(plan['base']); family=job_folder(base,job)
    identity=run_identity(job,plan); c=identity['resolved_config']
    source=identity['source']; cache=CACHE/d/f'subject_{u}'
    # This process does not call source_verified/prepare/load_dataset_subjects.
    a,am=checked_product(cache/f'{n}_adapt.npz')
    if am['identity']['source']!=source['source']: raise ValueError('edge input source identity changed')
    cloud=job_folder(base,[d,t,u,seed,None])
    teacher_record=read_json(cloud/'result.json')
    if teacher_record['identity']!=run_identity([d,t,u,seed,None],plan): raise ValueError('wrong teacher')
    target,tm=checked_product(cloud/'adapt_targets.npz')
    if tm['identity']['run_identity_sha256']!=digest(teacher_record['identity']): raise ValueError('teacher target identity mismatch')
    if not np.array_equal(target['opaque_uid'],a['opaque_uid']): raise ValueError('adapt target UIDs mismatch')
    anchor=None
    for mode in ('sfkd_raw_teacher','sfkd_centered_teacher'):
        run=dict(**identity,mode=mode,input_sha256=am['sha256'],target_sha256=tm['sha256'])
        folder=family/mode; previous=complete(folder,run)
        if previous:
            if anchor is None: anchor=previous['randomness']
            elif anchor!=previous['randomness']: raise ValueError('retained paired RNG mismatch')
            continue
        seed_all(seed); model=get_adapter(n,device='cuda:0',**c).build(2)
        initial=state_hash(model); xa=torch.from_numpy(a['x']).cuda()
        adapt=UnlabeledAdapt(xa,a['subjects'],a['opaque_uid'],u)
        z=target['logits_adapt']
        if mode=='sfkd_centered_teacher': z=center_logits(z,z,target['source_train_logit_mean'])
        start=time.monotonic()
        history,rng=train_student(model,adapt,torch.from_numpy(z).cuda(),epochs=run['epochs'],
            batch_size=c['batch_size'],lr=c['lr'],weight_decay=c['weight_decay'],seed=seed)
        randomness=dict(initial_state_sha256=initial,epochs=rng)
        if anchor is None: anchor=randomness
        elif anchor!=randomness: raise ValueError('raw/centered initialization/shuffle/dropout RNG diverged')
        # Eval inputs and labels are first opened after terminal optimization.
        e,em=checked_product(cache/f'{n}_eval.npz'); labels,lm=checked_product(cache/'evaluation.npz')
        if em['identity']['source']!=source['source'] or lm['identity']['source']!=source['source']:
            raise ValueError('eval source identity mismatch')
        _,za=predict(model,xa,c['batch_size'],student=True)
        _,ze=predict(model,torch.from_numpy(e['x']).cuda(),c['batch_size'],student=True)
        drift=center_logits(ze,ze,za.mean(0))
        save_record(folder,run,dict(y=labels['y'],trial_uid=labels['trial_uid'],logits_eval=ze,
            logits_eval_drift_centered=drift,logits_adapt=za),
            dict(eval_raw=metric(labels['y'],ze),eval_drift_centered=metric(labels['y'],drift)),
            history=history,randomness=randomness,wall_seconds=time.monotonic()-start,resource=resource,
            parameters=sum(p.numel() for p in model.parameters()),evaluation_epoch=run['epochs'],
            privacy_boundary=dict(source_raw_trials_loaded=0,target_training_labels_loaded=0,
                eval_inputs_opened_after_final_epoch=True,opaque_adapt_ids=True),heavy_checkpoints_written=0)
        print(f'DONE student {job}/{mode} seconds={time.monotonic()-start:.1f}',flush=True)
        del model,xa
        torch.cuda.empty_cache()


def paired_summary(values):
    v=np.asarray(values,dtype=float)
    if v.shape!=(9,) or not np.isfinite(v).all(): raise ValueError('nine complete paired subjects required')
    mean=float(v.mean()); half=float(student_t.ppf(.975,8)*v.std(ddof=1)/3)
    # Confusion-count metrics are rational numbers. Subtracting their float
    # representations can turn an exact seed-averaged zero into +/-1e-15 pp.
    # This tolerance is far below any attainable score increment in these data;
    # leave the mean/CI unchanged and classify signs with arithmetic tolerance.
    zero=np.abs(v)<=1e-10
    return dict(delta=mean,ci95_low=mean-half,ci95_high=mean+half,
                pos=int(((v>0)&~zero).sum()),zero=int(zero.sum()),neg=int(((v<0)&~zero).sum()))


def aggregate(scores):
    expected={(u,s) for u in range(9) for s in SEEDS}
    if set(scores)!=expected: return None
    # Explicitly equal subjects within each seed, then equal seeds.
    return {m:float(np.mean([np.mean([scores[u,s][m] for u in range(9)]) for s in SEEDS])) for m in METRICS}


def export_reports(base=ARTIFACTS,report=REPORT,print_table=True):
    base=Path(base); report=Path(report)
    groups={}; per=[]; complete_counts=dict(teacher=0,student=0,reference=0)
    for tree in ('teachers','students','references'):
        # CE references are shared by smoke/full; never relabel smoke predictions.
        root=ARTIFACTS/'references' if tree=='references' else base/tree
        for p in sorted(root.glob('**/result.json')):
            r=complete(p.parent); i=r['identity']; role=i['role']
            if role!='reference' and i['smoke']!=(base!=ARTIFACTS): raise ValueError('mixed smoke/full record')
            complete_counts[role]+=1
            a=load_npz(p.parent/'predictions.npz')
            # Recalculate metrics from retained trial-level final predictions.
            keys=({'teacher_raw':'logits_eval','teacher_adapt_centered':'teacher_adapt_centered',
                   'teacher_eval_centered':'teacher_eval_centered'} if role=='teacher' else
                  {'eval_raw':'logits_eval','eval_drift_centered':'logits_eval_drift_centered'} if role=='student' else
                  {'source_exposed_loso_raw':'logits_raw','source_exposed_loso_adapt_centered':'logits_adapt_centered'})
            for ev,key in keys.items():
                m=metric(a['y'],a[key])
                if any(abs(m[k]-r['metrics'][ev][k])>1e-9 for k in METRICS): raise ValueError('retained metric mismatch')
                group=(i['dataset'],role,i['teacher'],i['student'] or '',i.get('mode',''),ev)
                scores=groups.setdefault(group,{})
                pair=i['held_out'],i['seed']
                if pair in scores: raise ValueError(f'duplicate fold {group}/{pair}')
                scores[pair]=m
                per.append(dict(dataset=i['dataset'],role=role,teacher=i['teacher'],student=i['student'] or '',
                    mode=i.get('mode',''),evaluation=ev,subject=i['held_out'],seed=i['seed'],**m,
                    n_eval=len(a['y']),trial_uid_sha256=array_hash(a['trial_uid']),
                    wall_seconds=r.get('wall_seconds',''),source_record=str(p),record_sha256=sha_file(p),
                    center_policy=i.get('evidence',{}).get('center_policy','')))
    rows=[]
    for g,scores in sorted(groups.items()):
        avg=aggregate(scores)
        rows.append(dict(zip(('dataset','role','teacher','student','mode','evaluation'),g),
            folds=len(scores),expected_folds=27,complete=avg is not None,
            **(avg or {m:None for m in METRICS})))
    contrasts=[]
    def compare(label,g1,g0):
        s1,s0=groups.get(g1,{}),groups.get(g0,{})
        if aggregate(s1) is None or aggregate(s0) is None:
            return
        result=dict(contrast=label,dataset=g1[0],teacher=g1[2],student=g1[3],
                    mode=g1[4],evaluation=g1[5],reference_teacher=g0[2],
                    reference_mode=g0[4],reference_evaluation=g0[5],subjects=9,seeds=list(SEEDS))
        for m in METRICS:
            delta=[np.mean([s1[u,s][m]-s0[u,s][m] for s in SEEDS]) for u in range(9)]
            result[m]=paired_summary(delta)
        contrasts.append(result)
    for d,t,n in itertools.product(DATASETS,TEACHERS,STUDENTS):
        for ev in ('eval_raw','eval_drift_centered'):
            centered=(d,'student',t,n,'sfkd_centered_teacher',ev)
            compare('sfkd_centered_teacher - sfkd_raw_teacher',centered,
                    (d,'student',t,n,'sfkd_raw_teacher',ev))
            compare('sfkd_centered_teacher - source_exposed_loso_raw',centered,
                    (d,'reference','source_exposed',n,'','source_exposed_loso_raw'))
        for mode in ('sfkd_raw_teacher','sfkd_centered_teacher'):
            compare('student_drift_centered - student_raw',
                (d,'student',t,n,mode,'eval_drift_centered'),(d,'student',t,n,mode,'eval_raw'))
    for d in DATASETS:
        for ev in ('teacher_raw','teacher_adapt_centered','teacher_eval_centered'):
            compare('cbramod_deft - cbramod_vanilla',
                (d,'teacher','cbramod_deft','','',ev),(d,'teacher','cbramod_vanilla','','',ev))
        for n,mode,ev in itertools.product(STUDENTS,('sfkd_raw_teacher','sfkd_centered_teacher'),('eval_raw','eval_drift_centered')):
            compare('cbramod_deft - cbramod_vanilla',
                (d,'student','cbramod_deft',n,mode,ev),(d,'student','cbramod_vanilla',n,mode,ev))
    def write_csv(name,data,fields):
        p=require_report_output(report/name); p.parent.mkdir(parents=True,exist_ok=True)
        tmp=p.with_name(p.name+f'.{os.getpid()}.tmp')
        with tmp.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
            for row in data:
                w.writerow({k:(f'{row[k]:.6f}' if isinstance(row.get(k),float) else row.get(k)) for k in fields})
        tmp.replace(p)
    # Paired columns are also flattened into CSV summaries, not only JSON.
    summary_rows=[]
    for row in rows:
        out=dict(row)
        matching=[x for x in contrasts if all(x[k]==row[k] for k in ('dataset','teacher','student','mode','evaluation'))]
        for c in matching:
            prefix={'sfkd_centered_teacher - sfkd_raw_teacher':'vs_raw_teacher',
                    'sfkd_centered_teacher - source_exposed_loso_raw':'vs_source_exposed_ce',
                    'student_drift_centered - student_raw':'drift_vs_raw',
                    'cbramod_deft - cbramod_vanilla':'deft_vs_vanilla'}[c['contrast']]
            for m in METRICS:
                for k,v in c[m].items(): out[f'{prefix}_{m}_{k}']=v
        summary_rows.append(out)
    basefields=['dataset','role','teacher','student','mode','evaluation','folds','expected_folds','complete',*METRICS]
    extra=sorted({k for r in summary_rows for k in r}-set(basefields))
    write_csv('teacher_summary.csv',[r for r in summary_rows if r['role']=='teacher'],basefields+extra)
    write_csv('student_summary.csv',[r for r in summary_rows if r['role']!='teacher'],basefields+extra)
    perfields=['dataset','role','teacher','student','mode','evaluation','subject','seed',*METRICS,
               'n_eval','trial_uid_sha256','wall_seconds','center_policy','source_record','record_sha256']
    write_csv('per_subject.csv',per,perfields)
    expected=dict(teacher=162,student=972,reference=162)
    summary=dict(experiment=EXPERIMENT,smoke=base!=ARTIFACTS,completed=complete_counts,expected=expected,
        full_complete=base==ARTIFACTS and complete_counts==expected,protocol=PROTOCOL,summary=rows,paired=contrasts,
        report_implementation_sha256=implementation(),zero_count_tolerance_percentage_points=1e-10,
        training_plan_sha256=sha_file(base/'executed_plan.json') if (base/'executed_plan.json').exists() else None,
        aggregation='equal_subjects_within_seed_then_equal_666_667_668_seeds',
        paired_inference='seed_average_within_subject_then_Student_t_df8_unadjusted_95CI',
        metric_units='Accuracy (%) and Balanced Accuracy (%); deltas percentage points',
        caveats=['DEFT frozen backbone vs vanilla fine-tuned: performance contrast, not causal module evidence',
                 'Eval drift centering and teacher eval centering are transductive references',
                 'No target training labels; chronological class balance may drift',
                 'Logical source isolation; no formal differential privacy or pretraining overlap guarantee'],
        sources={d:read_json(CACHE/d/'verified_source.json') for d in DATASETS if (CACHE/d/'verified_source.json').exists()})
    atomic_json(require_report_output(report/'summary.json'),summary)
    if print_table:
        for role,title in [('teacher','Teacher'),('student','Student'),('reference','Source-exposed CE')]:
            print(f'\n{title}: Accuracy (%) / Balanced Accuracy (%)',flush=True)
            print(f'{"dataset":14} {"teacher":23} {"student":7} {"mode":23} {"evaluation":36} {"folds":6} {"Acc":>8} {"BA":>8}')
            for r in rows:
                if r['role']!=role: continue
                acc='pending' if r['accuracy'] is None else f'{r["accuracy"]:.2f}'
                ba='pending' if r['balanced_accuracy'] is None else f'{r["balanced_accuracy"]:.2f}'
                print(f'{r["dataset"]:14} {r["teacher"]:23} {r["student"]:7} {r["mode"]:23} {r["evaluation"]:36} {r["folds"]:>2}/27 {acc:>8} {ba:>8}')
        print(f'\nCompleted {complete_counts}; full_complete={summary["full_complete"]}; report={report}',flush=True)
    return summary


def gpu_snapshot():
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,utilization.gpu,memory.free',
                                  '--format=csv,noheader,nounits'],text=True)
    processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid',
                                       '--format=csv,noheader,nounits'],text=True)
    busy={line.split(',')[0].strip() for line in processes.splitlines() if ',' in line}
    return {int(a[0]):dict(uuid=a[1].strip(),utilization=int(a[2]),free_mib=int(a[3]),
            compute_process_present=a[1].strip() in busy)
            for a in (line.split(',') for line in rows.strip().splitlines())}


def idle(s):
    return s['utilization']==0 and s['free_mib']>=8192 and not s['compute_process_present']


def worker(args):
    if args.gpu not in (0,1,2,3) or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(args.gpu):
        raise ValueError('exactly one of physical GPUs 0,1,2,3 required')
    if os.getpriority(os.PRIO_PROCESS,0)<10: raise ValueError('nice >=10 required')
    if gpu_snapshot()[args.gpu]['free_mib']<8192: raise ValueError('8GiB guard')
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1: raise ValueError('one visible CUDA device required')
    torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True; torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    dispatch=read_json(args.job); plan=read_json(dispatch['plan'])
    if implementation()!=plan['implementation_sha256']: raise ValueError('implementation changed after plan freeze')
    resource=dict(physical_gpu=args.gpu,cpu_threads=1,num_workers=0,nice=os.getpriority(os.PRIO_PROCESS,0),
                  pid=os.getpid(),snapshot=gpu_snapshot()[args.gpu],software=dict(python=sys.version,torch=torch.__version__,numpy=np.__version__))
    if dispatch['role']=='tokens': tokens(dispatch['dataset'])
    elif dispatch['job'][-1] is None: train_teacher(dispatch['job'],plan,resource)
    else: train_edge(dispatch['job'],plan,resource)


def dispatch_stage(jobs,plan_path,args,label):
    """One fresh process per cloud/edge job. Never reuse cloud memory on the edge."""
    plan=read_json(plan_path); base=Path(plan['base']); pending=list(jobs); running={}; counter=0
    last_report=0; last_wait=0
    try:
        while pending or running:
            if implementation()!=plan['implementation_sha256']: raise ValueError('implementation changed during run')
            for gpu,(process,log,job) in list(running.items()):
                code=process.poll()
                if code is None: continue
                log.close(); del running[gpu]
                if code: raise RuntimeError(f'{label} worker failed ({code}), GPU {gpu}; log={log.name}')
            snapshots=gpu_snapshot()
            for gpu in args.gpus:
                if not pending or len(running)>=args.workers: break
                if gpu in running or not idle(snapshots[gpu]): continue
                item=pending.pop(0)
                jobfile=base/'dispatch'/f'{label}_{counter}.json'; counter+=1
                atomic_json(jobfile,dict(plan=str(plan_path),**item))
                logfile=jobfile.with_suffix('.log'); log=logfile.open('a',buffering=1)
                cmd=['nice','-n','10',sys.executable,'-B','-m','experiments.loso.run_sfkd_target_split',
                     '--phase','worker','--gpu',str(gpu),'--job',str(jobfile)]
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1')
                process=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                atomic_json(jobfile.with_suffix('.resource.json'),dict(pid=process.pid,uid=os.getuid(),gpu=gpu,
                            snapshot=snapshots[gpu],command=cmd))
                running[gpu]=(process,log,item)
                print(f'DISPATCH {label} GPU={gpu} pid={process.pid} {item} log={logfile}',flush=True)
            if time.monotonic()-last_report>60:
                report=REPORT/'smoke_2epoch' if plan['smoke'] else REPORT
                summary=export_reports(base,report,False)
                print(f'PROGRESS {label}: pending={len(pending)} running={len(running)} completed={summary["completed"]}',flush=True)
                last_report=time.monotonic()
            if pending and not running and time.monotonic()-last_wait>30:
                print(f'WAIT for idle GPUs 0–3: {snapshots}',flush=True); last_wait=time.monotonic()
            time.sleep(3)
    finally:
        # Own Popen children only; verify ownership before managing processes.
        for process,log,_ in running.values():
            try:
                if process.poll() is None and Path(f'/proc/{process.pid}').stat().st_uid==os.getuid():
                    process.terminate(); process.wait(timeout=30)
            finally: log.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=('prepare','smoke','run','report','worker'),default='run')
    parser.add_argument('--gpus',nargs='+',type=int,default=[0,1,2,3])
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--gpu',type=int); parser.add_argument('--job')
    args=parser.parse_args(); cpu_budget()
    if args.phase=='worker': worker(args); return
    if args.phase=='report': export_reports(); return
    if not 1<=args.workers<=4 or len(set(args.gpus))!=len(args.gpus) or not set(args.gpus)<={0,1,2,3}:
        raise ValueError('only GPUs 0–3, at most four workers')
    require_external_output(ARTIFACTS).mkdir(parents=True,exist_ok=True)
    with (ARTIFACTS/'coordinator.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prepare(DATASETS)
        if args.phase=='prepare': export_reports(); return
        smoke=args.phase=='smoke'; base=ARTIFACTS/'smoke_2epoch' if smoke else ARTIFACTS
        plan=dict(experiment=EXPERIMENT,smoke=smoke,base=str(base),protocol=PROTOCOL,
                  implementation_sha256=implementation(),gpus=args.gpus,workers=args.workers)
        planpath=base/'executed_plan.json'
        if planpath.exists() and read_json(planpath)!=plan: raise ValueError('frozen plan changed')
        atomic_json(planpath,plan)
        tokenjobs=[dict(role='tokens',dataset=d) for d in DATASETS]
        dispatch_stage(tokenjobs,planpath,args,'tokens')
        teachers=[[d,t,u,s,None] for d,u,s,t in itertools.product(DATASETS,range(9),SEEDS,TEACHERS)]
        if smoke: teachers=[[DATASETS[0],t,0,SEEDS[0],None] for t in TEACHERS]
        # Completed records must validate before skipping; never retrain corrupt completion.
        todo=[dict(role='train',job=j) for j in teachers if not complete(job_folder(base,j),run_identity(j,plan))]
        dispatch_stage(todo,planpath,args,'teachers')
        students=[j[:-1]+[n] for j in teachers for n in STUDENTS]
        todo=[]
        for j in students:
            identity=run_identity(j,plan); f=job_folder(base,j)
            if not all(complete(f/m) for m in ('sfkd_raw_teacher','sfkd_centered_teacher')):
                todo.append(dict(role='train',job=j))
            else:
                # Worker validates full identities, target and input checksums on resume too.
                a,am=checked_product(CACHE/j[0]/f'subject_{j[2]}'/f'{j[4]}_adapt.npz')
                _,tm=checked_product(job_folder(base,j[:-1]+[None])/'adapt_targets.npz')
                for m in ('sfkd_raw_teacher','sfkd_centered_teacher'):
                    complete(f/m,dict(**identity,mode=m,input_sha256=am['sha256'],target_sha256=tm['sha256']))
        dispatch_stage(todo,planpath,args,'students')
        summary=export_reports(base,REPORT/'smoke_2epoch' if smoke else REPORT)
        atomic_json(base/'finished.json',dict(completed=summary['completed'],full_complete=summary['full_complete']))


if __name__=='__main__': main()
