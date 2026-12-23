"""Frozen teacher audit and native CE-replay student distillation worker."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS',
    'BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_THREAD_LIMIT','NUMEXPR_MAX_THREADS','BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[_key]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'

import argparse
import fcntl
import math
import random
import time
from pathlib import Path
import numpy as np
from scipy.special import softmax
import torch
from torch.nn import functional as F
from collab.physio_head_kd import (PhysioHead,fold_physio_head,freeze_teacher,distillation_loss,
    student_objective,effective_kd_weight,gradient_probe,ensemble_scores)
from collab.all45_nocam_vs_kd import classifier
from diagnostics import physio_head_kd_lib as lib
from diagnostics import physio_projection_lib as physiological
from diagnostics.physio_projection_audit import infer_features_and_logits
from experiments.bidir import physio_head_kd_protocol as p
from experiments.bidir import fixed_fewshot as f
from experiments.bidir.ce_rng_replay import build as build_ce_replay


def save(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    torch.save(value,tmp);tmp.replace(path)


def source_and_split(frozen,dataset,subject,seed):
    source,split,cal,test=f.data_for(dataset,subject,seed,frozen['protocol'])
    ref=p.reference(frozen,'ifnet',dataset,subject,seed)['identity']
    if (source.source_manifest_sha256!=ref['source_manifest_sha256'] or
        f.uid_hash(cal)!=ref['train_uid_sha256'] or f.uid_hash(test)!=ref['test_uid_sha256']):
        raise ValueError('Broadband source/ordered split differs from frozen CE')
    return source,split,cal,test


def stats(z,y):
    out=lib.scores(z,y)
    out['one_hot_collapse_fraction']=float((softmax(z,axis=1).max(1)>.999).mean())
    return out


def teacher_summary(audit,y,ytest,primitive_test,dataset):
    rows=[];phys=audit['phys']
    anchor=lib.logits(audit['full']['physio_only_riem'],'test')
    for name,item in audit['full'].items():
        za,zb=lib.logits(item,'train'),lib.logits(item,'test')
        nuisance_prediction=lib.ridge(phys['nuisance_train'],za,phys['nuisance_test'])[1]
        centered=zb-zb.mean(1,keepdims=True)
        corr=[abs(physiological._safe_corr_1d(centered[:,c],phys['nuisance_test'][:,j]))
              for c in range(zb.shape[1]) for j in range(phys['nuisance_test'].shape[1])]
        haufe=physiological.compute_haufe_analysis(primitive_test['power'],primitive_test['periodic'],
            zb,ytest,anchor,primitive_test['timedyn'][:,-5:-1].mean(1),dataset=dataset)
        rows.append(dict(variant=name,test=stats(zb,ytest),insample=stats(za,y),
            oof=stats(audit['oof_logits'][name],y),
            nuisance_r2=physiological.multi_r2_mean(zb,nuisance_prediction),
            nuisance_max_abs_correlation=float(max(corr)),
            haufe_cos_mubeta=haufe['cos_vs_gt_mubeta'],riem_within_correlation=haufe['r_within_riem'],
            selection_form1=audit['choices']['form1']==name,selection_form2=audit['choices']['form2']==name))
    return rows


def reset_random(model,seed,device):
    before=f.state_hash(model)
    with f.initialization_rng(seed,device),torch.no_grad():
        for module in model.modules():
            if callable(getattr(module,'reset_parameters',None)):
                module.reset_parameters()
            else:
                for parameter in module.parameters(recurse=False):
                    if parameter.ndim>=2:torch.nn.init.normal_(parameter,std=.02)
                    else:parameter.zero_()
    if before==f.state_hash(model):raise ValueError('Random-init control did not change weights')


def step_a(frozen,dataset,subject,seed,device,out):
    if p.completed(out):return
    started=time.monotonic()
    source,split,cal_uids,test_uids=source_and_split(frozen,dataset,subject,seed)
    y=np.asarray(split['y_cal'],dtype=np.int64);yt=np.asarray(split['y_test'],dtype=np.int64)
    primitive=lib.primitives(split['x_cal_raw'],dataset)
    test_primitive=lib.primitives(split['x_test_raw'],dataset)
    splits=lib.folds(y,seed)
    identity=dict(dataset=dataset,subject=subject,seed=seed,source_manifest_sha256=source.source_manifest_sha256,
        train_uid_sha256=f.uid_hash(cal_uids),test_uid_sha256=f.uid_hash(test_uids),
        protocol=frozen['protocol'],frozen_sha256=f.digest(frozen),teacher_training=False,
        cpu_threads=1,interop_threads=1,dataloader_workers=0,effective_nice=os.getpriority(os.PRIO_PROCESS,0),
        physiological_frames='fold-local bases, deterministic block order and PCA signs; rotations can vary',
        oof_folds=[dict(train=a.tolist(),held_out=b.tolist()) for a,b in splits])
    f.write_json(out/'identity.json',identity)
    rows=[];teacher_records={}
    for teacher in p.TEACHERS:
        cache=out/(teacher+'_targets.pt');summary=out/(teacher+'_summary.json')
        if cache.exists() and summary.exists():
            old=p.read(summary)
            if old['identity']!=identity or old['targets_sha256']!=f.sha(cache):
                raise ValueError('Existing teacher identity differs')
            rows+=old['rows'];teacher_records[teacher]=old['teacher'];continue
        name=teacher.split('_')[0];block=p.BLOCKS[name]
        ref=p.reference(frozen,name,dataset,subject,seed)
        random.seed(seed);np.random.seed(seed)
        adapter,model,_stream,initial=build_ce_replay(name,dataset,split,int(y.max())+1,seed,device,ref,frozen['protocol'])
        if '_rand_' in teacher:reset_random(model,seed*100+subject*7+(0 if name=='mirepnet' else 1)+9999,device)
        freeze_teacher(model)
        before=f.state_hash(model)
        x,xt,preprocessing=f.prepare_input(name,dataset,split,adapter)
        xa=infer_features_and_logits(adapter,model,name,x,device,capture_blocks=(block,))[f'block_{block}_flat']
        xb=infer_features_and_logits(adapter,model,name,xt,device,capture_blocks=(block,))[f'block_{block}_flat']
        if f.state_hash(model)!=before or any(v.requires_grad or v.grad is not None for v in model.parameters()):
            raise ValueError('Strictly frozen teacher changed parameters/buffers')
        teacher_record=dict(architecture=name,block=block+1,random_init='_rand_' in teacher,
            frozen_parameter_sha256=before,parameter_immutability=True,initialization=initial,
            preprocessing=preprocessing,feature_dim=xa.shape[1],teacher_optimizer=False)
        del model,adapter,x,xt
        torch.cuda.empty_cache()
        print(f'StepA {dataset} s{subject} seed{seed} {teacher}: frozen features {xa.shape}; nested audit',flush=True)
        audit=lib.audit_heads(xa,y,xb,primitive,test_primitive,seed,splits=splits)
        current=[dict(teacher=teacher,**r) for r in teacher_summary(audit,y,yt,test_primitive,dataset)]
        # Full uncompressed TS matrices are fit-time intermediates. Retain the
        # compact physiological coordinates and teacher targets needed by B
        # and the independent report reader, without duplicating large inputs.
        retained=dict(audit,phys={k:v for k,v in audit['phys'].items()
            if k not in ('riem_full_train','riem_full_test')})
        save(cache,dict(identity=identity,teacher=teacher_record,audit=retained))
        f.write_json(summary,dict(identity=identity,teacher=teacher_record,rows=current,targets_sha256=f.sha(cache)))
        rows+=current;teacher_records[teacher]=teacher_record
        del xa,xb,audit,retained
        print(f'StepA completed {teacher} elapsed={time.monotonic()-started:.1f}s',flush=True)
    f.write_json(out/'evaluation.json',dict(identity=identity,rows=rows,teachers=teacher_records,
        wall_seconds=time.monotonic()-started))
    np.savez_compressed(out/'trials.npz',train_uids=np.asarray(cal_uids,dtype=str),test_uids=np.asarray(test_uids,dtype=str),
                        y_train=y,y_test=yt)
    p.complete(out,['identity.json','evaluation.json','trials.npz']+
               [name+suffix for name in p.TEACHERS for suffix in ('_targets.pt','_summary.json')])
    lib.clear_caches()


def pad_columns(rep,width=7):
    if rep.shape[-1]>width:raise ValueError('Too many physiological columns')
    return np.pad(rep,((0,0),(0,0),(0,width-rep.shape[-1])))


def targets_for(audit,arm):
    if arm=='physio_only_form1_folded':
        item=audit['full']['physio_only_form1_ens']
        return 'form1',audit['factor_oof'],None,item['pi'],None,None
    if arm=='frozen_fm_only_folded':
        # The residual task column is the SAME pure h_T -> y Ridge, with a
        # scale fitted from inner OOF scores in the outer training fold. It is
        # independent of every physiological column. Match this calibration
        # instead of giving this control much smaller, unscaled KD gradients.
        rep=audit['oof_representations']['form1_proj_plus_res'][:,:,-1:]
        return 'form1',rep,None,np.ones(1),None,None
    form='form1' if arm.startswith('form1') else 'form2'
    item=audit['full'][audit['choices'][form]]
    if 'insample' in arm:
        rep=item['rep_train'];z=lib.logits(item,'train')
    else:
        shape=(len(audit['factor_oof']),)+((audit['factor_oof'].shape[1],7) if form=='form1' else item['rep_train'].shape[1:])
        rep=np.empty(shape);z=np.empty((len(rep),audit['factor_oof'].shape[1]))
        for fold in audit['selected_oof'][form]:
            rep[fold['rows']]=pad_columns(fold['representation']) if form=='form1' else fold['representation']
            z[fold['rows']]=fold['logits']
    if form=='form1':
        pi=np.pad(item['pi'],(0,7-len(item['pi'])))
        return form,pad_columns(rep),z,pi,None,None
    return form,rep,z,None,item['readout_weight'],item['readout_bias']


def bottleneck_coordinates(audit):
    """Train-only affine reparameterization; physical targets/loss are unchanged.

    Ridge readouts can contain 1e4 coefficients on denoised coordinates with
    1e-5 variance. Native-LR optimization in those raw parameter units produces
    huge student logits. Scale by training feature std, capped by reciprocal
    readout-column norm, so every conditioned readout column has norm <=1.
    This adds no learned parameter, tuning choice, or inference operation.
    """
    item=audit['full'][audit['choices']['form2']]
    phi=item['rep_train'];v=item['readout_weight']
    scale=np.minimum(np.maximum(phi.std(0),1e-8),1./np.maximum(np.linalg.norm(v,axis=0),1.))
    return dict(feature_scale=scale,feature_offset=phi.mean(0))


def evaluate(model,head,adapter,test,labels,architecture,batch,alpha=.5):
    model.eval();head.eval();head.project_native_norm_()
    folded=fold_physio_head(model,head,alpha)
    params=sum(v.numel() for v in model.parameters())
    extra=sum(v.numel() for v in folded.parameters())-params
    hooks=sum(len(m._forward_hooks)+len(m._forward_pre_hooks)+len(m._backward_hooks) for m in folded.modules())
    if extra or hooks:raise ValueError('Nonzero inference overhead')
    values={name:[] for name in ('main','aux','folded')}
    maxdiff=0.;mismatches=0
    with torch.no_grad():
        for chunk in test.split(batch):
            main=adapter.forward(model,chunk.to(next(model.parameters()).device))[1]
            _rep,aux=head.take(len(chunk))
            expected=ensemble_scores(main,aux,architecture,alpha)
            actual=adapter.forward(folded,chunk.to(next(model.parameters()).device))[1]
            maxdiff=max(maxdiff,float((actual-expected).abs().max()))
            mismatches+=int((actual.argmax(1)!=expected.argmax(1)).sum())
            for name,z in (('main',main),('aux',aux),('folded',actual)):values[name].append(z.cpu().numpy())
    if maxdiff>=1e-4 or mismatches:raise ValueError(f'Folding parity failed: {maxdiff} / {mismatches}')
    values={k:np.concatenate(v) for k,v in values.items()}
    wm=classifier(model,architecture).weight.detach().flatten(1);wa=head.effective()[0].detach()
    cos=float(F.cosine_similarity(wm.flatten()[None],wa.flatten()[None])[0])
    main=values['main']-values['main'].mean(1,keepdims=True)
    aux=values['aux']-values['aux'].mean(1,keepdims=True)
    diagnostics=dict(alpha=alpha,weight_cosine=cos,rms_ratio=float(np.sqrt(np.mean(aux**2))/max(np.sqrt(np.mean(main**2)),1e-12)),
        rms_definition='class-centered test scores; descriptive only',max_fold_logit_diff=maxdiff,
        fold_pred_mismatches=mismatches,extra_parameters=extra,extra_inference_flops=0,hooks=hooks,
        native_parameters=params,folded_parameters=params+extra,
        module_types_preserved=[type(m) for m in model.modules()]==[type(m) for m in folded.modules()])
    head.close()
    del folded
    return {k:stats(z,labels) for k,z in values.items()},values,diagnostics


def train_arm(frozen,pair,dataset,subject,seed,device,split,cal_uids,test_uids,arm,audit,out,parity=False):
    out.mkdir(parents=True,exist_ok=True)
    if p.completed(out):
        doc=p.read(out/'evaluation.json')
        p.verify_student_record(frozen,doc,pair,dataset,subject,seed,arm,parity)
        return doc
    start=time.monotonic();name=pair.split('_')[1]
    ref=p.reference(frozen,name,dataset,subject,seed)
    p.historical.verify_record(ref)
    native=ref['parameters'];entry=frozen['parameters']['entries'][dataset][pair]
    module=dict(entry['arms'][arm])
    if parity:
        module['kd_weight']=0.
        module['alpha']=0. # A disabled KD module returns the native CE model.
    y=np.asarray(split['y_cal'],dtype=np.int64);yt=np.asarray(split['y_test'],dtype=np.int64)
    random.seed(seed);np.random.seed(seed)
    adapter,model,stream,initial=build_ce_replay(name,dataset,split,int(y.max())+1,seed,device,ref,frozen['protocol'])
    x,xt,preprocessing=f.prepare_input(name,dataset,split,adapter)
    form,rep,target_z,pi,v,b=targets_for(audit,arm)
    coordinates=bottleneck_coordinates(audit) if form=='form2' else {}
    before_cpu=torch.get_rng_state().clone();before_cuda=torch.cuda.get_rng_state(device).clone()
    head=PhysioHead(model,name,form,seed=seed+module['head_seed_offset']+frozen['protocol']['model_seed_offsets'][name],
        columns=rep.shape[-1] if form=='form1' else 6,pi=pi,readout_weight=v,readout_bias=b,**coordinates).to(device)
    rng_safe=torch.equal(before_cpu,torch.get_rng_state()) and torch.equal(before_cuda,torch.cuda.get_rng_state(device))
    if not rng_safe:raise ValueError('Auxiliary initialization perturbed native CPU/CUDA generator')
    opt_cls={'adam':torch.optim.Adam,'adamw':torch.optim.AdamW}[native['optimizer_type']]
    kwargs=dict(lr=float(native['lr']),weight_decay=float(native['weight_decay']),
                eps=float(native['optimizer_eps']),betas=tuple(native['optimizer_betas']))
    opt=opt_cls(model.parameters(),**kwargs);aux_opt=opt_cls(head.parameters(),**kwargs)
    identity=dict(pair=pair,dataset=dataset,subject=subject,seed=seed,arm=arm,parity=parity,
        student_parameters=native,module=module,initialization=initial,preprocessing=preprocessing,
        source_manifest_sha256=ref['identity']['source_manifest_sha256'],train_uid_sha256=f.uid_hash(cal_uids),
        test_uid_sha256=f.uid_hash(test_uids),protocol=frozen['protocol'],frozen_sha256=f.digest(frozen),
        rng_unchanged_by_aux_initialization=rng_safe,teacher_fine_tuning=False,
        selected_full_teacher=audit['choices'].get(form),oof_selection='per outer fold, using its training-only nested OOF',
        cpu_threads=1,interop_threads=1,dataloader_workers=0,effective_nice=os.getpriority(os.PRIO_PROCESS,0),
        epoch_count=100,torch_version=torch.__version__,target_representation_sha256=f.array_sha(rep),
        target_logits_sha256=f.array_sha(target_z) if target_z is not None else None)
    if coordinates:
        identity['bottleneck_parameterization']=dict(rule=module['projection_parameterization'],
            physical_scale=coordinates['feature_scale'].tolist(),physical_offset=coordinates['feature_offset'].tolist(),
            physical_teacher_targets_unchanged=True,physical_alignment_loss_unchanged=True,
            frozen_readout_unchanged=True,conditioned_readout_column_norm_max=float(
                np.linalg.norm(v*coordinates['feature_scale'][None,:],axis=0).max()))
    f.write_json(out/'identity.json',identity)
    tr=torch.as_tensor(rep,dtype=torch.float32,device=device)
    tz=torch.as_tensor(target_z,dtype=torch.float32,device=device) if target_z is not None else None
    labels=torch.as_tensor(y,dtype=torch.long)
    generator=torch.Generator().manual_seed(seed+int(frozen['protocol']['shuffle_seed_offset']))
    history=[];diagnostics=[];start_epoch=0;state_path=out/'training_state.pt'
    if state_path.exists():
        state=torch.load(state_path,map_location='cpu',weights_only=False)
        if state['identity']!=identity:raise ValueError('Resume identity differs')
        model.load_state_dict(state['model']);head.load_state_dict(state['head'])
        opt.load_state_dict(state['optimizer']);aux_opt.load_state_dict(state['aux_optimizer'])
        stream.load(state['stream']);generator.set_state(state['sampler'])
        history=state['history'];diagnostics=state['diagnostics'];start_epoch=state['epoch']
    for epoch in range(start_epoch,100):
        model.train();order=torch.randperm(len(y),generator=generator);loss_sum=0.
        weight=effective_kd_weight(epoch+1,module['kd_weight'],5,5)
        for batch_index,rows in enumerate(order.split(int(native['batch_size']))):
            opt.zero_grad(set_to_none=True);aux_opt.zero_grad(set_to_none=True)
            with stream.use(len(rows)):main=adapter.forward(model,x[rows].to(device))[1]
            ce=F.cross_entropy(main,labels[rows].to(device),label_smoothing=float(native['label_smoothing']))
            features=head.features(len(rows))
            warmup=module['kd_weight']>0 and epoch<5
            if module['kd_weight']>0:
                r,z=head(features.detach() if warmup else features)
                kd=distillation_loss(head,r,z,tr[rows],None if tz is None else tz[rows],4.)
                if batch_index==0 and epoch+1 in (6,10,50,100):
                    diagnostics.append(dict(epoch=epoch+1,scope='calibration first training batch',
                        kd_loss=float(kd.detach()),ce_loss=float(ce.detach()),
                        **gradient_probe(ce,weight*kd,model)))
                loss=ce+module['kd_weight']*kd if warmup else student_objective(ce,kd,weight)
            else:loss=ce
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite student loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),float(native['clip_grad_norm']),error_if_nonfinite=True)
            if module['kd_weight']>0:
                torch.nn.utils.clip_grad_norm_(head.parameters(),float(native['clip_grad_norm']),error_if_nonfinite=True)
            opt.step()
            if module['kd_weight']>0:
                aux_opt.step();head.project_native_norm_()
            loss_sum+=float(loss.detach())*len(rows)
        factor=.5*(1+math.cos(math.pi*(epoch+1)/100))
        for optimizer in (opt,aux_opt):
            for group in optimizer.param_groups:group['lr']=float(native['lr'])*factor
        history.append(dict(epoch=epoch+1,loss=loss_sum/len(y)))
        if (epoch+1)%25==0 and epoch<99:
            save(state_path,dict(identity=identity,epoch=epoch+1,model=model.state_dict(),head=head.state_dict(),
                optimizer=opt.state_dict(),aux_optimizer=aux_opt.state_dict(),stream=stream.save(),
                sampler=generator.get_state(),history=history,diagnostics=diagnostics))
        if (epoch+1)%10==0:
            f.write_json(out/'progress.json',dict(epoch=epoch+1,epochs=100))
            print(f'{dataset} {pair} {arm} s{subject} seed{seed} epoch={epoch+1}/100',flush=True)
    measured,values,folding=evaluate(model,head,adapter,xt,yt,name,int(native['batch_size']),module['alpha'])
    ru,ry,rpred=p.historical.prediction(ref['path'],name)
    if not np.array_equal(ru,np.asarray(test_uids,dtype=str)) or not np.array_equal(yt,ry):
        raise ValueError('CE reference trial order differs')
    mismatches=int(np.count_nonzero(values['main'].argmax(1)!=rpred))
    folded_mismatches=int(np.count_nonzero(values['folded'].argmax(1)!=rpred))
    if parity and (mismatches or folded_mismatches):
        raise ValueError(f'Zero-KD CE reference parity failed: native={mismatches}, deployed={folded_mismatches}')
    record=dict(identity=identity,metrics=measured,folding=folding,diagnostics=diagnostics,
        ce_prediction_mismatches=mismatches,folded_prediction_mismatches_vs_ce=folded_mismatches,
        wall_seconds=time.monotonic()-start)
    np.savez_compressed(out/'predictions.npz',uids=np.asarray(test_uids,dtype=str),y=yt,
        **{k:z.argmax(1) for k,z in values.items()},**{k+'_scores':z for k,z in values.items()})
    f.write_json(out/'evaluation.json',record);f.write_json(out/'training.json',dict(history=history))
    p.complete(out,['identity.json','evaluation.json','predictions.npz','training.json'])
    state_path.unlink(missing_ok=True)
    del model,head,adapter,tr,opt,aux_opt
    torch.cuda.empty_cache()
    return record


def step_b(frozen,pair,dataset,subject,seed,device,out,parity=False):
    if p.completed(out):return
    _,split,cal,test=source_and_split(frozen,dataset,subject,seed)
    aout=p.folder('stepA',dataset,subject,seed)
    if not p.completed(aout):raise ValueError('Step A must complete before Step B')
    teacher=pair.split('_')[0]
    stored=torch.load(aout/(teacher+'_targets.pt'),map_location='cpu',weights_only=False)
    p.verify_target_identity(frozen,stored,dataset,subject,seed,teacher)
    audit=stored['audit']
    arms=['form1_oof_folded'] if parity else p.ARMS[1:]
    records={arm:train_arm(frozen,pair,dataset,subject,seed,device,split,cal,test,arm,audit,out/arm,parity)
             for arm in arms}
    if not parity:
        name=pair.split('_')[1];ref=p.reference(frozen,name,dataset,subject,seed)
        p.historical.verify_record(ref)
        u,y,pred=p.historical.prediction(ref['path'],name)
        if not np.array_equal(u,np.asarray(test,dtype=str)) or not np.array_equal(y,split['y_test']):
            raise ValueError('Audited CE baseline split differs')
        records['student_ce']=dict(reused=True,source=ref,ce_prediction_mismatches=0,
            metrics=dict(folded=p.historical.metrics(y,pred),main=p.historical.metrics(y,pred)))
    f.write_json(out/'evaluation.json',dict(pair=pair,dataset=dataset,subject=subject,seed=seed,
                                         parity=parity,arms=records))
    p.complete(out,['evaluation.json']+[arm+'/completion.json' for arm in arms])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['stepA','stepB','parity'],required=True)
    parser.add_argument('--dataset',choices=p.DATASETS,required=True)
    parser.add_argument('--subject',type=int,required=True);parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--pair');parser.add_argument('--gpu',type=int,required=True);parser.add_argument('--folder',required=True)
    args=parser.parse_args()
    out=p.folder(args.stage,args.dataset,args.subject,args.seed,args.pair)
    if Path(args.folder)!=out:raise ValueError('Unauthorized output path')
    out.mkdir(parents=True,exist_ok=True)
    os.environ['TMPDIR']=str(p.ROOT/'tmp')
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    if os.getpriority(os.PRIO_PROCESS,0)!=10:raise RuntimeError('Workers must run with effective nice 10')
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    if torch.__version__!='2.1.0+cu118':raise RuntimeError('Retained CE environment required')
    device=torch.device(f'cuda:{args.gpu}');torch.cuda.set_device(device)
    # Register a CUDA reservation immediately, before long CPU physiology fits.
    reservation=torch.empty(1,device=device)
    frozen=p.read(p.ROOT/'frozen.json');p.verify_frozen(frozen)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.stage=='stepA':step_a(frozen,args.dataset,args.subject,args.seed,device,out)
        else:step_b(frozen,args.pair,args.dataset,args.subject,args.seed,device,out,args.stage=='parity')


if __name__=='__main__':main()
