"""One isolated native-CE-replay job; trained weights are never retained."""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[_key] = '1'
import argparse
import fcntl
import random
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import config
from collab.all45_nocam_vs_kd import teacher_probe, receiver, take, fold, ensemble_scores, classifier
from collab.direct_fc_kd import DirectFCKDLoss, effective_kd_weight, student_objective, gradient_probe
from collab.window_class_cam_kd import WindowClassCAMKDLoss
from experiments.bidir import all45_nocam_vs_kd_protocol as p
from experiments.bidir import fixed_fewshot as f
from experiments.bidir.ce_rng_replay import build as build_ce_replay
from experiments.storage import require_external_output


def save_state(path,state):
    temp = path.with_suffix('.pt.tmp')
    torch.save(state,temp)
    temp.replace(path)


def run_job(spec,gpu,out):
    if out != p.folder(spec) or spec != p.job(**spec) or p.reuse_record(p.read(p.ROOT/'frozen.json'),spec):
        raise ValueError('Unauthorized output or attempted retraining of reused job')
    frozen = p.read(p.ROOT/'frozen.json')
    p.verify_frozen(frozen)
    if p.validate_job(frozen,spec):
        return
    module = p.expected_module(frozen,spec)
    protocol = frozen['protocol']
    seed,subject,pair,dataset = (spec[k] for k in ('seed','subject','pair','dataset'))
    device = torch.device(f'cuda:{gpu}')
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if torch.__version__ != '2.1.0+cu118' or os.getpriority(os.PRIO_PROCESS,0) != 10:
        raise RuntimeError('Retained CE environment and effective nice=10 required')
    random.seed(seed)
    np.random.seed(seed)
    source,split,cal_uids,test_uids = f.data_for(dataset,subject,seed,protocol)
    classes = int(config.load_dataset_config(dataset)['num_classes'])
    names = pair.split('_')
    refs = [frozen['references'][p.ref_key(pair,dataset,subject,seed)]['ce'][n] for n in names]
    models,adapters,streams,inputs,tests,opts = [],[],[],[],[],[]
    initial,preprocessing = {},{}
    started = time.monotonic()
    for name,ref in zip(names,refs):
        for field,value in (('source_manifest_sha256',source.source_manifest_sha256),('train_uid_sha256',f.uid_hash(cal_uids)),('test_uid_sha256',f.uid_hash(test_uids))):
            if value != ref['identity'][field]:
                raise ValueError('Broadband source or frozen split changed')
        a,m,stream,trace = build_ce_replay(name,dataset,split,classes,seed,device,ref,protocol)
        x,test,prep = f.prepare_input(name,dataset,split,a)
        adapters.append(a); models.append(m); streams.append(stream); inputs.append(x); tests.append(test)
        initial[name],preprocessing[name] = trace,prep
        native = ref['parameters']
        cls = {'adam':torch.optim.Adam,'adamw':torch.optim.AdamW}[native['optimizer_type']]
        opts.append(cls(m.parameters(),lr=float(native['lr']),weight_decay=float(native['weight_decay']),eps=float(native['optimizer_eps']),betas=tuple(native['optimizer_betas'])))
    is_wcc = spec['arm'] == 'wcc_no_cam_folded'
    kind = 'cam' if is_wcc else 'aux'
    head = probe = probe_opt = None
    cpu_before,cuda_before = torch.get_rng_state().clone(),torch.cuda.get_rng_state(device).clone()
    if spec['arm'] != 'direct_fc_kd_gated':
        head = receiver(models[1],names[1],kind,classes,seed+module['head_seed_offset']+protocol['model_seed_offsets'][names[1]]).to(device)
        opts[1].add_param_group(dict(params=list(head.parameters())))
    if is_wcc:
        probe = teacher_probe(models[0],names[0],classes,int(split['x_cal_raw'].shape[1]),seed+module['probe_head_seed_offset']+protocol['model_seed_offsets'][names[0]]).to(device)
        probe_opt = torch.optim.AdamW(probe.parameters(),lr=module['probe_lr'],weight_decay=module['probe_wd'])
    rng_safe = torch.equal(cpu_before,torch.get_rng_state()) and torch.equal(cuda_before,torch.cuda.get_rng_state(device))
    if not rng_safe:
        raise ValueError('Head initialization changed native RNG')
    architecture = dict(student_parameters=sum(v.numel() for v in models[1].parameters()),auxiliary_parameters=0 if head is None else sum(v.numel() for v in head.parameters()),teacher_probe=is_wcc,folding=head is not None,rng_unchanged_by_head_initialization=rng_safe,native_classifier=type(classifier(models[1],names[1])).__name__,adfcnn_native_logsoftmax=names[1]=='adfcnn')
    identity = dict(parameters={n:r['parameters'] for n,r in zip(names,refs)},initial=initial,preprocessing=preprocessing,protocol=protocol,module=module,source_manifest_sha256=source.source_manifest_sha256,train_uid_sha256=f.uid_hash(cal_uids),test_uid_sha256=f.uid_hash(test_uids),epochs=100,CPU_threads=torch.get_num_threads(),interop_threads=torch.get_num_interop_threads(),dataloader_workers=0,runner_sha256=f.sha(__file__),frozen_sha256=p.frozen_hash(frozen),environment=dict(torch=torch.__version__,cuda=torch.version.cuda),effective_nice=os.getpriority(os.PRIO_PROCESS,0),thread_environment={k:os.environ[k] for k in p.THREAD_KEYS},target_timing='teacher native training forward before CE/probe updates; same-epoch aligned calibration rows')
    f.write_json(out/'resolved_identity.json',identity)
    crit = WindowClassCAMKDLoss(module['temperature'],target_steps=4,use_entropy_gate=module['use_entropy_gate']) if is_wcc else DirectFCKDLoss(module['temperature'],module['use_entropy_gate'])
    batches = [int(ref['parameters']['batch_size']) for ref in refs]
    labels = torch.as_tensor(split['y_cal'],dtype=torch.long)
    generator = torch.Generator().manual_seed(seed+int(protocol['shuffle_seed_offset']))
    state_path = out/'training_state.pt'
    start,history,diagnostics = 0,[],[]
    if state_path.exists():
        state = torch.load(state_path,map_location='cpu',weights_only=False)
        if state['identity'] != identity:
            raise ValueError('Resume identity changed')
        for objects,key in ((models,'models'),(opts,'optimizers')):
            for obj,value in zip(objects,state[key]):
                obj.load_state_dict(value)
        for obj,key in ((head,'head'),(probe,'probe'),(probe_opt,'probe_optimizer')):
            if obj is not None:
                obj.load_state_dict(state[key])
        for stream,value in zip(streams,state['streams']):
            stream.load(value)
        generator.set_state(state['sampler'])
        start,history,diagnostics = state['epoch'],state['history'],state['diagnostics']
    for epoch in range(start,100):
        for model in models:
            model.train()
        order = torch.randperm(len(labels),generator=generator)
        epoch_logits = torch.empty(len(labels),classes,device=device)
        epoch_maps = torch.empty(len(labels),classes,4,device=device) if is_wcc else None
        for rows in order.split(batches[0]):
            opts[0].zero_grad(set_to_none=True)
            with streams[0].use(len(rows)):
                z = adapters[0].forward(models[0],inputs[0][rows].to(device))[1]
            epoch_logits[rows] = z.detach()
            if probe is not None:
                probe_logits,maps = probe.take(len(rows))
                epoch_maps[rows] = F.adaptive_avg_pool1d(maps.detach(),4)
            y = labels[rows].to(device)
            ce = F.cross_entropy(z,y,label_smoothing=float(refs[0]['parameters']['label_smoothing']))
            ce.backward()
            torch.nn.utils.clip_grad_norm_(models[0].parameters(),refs[0]['parameters']['clip_grad_norm'])
            opts[0].step()
            if probe_opt is not None:
                probe_opt.zero_grad(set_to_none=True)
                probe_ce = F.cross_entropy(probe_logits,y)
                probe_ce.backward()
                torch.nn.utils.clip_grad_norm_(probe.parameters(),module['probe_clip'])
                probe_opt.step()
        effective = effective_kd_weight(epoch+1,**{k:module[k] for k in ('kd_weight','warmup_epochs','ramp_epochs')})
        total = 0.
        for bi,rows in enumerate(order.split(batches[1])):
            opts[1].zero_grad(set_to_none=True)
            with streams[1].use(len(rows)):
                z = adapters[1].forward(models[1],inputs[1][rows].to(device))[1]
            y = labels[rows].to(device)
            main = F.cross_entropy(z,y,label_smoothing=float(refs[1]['parameters']['label_smoothing']))
            aux_z,maps = (z,None) if head is None else take(head,len(rows))
            sample = bi == 0 and epoch+1 in p.DIAGNOSTIC_EPOCHS
            kd,diag = (crit(epoch_maps[rows],maps,compute_diagnostics=sample) if is_wcc else crit(aux_z,epoch_logits[rows]))
            if sample:
                grad = gradient_probe(main,effective*kd,models[1])
                diagnostics.append(dict(epoch=epoch+1,scope='calibration_training_batch',batch_uid_sha256=f.uid_hash([cal_uids[int(i)] for i in rows]),kd_loss=float(kd.detach()),main_ce=float(main.detach()),effective_weight=effective,**grad,**diag))
            loss = student_objective(main,kd,effective)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite KD loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_([v for g in opts[1].param_groups for v in g['params']],refs[1]['parameters']['clip_grad_norm'])
            if not torch.isfinite(norm):
                raise FloatingPointError('Nonfinite student gradient')
            opts[1].step()
            total += float(loss.detach())*len(rows)
        factor = .5*(1+np.cos(np.pi*(epoch+1)/100))
        for opt,ref in zip(opts,refs):
            for group in opt.param_groups:
                group['lr'] = float(ref['parameters']['lr'])*factor
        if probe_opt is not None:
            for group in probe_opt.param_groups:
                group['lr'] = module['probe_lr']*factor
        history.append(dict(epoch=epoch+1,student_loss=total/len(labels)))
        if (epoch+1)%10 == 0 and epoch+1 < 100:
            save_state(state_path,dict(identity=identity,epoch=epoch+1,history=history,diagnostics=diagnostics,models=[m.state_dict() for m in models],optimizers=[o.state_dict() for o in opts],head=None if head is None else head.state_dict(),probe=None if probe is None else probe.state_dict(),probe_optimizer=None if probe_opt is None else probe_opt.state_dict(),streams=[s.save() for s in streams],sampler=generator.get_state()))
        f.write_json(out/'progress.json',dict(epoch=epoch+1,epochs=100,gpu=gpu))
        print(f'{pair} {dataset} {spec["arm"]} s{subject} seed{seed} epoch={epoch+1}/100',flush=True)
    predictions,measured,verification = {},{},{}
    reparameterization = None
    for i,name in enumerate(names):
        models[i].eval()
        parts,aux_parts,avg_parts,folded_parts = [],[],[],[]
        if i == 1 and head is not None:
            head.eval()
            native = fold(models[i],head,name,kind,module['alpha'])
            count = sum(v.numel() for v in models[i].parameters())
            folded_count = sum(v.numel() for v in native.parameters())
            types = [type(m) for m in models[i].modules()] == [type(m) for m in native.modules()]
            hooks = sum(len(m._forward_hooks)+len(m._forward_pre_hooks)+len(m._backward_hooks) for m in native.modules())
            # Identical module graph/types and tensor shapes: no added inference operations.
            same_shapes = [(k,tuple(v.shape)) for k,v in models[i].state_dict().items()] == [(k,tuple(v.shape)) for k,v in native.state_dict().items()]
            reparameterization = dict(alpha=.5,native_parameters=count,folded_parameters=folded_count,extra_parameters=folded_count-count,extra_inference_flops=0 if types and same_shapes else None,hooks=hooks,max_abs_logit_diff=0.,max_abs_native_output_diff=0.,differing_predictions=0,native_module_types_preserved=types,definition='raw Conv2d logit average; native LogSoftmax verified separately' if name=='adfcnn' else 'linear score average')
            raw_scores = {}
            raw_handles = []
            if name=='adfcnn':
                raw_handles = [classifier(models[i],name).register_forward_hook(lambda _m,_x,z: raw_scores.update(main=z.detach().flatten(1))), classifier(native,name).register_forward_hook(lambda _m,_x,z: raw_scores.update(folded=z.detach().flatten(1)))]
        with torch.no_grad():
            for chunk in tests[i].split(batches[i]):
                z = adapters[i].forward(models[i],chunk.to(device))[1]
                parts.append(z.argmax(-1).cpu())
                if i == 1 and head is not None:
                    aux_z,_ = take(head,len(chunk))
                    avg_z = ensemble_scores(z,aux_z,name,module['alpha'])
                    folded_z = native(chunk.to(device))
                    output_diff = float((folded_z-avg_z).abs().max())
                    linear_avg = (raw_scores['main']+aux_z)/2 if name=='adfcnn' else avg_z
                    linear_folded = raw_scores['folded'] if name=='adfcnn' else folded_z
                    diff = float((linear_folded-linear_avg).abs().max())
                    differing = int((folded_z.argmax(-1)!=avg_z.argmax(-1)).sum())
                    if diff >= 1e-4 or output_diff >= 1e-4 or differing:
                        raise ValueError(f'Literal folding failed: {diff}, {differing}')
                    reparameterization['max_abs_logit_diff'] = max(diff,reparameterization['max_abs_logit_diff'])
                    reparameterization['max_abs_native_output_diff'] = max(output_diff,reparameterization['max_abs_native_output_diff'])
                    reparameterization['differing_predictions'] += differing
                    aux_parts.append(aux_z.argmax(-1).cpu()); avg_parts.append(avg_z.argmax(-1).cpu()); folded_parts.append(folded_z.argmax(-1).cpu())
        if i == 1 and head is not None:
            for handle in raw_handles:
                handle.remove()
        pred = torch.cat(parts).numpy()
        predictions[name] = pred
        measured[name] = p.metrics(split['y_test'],pred)
        if i == 1 and head is not None:
            for suffix,values in (('_aux',aux_parts),('_avg_head',avg_parts),('_folded',folded_parts)):
                predictions[name+suffix] = torch.cat(values).numpy()
            measured[name].update(aux=p.metrics(split['y_test'],predictions[name+'_aux']),folded=p.metrics(split['y_test'],predictions[name+'_folded']),agree=float((pred==predictions[name+'_aux']).mean()*100))
        baseline = p.prediction(refs[i]['path'],name)[2]
        verification[name] = dict(differing_predictions_vs_ce=int(np.count_nonzero(pred!=baseline)),delta_vs_ce=measured[name]['accuracy']-p.metrics(split['y_test'],baseline)['accuracy'])
    for obj in (head,probe):
        if obj is not None:
            obj.close()
    result = dict(job=spec,identity=identity,pair=pair,dataset=dataset,subject=subject,seed=seed,module=module,epochs=100,evaluation_scope='test',models=measured,diagnostics=diagnostics,architecture=architecture,reparameterization=reparameterization,verification=verification,wall_seconds=time.monotonic()-started)
    np.savez_compressed(out/'predictions.npz',uids=np.asarray(test_uids,dtype=str),y=split['y_test'],**predictions)
    f.write_json(out/'evaluation.json',result)
    f.write_json(out/'training.json',dict(history=history))
    p.validate_result(frozen,spec)
    f.write_json(out/'completion.json',dict(evaluation_sha256=f.sha(out/'evaluation.json'),predictions_sha256=f.sha(out/'predictions.npz'),job=spec))
    state_path.unlink(missing_ok=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',required=True)
    parser.add_argument('--gpu',required=True,type=int)
    args = parser.parse_args()
    out = require_external_output(Path(args.folder))
    spec = p.read(out/'job.json')
    try:
        with (out/'run.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run_job(spec,args.gpu,out)
    except BaseException:
        f.write_json(out/'failure.json',dict(pid=os.getpid(),error=traceback.format_exc(),updated_unix=time.time()))
        raise


if __name__ == '__main__':
    main()
