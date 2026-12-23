"""Five-setting post-AT experiment worker, preserving matched historical RNG paths."""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS','BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[key]='1'
import argparse
import fcntl
import json
import random
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import balanced_accuracy_score
import config
from collab.dml_ds_heads import build_heads
from collab.attention_transfer_all import AttentionTransferAll,LAYERS
from collab.post_at_pilot import (AuxiliaryCAMs,SymmetricPCGrad,backbone_parameters,
    balanced_divergences,class_attention_loss,supervised_parts)
from experiments.bidir.repair_eight_losses import losses as repair_losses,attention as attention_loss,linear_ramp
from experiments.bidir.run_repair_eight import (hash_state,check_initial,inner_split,make_adapter,ifnet_probe)
from experiments.bidir.run_mirepnet_fewshot_8_30 import (ModelRNG,STUDENT_OFFSET,atomic_torch,data_for,
    prepare_teacher,state_hash,uid_hash)
from experiments.bidir.nine_tuning_protocol import sha,digest,write_json
from experiments.bidir import post_at_pilot_protocol as protocol
from experiments.storage import require_external_output

def run(spec, cfg, frozen, gpu, out, smoke=False, stop_after=None, calibration_parity=False):
    condition=spec["condition"]
    options=frozen["config"]
    p=spec["parameters"]; legacy=p["training_implementation"] in ("pair","attention_all","repair_legacy")
    device = torch.device(f'cuda:{gpu}')
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        raise RuntimeError('Expected one intra-op and inter-op CPU thread')
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    seed = spec['seed']
    random.seed(seed); np.random.seed(seed)
    big, small = spec['pair'].split('_')
    for item in frozen['weights'].values():
        stat = Path(item['path']).stat()
        if stat.st_size != item['bytes'] or stat.st_mtime_ns != item['mtime_ns']:
            raise ValueError('Official pretrained weights changed')
    source, outer, cal_uid, test_uid = data_for(spec['dataset'], spec['subject'], seed, cfg)
    context = frozen['references'][f"{spec['pair']}:{spec['dataset']}:{spec['subject']}:{seed}"]
    reference = context['source_identity']
    if (source.source_manifest_sha256 != reference['source_manifest_sha256'] or
            uid_hash(cal_uid) != reference['train_uid_sha256'] or uid_hash(test_uid) != reference['test_uid_sha256']):
        raise ValueError('Outer source or calibration/test split differs from the matched historical result')
    split = inner_split(outer, seed, cfg, spec['phase'])
    if calibration_parity:
        split=dict(outer)
        for target,key in [('x_test_raw','x_cal_raw'),('y_test','y_cal'),('trial_uid_test','trial_uid_cal')]:split[target]=outer[key]
    classes = int(config.load_dataset_config(spec['dataset'])['num_classes'])
    channels = split['x_cal_raw'].shape[1]
    bt, st = dict(cfg['teacher_training'][big]), dict(cfg['student_training'][small])
    batch = int(bt['batch_size']) if spec.get('batch_size', 'native') == 'native' else int(spec['batch_size'])
    bt['batch_size'] = batch
    st['lr'] = float(spec.get('student_lr', st['lr']))
    st['weight_decay'] *= float(spec.get('student_wd_scale', 1.))
    alphas = (spec.get('alpha_big', spec['alpha']), spec['alpha'])
    weights = (spec.get('weight_big', spec['weight']), spec['weight'])
    names = (big, small)
    models, adapters, heads, model_rng, head_rng, inputs, evaluation, preprocessing = [], [], [], [], [], [], [], []
    handles = []
    feature = None
    cams = None
    surgeons = []
    started = time.monotonic()
    capture = {'enabled': False, 'outputs': {}}
    try:
        if legacy:
            from experiments.bidir.run_dml_ds_cross_hfd_all import make_models
            adapters,models,heads,unused,legacy_opts=make_models(spec['dataset'],spec['pair'],channels,classes,cfg,seed,device)
            unused.close()
            for opt in legacy_opts:opt.param_groups.pop()
            inputs=[adapters[0].preprocess(split['x_cal_raw']),adapters[1].preprocess(split['x_cal_raw'])]
            evaluation=[adapters[0].preprocess(split['x_test_raw']),adapters[1].preprocess(split['x_test_raw'])]
            preprocessing=[dict(policy='configured_native_adapter_no_EA')]*2
        else:
            for name in names:
                model_seed = seed if name == big else seed + STUDENT_OFFSET[name]
                adapter = make_adapter(name, spec['dataset'], channels, device)
                torch.manual_seed(model_seed); torch.cuda.manual_seed_all(model_seed)
                model = adapter.build(classes)
                models.append(model); adapters.append(adapter)
                model_rng.append(ModelRNG(model_seed + 40001, device))
                torch.manual_seed(model_seed + 50021); torch.cuda.manual_seed_all(model_seed + 50021)
                heads.append(build_heads(model, name, classes).to(device))
                head_rng.append(ModelRNG(model_seed + 60013, device))
                if name == 'mirepnet':
                    a, b, ea = prepare_teacher(spec['dataset'], split, adapter)
                    preprocessing.append({'policy': '8_30Hz_train_only_EA_pad45', 'ea_sha256': ea})
                else:
                    a, b = split['x_cal_raw'], split['x_test_raw']
                    preprocessing.append({'policy': 'configured_native_adapter_no_EA'})
                inputs.append(adapter.preprocess(a)); evaluation.append(adapter.preprocess(b))
        if condition in ('baseline', 'pcgrad', 'bd_kd'):
            feature=AttentionTransferAll(*models,big,small).to(device)
            if list(feature.parameters()):raise ValueError('AT must remain parameter-free')
        if small == 'ifnet':
            model = models[1]
            if (not model.use_filter_bank or model.radix != 2 or len(model.stem.tconv) != 2 or
                    inputs[1].shape[1] != channels*2 or model.stem.sconv.conv.groups != 2):
                raise ValueError('IFNet must retain both complete frequency branches')
            for index, module in enumerate(model.stem.tconv):
                def hook(_m, _x, output, index=index):
                    if capture['enabled']: capture['outputs'][index] = output
                handles.append(module.register_forward_hook(hook))
        identity = {'source_manifest_sha256': source.source_manifest_sha256,
            'outer_calibration_uid_sha256': uid_hash(cal_uid), 'outer_test_uid_sha256': uid_hash(test_uid),
            'train_uid_sha256': uid_hash(split['trial_uid_cal'].tolist()),
            'evaluation_uid_sha256': uid_hash(split['trial_uid_test'].tolist()),
            'train_count': len(split['y_cal']), 'evaluation_count': len(split['y_test']),
            'channels': channels, 'classes': classes, 'batch_size': batch,
            'big_training': bt, 'small_training': st, 'preprocessing': preprocessing,
            'directional_loss_parameters': {'big_DS': alphas[0], 'small_DS': alphas[1],
                'big_from_small_KL': weights[0], 'small_from_big_KL': weights[1], 'temperature': spec['temperature']},
            'initial_model_sha256': [hash_state(m,legacy) for m in models],
            'initial_head_sha256': [hash_state(h,legacy) for h in heads],
            'resolved_model_config': [json.loads(json.dumps(a.cfg, default=str)) for a in adapters],
            'input_shapes': [list(x.shape) for x in inputs], 'cpu_threads': 1, 'num_workers': 0,
            'independent_model_and_head_rng': True, 'test_data_used_for_selection': False,
            'smoke': smoke, 'reference_ce': False, 'selection': 'fixed_final_epoch'}
        check_initial(identity,context,legacy)
        if condition in ('cam_ce', 'cat_kd'):
            with torch.random.fork_rng(devices=[device.index]):
                torch.manual_seed(seed + 920003); torch.cuda.manual_seed_all(seed + 920003)
                cams = AuxiliaryCAMs(models, names, classes).to(device)
        identity['initial_cam_sha256'] = [state_hash(m) for m in cams.readouts] if cams is not None else []
        identity['post_at_condition'] = condition
        identity['base_parameter_sha256'] = spec['base_parameter_sha256']
        identity['post_at_options'] = {key: options[key] for key in ('pcgrad','bd_kd','cat_kd')}
        identity['environment'] = dict(python=sys.executable, torch=torch.__version__, cuda=torch.version.cuda)
        identity['repair_parameters']=p
        identity['initialization_path']='legacy_global_rng' if legacy else 'native_independent_rng'
        identity['independent_model_and_head_rng']=not legacy
        identity['calibration_only_parity']=calibration_parity
        feature_weight=1. if feature is not None else 0.
        if feature is not None:
            identity['attention_transfer']=dict(teacher_weight=p['at_weight_teacher_from_student'],
                student_weight=p['at_weight_student_from_teacher'],warmup_epochs=p['at_warmup_epochs'],
                ramp_epochs=p['at_ramp_epochs'],layer_weights=p['at_layer_weights'],targets='detached_peer',
                big_layers=list(LAYERS[big]),small_layers=list(LAYERS[small]))
        result_path = out / 'evaluation.json'
        if result_path.exists():
            result = json.loads(result_path.read_text())
            if result.get('runtime_job',result['job']) != spec or result['identity'] != identity or result['predictions_sha256'] != sha(out/'predictions.npz'):
                raise ValueError('Retained result identity differs')
            if not smoke:
                write_json(out/'completion.json', {'job_id': spec['id'], 'evaluation_sha256': sha(result_path),
                    'predictions_sha256': sha(out/'predictions.npz')})
            return
        opts = legacy_opts if legacy else []
        if not legacy:
            for side,(model,head,training) in enumerate(zip(models,heads,(bt,st))):
                cls={'adam':torch.optim.Adam,'adamw':torch.optim.AdamW}[training['optimizer']]
                multiplier=p['student_head_lr_multiplier'] if side==1 else 1.
                if multiplier==1.:
                    groups=list(model.parameters())+list(head.parameters())
                else:
                    groups=[dict(params=list(model.parameters()),lr_scale=1.),
                            dict(params=list(head.parameters()),lr=float(training['lr'])*multiplier,lr_scale=multiplier)]
                opts.append(cls(groups,lr=float(training['lr']),weight_decay=float(training['weight_decay'])))
        if cams is not None:
            for opt, readout, training in zip(opts, cams.readouts, (bt,st)):
                opt.add_param_group(dict(params=list(readout.parameters()), lr=float(training['lr']), lr_scale=1.))
        if condition == 'pcgrad':
            surgeons = [SymmetricPCGrad(backbone_parameters(m,n), seed+options['pcgrad']['rng_seed_offset']+i)
                        for i,(m,n) in enumerate(zip(models,names))]
        epochs = 2 if smoke else 100
        generator = torch.Generator().manual_seed(seed + 100003)
        labels = torch.as_tensor(split['y_cal'], dtype=torch.long)
        start, history, probes = 0, [], []
        state_path = out/'training_state.pt'
        if state_path.exists():
            saved = torch.load(state_path, map_location='cpu', weights_only=False)
            if saved['job'] != spec or saved['identity'] != identity:
                raise ValueError('Resume identity differs')
            for objects, key in ((models,'models'), (heads,'heads'), (opts,'optimizers')):
                for obj, value in zip(objects, saved[key]): obj.load_state_dict(value)
            for objects, key in ((model_rng,'model_rng'), (head_rng,'head_rng')):
                for obj, value in zip(objects, saved[key]): obj.load(value)
            if cams is not None: cams.load_state_dict(saved['cams'])
            for surgeon, value in zip(surgeons, saved['pcgrad']): surgeon.load_state_dict(value)
            generator.set_state(saved['sampler_rng'])
            random.setstate(saved['python_rng']);np.random.set_state(saved['numpy_rng'])
            torch.set_rng_state(saved['torch_rng']);torch.cuda.set_rng_state(saved['cuda_rng'],device)
            start, history, probes = saved['epoch'], saved['history'], saved['probes']
        for epoch in range(start, epochs):
            for module in models + heads + ([feature] if feature is not None else []) + ([cams] if cams is not None else []): module.train()
            sums, seen = np.zeros(2), 0
            attention_sums = np.zeros(2)
            cat_sums = np.zeros(2)
            bd_sums = {}
            pc_diagnostics = None
            cat_shapes = None
            cat_ramp = (1. if smoke else linear_ramp(epoch+1,options['cat_kd']['warmup_epochs'],options['cat_kd']['ramp_epochs'])) if cams is not None else 0.
            attention_ramp = (1. if smoke else linear_ramp(epoch+1,p['at_warmup_epochs'],p['at_ramp_epochs'])) if feature is not None else 0.
            loss_epoch=31 if smoke else epoch+1
            attention_shapes = None
            order = torch.randperm(len(labels), generator=generator)
            for index, rows in enumerate(order.split(batch)):
                y = labels[rows].to(device)
                for opt in opts: opt.zero_grad(set_to_none=True)
                capture['enabled'] = small == 'ifnet' and index == 0 and (smoke or epoch+1 in cfg['gradient_probe_epochs'])
                capture['outputs'].clear()
                if feature is not None:feature.clear()
                if cams is not None:cams.clear()
                outputs = []
                if legacy:
                    logits=[adapter.forward(model,x[rows].to(device))[1] for adapter,model,x in zip(adapters,models,inputs)]
                    outputs=[[z]+heads[i](len(rows)) for i,z in enumerate(logits)]
                else:
                    for i, (adapter, model, x) in enumerate(zip(adapters, models, inputs)):
                        with model_rng[i].use(): _, z = adapter.forward(model, x[rows].to(device))
                        with head_rng[i].use(): outputs.append([z]+heads[i](len(rows)))
                if any(len(side)!=3 or any(z.shape!=(len(rows),classes) for z in side) for side in outputs):
                    raise ValueError('Main/DS classifiers must output one prediction per full trial')
                parts = supervised_parts(outputs,y,p)
                kl_scale = linear_ramp(loss_epoch,p['kl_warmup_epochs'],p['kl_ramp_epochs'])
                kd_weights = [p['lambda_teacher_from_student']*kl_scale,p['lambda_student_from_teacher']*kl_scale]
                bd_stats = {}
                if condition == 'bd_kd':
                    divergences, bd_stats = balanced_divergences(outputs[0][0],outputs[1][0],p['temperature'],options['bd_kd']['v'])
                    losses = [sum(parts[i])+kd_weights[i]*divergences[i] for i in range(2)]
                else:
                    losses = repair_losses(outputs,y,p,loss_epoch)
                cat_losses = [y.new_zeros((),dtype=torch.float32) for _ in range(2)]
                cam_logits = []
                if cams is not None:
                    cam_logits, class_maps = cams.take(len(rows))
                    cat_shapes = [list(m.shape) for m in class_maps]
                    if condition == 'cat_kd':
                        cat_losses = [class_attention_loss(class_maps[i],class_maps[1-i],options['cat_kd']['temporal_bins']) for i in range(2)]
                        if smoke and epoch == 0 and index == 0:
                            for i in range(2):
                                own,peer = torch.autograd.grad(cat_losses[i], [class_maps[i],class_maps[1-i]],retain_graph=True,allow_unused=True)
                                if own is None or not torch.isfinite(own).all() or peer is not None:
                                    raise ValueError('CAT receiving/peer gradient isolation failed')
                    del class_maps
                attention = [y.new_zeros((), dtype=torch.float32) for _ in range(2)]
                if feature_weight and attention_ramp:
                    maps = feature.take(len(rows))
                    attention = [attention_loss(maps[i],maps[1-i],p['at_layer_weights'])[0] for i in range(2)]
                    attention_shapes = [[list(x.shape) for x in side] for side in maps]
                    if smoke and epoch == 0 and index == 0:
                        for side in range(2):
                            gradients = torch.autograd.grad(attention[side], maps[side]+maps[1-side], retain_graph=True, allow_unused=True)
                            if (any(g is None or not torch.isfinite(g).all() for g in gradients[:3]) or
                                    not any(g.abs().sum()>0 for g in gradients[:3]) or any(g is not None for g in gradients[3:])):
                                raise ValueError('AT peer targets are not isolated or own gradients are invalid')
                    del maps
                else:
                    if feature is not None:feature.clear()
                if cams is not None:cams.clear()
                if smoke and epoch == 0 and index == 0 and spec['weight']:
                    for i in range(2):
                        grad = torch.autograd.grad(losses[i], outputs[1-i][0], retain_graph=True, allow_unused=True)[0]
                        if grad is not None: raise RuntimeError('Peer prediction target was not detached')
                if capture['enabled'] and p['student_aux_weights']==[1,1]:
                    probes.append({'epoch': epoch+1, **ifnet_probe(models[1], outputs, y, alphas[1],
                        weights[1]*linear_ramp(loss_epoch,p['kl_warmup_epochs'],p['kl_ramp_epochs']), spec['temperature'], [capture['outputs'][i] for i in range(2)])})
                loss = sum(losses)
                if feature_weight and attention_ramp:
                    loss = loss + attention_ramp * (p['at_weight_teacher_from_student']*attention[0]+p['at_weight_student_from_teacher']*attention[1])
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite DML-DS loss')
                if cams is not None:
                    loss = loss + options['cat_kd']['cam_ce_weight']*sum(F.cross_entropy(z,y) for z in cam_logits)
                    loss = loss + cat_ramp*options['cat_kd']['cat_weight']*sum(cat_losses)
                projected = []
                if surgeons:
                    for i,surgeon in enumerate(surgeons):
                        objectives = list(parts[i])
                        if kd_weights[i]:
                            kl = F.kl_div(F.log_softmax(outputs[i][0]/p['temperature'],dim=-1),
                                F.softmax(outputs[1-i][0].detach()/p['temperature'],dim=-1), reduction='batchmean')*p['temperature']**2
                            objectives.append(kd_weights[i]*kl)
                        if feature_weight and attention_ramp:
                            objectives.append(attention_ramp*p['at_weight_teacher_from_student' if i==0 else 'at_weight_student_from_teacher']*attention[i])
                        projected.append(surgeon.project(objectives))
                    if index == 0:pc_diagnostics=[dict(s.last) for s in surgeons]
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite new-method objective')
                loss.backward()
                for surgeon,(merged,used) in zip(surgeons,projected):surgeon.assign(merged,used)
                del projected
                for head, alpha in zip(heads, alphas):
                    # Unused zero-weight heads must not change clipping reductions or
                    # accumulate optimizer state compared with direct supervised CE.
                    if not alpha:
                        for parameter in head.parameters(): parameter.grad = None
                for opt in opts:
                    norm = torch.nn.utils.clip_grad_norm_([v for g in opt.param_groups for v in g['params']], 1.)
                    if not torch.isfinite(norm): raise FloatingPointError('Nonfinite gradient')
                    opt.step()
                sums += np.asarray([float(x.detach()) for x in losses])*len(rows); seen += len(rows)
                attention_sums += np.asarray([float(x.detach()) for x in attention])*len(rows)
                cat_sums += np.asarray([float(x.detach()) for x in cat_losses])*len(rows)
                for key,value in bd_stats.items():bd_sums[key]=bd_sums.get(key,0.)+value*len(rows)
                del attention, cat_losses, cam_logits, parts
                capture['outputs'].clear()
                if smoke and index == 1: break
            for opt, training in zip(opts, (bt, st)):
                for group in opt.param_groups:
                    group['lr'] = float(training['lr'])*group.get('lr_scale',1.)*.5*(1+np.cos(np.pi*(epoch+1)/epochs))
            history.append({'epoch':epoch+1, 'mean_losses':(sums/seen).tolist(),
                            'mean_AT_losses':(attention_sums/seen).tolist(), 'AT_ramp':attention_ramp,
                            'CAT_losses':(cat_sums/seen).tolist(),'CAT_shapes':cat_shapes,'CAT_ramp':cat_ramp,
                            'BD_KD':{k:v/seen for k,v in bd_sums.items()},'PCGrad':pc_diagnostics,
                            'AT_shapes':attention_shapes,'KL_ramp':linear_ramp(epoch+1,p['kl_warmup_epochs'],p['kl_ramp_epochs']),
                            'learning_rates':[[g['lr'] for g in opt.param_groups] for opt in opts],
                            'optimizer_updates': int(np.ceil(len(labels)/batch)) if not smoke else index+1})
            if (epoch+1)%cfg['checkpoint_interval']==0 or epoch+1==epochs or stop_after==epoch+1:
                atomic_torch(state_path, {'job':spec,'identity':identity,'epoch':epoch+1,
                    'models':[m.state_dict() for m in models], 'heads':[h.state_dict() for h in heads],
                    'optimizers':[o.state_dict() for o in opts], 'cams':cams.state_dict() if cams is not None else None,
                    'pcgrad':[s.state_dict() for s in surgeons], 'model_rng':[r.save() for r in model_rng],
                    'head_rng':[r.save() for r in head_rng], 'sampler_rng':generator.get_state(),
                    'history':history,'probes':probes,'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),
                    'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(device)})
            write_json(out/'progress.json', {'epoch':epoch+1,'epochs':epochs,'gpu':gpu,'job':spec})
            print(f"{spec['pair']} {spec['dataset']} {spec['profile']} {spec['phase']} "
                  f"subject={spec['subject']} seed={seed} epoch={epoch+1}/{epochs}", flush=True)
            if stop_after and epoch+1 >= stop_after: return
        hashes = [hash_state(m,legacy) for m in models]
        head_hashes = [hash_state(h,legacy) for h in heads]
        for head in heads: head.close()
        if feature is not None:feature.close()
        predictions = {}
        saved_logits = {}
        for name, adapter, model, x in zip(names, adapters, models, evaluation):
            model.eval(); parts = []
            with torch.no_grad():
                for pos in range(0,len(x),batch):
                    parts.append(adapter.forward(model,x[pos:pos+batch].to(device))[1].cpu())
            logits = torch.cat(parts)
            predictions[name] = logits.argmax(1).numpy()
            saved_logits[name+'_logits'] = logits.numpy()
        tmp = out/'predictions.tmp.npz'
        np.savez_compressed(tmp, uids=np.asarray(split['trial_uid_test'],dtype=str), y=split['y_test'], **predictions, **saved_logits)
        tmp.replace(out/'predictions.npz')
        result = {'job':spec,'identity':identity,'epochs':epochs,
            'evaluation_scope':'validation' if spec['phase']=='search' else 'test',
            'method':condition, 'predictions_sha256':sha(out/'predictions.npz'),
            'final_model_sha256':hashes,'final_head_sha256':head_hashes,'models':{name:{'accuracy':float(np.mean(p==split['y_test'])*100),
                'balanced_accuracy':float(balanced_accuracy_score(split['y_test'],p)*100)} for name,p in predictions.items()}}
        result['training_wall_seconds']=time.monotonic()-started
        write_json(out/'training.json', {'job':spec,'identity':identity,'history':history,'probes':probes})
        write_json(result_path,result)
        if not smoke:
            write_json(out/'completion.json', {'job_id':spec['id'],'evaluation_sha256':sha(result_path),
                                               'predictions_sha256':sha(out/'predictions.npz')})
        state_path.unlink(missing_ok=True)
    finally:
        if feature is not None:feature.close()
        if cams is not None:cams.close()
        for h in heads: h.close()
        for h in handles: h.remove()


def execute(spec,frozen,gpu,out,smoke=False,stop_after=None,baseline_parity=False):
    out=require_external_output(out);out.mkdir(parents=True,exist_ok=True)
    cfg,runtime_spec=protocol.runtime(spec,frozen)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(runtime_spec,cfg,frozen,gpu,out,smoke,stop_after)
        if stop_after:return
        doc=json.loads((out/'evaluation.json').read_text())
        if baseline_parity:
            from experiments.bidir.run_repair_eight import run as original
            reference=out/'original';reference.mkdir(exist_ok=True)
            original(runtime_spec,cfg,frozen,gpu,reference,True)
            other=json.loads((reference/'evaluation.json').read_text())
            if doc['final_model_sha256']!=other['final_model_sha256'] or doc['final_head_sha256']!=other['final_head_sha256']:
                raise ValueError('Matched baseline two-epoch trajectory differs')
            with np.load(out/'predictions.npz') as a,np.load(reference/'predictions.npz') as b:
                for name in ('uids','y',*spec['pair'].split('_')):np.testing.assert_array_equal(a[name],b[name])
            write_json(out/'baseline_parity.json',dict(status='passed',checks=['identical model weights','identical DS weights','identical predictions']))
        doc['job']=spec;doc['runtime_job']=runtime_spec
        write_json(out/'evaluation.json',doc)
        if not smoke:write_json(out/'completion.json',dict(job_id=spec['id'],evaluation_sha256=sha(out/'evaluation.json'),predictions_sha256=sha(out/'predictions.npz')))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,required=True);parser.add_argument('--gpu',type=int,required=True)
    parser.add_argument('--smoke',action='store_true');parser.add_argument('--stop-after',type=int)
    parser.add_argument('--baseline-parity',action='store_true');parser.add_argument('--resource-marker',default='')
    args=parser.parse_args();cfg=protocol.settings();root,_=protocol.roots(cfg)
    frozen=json.loads((root/'frozen.json').read_text());spec=json.loads((args.folder/'job.json').read_text())
    if protocol.fingerprint()[0]!=frozen['runtime_sha256']:raise ValueError('Frozen training code changed')
    if spec['frozen_hash']!=digest(frozen) or spec['id']!=digest({k:v for k,v in spec.items() if k!='id'}):raise ValueError('Job identity changed')
    if not args.smoke:
        if spec not in json.loads((root/'manifest.json').read_text())['jobs']:raise ValueError('Outside bounded experiment manifest')
        if protocol.complete(root,spec):return
    if (args.stop_after or args.baseline_parity) and not args.smoke:parser.error('Diagnostics use calibration data only')
    execute(spec,frozen,args.gpu,args.folder,args.smoke,args.stop_after,args.baseline_parity)

if __name__=='__main__':main()
