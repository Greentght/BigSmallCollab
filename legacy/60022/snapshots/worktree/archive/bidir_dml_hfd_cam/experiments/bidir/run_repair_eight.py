"""Eight-setting repair worker; preserves native and legacy numerical RNG paths."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS',
             'BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[_key] = '1'

import argparse
import fcntl
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split

import config
from collab.dcm import mutual_losses
from collab.dml_ds_heads import build_heads
from collab.attention_transfer_all import AttentionTransferAll, LAYERS
from experiments.bidir.repair_eight_protocol import (
    ROOT, complete, digest, fingerprint, folder, roots, settings, sha, write_json)
from experiments.bidir.repair_eight_losses import losses as repair_losses, attention as attention_loss, linear_ramp

from experiments.bidir.run_mirepnet_fewshot_8_30 import (
    ModelRNG, STUDENT_OFFSET, atomic_torch, data_for, prepare_teacher, state_hash, uid_hash)
from experiments.finetune.run_neurogpt_loso import _adapter_for, _load_spec, DEFAULT_CONFIG
from experiments.storage import require_external_output
from models import get_adapter


def hash_state(module, legacy=False):
    if legacy:
        from experiments.bidir.run_dml_ds_cross_hfd_fewshot import state_digest
        return state_digest(module)
    return state_hash(module)


def check_initial(identity, context, legacy):
    ref = context['baseline']
    if legacy:
        old = context['legacy_AT_job']
        path = Path(old['initial_reference'])
        expected = old['initial_reference_sha256']
    else:
        path = Path(ref['evaluation']); expected = ref['evaluation_sha256']
    if sha(path) != expected:
        raise ValueError('Frozen initialization reference changed')
    original = json.loads(path.read_text())['identity']
    for field in ('initial_model_sha256', 'initial_head_sha256'):
        if identity[field] != original[field]:
            raise ValueError('Model or auxiliary head initialization differs from its original implementation')


def runtime(s, frozen):
    p=s['parameters'];big,small=s['pair'].split('_')
    bt=dict(optimizer=p['teacher']['optimizer_type'],lr=p['teacher']['lr'],
            weight_decay=p['teacher']['weight_decay'],batch_size=p['batch_size'])
    if p['training_implementation'] in ('pair','attention_all','repair_legacy'):bt['epochs']=100
    st=dict(optimizer=p['student']['optimizer_type'],lr=p['student']['lr'],weight_decay=p['student']['weight_decay'])
    cfg=dict(experiment_id=s['experiment'],epochs=100,teacher_training={big:bt},student_training={small:st},
             calibration_fraction=.3,test_fraction=.7,inner_validation_fraction=.2,inner_seed_offset=81013,
             checkpoint_interval=5,gradient_probe_epochs=[1,10,50,100],alpha=p['alpha_student'],
             temperature=p['temperature'],mirepnet_input='8_30_calibration_EA',
             at_weight=1.,warmup_epochs=p.get('at_warmup_epochs',5),ramp_epochs=p.get('at_ramp_epochs',5),
             **{'lambda':p['lambda_student_from_teacher']})
    spec=dict(s,alpha_big=p['alpha_teacher'],alpha=p['alpha_student'],weight_big=p['lambda_teacher_from_student'],
              weight=p['lambda_student_from_teacher'],temperature=p['temperature'],batch_size=p['batch_size'],
              student_lr=p['student']['lr'],student_wd_scale=1.,at_weight=1.,
              baseline=frozen['references'][f"{s['pair']}:{s['dataset']}:{s['subject']}:{s['seed']}"]['baseline'])
    return cfg,spec


def inner_split(split, seed, cfg, phase):
    if phase == 'search':
        train, evaluation = train_test_split(np.arange(len(split['y_cal'])),
            test_size=cfg['inner_validation_fraction'],
            random_state=seed + cfg['inner_seed_offset'], stratify=split['y_cal'])
        result = {key: split[key][train] for key in ('x_cal_raw', 'y_cal', 'trial_uid_cal')}
        result.update({out: split[key][evaluation] for out, key in (
            ('x_test_raw', 'x_cal_raw'), ('y_test', 'y_cal'), ('trial_uid_test', 'trial_uid_cal'))})
    elif phase == 'final':
        result = split
    else:
        raise ValueError('Invalid evaluation phase')
    a, b = set(result['trial_uid_cal']), set(result['trial_uid_test'])
    if a & b or (phase == 'search' and (a | b) & set(split['trial_uid_test'])):
        raise ValueError('Calibration, validation or outer test trial overlap')
    return result


def make_adapter(name, dataset, channels, device):
    if name == 'neurogpt':
        exp, spec, _ = _load_spec(DEFAULT_CONFIG, dataset)
        return _adapter_for(dataset, channels, device, exp, spec)[0]
    options = config.load_model_config(name, dataset, 'fewshot')
    options.update(in_channels=45 if name == 'mirepnet' else channels,
                   samples=1000, skip_preprocess=name == 'mirepnet')
    if name == 'cbramod' and options.get('apply_EA', False):
        raise ValueError('This frozen CBraMod protocol expects no EA')
    return get_adapter(name, device=device, dataset_name=dataset, **options)


def method_name(alpha, weight):
    return 'none' if not alpha and not weight else 'ds_only' if not weight else 'dml_kl' if not alpha else 'dml_ds'


def directional_losses(outputs, labels, temperature, alphas, weights):
    """Independent positive or zero DS/KL coefficients for each receiving model."""
    return [mutual_losses(outputs, labels, 'dml_ds', temperature, alphas[i], weights[i])[i]
            for i in range(2)]


def ifnet_probe(model, outputs, labels, alpha, weight, temperature, branch_outputs):
    """Unweighted component gradients; ratios use the actual scheduled weights."""
    own, peer = outputs[1], outputs[0]
    parts = [F.cross_entropy(own[0], labels),
             F.cross_entropy(own[1], labels), F.cross_entropy(own[2], labels),
             F.kl_div(F.log_softmax(own[0] / temperature, dim=-1),
                      F.softmax(peer[0].detach() / temperature, dim=-1),
                      reduction='batchmean') * temperature ** 2]
    parameters = [model.stem.sconv.conv.weight] + [m.conv.weight for m in model.stem.tconv]
    grads = [torch.autograd.grad(p, parameters, retain_graph=True, allow_unused=True) for p in parts]
    result = {}
    for group in range(4):
        values = []
        for gradient in grads:
            value = gradient[0][group*64:(group+1)*64] if group < 2 else gradient[group-1]
            if value is None:
                value = torch.zeros_like(parameters[group-1])
            values.append(value.detach().flatten())
        ce, ds1, ds2, kl = values
        ds = alpha * (ds1 + ds2) / 2
        kd = weight * kl
        def cosine(x, y):
            den = x.norm() * y.norm()
            return float((x @ y / den).item()) if den > 1e-20 else None
        result[('spatial_band1', 'spatial_band2', 'temporal_band1', 'temporal_band2')[group]] = {
            'main_ce_grad_norm': float(ce.norm()), 'ds1_grad_norm': float(ds1.norm()),
            'ds2_grad_norm': float(ds2.norm()), 'kl_grad_norm': float(kl.norm()),
            'weighted_ds_to_main_norm_ratio': float(ds.norm() / ce.norm().clamp_min(1e-20)),
            'weighted_kl_to_main_norm_ratio': float(kd.norm() / ce.norm().clamp_min(1e-20)),
            'ds_main_cosine': cosine(ds, ce), 'kl_main_cosine': cosine(kd, ce)}
    result['losses'] = dict(zip(('main_ce', 'ds1_ce', 'ds2_ce', 'kl_T2'), [float(p.detach()) for p in parts]))
    result['branch_signal'] = []
    for value in branch_outputs:
        value = value.detach()
        power = value.square().mean()
        pooled = F.adaptive_avg_pool1d(value, 8).square().mean()
        result['branch_signal'].append({'shape': list(value.shape), 'mean_square': float(power),
            'mean_pooled_square': float(pooled), 'signed_mean_to_energy_ratio': float(pooled / power.clamp_min(1e-20))})
    return result


def run(spec, cfg, frozen, gpu, out, smoke=False, stop_after=None, calibration_parity=False):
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
        if p['method']=='dml_ds_at':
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
            generator.set_state(saved['sampler_rng'])
            random.setstate(saved['python_rng']);np.random.set_state(saved['numpy_rng'])
            torch.set_rng_state(saved['torch_rng']);torch.cuda.set_rng_state(saved['cuda_rng'],device)
            start, history, probes = saved['epoch'], saved['history'], saved['probes']
        for epoch in range(start, epochs):
            for module in models + heads + ([feature] if feature is not None else []): module.train()
            sums, seen = np.zeros(2), 0
            attention_sums = np.zeros(2)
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
                losses = repair_losses(outputs,y,p,loss_epoch)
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
                loss.backward()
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
                del attention
                capture['outputs'].clear()
                if smoke and index == 1: break
            for opt, training in zip(opts, (bt, st)):
                for group in opt.param_groups:
                    group['lr'] = float(training['lr'])*group.get('lr_scale',1.)*.5*(1+np.cos(np.pi*(epoch+1)/epochs))
            history.append({'epoch':epoch+1, 'mean_losses':(sums/seen).tolist(),
                            'mean_AT_losses':(attention_sums/seen).tolist(), 'AT_ramp':attention_ramp,
                            'AT_shapes':attention_shapes,'KL_ramp':linear_ramp(epoch+1,p['kl_warmup_epochs'],p['kl_ramp_epochs']),
                            'learning_rates':[[g['lr'] for g in opt.param_groups] for opt in opts],
                            'optimizer_updates': int(np.ceil(len(labels)/batch)) if not smoke else index+1})
            if (epoch+1)%cfg['checkpoint_interval']==0 or epoch+1==epochs or stop_after==epoch+1:
                atomic_torch(state_path, {'job':spec,'identity':identity,'epoch':epoch+1,
                    'models':[m.state_dict() for m in models], 'heads':[h.state_dict() for h in heads],
                    'optimizers':[o.state_dict() for o in opts], 'model_rng':[r.save() for r in model_rng],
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
        for name, adapter, model, x in zip(names, adapters, models, evaluation):
            model.eval(); parts = []
            with torch.no_grad():
                for pos in range(0,len(x),batch):
                    parts.append(adapter.forward(model,x[pos:pos+batch].to(device))[1].argmax(1).cpu())
            predictions[name] = torch.cat(parts).numpy()
        tmp = out/'predictions.tmp.npz'
        np.savez_compressed(tmp, uids=np.asarray(split['trial_uid_test'],dtype=str), y=split['y_test'], **predictions)
        tmp.replace(out/'predictions.npz')
        result = {'job':spec,'identity':identity,'epochs':epochs,
            'evaluation_scope':'validation' if spec['phase']=='search' else 'test',
            'method':p['method'], 'predictions_sha256':sha(out/'predictions.npz'),
            'final_model_sha256':hashes,'final_head_sha256':head_hashes,'models':{name:{'accuracy':float(np.mean(p==split['y_test'])*100),
                'balanced_accuracy':float(balanced_accuracy_score(split['y_test'],p)*100)} for name,p in predictions.items()}}
        write_json(out/'training.json', {'job':spec,'identity':identity,'history':history,'probes':probes})
        write_json(result_path,result)
        if not smoke:
            write_json(out/'completion.json', {'job_id':spec['id'],'evaluation_sha256':sha(result_path),
                                               'predictions_sha256':sha(out/'predictions.npz')})
        state_path.unlink(missing_ok=True)
    finally:
        if feature is not None:feature.close()
        for h in heads: h.close()
        for h in handles: h.remove()


def parity(spec,cfg,frozen,gpu,out):
    """Diagnostic D0/B0 runs only; no CE/DS-only conditions are created."""
    from types import SimpleNamespace
    p=spec['parameters'];legacy=p['training_implementation'] in ('pair','attention_all','repair_legacy')
    reference=out/'original_reference';reference.mkdir(exist_ok=True)
    key=f"{spec['pair']}:{spec['dataset']}:{spec['subject']}:{spec['seed']}"
    context=frozen['references'][key]
    if legacy:
        if spec['method']!='dml_ds_at':raise ValueError('Unexpected legacy repair condition')
        own=out/'legacy_calibration_reference';own.mkdir(exist_ok=True)
        run(spec,cfg,frozen,gpu,own,True,calibration_parity=True)
        from experiments.bidir import run_at_all_fewshot as old
        big,small=spec['pair'].split('_');original=old.actual_training
        old.actual_training=lambda *_:(cfg['teacher_training'][big],cfg['student_training'][small],p['batch_size'],cfg)
        try:
            old.run(context['legacy_AT_job'],cfg,dict(weights=frozen['weights'],runtime_sha256=frozen['runtime_sha256']),
                    SimpleNamespace(gpu=gpu,smoke=True,zero_at=False,stop_after=None),reference)
        finally:old.actual_training=original
        actual=json.loads((own/'evaluation.json').read_text());other=json.loads((reference/'evaluation.json').read_text())
        if actual['final_model_sha256']!=other['model_sha256'] or actual['final_head_sha256']!=other['head_sha256']:
            raise ValueError('Legacy AT baseline weights differ')
    else:
        import importlib
        old=importlib.import_module('experiments.bidir.'+('run_nine_tuning' if spec['method']=='dml_ds' else 'run_tuned_at'))
        plain=dict(weights=frozen['weights'],references={key:context['source_identity']})
        old.run(spec,cfg,plain,gpu,reference,True)
        own=out;actual=json.loads((own/'evaluation.json').read_text());other=json.loads((reference/'evaluation.json').read_text())
        if actual['final_model_sha256']!=other['final_model_sha256']:raise ValueError('Native baseline weights differ')
    with np.load(own/'predictions.npz',allow_pickle=False) as a,np.load(reference/'predictions.npz',allow_pickle=False) as b:
        for name in ('uids','y'):np.testing.assert_array_equal(a[name],b[name])
        for name,role in zip(spec['pair'].split('_'),('big','small')):
            np.testing.assert_array_equal(a[name],b[name] if name in b.files else b[role])
    write_json(out/'baseline_parity.json',dict(status='passed',method=spec['method'],legacy=legacy,
        checks=['original numerical implementation','identical final model weights','identical trial predictions']))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,required=True);parser.add_argument('--gpu',type=int,required=True)
    parser.add_argument('--smoke',action='store_true');parser.add_argument('--stop-after',type=int)
    parser.add_argument('--baseline-parity',action='store_true');parser.add_argument('--resource-marker',default='')
    args=parser.parse_args();c=settings();root,report=roots(c);out=require_external_output(args.folder)
    s=json.loads((out/'job.json').read_text());frozen=json.loads((root/'frozen.json').read_text())
    if fingerprint()[0]!=frozen['runtime_sha256'] or s['frozen_hash']!=digest(frozen):raise ValueError('Frozen numerical identity changed')
    if digest({k:v for k,v in s.items() if k!='id'})!=s['id']:raise ValueError('Job digest changed')
    if not args.smoke:
        manifest_path=root/'final_manifest.json' if s['phase']=='final' else report/f"manifest_{s['stage']}.json"
        if s not in json.loads(manifest_path.read_text())['jobs']:raise ValueError('Outside immutable authorized manifest')
        if complete(root,s):return
    if (args.stop_after or args.baseline_parity) and not args.smoke:parser.error('Diagnostics are calibration-only')
    cfg,spec=runtime(s,frozen)
    # Store the expanded numerical spec in completion records; its identity is fixed below.
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(spec,cfg,frozen,args.gpu,out,args.smoke,args.stop_after)
        if args.stop_after:return
        doc=json.loads((out/'evaluation.json').read_text())
        doc['job']=s
        doc['runtime_job']=spec
        write_json(out/'evaluation.json',doc)
        if not args.smoke:write_json(out/'completion.json',dict(job_id=s['id'],evaluation_sha256=sha(out/'evaluation.json'),predictions_sha256=sha(out/'predictions.npz')))
        if args.baseline_parity:parity(spec,cfg,frozen,args.gpu,out)


if __name__=='__main__':main()


